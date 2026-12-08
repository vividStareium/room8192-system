"""Offline training previews and action outcomes, without committing game state."""

import copy
import math
from dataclasses import dataclass
from enum import Enum, auto


def normal_preview_models(request, preview_training):
    result = preview_training(request)
    if result['status'] == 'unsupported':
        raise RuntimeError(result['error']['message'])
    return result['previews']


def island_preview_model(request, preview_training, *, for_action=False):
    result = preview_training(request)
    if for_action:
        if result['status'] != 'source_equivalent_TW_unverified' or not result['available']:
            raise RuntimeError('岛屿训练预览不可用，未执行。')
    elif result['status'] == 'unsupported':
        raise RuntimeError(result['error']['message'])
    return result['model']


def condition_preview(model, value_key, conditions, laziness_probability=None, *, enabled=False):
    # Extending the general condition to island training is an inference.
    # https://gamewith.jp/uma-musume/article/show/261199
    # https://umamusume.jp/contents/game/scenario/designyourisland/
    result = copy.deepcopy(model)
    if '太り気味' in conditions:
        result[value_key][0] = 0
    if enabled and 'なまけ癖' in conditions:
        result['laziness'] = dict(status='practice_assumption' if laziness_probability is not None else 'unknown',
                                  refusal_probability=laziness_probability,
                                  note='训练数值为未拒训时的预览；拒训效果与概率为练习假设，台服未知。')
    return result


def laziness_refuses(preview, rng):
    rule = preview.get('laziness')
    if rule is None:
        return False
    probability = rule['refusal_probability']
    if (isinstance(probability, bool) or not isinstance(probability, (int, float))
            or not math.isfinite(probability) or not 0 <= probability <= 1):
        raise ValueError('旧局懒散训练规则未知或无效，不能结算。')
    return rng.random() < probability


# This is an isolated practice rule, not a registered action or game mechanic.
CLINIC_PRACTICE_PROBABILITY = 0.85
CLINIC_LAZY_IDENTITIES = frozenset(('なまけ癖', '懒散', '懶散'))


def _clinic_probability_valid(probability):
    # Range comparison rejects NaN and infinities without converting large ints.
    return (not isinstance(probability, bool)
            and isinstance(probability, (int, float))
            and 0 <= probability <= 1)


@dataclass(frozen=True)
class ClinicPreview:
    available: bool
    reason: str | None
    target: str | None
    conditions: frozenset
    success_probability: float | None


@dataclass(frozen=True)
class ClinicResult:
    success: bool
    hp_delta: int
    conditions: frozenset
    removed: str | None


def clinic_preview(conditions, target, *, enabled=False, camp=None,
                   round_kind=None, success_probability=CLINIC_PRACTICE_PROBABILITY):
    """Preview only; omitted probability is a practice assumption after opt-in."""
    conditions = frozenset(conditions)
    reason = None
    if enabled is not True:
        reason = 'not_enabled'
    elif camp is not False or round_kind != 'ordinary':
        reason = 'unsupported_or_unknown_round'
    elif not isinstance(target, str) or target not in CLINIC_LAZY_IDENTITIES or target not in conditions:
        reason = 'missing_or_unsupported_target'
    elif success_probability is None:
        reason = 'unknown_probability'
    elif not _clinic_probability_valid(success_probability):
        reason = 'invalid_probability'
    return ClinicPreview(reason is None, reason, target, conditions, success_probability)


def clinic_result(preview, rng):
    """Resolve one eligible attempt with one draw; caller owns turn and HP cap."""
    if not isinstance(preview, ClinicPreview):
        raise ValueError('医疗预览无效，不能结算。')
    # Revalidate even a constructed/replaced preview before drawing.
    probability = preview.success_probability
    if (not preview.available or preview.reason is not None
            or preview.target not in CLINIC_LAZY_IDENTITIES
            or preview.target not in preview.conditions
            or not _clinic_probability_valid(probability)):
        raise ValueError('医疗预览不可用或概率未知，不能结算。')
    success = rng.random() < probability
    removed = preview.target if success else None
    conditions = preview.conditions - {removed} if success else preview.conditions
    return ClinicResult(success, 20, conditions, removed)


class TrainingResult(Enum):
    SUCCESS = auto()
    WISDOM_FAILURE = auto()
    FAILURE_EVENT = auto()
    SEVERE_FAILURE_EVENT = auto()


def ordinary_result(action, fail_rate, rng, *, camp_training, zero_chances=()):
    for chance in zero_chances:
        if rng.random()*100 < chance:
            return TrainingResult.SUCCESS
    if rng.randrange(100) >= fail_rate:
        return TrainingResult.SUCCESS
    if action == 4:
        return TrainingResult.WISDOM_FAILURE
    from practice_room.tw_kernel import rules
    severe = fail_rate >= rules().failure['worst_min_shown_rate']
    return TrainingResult.SEVERE_FAILURE_EVENT if severe else TrainingResult.FAILURE_EVENT


@dataclass(frozen=True)
class TrainingHint:
    card_index: int
    name: str | None


def draw_hint(participants, hint_marks, pools, rng):
    marked = [i for i in participants if hint_marks[i]]
    if not marked:
        return None
    index = rng.choice(marked)
    pool = pools[index]
    return TrainingHint(index, rng.choice(pool) if pool else None)


def island_card_participants(model, card_count):
    return [m['person_id'] for m in model['members'] if m['person_id'] < card_count]
