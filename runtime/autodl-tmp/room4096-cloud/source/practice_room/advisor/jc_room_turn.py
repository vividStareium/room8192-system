"""Player-executable race and clinic choices for the shared offline turn policy."""

from dataclasses import asdict

import optional_races

from . import jc_coach, jc_coach_runner as jr, jc_deck_policy, jc_joint_v3_state as state
from .jc_decision_cache import cached_legal_actions
from .jc_visible_room import _identity


_ACTION_OFFSET = len(jc_coach.CONTEXT_FIELDS) + len(jc_deck_policy.FIELDS)
# Keep the page's clinicTarget alias order (ui/format.js and ui/training.js).
_CLINIC_TARGETS = ('なまけ癖', '懒散', '懶散')
_RACE_GRADES = ('G1', 'G2', 'G3')
_RACE_SURFACES = ('草地', '沙地')
_RACE_DETAIL_FIELDS = (
    *(f'race_id_{i}' for i in range(4)),
    *(f'race_grade_{grade.lower()}' for grade in _RACE_GRADES),
    'race_ground_turf', 'race_ground_dirt',
    *(f'race_venue_{i}' for i in range(4)),
)
ROOM_FEATURE_FIELDS = (
    'optional_race', 'race_identity_known', 'race_fan_gate_estimate_passes',
    'race_distance_known', 'race_distance_m_scaled', 'race_fans_required_known',
    'race_fans_required_scaled', 'race_first_fans_base_known', 'race_first_fans_base_scaled',
    'clinic', 'clinic_success_probability', *_RACE_DETAIL_FIELDS,
)


def _turn(ep, stop):
    jr._require_current(ep, stop)
    if stop.kind != 'turn':
        raise ValueError('房间动作需要当前回合停点')
    game = ep.game
    jr.require_pool_coach(game)
    if jr.runner._conflict(game) is not None:
        raise ValueError('赛事奖励冲突须由房间流程处理')
    return game


def _optional_race_open(game, *, read_only=False):
    legal = cached_legal_actions(game) if read_only else game.legal_actions()
    return (7 in legal and not game.goal and not game.ura_stage
            and 1 <= game.turn <= 72
            and not any(record['turn'] == game.turn for record in game.race_results))


def _race_choices(game):
    """Eligible programs in calendar order, followed by the generic race action."""
    catalogue = optional_races.races_at(game.turn, game=game)
    if len(catalogue) > 500:  # The page closes the entire picker in this case.
        return
    for race in catalogue:
        yield race.race_id, race, True
    if catalogue:
        yield None, None, None


def _clinic_target(game):
    for target in _CLINIC_TARGETS:
        preview = game.clinic_preview(target)
        if preview.available:
            return target, preview.success_probability
    return None


def _race_detail_features(detail):
    race_id, venue = detail['race_id'], detail.get('venue')
    return (
        *(_identity(('race_id', race_id)) if race_id else (0.,) * 4),
        *(float(detail.get('grade') == grade) for grade in _RACE_GRADES),
        *(float(detail.get('ground') == surface) for surface in _RACE_SURFACES),
        *(_identity(('race_venue', venue)) if venue else (0.,) * 4),
    )


def _option(base, action, ident, choice, detail, extra):
    # A non-training rest/outing row is also a valid base when the old runner
    # omitted 7 (e.g. fans unknown) or did not advertise a clinic action.
    dense = list(base['features'])
    dense[_ACTION_OFFSET:_ACTION_OFFSET + 11] = [float(action == i) for i in range(11)]
    return dict(state._option(dict(id=ident, choice=choice, features=[*dense, *extra]),
                              [list(card) for card in base['cards']]), room_detail=detail)


def expand(ep, stop, space, base_rows):
    """Replace turn 7/10 with explicit room choices; base rows use the standard v3 layout.

    Pass the ordinary encoder's rows before a shared observation is attached.
    ``space`` is the caller's encoder catalogue; the existing rows carry its
    features and card tokens. Non-turn rows pass through to the shared policy.
    """
    if stop.kind != 'turn':
        return base_rows
    game = _turn(ep, stop)
    rows = {row['id']: row for row in base_rows}
    legal = cached_legal_actions(game)
    optional = 7 in legal and not game.goal and not game.ura_stage and game.turn <= 72
    additions = {}
    if optional:
        additions[7] = []
        if _optional_race_open(game, read_only=True):
            for race_id, race, gate in _race_choices(game):
                detail = asdict(race) if race else dict(race_id=None)
                detail.update(identity_status='catalogued' if race else 'unknown',
                              fan_qualification=gate, other_eligibility='unknown',
                              rank=None, rank_source=None, reward_basis='pending_finish')
                distance = race.distance_m if race else None
                entry_fans = race.required_fans if race else None
                first_fans = race.first_fans_base if race else None
                extra = (1., float(race is not None), float(gate is True),
                         float(distance is not None), (distance or 0) / 3600,
                         float(entry_fans is not None), (entry_fans or 0) / 100000,
                         float(first_fans is not None), (first_fans or 0) / 100000, 0., 0.,
                         *_race_detail_features(detail))
                base = rows[7] if 7 in rows else rows[6]
                choice = dict(room_action='race', race_id=race_id)
                ident = f'race:{race_id}' if race is not None else 'race:unknown'
                additions[7].append(_option(base, 7, ident, choice, detail, extra))
    additions[10] = []
    if (clinic := _clinic_target(game)) is not None:
        target, probability = clinic
        base = rows[10] if 10 in rows else rows[5]
        choice = dict(room_action='clinic', target=target)
        detail = dict(target=target, success_probability=probability, source='simulated_assumption')
        extra = (0.,) * 9 + (1., probability) + (0.,) * len(_RACE_DETAIL_FIELDS)
        additions[10].append(_option(base, 10, 'clinic', choice, detail, extra))

    expanded = []
    for row in base_rows:
        expanded.extend(additions.pop(row['id'], [row]))
    # Unadvertised by the historical encoder, but available on the page.
    for options in additions.values():
        expanded.extend(options)
    return expanded


def apply(ep, choice):
    """Apply a current-stop choice once; the shared caller owns the stop ticket."""
    stop = ep.pending
    game = _turn(ep, stop)
    if type(choice) is int:
        if choice == 10 or (choice == 7 and not (game.goal or game.ura_stage or game.turn > 72)):
            raise ValueError('请选择页面显示的明确赛事或医疗目标')
        jr.apply_choice(ep, stop, choice)
        return choice
    if type(choice) is not dict:
        raise ValueError('无效的房间动作')

    action = choice.get('room_action')
    if action == 'race' and set(choice) == {'room_action', 'race_id'}:
        race_id = choice['race_id']
        if ((race_id is not None and type(race_id) is not str) or not _optional_race_open(game)
                or not any(candidate == race_id for candidate, _, _ in _race_choices(game))):
            raise ValueError('当前回合不能选择该赛事')
        game.step(7, race_id=race_id)
    elif action == 'clinic' and set(choice) == {'room_action', 'target'}:
        clinic = _clinic_target(game)
        if type(choice['target']) is not str or clinic is None or choice['target'] != clinic[0]:
            raise ValueError('当前页面没有该医疗目标')
        game.clinic_visit(choice['target'])
    else:
        raise ValueError('无效的房间动作')
    ep.serial += 1
    ep.pending = None
    return choice
