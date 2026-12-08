"""Adapt engine.py callbacks; only this layer touches Practice or the policy RNG."""
from types import MappingProxyType
import hashlib
import json

import race_rules

from .network import NetworkPolicy, StoryNetworkPolicy, encode_turn
from .observations import (
    EventChoiceObservation, EventObservation, GoalObservation, LEGACY_CONTENT_VERSION,
    SKILL_ACTIONS, SkillObservation, TurnObservation, require_legacy_content,
    require_v3_bundled_identity, require_story_identity, STORY_CONTENT_VERSION,
)


_ABSENT = object()


def _content_version(game):
    identity = getattr(game, 'content_identity', _ABSENT)
    declared = getattr(game, 'content_version', _ABSENT)
    if identity is _ABSENT:
        require_legacy_content(LEGACY_CONTENT_VERSION if declared is _ABSENT else declared)
    else:
        require_v3_bundled_identity(identity)
        if declared is not _ABSENT and declared != identity['content_version']:
            raise ValueError('网络特征版本3：声明的资料版本与本局内容身份不一致。')

    # Practice exposes a detached public identity. Compare only identity with
    # the frozen episode binding; never project configuration values to the net.
    resolve_config = getattr(game, '_config', None)
    if resolve_config is not None:
        bound = resolve_config()
        if ((bound is None) != (identity is _ABSENT)
                or (bound is not None and bound.identity != identity)):
            raise ValueError('网络特征版本3：本局绑定的资料版本或内容身份不一致。')
    return LEGACY_CONTENT_VERSION


def _number(value):
    if type(value) not in (int, float, bool):
        raise ValueError('策略观察中的数值字段不是标量。')
    return value


def _text(value):
    if type(value) is not str:
        raise ValueError('策略观察中的文本字段不是字符串。')
    return value


def legal_turn_actions(game):
    legal = tuple(game.legal_actions())
    if 6 in legal and not game.camp_training and game.friend_unlocked and game.outing_stage < 5:
        legal += (9,)
    return legal


def _next_goal(game):
    resolved = getattr(game, 'next_goal_requirement', _ABSENT)
    if resolved is _ABSENT:
        if hasattr(game, 'content_identity'):
            raise ValueError('本局缺少已绑定的下一目标比赛规则，无法编码特征。')
        # Older adapter inputs may expose only the legacy row.
        row = game.next_goal
        if row is None:
            return None
        rule = next((rule for rule in race_rules.GOALS if rule.turn == row[0]), None)
        if rule is None:
            raise ValueError('下一目标缺少比赛规则，无法编码特征。')
        turn, distance, rank = row[0], row[3], rule.max_rank
    elif resolved is None:
        return None
    else:
        turn, distance, rank = resolved['turn'], resolved['distance_m'], resolved['max_rank']
    return GoalObservation(_number(turn), _number(distance), None if rank is None else _number(rank))


def _observe_turn(game, version, legal_actions):
    next_goal = _next_goal(game)
    in_ura = next_goal is None and game.ura_stage is not None
    if next_goal is None and not in_ura:
        raise ValueError('下一目标缺少比赛规则，且不在URA阶段，无法编码特征。')
    turn = _number(game.turn)
    return TurnObservation(
        version, turn, _number(game.hp), _number(game.max_hp), _number(game.mood),
        tuple(map(_number, game.display_stats)), tuple(map(_number, game.bonds)),
        tuple(map(_number, game.facilities)), next_goal,
        next_goal is not None and next_goal.turn == turn, in_ura,
        tuple(map(_number, legal_actions)),
    )


def observe_turn(game, legal_actions=()):
    return _observe_turn(game, _content_version(game), legal_actions)


_EFFECT_NUMBERS = (
    'hp', 'max_hp', 'mood', 'pt', 'bond', 'card_bond', 'boost', 'pioneer',
    'guests', 'unique_gain', 'christmas_turn', 'card_event', 'extra_event',
)


def _effect(effect):
    # Only the inputs read by the v3 encoder cross the boundary. Presence
    # flags never carry the effect's RNG parameters, and candidate outcomes
    # carry neither probability metadata nor a chosen/settled result.
    observed = {key: _number(effect[key]) for key in _EFFECT_NUMBERS if key in effect}
    if 'stats' in effect:
        observed['stats'] = tuple(map(_number, effect['stats']))
    if 'hint' in effect:
        name, level = effect['hint']
        observed['hint'] = (_text(name), _number(level))
    if 'condition' in effect:
        observed['condition'] = str(effect['condition'])
    for key in ('unlock', 'unlock_occurs', 'clear_known_bad'):
        if key in effect:
            observed[key] = bool(effect[key])
    for key in ('random_stats', 'random_condition'):
        if key in effect:
            observed[key] = True
    return MappingProxyType(observed)


def observe_event(game):
    return _observe_event(game, _content_version(game))


def _observe_event(game, version, event=None):
    if event is None:
        event = game.pending_events[0]
    choices = []
    for choice in event['choices']:
        candidates = tuple(_effect(outcome.get('effect', {})) for outcome in choice.get('outcomes', ()))
        kind = ('random' if choice.get('outcome_kind') == 'random' else 'unknown') if candidates else None
        choices.append(EventChoiceObservation(_text(choice.get('label', '')),
                                              _effect(choice['effect']), candidates, kind))
    return EventObservation(version, _text(event['title']), tuple(choices))


def observe_skill(game, entry):
    return _observe_skill(game, entry, _content_version(game))


def _observe_skill(game, entry, version):
    return SkillObservation(
        version, _number(game.turn), _number(game.skill_pt),
        _number(entry['cost']), _number(entry['hint']), bool(entry['prerequisite']),
    )


def features(game):
    """Legacy public helper: encode the snapshot without consulting legality."""
    return encode_turn(observe_turn(game))


class LegacyTinyPolicy(NetworkPolicy):
    """Keep the old engine callback and training record formats."""

    def validate_practice_content(self, game):
        """Reject incompatible episode content without observing or sampling it."""
        _content_version(game)

    def choose(self, game, rng):
        version = _content_version(game)
        observation = _observe_turn(game, version, legal_turn_actions(game))
        x, h, probs = self.action_distribution(observation)
        action = rng.choices(range(self.outputs), weights=probs)[0]
        return action, (x, h, probs, action)

    def choose_event(self, game, rng):
        observation = observe_event(game)
        vectors, probs = self.event_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('event', vectors, probs, selected)

    def choose_skill(self, game, entry, rng):
        observation = observe_skill(game, entry)
        vectors, probs = self.skill_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('skill', vectors, probs, selected)


def _bound_content_version(game, require_identity, version):
    identity = getattr(game, 'content_identity', None)
    require_identity(identity)
    declared = getattr(game, 'content_version', _ABSENT)
    if declared is not _ABSENT and declared != identity['content_version']:
        raise ValueError('剧情网络：声明资料版本不一致。')
    resolver = getattr(game, '_config', None)
    if not callable(resolver):
        raise ValueError('剧情网络：缺少本局绑定。')
    bound = resolver()
    if bound is None or bound.identity != identity:
        raise ValueError('剧情网络：本局绑定身份不一致。')
    snapshot = bound.snapshot()
    snapshot['identity'].pop('selected_sha256', None)
    raw = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if hashlib.sha256(raw.encode('utf-8')).hexdigest() != identity['selected_sha256']:
        raise ValueError('剧情网络：本局绑定内容指纹不一致。')
    if tuple(bound.values['CAPS']) != (1850, 1700, 1700, 1600, 1350) or len(bound.values['card_instances']) != 6:
        raise ValueError('剧情网络：属性上限或卡槽不兼容。')
    return version


def _story_content_version(game):
    return _bound_content_version(game, require_story_identity, STORY_CONTENT_VERSION)


class StoryTinyPolicy(StoryNetworkPolicy):
    """Engine callbacks for the exact v4 story preset only."""
    def validate_practice_content(self, game):
        _story_content_version(game)
        self._check_version()

    def choose(self, game, rng):
        version = _story_content_version(game)
        observation = _observe_turn(game, version, legal_turn_actions(game))
        x, h, probs = self.action_distribution(observation)
        action = rng.choices(range(self.outputs), weights=probs)[0]
        return action, (x, h, probs, action)

    def choose_event(self, game, rng):
        version = _story_content_version(game)
        # The engine settles classified choices; raw rows can encode outcomes
        # as separate entries and thus have a different index space.
        observation = _observe_event(game, version, game._classified_pending())
        vectors, probs = self.event_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('event', vectors, probs, selected)

    def choose_skill(self, game, entry, rng):
        version = _story_content_version(game)
        observation = _observe_skill(game, entry, version)
        vectors, probs = self.skill_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('skill', vectors, probs, selected)


from .network import RulesNetworkPolicy
from .observations import RULES_CONTENT_VERSION, require_rules_identity

def _rules_content_version(game):
    return _bound_content_version(game, require_rules_identity, RULES_CONTENT_VERSION)


class RulesTinyPolicy(RulesNetworkPolicy):
    """Callbacks consume detached visible observations and classified events."""
    def validate_practice_content(self, game):
        _rules_content_version(game)
        self._check_version()

    def choose(self, game, rng):
        version = _rules_content_version(game)
        observation = _observe_turn(game, version, legal_turn_actions(game))
        x, h, probs = self.action_distribution(observation)
        action = rng.choices(range(self.outputs), weights=probs)[0]
        return action, (x, h, probs, action)

    def choose_event(self, game, rng):
        version = _rules_content_version(game)
        observation = _observe_event(game, version, game._classified_pending())
        vectors, probs = self.event_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('event', vectors, probs, selected)

    def choose_skill(self, game, entry, rng):
        version = _rules_content_version(game)
        observation = _observe_skill(game, entry, version)
        vectors, probs = self.skill_distribution(observation)
        selected = rng.choices(observation.legal_actions, weights=probs)[0]
        return selected, ('skill', vectors, probs, selected)


class LegacyRandomPolicy:
    """Uniform control group, sampled only from the ordered legacy legal IDs."""
    trace_random_policy = True

    def choose(self, game, rng):
        return rng.choice(legal_turn_actions(game)), None

    def choose_skill(self, game, entry, rng):
        return rng.randrange(len(SKILL_ACTIONS)), None

    def choose_event(self, game, rng):
        raise ValueError('随机对照组没有事件网络，请明确指定事件练习策略。')
