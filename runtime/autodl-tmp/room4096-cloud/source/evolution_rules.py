"""Offline eligibility only. Inputs are verified upstream facts, never player prompts.

IDs are exact skill IDs, not hints, names, or lower-rarity skill chains.
None means unknown. This module does not evolve, purchase, or mutate state.
"""
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Optional


class Eligibility(str, Enum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    UNKNOWN = "unknown"
    ALREADY_EVOLVED = "already_evolved"


@dataclass(frozen=True)
class Rule:
    original_id: str
    evolved_id: str
    original_jp: str
    evolved_jp: str
    kind: str


RULES = MappingProxyType({r.evolved_id: r for r in (
    Rule("202981", "113301111", "流星光底", "永永無窮", "character"),
    Rule("203441", "113301211", "夢の舞台へ", "創世の一頁", "character"),
    Rule("200511", "411041", "全身全霊", "大地を揺るがす疾走", "scenario"),
    Rule("200721", "411061", "キラーチューン", "大自然の鼓動", "scenario"),
    Rule("202101", "411051", "高揚感", "ワイルドアットハート", "scenario"),
    Rule("202721", "411031", "ネバーギブアップ", "不屈のサバイバル魂", "scenario"),
    Rule("203651", "411011", "パスファインダー", "開拓者の軌跡", "scenario"),
    Rule("203661", "411021", "悠久走破", "未知へのトライアル", "scenario"),
)})


@dataclass(frozen=True)
class Facts:
    # Exact original AND evolved ID -> actual possession; absent key is unknown.
    owned: Optional[Mapping[str, Optional[bool]]] = None
    is_chrono_genesis: Optional[bool] = None
    is_island_scenario: Optional[bool] = None
    front_skill_count: Optional[int] = None
    speed_skill_count: Optional[int] = None
    speed: Optional[int] = None
    stamina: Optional[int] = None
    g1_wins: Optional[int] = None
    fans: Optional[int] = None
    sharp_at_completion: Optional[bool] = None
    guts: Optional[int] = None
    all_island_evaluations_great: Optional[bool] = None
    final_island_evaluation_great: Optional[bool] = None
    middle_skill_count: Optional[int] = None
    long_skill_count: Optional[int] = None
    scenario_evolutions_used: Optional[int] = None
    # Caller must prove other quota/availability interactions clear.
    scenario_interactions_clear: Optional[bool] = None


def _bool(value):
    if value is not None and type(value) is not bool:
        raise ValueError("expected bool or None")
    return value


def _at_least(value, threshold):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer or None")
    return value >= threshold


def _and(*values):
    if False in values:
        return False
    return None if None in values else True


def _or(*values):
    if True in values:
        return True
    return None if None in values else False


def _validate(facts):
    """Validate all declared fields, including fields unrelated to this rule."""
    if not isinstance(facts, Facts):
        raise ValueError("facts must be Facts")
    if facts.owned is not None:
        if not isinstance(facts.owned, Mapping):
            raise ValueError("owned must be a mapping or None")
        for key, value in facts.owned.items():
            if type(key) is not str or not key.isascii() or not key.isdigit():
                raise ValueError("owned keys must be ASCII digit IDs")
            _bool(value)
    for name in ("is_chrono_genesis", "is_island_scenario", "sharp_at_completion",
                 "all_island_evaluations_great", "final_island_evaluation_great",
                 "scenario_interactions_clear"):
        _bool(getattr(facts, name))
    for name in ("front_skill_count", "speed_skill_count", "speed", "stamina",
                 "g1_wins", "fans", "guts", "middle_skill_count", "long_skill_count"):
        _at_least(getattr(facts, name), 0)
    used = facts.scenario_evolutions_used
    if used is not None and (type(used) is not int or not 0 <= used <= 2):
        raise ValueError("scenario_evolutions_used must be 0..2 or None")


def eligible(evolved_id: str, facts: Facts) -> Eligibility:
    """Evaluate modeled eligibility from a partial, upstream-verified snapshot.

    Recognized ID and declared Facts fields are validated before evaluation:
    malformed field values raise ValueError; an unsupported string ID raises
    KeyError. This does not promise exception handling for arbitrary hostile
    Mapping implementations. Missing possession is unknown, never a hint.
    A confirmed target without confirmed original is already_evolved; both
    confirmed together are a conflict and return unknown. No state is changed.
    """
    if type(evolved_id) is not str:
        raise ValueError("evolved_id must be a string")
    rule = RULES[evolved_id]
    _validate(facts)
    original = None if facts.owned is None else facts.owned.get(rule.original_id)
    target = None if facts.owned is None else facts.owned.get(rule.evolved_id)
    if target is True:
        return Eligibility.UNKNOWN if original is True else Eligibility.ALREADY_EVOLVED
    target_absent = None if target is None else not target
    if rule.kind == "character":
        scope = _bool(facts.is_chrono_genesis)
        if evolved_id == "113301111":
            conditions = _and(
                _or(_at_least(facts.front_skill_count, 3), _at_least(facts.speed_skill_count, 3)),
                _or(_at_least(facts.speed, 800), _at_least(facts.stamina, 600)),
            )
        else:
            conditions = _and(
                _or(_at_least(facts.g1_wins, 4), _at_least(facts.fans, 150000)),
                _or(_bool(facts.sharp_at_completion), _at_least(facts.guts, 600)),
            )
    else:
        used = facts.scenario_evolutions_used
        if used is not None and (type(used) is not int or not 0 <= used <= 2):
            raise ValueError("scenario_evolutions_used must be 0..2 or None")
        quota = None if used is None else used < 2
        scope = _and(_bool(facts.is_island_scenario), quota,
                     _bool(facts.scenario_interactions_clear))
        if evolved_id in ("411041", "411031"):
            conditions = _bool(facts.all_island_evaluations_great)
        elif evolved_id in ("411061", "411051"):
            conditions = _and(_at_least(facts.middle_skill_count, 2),
                              _bool(facts.final_island_evaluation_great))
        else:
            conditions = _and(_or(_at_least(facts.middle_skill_count, 2),
                                  _at_least(facts.long_skill_count, 2)),
                              _bool(facts.final_island_evaluation_great))
    result = _and(original, target_absent, scope, conditions)
    return {True: Eligibility.ELIGIBLE, False: Eligibility.INELIGIBLE,
            None: Eligibility.UNKNOWN}[result]
