"""Offline Chrono Genesis goal races; source model, not live-game rules.

GameWith: https://gamewith.jp/uma-musume/article/show/502422
Game8: https://game8.jp/umamusume/697314
URA practice stages are implemented in engine.py; Taiwan Island eligibility
and reward accuracy, scenario-specific applicability, HP and unlisted branches
remain unknown. First place here is a practice assumption, not race simulation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Goal:
    key: str
    turn: int
    name: str
    max_rank: int | None  # None means participation, not an 18th-place threshold.
    distance: int
    min_fans: int | None  # None means unverified, not zero.


GOALS = (
    Goal('debut', 12, '闪耀出道战', None, 1800, None),
    Goal('hanshin_jf', 23, '阪神新手级赛马娘赛', 5, 1600, 1000),
    Goal('oka_sho', 31, '樱花赏', 5, 1600, 4500),
    Goal('oaks', 34, '奥克斯', 5, 2400, 6000),
    Goal('shuka_sho', 44, '秋华赏', 1, 2000, 7500),
    Goal('osaka_hai', 54, '大阪杯', 3, 2000, 20000),
    Goal('takarazuka', 60, '宝冢纪念', 1, 2200, 20000),
    Goal('tenno_autumn', 68, '天皇赏（秋）', 3, 2000, 20000),
    Goal('arima', 72, '有马纪念', 1, 2500, 25000),
)
_GOALS = {goal.key: goal for goal in GOALS}
URA_STATUS = 'unknown: URA练习阶段已实现；台服无人岛资格和奖励准确性未知'
CONFLICTS = {key: {'gamewith': 75, 'game8': 85}
             for key in ('oka_sho', 'oaks', 'tenno_autumn')}
_HINTS = {'oka_sho': ('先行コーナー◯', 3),
          'oaks': ('みなぎる闘志', 3),
          'tenno_autumn': ('さらなる高みへ', 3),
          'arima': ('アグレッシブ', 1)}


def goal_rule(key: str) -> Goal | None:
    """Resolve a legacy race identity independently of the trigger turn."""
    return _GOALS.get(key)


def _rank(rank):
    if type(rank) is not int or rank < 1:
        raise ValueError('rank must be a positive integer')
    return rank


def goal_met(key, rank=None, *, participated=None):
    """True/False or None; a valid finish rank is evidence of participation."""
    if participated is not None and type(participated) is not bool:
        raise ValueError('participated must be bool or None')
    if rank is not None:
        _rank(rank)
    if participated is False:
        if rank is not None:
            raise ValueError('rank conflicts with non-participation')
        return False
    goal = _GOALS.get(key)
    if goal is None:
        return None
    if participated is None and rank is None:
        return None
    if goal.max_rank is None:
        return True
    return None if rank is None else rank <= goal.max_rank


def fan_qualified(key, fans=None):
    """Only the sourced fan-count requirement; not full race eligibility.

    None means unknown race, fan count, or threshold. The debut threshold is
    unlisted on the source page; scenario-specific applicability is unverified.
    """
    if fans is not None and (type(fans) is not int or fans < 0):
        raise ValueError('fans must be a nonnegative integer or None')
    goal = _GOALS.get(key)
    if goal is None or goal.min_fans is None or fans is None:
        return None
    return fans >= goal.min_fans


@dataclass(frozen=True)
class Reward:
    status: str  # known, partial, conflict, source_selected, unknown
    stat_count: int | None
    stat_each: int | None
    skill_points: int | None
    npc_bond: int | None
    hint: tuple[str, int] | None
    source: str | None
    note: str = ''


def post_race_reward(key, rank, *, conflict_source=None):
    """Describe only sourced event effects; None fields are unknown where noted.

    For debut the three random stats are not sampled. A missing hint on a
    documented branch means no hint is listed, not proof it cannot occur.
    No support race bonus or scenario modifier is included.
    """
    _rank(rank)
    if conflict_source not in (None, 'gamewith', 'game8'):
        raise ValueError('unknown conflict source')
    if key not in _GOALS:
        return Reward('unknown', None, None, None, None, None, None, 'unknown race')
    if key == 'debut':
        return Reward('known', 3, 3 if rank == 1 else 2 if rank == 2 else 1,
                      30, 4, None, 'gamewith', 'random three distinct stats; identity unknown')
    if key in ('shuka_sho', 'takarazuka', 'arima') and rank != 1:
        return Reward('unknown', None, None, None, None, None, None, 'rank branch not listed')
    if key in ('osaka_hai', 'tenno_autumn') and rank > 3:
        return Reward('unknown', None, None, None, None, None, None, 'rank branch not listed')
    points = 45
    source = 'gamewith'
    note = 'no hint listed; additional effects unverified'
    if key in ('hanshin_jf', 'oka_sho', 'oaks') and rank >= 3:
        points = None
        note = 'skill points 35 or 45; branch condition unknown'
    elif key in CONFLICTS and rank == 1:
        points = CONFLICTS[key].get(conflict_source)
        source = conflict_source
        note = 'source conflict: gamewith 75, game8 85; ' + (
            'unresolved' if conflict_source is None else 'explicit source-specific selection')
    status = (('conflict' if conflict_source is None else 'source_selected')
              if key in CONFLICTS and rank == 1
              else 'partial' if points is None else 'known')
    return Reward(status, 5,
                  3 if rank == 1 else 2 if rank == 2 else 1,
                  points, 4, _HINTS.get(key) if rank == 1 else None, source, note)


# Community first-place base fans, not the eventual randomized fan gain.
# Goal races: Game8 character page; later G1s and URA: VIP community table.
# https://game8.jp/umamusume/697314
# https://wikiwiki.jp/vip_umamusu/稼ぎ
# Debut 700 is a generic debut reference from VIP, not verified specifically
# for this character and Taiwan scenario.
_FIRST_FANS = {
    'debut': 700, 'hanshin_jf': 6500, 'oka_sho': 10500,
    'oaks': 11000, 'shuka_sho': 10000, 'osaka_hai': 13500,
    'takarazuka': 15000, 'tenno_autumn': 15000, 'arima': 30000,
    'ura_qualifier': 7000, 'ura_semifinal': 10000, 'ura_final': 30000,
}
FAN_SOURCES = ('https://game8.jp/umamusume/697314',
               'https://wikiwiki.jp/vip_umamusu/稼ぎ',
               'https://gamewith.jp/uma-musume/article/show/274990',
               'https://gamewith.jp/uma-musume/article/show/261535')
REWARD_SOURCES = {'gamewith': 'https://gamewith.jp/uma-musume/article/show/502422',
                  'game8': 'https://game8.jp/umamusume/697314'}


@dataclass(frozen=True)
class UraRace:
    key: str
    name: str
    order: int
    required_rank: int
    base_fans: int
    stat_each_reference: int
    skill_points_reference: int
    note: str


# Qualifier and semifinal values are community references. The 10/80 final
# branch is from UAF, not verified for Island; URA-scenario special 20/150
# requires its own conditions and is not interchangeable. No ending included.
URA_RACES = (
    UraRace('ura_qualifier', 'URA预赛', 1, 1, 7000, 10, 40, '跨剧本参考；无人岛适用性未核验'),
    UraRace('ura_semifinal', 'URA半决赛', 2, 1, 10000, 10, 60, '跨剧本参考；无人岛适用性未核验'),
    UraRace('ura_final', 'URA决赛', 3, 1, 30000, 10, 80, 'UAF普通分支参考；无人岛及其他特殊分支未知'),
)
URA_REFERENCE_SOURCES = (
    'https://wikiwiki.jp/vip_umamusu/U.A.F.%20Ready%20GO%21%20%EF%BD%9E%E3%82%A2%E3%82%B9%E3%83%AA%E3%83%BC%E3%83%88%E3%81%AE%E3%82%AD%E3%83%A9%E3%83%A1%E3%82%AD%EF%BD%9E',
    'https://game8.jp/umamusume/423876',
)


@dataclass(frozen=True)
class FanEstimate:
    base: int | None
    bonus_percent: int
    sample_estimate: int | None
    reference_low: int | None
    reference_high: int | None
    status: str
    note: str
    sources: tuple[str, ...] = ()
    exact_for_tw_evolution: bool = False
    missing: tuple[str, ...] = ('TW scenario applicability', 'complete bonus inputs',
                               'random distribution and rounding')


def _bonuses(values):
    values = tuple(values)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError('bonuses must be nonnegative integer percentage points')
    return sum(values)


def first_place_fans(key, card_bonus_percent=(), *, other_bonus_percent=0):
    """First-place practice estimate, not an observed or exact expectation.

    All percentage points add. User-provided 1.05395 is a sample estimate,
    not a known distribution; floor(base*(1+bonus)*1.05395) is a practice
    approximation and not E[floor(X)]. Bounds use observed 1.00..1.09 only,
    not guaranteed support. Unspecified other bonuses are assumed zero.
    """
    bonus = _bonuses(card_bonus_percent) + _bonuses((other_bonus_percent,))
    base = _FIRST_FANS.get(key)
    if base is None:
        return FanEstimate(None, bonus, None, None, None, 'unknown',
                           'race identity or base fans unknown; no fixed optional-race value')
    factor = base * (100 + bonus)
    # Game8 identifies the character's early goal-race bases. VIP lists the
    # generic debut, later G1 and all three URA first-place bases.
    base_source = FAN_SOURCES[0] if key in ('hanshin_jf', 'oka_sho', 'oaks', 'shuka_sho') else FAN_SOURCES[1]
    return FanEstimate(base, bonus, factor * 105395 // 10000000,
                       factor // 100, factor * 109 // 10000, 'sample_estimate',
                       '1.05395 user-provided sample estimate; floor is practice approximation; '
                       'true distribution and true expectation unknown; other bonuses assumed as supplied',
                       (base_source, FAN_SOURCES[2], FAN_SOURCES[3]))


@dataclass(frozen=True)
class FirstPlaceReward:
    key: str
    status: str
    stat_count: int | None
    stat_each: int | None
    skill_points: int | None
    npc_bond: int | None
    hint: tuple[str, int] | None
    source: str | None
    note: str
    base_source_status: str
    calculation_status: str


def first_place_reward(key, card_race_bonus_percent=(), *, other_race_bonus_percent=0,
                       conflict_source=None):
    """One post-race event only, never add a generic event on top.

    Conflicts remain unresolved unless a source is explicitly selected; a
    selection is source-specific and does not resolve the underlying conflict.
    Bonus floor is an uncertain community-based approximation. NPC bond and
    hint are not multiplied. base_source_status and calculation_status are
    separate from the overall status, which never asserts calculated certainty.
    URA reference events exclude scenario ending and carry unverified scope.
    """
    bonus = _bonuses(card_race_bonus_percent) + _bonuses((other_race_bonus_percent,))
    if conflict_source not in (None, 'gamewith', 'game8'):
        raise ValueError('unknown conflict source')
    scale = lambda value: None if value is None else value * (100 + bonus) // 100
    ura = next((race for race in URA_RACES if race.key == key), None)
    if ura is not None:
        return FirstPlaceReward(key, 'approximate', 5, scale(ura.stat_each_reference),
                                scale(ura.skill_points_reference), None, None,
                                'UAF community reference', ura.note + '；不含剧本结局及特殊分支；加成与向下取整为未核验近似',
                                'reference_unverified', 'approximate')
    reward = post_race_reward(key, 1, conflict_source=conflict_source)
    if reward.status == 'unknown':
        return FirstPlaceReward(key, 'unknown', None, None, None, None, None, None, reward.note,
                                'unknown', 'unknown')
    status = reward.status if reward.status in ('conflict', 'source_selected') else 'approximate'
    base_status = reward.status if reward.status in ('conflict', 'source_selected') else 'source_reported'
    calculation_status = 'partial_approximation' if reward.skill_points is None else 'approximate'
    return FirstPlaceReward(key, status, reward.stat_count, scale(reward.stat_each),
                            scale(reward.skill_points), reward.npc_bond, reward.hint,
                            reward.source, reward.note + '; race bonus floor approximate; '
                            'one character event only, no generic event; scenario unverified',
                            base_status, calculation_status)
