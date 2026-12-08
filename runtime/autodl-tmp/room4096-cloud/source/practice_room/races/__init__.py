"""Practice race records, rewards and fan estimates. No event queue or state writes."""

from dataclasses import asdict, dataclass

import race_rules
from practice_room.content import ContentValidationError

ASSUMED_RANK = 1
ASSUMED_RANK_SOURCE = 'user_first_assumption'


@dataclass(frozen=True, slots=True)
class ScheduledGoal:
    goal_id: str
    rule_key: str | None
    turn: int
    name: str
    result_name: str
    distance: int
    distance_type: str
    legacy_max_rank: int
    max_rank: int | None

    @property
    def key(self):
        return self.rule_key or self.goal_id

    def legacy_row(self):
        return (self.turn, self.name, self.legacy_max_rank, self.distance, self.distance_type)

    def pending(self):
        row = dict(key=self.key, turn=self.turn, name=self.result_name,
                   participated=None, rank=None, rank_source=None, status='pending', missing='尚未参加')
        if self.goal_id != self.key:
            row['goal_id'] = self.goal_id
        return row


def bind_schedule(schedule):
    bound = []
    for row in schedule['goals']:
        key = row['legacy_rule_id']
        rule = race_rules.goal_rule(key) if key is not None else None
        if key is not None and (rule is None or rule.distance != row['distance_m']
                                or (rule.max_rank or 18) != row['legacy_max_rank']):
            raise ContentValidationError(
                f"schedules.json: {schedule['id']}.{row['id']} distance or rank disagrees with race rule {key}")
        bound.append(ScheduledGoal(row['id'], key, row['turn'], row['name'],
                                    rule.name if rule else row['name'], row['distance_m'],
                                    row['distance_type'], row['legacy_max_rank'],
                                    rule.max_rank if rule else row['legacy_max_rank']))
    return tuple(bound)


def goal_result_update(key, rank, source, *, scheduled=None):
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError('rank must be a positive integer')
    if scheduled is None:
        met = race_rules.goal_met(key, rank, participated=True)
    elif scheduled.max_rank is None:
        met = True  # the legacy debut rule requires participation only
    else:
        met = None if rank is None else rank <= scheduled.max_rank
    return dict(participated=True, rank=rank, rank_source=source,
                status='unknown' if met is None else 'passed' if met else 'failed',
                missing='名次未知' if met is None else None)


def assumption_source(rank):
    return ASSUMED_RANK_SOURCE if rank == 1 else 'practice_rank_assumption'


def fan_estimate(key, rank, optional, card_fans):
    fan = race_rules.first_place_fans(key, card_fans) if rank == 1 else None
    if optional is not None and rank == 1 and optional.first_fans_base is not None:
        bonus = sum(card_fans)
        value = optional.first_fans_base * (100 + bonus) * 105395 // 10000000
        return dict(base=optional.first_fans_base, bonus_percent=bonus, sample_estimate=value,
                    status='sample_estimate', sources=list(optional.sources),
                    exact_for_tw_evolution=False,
                    missing=['TW scenario applicability', 'complete bonus inputs',
                             'random distribution and rounding'],
                    note='1.05395有限样本；向下取整为练习近似，其他加成假设为0')
    return asdict(fan) if fan is not None else dict(status='unknown', sample_estimate=None)


def first_place_reward(key, bonuses, configured_source):
    bonuses = tuple(bonuses)
    reward = race_rules.first_place_reward(key, bonuses, conflict_source=(
        None if key in race_rules.CONFLICTS else configured_source))
    data = asdict(reward)
    status = reward.status
    if status == 'conflict':
        data['unresolved_sources'] = dict(race_rules.CONFLICTS[key])
        data['source_candidates'] = {source: asdict(race_rules.first_place_reward(
            key, bonuses, conflict_source=source)) for source in ('gamewith', 'game8')}
        chosen = data['source_candidates']['gamewith']
        data.update({k: chosen[k] for k in (
            'skill_points', 'source', 'status', 'base_source_status', 'calculation_status', 'note')})
        data.update(resolution='selected', selected_by='automatic_policy',
                    source_conflict_status='unknown', legacy_configured_source=configured_source)
        status = 'source_selected'
    # Attach the inputs to the actual consumed record. A chosen reference is
    # a practice policy, not a resolution of conflicting game evidence.
    base = race_rules.first_place_reward(key, (), conflict_source=(
        data.get('source') if key in race_rules.CONFLICTS else configured_source))
    data['calculation_inputs'] = dict(
        scope='original_settlement', base_stat_each=base.stat_each, base_skill_points=base.skill_points,
        card_race_bonus_percent=sum(bonuses), other_race_bonus_percent=0,
        rounding='floor_each_stat_and_skill_points_practice_approximation',
        excludes=['npc_bond', 'hint'],
    )
    if key in race_rules.CONFLICTS:
        data['reference_selection_note'] = (
            'GameWith is an automatic replaceable practice reference, not an adjudication; '
            'the GameWith/Game8 conflict and Taiwan applicability remain unknown.')
    return reward, data, status


def reward_stats(each, indexes):
    return [each if i in indexes else 0 for i in range(5)]


def reward_indexes(count, rng):
    return list(range(5)) if count == 5 else rng.sample(range(5), count)


def optional_g1_reward(bonuses, rng):
    # Validate bonuses using the data function, without using its unknown
    # reward for '__optional__'.
    race_rules.first_place_reward('__optional__', bonuses)
    bonus = sum(bonuses)
    stat = 10 * (100 + bonus) // 100
    points = 45 * (100 + bonus) // 100
    return stat, points, rng.randrange(5)


def legacy_race_reward(goal, bonuses):
    # Game.cpp runRace: the optional-race reward is a rough approximation.
    basic_stat, basic_pt = (3, 45) if goal else (2, 30)
    multiplier = 1 + 0.01 * sum(bonuses)
    return int(multiplier * basic_stat), int(multiplier * basic_pt)
