"""S11 construction quotes shared by the Practice API and policy previews."""
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

from practice_room.tw_kernel import rules


def facility_choices(levels, branches, selected, plan_used, plan_space, labels):
    from practice_room.tw_island import facility_choices as quotes
    board = SimpleNamespace(facilities=levels, branches=branches, selected=selected,
                            plan_used=plan_used, plan_space=plan_space, planning=True)
    return quotes(board, labels)


@cache
def _thresholds_by_capacity():
    """Legacy advisor input contains only capacity. Verify it identifies both bounds."""
    out = {0: (0, 0)}
    master = rules()
    for (deck, _), row in master.plans.items():
        capacity, remainder = divmod(row['target_pt'], 100)
        bounds = tuple(sorted(master.thresholds[deck, row['check_point_turn']]))
        if remainder or len(bounds) != 2 or out.setdefault(capacity, bounds) != bounds:
            raise ValueError('ambiguous planning capacity for advisor preview')
    return out


def construction_threshold(plan_space, *, full):
    return _thresholds_by_capacity()[plan_space][int(full)]


def build_choices(plan, plan_space, *, full):
    if full:
        yield from plan
        return
    limit = construction_threshold(plan_space, full=False)
    total = 0
    for row in plan:
        total += row['cost'] * 100
        if total > limit:
            break
        yield row


@dataclass(frozen=True)
class Evaluation:
    great: bool
    stat_each: int
    skill_points: int
    hp_gain: int
    bonuses: tuple[int, int, int]
    raise_training_counts: bool


def evaluate(phase, pioneer, plan_space, *, status_table=None, point_table=None, bonus_table=None):
    """Calculate a checkpoint from compiled master and reference event rows."""
    from practice_room.tw_island import _calendar
    target = 100 * plan_space
    great = pioneer >= target
    state = 2 if great else 1
    reward = _calendar()[2][phase, state]
    rate, cap = rules().overflow[phase]
    bonuses = tuple(rules().evaluations.get((phase, state, effect), 0)
                    for effect in (200, 204, 202))
    return Evaluation(great, reward['all_stats'], reward['skill_points'],
                      min(cap, max(0, pioneer - target) * rate // 1000), bonuses,
                      great and phase in (2, 4))
