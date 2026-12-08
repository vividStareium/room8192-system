"""JP reference payouts for actual TW programs. Values are raw internal gains.

Reference: umamusume_ps (AGPL-3.0), single_mode_team._race_reward_for,
_goal_race_reward, _post_race_amounts, _fan_gain_for_race and Pioneer.race_points.
"""
from math import isfinite


def checked_finish(request, result):
    """A corrupt, truncated or wrong-course receipt must abort Practice.step."""
    n = len(request["horses"])
    ranks = result["ranks"]
    times = result["times"]
    player = result["player_index"]
    if (n < 2 or type(player) is not int or not 0 <= player < n
            or player != request["player_index"]
            or any(type(result[key]) is not int or result[key] != request[key]
                   for key in ("course_set_id", "race_instance_id", "seed"))
            or len(ranks) != n or any(type(rank) is not int for rank in ranks)
            or sorted(ranks) != list(range(1, n + 1))
            or type(result["rank"]) is not int or result["rank"] != ranks[player]
            or len(times) != n or any(type(t) not in (int, float) or not isfinite(t) or t <= 0
                                       for t in times)):
        raise ValueError("invalid native career race finish")
    return result["rank"]


def scale_reward(base, deck_percent, scenario_percent):
    return (base * (100 + deck_percent) // 100) * (100 + scenario_percent) // 100


def reward_amounts(rules, grade, rank, *, goal, finals_round=0, deck_percent=0,
                   scenario_percent=0):
    if type(rank) is not int or rank < 1:
        raise ValueError("missing or invalid race rank")
    if finals_round:
        stat, sp = rules["finals"][str(finals_round)]
        if rank >= 6:
            stat, sp = 1, max(10, sp - 10)
        elif rank >= 4:
            stat, sp = max(1, stat // 2), max(10, sp - 5)
        count = 5
    elif goal:
        stat = rules["goal_base"][str(grade)][0]
        sp = rules["jp_goal_sp"]
        stat = max(1, stat - (rank - 1)) if rank <= 3 else 1
        if rank >= 4:
            sp = max(10, sp - 10)
        count = 5
    else:
        bucket = "win" if rank == 1 else "solid" if rank <= 5 else "defeat"
        stats, points = rules["voluntary"][bucket]
        column = 0 if grade == 100 else 1 if grade in (200, 300) else 2
        stat, sp, count = stats[column], points[column], 1
    return dict(stat_count=count, base_stat_each=stat, base_skill_points=sp,
                stat_each=scale_reward(stat, deck_percent, scenario_percent),
                skill_points=scale_reward(sp, deck_percent, scenario_percent),
                deck_percent=deck_percent, scenario_percent=scenario_percent)


def fan_gain(base, bonus, hot_topic):
    # Banker's rounding of the exact percentage, then apply condition 9.
    whole, remainder = divmod(base * (100 + bonus), 100)
    rounded = whole + int(remainder > 50 or (remainder == 50 and whole % 2))
    return rounded * 120 // 100 if hot_topic else rounded
