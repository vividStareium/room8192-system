"""Taiwan S11 career calendar for Chrono Genesis and single-result race settlement."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from .settlement import checked_finish, fan_gain, reward_amounts

CARD_ID = 113301
GROUND = {1: "草地", 2: "沙地"}
URA = {74: "ura_qualifier", 76: "ura_semifinal", 78: "ura_final"}
RANK_SOURCE = "native_career_field"


@dataclass(frozen=True, slots=True)
class Program:
    id: int
    name: str
    instance_id: int
    race_id: int
    course_id: int
    track_id: int
    ground: int
    distance: int
    grade: int
    fan_set: int
    required_fans: int
    entry_num: int

    @property
    def category(self):
        if self.distance <= 1400:
            return "短距离"
        if self.distance <= 1800:
            return "一哩"
        return "中距离" if self.distance <= 2400 else "长距离"


class Calendar:
    """Indexes live in the process cache, outside the rollback/pickle state of Practice."""

    def __init__(self, races, characters):
        def index(table, key="id"):
            return {row[key]: row for row in races[table]}

        scene = index("scenarios")[11]
        self.turns = {row["turn"]: row for row in races["turns"]
                      if row["turn_set_id"] == scene["turn_set_id"]}
        if sorted(self.turns) != list(range(1, 79)):
            raise ValueError("incomplete TW Island calendar")
        card, = (row for row in characters if row["card_id"] == CARD_ID)
        route, = (row for row in races["routes"] if row["id"] in card["route_ids"]
                  and row["scenario_id"] in (0, 11) and row["chara_id"] == card["chara_id"])
        groups = {row["group_id"] for row in races["scenario_groups"] if row["scenario_id"] == 11}
        self.goals = {}
        for row in races["route_races"]:
            if row["race_set_id"] == route["race_set_id"] and row["scenario_group_id"] in groups:
                if row["turn"] in self.goals or row["condition_type"] not in (1, 9):
                    raise ValueError("ambiguous or unsupported Chrono route condition")
                self.goals[row["turn"]] = row
        instances, definitions, courses = map(index, ("race_instances", "race_data", "race_course_sets"))
        names = index("race_names", "race_instance_id")
        self.programs = {}
        slots = defaultdict(list)
        variants = {}
        for p in races["programs"]:
            pid = p["id"]
            inst = instances[p["race_instance_id"]]
            race = definitions[inst["race_id"]]
            course = courses[race["course_set"]]
            self.programs[pid] = Program(
                pid, names[inst["id"]]["name_zh_tw"], inst["id"], race["id"], course["id"],
                course["race_track_id"], course["ground"], course["distance"], race["grade"],
                p["fan_set_id"], p["need_fan_count"], race["entry_num"])
            if p["base_program_id"] == 0:
                slots[p["month"], p["half"], p["race_permission"]].append(pid)
            elif p["random_group_id"]:
                variants[p["random_group_id"], p["base_program_id"]] = pid
        self.optional = {}
        permissions = {1: (1,), 2: (2, 3), 3: (3, 4)}
        for turn, row in self.turns.items():
            if turn in self.goals or not row["race_entry_type"] or row["year"] not in permissions:
                self.optional[turn] = ()
                continue
            group = {45: 10104, 69: 10103}.get(turn)
            self.optional[turn] = tuple(sorted(
                variants.get((group, pid), pid)
                for perm in permissions[row["year"]] for pid in slots[row["month"], row["half"], perm]))
        self.first_fans = {row["fan_set_id"]: row["fan_count"] for row in races["fan_count_sets"]
                           if row["order"] == 1}

    def ura_program(self, game, ids):
        # JP reference _best_ground_category / _group_race_for_turn. Category ties
        # use aptitude, then history order. Venue draw is independent of Practice RNG.
        counts = Counter()
        for record in game.race_results:
            if record["participated"]:
                p = self.programs[record["program_id"]]
                counts[p.ground, p.category] += 1
        if not counts:
            raise ValueError("URA requires preceding race history")
        def strength(pair):
            ground, category = pair
            return (counts[pair], "GFEDCBAS".index(game.aptitudes[category]),
                    "GFEDCBAS".index(game.aptitudes[GROUND[ground]]))
        ground, category = max(counts, key=strength)
        by_category = [self.programs[i] for i in ids if self.programs[i].category == category]
        pool = [p for p in by_category if p.ground == ground] or by_category
        if not pool:
            raise ValueError("no URA program for race history category")
        return Random((game.turn << 16) ^ (CARD_ID // 100)).choice(pool)


@lru_cache(maxsize=1)
def calendar():
    from practice_room.tw_data import get_tw_data
    data = get_tw_data().data
    return Calendar(data["races"], data["characters"])


def optional_program_ids(game):
    cal = calendar()
    ids = cal.optional[game.turn]
    if not ids or not game.fans_complete:
        return ()
    won_maiden = any(r.get("grade") in (800, 900) and r["rank"] == 1
                     for r in game.race_results)
    return tuple(pid for pid in ids if cal.programs[pid].required_fans <= game.fans_estimate
                 and ((cal.programs[pid].grade == 800) != won_maiden)
                 and cal.programs[pid].grade != 900)


def _choose(game, race_id):
    import optional_races
    cal = calendar()
    route = cal.goals.get(game.turn)
    if route is not None:
        if race_id is not None:
            raise ValueError("forced race cannot be overridden")
        ids = route["verified_program_ids"]
        if game.turn in URA:
            for turn in URA:
                if turn < game.turn and not any(
                    r["turn"] == turn and r.get("ura_qualification") == "qualified"
                    and r["rank"] == 1 for r in game.race_results
                ):
                    raise ValueError("missing prior URA qualification")
            program = cal.ura_program(game, ids)
        else:
            pid, = ids
            program = cal.programs[pid]
        return program, route
    ids = optional_program_ids(game)
    if not ids:
        raise ValueError("no eligible voluntary race")
    if race_id is None:
        # The generic legal race action chooses among eligible programs. Freeze
        # the choice across previews and retries without advancing the policy RNG.
        pid = Random(f"career-option:{game.seed}:{game.turn}").choice(ids)
    else:
        pid = optional_races.program_id(race_id)
        if pid not in ids:
            raise ValueError("program is ineligible on this turn")
    return cal.programs[pid], None


def _native_finish(game, program):
    from . import native_career
    seed = game.rng.getrandbits(31)
    request = native_career.build_request(game, program.id, seed=seed)
    if (request["course_set_id"] != program.course_id or request["race_instance_id"] != program.instance_id
            or request["program_id"] != program.id or request["seed"] != seed
            or not 2 <= len(request["horses"]) <= program.entry_num):
        raise ValueError("native request does not match the selected program and field")
    result = native_career.simulate_race(request)
    rank = checked_finish(request, result)
    diagnostics = result["skill_scaling_diagnostics"]
    if not isinstance(diagnostics, list) or any(
        not isinstance(row, dict) or type(row.get("horse_index")) is not int
        or not 0 <= row["horse_index"] < len(result["ranks"]) for row in diagnostics
    ):
        raise ValueError("invalid native skill scaling diagnostics")
    return rank, dict(seed=seed, player_index=result["player_index"], field_size=len(result["ranks"]),
                      ranks=list(result["ranks"]), times=list(result["times"]),
                      skill_scaling_diagnostics=deepcopy(diagnostics))


def run_career_race(game, *, race_id=None):
    """Called inside Practice.step's transaction. Return the sole history record."""
    import optional_races
    from practice_room.tw_data import get_tw_data
    if any(r["turn"] == game.turn for r in game.race_results):
        raise ValueError("career race already settled")
    program, route = _choose(game, race_id)
    turn = game.turn
    finals = route["race_type"] if turn in URA else 0
    goal = None
    if route and not finals:
        goal, = (r for r in game.goal_results if r["turn"] == turn and r["status"] == "pending")
    if not game.fans_complete:
        raise ValueError("cannot resolve fan gate with incomplete fan balance")
    qualified = game.fans_estimate >= program.required_fans
    row = dict(turn=turn, key=URA.get(turn) if goal is None else goal["key"], stage=game.ura_stage,
               race_id=None if route else optional_races.public_id(program.id), program_id=program.id,
               race_instance_id=program.instance_id, course_set_id=program.course_id, grade=program.grade,
               name=program.name, required_fans=program.required_fans, fan_qualification=qualified,
               participated=qualified, rank=None, rank_source=None, fans_estimate_before=game.fans_estimate)
    if not qualified:
        if goal is None:
            raise ValueError("fan requirement not met")
        goal.update(participated=False, rank=None, rank_source=None, status="failed", missing="fan_requirement")
        row.update(reward_status="no_entry", failure_reason="fan_requirement",
                   fans_estimate_after=game.fans_estimate, pioneer_points=0,
                   fans_complete_after=True, fans=dict(gain=0), reward=dict(stat_gains=[0]*5, skill_points=0))
        game.failed = True
        game.race_results.append(row)
        return row

    rank, receipt = _native_finish(game, program)
    row.update(rank=rank, rank_source=RANK_SOURCE, native=receipt)
    target = route["condition_value_1"] if route else 0
    passed = not target or rank <= target
    if goal is not None:
        goal.update(participated=True, rank=rank, rank_source=RANK_SOURCE, program_id=program.id,
                    status="passed" if passed else "failed", missing=None)
        game.passed = sum(r["status"] == "passed" for r in game.goal_results)
    if finals:
        row.update(ura_prior_qualification="known_pass", ura_qualification="qualified" if passed else "not_qualified")
    row.update(required_rank=target or None, failure_reason=None if passed else "placement")
    game.failed = not passed
    config = get_tw_data().config["game_mechanics"]
    rules = config["races"]
    card_fans = sum(card["fans"] for card in game.cards)
    base_fans = rules["fan_sets"][str(program.fan_set)][str(rank)]
    hot_topic = bool(game.conditions.intersection({9, "注目株", "瞩目新星", "矚目新星"}))
    gain = fan_gain(base_fans, card_fans, hot_topic)
    game.fans_estimate += gain
    row.update(fans=dict(base=base_fans, fan_set_id=program.fan_set, bonus_percent=card_fans,
                         gain=gain, hot_topic=hot_topic, status="tw_mdb_jp_formula"),
               fans_estimate_after=game.fans_estimate, fans_complete_after=True)
    reward = reward_amounts(rules, program.grade, rank, goal=bool(route), finals_round=finals,
                            deck_percent=sum(card["race"] for card in game.cards))
    if not passed:
        # Team placement_failed skips the goal-complete story and its payout.
        reward.update(stat_each=0, skill_points=0, stat_count=0)
    indexes = list(range(5)) if reward["stat_count"] == 5 else (
        [game.rng.randrange(5)] if reward["stat_count"] and reward["stat_each"] else [])
    gains = [reward["stat_each"] if i in indexes else 0 for i in range(5)]
    before = game.display_stats
    if indexes:
        game.add_stats(gains)
    reward.update(stat_indexes=indexes, stat_gains=gains,
                  displayed_gains=[a-b for a,b in zip(game.display_stats, before)])
    game.skill_pt += reward["skill_points"]
    row.update(reward=reward, reward_status="settled" if passed else "failed_goal", pioneer_points=0)
    if passed and not finals:
        from practice_room.tw_island import race_points
        previous = game.pioneer
        game.add_pioneer(race_points(game, goal=bool(route)))
        row["pioneer_points"] = game.pioneer - previous
    game.race_results.append(row)
    game._record_chrono_hidden_race(row)
    if route is None:
        bucket = "win" if rank == 1 else "solid" if rank <= 5 else "defeat"
        fixed, variable = rules["voluntary_energy"][bucket]
        game.pending_events.append(dict(
            title=f"{program.name} · 赛后选择", kind="career_race_energy", category="比赛后事件",
            race_turn=turn, race_id=row["race_id"], race_rank=rank,
            choices=[dict(label="稳健应对", effect=dict(hp=fixed)),
                     dict(label="尝试另一种应对", effect={}, outcome_kind="random",
                          outcomes=[dict(label=f"体力{hp}", effect=dict(hp=hp), probability=0.5)
                                    for hp in variable])]))
    return row
