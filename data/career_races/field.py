"""Build a seeded S11 race field from TW panels and the documented JP sample model.

Field selection/scaling follows the behavioural model in umamusume_ps,
server/app/handlers/single_mode_team.py (_field_rules through _mob_opponents).
The provenance returned with every draw identifies its empirical inputs.
"""
import json
import os
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

DISTANCE = ("short", "mile", "middle", "long")
STYLE = ("nige", "senko", "sashi", "oikomi")
STATS = ("speed", "stamina", "pow", "guts", "wiz")


class FieldUnavailable(ValueError):
    """This field cannot be assembled from the available evidence."""


@lru_cache(maxsize=4)
def _load(directory):
    with (directory / "catalog.json").open(encoding="utf-8") as stream:
        db = json.load(stream)
    if db["schema_version"] != 1:
        raise ValueError("Unknown career catalog version")
    db["_cards"] = {**db["npc_cards_jp"], **db["npc_cards_tw"]}
    rivals = defaultdict(list)
    for r in db["rivals"]:
        rivals[(r["chara_id"], r["race_program_id"])].append(r)
    db["_rivals"] = rivals
    pools = defaultdict(list)
    for n in db["npcs"].values():
        named = n["mob_id"] == 0 and n["id"] == 10 * n["chara_id"] and n["npc_group_id"] == 0
        if named and str(n["chara_id"]) not in db["_cards"]:
            continue
        if not named and not (0 < n["mob_id"] <= 8612 and 0 < n["npc_group_id"] < 50):
            continue
        for ground, col in ((1, "turf"), (2, "dirt")):
            if n["proper_ground_" + col] < (7 if named else 5):
                continue
            for dist, key in enumerate(DISTANCE, 1):
                if n["proper_distance_" + key] >= (7 if named else 4):
                    pools[ground, dist, n["npc_group_id"]].append(n)
    db["_pools"] = pools
    db["_factor_keys"] = [tuple(map(int, key.split(","))) for key in db["field_rules_jp"]["factor"]]
    return db


@lru_cache(maxsize=4096)
def _rules(directory, program, turn):
    db = _load(directory)
    rules = db["field_rules_jp"]
    k = f"{program},{turn}"
    if k in rules["factor"]:
        matched = k
    else:
        nearest = min(db["_factor_keys"], key=lambda pair: (pair[0] != program, abs(pair[1] - turn), pair))
        matched = f"{nearest[0]},{nearest[1]}"
    grade = db["programs"][str(program)]["grade"]
    named = rules["named"].get(k, {100: 7, 200: 5, 300: 3, 400: 1}.get(grade, 0))
    return matched, rules["factor"][matched], rules["skill_drop"][matched], named, k in rules["named"]


def _panel(db, row, factor, drop, rng):
    skills = db["skill_sets"][str(row["skill_set_id"])] if row["skill_set_id"] else ()
    stats = {key: max(1, round(row[key] * (base + 0.05 * rng.random())))
             for key, base in zip(STATS, factor, strict=True)}
    if drop is not None:
        count = max(0, len(skills) - drop[0] - int(rng.random() < drop[1]))
        skills = [skills[i] for i in sorted(rng.sample(range(len(skills)), count))]
    styles = [row["proper_running_style_" + key] for key in STYLE]
    return dict(stats, npc_id=row["id"], power=stats["pow"], chara_id=row["chara_id"], mob_id=row["mob_id"],
                card_id=0 if row["mob_id"] else db["_cards"].get(str(row["chara_id"]), 0),
                rarity=1, talent_level=1, proper_ground=[row["proper_ground_turf"], row["proper_ground_dirt"]],
                proper_distance=[row["proper_distance_" + key] for key in DISTANCE],
                proper_running_style=styles, running_style=styles.index(max(styles)) + 1,
                motivation=rng.randint(row["motivation_min"], row["motivation_max"]),
                skills=[s.copy() for s in skills])


def _scripted(db, chara_id, program, turn, branch_flags):
    result = {}
    for r in db["_rivals"].get((chara_id, program), ()):
        # Native accepts a chara_id even when a named scripted NPC has no playable card.
        if not r["rival_chara_id"] or r["rival_chara_id"] == chara_id:
            continue
        kind = r["condition_type"]
        if kind == 3 and r["rival_flag_id"] not in branch_flags:
            continue
        if kind not in (1, 3):
            if kind == 2 and not r["single_mode_npc_id"]:
                continue
            raise FieldUnavailable(f"Unknown scripted rival condition {r['id']}")
        row = db["npcs"][str(r["single_mode_npc_id"])]
        identity = (row["chara_id"], row["mob_id"])
        priority = (kind == 3, bool(r["turn"]), -abs(r["turn"] - turn), -r["id"])
        old = result.get(identity)
        if old and old[0] == priority and old[1:] != (row, r["frame_order"]):
            raise FieldUnavailable(f"Ambiguous scripted rival {r['id']} in program {program}")
        if old is None or priority > old[0]:
            result[identity] = (priority, row, r["frame_order"])
    return [(row, gate) for _, row, gate in result.values()]


def build_field(program_id, turn, chara_id, seed, *, data_dir=None, branch_flags=()):
    directory = Path(data_dir or os.environ.get("UMA_CAREER_RACES_DIR") or Path(__file__).parent)
    db = _load(directory)
    program = db["programs"].get(str(program_id))
    if program is None:
        raise FieldUnavailable(f"Unknown career program {program_id}")
    rules = db["field_rules_jp"]
    course = db["courses"][str(program["course_set_id"])]
    rng = random.Random(seed)
    count = program["entry_num"]
    decrease = program["entry_decrease"]
    if decrease:
        weights = rules["field_drop"].get(str(decrease))
        count = max(2, count - rng.choices(range(decrease + 1), weights)[0])
    if count < 2:
        raise FieldUnavailable(f"Invalid entry count {count} in program {program_id}")
    matched, factor, drop, named_count, exact_named = _rules(directory, program_id, turn)
    chosen = [(row, gate, True) for row, gate in _scripted(db, chara_id, program_id, turn, branch_flags)]
    named_used = {row["chara_id"] for row, _, _ in chosen if not row["mob_id"]}
    used = {row["id"] for row, _, _ in chosen}
    if chara_id in named_used or len(chosen) >= count:
        raise FieldUnavailable(f"Scripted field conflicts with entrant count/player in program {program_id}")
    ground = course["ground"]
    dist = course["geometry"]["distanceType"]
    pool = db["_pools"]
    named_needed = min(count - 1 - len(chosen), max(0, named_count - len(named_used)))
    named = [r for r in pool.get((ground, dist, 0), ()) if r["chara_id"] not in named_used and r["chara_id"] != chara_id]
    named_needed = min(named_needed, len(named))
    chosen.extend((row, 0, False) for row in rng.sample(named, named_needed))
    group_id = program["npc_group_id"]
    weights = rules["mob_groups"].get(str(group_id), {})
    available = {g: [r for r in rows if r["id"] not in used]
                 for (surface, category, g), rows in pool.items() if surface == ground and category == dist and g}
    mob_source = "jp_weights" if weights else "uniform_uncaptured_group"
    while len(chosen) < count - 1:
        groups = [g for g, candidates in available.items() if candidates]
        if not groups:
            raise FieldUnavailable(f"No evidenced mob pool for instance group {group_id} in program {program_id}")
        observed = [g for g in groups if str(g) in weights]
        if observed:
            group = rng.choices(observed, [weights[str(g)] for g in observed])[0]
        else:
            # TW program 1062 has zero dirt/sprint mobs in its JP weighted groups.
            group = rng.choice(groups)
            if weights:
                mob_source = "uniform_eligible_tw_groups"
        candidates = available[group]
        chosen.append((candidates.pop(rng.randrange(len(candidates))), 0, False))
    free = list(range(count))
    gates = {}
    for row, fixed, scripted in chosen:
        if fixed:
            if fixed - 1 not in free:
                raise FieldUnavailable(f"Unavailable fixed gate {fixed} in program {program_id}")
            free.remove(fixed - 1)
            gates[row["id"]] = fixed - 1
    rng.shuffle(free)
    player_index = free.pop()
    panels = []
    for row, _, scripted in chosen:
        index = gates[row["id"]] if row["id"] in gates else free.pop()
        panel = _panel(db, row, factor, None if scripted else drop, rng)
        panels.append(dict(panel, frame_order=index + 1, scripted=scripted))
    weather = [db["conditions"][str(i)] for i in program["weather_ids"]]
    condition = rng.choices(weather, [r["rate"] for r in weather])[0]
    return {"program_id": program_id, "race_instance_id": program["race_instance_id"],
            "course_set_id": course["id"], "time": program["time"], "season": program["season"],
            "ground_condition": condition["ground"], "weather": condition["weather"],
            "weather_row_id": condition["id"], "entry_num": count, "master_entry_num": program["entry_num"],
            "entry_decrease": decrease, "player_index": player_index,
            "opponents": sorted(panels, key=lambda p: p["frame_order"]),
            "provenance": {"panel": "TW:single_mode_npc", "scripted": "TW:single_mode_rival",
                           "weather": "TW:race_condition", "field": "JP empirical:career_field_rules",
                           "factor_and_skill_drop_key": matched, "named_count_exact_key": exact_named,
                           "mob_group_key": group_id, "mob_group_source": mob_source,
                           "field_size_source": ("fixed" if not decrease else
                                                 "jp_weights" if str(decrease) in rules["field_drop"] else "uniform_jp"),
                           "event_source": course["native"]["event_source"]}}

