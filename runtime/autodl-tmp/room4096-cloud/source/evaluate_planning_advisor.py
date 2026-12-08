"""Paired 2 x 2 evaluation for the offline six-card facility / skill policies.

Run stages in order: old, old-shop (new skill optimizer), new --sha256 HEX
--workers 6, then report --sha256 HEX. All stages resume per-seed receipts.
The two construction trajectories share one serialized opening. Each pair of
shopping policies shares one serialized final shop (or pre-shopping terminal).
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import evaluate_island_advisor as base
from evaluate_event_advisor import full_state_digest, signature, terminal

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "chrono-island-planning-v3-eval-85000"
REPORT = ROOT / "models/island-six-planning-v3-evaluation.json"
MODEL = ROOT / "models/island-six-facilities-v3.json"
V1 = "a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5"
V2 = "a5db35d282abe3da2145cf3ce808f96eb710da675d2fb4c332c5e582c255671e"
SEEDS = tuple(range(85000, 85032))
ARMS = ("old_old", "new_old", "old_new", "new_new")
PLAN = dict(seeds=list(SEEDS), deck=base.DECK, baseline=base.BASELINE, turn_sha256=V1, event_sha256=V2,
            arms=list(ARMS), training_source_range=[81000,81999], validation_source_range=[82000,82999],
            interventions="First arm label = construction, second = final shopping. Old: Practice.recommend / runner._buy_final_skills. New: frozen facility_advice / skill_advice executed through the engine. No midgame purchases.",
            pairing="Two construction paths per source from byte-identical natural opening including UUID/RNG. Two shopping paths from each construction path's identical pre-shop snapshot. Early endings retained. No reseeding, replacement, or optional stopping.",
            metric="Terminal simulator known_total including failed careers. Record score coverage separately.",
            contrasts="Within each seed: facility effect under each shop, shopping effect under each facility, each marginal main effect averaged over the other factor, joint new_new minus old_old, interaction (new_new-new_old)-(old_new-old_old).",
            inference="Arithmetic mean of 32 source-level differences, paired Student t two-sided 95% interval (df=31), signs from same differences. Comparisons are descriptive, without a multiple-comparison adjustment.")


def sha(path):
    return base.digest(path.read_bytes())


def protocol():
    WORK.mkdir(exist_ok=True)
    p = WORK / "protocol.json"
    if p.exists() and json.loads(p.read_bytes()) != PLAN:
        raise ValueError("sealed protocol differs")
    if not p.exists():
        base.save(p, PLAN)
    return sha(p)


def signatures(stage, expected):
    shared = base.baseline_files()
    for name in ("evaluate_island_advisor.py", "evaluate_event_advisor.py",
                 "practice_room/advisor/features.py", "practice_room/advisor/policy.py",
                 "practice_room/advisor/event_features.py", "practice_room/advisor/event_policy.py",
                 "practice_room/advisor/event_runner.py", "practice_room/advisor/planning_runner.py",
                 "models/island-six-v1.json", "models/island-six-events-v2.json"):
        shared[name] = sha(ROOT / name)
    if (shared["models/island-six-v1.json"], shared["models/island-six-events-v2.json"]) != (V1,V2):
        raise ValueError("V1/V2 policy drift")
    extra = {}
    if stage in ("new","report"):
        if not expected or sha(MODEL) != expected:
            raise ValueError("supply the frozen V3 facility model SHA256")
        extra["facility"] = {"model_sha256": expected, "inference_sha256": sha(ROOT/"practice_room/advisor/facility_planner.py")}
    if stage in ("old-shop","new","report"):
        extra["skill"] = sha(ROOT/"practice_room/advisor/skill_budget.py")
    return shared, extra


def freeze_function_set(*funcs):
    return signature([inspect.getsource(f) for f in funcs])


def get_keys(shared, extra):
    # A formatting change to the final report cannot invalidate simulator work.
    core = freeze_function_set(load_game, get_opening, save_snapshot, get_trajectory, check_steps, build_path)
    keys = {"old": signature([protocol(), shared, core, "old construction"])}
    if "facility" in extra:
        keys["new"] = signature([keys["old"], extra["facility"]])
    shop = freeze_function_set(buy, get_purchase)
    keys["old_purchase"] = signature([shop, "old shopping"])
    if "skill" in extra:
        keys["new_purchase"] = signature([shop, extra["skill"]])
    return keys


def receipt(path, key):
    obj = json.loads(path.read_bytes())
    if obj["key"] != key or signature(obj["row"]) != obj["row_sha256"]:
        raise ValueError(f"invalid receipt: {path}")
    return obj["row"]


def write_receipt(path, key, row):
    base.save(path, dict(key=key, row_sha256=signature(row), row=row))


def save_snapshot(path, game, game_id):
    from practice_room.core.restore import capture_practice
    base.save(path, capture_practice(game, game_id=game_id))
    return sha(path)


def get_opening(seed, create):
    from practice_room.advisor.runner import new_game
    path = WORK / f"{seed}-opening.json"
    if create and not path.exists():
        game = new_game(seed)
        if [[c["card_id"], c["level"]] for c in game.cards] != base.DECK:
            raise ValueError("unexpected deck")
        save_snapshot(path, game, f"planning-{seed}")
    return path


@lru_cache(maxsize=1)
def six_cards():
    from practice_room.content.user_island import user_island_content
    return user_island_content()


def load_game(path, seed):
    from practice_room.core.restore import restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    raw = path.read_bytes()
    game = restore_practice(json.loads(raw), game_id=f"planning-{seed}", content=six_cards(),
                            expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    if game.seed != seed or [[c["card_id"],c["level"]] for c in game.cards] != base.DECK:
        raise ValueError("wrong source or deck")
    return game, base.digest(raw)


@lru_cache(maxsize=1)
def frozen_facility(expected):
    from practice_room.advisor.facility_planner import load_facility_model
    if sha(MODEL) != expected:
        raise ValueError("facility model changed before loading")
    model = load_facility_model(MODEL)
    if sha(MODEL) != expected:
        raise ValueError("facility model changed during loading")
    return model


def check_steps(before, steps, game):
    from data import FACILITIES
    from practice_room.island import facility_choices
    selected = set(before["selected"])
    used = before["used"]
    legal_counts = []
    for step in steps:
        options = facility_choices(before["levels"], before["branches"], selected, used, before["capacity"], FACILITIES)
        if step not in options:
            raise ValueError("actual construction click did not match an executable option")
        legal_counts.append(len(options))
        used += step["cost"]
        selected.add(step["type"])
    if (game.planning or game.plan != before["prefix"]+steps or used != game.plan_used
            or used > before["capacity"] or not game.plan or selected != game.selected):
        raise ValueError("constructed plan lost prefix, capacity, or confirmation")
    return legal_counts


def build_path(seed, mode, expected, shop_path):
    from practice_room.advisor.planning_runner import advance_to_planning, apply_facility
    game, opening_sha = load_game(get_opening(seed, mode=="old"), seed)
    opening_state = full_state_digest(game)
    phases, trace = [], []
    model = frozen_facility(expected) if mode=="new" else None
    while True:
        stop = advance_to_planning(game, trace=trace)
        if stop != "facility":
            break
        before = dict(phase=game.plan_phase, turn=game.turn, levels=list(game.facilities),
                      branches=list(game.branches), capacity=game.plan_space, used=game.plan_used,
                      selected=sorted(game.selected), prefix=[dict(r) for r in game.plan])
        before["state_sha256"] = full_state_digest(game)
        before["common_trace_sha256"] = signature(trace)
        steps = apply_facility(game, mode=mode, model=model)
        legal_counts = check_steps(before,steps,game)
        phases.append(dict(**before, steps=steps, legal_counts=legal_counts, confirmed=True))
    if not ((stop=="shop" and game.final_shop and not game.done) or (stop=="done" and game.done)):
        raise ValueError("trajectory must end at final shop or an early terminal")
    store_sha = save_snapshot(shop_path, game, f"planning-{seed}")
    return dict(seed=seed, facility=mode, opening_sha256=opening_sha, opening_state_sha256=opening_state,
                shop_snapshot_sha256=store_sha, shop_state_sha256=full_state_digest(game), stop=stop,
                phases=phases, shared_trace_sha256=signature(trace), shared_decisions=len(trace),
                score_before=terminal(game), points_before=game.skill_pt, skill_count_before=len(game.skills),
                event_uuid=game._effect_event_history["episode_id"])


def get_trajectory(seed, facility, keys, expected, create):
    folder = WORK / keys[facility]
    folder.mkdir(exist_ok=True)
    path = folder / f"{seed}-trajectory.json"
    shop = folder / f"{seed}-shop.json"
    if create and not path.exists():
        write_receipt(path, keys[facility], build_path(seed, facility, expected, shop))
    row = receipt(path,keys[facility])
    if (row["seed"] != seed or row["facility"] != facility or row["shop_snapshot_sha256"] != sha(shop)
            or row["opening_sha256"] != sha(get_opening(seed, False))):
        raise ValueError("trajectory receipt does not match its snapshots")
    return row, shop


def buy(seed, shopping, shop, path):
    from practice_room.advisor.planning_runner import finish_shop
    game, from_sha = load_game(path,seed)
    if from_sha != shop["shop_snapshot_sha256"] or full_state_digest(game) != shop["shop_state_sha256"]:
        raise ValueError("shopping arms must start on identical material")
    before, owned = game.skill_pt, list(game.skills)
    advice = None
    quotes = {r["name"]:r["cost"] for r in game.skill_shop()} if not game.done else {}
    if not game.done:
        if shopping == "new":
            from practice_room.advisor.skill_budget import skill_advice
            advice = skill_advice(game)
            if full_state_digest(game) != shop["shop_state_sha256"] or advice["phase"]!="final_shop" or advice["status"]!="ready":
                raise ValueError("new shopping advice mutated or rejected the final shop")
        finish_shop(game, mode=shopping, advice=advice)
    if not game.done or game.skills[:len(owned)] != owned:
        raise ValueError("unfinished shopping or changed owned skills")
    names = list(game.skills[len(owned):])
    steps = [dict(name=n,cost=quotes[n]) for n in names]
    spent = before-game.skill_pt
    actual = terminal(game)
    gain = actual["known_total"]-shop["score_before"]["known_total"]
    if sum(r["cost"] for r in steps)!=spent or gain!=actual["known_skill"]-shop["score_before"]["known_skill"]:
        raise ValueError("purchase costs or score gain inconsistent with settlement")
    if advice is not None and (advice["known_gain"]!=gain or advice["points_before"]!=before or
            advice["points_after"]!=game.skill_pt or steps!=[dict(name=r["name"],cost=r["cost"]) for r in advice["steps"]]):
        raise ValueError("proposed purchases differ from actual engine settlement")
    return dict(seed=seed, shopping=shopping, shop_snapshot_sha256=from_sha, points_before=before,
                points_after=game.skill_pt, spent=spent, gain=gain, steps=steps, score=actual,
                unknown=advice["unknown"] if advice else [], limits=advice["limits"] if advice else [],
                shop_reached=shop["stop"]=="shop")


def get_purchase(seed, facility, shopping, keys, row, shop, create):
    key = signature([keys[facility], keys[shopping+"_purchase"], row["shop_snapshot_sha256"]])
    dest = shop.parent / f"{seed}-{shopping}-{key}.json"
    if create and not dest.exists():
        write_receipt(dest, key, buy(seed,shopping,row,shop))
    arm = receipt(dest,key)
    if arm["seed"]!=seed or arm["shop_snapshot_sha256"]!=row["shop_snapshot_sha256"] or arm["shopping"]!=shopping:
        raise ValueError("purchase receipt identity mismatch")
    return arm


def process_seed(job):
    seed, stage, keys, expected = job
    facility = "new" if stage=="new" else "old"
    row,shop = get_trajectory(seed,facility,keys,expected,create=stage!="old-shop")
    for shopping in (("old","new") if stage=="new" else ("new",) if stage=="old-shop" else ("old",)):
        get_purchase(seed,facility,shopping,keys,row,shop,True)
    return seed


def amounts(row):
    return {arm: row["arms"][arm]["score"]["known_total"] for arm in ARMS}


def contrast(values, name):
    """Return the reference and comparison values for one independent source."""
    a, b, c, d = (values[arm] for arm in ARMS)
    return {
        "facility_under_old_shop": (a,b), "facility_under_new_shop": (c,d),
        "shop_under_old_facility": (a,c), "shop_under_new_facility": (b,d),
        "facility_main": ((a+c)/2,(b+d)/2), "shop_main": ((a+b)/2,(c+d)/2),
        "joint": (a,d), "interaction": (c-a,d-b),
    }[name]


def describe_contrast(rows, name):
    from scipy.stats import t
    pairs = [contrast(amounts(row),name) for row in rows]
    values = [after-before for before,after in pairs]
    avg = statistics.mean(values)
    margin = float(t.ppf(.975,len(values)-1))*statistics.stdev(values)/math.sqrt(len(values))
    return dict(n=len(values),reference_mean=statistics.mean(x for x,_ in pairs),
                comparison_mean=statistics.mean(y for _,y in pairs),mean_difference=avg,
                paired_mean_95ci=[avg-margin,avg+margin],wins=sum(x>0 for x in values),
                ties=values.count(0),losses=sum(x<0 for x in values))


def summarize_arm(arms):
    return dict(n=len(arms),mean_known_total=statistics.mean(a["score"]["known_total"] for a in arms),
                mean_points_before=statistics.mean(a["points_before"] for a in arms),
                mean_points_spent=statistics.mean(a["spent"] for a in arms),
                mean_points_after=statistics.mean(a["points_after"] for a in arms),
                mean_known_score_purchased=statistics.mean(a["gain"] for a in arms),
                mean_skills_bought=statistics.mean(len(a["steps"]) for a in arms),
                reached_shop=sum(a["shop_reached"] for a in arms),failed=sum(a["score"]["failed"] for a in arms),
                score_unknown=sum(a["score"]["score_unknown"] for a in arms),
                ordinary_fully_verified=sum(a["score"]["ordinary_fully_verified"] for a in arms),
                episodes_with_dp_exclusions=sum(bool(a["unknown"]) for a in arms))


def compare_paths(old, new):
    for field in ("seed","opening_sha256","opening_state_sha256","event_uuid"):
        if old[field]!=new[field]:
            raise ValueError(f"construction pair differs at opening: {field}")
    old_stages={x["phase"]:x for x in old["phases"]}
    new_stages={x["phase"]:x for x in new["phases"]}
    if len(old_stages)!=len(old["phases"]) or len(new_stages)!=len(new["phases"]):
        raise ValueError("duplicate planning stage")
    different = False
    stages = []
    for phase in sorted(old_stages.keys()|new_stages.keys()):
        x,y=old_stages.get(phase),new_stages.get(phase)
        if x is None or y is None:
            if not different:
                raise ValueError("stage missing before a policy divergence")
            stages.append(dict(phase=phase,missing="old" if x is None else "new"))
            continue
        if not different and (x["state_sha256"]!=y["state_sha256"] or x["common_trace_sha256"]!=y["common_trace_sha256"]):
            raise ValueError(f"shared prefix diverged before a different construction in phase {phase}")
        a=[(s["type"],s["branch"],s["level"]) for s in x["steps"]]
        b=[(s["type"],s["branch"],s["level"]) for s in y["steps"]]
        ai=[t for t,_,_ in a]; bi=[t for t,_,_ in b]
        same_set=set(a)==set(b)
        both=set(ai)&set(bi)
        common_reordered=[i for i in ai if i in both]!=[i for i in bi if i in both]
        stages.append(dict(phase=phase,turn=x["turn"],changed=a!=b,pure_reorder=same_set and a!=b,
                           different_items=not same_set,common_types_reordered=common_reordered,
                           old_clicks=len(a),new_clicks=len(b),same_decision_state=x["state_sha256"]==y["state_sha256"]))
        different |= a!=b
    if not different and (old["shop_state_sha256"]!=new["shop_state_sha256"] or
                          old["shared_trace_sha256"]!=new["shared_trace_sha256"]):
        raise ValueError("equal construction decisions led to different terminal shops")
    return stages


def publish(keys,shared,extra):
    rows=[]
    stage_totals={}
    for seed in SEEDS:
        arms, paths = {}, {}
        for facility in ("old","new"):
            row,shop=get_trajectory(seed,facility,keys,None,False)
            paths[facility]=row
            for shopping in ("old","new"):
                arm=get_purchase(seed,facility,shopping,keys,row,shop,False)
                if arm["points_before"]!=row["points_before"] or arm["score"]["known_total"]-arm["gain"]!=row["score_before"]["known_total"]:
                    raise ValueError("purchase gain/points do not reconcile")
                arms[f"{facility}_{shopping}"]=arm
        stages=compare_paths(paths["old"],paths["new"])
        for s in stages:
            counts=stage_totals.setdefault(s["phase"],Counter())
            counts["sources"]+=1
            if "missing" in s:
                counts["missing_"+s["missing"]]+=1
                continue
            for k in ("old_clicks","new_clicks","changed","pure_reorder","different_items","common_types_reordered","same_decision_state"):
                counts[k]+=int(s[k])
        rows.append(dict(seed=seed,construction=paths,stage_comparison=stages,arms=arms))
    contrasts=("facility_under_old_shop","facility_under_new_shop","shop_under_old_facility","shop_under_new_facility",
               "facility_main","shop_main","joint","interaction")
    summary=dict(arms={arm:summarize_arm([r["arms"][arm] for r in rows]) for arm in ARMS},
                 contrasts={name:describe_contrast(rows,name) for name in contrasts},
                 planning_by_phase={str(k):dict(v) for k,v in sorted(stage_totals.items())},
                 sources_with_any_plan_change=sum(any(x.get("changed") for x in r["stage_comparison"]) for r in rows))
    for r in rows:
        r["contrasts"]={name:round(y-x,5) for name in contrasts for x,y in [contrast(amounts(r),name)]}
    if signatures("report",extra["facility"]["model_sha256"])!=(shared,extra):
        raise ValueError("frozen scoring inputs changed before publication")
    final=dict(protocol=PLAN,protocol_sha256=protocol(),evaluator_sha256=sha(Path(__file__)),
               shared_file_sha256=shared,facility=extra["facility"],skill_advisor_sha256=extra["skill"],
               receipt_keys=keys,score_definition="Practice.score_breakdown().known_total; unknown skill components retained",
               summary=summary,source_pairs=rows)
    base.save(REPORT,final)
    print("Published",REPORT,"SHA256",sha(REPORT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("plan","old","old-shop","new","report"))
    parser.add_argument("--workers",type=int,choices=range(1,7),default=3)
    parser.add_argument("--sha256",help="frozen V3 facility weights")
    args=parser.parse_args()
    p=protocol()
    if args.stage=="plan":
        print("Frozen protocol",p,WORK); return
    if args.workers>3 and (not args.sha256 or sha(MODEL)!=args.sha256):
        parser.error("extra workers require frozen V3 weights")
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    os.environ.update(PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1")
    shared,extra=signatures(args.stage,args.sha256)
    keys=get_keys(shared,extra)
    if args.stage=="report":
        publish(keys,shared,extra); return
    if args.stage=="new":
        for seed in SEEDS:
            row,shop=get_trajectory(seed,"old",keys,None,False)
            for skill in ("old","new"):
                get_purchase(seed,"old",skill,keys,row,shop,False)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(process_seed,(seed,args.stage,keys,args.sha256)) for seed in SEEDS]
        for n,job in enumerate(as_completed(jobs),1):
            job.result()
            if n%4==0: print(f"{args.stage}: {n}/{len(jobs)} receipts",flush=True)
    if signatures(args.stage,args.sha256)!=(shared,extra):
        raise RuntimeError("simulation inputs changed during run")


if __name__=="__main__":
    main()

