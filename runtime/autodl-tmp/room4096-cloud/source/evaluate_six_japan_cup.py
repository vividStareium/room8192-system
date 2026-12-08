"""Replay the accepted V3 purchase receipts, then time the finished six-card horses.

Standard-library offline benchmark (launcher Python 3.14). Stages: prepare, smoke, evaluate. Only the
immutable official V3 report and TEMP snapshot copies are used. Per-product
timings and verified finish records are cached atomically in this benchmark's
own TEMP directory. The public timing API owns all race physics and mapping.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import evaluate_planning_advisor as planning
from evaluate_island_advisor import digest, save
from evaluate_event_advisor import full_state_digest, signature, terminal

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "chrono-six-japan-cup-v1-benchmark"
V3_REPORT = ROOT / "models/island-six-planning-v3-evaluation.json"
OUTPUT = ROOT / "models/island-six-japan-cup-benchmark.json"
REPORT_SHA = "22a66bb3a19629953f2f708b5df345875046d50271be5793466a4e260033e2ed"
WEIGHTS = {
    "models/island-six-v1.json": "a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5",
    "models/island-six-events-v2.json": "a5db35d282abe3da2145cf3ce808f96eb710da675d2fb4c332c5e582c255671e",
    "models/island-six-facilities-v3.json": "24915aded66cc8bc1a4c513bb00fd333c1111358fc76f7572361ae141c45c5c4",
}
SEEDS = tuple(range(85000,85032))
ARMS = ("old_old","new_old","old_new","new_new")
RACE_SEEDS = tuple(range(240001,240037))
GATE_DOMAINS = ("4a435f6761746531","4a435f6761746532")
# Independent reproduction of the two SplitMix64 Fisher-Yates draws.
EXPECTED_GATES = [6,17,15,12,7,14,1,5,4,11,16,3,9,8,18,2,13,10,2,10,16,11,14,3,12,17,1,18,15,6,8,9,4,5,7,13]
REVISION = "83b3ae13f54fceecbc69e45347176986e3cf074a"
GLOBAL_DB_SHA = "091045a8861278eaac76eeab05fb5f2aaf32c0c563232558860c86d25bb73835"
PREVIEW_SHA = "c5bc3fabeed015e8b378939d473049c3dac94bacff05f9d4ce533b5388918b81"
PREVIEW_EXE = "4f3ef400bfead322c5e8bbe2a6f952fcb10aef9726470aa48ebf891953c5d858"
QUARTER_RELEASE = {
    "practice_room/japan_cup/native/japan_cup.exe": "4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70",
    "practice_room/japan_cup/native/data_manifest.json": "45596e29dce3ddd1773dd2f052ab059accdbc1819cdc05e9671f3f1d98fb38ad",
    "practice_room/japan_cup/native/first-quarter.patch": "e4c1dd30f5cdb21633e521a9a68c5607578d49bb3f5e9746fd98fbe55860312f",
    "practice_room/japan_cup/skills.py": "eb4dffb5648f0a645f612fc2272584acd3dc342487eda1dc0398539bf8fbab83",
    "practice_room/japan_cup/timing.py": "b77a01cbade679ccfd5315ed6a2ba88019c0ea232a57f7618cc223b0736aaa79",
    "native_skill_catalog_stdout_sha256": "6135958f93344595f558af6ab06da99ca83008a54e6b30c9cb2e4493a30c232b",
    "native_skill_catalog_canonical_sha256": "8320441b298c584846126d9da1b70dea2a9e3b660e0df18d6fb4dd0e2cf25f1f",
    "installed_data/alpha_selected.json": "c8d28cec6d0a852e448b25ad8a542b52b8cc5f415ce8b53fcefbded692402962",
}
PROTOCOL = dict(quarter_window_release="203441 community-approximate first-quarter random trigger at Tokyo 2400m, not Global-verified",held_out_career_seeds=list(SEEDS),race_seeds=list(RACE_SEEDS), arms=list(ARMS), v3_report_sha256=REPORT_SHA,
                frozen_weights=WEIGHTS, timing="fixed Japan Cup, Tokyo turf 2400 m left, autumn, day, sunny, good, Senko, normal mood, 18 runners, same 17 synthetic opponent identities, 36 common race seeds; player rotated over balanced random gates",
                target="score = -mean_raw_seconds of the stable player identity chrono-genesis. This is the player's interpolated physical finish time.",
                display_clock="Player's final finish_time_scaled is a separate game-style result clock. FinishTimeCoef=1.18, followed by the upstream whole-field shift if the winner's time is outside the race-course window.",
                race_instance_id=101901,race_id=1019,race_number=11,course_id=10606,race_type=9,
                engine_revision=REVISION,player_id="chrono-genesis",preset_version="japan-cup-balanced-gates-v2",
                gate_domain_seeds=list(GATE_DOMAINS),expected_gates=EXPECTED_GATES,
                draw="Two independently shuffled 1..18 permutations in a gate RNG domain separate from the race RNG. Each gate twice per horse; remaining gates occupied by the 17 references in stable order.",
                sources=dict(physical_clock=f"https://github.com/kachi-dev/uma-race-simulator/blob/{REVISION}/src/sim/horse.rs",
                             display_adjustment=f"https://github.com/kachi-dev/uma-race-simulator/blob/{REVISION}/src/sim/field.rs"),
                limitations="One offline course, one synthetic field and a fixed panel of race seeds. The four career policies were evaluated previously for known_total, not optimized for race time. No Taiwan-server validation.",
                paired_estimate="Within each source take each product's 36-race arithmetic mean, then compare the 32 paired source means. Positive saved seconds = reference minus comparison. Two-sided paired Student t 95% interval over sources, df=31. Common race seeds are repeated conditions, not independent source episodes.",
                policies="All 128 products reconstructed from accepted V3 terminal shops and actual purchase lists. No policy is fitted or selected on the timing results.")


@lru_cache(maxsize=1)
def v3():
    raw=V3_REPORT.read_bytes()
    if digest(raw)!=REPORT_SHA or any(planning.sha(ROOT/k)!=v for k,v in WEIGHTS.items()):
        raise ValueError("V3 provenance mismatch")
    report=json.loads(raw)
    if [r["seed"] for r in report["source_pairs"]]!=list(SEEDS):
        raise ValueError("wrong V3 source population")
    return report


def result_dir(seed,arm):
    return WORK / "products" / str(seed) / arm


def verified_finish(seed,arm):
    folder=result_dir(seed,arm)
    row=json.loads((folder/"identity.json").read_bytes())
    game, actual=planning.load_game(folder/"finished.json",seed)
    expected=v3()["source_pairs"][seed-SEEDS[0]]["arms"][arm]
    if (row["source_seed"]!=seed or row["arm"]!=arm or row["v3_report_sha256"]!=REPORT_SHA
            or row["shop_snapshot_sha256"]!=expected["shop_snapshot_sha256"]
            or not game.done or actual!=row["finished_snapshot_sha256"]
            or full_state_digest(game)!=row["finished_state_sha256"]
            or terminal(game)!=expected["score"] or game.skill_pt!=expected["points_after"]):
        raise ValueError("finished product does not match its V3 receipt")
    return row, game


def prepare(job):
    seed, arm=job
    product=result_dir(seed,arm)
    product.mkdir(parents=True,exist_ok=True)
    if (product/"identity.json").exists():
        verified_finish(seed,arm)
        return
    report=v3()
    row=report["source_pairs"][seed-SEEDS[0]]
    facility=arm.split("_")[0]
    trajectory, receipt=row["construction"][facility],row["arms"][arm]
    # Staging copies are already independent binary JSON witnesses; restore
    # and buy only on detached Practice instances. Never open a room or store.
    source=planning.WORK/report["receipt_keys"][facility]/f"{seed}-shop.json"
    opening=planning.WORK/f"{seed}-opening.json"
    source_sha=planning.sha(source)
    if (source_sha!=receipt["shop_snapshot_sha256"] or source_sha!=trajectory["shop_snapshot_sha256"]
            or planning.sha(opening)!=trajectory["opening_sha256"]):
        raise ValueError("source snapshot checksum mismatch")
    game,loaded=planning.load_game(source,seed)
    if (loaded!=source_sha or full_state_digest(game)!=trajectory["shop_state_sha256"]
            or game._effect_event_history["episode_id"]!=trajectory["event_uuid"]
            or game.skill_pt!=receipt["points_before"] or len(game.skills)!=trajectory["skill_count_before"]
            or terminal(game)!=trajectory["score_before"]):
        raise ValueError("source shop state mismatch")
    before=list(game.skills)
    if (not game.final_shop or game.done or not receipt["shop_reached"]):
        raise ValueError("expected the V3 terminal shop")
    for step in receipt["steps"]:
        points=game.skill_pt
        game.buy_skill(step["name"])
        if points-game.skill_pt!=step["cost"]:
            raise ValueError("purchase cost mismatch")
    game.finish_episode()
    if (not game.done or game.skills!=before+[s["name"] for s in receipt["steps"]]
            or game.skill_pt!=receipt["points_after"] or terminal(game)!=receipt["score"]):
        raise ValueError("finished horse's terminal score or learned skills differ from V3")
    snapshot_sha=planning.save_snapshot(product/"finished.json",game,f"planning-{seed}")
    identity=dict(source_seed=seed,arm=arm,v3_report_sha256=REPORT_SHA,opening_sha256=trajectory["opening_sha256"],
                  shop_snapshot_sha256=source_sha,finished_snapshot_sha256=snapshot_sha,
                  finished_state_sha256=full_state_digest(game),purchase_list_sha256=signature(receipt["steps"]),
                  purchases=len(receipt["steps"]),known_total=receipt["score"]["known_total"],display_stats=list(game.display_stats),
                  skill_count=len(game.skills),final_skill_points=game.skill_pt)
    save(product/"identity.json",identity)
    verified_finish(seed,arm)


def parallel(func,jobs,workers):
    with ProcessPoolExecutor(workers) as pool:
        futures=[pool.submit(func,job) for job in jobs]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%16==0 or n==len(jobs):
                print(f"{func.__name__}: {n}/{len(jobs)} products",flush=True)


def runtime_files():
    folder=ROOT/"practice_room/japan_cup"
    native=folder/"native"
    # Fingerprint deployed inputs, not UI assets, Rust build directories, or unrelated products.
    paths=[folder/"timing.py",folder/"skills.py",ROOT/"skill_prices.py",ROOT/"skill_scores.py",ROOT/"evolution_rules.py"]
    manifest=native/"data_manifest.json"
    paths.extend([native/"japan_cup.exe",manifest,native/"first-quarter.patch"])
    manifest_data=json.loads(manifest.read_bytes())
    if planning.sha(native/"first-quarter.patch")!=manifest_data["community_patch"]["sha256"]:
        raise ValueError("community source patch differs from the pinned rebuild manifest")
    hashes={p.relative_to(ROOT).as_posix():planning.sha(p) for p in sorted(set(paths))}
    exe=native/"japan_cup.exe"
    if planning.sha(exe)==PREVIEW_EXE:
        raise ValueError("preview native binary excludes required skill 203441")
    proc=subprocess.run([str(exe),"--skill-catalog"],cwd=native,capture_output=True,timeout=30,check=True,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    catalog=json.loads(proc.stdout)
    if 203441 not in catalog["supported_ids"] or 203441 not in catalog["alpha_ids"]:
        raise ValueError("203441 is not in the frozen community supplement admission catalog")
    hashes["native_skill_catalog_stdout_sha256"]=digest(proc.stdout)
    hashes["native_skill_catalog_canonical_sha256"]=signature(catalog)
    installed=Path(os.environ["LOCALAPPDATA"])/"UmaLegendAgent"/"JapanCup"/REVISION/"data"
    for rel,expected in manifest_data["files"].items():
        actual=planning.sha(installed/rel)
        if actual!=expected: raise ValueError(f"offline data checksum mismatch: {rel}")
        hashes["installed_data/"+rel]=actual
    focus=json.loads((installed/"alpha_selected.json").read_bytes())["203441"]
    expected_rule="running_style==2&distance_type==3&phase_firstquarter_random==2&order_rate<=50"
    expected_effect=[dict(modifier=4000,target=1,type=31)]
    if (focus["wisdomCheck"]!=1 or len(focus["alternatives"])!=1 or
            focus["alternatives"][0]!=dict(baseDuration=12000,condition=expected_rule,effects=expected_effect,precondition="")):
        raise ValueError("installed 203441 definition differs from the pinned public reference")
    if any(hashes.get(k)!=v for k,v in QUARTER_RELEASE.items()):
        raise ValueError("installed components do not match the sealed quarter-window release")
    return hashes


def distribution(values):
    ordered=sorted(values)
    def percentile(q):
        i=(len(ordered)-1)*q
        k=math.floor(i)
        return ordered[k]+(ordered[math.ceil(i)]-ordered[k])*(i-k)
    return dict(n=len(ordered),mean=statistics.mean(ordered),median=statistics.median(ordered),
                p10=percentile(.10),p90=percentile(.90))


def clock_receipt(outcome):
    if outcome.get("status")!="ok":
        raise RuntimeError(f"race timing unavailable: {outcome.get('error_code')} {outcome.get('reason')}")
    samples=outcome["samples"]
    if [row["seed"] for row in samples]!=list(RACE_SEEDS):
        raise ValueError("unexpected race seeds or race order")
    preset=outcome["preset"]
    for key,wanted in (("race_instance_id",101901),("course_id",10606),("race_type",9),("race_id",1019),
                       ("race_number",11),("field_size",18)):
        if preset.get(key)!=wanted:
            raise ValueError(f"race preset mismatch: {key} {preset.get(key)!r}")
    for key,wanted in (("distance_m",2400),("direction","左"),("track","东京"),("surface","草"),("season","秋"),
                       ("time_of_day","白天"),("weather","晴"),("going","良"),("style_id",2),("motivation_id",3)):
        if preset.get(key)!=wanted: raise ValueError(f"unexpected course conditions: {key}")
    opponents=preset["opponents"]
    reference_ids=[x["reference_id"] for x in opponents]
    if len(reference_ids)!=17 or len(set(reference_ids))!=17:
        raise ValueError("expected 17 stable reference identities")
    expected_gates=list(range(1,19))
    frames=[1,1,2,2,3,3,4,4,5,5,6,6,7,7,7,8,8,8]
    gates=[s["gate_number"] for s in samples]
    if sorted(gates[:18])!=expected_gates or sorted(gates[18:])!=expected_gates or gates[:18]==gates[18:]:
        raise ValueError("expected two distinct complete shuffled gate blocks")
    if gates!=EXPECTED_GATES or digest(json.dumps(gates,separators=(",",":")).encode())!=preset["gate_schedule_sha256"]:
        raise ValueError("observed draw differs from the independently reproduced gate schedule")
    if preset.get("preset_id")!=PROTOCOL["preset_version"] or outcome.get("schema")!="six-card-japan-cup-timing/v2":
        raise ValueError("deprecated timing protocol")
    schedule=preset["gate_schedule"]
    if len(schedule)!=len(RACE_SEEDS) or not preset["gate_schedule_sha256"]:
        raise ValueError("incomplete gate schedule provenance")
    engine=outcome["engine"]
    if engine.get("physics_profile")!="tokyo-2400-senko-phase2-first-quarter/1":
        raise ValueError("fresh quarter-window physics profile not attested")
    if engine["native_metadata"].get("gate_domain_seeds")!=list(GATE_DOMAINS):
        raise ValueError("gate RNG is not the frozen independent domain")
    if engine["revision"]!=REVISION or engine["database_sha256"]!=GLOBAL_DB_SHA:
        raise ValueError("upstream engine/database mismatch")
    coef=engine["finish_time_coef"]
    if not math.isclose(coef,1.18,rel_tol=1e-6):
        raise ValueError("Japan Cup finish time coefficient changed")
    shifts=[]
    for row in samples:
        raw,scaled=row["raw_seconds"],row["finish_time_scaled"]
        winner_raw,winner_scaled=row["winner_physical_seconds"],row["winner_finish_seconds"]
        gate=row["gate_number"]
        if (row["player_id"]!="chrono-genesis" or type(gate) is not int or row["horse_number"]!=gate
                or row["player_index"]!=gate-1 or row["frame_number"]!=frames[gate-1]
                or type(row["rank"]) is not int or not 1<=row["rank"]<=18):
            raise ValueError("race row is not a correctly located player finish")
        drawn=schedule[row["seed"]-RACE_SEEDS[0]]
        if any(drawn[k]!=row[k] for k in ("seed","horse_number","frame_number","gate_number")):
            raise ValueError("finish row differs from scheduled draw")
        other_gates=row.get("opponent_horse_numbers",drawn.get("opponent_horse_numbers"))
        if other_gates!=[g for g in expected_gates if g!=gate]:
            raise ValueError("opponent lineup does not match the fixed insertion order")
        if not all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in (raw,scaled,winner_raw,winner_scaled)):
            raise ValueError("invalid finish times")
        shifted=winner_scaled-coef*winner_raw
        if abs(scaled-(coef*raw+shifted))>.0005:
            raise ValueError("player display time does not reconcile with the winner's field-wide shift")
        if (row["winner_number"]==row["horse_number"])!=(row["rank"]==1):
            raise ValueError("winner and player identities disagree with the finish order")
        if row["rank"]==1 and (raw!=winner_raw or scaled!=winner_scaled):
            raise ValueError("player win inconsistent with winner's finish time")
        shifts.append(shifted)
    raw_summary=distribution([r["raw_seconds"] for r in samples])
    display_summary=distribution([r["finish_time_scaled"] for r in samples])
    for field,expected in (("mean_raw_seconds",raw_summary["mean"]),("score",-raw_summary["mean"]),
                           ("mean_scaled_seconds",display_summary["mean"])):
        if not math.isclose(outcome[field],expected,abs_tol=1e-8):
            raise ValueError(f"timing summary inconsistent with player rows: {field}")
    coverage=outcome["skill_coverage"]
    if (not isinstance(coverage.get("rows"),list)
            or len(coverage["rows"])!=len(outcome["export"]["learned_skills"])):
        raise ValueError("missing per-skill coverage")
    submitted={v["id"] for v in coverage["skills"]}
    if submitted!={row["id"] for row in coverage["rows"] if row["status"] in ("global","approximate","partial")}:
        raise ValueError("submitted skill IDs do not match the coverage ledger")
    focus=[r for r in coverage["rows"] if r["id"]==203441]
    if len(focus)!=1 or focus[0]["status"]!="approximate" or 203441 not in submitted:
        raise ValueError("this cohort requires one actually submitted approximate 203441 per horse")
    return dict(raw_seconds=raw_summary,scaled_seconds=display_summary,
                shift_seconds=distribution(shifts),shifted_races=sum(abs(v)>.0005 for v in shifts))


def sample_fingerprint(samples):
    # Activation IDs are an audit set, independent of its serialization order.
    normalized=[dict(r,activation_ids=sorted(r["activation_ids"])) for r in samples]
    return signature(normalized)


def race_cache(key,seed,arm):
    return WORK/"timings"/key/f"{seed}-{arm}.json"


def race_record(key,seed,arm):
    item=json.loads(race_cache(key,seed,arm).read_bytes())
    identity=json.loads((result_dir(seed,arm)/"identity.json").read_bytes())
    if (item["contract"]!=key or item["identity"]!=identity
            or item["result_sha256"]!=signature(item["outcome"])):
        raise ValueError("stale or damaged per-product race receipt")
    return item


def run_horse(job):
    from practice_room.japan_cup.timing import evaluate_finished
    key,seed,arm,repeat=job
    target=race_cache(key,seed,arm)
    target.parent.mkdir(parents=True,exist_ok=True)
    identity,game=verified_finish(seed,arm)
    if not repeat and target.exists():
        clock_receipt(race_record(key,seed,arm)["outcome"])
        return
    outcome=evaluate_finished(game)
    metrics=clock_receipt(outcome)
    if full_state_digest(game)!=identity["finished_state_sha256"]:
        raise ValueError("timing mutated the finished product")
    export=outcome["export"]
    if (list(export["display_stats"].values())!=list(game.display_stats)
            or export["learned_skills"]!=list(game.skills) or export["aptitudes"]!=dict(game.aptitudes)):
        raise ValueError("export does not match the verified finished product")
    if outcome["engine"]["native_sha256"]!=planning.sha(ROOT/"practice_room/japan_cup/native/japan_cup.exe"):
        raise ValueError("API used a different native executable")
    row=dict(contract=key,identity=identity,outcome=outcome,metrics=metrics,result_sha256=signature(outcome),
             worker_pid=os.getpid())
    if repeat:
        prior=race_record(key,seed,arm)
        if (prior["outcome"]["export"]!=outcome["export"] or
                sample_fingerprint(prior["outcome"]["samples"])!=sample_fingerprint(outcome["samples"]) or
                prior["outcome"]["skill_coverage"]!=outcome["skill_coverage"]):
            raise ValueError("independent second timing of the same finished product is not reproducible")
        save(target.parent/"repeat.json",dict(seed=seed,arm=arm,finished_sha256=identity["finished_snapshot_sha256"],
             method="Second fresh Python worker, independent native process, same sealed finished horse and 36 race seeds",
             worker_pids=[prior["worker_pid"],os.getpid()],
             timing_samples_sha256=sample_fingerprint(outcome["samples"]),race_count=len(outcome["samples"])))
    else:
        save(target,row)


def paired(source_means,name):
    if len(source_means)!=32: raise ValueError("incomplete fixed cohort")
    # 0.975 quantile of Student t with 31 df. Fixed experiment, stdlib deployment.
    differences=[]
    for values in source_means:
        ref,test=planning.contrast(values,name)
        differences.append(ref-test)
    mu=statistics.mean(differences)
    margin=2.039513446396408*statistics.stdev(differences)/math.sqrt(32)
    return dict(mean_seconds_saved=mu,paired_95ci=[mu-margin,mu+margin],
                faster=sum(x>0 for x in differences),same=differences.count(0),slower=sum(x<0 for x in differences))


def summarize(rows):
    names=("facility_under_old_shop","facility_under_new_shop","shop_under_old_facility","shop_under_new_facility",
           "facility_main","shop_main","joint","interaction")
    answer={}
    for metric,col in (("raw_seconds","raw_seconds"),("scaled_seconds","finish_time_scaled")):
        per_source=[{a:p["arms"][a]["metrics"][metric]["mean"] for a in ARMS} for p in rows]
        arm_metrics={}
        for a in ARMS:
            horses=[p["arms"][a] for p in rows]
            arm_metrics[a]=dict(source_means_seconds=distribution([h["metrics"][metric]["mean"] for h in horses]),
                                all_player_runs_seconds=distribution([s[col] for h in horses for s in h["samples"]]))
        answer[metric]=dict(arms=arm_metrics,comparisons={n:paired(per_source,n) for n in names})
    return answer


def coverage_summary(rows):
    from collections import Counter
    result={}
    for a in ARMS:
        statuses, skill_names = Counter(), {}
        shifted=0
        for p in rows:
            h=p["arms"][a]
            shifted+=h["metrics"]["shifted_races"]
            for row in h["skill_coverage"]["rows"]:
                status=str(row["status"])
                statuses[status]+=1
                name=row.get("name",row.get("source_name",row.get("learned_name")))
                if name:
                    skill_names.setdefault(status,Counter())[name]+=1
        result[a]=dict(learned_entries_by_status=dict(statuses),skill_names_by_status=skill_names,
                       shifted_display_rows=shifted,race_rows=len(rows)*len(RACE_SEEDS))
    return result


def conditional_skills(rows):
    # Counts of observed events, not counterfactual single-skill time effects.
    by_id={}
    for src in rows:
        for horse in src["arms"].values():
            ledger=horse["skill_coverage"]
            sent={v["id"] for v in ledger["skills"]}
            for skill in ledger["rows"]:
                fields=skill.get("per_draw_conditions",[])
                if not fields:
                    continue
                key=str(skill["id"])
                entry=by_id.setdefault(key,dict(name=skill["name"],per_draw_conditions=fields,
                    horses_by_status={},submitted_horse_runs_by_gate=[0]*18,observed_activated_runs_by_gate=[0]*18,
                    submitted_horse_runs_by_frame=[0]*8,observed_activated_runs_by_frame=[0]*8))
                status=skill["status"]
                entry["horses_by_status"][status]=entry["horses_by_status"].get(status,0)+1
                if skill["id"] not in sent:
                    continue
                for run in horse["samples"]:
                    gate,frame=run["horse_number"]-1,run["frame_number"]-1
                    active=int(skill["id"] in run["activation_ids"])
                    entry["submitted_horse_runs_by_gate"][gate]+=1
                    entry["submitted_horse_runs_by_frame"][frame]+=1
                    entry["observed_activated_runs_by_gate"][gate]+=active
                    entry["observed_activated_runs_by_frame"][frame]+=active
    return dict(axes="gate_number = running number (1..18); post_number = frame (1..8), per race",
                note="Counts use this player's recorded activation IDs. Missing condition/effect implementations and passive effects without an activation event are not measured by these counts.",
                skills=by_id)


def quarter_window_evidence(rows, arms=ARMS):
    """Check pre-sampled windows and actual player activations before release."""
    answer={}
    tolerance=.003  # Simulated metres at float32 resolution around the 1600m mark.
    for arm in arms:
        window_starts, distances, ranks = [], [], []
        horses_with_activation=0
        branches=0
        owned=0
        window_runs=0
        activation_runs=0
        no_activation_with_window=0
        example=None
        for career in rows:
            horse=career["arms"][arm]
            sent={v["id"] for v in horse["skill_coverage"]["skills"]}
            if 203441 not in sent:
                raise ValueError("career is missing the fixed 203441 supplement")
            owned+=1
            activated=False
            for race in horse["samples"]:
                observed=[x for x in race["activations"] if x["id"]==203441]
                if bool(observed)!=(203441 in race["activation_ids"]):
                    raise ValueError("203441 activation rows and IDs disagree")
                windows=[x for x in race.get("quarter_windows",[]) if x["id"]==203441]
                for x in windows:
                    lo,hi=x["random_start_m"],x["random_end_m"]
                    if not (1600-tolerance<=lo<=1690+tolerance and math.isclose(hi-lo,10,abs_tol=tolerance)):
                        raise ValueError("203441 window does not fit within the phase-2 first quarter")
                    window_starts.append(lo)
                window_runs+=bool(windows)
                no_activation_with_window+=bool(windows) and not observed
                activation_runs+=bool(observed)
                if observed:
                    activated=True
                for x in observed:
                    lo,hi=x["random_start_m"],x["random_end_m"]
                    distance,rank=x["distance_m"],x["race_position"]
                    if not (lo-tolerance<=distance<=hi+tolerance and 1<=rank<=9):
                        raise ValueError(f"203441 actual trigger outside the fixed window or order condition: {x}")
                    if not any(abs(w["random_start_m"]-lo)<=tolerance and abs(w["random_end_m"]-hi)<=tolerance for w in windows):
                        raise ValueError("activation without matching sampled window")
                    distances.append(distance); ranks.append(rank); branches+=1
                    if example is None:
                        example=dict(career_seed=career["source_seed"],race_seed=race["seed"],
                                     player_number=race["horse_number"],frame=race["frame_number"],activation=x)
            horses_with_activation+=activated
        if not branches or not window_starts:
            raise ValueError("missing real activation or window evidence")
        answer[arm]=dict(owned_and_submitted_products=owned,paired_races=owned*len(RACE_SEEDS),
                         horses_with_activation=horses_with_activation,races_with_observed_activation=activation_runs,
                         recorded_activation_events=branches,races_with_window=window_runs,
                         races_with_window_but_no_activation=no_activation_with_window,
                         window_start_range_m=[min(window_starts),max(window_starts)],
                         activation_distance_range_m=[min(distances),max(distances)],
                         rank_at_activation_range=[min(ranks),max(ranks)],example=example)
    return dict(id=203441,source_class="approximate",base_duration_encoded=12000,effect_type=31,
                modifier_encoded=4000,alpha_condition="running_style==2&distance_type==3&phase_firstquarter_random==2&order_rate<=50",
                phase_2_m=[1600,2000],first_quarter_m=[1600,1700],random_window_length_m=10,
                alpha_source="https://github.com/alpha123/uma-skill-tools/blob/8b3f5e27e939e77431679876403d3fb2f0709e2a/ActivationConditions.ts",
                statistics_by_arm=answer)


def run_timing(stage,jobs,workers):
    files=runtime_files()
    key=signature([PROTOCOL,files])
    first=jobs[0]
    prefix=WORK/"timings"/key
    # evaluate_finished can memoize native runs. A new interpreter for each check
    # ensures the repeat is an actual second set of races, not a Python cache hit.
    with ProcessPoolExecutor(1) as pool:
        pool.submit(run_horse,(key,*first,False)).result()
    if not (prefix/"repeat.json").exists():
        with ProcessPoolExecutor(1) as pool:
            pool.submit(run_horse,(key,*first,True)).result()
    first_result=race_record(key,*first)["outcome"]
    quarter_window_evidence([dict(source_seed=first[0], arms={first[1]:first_result})], (first[1],))
    if stage=="smoke":
        print("Verified first horse and identical 36-race repeat",prefix/"repeat.json",flush=True)
        return
    parallel(run_horse,[(key,s,a,False) for s,a in jobs],workers)
    if runtime_files()!=files: raise ValueError("deployed timing files changed during measurement")
    rows=[]
    template=None
    sampled_exports={}
    duplicates=0
    limitations=set()
    for s in SEEDS:
        arms={}
        for a in ARMS:
            item=race_record(key,s,a)
            o=item["outcome"]
            metrics=clock_receipt(o)
            if metrics!=item["metrics"]: raise ValueError("metric receipt mismatch")
            # The native receipt also names this particular horse's submitted skill IDs.
            engine={k:v for k,v in o["engine"].items() if k!="native_metadata"}
            scenario=dict(preset=o["preset"],engine=engine)
            if template is None: template=scenario
            if scenario!=template: raise ValueError("field/preset/engine differs across products")
            export_id=signature(o["export"])
            sample_id=sample_fingerprint(o["samples"])
            if export_id in sampled_exports:
                if sampled_exports[export_id]!=sample_id:
                    raise ValueError("identical exported horses have different race results")
                duplicates+=1
            sampled_exports[export_id]=sample_id
            limitations.update(o["limitations"])
            arms[a]=dict(identity=item["identity"],export=o["export"],export_sha256=export_id,
                         metrics=metrics,score=-metrics["raw_seconds"]["mean"],samples=o["samples"],
                         skill_coverage=o["skill_coverage"],sample_sha256=sample_id,
                         native_metadata=o["engine"].get("native_metadata",{}))
        rows.append(dict(source_seed=s,arms=arms))
    proof=json.loads((prefix/"repeat.json").read_bytes())
    if proof["timing_samples_sha256"]!=rows[0]["arms"][first[1]]["sample_sha256"]:
        raise ValueError("repeat witness does not match the final cohort")
    manifest_path=ROOT/"practice_room/japan_cup/native/data_manifest.json"
    manifest=json.loads(manifest_path.read_bytes())
    origins=dict(upstream_revision=REVISION,upstream_url=f"https://github.com/kachi-dev/uma-race-simulator/tree/{REVISION}",
                 upstream_code_license="MIT",license_path="practice_room/japan_cup/native/UPSTREAM-LICENSE.txt",
                 data_manifest_path=manifest_path.relative_to(ROOT).as_posix(),
                 global_data_origin=manifest.get("data_origin"),supplement_origin=manifest.get("alpha_origin"),
                 data_installation="Separately installed reference files; per-file SHA256 recorded under deployment_files_sha256. The upstream code license is not a data license.")
    report=dict(protocol=PROTOCOL,protocol_sha256=signature(PROTOCOL),weights_sha256=WEIGHTS,**template,
                code_sha256=planning.sha(Path(__file__)),deployment_files_sha256=files,provenance=origins,
                execution=dict(python=sys.version,workers=workers,rayon_threads_per_native_process=1),
                measured_products=len(jobs),races_per_product=len(RACE_SEEDS),cohort_races=len(jobs)*len(RACE_SEEDS),
                reproducibility=dict(independent_repeat=proof,identical_additional_exports=duplicates),
                sectional_timing="The timing API reports finish clocks. Skill activation timestamps and spans, when present, are not lap splits.",
                draw_conditional_skills=conditional_skills(rows),quarter_window_203441=quarter_window_evidence(rows),
                limitations=sorted(limitations),summary=summarize(rows),coverage=coverage_summary(rows),source_pairs=rows)
    save(OUTPUT,report)
    print("Published",OUTPUT,"SHA256",planning.sha(OUTPUT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","smoke","evaluate"))
    parser.add_argument("--workers",type=int,choices=(2,3,4),default=3)
    args=parser.parse_args()
    for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS"):
        os.environ[var]="1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="0")
    WORK.mkdir(exist_ok=True)
    p=WORK/"balanced-gates-quarter-release-protocol.json"
    if p.exists() and json.loads(p.read_bytes())!=PROTOCOL:
        raise ValueError("sealed protocol mismatch")
    if not p.exists(): save(p,PROTOCOL)
    v3()
    jobs=[(s,a) for s in SEEDS for a in ARMS]
    if args.stage=="prepare":
        parallel(prepare,jobs,args.workers)
    else:
        run_timing(args.stage,jobs,args.workers)


if __name__=="__main__":
    main()

