"""Pre-registered Japan Cup timing-coach holdout. No fitting or policy selection.

Python 3.14 stdlib: baseline, then coach --coach-sha HEX --shop-sha HEX,
then report with the same hashes. TEMP caches isolate growth and race timing.
Progress prints only counts. Store the source-level report after both freezes.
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

import evaluate_planning_advisor as planning
import evaluate_six_japan_cup as cup
from evaluate_event_advisor import full_state_digest, signature, terminal
from evaluate_island_advisor import save

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "chrono-jc-coach-holdout-96000-v1"
REPORT = ROOT / "models/island-six-jc-coach-evaluation.json"
COACH = ROOT / "models/island-six-jc-coach-v1.json"
SHOP = ROOT / "models/island-six-jc-shop-v1.json"
SEEDS = tuple(range(96000,96032))
TIMING_REPORT_SHA = "ece737c88b82883ff36c3f9d7c8f034d5a9ebe4c23d3dcece346d7f48681d737"
PLAN = dict(source_seeds=list(SEEDS), race_seeds=list(cup.RACE_SEEDS), gate_schedule=cup.EXPECTED_GATES,
            training_source_range=[91000,91999],validation_source_range=[92000,92999],
            deck_experiment_source_range=[101000,103999],deck=planning.base.DECK,
            timing_benchmark_sha256=TIMING_REPORT_SHA,
            baseline="Frozen V1 turn + V2 event + Practice.recommend construction + score-budget skill_advice in final shop. No midgame purchases.",
            treatment="Frozen deployed JC coach, its validation-selected profile and bound learned JC shop. No fitting or threshold selection on this cohort.",
            pairing="One full opening per pre-registered source. Both policies restore its identical bytes (including event UUID, RNG and deck). Two finished horses face the same balanced 36 gates, race seeds, opponents and race conditions.",
            metric="Reference minus coach mean_raw_seconds of the player. Positive saves physical seconds. Score = -mean_raw_seconds. Scaled race-table clock is auxiliary.",
            inference="One paired difference per completed career source (target 32). Two-sided Student t interval across source means; no substitution, no optional stopping. Record terminal failures, unavailable timing and their denominators. No numeric time assigned to a failed product.",
            actions="Record executed choices by kind. Compare new and baseline choices at the same treatment-visited decision when the policy comparison is applicable. Record confirmed intermediate purchases separately from offers or waits.")


def freeze():
    WORK.mkdir(exist_ok=True)
    path=WORK/"protocol.json"
    if path.exists() and json.loads(path.read_bytes())!=PLAN:
        raise ValueError("holdout plan mismatch")
    if not path.exists(): save(path,PLAN)
    return planning.sha(path)


def common_inputs():
    report_path=ROOT/"models/island-six-planning-v3-evaluation.json"
    if planning.sha(report_path)!=cup.REPORT_SHA or planning.sha(cup.OUTPUT)!=TIMING_REPORT_SHA:
        raise ValueError("accepted V3 or Japan Cup benchmark changed")
    prior=json.loads(report_path.read_bytes())
    files=dict(prior["shared_file_sha256"])
    files["practice_room/advisor/skill_budget.py"]=prior["skill_advisor_sha256"]
    for name,expected in files.items():
        ref=ROOT.parents[1] if name.startswith("integrations/") else ROOT
        if planning.sha(ref/name)!=expected:
            raise ValueError(f"baseline dependency drift: {name}")
    return files


@lru_cache(maxsize=1)
def timing_reference():
    if planning.sha(cup.OUTPUT)!=TIMING_REPORT_SHA:
        raise ValueError("accepted Japan Cup benchmark drift")
    return json.loads(cup.OUTPUT.read_bytes())["deployment_files_sha256"]


POOL_DOMAIN = {
    "practice_room/japan_cup/timing.py":"7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239",
    "practice_room/japan_cup/skills.py":"90242f4f04ee3c1c165ce74003da484882af3fdc6d468f8e1c437077e4009c6d",
}


def checked_timer():
    import subprocess
    ref=timing_reference()
    installed=Path(os.environ["LOCALAPPDATA"])/"UmaLegendAgent"/"JapanCup"/cup.REVISION/"data"
    exe=ROOT/"practice_room/japan_cup/native/japan_cup.exe"
    catalog=subprocess.run([str(exe),"--skill-catalog"],cwd=exe.parent,capture_output=True,check=True,timeout=30,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).stdout
    actual={}
    for name,expected in ref.items():
        if name=="native_skill_catalog_stdout_sha256":
            value=cup.digest(catalog)
        elif name=="native_skill_catalog_canonical_sha256":
            value=signature(json.loads(catalog))
        else:
            path=(installed/name.removeprefix("installed_data/")) if name.startswith("installed_data/") else ROOT/name
            value=planning.sha(path)
        if value!=expected and value!=POOL_DOMAIN.get(name):
            raise ValueError(f"unrecognized fixed-course dependency: {name}")
        actual[name]=value
    pair={k:actual[k] for k in POOL_DOMAIN}
    if pair!=POOL_DOMAIN and pair!={k:ref[k] for k in POOL_DOMAIN}:
        raise ValueError("mixed scoring adapter versions")
    return actual


def verify_domain_equivalence(seed,folder,timed,cold=False):
    """Re-export the actual cached horse under the current scoring admission code."""
    from practice_room.advisor.event_runner import _require_six_card_episode
    from practice_room.japan_cup import timing
    game,h=planning.load_game(folder/"terminal.json",seed)
    _require_six_card_episode(game)
    if h!=timed["terminal_snapshot_sha256"]:
        raise ValueError("wrong cached domain-equivalence product")
    if timed["status"]!="ok":
        if timing.is_finished_product(game): raise ValueError("finished-product classification changed")
        return
    if not timing.is_finished_product(game): raise ValueError("fixed-deck finished product now rejected")
    product=timing._export(game)
    ledger=timing._map_skills(game)
    native=timing._request(product,ledger)
    old=timed["export"]
    if (old["native_input"]!=native or old["native_input_sha256"]!=cup.digest(timing._json(native))
            or ledger["rows"]!=timed["coverage"]["rows"] or ledger["skills"]!=timed["coverage"]["skills"]):
        raise ValueError("fixed-deck native request or skill ledger changed")
    if cold:
        fresh=timing.evaluate_finished(game)
        if (fresh["status"]!="ok" or fresh["mean_raw_seconds"]!=timed["mean_raw_seconds"]
                or fresh["samples"]!=timed["samples"] or fresh["preset"]!=timed["preset"]):
            raise ValueError("cold cross-domain scoring audit differs on the same fixed-deck product")


def verify_saved_baseline(args):
    seed,keys,adapter=args
    folder=paths(seed,"baseline",keys)
    ep=cache(folder/"episode.json",keys["baseline"])
    k=signature([keys["timer"],ep["terminal_snapshot_sha256"]])
    timed=cache(folder/f"race-{k}.json",k)
    proof_key=signature([adapter,k,signature(timed["samples"]),source_sha(verify_domain_equivalence)])
    path=folder/f"domain-equivalence-{proof_key}.json"
    if path.exists(): return cache(path,proof_key)
    verify_domain_equivalence(seed,folder,timed,cold=True)
    row=dict(seed=seed,status=timed["status"],finished_state=ep["terminal_state_sha256"],
             native_input_sha256=(timed["export"] or {}).get("native_input_sha256"),
             samples_sha256=signature(timed["samples"]),sample_count=len(timed["samples"]))
    seal(path,proof_key,row)
    return row


def cache(path,key):
    data=json.loads(path.read_bytes())
    if data["key"]!=key or signature(data["result"])!=data["sha256"]:
        raise ValueError(f"corrupt per-source receipt: {path}")
    return data["result"]


def seal(path,key,result):
    save(path,dict(key=key,sha256=signature(result),result=result))


def paths(seed,arm,keys):
    folder=WORK/keys[arm]/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    return folder


def open_source(seed,create):
    path=WORK/f"{seed}-opening.json"
    if create and not path.exists():
        from practice_room.advisor.runner import new_game
        planning.save_snapshot(path,new_game(seed),f"planning-{seed}")
    game,h=planning.load_game(path,seed)
    return game,dict(source_seed=seed,snapshot_sha256=h,state_sha256=full_state_digest(game),
                     uuid=game._effect_event_history["episode_id"])


def baseline_episode(game,seed,folder):
    from practice_room.advisor.planning_runner import advance_to_shop,finish_shop
    trace=[]
    stop=advance_to_shop(game,facility="old",trace=trace)
    before=list(game.skills)
    final=None
    if stop=="shop":
        from practice_room.advisor.skill_budget import skill_advice
        shop_sha=planning.save_snapshot(folder/"final-shop.json",game,f"planning-{seed}")
        pts=game.skill_pt
        advice=skill_advice(game)
        finish_shop(game,"new",advice=advice)
        chosen=[{"name":r["name"],"cost":r["cost"]} for r in advice["steps"]]
        if (list(game.skills[len(before):])!=[r["name"] for r in chosen] or pts-game.skill_pt!=sum(r["cost"] for r in chosen)):
            raise ValueError("score budget shop diverged from executed purchases")
        final=dict(snapshot_sha256=shop_sha,points_before=pts,points_after=game.skill_pt,steps=chosen)
    elif stop!="done" or not game.done:
        raise ValueError("baseline stopped outside a valid ending")
    return dict(trace=trace,final_shop=final,mid_purchases=0,mid_visits_with_purchase=0,
                executed_counts=dict(Counter(r["kind"] for r in trace)))


def grow(seed,arm,keys,weights):
    folder=paths(seed,arm,keys)
    rec=folder/"episode.json"
    path=folder/"terminal.json"
    game,opening=open_source(seed,arm=="baseline")
    if rec.exists():
        r=cache(rec,keys[arm])
        if r["opening"]!=opening or r["terminal_snapshot_sha256"]!=planning.sha(path):
            raise ValueError("cached provenance mismatch")
        return r,path
    audit=baseline_episode(game,seed,folder) if arm=="baseline" else coach_episode(game,seed,folder,weights)
    if not game.done: raise ValueError("career did not terminate")
    h=planning.save_snapshot(path,game,f"planning-{seed}")
    r=dict(seed=seed,arm=arm,opening=opening,terminal_snapshot_sha256=h,terminal_state_sha256=full_state_digest(game),
           career=terminal(game),stats=list(game.display_stats),skills=list(game.skills),points=game.skill_pt,audit=audit)
    seal(rec,keys[arm],r)
    return r,path


def race(seed,arm,keys,episode,path):
    from practice_room.japan_cup.timing import evaluate_finished
    key=signature([keys["timer"],episode["terminal_snapshot_sha256"]])
    target=path.parent/f"race-{key}.json"
    if target.exists():
        r=cache(target,key)
        if r["terminal_snapshot_sha256"]!=episode["terminal_snapshot_sha256"]: raise ValueError("race receipt mismatch")
        return r
    game,h=planning.load_game(path,seed)
    if h!=episode["terminal_snapshot_sha256"] or full_state_digest(game)!=episode["terminal_state_sha256"]:
        raise ValueError("race input mismatch")
    out=evaluate_finished(game)
    if full_state_digest(game)!=episode["terminal_state_sha256"]: raise ValueError("race evaluation mutated input")
    if out["status"]=="ok":
        samples=out["samples"]
        if ([s["seed"] for s in samples]!=list(cup.RACE_SEEDS) or [s["gate_number"] for s in samples]!=cup.EXPECTED_GATES
                or not all(s["player_id"]=="chrono-genesis" and s["horse_number"]==s["gate_number"] for s in samples)):
            raise ValueError("unexpected race seed, schedule or runner")
        mean=statistics.mean(s["raw_seconds"] for s in samples)
        if not math.isclose(mean,out["mean_raw_seconds"],abs_tol=1e-8) or not math.isclose(-mean,out["score"],abs_tol=1e-8):
            raise ValueError("objective must be the player's negative mean raw finish seconds")
        if not all(math.isfinite(s["raw_seconds"]) and s["raw_seconds"]>0 for s in samples):
            raise ValueError("invalid race time")
        if out["engine"]["native_sha256"]!=cup.QUARTER_RELEASE["practice_room/japan_cup/native/japan_cup.exe"]:
            raise ValueError("wrong race engine")
    elif out["error_code"]!="not_finished":
        raise RuntimeError(f"race timing error {out['error_code']}: {out['reason']}")
    r=dict(terminal_snapshot_sha256=h,status=out["status"],error=out.get("error_code"),
           reason=out.get("reason"),mean_raw_seconds=out["mean_raw_seconds"],mean_scaled_seconds=out["mean_scaled_seconds"],
           score=out["score"],export=out["export"],coverage=out["skill_coverage"],samples=out["samples"],
           preset=out["preset"],engine=out["engine"],limitations=out["limitations"])
    seal(target,key,r)
    return r


def job(args):
    seed,arm,keys,weights=args
    e,path=grow(seed,arm,keys,weights)
    race(seed,arm,keys,e,path)
    return seed


def source_sha(*functions):
    return signature([inspect.getsource(f) for f in functions])


def keys_for(arm,common,timer,weights):
    b=signature([freeze(),common,source_sha(open_source,baseline_episode,grow)])
    # Equivalent pool-domain admission is audited on actual products at publication.
    # Preserve the original physical-input cache namespace across that change.
    keys=dict(baseline=b,timer=signature([timing_reference(),source_sha(race)]))
    if arm!="baseline":
        keys["coach"]=signature([b,weights,source_sha(coach_episode,normalized,learned_models.__wrapped__)])
    return keys


def frozen_weights(coach_sha,shop_sha):
    """Bind evaluation to both official artifacts and their production inference code."""
    if not coach_sha or not shop_sha or planning.sha(COACH)!=coach_sha or planning.sha(SHOP)!=shop_sha:
        raise ValueError("supply the official coach and shop SHA256")
    names=("jc_coach_runner.py","jc_coach.py","jc_shop.py","facility_planner.py")
    return dict(coach_sha256=coach_sha,shop_sha256=shop_sha,
                inference={n:planning.sha(ROOT/"practice_room/advisor"/n) for n in names})


@lru_cache(maxsize=1)
def learned_models(coach_sha,shop_sha):
    from practice_room.advisor.jc_coach import load_coach_model
    from practice_room.advisor.jc_shop import load_shop_model
    frozen_weights(coach_sha,shop_sha)
    models=load_coach_model(COACH,SHOP),load_shop_model(SHOP)
    roots=models[0]["training"]["roots"]
    shop_roots=models[1]["train"]["source_seeds"]
    if (not roots["train"] or not roots["validation"] or not shop_roots
            or any(s not in range(91000,92000) for s in roots["train"])
            or any(s not in range(92000,93000) for s in roots["validation"])
            or any(s not in range(85000,85032) and s not in range(91000,92000) for s in shop_roots)):
        raise ValueError("published model training origins outside authorized source cohorts")
    frozen_weights(coach_sha,shop_sha)
    return models


def normalized(kind,choice):
    if kind in ("turn","event"):
        if type(choice) is not int: raise ValueError("expected integer action ID")
        return choice
    if kind=="facility":
        if choice.get("finish") is not True: raise ValueError("unconfirmed facility queue")
        return [[r["type"],r["branch"]] for r in choice["steps"]]
    return [[r["name"],r["cost"]] for r in choice["steps"]]


def coach_episode(game,seed,folder,weights):
    from practice_room.advisor import jc_coach_runner as jr
    model,shop=learned_models(weights["coach_sha256"],weights["shop_sha256"])
    ep=jr.resume_episode(game)
    trace=[]
    mid_purchases=mid_bought_visits=0
    final=None
    while True:
        stop=jr.next_stop(ep)
        kind=stop.kind
        if kind=="done": break
        shadow=jr.fork_episode(ep)
        old=normalized(kind,jr.baseline_choice(shadow,shadow.pending))
        # Match advance(...,choose=make_policy(...)): the deployed policy reads
        # a detached visible decision; only apply_choice can change the real episode.
        decision_game=jr.fork_episode(ep).game
        rng=decision_game.rng.getstate()
        decision=jr.deployed_advice(decision_game,kind,model,shop)
        choice=decision["choice"]
        if rng!=decision_game.rng.getstate(): raise ValueError("deployed choice consumed episode RNG")
        action=normalized(kind,choice)
        record=dict(kind=kind,turn=stop.turn,serial=stop.serial,baseline=old,executed=action,different=old!=action)
        if kind in ("turn","event","facility"):
            best=decision["best"]
            if not decision["ranked"] or best["id"]!=decision["ranked"][0]["id"]:
                raise ValueError("selection differs from deployed first-ranked candidate")
            record.update(candidate_count=len(decision["ranked"]),selected_id=best["id"],
                          prior=best["prior"],learned_residual=best["learned_residual"],score=best["score"])
        else:
            pts=game.skill_pt
            owned=len(game.skills)
            record.update(mode=decision["mode"],points_before=pts,proposed_steps=len(action))
            if kind=="shop_final":
                snap=planning.save_snapshot(folder/"final-shop.json",game,f"planning-{seed}")
                rows=choice["candidates"]
                if not rows or any(r["sample_count"]!=36 for r in rows) or decision["mode"]!="official":
                    raise ValueError("final shopping must use measured terminal candidates")
                budget=next(r for r in rows if "rating_budget" in r["aliases"])
                best=rows[0]
                if (normalized(kind,budget)!=old or normalized(kind,best)!=action
                        or best["mean_raw_seconds"]!=min(r["mean_raw_seconds"] for r in rows)):
                    raise ValueError("measured rating-budget control or top shop candidate mismatch")
                final=dict(snapshot_sha256=snap,points_before=pts,points_after=choice["points_after"],
                           selected=choice["selected"],actual_steps=action,
                           measured_candidates=[dict(label=r["label"],aliases=r["aliases"],steps=normalized(kind,r),
                                 spent=pts-r["points_after"],mean_raw_seconds=r["mean_raw_seconds"],
                                 native_input_sha256=r["native_input_sha256"],sample_count=r["sample_count"])
                                 for r in rows],
                           baseline_spent=pts-budget["points_after"],baseline_raw_seconds=budget["mean_raw_seconds"],
                           chosen_spent=pts-best["points_after"],chosen_raw_seconds=best["mean_raw_seconds"],
                           changed_skill_set={n for n,_ in action}!={n for n,_ in old},
                           changed_native_request=best["native_input_sha256"]!=budget["native_input_sha256"])
                record["candidate_count"]=len(rows)
        jr.apply_choice(ep,stop,choice)
        if kind.startswith("shop"):
            if game.skill_pt!=pts-sum(cost for _,cost in action) or game.skills[owned:]!=[name for name,_ in action]:
                raise ValueError("actual shopping steps differ from deployed plan")
            record["points_after"]=game.skill_pt
            if kind=="shop_mid":
                mid_purchases+=len(action); mid_bought_visits+=bool(action)
        if kind=="facility" and normalized(kind,dict(steps=game.plan[-len(action):] if action else [],finish=True))!=action:
            raise ValueError("executed facility suffix differs from plan")
        trace.append(record)
    return dict(trace=trace,final_shop=final,mid_purchases=mid_purchases,mid_visits_with_purchase=mid_bought_visits,
                profile=model["profile"],executed_counts=dict(Counter(x["kind"] for x in trace)))


def model_metadata(path):
    data=json.loads(path.read_bytes())
    def select(obj):
        if not isinstance(obj,dict): return None
        out={}
        for k,v in obj.items():
            if k in ("roots","selection_plan") or any(w in k.lower() for w in ("seed","sha256","profile","manifest","source_episodes")):
                out[k]=v
            elif isinstance(v,dict):
                child=select(v)
                if child: out[k]=child
        return out
    return dict(file=path.relative_to(ROOT).as_posix(),sha256=planning.sha(path),provenance=select(data))


def summarize_decisions(episodes):
    kinds=("turn","event","facility","shop_mid","shop_final")
    summary={}
    for kind in kinds:
        selected=[r for e in episodes for r in e["audit"]["trace"] if r["kind"]==kind]
        changed=sum(r["different"] for r in selected)
        options=[r for r in selected if r.get("candidate_count",0)>1]
        summary[kind]=dict(visits=len(selected),different=changed,different_fraction=changed/len(selected) if selected else None,
            multiple_candidate_visits=len(options),multi_candidate_disagreements=sum(r["different"] for r in options),
            sources_with_change=sum(any(r["different"] for r in e["audit"]["trace"] if r["kind"]==kind) for e in episodes))
        if kind in ("turn","event","facility"):
            summary[kind]["selected_nonzero_learned_residual"]=sum(r["learned_residual"]!=0 for r in selected)
    final=[e["audit"]["final_shop"] for e in episodes if e["audit"]["final_shop"] is not None]
    same_shop_diffs=[r["baseline_raw_seconds"]-r["chosen_raw_seconds"] for r in final]
    return dict(kinds=summary,mid_purchases=sum(e["audit"]["mid_purchases"] for e in episodes),
                mid_visits_with_purchase=sum(e["audit"]["mid_visits_with_purchase"] for e in episodes),
                sources_with_mid_purchase=sum(e["audit"]["mid_purchases"]>0 for e in episodes),
                final_shops_with_different_skill_set=sum(r["changed_skill_set"] for r in final),
                final_shops_with_different_native_request=sum(r["changed_native_request"] for r in final),
                same_shop_cost_and_time_means={field:statistics.mean(r[field] for r in final) if final else None
                    for field in ("baseline_spent","chosen_spent","baseline_raw_seconds","chosen_raw_seconds")},
                same_shop_budget_seconds_saved=paired(same_shop_diffs))


def paired(d):
    # Student-t 97.5th percentiles, df 1..31. The launcher needs no SciPy.
    critical=(12.70620473617,4.30265272975,3.18244630528,2.7764451052,2.57058183564,2.44691185114,
              2.36462425159,2.3060041352,2.2621571628,2.22813885199,2.20098516009,2.17881282967,
              2.16036865646,2.14478668792,2.13144954556,2.11990529922,2.10981557783,2.10092204024,
              2.09302405441,2.08596344727,2.07961384473,2.0738730679,2.06865761042,2.06389856163,
              2.05953855275,2.05552943864,2.05183051648,2.0484071418,2.04522964213,2.0422724563,2.0395134464)
    n=len(d); mu=statistics.mean(d) if n else None; ci=None
    if n>1:
        half=critical[n-2]*statistics.stdev(d)/math.sqrt(n);ci=[mu-half,mu+half]
    return dict(pairs=n,mean_seconds_saved=mu,paired_95ci=ci,faster=sum(x>0 for x in d),ties=d.count(0),
                slower=sum(x<0 for x in d))


def race_summary(items):
    eligible=[i for i in items if i["status"]=="ok"]
    coverage=Counter(); observed=Counter(); submitted=Counter(); missing=Counter(); ranks=Counter()
    for i in eligible:
        ledger=i["coverage"]
        coverage.update(r["status"] for r in ledger["rows"])
        missing.update(r["name"] for r in ledger["rows"] if r["status"] in
                       ("unknown_id","identity_conflict","missing_engine_data","unsupported_effect","unsupported_condition"))
        submitted.update(str(s["id"]) for s in ledger["skills"])
        observed.update({str(k):n for k,n in ledger["activation_races_by_id"].items()})
        ranks.update(s["rank"] for s in i["samples"])
    return dict(valid=len(eligible),unavailable=len(items)-len(eligible),race_rows=sum(len(i["samples"]) for i in eligible),
                mean_raw_seconds=statistics.mean(i["mean_raw_seconds"] for i in eligible) if eligible else None,
                statuses=dict(coverage),missing_skills=dict(missing),submitted_products_by_id=dict(submitted),
                activation_races_by_submitted_id=dict(observed),player_finish_order=dict(ranks))


def publish(keys,common,timer,weights):
    rows=[];d=[];scenario=None
    for seed in SEEDS:
        row=dict(seed=seed)
        for arm in ("baseline","coach"):
            folder=paths(seed,arm,keys)
            ep=cache(folder/"episode.json",keys[arm])
            if planning.sha(folder/"terminal.json")!=ep["terminal_snapshot_sha256"]:
                raise ValueError("final snapshot drift")
            k=signature([keys["timer"],ep["terminal_snapshot_sha256"]])
            timed=cache(folder/f"race-{k}.json",k)
            if timed["terminal_snapshot_sha256"]!=ep["terminal_snapshot_sha256"]:
                raise ValueError("wrong product timing")
            verify_domain_equivalence(seed,folder,timed,cold=(seed==SEEDS[0] and arm=="baseline"))
            if timed["status"]=="ok":
                layout=dict(preset=timed["preset"],engine={k:v for k,v in timed["engine"].items() if k!="native_metadata"})
                if scenario is None: scenario=layout
                if scenario!=layout: raise ValueError("race field, gates or engine differs across arms")
            row[arm]=dict(episode=ep,timing={k:v for k,v in timed.items() if k not in ("engine","preset")})
        a,b=row["baseline"],row["coach"]
        if a["episode"]["opening"]!=b["episode"]["opening"] or a["episode"]["opening"]["snapshot_sha256"]!=planning.sha(WORK/f"{seed}-opening.json"):
            raise ValueError("unpaired opening bytes, state, RNG or UUID")
        valid=all(x["timing"]["status"]=="ok" for x in (a,b))
        if valid:
            delta=a["timing"]["mean_raw_seconds"]-b["timing"]["mean_raw_seconds"]
            same_shop=b["episode"]["audit"]["final_shop"]
            if not math.isclose(same_shop["chosen_raw_seconds"],b["timing"]["mean_raw_seconds"],abs_tol=1e-8):
                raise ValueError("official shop search time differs from settled product")
            d.append(delta)
        row["seconds_saved"]=delta if valid else None
        rows.append(row)
    stats={arm:race_summary([r[arm]["timing"] for r in rows]) for arm in ("baseline","coach")}
    for arm in ("baseline","coach"):
        stats[arm]["failed_careers"]=sum(r[arm]["episode"]["career"]["failed"] for r in rows)
    result=dict(protocol=PLAN,protocol_sha256=freeze(),code_sha256=planning.sha(Path(__file__)),common_sha256=common,
                timer_sha256=timer,original_timer_sha256=timing_reference(),
                domain_equivalence="Every fixed-six finished product's exact native input and skill ledger re-exported with the final adapter. First baseline horse also checked with fresh 36-race scoring.",
                weights=weights,model_metadata=[model_metadata(p) for p in
                    (ROOT/"models/island-six-v1.json",ROOT/"models/island-six-events-v2.json",COACH,SHOP)],
                training_origin_note="The turn/event/facility heads use the 91000 training range. The shopping work order separately authorizes historical 85000..85031 V3 products for shopping interventions. See the per-model provenance for actual source lists.",
                cache_keys=keys,scenario=scenario,summary=dict(primary=paired(d),arms=stats,
                decisions=summarize_decisions([r["coach"]["episode"] for r in rows])),
                interpretation="Final shopping evaluates legal candidates on this same fixed race panel. Generalization across careers is tested; generalization to other courses or race-seed panels is not.",
                sources=rows)
    if (frozen_weights(weights["coach_sha256"],weights["shop_sha256"])!=weights or
            checked_timer()!=timer or common_inputs()!=common):
        raise ValueError("release dependencies changed before publication")
    save(REPORT,result)
    print("Published",REPORT,"SHA256",planning.sha(REPORT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("plan","baseline","coach","report"))
    p.add_argument("--workers",type=int,choices=range(1,7),default=3)
    p.add_argument("--coach-sha"); p.add_argument("--shop-sha")
    args=p.parse_args()
    protocol=freeze()
    if args.stage=="plan": print(protocol,WORK/"protocol.json"); return
    for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","RAYON_NUM_THREADS"):
        os.environ[v]="1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="0")
    common=common_inputs(); timer=checked_timer()
    weights={} if args.stage=="baseline" else frozen_weights(args.coach_sha,args.shop_sha)
    if args.stage=="baseline" and args.workers>3: p.error("baseline uses at most 3 workers")
    keys=keys_for(args.stage,common,timer,weights)
    if args.stage=="report":
        publish(keys,common,timer,weights)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        futures=[pool.submit(job,(s,args.stage,keys,weights)) for s in SEEDS]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%4==0: print(f"{args.stage}: {n}/32 completed",flush=True)
    if args.stage=="baseline" and timer!=timing_reference():
        with ProcessPoolExecutor(args.workers) as pool:
            proof=list(pool.map(verify_saved_baseline,[(s,keys,timer) for s in SEEDS]))
        save(WORK/f"baseline-domain-equivalence-{signature(timer)}.json",dict(
             sources=proof,previous=timing_reference(),current=timer))
        print(f"Verified identical native requests and full timing receipts for {len(proof)} baseline sources",flush=True)
    if common_inputs()!=common or checked_timer()!=timer:
        raise ValueError("frozen simulation dependencies changed during evaluation")
    if weights and frozen_weights(args.coach_sha,args.shop_sha)!=weights:
        raise ValueError("frozen coach/shop dependencies changed during evaluation")


if __name__=="__main__":
    main()

