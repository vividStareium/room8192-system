"""Sealed six-card offline event-choice evaluation (Python 3.13).

Run 'prepare' before the event model is released, then 'evaluate --sha256 HEX'.
Repeat the same command after interruption to reuse completed per-seed receipts.
Only complete, hash-checked 32-pair reports are published. Results stay private
during sampling. Both arms run the same frozen V1 turn policy and simulator.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import evaluate_island_advisor as v1

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "chrono-island-event-v2-eval-73000"
EVENT_MODEL = ROOT / "models/island-six-events-v2.json"
REPORT = ROOT / "models/island-six-events-v2-evaluation.json"
TURN_SHA = "a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5"
SEEDS = tuple(range(73000, 73032))
PLAN = dict(
    seeds=list(SEEDS), baseline=v1.BASELINE, deck=v1.DECK, turn_model_sha256=TURN_SHA,
    training_source_range=[61000, 61999], validation_source_range=[62000, 62999],
    sampling="32 fresh fixed six-card openings. No replacement, no optional stopping.",
    pairing="Same complete natural opening and RNG for both arms, no reseeding. Verify opening and first multi-choice state digests, and the shared decision prefix until the first different choice.",
    intervention="Only manual multi-option events. Control chooses original index 0. Treatment ranks pre-choice visible observations with the frozen deployed event model, excluding explicitly unselectable options. Relative-score ties follow deployment order. No search or teacher.",
    shared="event_runner handles automatic and single-option events, fixed V1 top-ranked turns, construction, race conflict resolution, final shop and ending in both arms.",
    unknown="Unknown public effects and probabilities keep their masks. Track unknown selected effects, uncertain probabilities, masked options, ties and fallback separately. Bad contracts, missing predictions or unresolvable stops are evaluation errors, never substituted choices.",
    estimand="Terminal known_total, including failed careers, model minus first option. Two-sided paired t 95% interval over 32 independent source episodes. Engine-known components only.",
    choice_rate="Number of actually applied nonzero manual event indices divided by all manual multi-option stops. Also report the rate among stops with at least two rankable options.",
    examples="First nonzero choice per distinct event identity in ascending source-seed and chronological order, up to 6. No terminal-score filtering or single-event attribution.",
)


def sha(path):
    return v1.digest(path.read_bytes())


def signature(obj):
    return v1.digest(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                separators=(",", ":")).encode("utf-8"))


def freeze():
    WORK.mkdir(exist_ok=True)
    target = WORK / "protocol.json"
    if target.is_file():
        if json.loads(target.read_bytes()) != PLAN:
            raise ValueError("existing protocol differs from preregistration")
    else:
        v1.save(target, PLAN)
    return sha(target)


def source_hashes():
    files = v1.baseline_files()
    for name in ("evaluate_island_advisor.py", "evaluate_event_advisor.py",
                 "practice_room/advisor/event_runner.py", "practice_room/advisor/policy.py",
                 "practice_room/advisor/features.py", "models/island-six-v1.json"):
        files[name] = sha(ROOT / name)
    if files["models/island-six-v1.json"] != TURN_SHA:
        raise ValueError("unexpected V1 turn policy")
    return files


def event_hashes(expected):
    if not expected or sha(EVENT_MODEL) != expected:
        raise ValueError("supply the official SHA256 of the frozen event weights")
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in
            (EVENT_MODEL, ROOT / "practice_room/advisor/event_policy.py", ROOT / "practice_room/advisor/event_features.py")}


def full_state_digest(game):
    from practice_room.journal.codec import canonical_value_bytes
    state = [game.serialize_state(), game.runtime_config_snapshot(), game.rng.getstate()]
    return v1.digest(canonical_value_bytes(state))


@lru_cache(maxsize=1)
def event_model(expected):
    from practice_room.advisor.event_policy import load_event_model
    if sha(EVENT_MODEL) != expected:
        raise ValueError("event weight mismatch in worker")
    model = load_event_model(EVENT_MODEL)
    if sha(EVENT_MODEL) != expected:
        raise ValueError("event weights changed during load")
    return model


def ranked_choice(game, expected, labels):
    from practice_room.advisor.event_features import encode_event
    from practice_room.advisor.event_policy import rank_event
    obs = encode_event(game)
    options = obs["actions"]
    if [a["id"] for a in options] != list(range(len(labels))) or [a["label"] for a in options] != labels:
        raise ValueError("event features do not match the manual choice menu")
    ranked = rank_event(event_model(expected), obs)
    valid = [a["id"] for a in options if a["selectable"]]
    if not ranked or sorted(r["id"] for r in ranked) != valid:
        raise ValueError("deployed model ranking does not cover exactly the selectable options")
    scores = [r["score"] for r in ranked]
    if any(not math.isfinite(s) for s in scores) or scores != sorted(scores, reverse=True):
        raise ValueError("invalid deployed event score order")
    selected = ranked[0]["id"]
    if type(selected) is not int:
        raise ValueError("invalid event option index")
    action = options[selected]
    def uncertain(a):
        return len(a["branches"]) > 1 and any(b["probability"] is None for b in a["branches"])
    return selected, dict(event_id=obs["event"]["id"], selectable_ids=valid,
                          top_tie=scores.count(scores[0]) > 1, selected_effect_unknown=not action["effect_known"],
                          any_effect_unknown=any(not a["effect_known"] for a in options),
                          selected_probability_unknown=uncertain(action), any_probability_unknown=any(map(uncertain, options)),
                          risks=action["risks"], selected_summary=action["summary"], first_summary=options[0]["summary"])


def terminal(game):
    b = game.score_breakdown()
    ordinary, unique = b["ordinary"], b["unique"]
    unknown = list(ordinary["unknown_skills"])
    if unique["learned"] and unique["value"] is None:
        unknown.append(unique["name"])
    return dict(known_total=b["known_total"], attribute=b["attribute"], known_skill=b["known_skill"],
                failed=game.failed, goals_passed=game.all_goal_results_passed, terminal_turn=game.turn,
                score_unknown=bool(unknown or not ordinary["complete"]), unknown_skills=unknown,
                ordinary_fully_verified=ordinary["fully_verified"], unique_status=unique["status"])


def paired_opening(seed, folder, create):
    from practice_room.advisor.event_runner import new_game
    from practice_room.content.user_island import user_island_content
    from practice_room.core.restore import capture_practice, restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    game_id = f"event-eval-{seed}"
    path = folder / f"{seed}-opening.json"
    if create and not path.exists():
        # The event history has a fresh UUID independent of the episode RNG.
        # Persist the entire natural opening once, including that identity.
        v1.save(path, capture_practice(new_game(seed), game_id=game_id))
    raw = path.read_bytes()
    game = restore_practice(json.loads(raw), game_id=game_id, content=user_island_content(),
                            expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    if game.seed != seed:
        raise ValueError("snapshot source seed mismatch")
    return game, v1.digest(raw)


def episode(seed, expected, opening_folder):
    from practice_room.advisor.event_runner import advance_to_event, event_indices, apply_event
    game, snapshot_sha = paired_opening(seed, opening_folder, create=expected is None)
    if [[c["card_id"], c["level"]] for c in game.cards] != v1.DECK:
        raise ValueError("unexpected starting deck")
    opening = full_state_digest(game)
    first_state = None
    counts, trace = {}, []
    while advance_to_event(game, counts=counts):
        view = game._event_view()
        labels = [c["label"] for c in view["choices"]]
        if view["automatic"] or len(labels) < 2 or event_indices(game) != tuple(range(len(labels))):
            raise ValueError("runner stopped outside a manual multi-choice event")
        if first_state is None:
            first_state = full_state_digest(game)
        rng = game.rng.getstate()
        category = view.get("category") or view.get("kind") or view.get("classification") or "unknown"
        context = dict(turn=game.turn, title=view["title"], category=category, hp=game.hp,
                       max_hp=game.max_hp, skill_pt=game.skill_pt, labels=labels)
        context["context_rng_sha256"] = signature([context, rng, game.stats])
        index, details = (0, {}) if expected is None else ranked_choice(game, expected, labels)
        if game.rng.getstate() != rng:
            raise ValueError("event inference consumed game randomness")
        apply_event(game, index)
        trace.append(dict(**context, selected=index, **details))
    if not game.done or counts.get("multi", 0) != len(trace):
        raise ValueError("episode stopped without valid terminal accounting")
    return dict(source_seed=seed, snapshot_sha256=snapshot_sha, opening_sha256=opening, first_choice_state_sha256=first_state,
                content_sha256=game.content_identity["selected_sha256"], counts=counts,
                events=trace, **terminal(game))


def cached(path, run, seed):
    payload = json.loads(path.read_bytes())
    row = payload["result"]
    if payload["run"] != run or row["source_seed"] != seed or signature(row) != payload["result_sha256"]:
        raise ValueError(f"invalid atomic cache receipt: {path}")
    return row


def run_one(job):
    seed, folder, key, model_sha, opening_folder = job
    path = folder / f"{seed}.json"
    if path.exists():
        row = cached(path, key, seed)
        if sha(opening_folder / f"{seed}-opening.json") != row["snapshot_sha256"]:
            raise ValueError("cached arm references a different opening")
    else:
        row = episode(seed, model_sha, opening_folder)
        v1.save(path, dict(run=key, result_sha256=signature(row), result=row))
    return seed


def verify_pair(base, model):
    for field in ("source_seed", "snapshot_sha256", "content_sha256", "opening_sha256", "first_choice_state_sha256"):
        if base[field] != model[field]:
            raise ValueError(f"paired starting material differs in {field}")
    for a, b in zip(base["events"], model["events"]):
        if a["context_rng_sha256"] != b["context_rng_sha256"] or a["selected"] != 0:
            raise ValueError("control and treatment diverged before a different event choice")
        if b["selected"] != 0:
            return
    if (len(base["events"]) != len(model["events"]) or base["counts"] != model["counts"]
            or any(base[k] != model[k] for k in ("known_total", "failed", "score_unknown"))):
        raise ValueError("identical choices yielded a different episode")


def categories(rows):
    totals = {}
    for row in rows:
        for event in row["events"]:
            cat = totals.setdefault(event["category"], Counter())
            cat["events"] += 1
            cat["nonfirst"] += int(event["selected"] != 0)
    return {k: {**v, "fraction_nonfirst": v["nonfirst"]/v["events"]} for k, v in sorted(totals.items())}


def arm_summary(rows):
    votes = [x for row in rows for x in row["events"]]
    different = sum(x["selected"] != 0 for x in votes)
    counts = sum((Counter(r["counts"]) for r in rows), Counter())
    return dict(episodes=len(rows), mean_known_total=statistics.mean(r["known_total"] for r in rows),
                failed=sum(r["failed"] for r in rows), score_unknown=sum(r["score_unknown"] for r in rows),
                counts=dict(counts), nonfirst=different, fraction_nonfirst=different/len(votes) if votes else None,
                sources_with_nonfirst=sum(any(e["selected"] for e in r["events"]) for r in rows),
                categories=categories(rows))


def aggregate(pairs):
    from scipy.stats import t
    base = [p["first"] for p in pairs]
    model = [p["model"] for p in pairs]
    changes = [p["model_minus_first"] for p in pairs]
    mean = statistics.mean(changes)
    width = t.ppf(.975, len(changes)-1)*statistics.stdev(changes)/math.sqrt(len(changes))
    votes = [e for row in model for e in row["events"]]
    choices = [e for e in votes if len(e["selectable_ids"]) >= 2]
    examples, shown = [], set()
    for row in model:
        for e in row["events"]:
            if e["selected"] and e["event_id"] not in shown and len(examples) < 6:
                shown.add(e["event_id"])
                examples.append(dict(seed=row["source_seed"], turn=e["turn"], event_id=e["event_id"],
                                     category=e["category"], title=e["title"], hp=e["hp"], max_hp=e["max_hp"],
                                     first=e["labels"][0], selected_index=e["selected"], selected=e["labels"][e["selected"]],
                                     first_summary=e["first_summary"], selected_summary=e["selected_summary"], risks=e["risks"]))
    return dict(pairs=len(pairs), wins=sum(d>0 for d in changes), ties=changes.count(0), losses=sum(d<0 for d in changes),
                mean_model_minus_first=mean, paired_mean_95ci=[mean-width, mean+width],
                first=arm_summary(base), model=arm_summary(model),
                uncertainty=dict(any_effect_unknown=sum(e["any_effect_unknown"] for e in votes),
                                 selected_effect_unknown=sum(e["selected_effect_unknown"] for e in votes),
                                 any_probability_unknown=sum(e["any_probability_unknown"] for e in votes),
                                 selected_probability_unknown=sum(e["selected_probability_unknown"] for e in votes),
                                 masked_options=sum(len(e["labels"])-len(e["selectable_ids"]) for e in votes),
                                 selected_top_ties=sum(e["top_tie"] for e in votes), fallbacks=0),
                at_least_two_rankable=dict(stops=len(choices), nonfirst=sum(e["selected"]!=0 for e in choices),
                                           fraction=sum(e["selected"]!=0 for e in choices)/len(choices) if choices else None),
                nonfirst_examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "evaluate"))
    parser.add_argument("--sha256", help="frozen V2 event model digest")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    protocol_sha = freeze()
    if args.stage == "plan":
        print(WORK/"protocol.json", protocol_sha)
        return
    if args.stage == "prepare" and args.workers > 3:
        event_hashes(args.sha256)  # Additional CPUs only after the official weights are frozen.
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    common = source_hashes()
    baseline_key = signature([protocol_sha, common])
    baseline_folder = WORK / ("first-"+baseline_key)
    if args.stage == "evaluate":
        for seed in SEEDS:
            row = cached(baseline_folder/f"{seed}.json", baseline_key, seed)
            if sha(baseline_folder / f"{seed}-opening.json") != row["snapshot_sha256"]:
                raise ValueError("source opening changed after baseline preparation")
        extra = event_hashes(args.sha256)
        model_sha = args.sha256
        key = signature([baseline_key, extra])
        folder = WORK / ("model-"+key)
    else:
        folder, key, model_sha = baseline_folder, baseline_key, None
    folder.mkdir(exist_ok=True)
    jobs = [(seed, folder, key, model_sha, baseline_folder) for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures),1):
            future.result()
            if count % 4 == 0:
                print(f"{args.stage}: {count}/{len(SEEDS)} complete", flush=True)
    if common != source_hashes():
        raise ValueError("shared simulator or scoring inputs changed during this run")
    if args.stage == "evaluate":
        if extra != event_hashes(model_sha):
            raise ValueError("event policy inputs changed during this run")
        pairs = []
        for seed in SEEDS:
            base = cached(baseline_folder/f"{seed}.json", baseline_key, seed)
            model = cached(folder/f"{seed}.json", key, seed)
            verify_pair(base,model)
            pairs.append(dict(source_seed=seed, first=base, model=model, model_minus_first=model["known_total"]-base["known_total"]))
        report = dict(protocol=PLAN, protocol_sha256=protocol_sha, turn_model_sha256=TURN_SHA,
                      event_model_sha256=model_sha, shared_file_hashes=common, event_file_hashes=extra,
                      baseline_run_sha256=baseline_key, model_run_sha256=key, python=sys.version,
                      workers=args.workers, summary=aggregate(pairs), pairs=pairs)
        v1.save(REPORT, report)
        print("Report SHA256",sha(REPORT))


if __name__ == "__main__":
    main()

