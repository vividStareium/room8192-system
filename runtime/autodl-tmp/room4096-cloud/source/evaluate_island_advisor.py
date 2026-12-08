"""Frozen paired offline evaluation of the default six-card practice-room advisor.

With Python 3.13 run "plan", then "prepare", then "evaluate --model-sha256 HEX".
All intermediate material stays under the OS temp directory. The final evaluation
compares known in-engine score components, including scores of failed careers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "chrono-island-six-20261127-eval"
MODEL = ROOT / "models/island-six-v1.json"
REPORT = ROOT / "models/island-six-v1-evaluation.json"
BASELINE = "2fd45eb654c07a17dded0ca97d5216b0c826d04a"
DECK = [["support-30186", 50], ["support-30259", 50], ["support-30256", 30],
        ["support-30217", 50], ["support-30019", 50], ["tucker-bryne-instinct", 50]]
N = 64
SCHEME = {
    "baseline": BASELINE, "deck": DECK, "pairs_per_group": N,
    "training_and_validation_reserved": [[10000, 19999], [20000, 29999]],
    "opening": "Source seeds 30000+i. Both arms start at the same first decision, with natural RNG.",
    "midgame": "Source seeds 40000+i. Use the rule prefix through the first decision at or after turn (20,38,56)[i%3]. Retain unreachable sources. One checkpoint per source, one pair per checkpoint. Reset both future RNGs to 41000+i after restore.",
    "sampling": "i=0..63 fixed before results. No optional stopping or replacement.",
    "metric": "Terminal Practice.score_breakdown().known_total, including game failures. Unknown components are flagged. This is an offline partial estimate.",
    "interval": "Two-sided paired Student t interval for mean (model minus rule) across independent source episodes, df=n-1. One pair per source, no turn-level pooling.",
    "disagreement": "On model-visited turns with two or more executable options, compare the deployed top choice with rule_action on a private copy of that exact decision state. Counts pool decisions; source-level counts are also retained.",
}
STATES = tuple((group, i) for i in range(N) for group in ("opening", "midgame"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wire(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def save(path, value):
    data = wire(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        staged = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def freeze():
    WORK.mkdir(exist_ok=True)
    path = WORK / "protocol.json"
    if path.exists():
        if json.loads(path.read_bytes()) != SCHEME:
            raise ValueError("TEMP evaluation protocol differs from frozen protocol")
    else:
        save(path, SCHEME)
    return digest(path.read_bytes())


def baseline_files():
    names = ("awakening_rules", "data", "engine", "event_schedule", "events",
             "evolution_facts", "evolution_rules", "extra_events", "optional_races",
             "practice_journal", "race_opponents", "race_rules", "race_session",
             "race_simulation", "skill_prices", "skill_scores", "ura_rules")
    files = [ROOT / (name + ".py") for name in names]
    files += [p for p in (ROOT / "practice_room").rglob("*.py")
              if not {"advisor", "presentation", "application"}.intersection(p.parts)]
    for folder in (*ROOT.glob("content*"), ROOT / "practice_room/content", ROOT / "practice_room/events"):
        files.extend(folder.rglob("*.json"))
    files += [ROOT / "practice_room/advisor" / f for f in ("runner.py", "rules.py")]
    result = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sorted(set(files))}
    preview_dir = ROOT.parents[1] / "integrations/legend_autoderby/src/legend_autoderby_island"
    for filename in ("preview.py", "island_preview.py"):
        path = preview_dir / filename
        result[path.relative_to(ROOT.parents[1]).as_posix()] = digest(path.read_bytes())
    return result



def case_meta(group, i):
    seed = (30000 if group == "opening" else 40000) + i
    return dict(group=group, source_seed=seed, target_turn=1 if group == "opening" else (20, 38, 56)[i % 3],
                future_seed=None if group == "opening" else 41000 + i)


def location(row, label):
    return WORK / f"{row['group']}-{row['source_seed']}-{label}.json"


@lru_cache(maxsize=1)
def content():
    from practice_room.content.user_island import user_island_content
    return user_island_content()


def restore(row, snapshot):
    from practice_room.core.restore import restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    from practice_room.advisor.runner import fork_game
    game = restore_practice(snapshot, game_id=f"eval-{row['source_seed']}", content=content(),
                            expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    return fork_game(game, future_seed=row["future_seed"]) if row["future_seed"] is not None else game


def decision_start(game):
    from practice_room.advisor.runner import legal_actions
    return dict(turn=game.turn, legal=list(legal_actions(game)),
                rng_sha256=digest(wire(game.rng.getstate())))


@lru_cache(maxsize=1)
def deployed_model(expected):
    from practice_room.advisor.policy import load_model
    if digest(MODEL.read_bytes()) != expected:
        raise ValueError("deployed model file differs from the requested SHA256")
    model = load_model(MODEL)
    if digest(MODEL.read_bytes()) != expected:
        raise ValueError("deployed model changed during load")
    return model


def run_arm(game, model_sha=None):
    from practice_room.advisor.rules import rule_action
    from practice_room.advisor.runner import advance, apply_action, fork_game, legal_actions
    if model_sha is not None:
        from practice_room.advisor.features import encode
        from practice_room.advisor.policy import predict
        model = deployed_model(model_sha)
    # row layout: [turn, executable count, selected id, same-state rule id]
    trace = []
    start = decision_start(game)
    while advance(game):
        legal = list(legal_actions(game))
        if not legal or len(legal) != len(set(legal)):
            raise ValueError(f"invalid decision mask on turn {game.turn}: {legal}")
        if model_sha is None:
            action = reference = rule_action(game)
        else:
            reference = rule_action(fork_game(game)) if len(legal) > 1 else legal[0]
            obs = encode(game)
            ranked = predict(model, obs)
            observed = [row["id"] for row in obs["actions"]]
            predicted = [row["id"] for row in ranked]
            if sorted(observed) != sorted(legal) or sorted(predicted) != sorted(legal):
                raise ValueError(f"action masks disagree on turn {game.turn}: {legal}, {observed}, {predicted}")
            action = predicted[0]
        if type(action) is not int or action not in legal or reference not in legal:
            raise ValueError(f"illegal policy action on turn {game.turn}")
        trace.append([game.turn, len(legal), action, reference])
        apply_action(game, action)
    if not game.done:
        raise ValueError("runner stopped before terminal state")
    score = game.score_breakdown()
    ordinary, unique = score["ordinary"], score["unique"]
    unknown = list(ordinary["unknown_skills"])
    if unique["learned"] and unique["value"] is None:
        unknown.append(unique["name"])
    choices = sum(n > 1 for _, n, _, _ in trace)
    different = sum(n > 1 and a != r for _, n, a, r in trace)
    return dict(start=start, terminal_turn=game.turn, failed=game.failed,
                all_goals_passed=game.all_goal_results_passed,
                known_total=score["known_total"], known_skill=score["known_skill"], attribute=score["attribute"],
                score_unknown=bool(unknown or not ordinary["complete"]), unknown_skills=unknown,
                ordinary_fully_verified=ordinary["fully_verified"], unique_status=unique["status"],
                decisions=len(trace), choice_decisions=choices, different_from_rule=different, trace=trace)


def prepare_case(job):
    key, setup_sha = job
    from practice_room.advisor.runner import new_game, advance, apply_action
    from practice_room.advisor.rules import rule_action
    from practice_room.core.restore import capture_practice
    row = case_meta(*key)
    cached = location(row, "rule")
    if cached.is_file():
        previous = json.loads(cached.read_bytes())
        if previous.get("setup_sha256") == setup_sha and all(previous.get(k) == v for k, v in row.items()):
            snap = location(row, "snapshot")
            if previous["status"] != "paired" or (snap.is_file() and digest(snap.read_bytes()) == previous["snapshot_sha256"]):
                return row["source_seed"]
    row["setup_sha256"] = setup_sha
    game = new_game(row["source_seed"])
    if [[c["card_id"], c["level"]] for c in game.cards] != DECK:
        raise ValueError("expected the fixed, ordered six-card deployment deck")
    while advance(game):
        if game.turn >= row["target_turn"]:
            break
        apply_action(game, rule_action(game))
    if game.done:
        row.update(status="prefix_ended_before_checkpoint", terminal_turn=game.turn, prefix_failed=game.failed)
    else:
        material = capture_practice(game, game_id=f"eval-{row['source_seed']}")
        path = location(row, "snapshot")
        save(path, material)
        row.update(status="paired", snapshot_sha256=digest(path.read_bytes()), snapshot_turn=game.turn,
                   source_rng_sha256=digest(wire(game.rng.getstate())),
                   content_sha256=game.content_identity["selected_sha256"])
        row["rule"] = run_arm(restore(row, material))
    save(location(row, "rule"), row)
    return row["source_seed"]


def model_case(args):
    key, expected, rule_sha = args
    meta = case_meta(*key)
    raw = location(meta, "rule").read_bytes()
    if digest(raw) != rule_sha:
        raise ValueError("cached rule result changed")
    row = json.loads(raw)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("cached case metadata differs from frozen protocol")
    if row["status"] == "paired":
        raw = location(row, "snapshot").read_bytes()
        if digest(raw) != row["snapshot_sha256"]:
            raise ValueError("cached checkpoint bytes changed")
        model = run_arm(restore(row, json.loads(raw)), expected)
        if model["start"] != row["rule"]["start"]:
            raise ValueError("the two policies encountered different starting states")
        row.update(model=model, model_minus_rule=model["known_total"] - row["rule"]["known_total"])
    return row


def summarize(rows):
    from scipy.stats import t
    paired = [r for r in rows if r["status"] == "paired"]
    diffs = [r["model_minus_rule"] for r in paired]
    n = len(diffs)
    avg = statistics.mean(diffs) if n else None
    ci = None
    if n > 1:
        width = float(t.ppf(.975, n - 1)) * statistics.stdev(diffs) / n ** .5
        ci = [avg - width, avg + width]
    result = dict(planned=len(rows), paired=n, unreachable=len(rows) - n,
                  wins=sum(d > 0 for d in diffs), ties=diffs.count(0), losses=sum(d < 0 for d in diffs),
                  mean_model_minus_rule=avg, paired_mean_95ci=ci)
    for arm in ("model", "rule"):
        result[arm] = dict(mean_known_total=statistics.mean(r[arm]["known_total"] for r in paired) if n else None,
                           failed=sum(r[arm]["failed"] for r in paired),
                           score_unknown=sum(r[arm]["score_unknown"] for r in paired))
    choices = sum(r["model"]["choice_decisions"] for r in paired)
    diff = sum(r["model"]["different_from_rule"] for r in paired)
    result["model_visited_choices"] = dict(choices=choices, disagreements=diff, fraction=diff/choices if choices else None,
                                          sources_with_disagreement=sum(r["model"]["different_from_rule"] > 0 for r in paired))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", "evaluate"))
    parser.add_argument("--model-sha256")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    protocol_sha = freeze()
    if args.stage == "plan":
        print(WORK / "protocol.json", protocol_sha)
        return
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    baseline = baseline_files()
    manifest = WORK / "prepared.json"
    setup_sha = digest(wire([protocol_sha, baseline, digest(Path(__file__).read_bytes())]))
    if args.stage == "prepare":
        with ProcessPoolExecutor(args.workers) as pool:
            for count, _ in enumerate(pool.map(prepare_case, [(k, setup_sha) for k in STATES]), 1):
                if count % 16 == 0:
                    print(f"Prepared {count}/{len(STATES)} sources", flush=True)
        if baseline_files() != baseline:
            raise RuntimeError("shared simulator or rule source changed during precomputation")
        receipts = {str(case_meta(*k)["source_seed"]): digest(location(case_meta(*k), "rule").read_bytes()) for k in STATES}
        save(manifest, dict(protocol_sha256=protocol_sha, setup_sha256=setup_sha, baseline=baseline, rule_receipts=receipts))
        return

    record = json.loads(manifest.read_bytes())
    if record["setup_sha256"] != setup_sha or record["baseline"] != baseline or record["protocol_sha256"] != protocol_sha:
        raise RuntimeError("prepare again for the current rule/simulator/protocol")
    expected = args.model_sha256
    if not expected or digest(MODEL.read_bytes()) != expected:
        parser.error("evaluate requires --model-sha256 matching the frozen deployment file")
    inference = [ROOT / "practice_room/advisor" / f for f in ("policy.py", "features.py")]
    contract = {p.name: digest(p.read_bytes()) for p in inference}
    jobs = [(k, expected, record["rule_receipts"][str(case_meta(*k)["source_seed"])]) for k in STATES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(model_case, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(f"Evaluated {len(rows)}/{len(STATES)} sources", flush=True)
    if (baseline_files() != baseline or {p.name: digest(p.read_bytes()) for p in inference} != contract
            or digest(MODEL.read_bytes()) != expected):
        raise RuntimeError("shared code or deployed model changed during evaluation")
    summary = {g: summarize([r for r in rows if r["group"] == g]) for g in ("opening", "midgame")}
    report = dict(protocol=SCHEME, protocol_sha256=protocol_sha, model_sha256=expected,
                  model_path=MODEL.relative_to(ROOT).as_posix(),
                  policy="practice_room.advisor.policy.predict(load_model(path), encode(game))[0]['id']",
                  inference_sha256=contract, baseline_file_sha256=baseline, evaluator_sha256=digest(Path(__file__).read_bytes()),
                  execution=dict(python=sys.version, workers=args.workers, hash_seed=0),
                  trace_columns=["turn", "number_of_executable_actions", "selected_action", "same_state_rule_action"],
                  summary=summary, pairs=rows)
    save(REPORT, report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

