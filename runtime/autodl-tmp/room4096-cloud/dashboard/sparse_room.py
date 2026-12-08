"""Room4096 sparse storage policy. Retain full round records every 20 rounds."""
from collections import defaultdict
from contextlib import ExitStack
import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import sys
import uuid

DATA = Path("/root/autodl-tmp")
CLOUD = DATA / "room4096-cloud"
ROOT = DATA / "room256-autodl-r132/work-r132"
UPLOAD = Path("/root/room4096-upload")
STRIDE = 20
RECENT = 3
sys.dont_write_bytecode = True
# A data-only restore carries the upload scripts below the cloud tools directory.
script_dir = Path(__file__).resolve().parent
helper_dirs = (script_dir, UPLOAD, CLOUD / 'tools/room4096-upload',
               script_dir.parent / 'tools/room4096-upload')
helpers = next((d for d in helper_dirs if all((d / name).is_file() for name in
                ('prune_round.py', 'resume_bundle.py', 'round_backup.py'))), None)
if helpers is not None:
    sys.path.insert(0, str(helpers))
    import prune_round as protection
    import resume_bundle


def require_helpers():
    if helpers is None:
        raise FileNotFoundError('Missing sparse dependencies: restore the room4096-upload tools directory')

sys.path.insert(0, str(CLOUD / "dashboard"))
import dashboard


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def save_json(path, payload):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def origin_round(state, *, initialize=False):
    marker = ROOT / ".sparse-retention/origin.json"
    if marker.exists():
        config = json.loads(marker.read_bytes())
        if config["stride"] != STRIDE or not 0 <= config["round"] <= state["rounds_completed"]:
            raise ValueError("Sparse retention origin differs")
        return config["round"]
    if not initialize:
        raise ValueError("Sparse training origin has not been initialized")
    beginning = state["rounds_completed"]
    marker.parent.mkdir(mode=0o700, exist_ok=True)
    save_json(marker, {"round": beginning, "stride": STRIDE})
    return beginning


def free():
    info = os.statvfs(ROOT)
    return info.f_bavail * info.f_frsize


def saved_points(state):
    n = state["rounds_completed"]
    cache = CLOUD / "dashboard" / dashboard.RACE_CACHE_FILE
    row = state["report"]
    points = dashboard.preferred_race_history(ROOT, n, Path(row["path"]), row["sha256"], cache_path=cache)
    by_round = {int(point["round"]): point for point in points}
    if n not in by_round or by_round[n].get("report_sha256") != row["sha256"]:
        raise ValueError(f"Missing committed curve evidence for r{n}")
    return cache


def protected_names(state, *, defer_missing_notebook=False):
    try:
        _, files, _, _ = resume_bundle.select(DATA)
    except ValueError as error:
        if not defer_missing_notebook or error.args != ("Missing or unsafe dependency Room4096-Live.ipynb",):
            raise
        notebook = DATA / "Room4096-Live.ipynb"
        try:
            notebook.lstat()
        except FileNotFoundError:
            emit("sparse_reclaim_deferred", round=state["rounds_completed"],
                 reason="missing_resume_bundle_notebook", path=str(notebook))
            return None
        raise
    result = protection.refs(protection.paths_in(state))
    for item in ROOT.glob("*.json"):
        result.update(protection.refs(protection.paths_in(json.loads(item.read_bytes()))))
    head = ROOT.relative_to(DATA).as_posix() + "/"
    result.update(name.removeprefix(head) for name in files if name.startswith(head))
    for directory in dict.fromkeys((UPLOAD, helpers)):
        retained = directory / "retained-roots.json"
        if retained.exists():
            result.update(protection.refs(protection.paths_in(json.loads(retained.read_bytes()))))
    return result


def candidates(rounds, protected, *, producers=None):
    grouped = defaultdict(list)
    for n in sorted(rounds):
        for leaf in sorted((ROOT / "work").glob(f"round-{n:06d}-train-*")):
            if producers is not None and leaf != producers.get(n):
                continue
            if not leaf.is_dir() or leaf.is_symlink():
                raise ValueError(f"Unsafe training directory: {leaf}")
            for file in leaf.glob("**/*"):
                if file.is_symlink():
                    raise ValueError(f"Unsafe training member: {file}")
                if not file.is_file():
                    continue
                if n % STRIDE == 0 and file.suffix != ".npz":
                    continue
                path = protection.ordinary(file)
                name = path.relative_to(ROOT).as_posix()
                stat = path.stat()
                if not protection.allowed(name, stat.st_size):
                    continue
                if any(str(parent) in protected for parent in (PurePosixPath(name), *PurePosixPath(name).parents)):
                    continue
                grouped[stat.st_dev, stat.st_ino].append((path, protection.stamp(stat)))
    return sorted((path, stamp) for group in grouped.values() if len(group) == group[0][1][-1]
                  for path, stamp in group)


def remove_visible(paths, endpoint, tag):
    if not paths:
        return 0
    before = free()
    log = ROOT / ".sparse-retention"
    log.mkdir(mode=0o700, exist_ok=True)
    stamp = uuid.uuid4().hex
    scope = log / f"r{endpoint}-{tag}-{stamp}.json"
    result = {"round": endpoint, "tag": tag, "status": "planned", "before": before,
              "paths": [path.relative_to(ROOT).as_posix() for path, _ in paths]}
    save_json(scope, result)
    for path, expected in paths:
        current = protection.stamp(protection.ordinary(path).stat())
        if current[:4] != expected[:4] or current[-1] > expected[-1]:
            raise RuntimeError(f"Historical training member changed: {path}")
        path.unlink()
    result.update(status="done", after=free())
    save_json(scope, result)
    emit("sparse_space_reclaimed", count=len(paths), round=endpoint, bytes_recovered=result["after"] - before, tag=tag)
    return len(paths)


def sparse_boundary(state):
    n = state["rounds_completed"]
    beginning = origin_round(state, initialize=True)
    if n <= beginning or state["pending"] is not None:
        return
    marker = ROOT / ".sparse-retention/last.json"
    previous = json.loads(marker.read_bytes()) if marker.exists() else {"through": beginning, "deferred": []}
    through = previous["through"]
    target = n - RECENT
    deferred = previous.get("deferred", range(beginning + 1, through + 1))
    rounds = {i for i in (*deferred, *range(through + 1, target + 1)) if i <= target}
    if not rounds:
        return
    try:
        cache = saved_points(state)
    except ValueError as exc:
        emit("sparse_reclaim_deferred", round=n, reason=str(exc))
        return
    receipts = json.loads(cache.read_bytes())["entries"]
    producers = {}
    held = set()
    for i in sorted(rounds):
        if not any((ROOT / "work").glob(f"round-{i:06d}-train-*")):
            continue
        entry = receipts.get(str(i), {})
        report_name = entry.get("report", "")
        if re.fullmatch(protection.pattern(i, "evaluate"), "work/" + report_name):
            report = ROOT / "work" / report_name / "round-report.json"
            try:
                raw = protection.ordinary(report).read_bytes()
                if hashlib.sha256(raw).hexdigest() == entry["sha256"]:
                    saved = json.loads(raw)
                    ref = saved["trainer_success"]
                    success = Path(ref["path"])
                    if (saved["round"] == i and success.parent.parent == ROOT / "work" and
                        re.fullmatch(protection.pattern(i, "train"), "work/" + success.parent.name) and
                        success.name == "trainer-success.json"):
                        raw = protection.ordinary(success).read_bytes()
                        record = json.loads(raw)
                        if (hashlib.sha256(raw).hexdigest() == ref["sha256"] and record["exit_code"] == 0 and
                            record["checkpoint"] == saved["current_checkpoint"]):
                            producers[i] = success.parent
            except (KeyError, ValueError, TypeError, OSError):
                pass
        if i not in producers:
            held.add(i)
    if producers:
        protected = protected_names(state, defer_missing_notebook=True)
        if protected is None:
            return
        remove_visible(candidates(producers, protected, producers=producers), n, "temporary")
        for i, train in producers.items():
            if any((i % STRIDE or p.suffix == ".npz") and protection.allowed(p.relative_to(ROOT).as_posix(), p.stat().st_size)
                   for p in train.rglob("*") if p.is_file()):
                held.add(i)
    if held:
        emit("sparse_reclaim_deferred", round=n, rounds=sorted(held))
    marker.parent.mkdir(mode=0o700, exist_ok=True)
    save_json(marker, {"through": max(through, target), "completed": n,
                       "deferred": sorted(set(held).union(i for i in deferred if target < i))})


def verified_producer(proof, state, inventory):
    n = proof["round"]
    reports = [name for name in inventory
               if re.fullmatch(protection.pattern(n, "evaluate") + "/round-report.json", name)]
    if len(reports) != 1:
        raise ValueError(f"Missing or ambiguous archived evaluation at r{n}")
    name = reports[0]
    if proof.get("report", name) != name or proof.get("report_sha256", inventory[name][1]) != inventory[name][1]:
        raise ValueError(f"Archived evaluation differs at r{n}")
    report = json.loads(protection.ordinary(ROOT / name).read_bytes())
    receipt = report["trainer_success"]
    path = Path(receipt["path"])
    # Receipts retain their canonical paths when the source is mounted for offline verification.
    base = Path(state.get("config", {}).get("trial_root", ROOT))
    relative = path.relative_to(base).as_posix()
    if (report["round"] != n or
            not re.fullmatch(protection.pattern(n, "train") + "/trainer-success.json", relative) or
            inventory.get(relative, (None, None))[1] != receipt["sha256"]):
        raise ValueError(f"Archived training producer differs at r{n}")
    success = json.loads(protection.ordinary(ROOT / relative).read_bytes())
    if success["exit_code"] != 0 or success["checkpoint"] != report["current_checkpoint"]:
        raise ValueError(f"Missing successful training receipt at r{n}")
    return (ROOT / relative).parent


def publish_reclaim_plan(path, plan):
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump({"sha256": protection.manifest_hash(plan), "plan": plan}, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def verified_reclaim_paths(proof, state, protected, plan_path, milestones):
    n = proof["round"]
    inventory = protection.inventory(n)
    producer = verified_producer(proof, state, inventory)
    live = {p.relative_to(ROOT).as_posix(): stamp for p, stamp in
            candidates([n], protected, producers={n: producer})}
    binding = {"version": 1, "round": n, "milestones": milestones, "source": proof["prune_source"],
               "proof_sha256": protection.manifest_hash(proof), "inventory_sha256": proof["members_sha256"],
               "producer": producer.relative_to(ROOT).as_posix()}
    if not os.path.lexists(plan_path):
        if protection.manifest_hash(inventory) != proof["members_sha256"]:
            raise ValueError(f"Archive inventory r{n} differs from the source")
        deletes = {name: {"file": inventory[name], "stamp": stamp} for name, stamp in live.items()}
        publish_reclaim_plan(plan_path, {"binding": binding, "deletes": deletes})
    record = json.loads(protection.ordinary(plan_path).read_bytes())
    plan = record["plan"]
    if record["sha256"] != protection.manifest_hash(plan) or plan["binding"] != binding:
        raise ValueError(f"Stored reclaim plan or proof differs at r{n}")
    # Reconstruct the certified pre-delete inventory using only absent, planned rows.
    # All surviving files (including protected files and other attempts) use fresh hashes.
    restored = inventory.copy()
    paths = []
    for name, row in plan["deletes"].items():
        rel = PurePosixPath(name)
        size, _ = row["file"]
        if (not rel.is_relative_to(producer.relative_to(ROOT)) or not protection.allowed(name, size) or
                (milestones and rel.suffix != ".npz") or
                any(p.as_posix() in protected for p in (rel, *rel.parents))):
            raise ValueError(f"Planned file is outside the current deletion policy: {name}")
        if name not in inventory:
            restored[name] = row["file"]
            continue
        now = live.get(name)
        before = row["stamp"]
        if (now is None or now[:4] != tuple(before[:4]) or now[-1] > before[-1] or
                tuple(row["file"]) != inventory[name]):
            raise ValueError(f"Planned file changed or became protected: {name}")
        paths.append((ROOT / name, now))
    if protection.manifest_hash(restored) != proof["members_sha256"]:
        raise ValueError(f"Archive inventory r{n} differs outside the verified deletion plan")
    return paths


def clear_preexisting(proof_path, maximum, milestones=False):
    require_helpers()
    obj = json.loads(proof_path.read_bytes())
    with (ROOT / ".writer.lock").open("r+b") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = (ROOT / "state.json").read_bytes()
        state = json.loads(raw)
        if state["pending"] is not None or state["status"] not in {"ready", "paused", "stopped"}:
            raise ValueError("Wait for a committed idle round")
        n = state["rounds_completed"]
        beginning = origin_round(state)
        eligible = {}
        marker = ROOT / ".sparse-retention/milestones.json"
        processed = json.loads(marker.read_bytes()) if marker.exists() else {}
        for proof in obj:
            r = proof["round"]
            if r > min(n - RECENT, maximum):
                continue
            if milestones and (r <= beginning or r % STRIDE != 0):
                continue
            if not milestones and (r > beginning or r % STRIDE == 0):
                continue
            if proof["prune_source"] != protection.source_id():
                raise ValueError(f"Archive r{r} came from a different instance or volume")
            if r in eligible and eligible[r] != proof:
                raise ValueError(f"Conflicting archive proofs for r{r}")
            if milestones and str(r) in processed:
                if processed[str(r)] != proof["members_sha256"]:
                    raise ValueError(f"Previously cleared milestone r{r} has a different receipt")
                if not os.path.lexists(marker.parent / f"verified-reclaim-r{r}.json"):
                    continue  # Legacy completion marker, before durable per-file plans.
            eligible[r] = proof
        if not eligible and milestones:
            emit("no_new_milestones_to_clear", round=n)
            return
        if not eligible:
            raise ValueError("No previously archived rounds were eligible")
        saved_points(state)
        protected = protected_names(state)
        paths = []
        for r, proof in sorted(eligible.items()):
            plan_path = marker.parent / f"verified-reclaim-r{r}.json"
            paths.extend(verified_reclaim_paths(proof, state, protected, plan_path, milestones))
        if (ROOT / "state.json").read_bytes() != raw:
            raise RuntimeError("The committed state changed")
        remove_visible(paths, n, "verified-milestones" if milestones else "verified-preexisting")
        if milestones:
            processed.update({str(row["round"]): row["members_sha256"] for row in obj
                              if row["round"] in eligible})
            marker.parent.mkdir(mode=0o700, exist_ok=True)
            save_json(marker, processed)


def train(resume, gpu_option_batch=None, rounds=None, checkpoint_minutes=None, **settings):
    require_helpers()
    sys.path.insert(0, str(CLOUD / "source"))
    import train_jc_room_auto as launch
    original = launch.archive_boundary

    # r292 model expansion retained the pre-expansion evaluation but repointed
    # its trainer success receipt to the expanded child. Leave the record on
    # disk and exclude this one identity from historical score comparisons.
    stored_preferred = launch._stored_preferred

    def stored(record, *, continuation=None):
        if isinstance(record, dict) and (record.get("evaluation") or {}).get("sha256") == (
            "7d85470821dad45ea21de01f9de0d2679809a8224f62f4356e89e824659d3c9e"
        ):
            launch.verify_artifact(record["evaluation"])
            return None
        return stored_preferred(record, continuation=continuation)

    launch._stored_preferred = stored

    def boundary(root, state, *, dry_run=False):
        if root != ROOT or dry_run:
            return original(root, state, dry_run=dry_run)
        sparse_boundary(state)
        return original(root, state)

    launch.archive_boundary = boundary
    argv = ["--root", str(ROOT), "--run"]
    argv.extend(("--rounds", str(rounds)) if rounds is not None else ("--continuous",))
    if checkpoint_minutes is not None:
        argv.extend(("--resident-checkpoint-minutes", str(checkpoint_minutes)))
    if resume:
        argv.append("--resume")
    if gpu_option_batch is not None:
        if not resume:
            raise ValueError("--gpu-option-batch requires --resume")
        argv.extend(("--gpu-option-batch", str(gpu_option_batch)))
    for flag, value in settings.items():
        if value is not None:
            if not resume:
                raise ValueError(f"--{flag} requires --resume")
            argv.extend(("--" + flag.replace("_", "-"), str(value)))
    try:
        return launch.main(argv)
    finally:
        launch.archive_boundary = original
        launch._stored_preferred = stored_preferred


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    clear = sub.add_parser("reclaim-existing")
    clear.add_argument("proof", type=Path)
    clear.add_argument("--through", type=int, required=True)
    clear.add_argument("--milestones", action="store_true")
    run = sub.add_parser("train")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--gpu-option-batch", type=int)
    run.add_argument("--rounds", type=int)
    run.add_argument("--checkpoint-minutes", type=int, choices=range(1, 61), metavar="1..60")
    options = ("workers", "episodes_per_batch", "update_blas_threads", "ppo_batch_size", "ppo_epochs")
    for key in options:
        run.add_argument("--" + key.replace("_", "-"), type=int)
    args = parser.parse_args()
    if args.mode == "reclaim-existing":
        clear_preexisting(args.proof, args.through, args.milestones)
    else:
        if args.rounds is not None and args.rounds < 1:
            parser.error("--rounds must be positive")
        return train(args.resume, args.gpu_option_batch, args.rounds, args.checkpoint_minutes,
                     **{key: getattr(args, key) for key in options})


if __name__ == "__main__":
    sys.exit(main())
