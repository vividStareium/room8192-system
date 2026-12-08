"""Package a paused Room8192 installation for the next AutoDL session (standard library)."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tarfile
import tempfile

PREFIX = "room8192-session/"
SCHEMA = "room8192-upload/v1"
ISOLATED = "review-20261204/isolated"
RECOVERY = ISOLATED + "/RESUME621"
BRANCH = RECOVERY + "/branch"
HISTORY = "autodl-tmp/room256-autodl-r132/work-r132"
TRAIN604 = HISTORY + "/work/round-000604-train-f104slqq/train"
BATCH620 = HISTORY + "/work/round-000620-train-lqx9wxlp/train/batch-0001"
IMPORTED = BRANCH + "/import/imported-r620.npz"
PROOF = ISOLATED + "/RESTORE620/logs/input-verification.json"
BASE_CURRENT = TRAIN604 + "/checkpoint.npz"
BASE_LINK = TRAIN604 + "/batch-0001/checkpoint.npz"
BLOCK = 4 << 20

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_bytes())

def raw_json(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()

def stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

def checked_name(name):
    require(isinstance(name, str) and name and PurePosixPath(name).as_posix() == name
            and not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
            and not any(c in name for c in "\\:\0"), f"Invalid archive member {name!r}")
    return name

def skip_output(path):
    return (path.name.endswith((".tar", ".tar.gz", ".tar.part", ".tar.receipt.json", ".pyc"))
            or path.name in {"__pycache__", ".writer.lock"} or path.name.startswith(".room8192-pack-"))

def walk(path):
    require(not path.is_symlink(), f"Unexpected symlink {path}")
    yield path
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if not skip_output(child):
                yield from walk(child)

def base_members(root):
    files = {}
    def add(path):
        files[path.relative_to(root).as_posix()] = path

    for name in ("autodl-tmp", "room4096-upload", RECOVERY):
        for path in walk(root / name) if name != RECOVERY else (root / name).iterdir():
            rel = path.relative_to(root).as_posix()
            if name == RECOVERY:
                if path.parent == root / RECOVERY and path.is_file() and (
                        path.suffix in {".py", ".md"} or path.name == "payload-copy.json"):
                    add(path)
                continue
            if rel.startswith(HISTORY + "/temp/"):
                continue
            if rel.startswith(HISTORY + "/work/"):
                if path.suffix == ".npz" and rel not in {BASE_CURRENT, BASE_LINK, TRAIN604 + "/start-checkpoint.npz"}:
                    continue
                if path.name == "tmp36gw4b4v":
                    continue
            add(path)
    for name in (PROOF, "room.py", "session_bundle.py", BRANCH + "/state.json"):
        add(root / name)
    for name in ("work", "temp", "profile", "import"):
        base = root / BRANCH / name
        if name in {"profile", "import"}:
            for path in walk(base):
                add(path)
        else:
            add(base)
    return files

def receipt_record(state):
    r, seed = state["rounds_completed"], state["next_seed"]
    require(type(r) is int and r >= 620 and type(seed) is int and 0 <= seed <= 2**32, "Invalid cursor")
    return dict(schema=SCHEMA, round=r, next_seed=seed)

def selection_pins(root, state, files):
    pins = {}
    for key, record in state.get("resident_selections", {}).items():
        n = int(key)
        require(str(n) == key and n % 20 == 0 and 0 < n <= state["rounds_completed"], "Invalid selection round")
        path = Path(record["path"])
        ledger = root / BRANCH / ".sparse-retention/selections"
        require(path.parent.parent == ledger and path.parent.name == f'r{n:06d}-{record["sha256"]}'
                and path.name == "selection.json", f"Invalid selection location {path}")
        row = read(path)
        require(row["schema"] == "room-resident-selection/v1" and row["round"] == n, "Selection identity differs")
        manifest = read(path.parent / "manifest.json")
        expected = {"manifest.json": row["point"]["manifest_sha256"]}
        for i, episode in enumerate(manifest["episodes"]):
            name = f"episode-{i:04d}.json.gz"
            require(episode["path"] == name and episode["job"]["seed"] == row["seed"] + i,
                    f"Selection manifest differs at r{n} episode {i}")
            expected[name] = episode["sha256"]
        require(row["files"] == expected and 0 < row["point"]["selected_count"] <=
                row["point"]["eligible_count"] <= len(manifest["episodes"]),
                "Selection file set differs")
        for member, digest in {**expected, "selection.json": record["sha256"]}.items():
            source = path.parent / member
            files[source.relative_to(root).as_posix()] = source
            pins[source] = digest
    return pins

def live_members(root, state):
    files = base_members(root)
    branch = root / BRANCH
    def add(path):
        require(path.is_relative_to(root), f"Dependency outside installation: {path}")
        files[path.relative_to(root).as_posix()] = path
    pins = selection_pins(root, state, files)
    for key in ("baseline", "current", "best", "previous"):
        role = state.get(key)
        if role:
            path = Path(role["path"])
            if path.exists() or key in {"baseline", "current"}:
                add(path)
                pins[path] = role["sha256"]
    # Evidence and plots can outlive a checkpoint. Preserve published attempts' non-weight
    # files, but only carry NPZs still used by the active state or its latest publication.
    for report in sorted((branch / "work").glob("round-*-evaluate-*/round-report.json")):
        row = read(report)
        n = row.get("round")
        if type(n) is not int or n > state["rounds_completed"]:
            continue
        success = row.get("trainer_success") or {}
        expected_prefix = f"round-{n:06d}-train-"
        producer = Path(success.get("path", ""))
        if (producer.parent.parent != branch / "work" or not producer.parent.name.startswith(expected_prefix)
                or producer.name != "trainer-success.json" or not producer.is_file()):
            continue
        proof = read(producer)
        if proof.get("exit_code") != 0 or proof.get("checkpoint") != row.get("current_checkpoint"):
            continue
        for folder in (report.parent, producer.parent):
            for p in walk(folder):
                if p.is_dir() or p.suffix in {".json", ".gz", ".csv", ".svg", ".log"}:
                    add(p)
        if str(report) == state["report"]["path"]:
            training = read(Path(proof["report"]["path"]))
            for p, digest in ((training["start_checkpoint"], training["start_checkpoint_sha256"]),
                              (training["checkpoint_publication"]["source"],
                               training["checkpoint_publication"]["source_sha256"])):
                add(Path(p))
                pins[Path(p)] = digest
    # Dashboard can append its own chart cache or curves under this work root.
    for p in branch.iterdir():
        if not skip_output(p) and p.is_file() and (p.suffix in {".json", ".csv", ".svg", ".log"} or p.name == "PAUSE"):
            add(p)
    sparse = branch / ".sparse-retention"
    if sparse.is_dir():
        for p in sparse.iterdir():
            if p.name != "selections" and not skip_output(p):
                for member in walk(p):
                    if member.is_dir() or member.suffix != ".npz":
                        add(member)
    return files, pins

def type_info(name, path, length=None):
    info = tarfile.TarInfo(PREFIX + checked_name(name))
    if length is None:
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
    else:
        info.size = length
        info.mode = (0o755 if name.endswith(".sh") or name.endswith("/japan_cup_passive_202652")
                     else 0o644)
    return info

class HashStream:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        n = self.stream.write(data)
        if n != len(data):
            raise OSError("Short archive write")
        self.digest.update(data)
        return n

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        return block

    def tell(self):
        return self.stream.tell()

def add_files(archive, files, previous=None, aliases=None, pins=None):
    """Digest the same source bytes written into the tar. Hardlinks only target earlier regulars."""
    rows = {n: ("file", size, "") for n, size in (previous or {}).items()}
    hashes = {}
    inodes = {}
    for name, path in sorted(files.items(), key=lambda pair: (pair[0] in (aliases or {}), pair[0])):
        if name in rows:
            continue
        before = path.lstat()
        require(not path.is_symlink() and path.resolve() == path.absolute(), f"Symlink dependency: {path}")
        if stat.S_ISDIR(before.st_mode):
            archive.addfile(type_info(name, path))
            rows[name] = ("dir", 0, "")
            continue
        require(stat.S_ISREG(before.st_mode), f"Invalid file type: {path}")
        info = type_info(name, path, before.st_size)
        identity = (before.st_dev, before.st_ino)
        target = (aliases or {}).get(name)
        if not target and before.st_nlink > 1 and before.st_ino and identity in inodes:
            target = inodes[identity]
        if target:
            require(target in rows and rows[target][:2] == ("file", before.st_size), f"Invalid hardlink {name}")
            info.type = tarfile.LNKTYPE
            info.linkname = PREFIX + target
            info.size = 0
            archive.addfile(info)
            rows[name] = ("hardlink", 0, info.linkname)
            canonical = files[target]
            if canonical in hashes:
                hashes[path] = (stamp(before), hashes[canonical][1])
        else:
            with path.open("rb") as source:
                reader = HashStream(source)
                archive.addfile(info, reader)
                require(stamp(os.fstat(source.fileno())) == stamp(before), f"File changed: {path}")
            rows[name] = ("file", info.size, "")
            hashes[path] = (stamp(before), reader.digest.hexdigest())
            if before.st_nlink > 1 and before.st_ino:
                inodes[identity] = name
        require(stamp(path.stat()) == stamp(before), f"File replaced: {path}")
        if path in (pins or {}):
            require(hashes[path][1] == pins[path], f"Digest differs: {name}")
    return rows, hashes

CURVE = "Room8192-training-curve.csv"
ORIGIN_CACHE = BRANCH + "/import/historical-race-history-cache-r604.json"

def training_curve(root, state, dashboard_dir=None):
    import csv
    sys.path.insert(0, str(dashboard_dir or (root / "autodl-tmp/room4096-cloud/dashboard")))
    try:
        import dashboard as chart
    finally:
        sys.path.pop(0)

    rows = {}
    def merge(point, subject, evidence, number=None, measure=None):
        n = point["round"] if number is None else number
        row = dict(round=n, source=point["source"], measurement_subject=subject,
                   evidence=evidence.relative_to(root).as_posix(), evidence_kind=measure,
                   **{k: point.get(k) for k in ("trained_seconds", "reference_seconds", "selected_count",
                                                 "eligible_count", "seed", "manifest_sha256")},
                   **(point.get("outcomes") or {}))
        old = rows.get(n)
        if old:
            import math
            require(all(old[k] == row[k] for k in ("source", "selected_count", "eligible_count"))
                    and all(math.isclose(old[k],row[k],abs_tol=1e-9,rel_tol=0)
                            for k in ("trained_seconds","reference_seconds")),
                    f"Conflicting recorded measurements at round {n}")
            for k in ("wins", "ties", "losses", "sample_count", "seed", "manifest_sha256"):
                if old.get(k) is not None and row.get(k) is not None:
                    require(old[k] == row[k], f"Conflicting {k} at round {n}")
                if row.get(k) is None and old.get(k) is not None:
                    row[k] = old[k]
        rows[n] = row

    csv_path = root / "autodl-tmp/room4096-cloud" / chart.CHART_FILE
    for p in chart.chart_seed(csv_path).values():
        subject = "holdout_exam" if p["source"] == "holdout_exam" else "historical_same_race_cohort"
        merge(p, subject, csv_path, measure="historical_csv")
    historical_state = read(root / BRANCH / "import/origin-state-r604.json")
    historical_prefix = PurePosixPath(historical_state["config"]["trial_root"])
    history = root / HISTORY
    def historic(path):
        rel = PurePosixPath(path).relative_to(historical_prefix)
        checked_name(rel.as_posix())
        return history / rel.as_posix()

    historical_report = historic(historical_state["report"]["path"])
    def verify_read(path, digest):
        content = path.read_bytes()
        require(hashlib.sha256(content).hexdigest() == digest, f"Curve evidence digest differs: {path}")
        return json.loads(content)
    base = verify_read(historical_report, historical_state["report"]["sha256"])
    def resident(doc, evidence, end, kind, after=0):
        points = chart.resident_curve_points(doc.get("resident_curve", []), 1, end)
        for p in points:
            if p["round"] > after or p["round"] not in rows:
                merge(p, "pre_update_parent", evidence, measure=kind)
    resident(base, historical_report, base["round"]-1, "r604_committed_resident_curve")
    imported_path = root / BRANCH / "import/crash-recovery-import.json"
    imported = verify_read(imported_path, "a6d9178d77aa35b79f80e4707faec9e1fba81526aad914dc560f2e1ef174d542")
    resident(imported, imported_path, 620, "r620_crash_recovery_import", after=604)

    def closing_row(doc, evidence):
        p = chart.reported_training_point(doc)
        if p:
            p["seed"] = (doc.get("train_seed_range") or {}).get("start")
            subject = "pre_update_parent" if doc.get("score_subject") == "rollout_parent" else "training_cohort"
            merge(p, subject, evidence, doc["round"], "committed_round_report")

    for folder, is_history in ((history / "work", True), (root / BRANCH / "work", False)):
        for path in sorted(folder.glob("round-*-evaluate-*/round-report.json")):
            doc = read(path)
            n = doc.get("round")
            if type(n) is not int or n > (604 if is_history else state["rounds_completed"]):
                continue
            ref = doc.get("trainer_success") or {}
            if not ref.get("path"):
                continue
            success = historic(ref["path"]) if is_history else Path(ref["path"])
            if (success.parent.parent != folder or not success.is_file() or
                    not success.parent.name.startswith(f"round-{n:06d}-train-")):
                continue
            confirmed = verify_read(success, ref["sha256"])
            if confirmed.get("exit_code") == 0 and confirmed.get("checkpoint") == doc.get("current_checkpoint"):
                closing_row(doc, path)
    if state["rounds_completed"] > 620:
        path = Path(state["report"]["path"])
        latest = verify_read(path, state["report"]["sha256"])
        resident(latest, path, state["rounds_completed"]-1, "committed_resident_curve", after=620)
        closing_row(latest, path)
    # The surviving r604 dashboard cache is the only packaged source for some
    # older times. Its measured rows are explicitly attributed to the cache.
    cache_path = root / ORIGIN_CACHE
    original_cache = root / "autodl-tmp/room4096-cloud/dashboard/race-history-cache.json"
    cache = read(original_cache if dashboard_dir is not None else cache_path)
    require(cache.get("schema") == chart.RACE_CACHE_SCHEMA and cache.get("root") == str(historical_prefix),
            "Unexpected historical chart cache")
    for key, entry in cache["entries"].items():
        n = int(key)
        if n in rows or not 1 <= n <= 604:
            continue
        p = entry["point"]
        require(p["round"] == n and re.fullmatch(r"[0-9a-f]{64}",entry["sha256"])
                and entry["report"].startswith(f"round-{n:06d}-evaluate-"), "Invalid cached measurement identity")
        checked = chart.resident_curve_points([p], n, n)[0]
        merge(checked, "training_cohort", cache_path, measure="historical_dashboard_cache")
    require(620 in rows and state["rounds_completed"] in rows, "Missing measured endpoint for training curve")
    output = io.StringIO(newline="")
    columns = ("round","source","measurement_subject","trained_seconds","reference_seconds","selected_count",
               "eligible_count","wins","ties","losses","sample_count","seed","manifest_sha256","evidence_kind","evidence")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[n] for n in sorted(rows))
    return output.getvalue().encode("utf-8")

def add_generated(archive, name, data, rows):
    require(name not in rows, f"Duplicate generated member {name}")
    archive.addfile(type_info(name, None, len(data)), io.BytesIO(data))
    rows[name] = ("file", len(data), "")

def add_metadata(archive, record, rows):
    payload = raw_json(record)
    archive.addfile(type_info("session.json", None, len(payload)), io.BytesIO(payload))
    rows["session.json"] = ("file", len(payload), "")

def check_archive(path, rows, record):
    seen = {}
    with tarfile.open(path, "r:") as archive:
        for info in archive:
            require(info.name.startswith(PREFIX), f"Unexpected tar root {info.name}")
            name = checked_name(info.name[len(PREFIX):])
            kind = "file" if info.isfile() else "dir" if info.isdir() else "hardlink" if info.islnk() else "unsupported"
            require(name not in seen and rows.get(name) == (kind, info.size, info.linkname), f"Unexpected member {name}")
            if info.islnk():
                require(info.linkname.startswith(PREFIX) and seen.get(info.linkname[len(PREFIX):]) == "file",
                        "Hardlink target unavailable")
            seen[name] = kind
            if name == "session.json":
                require(json.load(archive.extractfile(info)) == record, "Published metadata differs")
        archive.fileobj.seek(archive.offset)
        require(archive.fileobj.read(1024) == bytes(1024) and not archive.fileobj.read().strip(b"\0"),
                "Invalid archive end")
    require(rows.keys() == seen.keys(), "Missing tar members")

def sync_dir(path):
    if os.name == "posix":
        fd = os.open(path, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

def write_receipt(path, data):
    with path.open("xb") as fh:
        fh.write(raw_json(data))
        fh.flush()
        os.fsync(fh.fileno())

def idle(branch, state):
    pause = branch / "PAUSE"
    require(state["status"] in {"ready", "paused"} and (state["status"] == "paused" or pause.is_file())
            and state["pending"] is None and not state.get("compact_transition")
            and not (branch / "resident-progress.json").exists() and not (branch / "STOP").exists(),
            "Pack requires a paused, committed boundary with no pending resident batch")
    if pause.exists():
        require(not pause.is_symlink() and pause.is_file() and pause.stat().st_size == 0, "Malformed PAUSE marker")

def pack(output):
    import room
    root = Path(__file__).resolve().parent
    origin = room.coordinator()
    launch = origin.launch
    branch = root / BRANCH
    require(branch == room.ROOT and root == room.SESSION, "Wrong installation root")
    require(output.suffix == ".tar" and not output.is_symlink(), "Use a regular .tar output path")
    output = output.absolute()
    receipt = output.with_name(output.name + ".receipt.json")
    require(output.parent.is_dir(), "Output directory does not exist")
    slot = output.parent / (".room8192-pack-" + hashlib.sha256(output.name.encode()).hexdigest()[:24])
    with launch.writer_lock(branch):
        state_path = branch / "state.json"
        state_bytes = state_path.read_bytes()
        state = json.loads(state_bytes)
        idle(branch, state)
        room.check_binding(origin, state)
        record = receipt_record(state)
        state_digest = hashlib.sha256(state_bytes).hexdigest()
        if output.exists():
            # A crash after linking the complete tar but before linking its receipt is recoverable.
            staged = slot / "receipt.json"
            if not receipt.exists() and staged.is_file() and (slot / "session.tar").is_file():
                require(os.path.samefile(output, slot / "session.tar"), "Existing output is a different file")
                proof = read(staged)
                require(proof["state_sha256"] == state_digest and proof["archive"] == output.name
                        and output.stat().st_size == proof["bytes"], "Existing publication differs")
                os.link(staged, receipt)
                sync_dir(output.parent)
                shutil.rmtree(slot)
                return proof
            if receipt.is_file():
                proof = read(receipt)
                require(all(proof.get(k) == v for k, v in record.items()) and proof.get("state_sha256") == state_digest
                        and proof.get("archive") == output.name and proof.get("bytes") == output.stat().st_size,
                        "Output already exists for a different publication")
                require(launch.sha(output) == proof["sha256"], "Existing archive digest differs")
                if (slot / "session.tar").is_file() and os.path.samefile(output, slot / "session.tar"):
                    shutil.rmtree(slot)
                return proof
            raise FileExistsError(output)
        require(not receipt.exists(), "Orphan receipt at output path")
        if slot.exists():
            require(slot.is_dir() and not slot.is_symlink() and (slot / "owner.json").is_file()
                    and read(slot / "owner.json") == {"output": str(output), "branch": str(branch)}
                    and all(p.name in {"owner.json", "session.tar", "receipt.json"} for p in slot.iterdir()),
                    "Unrecognized staging directory")
            shutil.rmtree(slot)
        files, pins = live_members(root, state)
        slot.mkdir(mode=0o700)
        write_receipt(slot / "owner.json", {"output": str(output), "branch": str(branch)})
        temp = slot / "session.tar"
        try:
            with temp.open("xb", buffering=8 << 20) as fh:
                sink = HashStream(fh)
                with tarfile.open(fileobj=sink, mode="w", format=tarfile.PAX_FORMAT, copybufsize=BLOCK) as archive:
                    rows, hashes = add_files(archive, files, pins=pins)
                    add_generated(archive, CURVE, training_curve(root, state), rows)
                    add_metadata(archive, record, rows)
                fh.flush()
                os.fsync(fh.fileno())
                size = fh.tell()
            # Native verification reuses digests of unchanged archived bytes, including large NPZs.
            original_sha = launch.sha
            def measured_sha(path):
                path = Path(path)
                cached = hashes.get(path)
                if cached is not None:
                    require(stamp(path.stat()) == cached[0], f"Dependency changed while packing: {path}")
                    return cached[1]
                require(not path.is_relative_to(root), f"Verified dependency missing from package: {path}")
                return original_sha(path)
            launch.sha = measured_sha
            try:
                launch.verify_committed_artifacts(state)
                opt = launch.inspect_room_npz(Path(state["current"]["path"]))
                require(opt["adam_present"] and opt["adam_iteration"] > 0, "Missing committed Adam state")
            finally:
                launch.sha = original_sha
            idle(branch, json.loads(state_path.read_bytes()))
            require(state_bytes == state_path.read_bytes(), "Committed state changed during pack")
            check_archive(temp, rows, record)
            proof = dict(record, archive=output.name, bytes=size, sha256=sink.digest.hexdigest(),
                         state_sha256=state_digest, adam_iteration=opt["adam_iteration"])
            write_receipt(slot / "receipt.json", proof)
            sync_dir(slot)
            os.link(temp, output)
            sync_dir(output.parent)
            os.link(slot / "receipt.json", receipt)
            sync_dir(output.parent)
        finally:
            if not output.exists() or receipt.exists():
                shutil.rmtree(slot)
        return proof

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pack").add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(pack(args.output), ensure_ascii=False))

if __name__ == "__main__":
    main()
