"""Room4096 standalone continuation snapshot. Python 3.11+, standard library."""
import argparse
import csv
import errno
import gzip
import re
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import ast
import struct

DATA = Path("/root/autodl-tmp")
PACKAGE = "room4096-cloud"
WORK = "room256-autodl-r132/work-r132"
STATE = WORK + "/state.json"
HELPER = PACKAGE + "/tools/resume_bundle.py"
UPLOAD_DIR = PACKAGE + "/tools/room4096-upload"
UPLOAD_FILES = ("sparse_room.py", "prune_round.py", "round_backup.py", "resume_bundle.py")
MANIFEST = "Room4096-resume-manifest.json"
SCHEMA = "room4096-standalone/v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_counters(number, next_seed):
    check(type(number) is int and number >= 0, "Invalid completed round")
    # The next seed is an exclusive endpoint when the uint32 reservation is exhausted.
    check(type(next_seed) is int and 0 <= next_seed <= 2**32, "Invalid next seed")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe(name):
    p = PurePosixPath(name)
    check(p.parts and not p.is_absolute() and p.as_posix() == name and
          not any(part in (".", "..") or ":" in part or "\\" in part for part in p.parts),
          f"Unexpected archive path {name!r}")
    return name


def relative(cloud_path):
    return safe(PurePosixPath(cloud_path).relative_to("/root/autodl-tmp").as_posix())


def read(path):
    return json.loads(path.read_bytes())


def records(obj):
    if isinstance(obj, dict):
        if {"path", "sha256"} <= obj.keys():
            yield obj
        for value in obj.values():
            yield from records(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from records(value)


def adam(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        keys = {n for n in names if n.startswith("adam_") and n.endswith(".npy")}
        check(len(names) == len(set(names)) and {"adam_iteration.npy", "adam_version.npy"} <= keys,
              "Missing or ambiguous Adam state")
        first = {n.removeprefix("adam_first_") for n in keys if n.startswith("adam_first_")}
        second = {n.removeprefix("adam_second_") for n in keys if n.startswith("adam_second_")}
        check(first and first == second, "Unpaired Adam moments")
        raw = z.read("adam_iteration.npy")
        check(raw[:8] == b"\x93NUMPY\x01\x00", "Unexpected iteration NPY")
        end = 10 + int.from_bytes(raw[8:10], "little")
        header = ast.literal_eval(raw[10:end].decode("latin1").strip())
        check(header["shape"] in ((), (1,)) and header["descr"] in ("<i8", "<i4"),
              "Unexpected iteration dtype or shape")
        iteration = struct.unpack("<q" if header["descr"] == "<i8" else "<i", raw[end:])[0]
        check(iteration > 0, "Invalid Adam iteration")
        return {"members": len(keys), "moment_pairs": len(first), "iteration": iteration}


def select(root):
    state = read(root / STATE)
    check(state["schema"] == "jc-room-auto-training/v1", "Unexpected state schema")
    check_counters(state.get("rounds_completed"), state.get("next_seed"))
    files, pins, dirs = {}, {}, set()

    def add(name, pin=None):
        name = safe(name)
        p = root / name
        check(p.resolve().is_relative_to(root.resolve()) and p.is_file() and not p.is_symlink(),
              f"Missing or unsafe dependency {name}")
        files[name] = p
        if pin:
            check(pins.setdefault(name, pin) == pin, f"Conflicting pin {name}")
        return p

    def tree(name):
        directory = root / safe(name)
        check(directory.is_dir() and not directory.is_symlink(), f"Missing tree {name}")
        dirs.add(name)
        for p in directory.rglob("*"):
            key = p.relative_to(root).as_posix()
            if "__pycache__" in p.parts:
                continue
            check(not p.is_symlink(), f"Unexpected symlink {p}")
            if p.is_dir():
                dirs.add(key)
            else:
                add(key)

    def ref(record):
        name = relative(record["path"])
        return add(name, record["sha256"])

    def collect_ref(record):
        name = relative(record["path"])
        if name.endswith(".json") and (name == preference_name or name.startswith(WORK + "/profile/preferences/")):
            if os.path.lexists(root / name):
                add(name)
        elif name.startswith(PACKAGE + "/source/") and name.endswith(".py"):
            add(name)
        else:
            ref(record)

    add(STATE)
    # The launcher's run branch lstat()s these even in an otherwise empty restore.
    for name in ("work", "temp", "profile"):
        key = WORK + "/" + name
        check((root / key).is_dir(), f"Required launcher directory missing: {key}")
        dirs.add(key)
    config = state["config"]
    check(relative(config["trial_root"]) == WORK, "Work root differs")
    preference_name = relative(config["preferences_path"]) if config.get("preferences_path") else None
    preferred = config.get("train_preferred_score") is True
    required_models = {state[role]["path"] for role in ("current", "baseline") if state.get(role)}
    for key, value in state.items():
        if preferred and key in ("best", "previous") and value and value["path"] not in required_models:
            value = value.get("evaluation")
        for item in records(value):
            collect_ref(item)
    if state.get("compact_transition"):
        ref(read(ref(state["compact_transition"]))["checkpoint"])
    tree(PACKAGE + "/source")
    tree(WORK + "/assets")
    tree(WORK + "/profile")
    if preference_name and os.path.lexists(root / preference_name):
        add(preference_name)
    for name in ["cloud-profile.json", "Room-Training.ipynb"]:
        add(PACKAGE + "/" + name)
    add("Room4096-Live.ipynb")
    dashboard = root / PACKAGE / "dashboard"
    for p in dashboard.iterdir():
        if p.is_file() and p.suffix in {".py", ".js", ".css", ".html", ".sh", ".json", ".csv"}:
            add(p.relative_to(root).as_posix())
    for name in ("dashboard.py", "room_tuning.py", "room_notebook.py", "serve-cloud.sh", "app.js", "index.html"):
        add(PACKAGE + "/dashboard/" + name)
    add(PACKAGE + "/Room4096-chart-history.csv")
    # Carry the sparse launcher's sibling modules, also when repacking a data-only restore.
    upload = root.parent / "room4096-upload"
    if not upload.exists():
        upload = root / UPLOAD_DIR
    check(upload.is_dir() and not upload.is_symlink(), f"Missing upload tools: {upload}")
    for name in UPLOAD_FILES:
        path = upload / name
        check(path.is_file() and not path.is_symlink(), f"Missing upload dependency: {path}")
        files[UPLOAD_DIR + "/" + name] = path
    for marker in ["PAUSE", "STOP"]:
        if (root / WORK / marker).exists():
            add(WORK + "/" + marker)

    release = state["release"]
    descriptor = read(add(relative(release["descriptor_path"]), release["descriptor_sha256"]))
    add(relative(descriptor["exe_path"]), descriptor["exe_sha256"])
    add(relative(descriptor["manifest_path"]), descriptor["manifest_sha256"])
    tree(relative(descriptor["data_dir"]))
    for license_path in (root / relative(descriptor["exe_path"])).parent.iterdir():
        if any(word in license_path.name for word in ("LICENSE", "NOTICE")):
            add(license_path.relative_to(root).as_posix())

    # Preferred-score history binds checkpoint identities through the producer's
    # success, report and freeze; old weight files are optional for the launcher.
    report = read(ref(state["report"]))
    check(type(report.get("round")) is int and report["round"] == state["rounds_completed"], "Report round differs")
    def evidence(item):
        if preferred and item["path"].endswith(".npz") and item["path"] not in required_models:
            if relative(item["path"]) not in files:
                return
        collect_ref(item)

    for item in records(report):
        evidence(item)
    success = read(ref(report["trainer_success"]))
    check(success["exit_code"] == 0 and all(success["checkpoint"][k] == state["current"][k]
          for k in ("path", "sha256")), "Current checkpoint/receipt mismatch")
    for item in records(success):
        collect_ref(item)
    for role in ("previous", "best", "baseline", "current"):
        evaluation = (state.get(role) or {}).get("evaluation")
        if evaluation:
            measurement = read(ref(evaluation)).get("measurement")
            for item in records(measurement):
                evidence(item)

    # Current dashboard cohort details read the committed batch's manifest/episodes.
    # Producer checkpoints already have exact pins above.
    def selection_files(attempt):
        for p in attempt.rglob("*"):
            if p.is_file() and (p.suffix == ".json" or p.name.endswith(".json.gz")):
                add(p.relative_to(root).as_posix())

    for pinned in (state["report"], report["trainer_success"]):
        selection_files(ref(pinned).parent)

    # Collect only selection records tied to a successful, committed stride round.
    # Older sparse roots can contain just a pinned historical evaluation.
    candidates = {}
    for path in (root / WORK / "work").glob("round-*-evaluate-*/round-report.json"):
        match = re.fullmatch(r"round-(\d{6})-evaluate-.+", path.parent.name)
        if match:
            n = int(match[1])
            if 0 < n < state["rounds_completed"] and n % 20 == 0:
                candidates.setdefault(n, []).append(path)
    for n, paths in candidates.items():
        pin = None
        if len(paths) != 1:
            cache_file = dashboard / "race-history-cache.json"
            cache = read(cache_file)["entries"] if cache_file.is_file() else {}
            proof = cache.get(str(n), {})
            paths = [path for path in paths if path.parent.name == proof.get("report")]
            pin = proof.get("sha256")
        check(len(paths) == 1, f"Ambiguous historical selection report at round {n}")
        path = add(paths[0].relative_to(root).as_posix(), pin)
        historical = read(path)
        check(historical.get("round") == n, f"Historical selection round differs: {path}")
        success_path = ref(historical["trainer_success"])
        check(success_path.parent.parent == root / WORK / "work" and
              success_path.parent.name.startswith(f"round-{n:06d}-train-") and
              success_path.name == "trainer-success.json",
              f"Historical producer differs: {path}")
        receipt = read(success_path)
        check(receipt["exit_code"] == 0 and receipt["checkpoint"] == historical["current_checkpoint"],
              f"Historical success/checkpoint mismatch: {path}")
        for key in ("report", "freeze"):
            ref(receipt[key])
        selection_files(path.parent)
        selection_files(success_path.parent)
    retention = WORK + "/.sparse-retention"
    if (root / retention).exists():
        tree(retention)

    pending = state.get("pending")
    if pending:
        check(pending["round"] == state["rounds_completed"] + 1 and
              pending["seed_start"] == state["next_seed"] and
              pending["seed_end"] == pending["seed_start"] + config["episodes_per_batch"],
              "Pending round or seeds diverged")
        attempt = pending.get("attempt")
        if attempt:
            name = relative(attempt)
            check(str(PurePosixPath(name).parent) == WORK + "/work", "Invalid pending attempt")
            tree(name)
        # A round can have multiple attempts and evaluation directories.
        for p in (root / WORK / "work").glob(f'round-{pending["round"]:06d}-*'):
            tree(p.relative_to(root).as_posix())
    files[HELPER] = Path(__file__).resolve()
    return state, files, pins, dirs


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def make_bundle(root, output, modes=None, expected=None, chart_snapshot=None):
    check(not output.exists(), f"Output exists: {output}")
    state_sha = digest(root / STATE)
    state, files, pins, dirs = select(root)
    check(not expected or state_sha == expected, "State changed")
    if chart_snapshot:
        files.update(chart_snapshot)
    pins[STATE] = state_sha
    manifest = {"schema": SCHEMA, "round": state["rounds_completed"], "next_seed": state["next_seed"],
                "state_sha256": state_sha, "pending": state["pending"], "current": state["current"],
                "adam": adam(root / relative(state["current"]["path"])), "files": {}, "dirs": sorted(dirs)}
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".part", delete=False) as f:
        temp = Path(f.name)
    try:
        with tarfile.open(temp, "w:gz", compresslevel=1, copybufsize=1 << 20) as archive:
            for name in sorted(dirs):
                entry = tarfile.TarInfo(name)
                entry.type, entry.mode = tarfile.DIRTYPE, 0o755
                archive.addfile(entry)
            for name, path in sorted(files.items()):
                before = path.stat()
                entry = tarfile.TarInfo(name)
                entry.size = before.st_size
                entry.mode = (modes or {}).get(name, stat.S_IMODE(before.st_mode)) & 0o777
                with path.open("rb") as stream:
                    reader = HashReader(stream)
                    archive.addfile(entry, reader)
                    actual = reader.hash.hexdigest()
                after = path.stat()
                check((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                      f"File changed during packaging: {name}")
                check(name not in pins or actual == pins[name], f"Pinned SHA differs: {name}")
                manifest["files"][name] = {"size": entry.size, "sha256": actual, "mode": entry.mode}
            check(digest(root / STATE) == state_sha, "State changed during packaging")
            payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1).encode("utf8")
            entry = tarfile.TarInfo(MANIFEST)
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
        size, checksum = temp.stat().st_size, digest(temp)
        if os.name == "nt":
            os.rename(temp, output)
        else:
            try:
                os.link(temp, output)
            except OSError as exc:
                unsupported = (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL)
                if exc.errno not in unsupported:
                    raise
                # Linux transfer volumes can support exclusive rename but not hard links.
                import ctypes
                libc = ctypes.CDLL(None, use_errno=True)
                rename = getattr(libc, "renameat2", None)
                if rename is None or rename(-100, os.fsencode(temp), -100, os.fsencode(output), 1) != 0:
                    err = ctypes.get_errno()
                    if rename is not None and err not in unsupported:
                        raise OSError(err, os.strerror(err), str(output))
                    # Serialize cooperating publishers on filesystems without no-replace rename.
                    import fcntl
                    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        fcntl.flock(directory, fcntl.LOCK_EX)
                        check(not os.path.lexists(output), f"Output exists: {output}")
                        os.rename(temp, output)
                    finally:
                        os.close(directory)
    finally:
        temp.unlink(missing_ok=True)
    return {"archive": str(output), "bytes": size, "sha256": checksum,
            "files": len(files), "dirs": len(dirs), "round": manifest["round"], "adam": manifest["adam"]}


def read_archive(bundle, expected, root=None):
    """Use the same open file for the transport check and the payload checks."""
    rows, dirs, manifest, state = {}, set(), None, None
    with bundle.open("rb") as source:
        before = os.fstat(source.fileno())
        check(hashlib.file_digest(source, "sha256").hexdigest() == expected, "Archive SHA-256 mismatch")
        source.seek(0)
        with gzip.GzipFile(fileobj=source) as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as archive:
                for entry in archive:
                    name = safe(entry.name)
                    check(name not in rows and name not in dirs and (name != MANIFEST or manifest is None),
                          f"Duplicate member {name}")
                    path = root / name if root is not None else None
                    if entry.isdir():
                        check(name != MANIFEST, "Invalid manifest")
                        dirs.add(name)
                        if path is not None:
                            path.mkdir(parents=True, exist_ok=True)
                        continue
                    check(entry.isfile(), f"Unexpected member {name}")
                    with archive.extractfile(entry) as stream:
                        if name in (STATE, MANIFEST):
                            data = stream.read()
                            if name == STATE:
                                state = json.loads(data)
                            else:
                                manifest = json.loads(data)
                            checksum = hashlib.sha256(data).hexdigest()
                            if path is not None:
                                path.parent.mkdir(parents=True, exist_ok=True)
                                with path.open("xb") as dest:
                                    dest.write(data)
                        elif path is not None:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            reader = HashReader(stream)
                            with path.open("xb") as dest:
                                shutil.copyfileobj(reader, dest, 1 << 20)
                            checksum = reader.hash.hexdigest()
                        else:
                            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                    if path is not None:
                        os.chmod(path, entry.mode & 0o777)
                    if name != MANIFEST:
                        rows[name] = dict(size=entry.size, mode=entry.mode & 0o777, sha256=checksum)
            while compressed.read(1 << 20):
                pass  # Check the gzip trailer even when the TAR reader stopped earlier.
        check(isinstance(manifest, dict) and manifest.get("schema") == SCHEMA and
              rows == manifest.get("files") and sorted(dirs) == manifest.get("dirs"),
              "Archive members differ from manifest")
        check(isinstance(state, dict) and state.get("schema") == "jc-room-auto-training/v1" and
              rows[STATE]["sha256"] == manifest.get("state_sha256") and
              all(key in state and field in manifest and state[key] == manifest[field] for key, field in
                  (("rounds_completed", "round"), ("next_seed", "next_seed"), ("pending", "pending"),
                   ("current", "current"))), "Manifest disagrees with state")
        check_counters(state["rounds_completed"], state["next_seed"])
        check_counters(manifest["round"], manifest["next_seed"])
        model = relative(state["current"]["path"])
        check(model in rows and rows[model]["sha256"] == state["current"]["sha256"], "Model SHA differs")
        if root is None:
            # The state may follow the model in an older archive. Reuse the verified open handle.
            source.seek(0)
            with tarfile.open(fileobj=source, mode="r:gz") as archive, archive.extractfile(model) as checkpoint:
                optimizer = adam(checkpoint)
        else:
            optimizer = adam(root / model)
        check(optimizer == manifest.get("adam"), "Restored Adam differs")
        after = os.fstat(source.fileno())
        check((after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns),
              "Archive changed during validation")
    return manifest, before.st_size


def verify(bundle, expected):
    manifest, size = read_archive(bundle, expected)
    return dict(round=manifest["round"], files=len(manifest["files"]), dirs=len(manifest["dirs"]),
                sha256=expected, bytes=size, state_sha256=manifest["state_sha256"])


def prepare_restore(bundle, expected, stage, instance_root):
    data = stage / "autodl-tmp" if instance_root else stage
    data.mkdir(parents=True)
    manifest, _ = read_archive(bundle, expected, data)
    if instance_root:
        for name in UPLOAD_FILES:
            check(UPLOAD_DIR + "/" + name in manifest["files"],
                  f"Bundle lacks upload entry {name} required by --instance-root")
        shutil.copytree(data / UPLOAD_DIR, stage / "room4096-upload")
    return dict(round=manifest["round"], next_seed=manifest["next_seed"], files=len(manifest["files"]),
                directories=len(manifest["dirs"]), adam=manifest["adam"], state_sha256=manifest["state_sha256"])


def restore(bundle, root, expected, *, instance_root=False):
    root = root.absolute()
    root.parent.mkdir(parents=True, exist_ok=True)

    def empty_target():
        check(not root.is_symlink() and (not root.exists() or root.is_dir() and not any(root.iterdir())),
              "Restore requires an empty destination")

    marker = root / ".room-restore-pending.json"
    transaction = {"archive_sha256": expected, "instance_root": instance_root}
    retry = os.path.lexists(marker)
    if retry:
        check(root.is_dir() and not root.is_symlink() and not marker.is_symlink() and
              marker.is_file() and read(marker) == transaction, "Different pending restore")
    else:
        empty_target()
    # A filesystem root cannot itself be replaced by rename. Keep staged entries
    # on that volume and move the state-bearing subtree last.
    mounted = retry or root.is_mount()
    with tempfile.TemporaryDirectory(dir=root if mounted else root.parent, prefix=".room-restore-") as tmp:
        stage = Path(tmp) / "ready"
        result = prepare_restore(bundle, expected, stage, instance_root)
        if mounted:
            present = set(root.iterdir()) - {Path(tmp), marker}
            if retry:
                for target in present:
                    check(same_restored_tree(stage / target.name, target), f"Pending restore differs: {target}")
            else:
                check(not present, "Restore target changed")
                with marker.open("x", encoding="utf8") as stream:
                    json.dump(transaction, stream)
            moved = []
            last = "autodl-tmp" if instance_root else WORK.split("/")[0]
            try:
                for child in sorted(stage.iterdir(), key=lambda p: (p.name == last, p.name)):
                    target = root / child.name
                    if target in present:
                        continue
                    check(not os.path.lexists(target), f"Restore target changed: {target}")
                    child.rename(target)
                    moved.append(target)
            except BaseException:
                try:
                    for target in reversed(moved):
                        target.rename(stage / target.name)
                except OSError as rollback_error:
                    raise RuntimeError("Restore rollback is incomplete; retry the same archive") from rollback_error
                if not retry:
                    marker.unlink()
                raise
            marker.unlink()
        else:
            empty_target()
            try:
                if root.exists():
                    os.chmod(stage, stat.S_IMODE(root.stat().st_mode))
                    if os.name == "nt":
                        root.rmdir()  # Windows cannot rename over an existing empty directory.
                stage.rename(root)
            except OSError:
                empty_target()
                raise
    return result


def same_restored_tree(staged, published):
    """Only reuse entries whose names and bytes match this verified archive."""
    if staged.is_symlink() or published.is_symlink():
        return False
    if staged.is_file():
        return published.is_file() and digest(staged) == digest(published)
    if not staged.is_dir() or not published.is_dir():
        return False
    names = {path.name for path in staged.iterdir()}
    return names == {path.name for path in published.iterdir()} and all(
        same_restored_tree(staged / name, published / name) for name in names)


def freeze_chart(directory, state):
    sys.path.insert(0, str(DATA / PACKAGE / "dashboard"))
    import dashboard
    work = DATA / WORK
    cache = directory / dashboard.RACE_CACHE_FILE
    source_cache = DATA / PACKAGE / "dashboard" / cache.name
    if source_cache.exists():
        shutil.copyfile(source_cache, cache)
    shown = dashboard.preferred_race_history(work, state["rounds_completed"],
                Path(state["report"]["path"]), state["report"]["sha256"], cache_path=cache)
    seed = DATA / PACKAGE / dashboard.CHART_FILE
    check(seed.is_file(), "Missing existing chart seed")
    merged = dashboard.with_chart_history({"race_history": shown}, seed)
    check("chart_error" not in merged, str(merged.get("chart_error")))
    output = directory / seed.name
    with output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, dashboard.CHART_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for point in merged["race_history"]:
            row = {k: point[k] for k in dashboard.CHART_COLUMNS if k in point}
            row.setdefault("source", "same_race")
            row.update(point.get("outcomes", {}))
            writer.writerow(row)
    points = dashboard.chart_seed(output)
    check(points and max(points) <= state["rounds_completed"], "Chart exceeds committed state")
    missing = sorted(set(range(1, state["rounds_completed"] + 1)) - points.keys())
    print(json.dumps({"chart_points": len(points), "missing_chart_rounds": missing}), file=sys.stderr)
    result = {PACKAGE + "/" + seed.name: output}
    if cache.exists():
        result[PACKAGE + "/dashboard/" + cache.name] = cache
    return result


def cloud_pack(output, expected):
    import fcntl
    root = DATA / WORK
    fd = os.open(root / ".writer.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(root / "state.json")
        check(state["status"] in ("paused", "ready", "stopped"), "Wait for a committed idle boundary")
        sha = digest(root / "state.json")
        check(not expected or sha == expected, "Requested state differs")
        launcher = DATA / PACKAGE / "source/train_jc_room_auto.py"
        subprocess.run([state["config"]["runtime"], "-B", str(launcher), "--root", str(root),
                        "--preflight", "--skip-device-check"], check=True, stdout=sys.stderr)
        with tempfile.TemporaryDirectory(prefix="room-chart-") as tmp:
            snapshot = freeze_chart(Path(tmp), state)
            return make_bundle(DATA, output, expected=sha, chart_snapshot=snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="Package the idle canonical cloud work root under its writer lock")
    pack.add_argument("output", type=Path)
    pack.add_argument("--expect-state-sha256")
    verify_cmd = commands.add_parser("verify", help="Read and hash the archive and every payload without extracting")
    verify_cmd.add_argument("archive", type=Path)
    verify_cmd.add_argument("--sha256", required=True)
    unpack = commands.add_parser("restore", help="Verify archive and restore into an empty data root")
    unpack.add_argument("archive", type=Path)
    unpack.add_argument("destination", type=Path)
    unpack.add_argument("--sha256", required=True)
    unpack.add_argument("--instance-root", action="store_true",
                        help="Restore autodl-tmp and room4096-upload under one empty instance directory")
    args = parser.parse_args()
    if args.command == "pack":
        result = cloud_pack(args.output, args.expect_state_sha256)
    elif args.command == "verify":
        result = verify(args.archive, args.sha256)
    else:
        result = restore(args.archive, args.destination, args.sha256, instance_root=args.instance_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
