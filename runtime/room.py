"""Operate this Room8192 installation with the bundled resident training coordinator."""
import argparse
from functools import cache
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile

SESSION = Path(__file__).resolve().parent
CLOUD = SESSION / "autodl-tmp/room4096-cloud"
RECOVERY = SESSION / "review-20261204/isolated/RESUME621"
ROOT = RECOVERY / "branch"
STATE = ROOT / "state.json"
IMPORT = ROOT / "import"
BOUND_RECEIPT = IMPORT / "session-import-r620.json"
BOUND_NATIVE = IMPORT / "session-native-release.json"
INITIAL_STATE = "03c4c5b7d1e1087e1f120524bb766d323e9d9bcf2005e6c8055d3931efdcafa7"
INITIAL_RECEIPT = "a6d9178d77aa35b79f80e4707faec9e1fba81526aad914dc560f2e1ef174d542"
INTEGER_SETTINGS = ("workers", "episodes-per-batch", "update-blas-threads", "gpu-option-batch",
                    "ppo-batch-size", "ppo-epochs")
SETTINGS = (*INTEGER_SETTINGS, "ppo-learning-rate")


@cache
def coordinator():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use the Linux training Python for this command")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RECOVERY))
    import crash_origin as origin
    if origin.ROOT != ROOT or origin.SNAP != SESSION:
        raise RuntimeError("Imported recovery module belongs to another installation")
    origin.RECEIPT = BOUND_RECEIPT
    origin.install_reader()
    return origin


def rebind(value, old):
    """Translate only absolute paths under the verified source snapshot, preserving historical JSON."""
    if isinstance(value, list):
        return [rebind(item, old) for item in value]
    if isinstance(value, dict):
        return {key: rebind(item, old) for key, item in value.items()}
    if isinstance(value, str) and PurePosixPath(value).is_relative_to(old):
        relative = PurePosixPath(value).relative_to(old)
        if ".." in relative.parts:
            raise ValueError("Invalid relative path in imported state")
        return str(SESSION.joinpath(*relative.parts))
    return value


def check_binding(origin, state):
    launch = origin.launch
    launch.require(state["schema"] == launch.SCHEMA and type(state["rounds_completed"]) is int
                   and state["config"].get("resident_checkpoint_minutes")
                   and state["rounds_completed"] >= 620 and type(state["next_seed"]) is int
                   and state["config"]["trial_root"] == str(ROOT)
                   and state["crash_recovery_import"]["path"] == str(BOUND_RECEIPT)
                   and state["release"]["descriptor_path"] == str(BOUND_NATIVE), "Run prepare for this installation")
    launch.verify_continuation(ROOT, state)
    launch.verify_artifact(state["crash_recovery_import"])
    receipt = launch.read_json(BOUND_RECEIPT)
    launch.require(receipt["round"] == 620 and receipt["next_seed"] == 1800063933
                   and receipt["schema"] == origin.SCHEMA and receipt["checkpoint"]["sha256"] == origin.PAYLOAD
                   and receipt["parameter_sha256"] == origin.PARAM and receipt["adam_iteration"] == 32926
                   and state["continuation"]["origin_state"] == {"path": str(origin.BASE_FILE), "sha256": origin.BASE}
                   and state["continuation"]["origin_work_root"] == origin.OLD, "Wrong recovery origin")
    if state["rounds_completed"] == 620:
        launch.require(state["next_seed"] == receipt["next_seed"] and state["report"] == state["crash_recovery_import"]
                       and receipt["checkpoint"] == {k: state["current"][k] for k in ("path", "sha256")},
                       "The imported cursor or checkpoint differs")
    else:
        path = launch.local_path(state["report"]["path"])
        number = state["rounds_completed"]
        current = launch.local_path(state["current"]["path"])
        launch.require(path.parent.parent == ROOT / "work" and path.name == "round-report.json"
                       and path.parent.name.startswith(f"round-{number:06d}-evaluate-")
                       and current.parents[2] == ROOT / "work" and current.parent.name == "train"
                       and current.name == "checkpoint.npz"
                       and current.parents[1].name.startswith(f"round-{number:06d}-train-"),
                       "Advanced state requires its own publication")
        launch.verify_artifact(state["report"])
        report = launch.read_json(path)
        launch.require(report["schema"] == "jc-auto-training-round/v1" and report["round"] == state["rounds_completed"]
                       and report["train_seed_range"]["end_exclusive"] == state["next_seed"]
                       and state["next_seed"] > receipt["next_seed"], "Published cursor and report disagree")


def prepare(origin):
    launch = origin.launch
    with launch.writer_lock(ROOT):
        state = launch.read_json(STATE)
        if state["config"]["trial_root"] != str(ROOT):
            # Only the identified, original 620 import is eligible for first-install relocation.
            launch.pin(STATE, INITIAL_STATE)
            launch.require(not (ROOT / "resident-progress.json").exists()
                           and not any((ROOT / "work").glob("round-*")), "Existing work found beside initial state")
            old_branch = PurePosixPath(state["config"]["trial_root"])
            old = old_branch.parents[3]
            launch.require(old_branch.relative_to(old).as_posix() == ROOT.relative_to(SESSION).as_posix(),
                           "Unexpected import layout")
            state = rebind(state, old)
            original_receipt = state["crash_recovery_import"]
            launch.require(original_receipt == state["report"] == {
                "path": str(IMPORT / "crash-recovery-import.json"), "sha256": INITIAL_RECEIPT},
                "Original import receipt differs")
            launch.verify_artifact(original_receipt)
            receipt = rebind(launch.read_json(original_receipt["path"]), old)
            for record in (receipt["copy_receipt"], receipt["episode_verification"],
                           *(row["artifact"] for row in receipt["origin_selection_reports"])):
                launch.verify_artifact(record)
            native = state["release"]
            launch.pin(native["descriptor_path"], native["descriptor_sha256"])
            launch.atomic_json(BOUND_NATIVE, rebind(launch.read_json(native["descriptor_path"]), old))
            launch.atomic_json(BOUND_RECEIPT, receipt)
            state["release"] = dict(descriptor_path=str(BOUND_NATIVE), descriptor_sha256=launch.sha(BOUND_NATIVE))
            state["report"] = state["crash_recovery_import"] = launch.artifact(BOUND_RECEIPT)
            origin.verify_import(state)
            relocated = True
        else:
            relocated = False
        check_binding(origin, state)
        runtime = str(launch.resolve_runtime_path(sys.executable))
        runtime_sha = launch.sha(launch.runtime_binary(runtime))
        config = state["config"]
        changed = (config["runtime"], config["runtime_sha256"]) != (runtime, runtime_sha)
        for name in ("work", "temp", "profile"):
            launch.local_path(ROOT / name).mkdir(exist_ok=True)
        if changed or relocated:
            config.update(runtime=runtime, runtime_sha256=runtime_sha)
            launch.validate_plan(config)
            launch.save_state(ROOT, state)
        print(f"Prepared {ROOT} | round={state['rounds_completed']} next_seed={state['next_seed']} "
              f"runtime={runtime} relocated={relocated} runtime_updated={changed}")


def check_publication_filesystem():
    # Production sealing moves a directory from temp to work and hard-links the final NPZ.
    with tempfile.TemporaryDirectory(dir=ROOT / "temp") as first, tempfile.TemporaryDirectory(dir=ROOT / "work") as second:
        path = Path(first) / "probe"
        path.touch()
        os.link(path, Path(second) / "probe")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "status", "pause"):
        subs.add_parser(name)
    pre = subs.add_parser("preflight")
    pre.add_argument("--skip-device-check", action="store_true")
    pre.add_argument("--skip-native-exec", action="store_true")
    for name in ("resume", "run"):
        sub = subs.add_parser(name)
        limit = sub.add_mutually_exclusive_group()
        limit.add_argument("--rounds", type=int)
        limit.add_argument("--continuous", action="store_true")
        if name == "resume":
            for key in INTEGER_SETTINGS:
                sub.add_argument("--" + key, type=int)
            sub.add_argument("--ppo-learning-rate", type=float)
    subs.add_parser("dashboard").add_argument("--port", type=int, default=18769)
    subs.add_parser("pack").add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args, "rounds", None) is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    return args


def main(argv=None):
    args = arguments(argv)
    command = args.command
    if command == "pack":
        return subprocess.call([sys.executable, "-B", str(SESSION / "session_bundle.py"), "pack",
                                "--output", str(args.output.absolute())], cwd=SESSION)
    origin = coordinator()
    launch = origin.launch
    if command == "prepare":
        prepare(origin)
        return 0
    state = launch.read_json(STATE)
    check_binding(origin, state)
    if command == "dashboard":
        sys.path.insert(0, str(CLOUD / "dashboard"))
        import dashboard
        with dashboard.make_server(dashboard.Dashboard(ROOT), args.port) as server:
            print(f"http://{server.host}/", flush=True)
            server.serve_forever()
        return 0
    native = ["--root", str(ROOT)]
    if command in {"status", "pause"}:
        return launch.main(native + ["--" + command])
    check_publication_filesystem()
    if command == "preflight":
        native.append("--preflight")
        if args.skip_device_check:
            native.append("--skip-device-check")
        if args.skip_native_exec:
            native.append("--skip-native-exec")
        return launch.main(native)
    # In the native coordinator --resume both clears PAUSE and runs. Both actions share its writer lock.
    before_run = launch.run_resident_rounds
    before_resume = launch.resume_training
    def verify_live(root, current):
        launch.require(root == ROOT and current["config"].get("resident_checkpoint_minutes"),
                       "Resident training root/configuration mismatch")
        check_binding(origin, current)
        launch.verify_freeze(current["config"])
        launch.verify_committed_artifacts(current)

    def resume_checked(root, current, **settings):
        verify_live(root, current)
        return before_resume(root, current, **settings)

    def run_checked(root, current, limit, minutes):
        if command != "resume":
            verify_live(root, current)
        return before_run(root, current, limit, minutes)

    launch.resume_training = resume_checked
    launch.run_resident_rounds = run_checked
    native.append("--" + command)
    if command == "resume":
        for key in SETTINGS:
            value = getattr(args, key.replace("-", "_"))
            if value is not None:
                native.extend(["--" + key, str(value)])
    if args.continuous or (command == "resume" and args.rounds is None):
        native.append("--continuous")
    else:
        native.extend(["--rounds", str(args.rounds or 1)])
    try:
        return launch.main(native)
    finally:
        launch.resume_training = before_resume
        launch.run_resident_rounds = before_run


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

