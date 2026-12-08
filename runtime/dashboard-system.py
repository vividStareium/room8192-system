"""System-disk dashboard and control entrypoint for Room8192."""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

RUNTIME_ROOT = Path(__file__).resolve().parent
ROOM = RUNTIME_ROOT / "system-room"
CLOUD = RUNTIME_ROOT / "autodl-tmp" / "room4096-cloud"
DASHBOARD_DIR = CLOUD / "dashboard"
SYSTEM_ROOM_ENTRY = ROOM / "system_room.py"

sys.path.insert(0, str(DASHBOARD_DIR))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOM)
    parser.add_argument("--port", type=int, default=18769)
    parser.add_argument("--pause", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--episodes-per-batch", type=int)
    parser.add_argument("--update-blas-threads", type=int)
    parser.add_argument("--gpu-option-batch", type=int)
    parser.add_argument("--ppo-batch-size", type=int)
    parser.add_argument("--ppo-epochs", type=int)
    return parser.parse_args(argv)


def load_system_room():
    spec = importlib.util.spec_from_file_location("room8192_system_room", SYSTEM_ROOM_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load system-room controller: {SYSTEM_ROOM_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_control(args):
    if args.root != ROOM:
        raise ValueError("Dashboard control root differs from the canonical system-room root")
    module = load_system_room()
    coordinator = module.import_coordinator(cpu_only=args.pause)
    module.install_system_only_checks(coordinator)
    if args.pause:
        if args.run or args.resume or args.continuous or any(
            value is not None for value in (
                args.workers, args.episodes_per_batch, args.update_blas_threads,
                args.gpu_option_batch, args.ppo_batch_size, args.ppo_epochs,
            )
        ):
            raise ValueError("Pause accepts no resume settings")
        return coordinator.main(["--root", str(ROOM), "--pause"])
    if not args.run or not args.resume or not args.continuous:
        raise ValueError("Resume requires --run, --resume, and --continuous")
    module.ensure_records_dirs()
    command = ["--root", str(ROOM), "--run", "--resume", "--continuous"]
    options = (
        ("workers", "--workers"),
        ("episodes_per_batch", "--episodes-per-batch"),
        ("update_blas_threads", "--update-blas-threads"),
        ("gpu_option_batch", "--gpu-option-batch"),
        ("ppo_batch_size", "--ppo-batch-size"),
        ("ppo_epochs", "--ppo-epochs"),
    )
    for key, flag in options:
        value = getattr(args, key)
        if value is not None:
            command.extend((flag, str(value)))
    return coordinator.main(command)



def install_r634_report_compatibility(dashboard):
    source = json.loads((ROOM / "state-r634-source.json").read_bytes())
    baseline = source.get("current") or {}
    if (source.get("status") != "paused" or source.get("rounds_completed") != 634
            or source.get("next_seed") != 1800066453 or source.get("pending") is not None
            or baseline.get("sha256") != "02f06d4f8ea3cfa06d104cdaa71b37a1dc7053b95a8ab404ceb7388ca3d5b85c"):
        raise ValueError("Imported report compatibility requires the verified paused r634 baseline")
    original = dashboard.committed_report_pointer

    def committed_report_pointer(root, record):
        current = json.loads((ROOM / "state.json").read_bytes())
        if (root == ROOM and current.get("rounds_completed") == 634
                and current.get("current") == source.get("current")
                and record == source.get("report")):
            if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                    or not isinstance(record.get("sha256"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
                raise ValueError("Invalid imported r634 report pointer")
            path = dashboard.local_path(record["path"])
            dashboard.read_round_report(path, record["sha256"], 634)
            return path, record["sha256"]
        return original(root, record)

    dashboard.committed_report_pointer = committed_report_pointer


def serve(args):
    if args.root != ROOM:
        raise ValueError("Dashboard root differs from the canonical system-room root")
    from dashboard import Dashboard, make_server
    state = json.loads((ROOM / "state.json").read_bytes())
    install_r634_report_compatibility(__import__("dashboard"))
    runtime = Path(state["config"]["runtime"]).resolve()
    dashboard = Dashboard(
        ROOM,
        assets=DASHBOARD_DIR,
        launcher=Path(__file__).resolve(),
        runtime=runtime,
    )
    with make_server(dashboard, args.port) as server:
        print(f"http://{server.host}/ root={ROOM}", flush=True)
        server.serve_forever()


def main(argv=None):
    args = arguments(argv)
    if args.pause or args.resume or args.run or args.continuous or any(
        value is not None for value in (
            args.workers, args.episodes_per_batch, args.update_blas_threads,
            args.gpu_option_batch, args.ppo_batch_size, args.ppo_epochs,
        )
    ):
        return run_control(args)
    serve(args)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, TypeError, ValueError, KeyError, ImportError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
