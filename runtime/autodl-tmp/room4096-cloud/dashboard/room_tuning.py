"""Session-specific command generation for the system-disk Room dashboard and Notebook."""
from pathlib import Path
import sys

RUNTIME_ROOT = Path(__file__).resolve().parents[3]
ROOM = RUNTIME_ROOT / "system-room"
ROOT = ROOM
ENTRY = RUNTIME_ROOT / "dashboard-system.py"


def resume_problem(root):
    if Path(root) != ROOM or not ENTRY.is_file():
        return f"System-room control requires {ENTRY} and {ROOM}"
    return None


def control_command(root, command, config_runtime):
    reason = resume_problem(root)
    if reason or command not in ("resume", "pause"):
        raise ValueError(reason or "Invalid system-room control command")
    common = [str(config_runtime), "-B", "-u", str(ENTRY), "--root", str(root)]
    if command == "pause":
        return [*common, "--pause"]
    return [*common, "--run", "--resume", "--continuous"]


def main():
    if sys.argv[1:] not in ([], ["--show"]):
        raise SystemExit("Use --show to inspect the system-room resume command")
    import json
    config = json.loads((ROOM / "state.json").read_bytes())["config"]
    command = control_command(ROOM, "resume", config["runtime"])
    if sys.argv[1:]:
        print(json.dumps(dict(arguments=command, work_root=str(ROOM)), indent=2))
        return
    import os
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
