# -*- coding: utf-8 -*-
"""默认打开当前首回合规则的统一练习房；显式历史存档按原契约恢复。"""
import ast
import argparse
import hashlib
import json
import os
import queue
import re
import threading
import subprocess
import socket
import errno
import stat
import sys
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORTS = (8765, 8766)

# The flat legacy layout and the dynamically loaded previews are explicit.
# Discover new practice_room dependencies through these product sources.
_STARTUP_MODULES = (
    "serve.py", "engine.py", "data.py", "events.py", "extra_events.py",
    "awakening_rules.py", "evolution_facts.py", "evolution_rules.py",
    "skill_prices.py", "skill_scores.py", "race_rules.py", "ura_rules.py",
    "optional_races.py", "race_session.py", "race_simulation.py",
    "practice_journal.py", "train_demo.py", "ui/__init__.py",
)
# Required by practice_room/content/_schema.py even when a file is missing.
_CONTENT_FILES = (
    "manifest", "sources", "skills", "schedules", "inheritances", "rulesets",
    "characters", "cards", "events", "presets",
)
STARTUP_INPUTS = (
    *_STARTUP_MODULES,
    *(f"content/{name}.json" for name in _CONTENT_FILES),
    "practice_room/scoring/five_status_final_score_v1.json",
    "../../integrations/legend_autoderby/src/legend_autoderby_island/preview.py",
    "../../integrations/legend_autoderby/src/legend_autoderby_island/island_preview.py",
)

STALE_WARNING = (
    "当前练习房服务早于代码或启动数据的更新，本次更新可能尚未加载。"
    "关闭旧的黑色练习房窗口会结束当前局；请在准备好后关闭旧窗口，再双击打开练习房。"
)
UNKNOWN_TIME_WARNING = (
    "无法核验当前练习房服务的进程或启动时间，不能确认更新是否已加载。"
    "请先检查旧窗口；关闭旧窗口会结束当前局，准备好后再关闭并双击打开。"
)
UNKNOWN_PORT_WARNING = (
    "无法确认练习房端口的监听或服务身份，未打开新页面，也不会自动关闭旧局。"
    "请检查已有练习房窗口；关闭旧窗口会结束当前局。"
)


def practice_up(port):
    import urllib.request
    url = "http://127.0.0.1:%s/" % port
    try:
        req = urllib.request.Request(url, headers={"Host": "127.0.0.1:%s" % port})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            html = resp.read(4000).decode("utf-8", "replace")
    except Exception:
        return False
    return "时代创世" in html and "无人岛练习房" in html


def listener_pid(port):
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"], encoding="oem", errors="replace")
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split()
        if (len(parts) >= 5 and parts[0].upper() == "TCP" and
                parts[1] in ("127.0.0.1:%s" % port, "0.0.0.0:%s" % port) and
                parts[3].upper() == "LISTENING"):
            try:
                return int(parts[-1])
            except ValueError:
                return None
    return None


def probe_port(port):
    """Return free, practice, or unknown, and the verified listener PID if available."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
            # Windows loopback can take about two seconds to report a refusal.
            connection.settimeout(3)
            result = connection.connect_ex(("127.0.0.1", port))
    except OSError:
        return "unknown", None
    if result in (errno.ECONNREFUSED, 10061):
        return "free", None
    if result != 0:
        return "unknown", None
    before = listener_pid(port)
    if not practice_up(port):
        return "unknown", None
    after = listener_pid(port)
    if before is not None and after is not None and before != after:
        return "unknown", None
    # An unavailable PID cannot establish ownership even when HTTP identifies the page.
    return "practice", before if before is not None and before == after else None


def _local_stat(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise OSError(f"Redirected startup input: {path}")
    return info


def _path_kind(path):
    try:
        return stat.S_IFMT(_local_stat(path).st_mode)
    except FileNotFoundError:
        return None


def _practice_module(root, parts):
    """Resolve a named local module without importing it or scanning directories."""
    sources = []
    parent = root
    for i, name in enumerate(parts):
        directory = parent / name
        is_dir = _path_kind(directory) == stat.S_IFDIR
        init = directory / "__init__.py"
        if is_dir and _path_kind(init) == stat.S_IFREG:
            sources.append(init)
        else:
            module = parent / (name + ".py")
            if _path_kind(module) == stat.S_IFREG:
                return (sources + [module], False) if i == len(parts) - 1 else None
            if not is_dir:
                return None
        parent = directory
    return sources, True


def _practice_imports(root, source):
    package = source.relative_to(root).parts[:-1]
    for node in ast.walk(ast.parse(source.read_bytes(), filename=str(source))):
        if isinstance(node, ast.Import):
            for item in node.names:
                parts = tuple(item.name.split("."))
                if parts[0] == "practice_room":
                    yield parts, ()
        elif isinstance(node, ast.ImportFrom):
            prefix = package[:len(package) - node.level + 1] if node.level else ()
            parts = prefix + tuple(node.module.split(".") if node.module else ())
            if parts and parts[0] == "practice_room":
                yield parts, tuple(item.name for item in node.names if item.name != "*")


def startup_inputs(root):
    """List pinned assets and Python sources reachable by local imports."""
    for directory in ("content", "ui", "practice_room", "practice_room/scoring"):
        if _path_kind(root / directory) != stat.S_IFDIR:
            raise OSError(f"Missing startup directory: {directory}")
    paths = set(STARTUP_INPUTS)
    pending = [root / name for name in _STARTUP_MODULES]

    def include(sources):
        for path in sources:
            name = path.relative_to(root).as_posix()
            if name not in paths:
                paths.add(name)
                pending.append(path)

    while pending:
        source = pending.pop()
        if _path_kind(source) != stat.S_IFREG:
            raise OSError(f"Missing startup source: {source}")
        for module, aliases in _practice_imports(root, source):
            resolved = _practice_module(root, module)
            if resolved is None:
                raise OSError(f"Missing startup module: {'.'.join(module)}")
            sources, is_package = resolved
            include(sources)
            if is_package:
                has_init = root.joinpath(*module, "__init__.py") in sources
                for alias in aliases:
                    child = _practice_module(root, (*module, alias))
                    if child is not None:
                        include(child[0])
                    elif not has_init:  # Namespace packages have no initializer exports.
                        raise OSError(f"Missing startup module: {'.'.join((*module, alias))}")
    return sorted(paths)


def _startup_mtime(root):
    times = []
    for name in startup_inputs(root):
        info = _local_stat(root / name)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"Invalid startup file: {name}")
        times.append(info.st_mtime)
    return max(times)


def started_before_code(pid):
    try:
        code_mtime = _startup_mtime(ROOT)
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process -Id %s).StartTime.ToUniversalTime().ToString('o')" % pid],
            encoding="utf-8", errors="replace")
        started = datetime.fromisoformat(out.strip())
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
    except Exception:
        return None
    return started.timestamp() + 1 < code_mtime


def warn_stale():
    import ctypes
    ctypes.windll.user32.MessageBoxW(
        None,
        STALE_WARNING,
        "时代创世练习房",
        0x30)


def warn_unknown(message):
    import ctypes
    print(message, flush=True)
    ctypes.windll.user32.MessageBoxW(None, message, "时代创世练习房", 0x30)


def open_page(port, stale):
    webbrowser.open("http://127.0.0.1:%s/" % port)
    print("已打开 http://127.0.0.1:%s/" % port, flush=True)
    if stale is True:
        print(STALE_WARNING, flush=True)
        warn_stale()
    elif stale is None:
        warn_unknown(UNKNOWN_TIME_WARNING)


def wait_unverified_child(proc):
    warn_unknown(UNKNOWN_PORT_WARNING +
                 "本窗口已经启动子进程，将等待它退出；关闭本窗口会结束该子进程。")
    proc.wait()
    return 1


def main():
    ports = [(port, *probe_port(port)) for port in PORTS]
    if any(status == "unknown" or (status == "practice" and pid is None)
           for _, status, pid in ports):
        warn_unknown(UNKNOWN_PORT_WARNING + "未启动新服务。")
        return 1
    existing = [(port, pid) for port, status, pid in ports if status == "practice"]
    if len(existing) > 1:
        warn_unknown(UNKNOWN_PORT_WARNING + "检测到多个练习房，未启动新服务。")
        return 1
    if existing:
        port, pid = existing[0]
        open_page(port, started_before_code(pid))
        return 0
    proc = subprocess.Popen([sys.executable, "-B", "serve.py"], cwd=ROOT)
    deadline = time.time() + 20
    while time.time() < deadline:
        if proc.poll() is not None:
            print("练习房没有启动。8765 和 8766 可能都被占用。", flush=True)
            return 1
        ports = [(port, *probe_port(port)) for port in PORTS]
        if any(status == "unknown" or (status == "practice" and pid != proc.pid)
               for _, status, pid in ports):
            return wait_unverified_child(proc)
        owned = [port for port, status, pid in ports if status == "practice" and pid == proc.pid]
        if len(owned) == 1:
            open_page(owned[0], False)
            print("关闭本窗口即停止练习房。", flush=True)
            return proc.wait()
        if len(owned) > 1:
            return wait_unverified_child(proc)
        time.sleep(0.2)
    return wait_unverified_child(proc)


PROFILE_NAME = "practice-profile-v1.json"
DAILY_PARENT_NAME = "UmaIslandPracticeUnifiedChristmasV3"
DAILY_PORT = 18765
INIT_READY_SECONDS = 60
REOPEN_READY_MAX_SECONDS = 30 * 60


class _DurableReadinessTimeout(TimeoutError):
    pass


def daily_main():
    from practice_room.application.launcher_private_parent import provision
    base = os.environ.get("LOCALAPPDATA")
    if not base or not Path(base).is_absolute():
        raise RuntimeError("local data directory unavailable")
    parent = Path(base) / DAILY_PARENT_NAME
    expected_pair = None
    if _path_kind(parent) is None:
        from durable_serve import identifiers
        from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
        expected_pair = identifiers(3, 3, episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    created = provision(parent)
    if created:
        if expected_pair is None:
            raise RuntimeError("daily parent changed before provisioning")
        return durable_main(["--create-profile", str(parent), "--port", str(DAILY_PORT), "--storage-version", "3", "--configuration-version", "3"],
                            expected_port=DAILY_PORT, expected_pair=expected_pair)
    return durable_main(["--profile", str(parent / PROFILE_NAME)],
                        expected_port=DAILY_PORT, daily_reopen=True)


def _stored_manifest(data, port):
    """Select from a canonical, verified manifest; bootstrap authenticates it again."""
    from practice_room.application import bootstrap as b
    raw = b._read(data / b.MANIFEST)
    manifest = json.loads(raw.decode("ascii"))
    if type(manifest) is not dict:
        raise ValueError("invalid archive manifest")
    version = manifest.get("storage_version", 2)
    if type(version) is not int or version not in (2, 3) or (version == 2 and "storage_version" in manifest):
        raise ValueError("unsupported archive version")
    config = b._config(port, manifest.get("behavior_id"), manifest.get("content_id"))
    if version == 3:
        config["storage_version"] = 3
    b._manifest(raw, config)
    if (b._read(data / b.READY) != hashlib.sha256(raw).hexdigest().encode("ascii") + b"\n"
            or b._read(data / b.INIT) != b._INIT_BYTES
            or not (data / b.IDENTITY).is_file() or not (data / b.DATABASE).is_file()):
        raise ValueError("incomplete or mismatched archive")
    return manifest, version


def _stored_public_id(data, port):
    from practice_room.application import bootstrap as b
    manifest, _ = _stored_manifest(data, port)
    return b._public_id(manifest)[:32]


def _validate_profile(path):
    from durable_serve import verify_directory, _acl
    from practice_room.application.launcher_directory import plan_directory
    path = Path(path)
    if not path.is_absolute() or path.name != PROFILE_NAME:
        raise ValueError("absolute profile path with fixed name required")
    plan = plan_directory(path.parent, verify=verify_directory)
    if plan.requires_initialization:
        raise ValueError("profile archive missing")
    info = _local_stat(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe profile")
    _acl(path)
    raw = path.read_bytes()
    if len(raw) > 4096:
        raise ValueError("oversized profile")
    profile = json.loads(raw.decode("utf-8"))
    if (type(profile) is not dict or set(profile) != {"version", "parent", "port", "public_id"}
            or type(profile["version"]) is not int or profile["version"] != 1
            or type(profile["parent"]) is not str or profile["parent"] != str(path.parent)
            or type(profile["port"]) is not int or not 1 <= profile["port"] <= 65535
            or type(profile["public_id"]) is not str
            or not re.fullmatch(r"[0-9a-f]{32}", profile["public_id"])):
        raise ValueError("invalid profile")
    if _stored_public_id(plan.data, profile["port"]) != profile["public_id"]:
        raise ValueError("profile and archive identity differ")
    return profile, plan


def _write_profile(path, profile):
    raw = (json.dumps(profile, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        if stream.write(raw) != len(raw):
            raise OSError("short profile write")
        stream.flush()
        os.fsync(stream.fileno())


def _start_durable(parent, port, initialize, expected_id=None, storage_version=2,
                   configuration_version=1, *, reopen_timeout_seconds=None, expected_pair=None):
    from durable_serve import verify_directory, _launch_contract
    if reopen_timeout_seconds is not None and (
            initialize or type(reopen_timeout_seconds) is not int
            or not 1 <= reopen_timeout_seconds <= REOPEN_READY_MAX_SECONDS):
        raise ValueError("invalid reopen readiness timeout")
    timeout = INIT_READY_SECONDS if initialize else (
        reopen_timeout_seconds if reopen_timeout_seconds is not None else REOPEN_READY_MAX_SECONDS)
    data = parent / "room"
    verify_directory(data, parent, initialize)
    pair, _ = _launch_contract(data, port=port, initialize=initialize,
                               storage_version=storage_version, configuration_version=configuration_version,
                               expected_pair=expected_pair)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(3)
        result = connection.connect_ex(("127.0.0.1", port))
    if result not in (errno.ECONNREFUSED, 10061):
        raise RuntimeError("fixed port occupied or unknown")
    command = [sys.executable, "-B", str(ROOT / "durable_serve.py"),
               "--data-dir", str(data), "--trusted-parent", str(parent), "--port", str(port),
               "--storage-version", str(storage_version), "--configuration-version", str(configuration_version),
               "--_expected-behavior-id", pair[0], "--_expected-content-id", pair[1]]
    if initialize:
        command.append("--init")
    proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        started = time.monotonic()
        deadline = started + timeout
        lines = queue.Queue()

        def read_ready():
            try:
                lines.put(proc.stdout.readline())
            except (OSError, ValueError):
                lines.put("")

        threading.Thread(target=read_ready, daemon=True).start()
        try:
            first_deadline = min(deadline, started + INIT_READY_SECONDS)
            try:
                line = lines.get(timeout=max(0, first_deadline - time.monotonic()))
            except queue.Empty:
                if first_deadline == deadline:
                    raise
                print(f"仍在核验存档和历史记录，打开大存档可能需要更久。本次最多等待 {timeout} 秒。",
                      file=sys.stderr, flush=True)
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise _DurableReadinessTimeout(timeout) from None
        line = line.strip()
        match = re.fullmatch(r"READY http://127\.0\.0\.1:(\d+) ([0-9a-f]{32})", line)
        if not match or int(match.group(1)) != port:
            raise RuntimeError("durable server did not report valid READY")
        public_id = match.group(2)
        if proc.poll() is not None or listener_pid(port) != proc.pid:
            raise RuntimeError("listener PID does not match launched server")
        verify_directory(data, parent, False)
        if _stored_public_id(data, port) != public_id or (expected_id and expected_id != public_id):
            raise RuntimeError("server and stored identity differ")
        if listener_pid(port) != proc.pid or proc.poll() is not None:
            raise RuntimeError("listener changed during verification")
        return proc, public_id
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
        raise


def durable_main(argv, *, expected_port=None, expected_pair=None, daily_reopen=False):
    """Open the verified contract; internal expectations only compare, never select."""
    from durable_serve import verify_directory, contract_for_manifest, identifiers
    from practice_room.unified_config import CHRISTMAS_FIXED_GATES_V3, CURRENT_EPISODE_BEHAVIOR
    from practice_room.application.launcher_directory import plan_directory
    if expected_pair is not None and (
            type(expected_pair) is not tuple or len(expected_pair) != 2
            or any(type(value) is not str or not value for value in expected_pair)):
        raise ValueError("invalid internal archive contract expectation")
    parser = argparse.ArgumentParser(description="打开本地统一练习存档；规则按新建或已核历史契约绑定，不自动升级。")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--create-profile", metavar="PRIVATE_PARENT")
    group.add_argument("--profile", metavar="PROFILE_FILE")
    group.add_argument("--memory", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--storage-version", type=int, choices=(2, 3),
                        help="仅用于显式创建；新建固定 V3")
    parser.add_argument("--configuration-version", type=int, choices=(1, 2, 3),
                        help="仅用于显式创建；新建固定统一配置3，旧档使用 --profile")
    parser.add_argument("--reopen-timeout-seconds", type=int, metavar="SECONDS",
                        help="仅用于 --profile；重开默认最多等待 1800 秒，可设为 1 至 1800 秒")
    args = parser.parse_args(argv)
    if daily_reopen and (not args.profile or expected_port != DAILY_PORT or expected_pair is not None):
        raise ValueError("invalid internal daily reopen expectation")
    if args.reopen_timeout_seconds is not None and (
            not args.profile or not 1 <= args.reopen_timeout_seconds <= REOPEN_READY_MAX_SECONDS):
        parser.error("--reopen-timeout-seconds requires --profile and a value in 1..1800")
    if args.memory:
        if expected_pair is not None or expected_port is not None:
            parser.error("--memory does not accept durable expectations")
        if args.port is not None or args.storage_version is not None or args.configuration_version is not None:
            parser.error("--memory does not accept archive creation options")
        return main()
    if args.create_profile:
        if args.port is None or not 1 <= args.port <= 65535:
            parser.error("--create-profile requires --port in 1..65535")
        version = args.storage_version if args.storage_version is not None else 3
        configuration = args.configuration_version if args.configuration_version is not None else 3
        if (version, configuration) != (3, 3):
            parser.error("new profiles require unified storage3/config3; use --profile for legacy archives")
        if expected_port is not None and args.port != expected_port:
            raise ValueError("daily profile port differs from the expected fixed port")
        episode_behavior = CURRENT_EPISODE_BEHAVIOR
        pair = identifiers(version, configuration, episode_behavior=episode_behavior)
        if expected_pair is not None and pair != expected_pair:
            raise ValueError("daily profile differs from the expected archive contract")
        parent = Path(args.create_profile)
        plan = plan_directory(parent, verify=verify_directory)
        path = parent / PROFILE_NAME
        if path.exists() or path.is_symlink():
            raise ValueError("profile already exists")
        if not plan.requires_initialization:
            raise ValueError("archive already exists")
        proc, public_id = _start_durable(parent, args.port, True, storage_version=version,
                                        configuration_version=configuration, expected_pair=pair)
        try:
            _write_profile(path, {"version": 1, "parent": str(parent), "port": args.port, "public_id": public_id})
            _validate_profile(path)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
            raise
        port = args.port
    else:
        if args.port is not None or args.storage_version is not None or args.configuration_version is not None:
            parser.error("--profile uses its stored port and archive contract")
        profile, plan = _validate_profile(args.profile)
        port = profile["port"]
        if expected_port is not None and port != expected_port:
            raise ValueError("daily profile port differs from the expected fixed port")
        manifest, version = _stored_manifest(plan.data, port)
        pair = (manifest['behavior_id'], manifest['content_id'])
        if expected_pair is not None and pair != expected_pair:
            raise ValueError("daily profile differs from the expected archive contract")
        configuration, episode_behavior = contract_for_manifest(manifest, version)
        # The resolver has matched the full stored pair, not just its prefix.
        if daily_reopen and ((version, configuration) != (3, 3)
                             or episode_behavior not in (CHRISTMAS_FIXED_GATES_V3, CURRENT_EPISODE_BEHAVIOR)):
            raise ValueError("daily profile differs from the expected archive contract")
        proc, public_id = _start_durable(
            plan.parent, port, False, profile["public_id"], version, configuration,
            reopen_timeout_seconds=args.reopen_timeout_seconds,
            expected_pair=pair)
    print(f"READY http://127.0.0.1:{port} {public_id} PID {proc.pid}", flush=True)
    if version == 2:
        print("本地存档已打开。本入口尚不支持持久保存和恢复训练任务。请保留整个存档目录，遇到异常时停止操作并检查存档。", flush=True)
    elif episode_behavior is not None:
        print("按已绑定规则打开本地存档。网络训练不可启动或恢复；已有报告仅供只读查询。请保留整个存档目录，遇到异常时停止操作并检查存档。", flush=True)
    else:
        print("V3 本地存档已打开，训练任务、模型和报告会持久保存。中断后请核对原任务。请保留整个存档目录，遇到异常时停止操作并检查存档。", flush=True)
    webbrowser.open(f"http://127.0.0.1:{port}/")
    return proc.wait()


def cli_entry():
    try:
        return daily_main() if len(sys.argv) == 1 else durable_main(sys.argv[1:])
    except _DurableReadinessTimeout as exc:
        print(f"等待练习房就绪超过 {exc.args[0]} 秒，本次启动的服务已退出。请保留存档目录。",
              file=sys.stderr, flush=True)
        return 1
    except Exception:
        print("无法打开本地存档：请检查文件权限和端口是否被占用。请关闭旧练习房窗口；若首次打开中断或存档不完整，请保留存档目录并检查。", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(cli_entry())
