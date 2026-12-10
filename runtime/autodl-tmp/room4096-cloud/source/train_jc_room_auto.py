"""Run isolated, offline room256 training on Linux or Windows. See launch --help for the operator CLI.

state.json is the only publication pointer. Each attempt has its own directory.
An interrupted trainer without a verified exit receipt is retried from its
original parent in a fresh attempt; completed training can resume at evaluation.
A STOP file is cooperative and permanent once observed. Create a new root for
a new experiment. PAUSE keeps the committed checkpoint and can be resumed.
No existing output directories are removed.
"""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import errno
import gzip
import hashlib
import importlib
import json
import locale
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import signal
import socket
import stat
import struct
from statistics import fmean
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time
import traceback
from types import SimpleNamespace
import uuid
import zipfile


IS_WINDOWS = os.name == 'nt'
IS_LINUX = sys.platform.startswith('linux')
REPO = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from practice_room.advisor import jc_opt_profiles
from practice_room.advisor.jc_popart import build_rl_state, resolve_popart_config, rl_state_digest, validate_rl_state

WORK_BASE = Path('D:/Uma-Training-Ops/room-auto-20261128')
INITIAL = REPO / 'seed/room256-seed.npz'
INITIAL_SHA = '10bf7a8cd64c87fe86b8c9912eea64b1311f56de7e1a71f0b1e74ee9ed252f19'
NATIVE = Path('E:/Uma-Training-Ops/jc-rival-candidate/native-next/release-descriptor.json')
NATIVE_SHA = 'd4ba2fed4a07f336246d5f56c6a7bee5955d7ba040b58107134122ec140826c9'
RUNTIME = Path('E:/Uma-Training-Ops/directml-runtime/runtime312/python.exe')
ARCHIVE_ROOT = REPO / 'archive-unused'
REFERENCE_PROFILE = Path('E:/Uma-Training-Ops/jc-rival-candidate/fixed-rival-profile.json')
REFERENCE_PROFILE_SHA = '172efb36e6ac54238d69c0f6681f6ab93cf252ebd39a1b62cd6d25d80b29da82'
REFERENCE_PROFILE_ENV = 'UMA_JC_REFERENCE_PROFILE_PATH'
GPU_ROLLOUT_ENV = 'ROOM256_GPU_ROLLOUT'
PREFERENCES = Path('chrono-genesis-island-preferences/jc-expanded-pool-v1.json')
ARCH = 'deep256_room256_trial'
TRIAL_ROOT = Path('D:\\Uma-Training-Ops\\room-auto-20261128\\training-room256-trial')
TRIAL_PROVENANCE = REPO / 'seed-provenance.json'
TRIAL_PROVENANCE_SHA = '00cdddc678fb2c32735341ab5f2383178fe9010d9fd1d08935bcb912a3ecd279'
SCHEMA = 'jc-room-auto-training/v1'
CONTINUATION_SCHEMA = 'jc-room-auto-continuation/v1'
OBJECTIVE = 'japan_cup_36_mean_raw_seconds'
RACE_SEEDS = tuple(range(240001, 240037))
GATE_SHA = 'c10cf5c04d45742ca71c44ad84d07b74d00ba150023e4d5a8377438a5305b081'
GIB = 1024**3
UINT32 = 2**32
REPORT_MODULE = 'practice_room.advisor.jc_auto_training_report'
REPORT_SOURCE = REPORT_MODULE.replace('.', '/') + '.py'
SKILL_MODULE = 'practice_room.advisor.jc_auto_skill_maintenance'
STORAGE_MODULE = 'practice_room.advisor.jc_auto_storage'
STORAGE_SOURCE = STORAGE_MODULE.replace('.', '/') + '.py'
LAUNCHER_SOURCE = 'train_jc_room_auto.py'
FINETUNE_SOURCE = 'finetune_jc_ppo256.py'
TORCH_SOURCE = 'practice_room/advisor/jc_ppo_torch.py'
UPDATE_BLAS_ENV = 'UMA_PPO_UPDATE_BLAS_THREADS'
BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
PERFORMANCE_ROOT = WORK_BASE / 'training-ready-8'
PERFORMANCE_REPO = Path('E:/codex/Uma Legend Agent/practice/chrono-genesis-island')
PERFORMANCE_THREADS = 4
PERFORMANCE_OPTION_BATCH = 128
PERFORMANCE_TRANSITION = 'performance_evaluation_transition'
PERFORMANCE_TRANSITION_SCHEMA = 'jc-room-performance-evaluation-transition/v1'
BEST_OF_THREE_OBJECTIVE = 'jc_best_of_three_careers_v1'
BEST_OF_THREE_TRANSITION = 'best_of_three_evaluation_transition'
BEST_OF_THREE_TRANSITION_SCHEMA = 'jc-room-best-of-three-evaluation-transition/v1'
COMPACT_TRANSITION_SCHEMA = 'jc-room256-compact-checkpoint/v1'
TURN_CONTEXT_MIGRATION_SCHEMA = 'jc-turn-context-migration/v1'
TURN_CONTEXT_MIGRATION = 'add_turn_context/v1'
MIGRATIONS = {
    'turn_context': (TURN_CONTEXT_MIGRATION_SCHEMA, TURN_CONTEXT_MIGRATION),
    'item_gate': ('jc-item-gate-migration/v1', 'add_item_gate/v1'),
    'critic_card_max': ('jc-critic-card-max-migration/v1', 'add_critic_card_max/v1'),
    'critic_features': ('jc-critic-features-migration/v1', 'add_critic_features/v1'),
}
LAUNCHER_LOAD_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
RELEASE_ENV = ('UMA_JC_TRAINING_RELEASE_MANIFEST', 'UMA_JC_TRAINING_RELEASE_SHA256')
BOOTSTRAP = ('import runpy,sys; sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1]); '
             'script=sys.argv[2]; sys.argv=sys.argv[2:]; runpy.run_path(script,run_name="__main__")')
OPTIMIZER_OVERRIDES = dict(learning_rate=2e-5, epochs=2, batch_size=64)
PPO_LIMITS = {'batch_size': 8192, 'epochs': 64}
_ACTIVE_CHILD = None


class CoordinatorTerminated(BaseException):
    """Raised when the coordinator receives SIGTERM or SIGHUP."""


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def unchecked_abs(path):
    return Path(os.path.abspath(path))


def local_path(path):
    path = unchecked_abs(path)
    require(not str(path).startswith('\\\\'), f'Local path required: {path}')
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(not (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400),
                f'Reparse point forbidden: {part}')
    return path


def resolve_runtime_path(path):
    """Preserve the venv launcher path for exec; pin its resolved binary separately."""
    candidate = unchecked_abs(path)
    if not IS_WINDOWS:
        local_path(candidate.resolve(strict=True))
        return candidate
    return local_path(candidate)


def runtime_binary(path):
    return local_path(Path(path).resolve(strict=True) if not IS_WINDOWS else path)


def default_runtime_path():
    if IS_WINDOWS and RUNTIME.is_file():
        return RUNTIME
    return Path(sys.executable)


def default_native_path():
    for candidate in (
        REPO / 'native' / 'release-descriptor.json',
        REPO.parent / 'native' / 'release-descriptor.json',
    ):
        if candidate.is_file():
            return candidate
    if IS_WINDOWS:
        return NATIVE
    return REPO / 'native' / 'release-descriptor.json'


def default_reference_profile_path():
    env_path = os.environ.get(REFERENCE_PROFILE_ENV)
    if env_path:
        return Path(env_path)
    for candidate in (
        REPO / 'assets' / 'fixed-rival-profile.json',
        REPO / 'fixed-rival-profile.json',
        REPO.parent / 'assets' / 'fixed-rival-profile.json',
        REPO.parent / 'fixed-rival-profile.json',
    ):
        if candidate.is_file():
            return candidate
    if IS_WINDOWS:
        return REFERENCE_PROFILE
    return REPO / 'assets' / 'fixed-rival-profile.json'


def default_update_device():
    return 'dml:0' if IS_WINDOWS else 'cuda:0'


def sha(path):
    with local_path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pin(path, expected):
    require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'Invalid SHA-256 pin')
    require(sha(path) == expected, f'SHA-256 mismatch: {path}')


def read_json(path):
    path = local_path(path)
    require(path.stat().st_size <= 32 * 1024**2, f'JSON too large: {path}')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')


def acl(*paths):
    """Read and persist only the DACL on Windows; on POSIX check ordinary local filesystem paths."""
    if not paths:
        return
    checked = [local_path(path) for path in paths]
    if not IS_WINDOWS:
        for path in checked:
            info = path.lstat()
            require(stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode),
                    f'Expected an ordinary filesystem item: {path}')
        return
    literals = ','.join("'" + str(path).replace("'", "''") + "'" for path in checked)
    script = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
try {
    $account = [Security.Principal.NTAccount]::new($env:COMPUTERNAME, 'DELL')
    $sid = $account.Translate([Security.Principal.SecurityIdentifier])
    $access = [Security.AccessControl.AccessControlSections]::Access
    $required = [Security.AccessControl.FileSystemRights]::ReadAndExecute

    function Read-Dacl($item) {
        if ($item.PSIsContainer) { return [IO.Directory]::GetAccessControl($item.FullName, $access) }
        return [IO.File]::GetAccessControl($item.FullName, $access)
    }
    function Dell-Grant($dacl, $path) {
        $granted = 0
        foreach ($rule in $dacl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
            if ($rule.IdentityReference.Value -ne $sid.Value -or
                ($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly)) { continue }
            if ($rule.AccessControlType -eq 'Deny' -and ($rule.FileSystemRights -band $required)) {
                throw "DELL deny preserved: $path"
            }
            if ($rule.AccessControlType -eq 'Allow') { $granted = $granted -bor [int]$rule.FileSystemRights }
        }
        return ($granted -band [int]$required) -eq [int]$required
    }

    foreach ($path in $paths) {
        $item = Get-Item -LiteralPath $path -Force
        if ($item.PSProvider.Name -ne 'FileSystem' -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Expected an ordinary filesystem item: $path"
        }
        $dacl = Read-Dacl $item
        if (-not (Dell-Grant $dacl $path)) {
            $rule = [Security.AccessControl.FileSystemAccessRule]::new($sid, $required, 'Allow')
            $dacl.AddAccessRule($rule)
            if ($item.PSIsContainer) { [IO.Directory]::SetAccessControl($item.FullName, $dacl) }
            else { [IO.File]::SetAccessControl($item.FullName, $dacl) }
        }
        if (-not (Dell-Grant (Read-Dacl $item) $path)) { throw "DELL ReadAndExecute readback failed: $path" }
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
'''
    command = f'$paths = @({literals})\n' + script
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                            timeout=60, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    require(result.returncode == 0, 'DELL ACL check failed: ' + result.stderr.decode(errors='replace').strip())


def acl_tree(root):
    paths = [local_path(root)]
    for directory, dirs, files in os.walk(root, followlinks=False):
        paths.extend(local_path(Path(directory) / name) for name in (*dirs, *files))
    for index in range(0, len(paths), 24):
        acl(*paths[index:index + 24])


def _fsync_directory(directory):
    if IS_WINDOWS:
        return
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_json_fsync(path, payload):
    """Flush a same-directory temporary file before replacing the JSON record."""
    path = local_path(path)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(json_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
        acl(temporary)
        for delay in (0.05, 0.1, 0.3, 0.6, None):
            try:
                os.replace(temporary, path)
            except OSError as exc:
                if delay is None or getattr(exc, 'winerror', None) not in (5, 32, 33):
                    raise
                time.sleep(delay)
            else:
                break
        _fsync_directory(path.parent)
        acl(path)
    finally:
        temporary.unlink(missing_ok=True)


atomic_json = atomic_json_fsync


def _read_npy_scalar_int(raw):
    """Parse a tiny 0-d or 1-element integer .npy member without importing numpy."""
    require(raw.startswith(b'\x93NUMPY') and len(raw) > 10, 'Invalid .npy member')
    major = raw[6]
    if major == 1:
        header_len = int.from_bytes(raw[8:10], 'little')
        offset = 10 + header_len
        header = raw[10:offset].decode('latin-1')
    elif major in (2, 3):
        header_len = int.from_bytes(raw[8:12], 'little')
        offset = 12 + header_len
        header = raw[12:offset].decode('utf-8' if major == 3 else 'latin-1')
    else:
        raise RuntimeError(f'Unsupported .npy version: {major}')
    match = re.search(r"'descr'\s*:\s*'([^']+)'", header)
    require(match is not None, 'Unreadable .npy dtype')
    descr = match.group(1)
    payload = raw[offset:]
    fmt_map = {'<i8': '<q', '>i8': '>q', '<i4': '<i', '>i4': '>i', '<u8': '<Q', '<u4': '<I'}
    require(descr in fmt_map and len(payload) == struct.calcsize(fmt_map[descr]),
            f'Unexpected scalar integer .npy layout: {descr}')
    return struct.unpack(fmt_map[descr], payload)[0]


def inspect_room_npz(path):
    """Preflight architecture and optional Adam persistence without importing a GPU backend.

    The existing finetune codec verifies the full tensor schema and contents.
    """
    path = local_path(path)
    require(path.suffix.lower() == '.npz', 'An existing room256 NPZ is required')
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        records = [info for info in archive.infolist() if info.filename == 'metadata.npy']
        require(len(records) == 1 and records[0].file_size <= 8192, 'Invalid NPZ metadata member')
        raw = archive.read(records[0])
        adam_members = [name for name in names if name.startswith('adam_') and name.endswith('.npy')]
        adam_iteration = None
        if 'adam_iteration.npy' in names:
            record = archive.getinfo('adam_iteration.npy')
            require(record.file_size <= 8192, 'Invalid NPZ Adam iteration member')
            adam_iteration = _read_npy_scalar_int(archive.read(record))
    require(raw.startswith(b'\x93NUMPY\x01\x00') and len(raw) > 10, 'Unknown NPZ metadata format')
    offset = 10 + int.from_bytes(raw[8:10], 'little')
    metadata = json.loads(raw[offset:])
    require(metadata['architecture'] in (ARCH, 'deep512_room512_trial', 'deep1024_room1024_trial', 'deep4096_room4096_trial', 'deep8192_room8192_trial') and metadata['room_action_schema'] == 'jc-room-action/v1',
            'Checkpoint is outside the room256 action contract')
    adam_present = 'adam_version.npy' in adam_members and 'adam_iteration.npy' in adam_members and len(adam_members) >= 5
    return dict(metadata=metadata, member_count=len(names), adam_present=adam_present,
                adam_member_count=len(adam_members), adam_iteration=adam_iteration, has_aux='aux_w.npy' in names)


def room_npz(path):
    inspect_room_npz(path)


def source_freeze():
    files = {path for path in REPO.glob('*.py') if not path.name.startswith('test_')}
    files.update(path for path in (REPO / 'practice_room').rglob('*') if path.suffix in ('.py', '.json'))
    # Freeze relocated pure-preview dependencies and content/reference policy assets.
    for name in ('shared-project', 'content', 'content-card-effects', 'content-island-rules', 'content-unified', 'models', 'ui'):
        directory = REPO / name
        if directory.is_dir():
            files.update(path for path in directory.rglob('*') if path.is_file()
                         and path.suffix in ('.py', '.json', '.txt', '.js', '.css', '.html') and '__pycache__' not in path.parts)
    return {path.relative_to(REPO).as_posix(): sha(path) for path in sorted(files)}


def verify_freeze(config):
    # Source hashes in config are provenance only. Runtime and artifact pins remain enforced.
    pin(runtime_binary(config['runtime']), config['runtime_sha256'])
    if config.get('reference_profile') is not None:
        verify_artifact(config['reference_profile'])


def verify_linux_native_binary(exe_path):
    """On Linux, verify the pinned native binary is an executable ELF binary, never a Windows PE."""
    path = local_path(exe_path)
    with path.open('rb') as stream:
        magic = stream.read(4)
    require(magic == b'\x7fELF', f'Linux native release requires an ELF executable: {path}')
    require(os.access(path, os.X_OK), f'Linux native release executable lacks execute permission: {path}')


def release_assets(release):
    from practice_room.japan_cup.jc_release_assets import verify_candidate

    assets = verify_candidate(release['descriptor_path'], release['descriptor_sha256'])
    if IS_LINUX:
        verify_linux_native_binary(assets.exe_path)
    return assets


def uses_gpu_rollout(config):
    """Coordinate with inference via ROOM256_GPU_ROLLOUT=1 by default on CUDA."""
    if not isinstance(config, dict):
        return False
    device = config.get('update_device', '')
    if not isinstance(device, str) or device.split(':')[0] != 'cuda':
        return False
    env_override = os.environ.get(GPU_ROLLOUT_ENV)
    explicit = config.get('gpu_rollout')
    if explicit is not None and (jc_opt_profiles.PRESET_ENV not in os.environ or env_override is None):
        return bool(explicit)
    if env_override is not None:
        return env_override.strip().lower() not in ('0', 'false', 'no', 'off', '')
    return True


def _valid_gpu_rollout_collection_device(value):
    return isinstance(value, str) and re.fullmatch(r'cuda:[0-9]+', value) is not None


def validate_plan(config):
    minutes = config.get('resident_checkpoint_minutes')
    require(minutes is None or (type(minutes) is int and 1 <= minutes <= 60),
            'Resident checkpoint interval must be 1..60 minutes')
    start, end = config['train_seed_start'], config['train_seed_end']
    episodes, workers = config['episodes_per_batch'], config['workers']
    holdout = config['holdout_seeds']
    require(type(workers) is int and type(episodes) is int and 1 <= workers <= min(61, episodes) and episodes <= 192,
            'Expected 1 <= workers <= min(61, episodes-per-batch) and episodes-per-batch <= 192')
    require(0 <= start < end <= UINT32 and end - start >= episodes, 'Invalid uint32 training seed reservation')
    require(2 <= len(holdout) <= 1000 and len(set(holdout)) == len(holdout) and
            all(0 <= seed < UINT32 and not start <= seed < end for seed in holdout),
            'Holdout must be unique uint32 seeds outside the frozen training range')
    require(re.fullmatch(r'numpy|torch-cpu|(?:cuda|dml)(?::[0-9]+)?', config['update_device']),
            'Invalid finetune device')
    option_batch = config['gpu_option_batch']
    require(option_batch is None or (type(option_batch) is int and 32 <= option_batch <= 8192 and
                                    config['update_device'].split(':')[0] in {'cuda', 'dml'}),
            'GPU option batch requires CUDA or DML and a size in 32..8192')
    gpu_rollout = config.get('gpu_rollout')
    require(gpu_rollout is None or type(gpu_rollout) is bool, 'gpu_rollout must be a boolean or null')
    require(gpu_rollout is not True or config['update_device'].split(':')[0] == 'cuda',
            'gpu_rollout requires a CUDA update device')
    threads = config.get('update_blas_threads')
    require(config.get('race_objective') in (None, BEST_OF_THREE_OBJECTIVE), 'Unknown room race objective')
    require(config.get('race_objective') is None or episodes >= 3, 'Best-of-three requires at least three careers')
    require(threads is None or (type(threads) is int and 1 <= threads <= 32),
            'CPU update BLAS threads must be an integer in 1..32')
    rate = config['optimizer_overrides']['learning_rate']
    require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0, 'PPO learning rate must be finite and positive')
    for key, maximum in PPO_LIMITS.items():
        value = config['optimizer_overrides'].get(key)
        require(type(value) is int and 1 <= value <= maximum, f'PPO {key} must be an integer in 1..{maximum}')
    require(config['min_free_bytes'] >= 2 * GIB, 'Work root reserve must allow at least 2 GiB per attempt')
    if IS_WINDOWS:
        require(min(config.get('min_c_free_bytes', 0), config.get('min_e_free_bytes', 0)) >= 0,
                'C:/E: reserves cannot be negative')
    else:
        require(min(config.get('min_c_free_bytes', 0), config.get('min_e_free_bytes', 0)) >= 0,
                'Disk reserves cannot be negative')


@contextmanager
def writer_lock(root=None, *, record_owner=True):
    """Serialize auto-training writers per work root on Linux (flock) and Windows (mutex)."""
    if IS_WINDOWS:
        import ctypes
        from ctypes import wintypes

        suffix = ''
        if root is not None:
            normalized = str(unchecked_abs(root)).casefold().encode('utf-8')
            suffix = '-' + hashlib.sha256(normalized).hexdigest()[:16]
        name = rf'Global\UmaJcRoomAutoTraining20261128{suffix}'
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.CreateMutexW(None, False, name)
        error = ctypes.get_last_error()
        if not handle:
            raise ctypes.WinError(error)
        try:
            require(error != 183, 'Another room auto-training writer is active')
            yield
        finally:
            kernel.CloseHandle(handle)
        return

    require(root is not None, 'POSIX writer lock requires a work root')
    root = local_path(root)
    with ExitStack() as locks:
        if root.exists():
            require(root.is_dir(), f'Work root must be a directory: {root}')
            # Serialize even copied roots with no lock file, without creating one for a migration.
            locks.enter_context(_posix_writer_lock(root, os.O_RDONLY | os.O_DIRECTORY))
            lock_path = local_path(root / '.writer.lock')
        else:
            require(record_owner, f'Work root must exist: {root}')
            require(root.parent.is_dir(), f'Work root parent directory must exist: {root.parent}')
            tag = hashlib.sha256(str(root).encode('utf-8')).hexdigest()[:16]
            lock_path = local_path(root.parent / f'.room256-init-{tag}.lock')
        if record_owner or lock_path.exists():
            flags = os.O_CREAT | os.O_RDWR if record_owner else os.O_RDONLY
            fd = locks.enter_context(_posix_writer_lock(lock_path, flags | os.O_NONBLOCK))
            require(stat.S_ISREG(os.fstat(fd).st_mode), f'Writer lock must be an ordinary file: {lock_path}')
            if record_owner:
                payload = json.dumps(dict(pid=os.getpid(), host=socket.gethostname(),
                                          root=str(root), acquired_utc=utc()), separators=(',', ':')) + '\n'
                os.ftruncate(fd, 0)
                os.write(fd, payload.encode('utf-8'))
                os.fsync(fd)
        yield


@contextmanager
def _posix_writer_lock(path, flags):
    import fcntl

    fd = os.open(path, flags | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another room auto-training writer is active') from exc
        yield fd
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def terminate_process_group(proc, *, grace_seconds=5.0):
    """Terminate a child process and its full process group cleanly."""
    if proc is None or proc.poll() is not None:
        return
    if IS_WINDOWS:
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def _install_posix_signal_handlers():
    def _handle(signum, _frame):
        proc = _ACTIVE_CHILD
        if proc is not None:
            terminate_process_group(proc, grace_seconds=3.0)
        raise CoordinatorTerminated(f'Coordinator received signal {signum}')

    for name in ('SIGTERM', 'SIGHUP'):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, _handle)


def _enable_linux_pdeathsig(expected_parent_pid):
    """Bind the child to SIGTERM if its coordinator parent dies unexpectedly (e.g. SIGKILL)."""
    if not IS_LINUX:
        return
    import ctypes

    PR_SET_PDEATHSIG = 1
    try:
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG) failed')
    except OSError as exc:
        print(f'Warning: Linux PR_SET_PDEATHSIG unavailable: {exc}', file=sys.stderr, flush=True)
    if expected_parent_pid is not None and os.getppid() != expected_parent_pid:
        raise SystemExit(143)

    def _forward_term(_signum, _frame):
        try:
            os.killpg(0, signal.SIGTERM)
        except OSError:
            pass
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _forward_term)


def contain_child_processes():
    """Keep child lifecycle contained: Job Object on Windows; process groups + signal handlers on POSIX."""
    if not IS_WINDOWS:
        _install_posix_signal_handlers()
        return

    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):
        _fields_ = [('per_process', ctypes.c_int64), ('per_job', ctypes.c_int64),
                    ('flags', wintypes.DWORD), ('working_min', ctypes.c_size_t),
                    ('working_max', ctypes.c_size_t), ('active_processes', wintypes.DWORD),
                    ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD),
                    ('scheduling', wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('basic', Limits), ('io_counters', ctypes.c_uint64 * 6),
                    ('memory_limits', ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or
            not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess())):
        error = ctypes.get_last_error()
        kernel.CloseHandle(handle)
        raise ctypes.WinError(error)


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def verify_artifact(record):
    pin(record['path'], record['sha256'])


def _relative_subpath(raw_path, origin_root):
    """If raw_path lies strictly under origin_root (Windows or POSIX), return its relative tuple of parts."""
    if not isinstance(raw_path, str) or not isinstance(origin_root, str) or not raw_path or not origin_root:
        return None
    is_win = bool(re.match(r'^[A-Za-z]:[/\\]', origin_root)) or '\\' in origin_root
    if is_win:
        if '\\' not in raw_path and not re.match(r'^[A-Za-z]:[/\\]', raw_path):
            return None
        child, parent = PureWindowsPath(raw_path), PureWindowsPath(origin_root)
        if not child.is_absolute() or not parent.is_absolute():
            return None
        c_parts, p_parts = child.parts, parent.parts
        if len(c_parts) < len(p_parts):
            return None
        if tuple(part.casefold() for part in c_parts[:len(p_parts)]) != tuple(
                part.casefold() for part in p_parts):
            return None
        rel = c_parts[len(p_parts):]
    else:
        if not raw_path.startswith('/') or not origin_root.startswith('/'):
            return None
        child, parent = PurePosixPath(raw_path), PurePosixPath(origin_root)
        c_parts, p_parts = child.parts, parent.parts
        if len(c_parts) < len(p_parts) or c_parts[:len(p_parts)] != p_parts:
            return None
        rel = c_parts[len(p_parts):]
    require(not any(part in ('', '.', '..') for part in rel), f'Unsafe historical relative path: {raw_path}')
    return rel


def verify_continuation(root, state):
    """Verify imported cross-host continuation provenance anchored to the sealed origin state."""
    continuation = state.get('continuation')
    if continuation is None:
        return None
    require(isinstance(continuation, dict) and continuation.get('schema') == CONTINUATION_SCHEMA,
            'Unknown continuation provenance schema')
    root = local_path(root)
    require(local_path(continuation['target_work_root']) == root,
            'Continuation target_work_root differs from this work root')
    origin_record = continuation.get('origin_state')
    require(isinstance(origin_record, dict) and {'path', 'sha256'} <= origin_record.keys(),
            'Continuation lacks pinned origin_state record')
    origin_path = local_path(origin_record['path'])
    require(root in origin_path.parents, 'Continuation origin_state must reside inside this work root')
    verify_artifact(origin_record)
    origin_state = read_json(origin_path)
    verify_artifact(origin_record)
    require(origin_state.get('schema') == SCHEMA and
            origin_state.get('rounds_completed') == continuation.get('imported_at_round') and
            origin_state.get('next_seed') == continuation.get('imported_next_seed') and
            origin_state.get('current', {}).get('sha256') == continuation.get('imported_checkpoint_sha256') and
            origin_state.get('config', {}).get('trial_root') == continuation.get('origin_work_root'),
            'Continuation metadata disagrees with its pinned origin_state.json')
    if continuation.get('origin_source_root') is not None:
        baseline_rel = _relative_subpath(origin_state['baseline']['path'], continuation['origin_source_root'])
        require(baseline_rel is not None and continuation.get('target_baseline_path') is not None,
                'Continuation origin_source_root does not match origin baseline checkpoint')
    return continuation


def relocate_path(raw_path, continuation=None):
    """Map an imported historical receipt path onto this root without mutating historical JSON."""
    if continuation is None or not isinstance(raw_path, str) or not raw_path:
        return raw_path
    rel = _relative_subpath(raw_path, continuation.get('origin_work_root'))
    if rel is not None:
        target_root = local_path(continuation['target_work_root'])
        mapped = target_root.joinpath(*rel)
        require(mapped.is_relative_to(target_root), f'Relocated path escapes work root: {raw_path}')
        return str(mapped)
    origin_source = continuation.get('origin_source_root')
    target_baseline = continuation.get('target_baseline_path')
    if origin_source and target_baseline:
        rel_src = _relative_subpath(raw_path, origin_source)
        if rel_src is not None and tuple(part.casefold() for part in rel_src) == ('seed', 'room256-seed.npz'):
            return str(local_path(target_baseline))
    return raw_path


def relocate_artifact(record, continuation=None):
    if continuation is None or not isinstance(record, dict) or 'path' not in record:
        return record
    return dict(record, path=relocate_path(record['path'], continuation))


def _relocate_measurement(measurement, continuation=None):
    if continuation is None or not isinstance(measurement, dict):
        return measurement
    updated = dict(measurement)
    for key in ('measured_checkpoint', 'trained_checkpoint', 'trainer_success', 'trainer_report', 'trainer_freeze'):
        if key in updated:
            updated[key] = relocate_artifact(updated[key], continuation)
    return updated


def init_state(root, args):
    skill_inputs, skill_inputs_pin = {}, None
    if args.skill_inputs is not None:
        skill_inputs_pin = artifact(local_path(args.skill_inputs))
        if args.skill_inputs_sha256 is not None:
            require(skill_inputs_pin['sha256'] == args.skill_inputs_sha256.lower(), 'Skill input file SHA-256 mismatch')
        skill_inputs = read_json(skill_inputs_pin['path'])
        verify_artifact(skill_inputs_pin)
        require(isinstance(skill_inputs, dict) and
                skill_inputs.keys() <= {'race_evidence', 'native_inputs', 'allowlist_by_skill'} and
                all(isinstance(value, dict) for value in skill_inputs.values()), 'Invalid skill input file')
        for name in ('race_evidence', 'allowlist_by_skill'):
            require(all(re.fullmatch('[1-9][0-9]*', key) for key in skill_inputs.get(name, {})),
                    f'{name} requires positive decimal skill IDs')
    ref_path = local_path(args.reference_profile)
    profile = dict(path=str(ref_path), sha256=REFERENCE_PROFILE_SHA)
    verify_artifact(profile)
    archived = read_json(profile['path'])['source_user_json']
    verify_artifact(profile)
    profile['identity'] = {key: archived[key] for key in ('character', 'costume', 'rank', 'score')}
    runtime_path = resolve_runtime_path(args.runtime)
    config = dict(runtime=str(runtime_path), episodes_per_batch=args.episodes_per_batch,
                  workers=args.workers, update_device=args.update_device, gpu_option_batch=args.gpu_option_batch,
                  optimizer_overrides=OPTIMIZER_OVERRIDES.copy(),
                  train_seed_start=args.train_seed, train_seed_end=args.train_seed + args.train_seed_count,
                  holdout_seeds=args.holdout_seed or [2128001, 2128002],
                  min_free_bytes=args.min_free_gib * GIB,
                  min_c_free_bytes=(args.min_c_free_gib * GIB if IS_WINDOWS else 0),
                  min_e_free_bytes=(args.min_e_free_gib * GIB if IS_WINDOWS else 0),
                  skip_luna=args.skip_luna,
                  skill_inputs=skill_inputs, skill_inputs_pin=skill_inputs_pin,
                  archive_root=str(local_path(args.archive_root)), reference_profile=profile,
                  update_blas_threads=4, race_objective=BEST_OF_THREE_OBJECTIVE,
                  trial_root=str(local_path(root)),
                  trial_seed_identity=dict(path=str(local_path(TRIAL_PROVENANCE)), sha256=TRIAL_PROVENANCE_SHA))
    if args.checkpoint_root is not None:
        config['checkpoint_root'] = str(checkpoint_base(args.checkpoint_root, create=True))
    if args.gpu_rollout is not None:
        config['gpu_rollout'] = args.gpu_rollout
    validate_plan(config)
    initial = local_path(args.checkpoint)
    release = dict(descriptor_path=str(local_path(args.release)), descriptor_sha256=args.release_sha256.lower())
    baseline = dict(path=str(initial), sha256=args.checkpoint_sha256.lower(), evaluation=None)
    verify_artifact(baseline)
    room_npz(initial)
    release_assets(release)
    config.update(runtime_sha256=sha(runtime_binary(config['runtime'])), sources=source_freeze())
    require(REPORT_MODULE.replace('.', '/') + '.py' in config['sources'], 'Report module missing')
    require(args.skip_luna or SKILL_MODULE.replace('.', '/') + '.py' in config['sources'], 'Luna module missing')
    if args.storage_manifest is not None:
        require(STORAGE_SOURCE in config['sources'], 'Storage module missing')
        path = local_path(args.storage_manifest)
        pin(path, args.storage_manifest_sha256.lower())
        registry = read_json(path)
        require(registry['schema'] == 'jc-room-auto-storage-registry/v1' and
                isinstance(registry['manifest'], list) and isinstance(registry['terminal_rounds'], list),
                'Expected an explicit owned-storage registry with terminal rounds')
        config['storage_registry'] = dict(artifact=artifact(path), **registry)
    root.mkdir(exist_ok=True)
    existing_entries = [entry for entry in root.iterdir() if entry.name != '.writer.lock']
    require(not existing_entries, f'Initialization requires an empty exclusive work directory: {root}')
    for directory in (root / 'work', root / 'temp', root / 'profile', (root / 'profile' / PREFERENCES).parent):
        directory.mkdir()
    preferences = root / 'profile' / PREFERENCES
    local_appdata = os.environ.get('LOCALAPPDATA') if IS_WINDOWS else None
    existing_preferences = Path(local_appdata) / PREFERENCES if local_appdata else None
    source_preferences = args.pool_preferences or existing_preferences
    if source_preferences is not None and (args.pool_preferences or source_preferences.is_file()):
        raw = local_path(source_preferences).read_bytes()
        require(len(raw) <= 16384, 'Pool preferences exceed finetune limit')
        with preferences.open('xb') as stream:
            stream.write(raw)
    config.update(preferences_path=str(preferences),
                  preferences_sha256=sha(preferences) if preferences.exists() else None)
    acl_tree(root)
    state = dict(schema=SCHEMA, status='ready', created_utc=utc(), config=config, release=release,
                 rounds_completed=0, next_seed=config['train_seed_start'], pending=None, last_error=None,
                 baseline=baseline, best=None, current=dict(baseline), previous=None, report=None)
    atomic_json(root / 'state.json', state)


def work_environment(root, release, config=None):
    env = os.environ.copy()
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONPYCACHEPREFIX', UPDATE_BLAS_ENV):
        env.pop(key, None)
    env.update(dict(zip(RELEASE_ENV, (release['descriptor_path'], release['descriptor_sha256']), strict=True)))
    env.update(LOCALAPPDATA=str(root / 'profile'), TMP=str(root / 'temp'), TEMP=str(root / 'temp'),
               TMPDIR=str(root / 'temp'), TORCH_HOME=str(root / 'temp'), XDG_CACHE_HOME=str(root / 'temp'),
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    if isinstance(config, dict):
        profile = config.get('reference_profile')
        if isinstance(profile, dict) and profile.get('path'):
            env[REFERENCE_PROFILE_ENV] = str(profile['path'])
        if config.get('update_device', '').split(':')[0] == 'cuda':
            if jc_opt_profiles.PRESET_ENV not in env or GPU_ROLLOUT_ENV not in env:
                env[GPU_ROLLOUT_ENV] = '1' if uses_gpu_rollout(config) else '0'
        else:
            env.pop(GPU_ROLLOUT_ENV, None)
    return env


@contextmanager
def hook_environment(environment):
    original = {key: os.environ.get(key) for key in os.environ.keys() | environment.keys()
                if os.environ.get(key) != environment.get(key)}
    for key in original:
        if key in environment:
            os.environ[key] = environment[key]
        else:
            del os.environ[key]
    try:
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def timed(times, group):
    row = dict(group=group, started_utc=utc())
    start = time.perf_counter()
    try:
        yield
    finally:
        row.update(finished_utc=utc(), wall_seconds=time.perf_counter() - start)
        times.append(row)


def emit_coordinator_timing(root, pending, phase, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        return
    payload = json.dumps(dict(phase=phase.replace('-', '_'), seconds=seconds),
                         separators=(',', ':'), allow_nan=False)
    emit_coordinator_log(root, pending, f'ROOM_TIMING_V1 {payload}')


def emit_coordinator_log(root, pending, line):
    print(line, flush=True)

    # The trainer attempt is reachable from pending state and the committed
    # report's trainer-success pin. This sidecar is diagnostic only.
    try:
        attempt = local_path(pending['attempt'])
        require(attempt.parent == local_path(root / 'work') and attempt.is_dir(),
                'Timing attempt is outside work root')
        path = local_path(attempt / 'coordinator-timing.log')
        exists = path.exists()
        if exists:
            info = path.lstat()
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                    'Timing log must be an ordinary, unshared file')
        with path.open('ab' if exists else 'xb') as log:
            if not exists:
                acl(path)
            log.write((line + '\n').encode('utf-8'))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Coordinator timing sidecar unavailable: {exc}', file=sys.stderr, flush=True)


def new_attempt(root, label):
    parent = local_path(root / 'work')
    directory = Path(tempfile.mkdtemp(prefix=f'{label}-', dir=parent))
    acl(directory)
    return directory


def configured_checkpoint_root(config):
    primary = config.get('checkpoint_root')
    alias = config.get('checkpoint_directory')
    if 'checkpoint_root' in config and 'checkpoint_directory' in config:
        require(primary == alias, 'checkpoint_root and checkpoint_directory disagree')
    value = primary if 'checkpoint_root' in config else alias
    if 'checkpoint_root' in config or 'checkpoint_directory' in config:
        require(value, 'Empty checkpoint root')
    return value


def checkpoint_base(value, *, create=False):
    require(Path(value).is_absolute() and '..' not in Path(value).parts,
            'Checkpoint root must be an absolute local path')
    path = local_path(value)
    if create:
        # Provision the dedicated directory before using it as a disk-usage target.
        path.mkdir(parents=True, exist_ok=True)
    require(path.is_dir(), f'Checkpoint directory unavailable: {path}')
    return path


def _migration_generation(path, base, number):
    if path.name != 'checkpoint.npz' or path.parent.parent != base:
        return None
    for target in MIGRATIONS:
        label = target.replace('_', '-')
        pattern = rf'round-{number:06d}-migrate-{label}-' r'[0-9]{8}T[0-9]{12}Z-[0-9a-f]{12}'
        if re.fullmatch(pattern, path.parent.name):
            return target
    return None


def checkpoint_generation(path, base, number):
    """Recognize this round's imported, trained, or migrated checkpoint."""
    path = local_path(path)
    if path == base / f'round-{number:06d}-checkpoint.npz':
        return 'flat'
    if path.name == 'checkpoint.npz' and path.parent.parent == base:
        name = path.parent.name
        if re.fullmatch(rf'resident-round-{number:06d}-[0-9]+-[0-9]+-[0-9]+', name):
            return 'resident'
        if re.fullmatch(rf'round-{number:06d}-train-[a-zA-Z0-9_-]+', name):
            return 'attempt'
        if _migration_generation(path, base, number) is not None:
            return 'migration'
    return None


def new_checkpoint_directory(config, label):
    if not configured_checkpoint_root(config):
        return None
    require(re.fullmatch(r'(?:round-[0-9]{6,}-train-[a-zA-Z0-9_-]+|resident-round-[0-9]{6,}-[0-9]+-[0-9]+-[0-9]+)', label),
            'Invalid checkpoint generation name')
    directory = local_path(checkpoint_base(configured_checkpoint_root(config)) / label)
    directory.mkdir(exist_ok=False)
    return directory


def maybe_release(state, admission):
    current = state['release']
    if admission is None:
        return current
    verify_artifact(admission)
    proof = read_json(admission['path'])
    proposed = {key: proof[key] for key in ('descriptor_path', 'descriptor_sha256')}
    proposed['descriptor_path'] = str(local_path(proposed['descriptor_path']))
    if proposed['descriptor_sha256'] == current['descriptor_sha256'] and current.get('evidence') == admission:
        return current
    require(proof['schema'] == 'jc-room-auto-release-admission/v1' and
            proof['parent_descriptor_sha256'] == current['descriptor_sha256'] and
            current['descriptor_sha256'] != proposed['descriptor_sha256'],
            'Candidate admission differs from the current parent release')
    for name in ('native_verification', 'dml_validation'):
        record = proof[name]
        verify_artifact(record)
        result = read_json(record['path'])
        require(result['status'] == 'verified' and result['descriptor_sha256'] == proposed['descriptor_sha256'], f'Candidate lacks matching {name} evidence')
    release_assets(proposed)
    return dict(proposed, evidence=admission, parent_descriptor_sha256=current['descriptor_sha256'])


def trainer_command(config, pending, output):
    command = [config['runtime'], '-B', '-u', '-c', BOOTSTRAP, str(REPO), str(Path(__file__).resolve()),
               '--_trainer-child']
    if IS_LINUX:
        command.extend(['--_parent-pid', str(os.getpid())])
    command.extend(['--output-dir', str(output), '--checkpoint', pending['parent']['path'],
                    '--architecture', inspect_room_npz(pending['parent']['path'])['metadata']['architecture'], '--update-device', config['update_device'], '--batches', '1',
                    '--episodes-per-batch', str(config['episodes_per_batch']), '--validation-seeds', '0',
                    '--workers', str(config['workers']), '--seed', str(pending['seed_start'])])
    if pending.get('checkpoint_dir'):
        command.extend(['--checkpoint-output-dir', pending['checkpoint_dir']])
    if config['gpu_option_batch'] is not None:
        command.extend(['--gpu-option-batch', str(config['gpu_option_batch'])])
    if config.get('update_blas_threads') is not None:
        command.extend(['--update-blas-threads', str(config['update_blas_threads'])])
    command.extend(['--ppo-learning-rate', str(config['optimizer_overrides']['learning_rate'])])
    for key in PPO_LIMITS:
        command.extend(['--ppo-' + key.replace('_', '-'), str(config['optimizer_overrides'][key])])
    if config.get('race_objective') is not None:
        command.extend(['--race-objective', config['race_objective']])
    if uses_training_preferred(config):
        command.append('--training-head-to-head')
    return command


def trainer_child(argv, *, resident=None, persistent_pool=None, incoming_rl_state=None, training_round_id=None,
                  parent_checkpoint_sha256=None, init_rl_state=False):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--_parent-pid', dest='_parent_pid', type=int)
    for key in PPO_LIMITS:
        parser.add_argument('--ppo-' + key.replace('_', '-'), dest=key, type=int)
    parser.add_argument('--ppo-learning-rate', dest='learning_rate', type=float)
    overrides, trainer_args = parser.parse_known_args(argv)
    override_values = vars(overrides)
    parent_pid = override_values.pop('_parent_pid', None)
    if IS_LINUX and resident is None:
        _enable_linux_pdeathsig(parent_pid)
    for key, value in override_values.items():
        if key == 'learning_rate':
            if not math.isfinite(value) or value <= 0:
                parser.error('PPO learning rate must be finite and positive')
        elif not 1 <= value <= PPO_LIMITS[key]:
            parser.error(f'PPO {key} must be an integer in 1..{PPO_LIMITS[key]}')

    import finetune_jc_ppo256 as fine

    fine.OPTIMIZER = dict(fine.OPTIMIZER, **(OPTIMIZER_OVERRIDES | override_values))
    args = fine.arguments(trainer_args)
    if resident is None:
        return fine.run(args)
    options = {'persistent_pool': persistent_pool} if persistent_pool is not None else {}
    return fine.run(args, resident=resident, score_resident_rollout=preferred_training_score,
                    incoming_rl_state=incoming_rl_state, training_round_id=training_round_id,
                    parent_checkpoint_sha256=parent_checkpoint_sha256, init_rl_state=init_rl_state, **options)


def rollout_model_identity(report, frozen):
    """Resident GPU workers bind their requests to the exact in-memory parameters."""
    parameter_sha = report.get('rollout_parameter_sha256')
    if parameter_sha is None:
        require('rollout_parameter_sha256' not in frozen, 'Unexpected resident rollout identity')
        return report['start_checkpoint_sha256']
    require(isinstance(parameter_sha, str) and re.fullmatch(r'[a-f0-9]{64}', parameter_sha) and
            parameter_sha == frozen.get('rollout_parameter_sha256') ==
            report['start_parameter_sha256'] == frozen['start_parameter_sha256'],
            'Resident collection is not bound to the frozen parent parameters')
    return parameter_sha


def verify_training(config, pending, output):
    checkpoint_output = local_path(Path(pending.get('checkpoint_dir', output)))
    configured_root = configured_checkpoint_root(config)
    if pending.get('checkpoint_dir'):
        require(configured_root, 'Pending external checkpoint lacks configured root')
        shape = checkpoint_generation(checkpoint_output / 'checkpoint.npz', checkpoint_base(configured_root), pending['round'])
        require((shape == 'attempt' and checkpoint_output.name == output.parent.name) or
                (shape == 'resident' and checkpoint_output.name.startswith(
                    f"resident-round-{pending['round']:06d}-{pending['seed_start']}-")),
                'Pending checkpoint directory differs from its training attempt')
    report_path, freeze_path = output / 'report.json', output / 'freeze.json'
    report, frozen = read_json(report_path), read_json(freeze_path)
    expected_parent = pending['parent']['sha256']
    architecture = inspect_room_npz(pending['parent']['path'])['metadata']['architecture']
    expected_args = dict(seed=pending['seed_start'], architecture=architecture, batches=1, validation_seeds=0,
                         episodes_per_batch=config['episodes_per_batch'], workers=config['workers'],
                         workers_explicit=True, new_card=None, overlap_validation=False,
                         gpu_option_batch=config['gpu_option_batch'], update_device=config['update_device'])
    if pending.get('checkpoint_dir'):
        expected_args['checkpoint_output_dir'] = str(checkpoint_output)
    threads = config.get('update_blas_threads')
    if threads is not None:
        expected_args['update_blas_threads'] = threads
        blas = report.get('update_blas')
        require(isinstance(blas, dict) and blas.get('requested_threads') == blas.get('configured_threads') == threads
                and blas.get('inherited_request') == str(threads) and blas.get('collection_threads') == 1
                and blas.get('inherited_environment') == dict.fromkeys(BLAS_ENV, str(threads)),
                'Trainer did not report the frozen update and collection BLAS configuration')
    require(report['schema'] == 'jc-ppo256-finetune/v2' and report['status'] == 'completed' and
            all(report['args'].get(key) == value for key, value in expected_args.items()) and
            report['start_weight_sha256'] == report['start_weight_readback_sha256'] == expected_parent and
            frozen['input_weight_sha256'] == expected_parent and report['migration']['applied'] is False and
            report['input_architecture'] == report['architecture'] == frozen['architecture'] == architecture and
            report['input_parameter_sha256'] == report['start_parameter_sha256'] and
            report['policy_mode'] == 'network_sample_v1' and report['action_selection'] == 'sample' and
            report['validation']['skipped'] is True and report['validation_overlap']['enabled'] is False and
            report['race_seeds'] == list(RACE_SEEDS) and report['gate_sha256'] == GATE_SHA,
            'Trainer did not complete the intended room256 parent/seed/policy contract')
    require(report['pool_snapshot'] == frozen, 'Report and freeze disagree within the trainer receipt')
    require(all(report['optimizer'].get(key) == value for key, value in config['optimizer_overrides'].items()),
            'Actual optimizer differs from the A/B configuration')
    binding = report['training_release']
    release = pending['release']
    assets = release_assets(release)
    require(binding == frozen['training_release'] and binding['no_rival'] is True and
            local_path(binding['descriptor_path']) == local_path(release['descriptor_path']) and
            binding['descriptor_sha256'] == assets.descriptor_sha256 and
            binding['native_sha256'] == assets.exe_sha256 and
            binding['candidate_manifest_sha256'] == assets.manifest_sha256 and
            binding['data_sha256'] == dict(assets.data_sha256), 'Trainer used a different native release')
    require(len(report['batches']) == 1, 'Expected exactly one collection and update')
    batch = report['batches'][0]
    objective = config.get('race_objective')
    if objective is not None:
        require(report['args'].get('race_objective') == report.get('race_objective') ==
                frozen.get('race_objective') == batch.get('race_objective') == objective,
                'Trainer did not apply the frozen race objective')
    batch_dir = output / 'batch-0001'
    collection_device = report.get('collection_device')
    require(batch == read_json(batch_dir / 'update.json') and batch['batch'] == 1 and
            batch['update_device'] == report['update_device'] == frozen['update_device'] and
            report['update_device']['requested'] == config['update_device'] and
            collection_device == frozen.get('collection_device') and
            (_valid_gpu_rollout_collection_device(collection_device) if uses_gpu_rollout(config)
             else collection_device == 'cpu') and
            report['collection_workers'] == frozen['collection_workers'] == config['workers'],
            'Trainer batch or actual compute device differs')
    option_batch = config['gpu_option_batch']
    if option_batch is not None:
        require(report.get('gpu_option_batch') == frozen.get('gpu_option_batch') ==
                batch.get('gpu_option_batch') == report['optimizer'].get('option_batch') == option_batch,
                'Trainer did not apply the frozen candidate group cap')
    device_backend = config['update_device'].split(':')[0]
    if device_backend in {'dml', 'cuda'}:
        require(report['update_device']['backend'] == device_backend and
                report['update_device']['cpu_fallback'] is False, 'GPU backend fell back or differs')
    start_sha = report['start_checkpoint_sha256']
    require(batch['parent_weight_sha256'] == frozen['start_checkpoint_sha256'] == start_sha,
            'Batch parent differs from pre-update checkpoint')
    pin(checkpoint_output / 'start-checkpoint.npz', start_sha)
    rollout_sha = rollout_model_identity(report, frozen)
    manifest_path = batch_dir / 'manifest.json'
    manifest = read_json(manifest_path)
    rollout = batch['rollout']
    require(rollout == dict(manifest, manifest_sha256=sha(manifest_path)) and
            manifest['checkpoint_sha256'] == rollout_sha and manifest['workers'] == config['workers'] and
            len(manifest['episodes']) == config['episodes_per_batch'], 'Unexpected collection manifest')
    if uses_gpu_rollout(config):
        telemetry = manifest.get('rollout_inference', {})
        require(telemetry.get('device') == collection_device and
                (telemetry.get('clean_shutdown') is True or
                 (telemetry.get('round_drained') is True and telemetry.get('engine_released') is True)) and
                telemetry.get('errors') == 0 and
                telemetry.get('total_requests', 0) > 0,
                'Missing successful CUDA rollout inference evidence')
    for index, entry in enumerate(manifest['episodes']):
        seed = pending['seed_start'] + index
        require(entry['path'] == f'episode-{index:04d}.json.gz' and
                entry['job'] == dict(seed=seed, policy_seed=seed * 1009 + 256001, group='OPEN'),
                'Rollout job differs from its frozen train seed')
        pin(batch_dir / entry['path'], entry['sha256'])
    expected = report['checkpoint_sha256']
    require(expected == report['checkpoint_readback_sha256'] == batch['checkpoint_sha256'] ==
            batch['checkpoint_readback_sha256'] == report['checkpoint_publication']['source_sha256'],
            'Trainer success checkpoint hashes differ')
    checkpoint = checkpoint_output / 'checkpoint.npz'
    require(os.path.samefile(checkpoint, checkpoint_output / 'batch-0001/checkpoint.npz'),
            'Published batch inode differs')
    pin(checkpoint, expected)
    child_npz = inspect_room_npz(checkpoint)
    verify_artifact(pending['parent'])
    parent_npz = inspect_room_npz(pending['parent']['path'])
    if 'rollout_parameter_sha256' in report:
        adam_report = report['adam_persistence']
        adam_batch = batch['adam_persistence']
        require(device_backend == 'cuda' and uses_gpu_rollout(config) and
                adam_report.get('status') == adam_batch.get('status') == 'resumed' and
                type(adam_batch.get('input_iteration')) is int and
                adam_report['input_iteration'] == adam_batch['input_iteration'] and
                type(adam_batch.get('output_iteration')) is int and
                0 < adam_batch['input_iteration'] < adam_batch['output_iteration'] and
                child_npz['adam_present'] and child_npz['adam_iteration'] == adam_batch['output_iteration'],
                'Resident checkpoint did not preserve its advanced Adam state')
    elif device_backend in {'dml', 'cuda'} and parent_npz['adam_present']:
        adam_report = report.get('adam_persistence')
        adam_batch = batch.get('adam_persistence')
        require(isinstance(adam_report, dict) and isinstance(adam_batch, dict) and
                adam_report.get('status') == 'resumed' and adam_batch.get('status') == 'resumed' and
                adam_report.get('input_iteration') == adam_batch.get('input_iteration') == parent_npz['adam_iteration'] and
                type(adam_batch.get('output_iteration')) is int and
                adam_batch['output_iteration'] > parent_npz['adam_iteration'] and
                child_npz['adam_present'] and child_npz['adam_iteration'] == adam_batch['output_iteration'],
                'Trainer did not preserve full Adam optimizer state across the round')
    return dict(checkpoint=dict(path=str(checkpoint), sha256=expected), report=artifact(report_path),
                freeze=artifact(freeze_path)), report, frozen


def save_state(root, state):
    if (rl_state := state.get('rl_state')) is not None:
        validate_rl_state(rl_state)
        require(type(state.get('rounds_completed')) is int and state['rounds_completed'] == rl_state['round_id']
                and state.get('current', {}).get('sha256') == rl_state['source_checkpoint_file_sha256']
                and state.get('source_adam_iteration', rl_state['source_adam_iteration'])
                == rl_state['source_adam_iteration'], 'rl_state differs from the committed checkpoint pointer')
    atomic_json_fsync(root / 'state.json', state)


def _sync_checkpoint_dir(path):
    if not IS_WINDOWS:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _read_migration_receipt(state):
    record = state.get('migration')
    if record is None:
        return None
    require(isinstance(record, dict) and record.keys() == {'path', 'sha256'} and
            isinstance(record['path'], str) and local_path(record['path']).is_file(),
            'Missing or invalid migration receipt pin')
    pin(record['path'], record['sha256'])
    receipt = read_json(record['path'])
    require(isinstance(receipt, dict), 'Invalid migration receipt')
    return receipt


def _verify_migration_checkpoint(binding, *, target, enabled, iteration):
    from practice_room.advisor import jc_ppo_deep as deep

    require(isinstance(binding, dict) and binding.keys() == {'path', 'file_sha256', 'parameter_sha256'} and
            isinstance(binding['path'], str) and Path(binding['path']).is_absolute(),
            'Invalid migration checkpoint binding')
    path = local_path(binding['path'])
    require(path.is_file(), f'Missing migration checkpoint: {path}')
    pin(path, binding['file_sha256'])
    require(deep.checkpoint_parameter_sha(path) == binding['parameter_sha256'],
            'Migration checkpoint parameter SHA-256 differs')
    info = inspect_room_npz(path)
    metadata = dict(info['metadata'])
    require(metadata.pop(target, False) is enabled and
            info['adam_present'] and info['adam_iteration'] == iteration,
            f'Migration checkpoint {target.replace("_", " ")} or Adam iteration differs')
    # The codec stores auxiliary layout in tensor membership, outside the metadata.
    return metadata, info['has_aux']


def _rebind_rl_state(rl_state, checkpoint):
    rebound = dict(rl_state, source_parameter_sha256=checkpoint['parameter_sha256'],
                   source_checkpoint_file_sha256=checkpoint['file_sha256'])
    rebound['state_sha256'] = rl_state_digest(rebound)
    return validate_rl_state(rebound, require_committed=True)


def _verify_migration_trainer(state, receipt, trainer_receipt, parent_pin):
    binding = receipt.get('trainer_receipt')
    if trainer_receipt is None and binding == parent_pin:
        # The system wrapper pins its committed parent directly.
        if state.get('report') is None and state['rounds_completed'] == 0 and state.get('baseline'):
            require(parent_pin == {key: state['baseline'][key] for key in parent_pin},
                    'Migration parent differs from the initial baseline')
        return

    continuation = state.get('continuation')
    if trainer_receipt is None:
        report = state.get('report')
        require(isinstance(report, dict) and local_path(report['path']).is_file(),
                'Migration lacks a committed trainer receipt')
        pin(report['path'], report['sha256'])
        round_report = read_json(report['path'])
        require(round_report.get('round') == receipt['round'], 'Migration trainer report round differs')
        trainer_receipt = relocate_artifact(round_report['trainer_success'], continuation)
    require(binding == trainer_receipt and isinstance(binding, dict) and
            binding.keys() == {'path', 'sha256'} and local_path(binding['path']).is_file(),
            'Migration trainer receipt pin differs')
    pin(binding['path'], binding['sha256'])
    trainer = read_json(binding['path'])
    original = relocate_artifact(trainer['checkpoint'], continuation)
    config = state['config']
    base = configured_checkpoint_root(config)
    flat_import = base and checkpoint_generation(parent_pin['path'], checkpoint_base(base), receipt['round']) == 'flat'
    require(trainer.get('exit_code') == 0 and original['sha256'] == parent_pin['sha256'] and
            (original['path'] == parent_pin['path'] or flat_import),
            'Migration parent differs from the trainer success receipt')
    if trainer.get('rl_state_sha256') is not None:
        require(trainer['rl_state_sha256'] == receipt['parent_rl_state_sha256'],
                'Migration parent RL state differs from the trainer success receipt')


def verify_migration_binding(state, *, trainer_receipt=None, checkpoint_root=None):
    """Verify the same-round migration receipt and both committed bindings."""
    receipt = _read_migration_receipt(state)
    if receipt is None:
        return None
    target = next((key for key, (schema, _) in MIGRATIONS.items() if schema == receipt.get('schema')), None)
    require(target is not None, 'Invalid migration receipt schema')
    fields = {'schema', 'round', 'next_seed', 'source_adam_iteration', 'parent', 'child',
              'parent_rl_state_sha256', 'child_rl_state_sha256', 'trainer_receipt'}
    operation_field = 'migration' if target == 'turn_context' else 'operation'
    fields.add(operation_field)
    if target == 'turn_context':
        fields.add('seed')
    require(receipt.keys() == fields and receipt[operation_field] == MIGRATIONS[target][1] and
            (target != 'turn_context' or type(receipt['seed']) is int and receipt['seed'] >= 0),
            'Invalid migration receipt fields or operation')
    for key, state_key in (('round', 'rounds_completed'), ('next_seed', 'next_seed')):
        require(type(receipt[key]) is type(state.get(state_key)) is int and receipt[key] == state[state_key],
                f'Migration {key} differs from the committed state')
    iteration = receipt['source_adam_iteration']
    state_iteration = state.get('source_adam_iteration', iteration)
    require(type(iteration) is int and iteration >= 0 and type(state_iteration) is int and state_iteration == iteration,
            'Migration source Adam iteration differs')
    parent, child = receipt['parent'], receipt['child']
    current = state['current']
    require(isinstance(child, dict) and child.get('path') == current['path'] and
            child.get('file_sha256') == current['sha256'] and current.get('evaluation') is None and
            current.get('measurement_status') == 'unmeasured',
            'Migration child differs from the unmeasured committed checkpoint')
    child_path = local_path(child['path'])
    receipt_path = local_path(state['migration']['path'])
    base = checkpoint_base(checkpoint_root) if checkpoint_root is not None else child_path.parent.parent
    require(_migration_generation(child_path, base, receipt['round']) == target and
            receipt_path == child_path.with_name('migration.json'), 'Migration files are outside their checkpoint generation')
    rl_state = validate_rl_state(
        state.get('rl_state'), require_committed=True, expected_round_id=receipt['round'],
        expected_file_sha256=child['file_sha256'], expected_parameter_sha256=child.get('parameter_sha256'),
        expected_adam_iteration=iteration)
    require(rl_state['state_sha256'] == receipt['child_rl_state_sha256'], 'Migration child RL state digest differs')
    parent_layout = _verify_migration_checkpoint(parent, target=target, enabled=False, iteration=iteration)
    require(_rebind_rl_state(rl_state, parent)['state_sha256'] == receipt['parent_rl_state_sha256'],
            'Migration parent RL state digest differs')
    _verify_migration_trainer(state, receipt, trainer_receipt, dict(path=parent['path'], sha256=parent['file_sha256']))
    require(_verify_migration_checkpoint(child, target=target, enabled=True, iteration=iteration) == parent_layout,
            'Migration changed the checkpoint architecture or another capability')
    return receipt


def _migration_parent_rl_state(state, parent, iteration):
    rl_state = state.get('rl_state')
    objective = state['config'].get('race_objective', OBJECTIVE)
    if rl_state is None:
        from practice_room.advisor.jc_bimodal_schedule import resolve_bimodal_schedule_config

        env = os.environ.copy()
        if jc_opt_profiles.PRESET_ENV in env:
            env.update(jc_opt_profiles.resolve_opt_profile(environ=env).env)
        require(not resolve_popart_config(environ=env).enabled and resolve_bimodal_schedule_config(environ=env) is None,
                'Legacy checkpoint migration requires PopArt and schedules disabled')
        return build_rl_state(round_id=state['rounds_completed'], objective_version=objective, popart_state=None,
                              bimodal_schedule=None, aux_weight_schedule=None,
                              source_parameter_sha256=parent['parameter_sha256'],
                              source_checkpoint_file_sha256=parent['file_sha256'], source_adam_iteration=iteration)
    return validate_rl_state(rl_state, require_committed=True, expected_round_id=state['rounds_completed'],
                             expected_file_sha256=parent['file_sha256'],
                             expected_parameter_sha256=parent['parameter_sha256'],
                             expected_adam_iteration=iteration, expected_objective_version=objective)


def publish_turn_context_migration(root, *, seed=0, checkpoint_base=None, verify_fn=None):
    require(type(seed) is int and seed >= 0, 'Migration seed must be a nonnegative integer')
    return publish_migration(root, 'turn_context', seed=seed, checkpoint_base=checkpoint_base, verify_fn=verify_fn)


def publish_migration(root, target, *, seed=None, checkpoint_base=None, verify_fn=None):
    """Publish an explicit CPU-only migration while holding the normal branch writer lock."""
    from practice_room.advisor import jc_ppo_deep as deep

    root = local_path(root)
    require(target in MIGRATIONS, f'Unknown migration target: {target}')
    schema, operation = MIGRATIONS[target]
    options = {}
    if target == 'turn_context':
        seed = 0 if seed is None else seed
        require(type(seed) is int and seed >= 0, 'Migration seed must be a nonnegative integer')
        options['seed'] = seed
    else:
        require(seed is None, 'Only turn-context migration accepts a seed')
    with writer_lock(root, record_owner=False):
        state = read_json(root / 'state.json')
        require(isinstance(state, dict) and state.get('schema') == SCHEMA, 'Unknown work root schema')
        require('pending' in state and state['pending'] is None, 'Cannot migrate while a round is pending')
        current = state['current']
        path = local_path(current['path'])
        info = inspect_room_npz(path)
        require(not info['metadata'].get(target, False), f'Current checkpoint already has {target.replace("_", " ")}')
        require(state.get('migration') is None, 'An active migration must be consumed by the next training round')
        config = state['config']
        require(not config.get('trial_root') or local_path(config['trial_root']) == root,
                'State trial_root differs from the migration work root')
        require(state.get('compact_transition') is None, 'Finish the compact checkpoint transition before migration')
        verify_continuation(root, state)
        round_report, _ = (verify_fn or verify_committed_artifacts)(state)
        number = state['rounds_completed']
        require(type(number) is int and number >= 0 and type(state['next_seed']) is int,
                'Invalid committed round or next seed')
        iteration = info['adam_iteration']
        require(info['adam_present'] and type(iteration) is int and iteration >= 0 and
                state.get('source_adam_iteration', iteration) == iteration,
                'Migration requires the committed Adam iteration')
        parent_pin = dict(path=current['path'], sha256=current['sha256'])
        if round_report is not None:
            trainer_receipt = relocate_artifact(round_report['trainer_success'], state.get('continuation'))
        else:
            require(verify_fn is not None or (number == 0 and state.get('baseline')),
                    'Migration lacks a committed trainer receipt')
            trainer_receipt = parent_pin
        pin(path, current['sha256'])
        model, adam = deep.load_model(path, with_adam=True)
        parent = dict(path=str(path), file_sha256=current['sha256'], parameter_sha256=deep.parameter_sha(model))
        parent_rl_state = _migration_parent_rl_state(state, parent, iteration)

        configured_base = configured_checkpoint_root(config)
        base = local_path(checkpoint_base or configured_base or root)
        require(base.is_dir() and (not configured_base or base == local_path(configured_base)),
                'Migration checkpoint directory must exist and match the configured root')
        migrate = getattr(deep, f'add_{target}')
        child_model, child_adam = migrate(model, adam, **options)
        del model, adam
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        label = target.replace('_', '-')
        directory = base / f'round-{number:06d}-migrate-{label}-{timestamp}-{uuid.uuid4().hex[:12]}'
        directory.mkdir(exist_ok=False)
        checkpoint = directory / 'checkpoint.npz'
        # save_model fsyncs the file and verifies both hashes before exposing its inode.
        child = dict(path=str(checkpoint), parameter_sha256=deep.parameter_sha(child_model),
                     file_sha256=deep.save_model(child_model, checkpoint, adam_state=child_adam))
        del child_model, child_adam
        acl(directory, checkpoint)
        child_rl_state = _rebind_rl_state(parent_rl_state, child)
        receipt = dict(schema=schema, round=number, next_seed=state['next_seed'], source_adam_iteration=iteration,
                       parent=parent, child=child, parent_rl_state_sha256=parent_rl_state['state_sha256'],
                       child_rl_state_sha256=child_rl_state['state_sha256'], trainer_receipt=trainer_receipt, **options)
        receipt['migration' if target == 'turn_context' else 'operation'] = operation
        receipt_path = directory / 'migration.json'
        atomic_json_fsync(receipt_path, receipt)
        _sync_checkpoint_dir(directory)
        _sync_checkpoint_dir(base)
        migrated = dict(state, current=dict(path=child['path'], sha256=child['file_sha256'], evaluation=None,
                                            measurement_status='unmeasured'),
                        rl_state=child_rl_state, migration=artifact(receipt_path))
        verify_migration_binding(migrated, trainer_receipt=trainer_receipt if round_report is not None else None,
                                 checkpoint_root=base)
        save_state(root, migrated)
        _sync_checkpoint_dir(root)
        return migrated


def commit_checkpoint_state(root, state, candidate):
    """Under the branch writer lock, durably publish the candidate before retiring old links."""
    current = state['current']
    require(state.get('migration') is None, 'Normal checkpoint commits must clear the migration binding')
    require(all(current[k] == candidate[k] for k in ('path', 'sha256')), 'State current differs from candidate')
    if not configured_checkpoint_root(state['config']):
        # Both callers already verified the training output in the original work layout.
        save_state(root, state)
        _sync_checkpoint_dir(root)
        return
    base = checkpoint_base(configured_checkpoint_root(state['config']))
    path = local_path(candidate['path'])
    shape = checkpoint_generation(path, base, state['rounds_completed'])
    require(shape in {'attempt', 'resident'},
            'Candidate checkpoint outside expected round directory')
    verify_artifact(candidate)
    inspect_room_npz(path)
    with path.open('rb+' if IS_WINDOWS else 'rb') as handle:
        os.fsync(handle.fileno())
    _sync_checkpoint_dir(path.parent)
    _sync_checkpoint_dir(base)
    previous = read_json(root / 'state.json')
    old = local_path(previous['current']['path'])
    require(previous['rounds_completed'] < state['rounds_completed'], 'Stale checkpoint commit')
    roles = ('current', 'baseline') if uses_training_preferred(state['config']) else ('current', 'baseline', 'best', 'previous')
    protected = {local_path(state[role]['path']) for role in roles if state.get(role)}
    migration = _read_migration_receipt(previous)
    save_state(root, state)
    # A failed directory sync leaves the old files available even if replace() already succeeded.
    _sync_checkpoint_dir(root)

    def retire(point, shape):
        if shape in {'attempt', 'resident'}:
            alias = local_path(point.parent / 'batch-0001' / 'checkpoint.npz')
            if alias.is_file() and alias not in protected and point.is_file() and os.path.samefile(alias, point):
                alias.unlink()
            start = local_path(point.parent / 'start-checkpoint.npz')
            if start not in protected:
                start.unlink(missing_ok=True)
        if shape and point not in protected:
            point.unlink(missing_ok=True)
            if shape == 'migration':
                local_path(point.parent / 'migration.json').unlink(missing_ok=True)
                if not any(point.parent.iterdir()):
                    point.parent.rmdir()
        if shape in {'attempt', 'resident'}:
            for directory in (point.parent / 'batch-0001', point.parent):
                if directory.is_dir() and not any(directory.iterdir()):
                    directory.rmdir()

    try:
        retire(path, shape)
        retire(old, checkpoint_generation(old, base, previous['rounds_completed']))
        if migration is not None:
            parent = local_path(migration['parent']['path'])
            retire(parent, checkpoint_generation(parent, base, previous['rounds_completed']))
    except (OSError, RuntimeError) as exc:
        print(f'Checkpoint committed. Cleanup deferred: {exc}', file=sys.stderr, flush=True)


def request_pause(root):
    require(local_path(root / 'state.json').is_file(), 'Pause requires an initialized work root')
    require(not (root / 'STOP').exists(), 'A permanent STOP is already requested')
    marker = local_path(root / 'PAUSE')
    try:
        with marker.open('xb'):
            pass
    except FileExistsError:
        info = local_path(marker).stat()
        require(stat.S_ISREG(info.st_mode) and info.st_size == 0, 'PAUSE must be an empty regular file')
    else:
        acl(marker)


def boundary_mode(root, state):
    if (root / 'STOP').exists() or state['status'] == 'stopped':
        return 'stopped'
    if (root / 'PAUSE').exists() or state['status'] == 'paused':
        return 'paused'
    return None


def resume_training(root, state, *, workers=None, episodes=None, gpu_option_batch=None, update_blas_threads=None,
                    ppo_batch_size=None, ppo_epochs=None, ppo_learning_rate=None, update_device=None,
                    gpu_rollout=None, checkpoint_root=None, checkpoint_directory=None):
    """Called under the writer lock, before any child starts."""
    require(boundary_mode(root, state) != 'stopped', 'This work root is permanently stopped')
    config = state['config']
    saved_checkpoint_root = configured_checkpoint_root(config)
    require(checkpoint_root is None or checkpoint_directory is None or checkpoint_root == checkpoint_directory,
            'Conflicting checkpoint root arguments')
    selected_checkpoint_root = checkpoint_root if checkpoint_root is not None else checkpoint_directory
    if selected_checkpoint_root is not None:
        require(state['pending'] is None, 'Changing checkpoint root requires a committed boundary')
        if state.get('migration') is not None:
            current_base = local_path(state['current']['path']).parent.parent
            require(local_path(selected_checkpoint_root) == current_base,
                    'Checkpoint root must contain the active migration generation')
        config = dict(config, checkpoint_root=str(checkpoint_base(selected_checkpoint_root, create=True)))
    elif saved_checkpoint_root is not None:
        config = dict(config, checkpoint_root=saved_checkpoint_root)
    config.pop('checkpoint_directory', None)
    options = {'gpu_option_batch': gpu_option_batch, 'update_blas_threads': update_blas_threads,
               'update_device': update_device, 'gpu_rollout': gpu_rollout}
    update_options = {key: value for key, value in options.items() if value is not None}
    ppo_options = {'batch_size': ppo_batch_size, 'epochs': ppo_epochs, 'learning_rate': ppo_learning_rate}
    optimizer_updates = {key: value for key, value in ppo_options.items() if value is not None}
    if workers is not None or episodes is not None or update_options or optimizer_updates:
        require(state['pending'] is None, 'Changing training settings requires a committed round boundary')
    if workers is not None or episodes is not None:
        if workers is None:
            workers = min(config['workers'], episodes)
        if episodes is None:
            episodes = max(config['episodes_per_batch'], workers)
        config = dict(config, workers=workers, episodes_per_batch=episodes)
    if update_options:
        config = dict(config, **update_options)
        if 'update_device' in update_options and update_options['update_device'].split(':')[0] not in {'cuda', 'dml'}:
            config['gpu_option_batch'] = None
        if 'update_device' in update_options and update_options['update_device'].split(':')[0] != 'cuda':
            config.pop('gpu_rollout', None)
    if optimizer_updates:
        config = dict(config, optimizer_overrides=dict(config['optimizer_overrides'], **optimizer_updates))
    validate_plan(config)
    if root == TRIAL_ROOT:
        # Refresh provenance without using source hashes as a resume admission gate.
        config = dict(config, sources=source_freeze())
    verify_freeze(config)
    marker = local_path(root / 'PAUSE')
    paused = marker.exists()
    if paused:
        require(marker.is_file() and marker.stat().st_size == 0, 'PAUSE must be an empty regular file')
    require(boundary_mode(root, state) != 'stopped', 'This work root is permanently stopped')
    resumed = dict(state, status='ready', config=config)
    if paused:
        # Keep Dashboard Resume available if interrupted before marker removal.
        save_state(root, dict(resumed, status='paused'))
        marker.unlink()
    require(boundary_mode(root, resumed) != 'stopped', 'This work root is permanently stopped')
    save_state(root, resumed)
    return resumed


def historical_weight_available(record):
    path = local_path(record['path'])
    try:
        path.lstat()
    except FileNotFoundError:
        require(isinstance(record['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', record['sha256']),
                'Invalid SHA-256 pin')
        return False
    return True


def verify_committed_artifacts(state):
    """Check the committed model and receipt pins without replaying old code."""
    config = state['config']
    continuation = state.get('continuation')
    release_assets(state['release'])
    models = []
    records = []
    for role in ('baseline', 'best', 'current', 'previous'):
        model = state[role]
        if model is None:
            continue
        records.append(model.get('evaluation'))
        if (role in ('best', 'previous') and uses_training_preferred(config)
                and not historical_weight_available(model)):
            continue
        models.append(model)
    records += models
    records += [state['report'], config.get('skill_inputs_pin'), state['release'].get('evidence')]
    round_report = receipt = None
    success = None
    if state['report']:
        verify_artifact(state['report'])
        round_report = read_json(state['report']['path'])
        require(round_report['round'] == state['rounds_completed'], 'Committed round report differs')
        success = relocate_artifact(round_report['trainer_success'], continuation)
        verify_artifact(success)
        receipt = read_json(success['path'])
        current = {key: state['current'][key] for key in ('path', 'sha256')}
        original = relocate_artifact(receipt['checkpoint'], continuation)
        migrated = False
        if state.get('migration') is not None:
            verify_migration_binding(state, trainer_receipt=success, checkpoint_root=configured_checkpoint_root(config))
            migrated = True
        elif configured_checkpoint_root(config):
            base = checkpoint_base(configured_checkpoint_root(config))
            raw = Path(current['path'])
            require(raw.is_absolute() and '..' not in raw.parts, 'Unsafe committed checkpoint path')
            current_path = local_path(raw)
            if current_path.is_relative_to(base):
                shape = checkpoint_generation(current_path, base, state['rounds_completed'])
                require(shape is not None, 'Unexpected checkpoint path for committed round')
                # A flat file is the imported current. The historical receipt keeps its original path.
                migrated = shape == 'flat' and original['sha256'] == current['sha256']
            else:
                # The last state in the original work layout can be read before the first split commit.
                work = local_path(config['trial_root']) / 'work' if config.get('trial_root') else None
                legacy = (work and current_path.name == 'checkpoint.npz' and current_path.parent.name == 'train'
                          and current_path.parent.parent.parent == work and re.fullmatch(
                              rf"round-{state['rounds_completed']:06d}-train-[a-zA-Z0-9_-]+", current_path.parent.parent.name))
                require(legacy and original == current, 'Committed checkpoint outside the configured root')
        require(receipt['exit_code'] == 0 and (original == current or migrated),
                'Published checkpoint differs from the trainer success receipt')
        if round_report.get('score_contract') == PREFERRED_MEASUREMENT:
            measured = _stored_preferred(state.get('previous'), continuation=continuation)
            best = _stored_preferred(state.get('best'), continuation=continuation)
            require(uses_training_preferred(config) and state['current'].get('evaluation') is None and
                    state['current'].get('measurement_status') == 'unmeasured' and measured is not None and
                    round_report.get('score_source') == SCORE_SOURCE and
                    round_report.get('score_subject') == 'rollout_parent' and
                    round_report.get('current_checkpoint') == receipt['checkpoint'] and
                    round_report.get('measured_checkpoint') == measured[0]['measurement']['measured_checkpoint'] and
                    round_report.get('measurement') == measured[0]['measurement'] and
                    round_report['current'] is None and round_report['previous'] == measured[0] and
                    state.get('head_to_head') == measured[0]['head_to_head'] and
                    best is not None and round_report['best'] == best[0],
                    'Committed preferred report does not separate measured parent and unmeasured child')
        records += [relocate_artifact(receipt['report'], continuation),
                    relocate_artifact(receipt['freeze'], continuation)]
    if success is None and state.get('migration') is not None:
        require(state['rounds_completed'] == 0 and state.get('baseline'),
                'Migration lacks a committed trainer receipt')
        verify_migration_binding(state, checkpoint_root=configured_checkpoint_root(config))
    for path, digest in {(record['path'], record['sha256']) for record in records if record}:
        pin(path, digest)
    for path in {model['path'] for model in models}:
        room_npz(local_path(path))
    return round_report, receipt


def enable_owned_archive(root, state):
    """Migrate the frozen launcher and enable the spool at an idle commit boundary."""
    require(state['status'] in {'paused', 'ready'} and state['pending'] is None
            and boundary_mode(root, state) != 'stopped', 'Archive requires an idle committed round boundary')
    config = state['config']
    require(valid_spool_owner(root.name),
            'Work root name cannot identify a dedicated spool')
    require(local_path(config['archive_root']) == local_path(ARCHIVE_ROOT), 'Owned archive requires the dedicated F root')
    owner = config.get('owned_archive_owner')
    require(owner is None or owner == root.name, 'Existing archive owner differs from the work root')
    migrated = dict(config, owned_archive_owner=root.name)
    verify_freeze(migrated)
    validate_plan(migrated)
    verify_committed_artifacts(state)
    enabled = dict(state, config=migrated)
    enabled['storage'] = archive_boundary(root, enabled, dry_run=True)
    save_state(root, enabled)
    return enabled


@contextmanager
def stream_trainer_log(path, update_device):
    """Show newly appended lines without changing the trainer's output sink."""
    done = Event()

    def follow():
        partial = b''
        ppo_announced = False

        def display(raw):
            nonlocal ppo_announced
            line = raw.rstrip(b'\r').decode('utf-8', errors='replace')
            print(line, flush=True)
            count = re.match(r'^batch-0001: (\d+)/(\d+) ', line)
            if count and count[1] == count[2] and not ppo_announced:
                print(f'Collection complete; next phase is one PPO update on {update_device}', flush=True)
                ppo_announced = True

        with path.open('rb') as source:
            while True:
                chunk = source.read(65536)
                if chunk:
                    *lines, partial = (partial + chunk).split(b'\n')
                    for line in lines:
                        display(line)
                    continue
                if done.wait(0.2):
                    # Drain data written between the EOF read and the signal.
                    *lines, partial = (partial + source.read()).split(b'\n')
                    for line in lines:
                        display(line)
                    if partial:
                        display(partial)
                    return

    thread = Thread(target=follow, name='trainer-log', daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _pending_trainer_success(pending):
    """A declared completed update must never fall through to fresh training."""
    previous_attempt = pending.get('attempt')
    receipt = pending.get('trained')
    declared = pending.get('phase') == 'trained' or receipt is not None
    require(not declared or (isinstance(previous_attempt, str) and bool(previous_attempt) and
                            isinstance(receipt, dict) and {'path', 'sha256'} <= receipt.keys()),
            'Declared trained round lacks a complete attempt and trainer receipt')
    success = local_path(previous_attempt) / 'trainer-success.json' if previous_attempt else None
    if declared:
        require(success.is_file() and local_path(receipt['path']) == success,
                'Declared trainer receipt is missing or differs from its attempt')
        verify_artifact(receipt)
    return success


def run_trainer_subprocess(command, *, cwd, env, log_file):
    """Run the trainer in an isolated process group on POSIX and clean up on interruption."""
    global _ACTIVE_CHILD
    kwargs = dict(cwd=cwd, env=env, stdout=log_file, stderr=subprocess.STDOUT, close_fds=True)
    if not IS_WINDOWS:
        kwargs['start_new_session'] = True
    proc = subprocess.Popen(command, **kwargs)
    _ACTIVE_CHILD = proc
    try:
        return proc.wait()
    finally:
        try:
            if proc.poll() is None:
                terminate_process_group(proc)
        finally:
            if _ACTIVE_CHILD is proc:
                _ACTIVE_CHILD = None


def train_phase(root, state):
    config, pending = state['config'], state['pending']
    success = _pending_trainer_success(pending)
    if success is not None and (success.is_file() or pending.get('trained') is not None):
        receipt = pending.get('trained')
        if receipt is not None:
            verify_artifact(receipt)
            require(local_path(receipt['path']) == success, 'Successful trainer receipt path differs')
        sealed = read_json(success)
        require(sealed['exit_code'] == 0, 'Trainer lacks a successful exit receipt')
        verified, report, frozen = verify_training(config, pending, success.parent / 'train')
        require(all(sealed[key] == value for key, value in verified.items()), 'Sealed trainer results changed')
        if receipt is None:
            pending.update(phase='trained', trained=artifact(success))
            save_state(root, state)
        return sealed, report, frozen

    attempt = new_attempt(root, f'round-{pending["round"]:06d}-train')
    checkpoint_dir = new_checkpoint_directory(config, attempt.name)
    pending.update(phase='training', attempt=str(attempt))
    if checkpoint_dir is not None:
        pending['checkpoint_dir'] = str(checkpoint_dir)
    else:
        pending.pop('checkpoint_dir', None)
    save_state(root, state)
    output = attempt / 'train'
    times = []
    with (attempt / 'trainer.log').open('xb') as log:
        acl(attempt / 'trainer.log')
        environment = dict(work_environment(root, pending['release'], config), PYTHONIOENCODING='utf-8')
        if config.get('update_blas_threads') is not None:
            environment.update(dict.fromkeys((UPDATE_BLAS_ENV, *BLAS_ENV), str(config['update_blas_threads'])))
        same_race = '; each finished career races the fixed reference horse' if uses_training_preferred(config) else ''
        rollout_mode = f' ({GPU_ROLLOUT_ENV}={environment[GPU_ROLLOUT_ENV]})' if GPU_ROLLOUT_ENV in environment else ''
        print(f'Round {pending["round"]}: collecting {config["episodes_per_batch"]} OPEN careers '
              f'with {config["workers"]} rollout workers{rollout_mode}{same_race}; log {attempt / "trainer.log"}',
              flush=True)
        command = trainer_command(config, pending, output)
        if (incoming := state.get('rl_state')) is not None:
            rl_input = attempt / 'incoming-rl-state.json'
            atomic_json_fsync(rl_input, incoming)
            command.extend(['--rl-state', str(rl_input)])
        with stream_trainer_log(attempt / 'trainer.log', config['update_device']), timed(times, 'train'):
            returncode = run_trainer_subprocess(command, cwd=REPO, env=environment, log_file=log)
    require(returncode == 0, f'Trainer exit {returncode}; see {attempt / "trainer.log"}')
    verified, report, frozen = verify_training(config, pending, output)
    acl_tree(attempt)
    receipt = dict(verified, exit_code=0, timing=times[0])
    success = attempt / 'trainer-success.json'
    atomic_json(success, receipt)
    pending.update(phase='trained', trained=artifact(success))
    save_state(root, state)
    return receipt, report, frozen


def verified_terminals(trained, report):
    folder = local_path(trained['report']['path']).parent / 'batch-0001'
    terminals = []
    for entry in report['batches'][0]['rollout']['episodes']:
        path = folder / entry['path']
        pin(path, entry['sha256'])
        with gzip.open(path, 'rb') as stream:
            raw = stream.read(64 * 1024**2 + 1)
        require(len(raw) <= 64 * 1024**2, 'Rollout receipt exceeds decompressed limit')
        row = json.loads(raw)
        require(row['job'] == entry['job'] and row['policy_mode'] == report['policy_mode'] and
                row['checkpoint_sha256'] == report['batches'][0]['rollout']['checkpoint_sha256'],
                'Rollout evidence differs from manifest')
        terminals.append(row['terminal'])
    return terminals


def skill_phase(root, state, trained, report, frozen, source, times):
    config, pending = state['config'], state['pending']
    if config['skip_luna']:
        return dict(status='skipped_for_diagnostics', switch_allowed=False)
    if pending.get('skill_receipt') is not None:
        verify_artifact(pending['skill_receipt'])
        recorded = read_json(pending['skill_receipt']['path'])
        times.append(recorded['timing'])
        return recorded['result']
    skills = importlib.import_module(SKILL_MODULE)
    inputs = config['skill_inputs']
    work = root / 'skill-maintenance'
    scopes = inputs.get('allowlist_by_skill')
    extra = {} if scopes is None else {'allowlist_by_skill': {int(key): value for key, value in scopes.items()}}
    with timed(times, 'skill_maintenance'), hook_environment(work_environment(root, pending['release'], config)):
        result = skills.run_skill_maintenance_round(
            verified_terminals(trained, report), source=source, release_freeze=frozen['training_release'],
            work_dir=work, race_evidence={int(key): value for key, value in inputs.get('race_evidence', {}).items()},
            native_inputs=inputs.get('native_inputs'), **extra)
    require(result['switch_allowed'] is False, 'Luna output cannot authorize release activation')
    emit_coordinator_timing(root, pending, 'skill_maintenance', times[-1]['wall_seconds'])
    if work.exists():
        acl_tree(work)
    sealed = local_path(pending['attempt']) / 'skill-result.json'
    atomic_json(sealed, dict(result=result, timing=times[-1]))
    pending['skill_receipt'] = artifact(sealed)
    save_state(root, state)
    return result


def check_head_to_head(evaluation, panel, panel_sha, profile):
    summary = evaluation['head_to_head']
    episodes, finished, races, wins, losses, ties = (summary[key] for key in
        ('episodes', 'finished', 'sample_count', 'wins', 'losses', 'ties'))
    require(evaluation['panel_sha256'] == panel_sha and evaluation['collection']['head_to_head'] is True and
            summary['schema'] == 'jc-auto-head-to-head-summary/v1' and
            all(type(count) is int and count >= 0 for count in (episodes, finished, races, wins, losses, ties)) and
            episodes == len(panel['jobs']) and finished == evaluation['summary']['finished'] <= episodes and
            races == summary['total_races'] == wins + losses + ties == finished * len(panel['race_seeds']),
            'Head-to-head completion or heat count differs from the frozen holdout')
    clocks = tuple(summary[key] for key in ('player_mean_raw_seconds', 'rival_mean_raw_seconds', 'mean_gap_seconds'))
    if races:
        player, rival, gap = clocks
        receipts = [episode.get('head_to_head') for episode in evaluation['episodes'] if episode['status'] == 'ok']
        require(summary['status'] == 'ok' and summary['profile_sha256'] == profile['sha256'] and
                len(receipts) == finished and
                all(isinstance(receipt, dict) and receipt.get('gates_sha256') == panel['gates_sha256']
                    for receipt in receipts) and
                all(type(value) in (int, float) and math.isfinite(value) for value in clocks) and
                min(player, rival) > 0 and math.isclose(player - rival, gap, rel_tol=0, abs_tol=1e-8),
                'Head-to-head reference, gates, or raw clocks differ from the evaluation contract')
    else:
        require(summary['status'] == 'no_finishes' and clocks == (None, None, None),
                'Unfinished holdout contains head-to-head times')


def read_best_of_three_cache(record, panel, panel_sha, profile, report_api, *, historical=False):
    require(record is not None and record.get('evaluation') is not None, 'Best-of-three reference cache is missing')
    saved = record['evaluation']
    verify_artifact(saved)
    row = read_json(saved['path'])
    verify_artifact(saved)
    collection, episodes = row['collection'], row['episodes']
    require(row['schema'] == 'jc-auto-checkpoint-evaluation/v1' and row['panel_sha256'] == panel_sha and
            row['checkpoint_sha256'] == collection['checkpoint_sha256'] == record['sha256'] and
            [entry['job'] for entry in collection['episodes']] == panel['jobs'] and
            len(episodes) == len(panel['jobs']) == row['summary']['episodes'] and
            sum(episode['status'] == 'ok' for episode in episodes) == row['summary']['finished'] and
            all(all(episode[key] == job[key] for key in ('seed', 'group', 'policy_seed')) and
                ('deck' not in job or episode['deck'] == job['deck'])
                for episode, job in zip(episodes, panel['jobs'], strict=True)),
            'Best-of-three reference cache does not match its checkpoint or frozen jobs')
    bridge = row.get('historical_cache_bridge')
    require(row.get('head_to_head_profile_sha256') == profile['sha256'] and
            all(isinstance(receipt, dict) and receipt.get('profile_sha256') == profile['sha256'] and
                all(receipt.get(key) == value for key, value in panel['release'].items()) and
                receipt.get('sample_count') == len(panel['race_seeds'])
                for receipt in (episode.get('head_to_head') for episode in episodes if episode['status'] == 'ok')),
            'Best-of-three cache has a different head-to-head profile or release')
    check_head_to_head(row, panel, panel_sha, profile)
    if bridge is not None:
        require(not historical and bridge['to_panel_sha256'] == panel_sha and
                bridge['reference_profile_sha256'] == profile['sha256'] and bridge['reevaluated'] is False,
                'Best-of-three historical cache provenance differs')
    scored = report_api.with_best_of_three_metrics(row)
    if historical:
        return row  # Compare the original bytes' payload to the pinned committed report before bridging.
    require(scored['summary'] == row['summary'], 'Best-of-three reference is missing its committed objective score')
    return scored


def trial_initial_references(state):
    """Only the authenticated round-zero 256 seed may lack review caches."""
    if state['rounds_completed'] != 0:
        return False
    config = state['config']
    pin(TRIAL_PROVENANCE, TRIAL_PROVENANCE_SHA)
    proof = read_json(TRIAL_PROVENANCE)
    require(config.get('trial_root') == str(TRIAL_ROOT) == proof['trial_root'] and
            config.get('trial_seed_identity') == dict(path=str(TRIAL_PROVENANCE), sha256=TRIAL_PROVENANCE_SHA) and
            proof['architecture'] == ARCH and state.get('panel') is None and state['report'] is None and
            state['previous'] is None and state['best'] is None and
            state['baseline'] == state['current'] == dict(proof['seed'], evaluation=None) and
            state['next_seed'] == proof['next_seed'] and state['release'] == proof['release'] and
            config['race_objective'] == BEST_OF_THREE_OBJECTIVE and
            config['reference_profile'] == proof['reference_profile'],
            'Fresh trial baseline exception requires the authenticated round-zero seed and root')
    verify_artifact(proof['seed'])
    room_npz(Path(proof['seed']['path']))
    pending = state.get('pending')
    require(pending is None or (pending['round'] == 1 and pending['parent'] == state['current'] and
                               pending['release'] == state['release'] and pending['seed_start'] == proof['next_seed']),
            'Fresh trial pending parent differs')
    return True


def best_of_three_references(state, report_api):
    if trial_initial_references(state):
        return {}
    config, panel = state['config'], state['panel']
    profile = config['reference_profile']
    verify_artifact(profile)
    old_panel_sha = report_api._digest(panel)
    transition = config.get(BEST_OF_THREE_TRANSITION)
    if transition is not None:
        require(transition['schema'] == BEST_OF_THREE_TRANSITION_SCHEMA and
                transition['prior_round'] == state['rounds_completed'] and
                transition['prior_current'] == state['current'] and transition['prior_report'] == state['report'] and
                transition['next_seed'] == state['next_seed'] and transition['release'] == state['release'] and
                transition['old_panel_sha256'] == old_panel_sha and
                transition['old_freeze_sha256'] == panel['freeze_sha256'] and
                transition['reference_profile_sha256'] == profile['sha256'],
                'Best-of-three transition no longer binds the committed references')
    points = {}
    for role, name in (('baseline', 'baseline'), ('current', 'previous'), ('best', 'prior-best')):
        record = state[role]
        if role == 'best' and record is None and config.get('trial_root') is not None:
            continue  # Ineligible early rounds may legitimately have no best.
        row = read_best_of_three_cache(record, panel, old_panel_sha, profile, report_api,
                                       historical=transition is not None)
        if transition is not None:
            new_panel_sha = report_api._digest(dict(panel, freeze_sha256=transition['new_freeze_sha256']))
            row = report_api.with_best_of_three_metrics(row)
            row.update(panel_sha256=new_panel_sha, historical_cache_bridge=dict(
                source_evaluation=record['evaluation'], from_panel_sha256=old_panel_sha, to_panel_sha256=new_panel_sha,
                reference_profile_sha256=profile['sha256'], reevaluated=False))
        points[name] = row
    return points


SCORE_SOURCE = 'train_preferred_third'
PREFERRED_MEASUREMENT = 'jc-training-parent-measurement/v1'


def uses_training_preferred(config):
    return config.get('train_preferred_score') is True


def _career_mean(terminal):
    if not isinstance(terminal, dict) or terminal.get('status') != 'ok' or terminal.get('cached') is True:
        return None
    mean = terminal.get('mean_raw_seconds')
    samples = terminal.get('samples')
    if type(mean) not in (int, float) or not math.isfinite(mean) or mean <= 0:
        return None
    if not isinstance(samples, list) or len(samples) != 36:
        return None
    times = []
    for sample in samples:
        seconds = sample.get('raw_seconds') if isinstance(sample, dict) else None
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            return None
        times.append(float(seconds))
    if not math.isclose(sum(times) / len(times), float(mean), rel_tol=0, abs_tol=1e-8):
        return None
    return float(mean)


def _read_scoring_fields(path, digest):
    pin(path, digest)
    initial = 256 * 1024
    limit = 2 * 1024**2  # Match the rollout archive and dashboard metadata ceiling.
    with gzip.open(path, 'rb') as stream:
        prefix = stream.read(initial)
        try:
            return _scoring_prefix_fields(path, prefix)
        except (ValueError, RuntimeError):
            if len(prefix) < initial:
                raise
        prefix += stream.read(limit - len(prefix))
    return _scoring_prefix_fields(path, prefix)


def _scoring_prefix_fields(path, prefix):
    text = prefix.decode('utf-8', errors='ignore')
    decoder = json.JSONDecoder()
    head = None
    pos = 0
    while pos < len(text) and text[pos] in ' \t\r\n':
        pos += 1
    require(pos < len(text) and text[pos] == '{', f'{path.name} is not a JSON object')
    pos += 1
    while pos < len(text):
        while pos < len(text) and text[pos] in ' \t\r\n':
            pos += 1
        key, end = decoder.raw_decode(text, pos)
        pos = end
        while pos < len(text) and text[pos] in ' \t\r\n':
            pos += 1
        require(pos < len(text) and text[pos] == ':', f'{path.name} has a malformed episode key')
        pos += 1
        while pos < len(text) and text[pos] in ' \t\r\n':
            pos += 1
        value, end = decoder.raw_decode(text, pos)
        pos = end
        while pos < len(text) and text[pos] in ' \t\r\n':
            pos += 1
        if key == 'head_to_head':
            head = value
        if key == 'terminal' and isinstance(value, dict):
            return value, head
        require(pos < len(text) and text[pos] == ',', f'{path.name} terminal is outside the episode prefix')
        pos += 1
    raise RuntimeError(f'{path.name} terminal is outside the episode prefix')


OUTCOME_KEYS = ('wins', 'ties', 'losses', 'sample_count')


def _heat_counts(head, player_mean, rival_mean):
    """Check the native 36 paired finishes. Older receipts may have no paired samples."""
    if not isinstance(head, dict) or head.get('status') != 'ok' or head.get('cached') is True:
        return None
    samples = head.get('samples')
    if not isinstance(samples, list) or len(samples) != 36 or head.get('sample_count') != len(samples):
        return None
    counts = dict.fromkeys(OUTCOME_KEYS, 0)
    seeds = set()
    totals = [0., 0.]
    for sample in samples:
        if not isinstance(sample, dict) or sample.get('cached') is True:
            return None
        seed = sample.get('seed')
        if type(seed) is not int or not 0 <= seed < 2**32 or seed in seeds:
            return None
        seeds.add(seed)
        clocks = []
        for i, name in enumerate(('player', 'rival')):
            row = sample.get(name)
            if not isinstance(row, dict) or row.get('cached') is True:
                return None
            clock = row.get('raw_seconds')
            if type(clock) not in (int, float) or not math.isfinite(clock) or clock <= 0:
                return None
            clocks.append(clock)
            totals[i] += clock
        gap = clocks[0] - clocks[1]
        outcome = 'win' if gap < 0 else 'loss' if gap > 0 else 'tie'
        saved_gap = sample.get('gap_seconds')
        if (sample.get('outcome') != outcome or type(saved_gap) not in (int, float)
                or not math.isclose(gap, saved_gap, rel_tol=0, abs_tol=1e-6)):
            return None
        counts[{'win': 'wins', 'loss': 'losses', 'tie': 'ties'}[outcome]] += 1
    counts['sample_count'] = len(samples)
    for total, saved, manifest in zip(totals, (head.get('player_mean_raw_seconds'),
                                              head.get('rival_mean_raw_seconds')), (player_mean, rival_mean)):
        if (type(saved) not in (int, float) or not math.isclose(total / 36, saved, rel_tol=0, abs_tol=1e-6)
                or not math.isclose(saved, manifest, rel_tol=0, abs_tol=1e-6)):
            return None
    if any(k in head and (type(head[k]) is not int or head[k] != v) for k, v in counts.items()):
        return None
    return counts


def _cohort_observation(terminal, entry):
    dimensions = ('speed', 'stamina', 'power', 'guts', 'wisdom')
    def measured(value):
        return type(value) in (int, float) and 0 <= value < math.inf

    attributes = terminal.get('display_stats')
    if isinstance(attributes, dict) and all(measured(attributes.get(k)) for k in dimensions):
        attributes = {k: attributes[k] for k in dimensions}
    else:
        attributes = None
    score = terminal.get('cultivation_score_evidence')
    skill = partial = None
    if isinstance(score, dict) and score.get('status') == 'exported' and measured(score.get('known_skill')):
        skill = score['known_skill']
        partial = score.get('score_unknown') is True or terminal.get('score_unknown') is True
    purchases = entry.get('skill_purchases')
    if not isinstance(purchases, dict) or not all(isinstance(k, str) and k.strip() and
            type(v) is int and v > 0 for k, v in purchases.items()):
        purchases = None
    return attributes, skill, partial, purchases


def _preferred_cohort(selected, pairs, total):
    observations = [observation for _, _, observation in selected]
    attrs = [stats for stats, _, _, _ in observations if stats is not None]
    skills = [skill for _, skill, _, _ in observations if skill is not None]
    receipts = [counts for _, _, _, counts in observations if counts is not None]
    purchases = Counter()
    for counts in receipts:
        purchases.update(counts)
    dimensions = ('speed', 'stamina', 'power', 'guts', 'wisdom')
    return dict(selection=dict(scope='fastest_third', selected_count=len(selected), eligible_count=len(pairs)),
                count=sum(obs[0] is not None for _, _, obs in pairs), total=total, selected_attribute_count=len(attrs),
                averages={k: fmean(row[k] for row in attrs) if attrs else None for k in dimensions},
                skill_score=dict(count=sum(obs[1] is not None for _, _, obs in pairs),
                                 mean=fmean(skills) if skills else None,
                                 partial_count=sum(bool(obs[2]) for _, _, obs in pairs),
                                 selected_partial_count=sum(bool(row[2]) for row in observations),
                                 selected_count=len(skills)),
                skill_purchases=dict(observed_count=len(receipts), items=[
                    dict(name=name, count=count) for name, count in
                    sorted(purchases.items(), key=lambda item: (-item[1], item[0]))]))


def preferred_training_score(trained, report):
    """Fastest third of this round's careers, scored from the same race as the reference horse."""
    folder = local_path(trained['report']['path']).parent / 'batch-0001'
    rollout = report['batches'][0]['rollout']
    episodes = rollout['episodes']
    require(rollout.get('directory') == 'batch-0001' and isinstance(episodes, list) and episodes
            and rollout.get('head_to_head') is True and rollout.get('cached') is not True,
            'Training rollout does not contain same-race careers against the reference horse')
    pairs = []
    for index, entry in enumerate(episodes):
        require(entry.get('path') == f'episode-{index:04d}.json.gz' and entry.get('cached') is not True,
                'Training episode path is not the committed batch order')
        player, rival = entry.get('player_mean_raw_seconds'), entry.get('rival_mean_raw_seconds')
        terminal, head = _read_scoring_fields(folder / entry['path'], entry['sha256'])
        terminal_mean = _career_mean(terminal)
        if isinstance(terminal, dict) and terminal.get('status') == 'ok':
            require(terminal_mean is not None,
                    'Finished same-race career lacks a verified no-rival terminal mean')
        if (type(player) in (int, float) and type(rival) in (int, float) and
                math.isfinite(player) and math.isfinite(rival) and player > 0 and rival > 0):
            # The reference horse shares these heats, so this player time is not the
            # no-rival career terminal. Both clocks must exist; they are not required
            # to match. Requiring equality rejected a completed update by about 0.1s.
            require(terminal_mean is not None,
                    'Finished same-race career lacks a verified no-rival terminal mean')
            pairs.append(((float(player), float(rival)), _heat_counts(head, player, rival),
                          _cohort_observation(terminal, entry)))
            continue
        require(terminal_mean is None, 'Finished training career lacks same-race reference times')
    require(pairs, 'Training batch has no verified same-race careers')
    selected_count = (len(pairs) + 2) // 3
    selected = sorted(pairs, key=lambda item: item[0])[:selected_count]
    score = dict(scope='fastest_third', selected_count=selected_count, eligible_count=len(pairs),
                 same_race=True, mean_raw_seconds=sum(pair[0] for pair, _, _ in selected) / selected_count,
                 reference_mean_raw_seconds=sum(pair[1] for pair, _, _ in selected) / selected_count)
    score['train_cohort'] = _preferred_cohort(selected, pairs, len(episodes))
    if all(counts is not None for _, counts, _ in selected):
        score['outcomes'] = {k: sum(counts[k] for _, counts, _ in selected) for k in OUTCOME_KEYS}
    if 'manifest_sha256' in rollout:
        score['manifest_sha256'] = rollout['manifest_sha256']
    return score


def _training_parent_measurement(parent, trained, report, frozen, success, *, continuation=None,
                                 historical=False):
    """Bind rollout scores to the sealed pre-update parent, never the trained child."""
    parent = relocate_artifact({key: parent[key] for key in ('path', 'sha256')}, continuation)
    child = relocate_artifact(trained['checkpoint'], continuation)
    trained_report = relocate_artifact(trained['report'], continuation)
    trained_freeze = relocate_artifact(trained['freeze'], continuation)
    success = relocate_artifact(success, continuation)
    for record in (parent, child):
        if not historical or historical_weight_available(record):
            verify_artifact(record)
    for record in (trained_report, trained_freeze, success):
        verify_artifact(record)
    require(read_json(success['path']) == trained and trained['exit_code'] == 0 and
            read_json(trained_report['path']) == report and read_json(trained_freeze['path']) == frozen,
            'Preferred measurement differs from its sealed trainer receipt')
    require(report['pool_snapshot'] == frozen and
            report['start_weight_sha256'] == report['start_weight_readback_sha256'] ==
            frozen['input_weight_sha256'] == parent['sha256'] and
            report['input_parameter_sha256'] == report['start_parameter_sha256'] ==
            frozen['input_parameter_sha256'] == frozen['start_parameter_sha256'] and
            report['start_checkpoint_sha256'] == frozen['start_checkpoint_sha256'] ==
            report['batches'][0]['parent_weight_sha256'] and
            report['batches'][0]['rollout']['checkpoint_sha256'] == rollout_model_identity(report, frozen) and
            report['checkpoint_sha256'] == child['sha256'],
            'Preferred rollout is not bound to the measured parent parameters')
    measurement = dict(schema=PREFERRED_MEASUREMENT, checkpoint_role='pre_update_parent',
                       measured_checkpoint=parent, trained_checkpoint=child,
                       rollout_checkpoint_sha256=report['start_checkpoint_sha256'],
                       trainer_success=success, trainer_report=trained_report, trainer_freeze=trained_freeze)
    if 'rollout_parameter_sha256' in report:
        measurement['rollout_parameter_sha256'] = report['rollout_parameter_sha256']
    return measurement


def _stored_preferred(record, *, continuation=None):
    if not isinstance(record, dict) or not isinstance(record.get('evaluation'), dict):
        return None
    try:
        verify_artifact(record['evaluation'])
        row = read_json(record['evaluation']['path'])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if row.get('score_source') != SCORE_SOURCE:
        return None
    measurement = row.get('measurement')
    # Old preferred evaluations attributed parent rollouts to the child. Keep
    # those historical files intact, but never reuse them as measured contenders.
    if (row.get('score_contract') != PREFERRED_MEASUREMENT or not isinstance(measurement, dict)
            or measurement.get('schema') != PREFERRED_MEASUREMENT):
        return None
    identity = {key: record[key] for key in ('path', 'sha256')}
    relocated_measurement = _relocate_measurement(measurement, continuation)
    require(relocate_path(row.get('checkpoint'), continuation) == identity['path'] and
            row.get('checkpoint_sha256') == identity['sha256'] and
            relocated_measurement.get('measured_checkpoint') == identity and
            row.get('score_subject') == 'rollout_parent' and
            row.get('summary', {}).get('measurement') == measurement,
            'Stored preferred evaluation is attached to a different measured checkpoint')
    success = relocated_measurement['trainer_success']
    verify_artifact(success)
    trained = read_json(success['path'])
    expected = _training_parent_measurement(
        record, trained,
        read_json(relocate_path(trained['report']['path'], continuation)),
        read_json(relocate_path(trained['freeze']['path'], continuation)),
        success, continuation=continuation, historical=True)
    require(relocated_measurement == expected, 'Stored preferred provenance differs from its sealed parent measurement')
    preferred = row.get('summary', {}).get('train_preferred', {})
    mean = preferred.get('mean_raw_seconds') if isinstance(preferred, dict) else None
    if type(mean) not in (int, float) or not math.isfinite(mean) or mean <= 0:
        return None
    return row, float(mean)


def score_from_training_preferred(root, state, trained, report, frozen, times, *, resident_score=None):
    """Score the fastest third of this round's training careers. No holdout careers are run."""
    del times
    config, pending = state['config'], state['pending']
    continuation = state.get('continuation')
    measurement = _training_parent_measurement(pending['parent'], trained, report, frozen, pending['trained'])
    if resident_score is not None and resident_score.get('manifest_sha256'):
        require(resident_score['manifest_sha256'] == report['batches'][0]['rollout']['manifest_sha256'],
                'Resident score does not match the sealed rollout manifest')
        preferred = resident_score
    else:
        preferred = preferred_training_score(trained, report)
    preferred = dict(preferred)
    cohort = preferred.pop('train_cohort', None)
    checkpoint = measurement['measured_checkpoint']
    reference = preferred['reference_mean_raw_seconds']
    gap = preferred['mean_raw_seconds'] - reference
    print(f'Round {pending["round"]}: no separate exam; preferred '
          f'{preferred["selected_count"]}/{preferred["eligible_count"]} training careers '
          f'average {preferred["mean_raw_seconds"]:.6f}s against reference {reference:.6f}s; '
          f'measured parent {checkpoint["sha256"][:12]}, child remains unmeasured', flush=True)
    head_to_head = dict(schema='jc-auto-head-to-head-summary/v1', status='ok',
                        source='training_preferred_same_race',
                        score_contract=PREFERRED_MEASUREMENT, score_subject='rollout_parent',
                        measured_checkpoint_sha256=checkpoint['sha256'],
                        trained_checkpoint_sha256=trained['checkpoint']['sha256'],
                        player_mean_raw_seconds=preferred['mean_raw_seconds'],
                        rival_mean_raw_seconds=reference, mean_gap_seconds=gap,
                        scored_careers=preferred['selected_count'], finished=preferred['eligible_count'],
                        episodes=preferred['eligible_count'], sample_count=36 * preferred['selected_count'])
    if 'outcomes' in preferred:
        head_to_head.update(preferred['outcomes'])
    evaluation = dict(schema='jc-auto-checkpoint-evaluation/v1', score_source=SCORE_SOURCE,
                      score_contract=PREFERRED_MEASUREMENT, score_subject='rollout_parent',
                      checkpoint=checkpoint['path'], checkpoint_sha256=checkpoint['sha256'],
                      measurement=measurement,
                      opponents_sha256=None, collection=None, episodes=[], groups={}, head_to_head=head_to_head,
                      summary=dict(episodes=preferred['eligible_count'], finished=preferred['eligible_count'],
                                   mean_raw_seconds=preferred['mean_raw_seconds'],
                                   reference_mean_raw_seconds=reference,
                                   complete_panel=False, train_preferred=preferred, measurement=measurement,
                                   score_contract=PREFERRED_MEASUREMENT, score_subject='rollout_parent'))
    output = new_attempt(root, f'round-{pending["round"]:06d}-evaluate')
    written = output / f'evaluation-{checkpoint["sha256"]}.json'
    atomic_json(written, evaluation)
    measured_model = dict(checkpoint, evaluation=artifact(written))
    current_model = dict(trained['checkpoint'], evaluation=None, measurement_status='unmeasured')
    previous = _stored_preferred(state.get('previous'), continuation=continuation)
    incumbent = _stored_preferred(state.get('best'), continuation=continuation)
    # The old exam score is a different measurement and must not win or lose this comparison.
    best_model = state['best'] if incumbent is not None and incumbent[1] <= preferred['mean_raw_seconds'] else measured_model
    best_eval = incumbent[0] if best_model is not measured_model else evaluation
    previous_eval = previous[0] if previous is not None else None
    baseline = _stored_preferred(state.get('baseline'), continuation=continuation)
    result = dict(schema='jc-auto-training-round/v1', round=pending['round'],
                  objective=config.get('race_objective'), score_source=SCORE_SOURCE,
                  score_contract=PREFERRED_MEASUREMENT, score_subject='rollout_parent',
                  baseline=baseline[0] if baseline is not None else None,
                  best=best_eval, current=None, previous=evaluation, prior_measurement=previous_eval,
                  training=dict(wall_seconds=trained['timing']['wall_seconds']),
                  comparisons={}, train_preferred=preferred,
                  measurement=measurement, measured_checkpoint=checkpoint, current_checkpoint=trained['checkpoint'],
                  reference_profile=config.get('reference_profile'))
    if cohort is not None:
        result['train_cohort'] = cohort
    models = dict(baseline=state.get('baseline'), previous=measured_model,
                  best=best_model, current=current_model)
    return output, result, models, state.get('panel')


def evaluate_phase(root, state, trained, report, frozen, times):
    config, pending = state['config'], state['pending']
    # Evaluation can restart on the same trainer attempt with earlier events.
    emit_coordinator_log(root, pending, 'ROOM_TIMING_RESET_V1 evaluation')
    output = new_attempt(root, f'round-{pending["round"]:06d}-evaluate')
    report_api = importlib.import_module(REPORT_MODULE)
    profile = config['reference_profile']
    verify_artifact(profile)
    evaluation_freeze = dict(frozen, reference_profile=profile)
    panel = report_api.build_state_panel(frozen, state)
    require(panel['race_seeds'] == list(RACE_SEEDS) and panel['gates_sha256'] == GATE_SHA and
            {(job['seed'], job['group'], job['policy_seed']) for job in panel['jobs']} == {
                (seed, group, seed * 1009 + 256001) for seed in config['holdout_seeds'] for group in ('FIXED', 'OPEN')}
            and len(panel['jobs']) == 2 * len(config['holdout_seeds']), 'Holdout panel differs from its frozen seeds')
    old_panel = state.get('panel')
    if old_panel is not None:
        require(all(panel[key] == old_panel[key] for key in ('jobs', 'race_seeds', 'gates_sha256', 'policy_mode',
                                                            'action_selection')), 'Frozen holdout jobs or race panel changed')
    # Keep the committed panel identity for the same jobs and release. Its freeze digest is provenance.
    if old_panel is not None and all(panel.get(k) == v for k, v in old_panel.items() if k != 'freeze_sha256'):
        panel = dict(panel, freeze_sha256=old_panel['freeze_sha256'])
    rotated = pending['release']['descriptor_sha256'] != state['release']['descriptor_sha256']
    transition = config.get(PERFORMANCE_TRANSITION)
    objective = config.get('race_objective')
    best_transition = config.get(BEST_OF_THREE_TRANSITION)
    initial_trial = objective == BEST_OF_THREE_OBJECTIVE and trial_initial_references(state)
    if objective == BEST_OF_THREE_OBJECTIVE:
        require(not rotated and pending['release'] == state['release'] and transition is None,
                'Best-of-three references cannot be reused across a release rotation')
        points = best_of_three_references(state, report_api)
        expected_panel = (dict(old_panel, freeze_sha256=best_transition['new_freeze_sha256'])
                          if best_transition else old_panel)
        if best_transition and panel == old_panel:
            panel = expected_panel
        require(initial_trial or panel == expected_panel,
                'Best-of-three evaluation panel changed outside the pinned source transition')
    elif transition is not None:
        if panel == old_panel:
            panel = dict(panel, freeze_sha256=transition['new_freeze_sha256'])
        require(transition['schema'] == PERFORMANCE_TRANSITION_SCHEMA and old_panel is not None and
                transition['prior_round'] == state['rounds_completed'] == pending['round'] - 1 and
                transition['prior_current'] == state['current'] == pending['parent'] and
                transition['prior_report'] == state['report'] and
                transition['next_seed'] == state['next_seed'] == pending['seed_start'] and
                transition['release'] == state['release'] == pending['release'] and
                transition['old_panel_sha256'] == report_api._digest(old_panel) and
                transition['old_freeze_sha256'] == old_panel['freeze_sha256'] and
                panel == dict(old_panel, freeze_sha256=transition['new_freeze_sha256']),
                'Evaluation panel differs from the pinned performance transition')
    else:
        require(old_panel is None or rotated or old_panel == panel, 'Unexplained evaluation panel drift')
    refresh_references = rotated or transition is not None
    panel_sha = report_api._digest(panel)
    records = (state['baseline'], state['current'], state['best'], trained['checkpoint'])
    names = ('baseline', 'previous', 'prior-best', 'current')
    if objective is None:
        points = {}
    cache = {row['checkpoint_sha256']: row for row in points.values()}
    with hook_environment(work_environment(root, pending['release'], config)):
        for name, record in zip(names, records, strict=True):
            if record is None or name in points:
                continue
            checksum = record['sha256']
            result = cache.get(checksum)
            if result is None:
                saved = record.get('evaluation')
                if saved is not None and not refresh_references:
                    verify_artifact(saved)
                    saved_result = read_json(saved['path'])
                    if (saved_result.get('head_to_head_profile_sha256') == profile['sha256'] and
                            saved_result.get('panel_sha256') == panel_sha and saved_result.get('head_to_head')):
                        result = saved_result
                if result is None:
                    require(objective is None or name == 'current' or (initial_trial and name == 'baseline'),
                            'Best-of-three historical reference replay is disabled')
                    verify_artifact(record)
                    print(f'Round {pending["round"]}: CPU holdout {name} ({len(panel["jobs"])} careers)', flush=True)
                    with timed(times, f'holdout_{name}'):
                        result = report_api.evaluate_checkpoint(record['path'], panel, evaluation_freeze, output / name,
                                                                workers=config['workers'], expected_sha256=checksum,
                                                                head_to_head=True)
                    emit_coordinator_timing(root, pending, f'holdout_{name}', times[-1]['wall_seconds'])
                    result['head_to_head_profile_sha256'] = profile['sha256']
                require(result['checkpoint_sha256'] == checksum, 'Holdout evaluated the wrong checkpoint')
                check_head_to_head(result, panel, panel_sha, profile)
                cache[checksum] = result
            if objective == BEST_OF_THREE_OBJECTIVE:
                result = report_api.with_best_of_three_metrics(result)
                cache[checksum] = result
            points[name] = result
    # An old best can become incomplete or slower when its panel is refreshed.
    # Keep incumbent ties and consider every distinct re-evaluated reference.
    best_reference = points.get('prior-best')
    if best_transition is not None:
        eligible = [row for row in (best_reference, points['previous'], points['baseline'])
                    if row['summary']['best_of_three']['eligible']]
        best_reference = min(eligible, key=lambda row: row['summary']['expected_best_of_three_raw_seconds'], default=None)
    elif refresh_references:
        eligible = [row for row in (best_reference, points['baseline'], points['previous'])
                    if row is not None and row['summary']['finished'] == row['summary']['episodes'] > 0]
        best_reference = min(eligible, key=lambda row: row['summary']['mean_raw_seconds'], default=None)
    result = report_api.round_report(points['baseline'], points['current'], points['previous'], best_reference,
                                     round_number=pending['round'], training_wall_seconds=trained['timing']['wall_seconds'],
                                     updates=report['batches'], **({'objective': objective} if objective else {}))
    require(objective is None or result['objective'] == objective, 'Round report used a different race objective')
    result['reference_profile'] = profile
    result['release_transition'] = dict(reevaluated=rotated, from_sha256=state['release']['descriptor_sha256'],
                                        to_sha256=pending['release']['descriptor_sha256'])
    if transition is not None:
        result[PERFORMANCE_TRANSITION] = dict(transition, new_panel_sha256=panel_sha, reevaluated=True)
    if best_transition is not None:
        result[BEST_OF_THREE_TRANSITION] = dict(best_transition, new_panel_sha256=panel_sha, reevaluated=False)
    models = {record['sha256']: record for record in records if record is not None}
    selected = {}
    evaluations = {}
    for role in ('baseline', 'current', 'previous', 'best'):
        row = result[role]
        if row is None:
            selected[role] = None
            continue
        checksum = row['checkpoint_sha256']
        if checksum not in evaluations:
            path = output / f'evaluation-{checksum}.json'
            atomic_json(path, row)
            evaluations[checksum] = artifact(path)
        selected[role] = dict(models[checksum], evaluation=evaluations[checksum])
    return output, result, selected, panel


def show_round(result, path):
    def value(number, precision=2):
        return f'{number:.{precision}f}' if isinstance(number, (int, float)) else 'NA'

    training = result['training']
    print(f'Round {result["round"]}  train wall {value(training["wall_seconds"])}s  '
          f'collect {value(training.get("collect_seconds"))}s  PPO {value(training.get("ppo_seconds"))}s  '
          f'orchestrator wall {value(result["orchestrator_wall_seconds"])}s', flush=True)
    for role in ('baseline', 'best', 'current', 'previous'):
        evaluation = result[role]
        summary = evaluation['summary'] if evaluation else {}
        score = value(summary.get('mean_cultivation_score'))
        subtotal = summary.get('mean_known_cultivation_subtotal')
        if score == 'NA' and subtotal is not None:
            score = f'{value(subtotal)} known subtotal'
        seconds = summary.get('mean_raw_seconds')
        raw = f'{value(seconds, 3)}s' if seconds is not None else 'NA'
        finished = f'{summary["finished"]}/{summary["episodes"]}' if summary else 'NA'
        print(f'  {role:8}  JC {raw:>8}  score {score}  finished {finished}  '
              f'{evaluation["checkpoint_sha256"][:12] if evaluation else "-"}', flush=True)
    identity = result['reference_profile']['identity']
    print(f'  Head-to-head  {identity["character"]}「{identity["costume"]}」{identity["rank"]} {identity["score"]}',
          flush=True)
    for role in ('baseline', 'best', 'current', 'previous'):
        evaluation = result[role]
        if evaluation is None:
            continue
        summary = evaluation.get('head_to_head') if isinstance(evaluation, dict) else None
        if not summary:
            continue
        counts = f'{summary["finished"]}/{summary["episodes"]} careers, {summary["sample_count"]} heats'
        if summary['status'] == 'no_finishes':
            print(f'  {role:8}  no finishes  {counts}', flush=True)
            continue
        print(f'  {role:8}  trained {summary["player_mean_raw_seconds"]:.6f}s  '
              f'reference {summary["rival_mean_raw_seconds"]:.6f}s  gap {summary["mean_gap_seconds"]:+.6f}s  '
              f'W/L/T {summary.get("wins", "NA")}/{summary.get("losses", "NA")}/{summary.get("ties", "NA")}  {counts}', flush=True)
    stages = ', '.join(f'{row["group"]} {value(row["wall_seconds"])}s' for row in result['group_time'])
    print(f'  {stages}\n  {path}', flush=True)


def validate_pending(root, state, admission):
    pending = state['pending']
    _pending_trainer_success(pending)
    require(pending['round'] == state['rounds_completed'] + 1 and pending['parent'] == training_parent(state) and
            pending['seed_start'] == state['next_seed'] and
            pending['seed_end'] == pending['seed_start'] + state['config']['episodes_per_batch'] and
            pending['seed_end'] <= state['config']['train_seed_end'], 'Pending round parent or seed range differs')
    pinned_admission = pending['release'].get('evidence') if pending['release'] != state['release'] else None
    require(admission is None or admission == pinned_admission or admission == state['release'].get('evidence'),
            'Cannot substitute a release during pending round recovery')
    require(maybe_release(state, pinned_admission) == pending['release'], 'Pending release differs')
    if pending.get('attempt') is not None:
        attempt = local_path(pending['attempt'])
        require(attempt.parent == local_path(root / 'work') and attempt.is_dir(), 'Pending attempt is outside work root')


def training_parent(state):
    transition = state.get('compact_transition')
    if transition is None:
        return state['current']
    verify_artifact(transition)
    receipt = read_json(transition['path'])
    require(receipt['schema'] == COMPACT_TRANSITION_SCHEMA and
            receipt['after_round'] == state['rounds_completed'] and receipt['next_seed'] == state['next_seed'] and
            receipt['source_checkpoint'] == {key: state['current'][key] for key in ('path', 'sha256')} and
            receipt['source_round_report'] == state['report'],
            'Room256 compact checkpoint migration differs from the committed round')
    return dict(receipt['checkpoint'], evaluation=None, measurement_status='unmeasured')


def valid_spool_owner(owner):
    return (re.fullmatch(r'[a-z0-9][a-z0-9_.-]{0,95}', owner, re.IGNORECASE | re.ASCII)
            and not owner.endswith('.') and not re.match(r'^(qa|canary|test)([._-]|$)', owner, re.IGNORECASE))


def owned_report_json(work, record):
    path = local_path(record['path'])
    require(work in path.parents, 'Owned spill evidence is outside this run')
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Owned spill evidence is not an ordinary file')
    with path.open('rb') as stream:
        raw = stream.read(32 * 1024**2 + 1)
    require(len(raw) <= 32 * 1024**2 and hashlib.sha256(raw).hexdigest() == record['sha256'],
            'Owned spill evidence SHA-256 differs')
    return json.loads(raw)


def owned_round_records(root, state, owner):
    """Use pinned committed reports and their pinned producer receipts, never a spool scan."""
    work = local_path(root / 'work')
    reports = list(state.get('owned_spill_reports', ()))
    if state['report'] and state['report'] not in reports:
        reports.append(state['report'])
    manifest, terminal, rejected = [], [], []
    for record in reports:
        try:
            report = owned_report_json(work, record)
            if 'owned_spills' not in report:
                continue
            number = report['round']
            require(type(number) is int and 1 <= number <= state['rounds_completed'],
                    'Owned spill round is not committed')
            success = owned_report_json(work, report['trainer_success'])
            require(success['exit_code'] == 0, 'Spill producer did not complete')
            producer = owned_report_json(work, success['report'])
            rows = report['owned_spills']
            require(producer['owned_spills'] == rows and isinstance(rows, list) and 0 < len(rows) <= 256,
                    'Committed spill records differ from the finalized producer records')
            require(all(isinstance(row, dict) and row.get('spool') in ('c', 'e')
                        and row.get('owner_id') == owner and type(row.get('round_id')) is int
                        and row['round_id'] == number for row in rows),
                    'Owned spill records differ from the committed owner or round')
            terminal.append((owner, number))
            manifest.extend(rows)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
            rejected.append(dict(status='blocked', reason=str(error), origin='producer_report'))
    return manifest, terminal, rejected


def archive_source_key(row):
    try:
        return (row['spool'].casefold(), row['owner_id'].casefold(), str(row['round_id']).casefold(),
                PureWindowsPath(row['relative_path']))
    except (AttributeError, KeyError, TypeError):
        return None


def archive_boundary(root, state, *, dry_run=False):
    config = state['config']
    registry = config.get('storage_registry')
    owner = config.get('owned_archive_owner')
    summary = dict(status='enabled_no_eligible_artifacts' if owner else 'no_registered_artifacts',
                   enabled=bool(owner), archive_root=config.get('archive_root'), counts={},
                   reclaimed_bytes_by_drive={}, entries=[])
    if state['pending'] is not None:
        return dict(summary, status='deferred_pending_round')
    if not owner and registry is None:
        return summary
    if owner:
        require(owner == root.name and valid_spool_owner(owner), 'Owned archive owner differs from the work root')
    storage = importlib.import_module(STORAGE_MODULE)
    protected = [root, REPO, config['runtime'], state['release']['descriptor_path']]
    protected.extend(state[role]['path'] for role in ('baseline', 'best', 'current', 'previous') if state[role])
    if (migration := _read_migration_receipt(state)) is not None:
        receipt = Path(state['migration']['path'])
        protected.extend((receipt, receipt.parent, migration['parent']['path']))
        if migration.get('trainer_receipt') is not None:
            protected.append(migration['trainer_receipt']['path'])
    for record in (config.get('reference_profile'), config.get('skill_inputs_pin'), state.get('report'),
                   state['release'].get('evidence')):
        if record:
            protected.append(record['path'])
    fixed, fixed_terminal = [], []
    if registry is not None:
        registry_file = registry['artifact']
        verify_artifact(registry_file)
        original = read_json(registry_file['path'])
        verify_artifact(registry_file)
        require(all(registry[key] == original[key] for key in ('manifest', 'terminal_rounds')),
                'Fixed archive authorization differs from the pinned registry')
        protected.append(registry_file['path'])
        fixed = original['manifest']
        fixed_terminal = [tuple(item) for item in original['terminal_rounds']]
    dynamic, dynamic_terminal, rejected = owned_round_records(root, state, owner) if owner else ([], [], [])
    # A canonical legacy path stays in its original authorization domain even
    # when storage rejects its records.
    fixed_sources = {key for row in fixed if (key := archive_source_key(row)) is not None}
    separate = []
    for row in dynamic:
        if archive_source_key(row) in fixed_sources:
            rejected.append(dict(status='blocked', origin='producer_report', reason='Source overlaps fixed registry',
                                 **{field: row[field] for field in ('spool', 'owner_id', 'round_id', 'relative_path')}))
        else:
            separate.append(row)
    for manifest, terminals in ((fixed, fixed_terminal), (separate, dynamic_terminal)):
        if not manifest:
            continue
        result = storage.auto_archive_owned(storage.DEFAULT_SOURCE_ROOTS, config['archive_root'], manifest,
                                            terminal_rounds=terminals, protected_paths=protected,
                                            **({'dry_run': True} if dry_run else {}))
        summary['status'] = 'checked'
        summary['entries'].extend(result['entries'])
        for field in ('counts', 'reclaimed_bytes_by_drive'):
            for key, value in result[field].items():
                summary[field][key] = summary[field].get(key, 0) + value
        for key in ('filesystem', 'access'):
            if result.get(key):
                summary[key] = result[key]
    if rejected:
        summary['entries'].extend(rejected)
        summary['counts']['blocked'] = summary['counts'].get('blocked', 0) + len(rejected)
        summary['status'] = 'checked'
    return summary


def check_disk_space(root, config):
    """Measure free space without requiring Windows C:/D:/E: drives on Linux."""
    if IS_WINDOWS:
        targets = [('D', root)]
        reserves = {'D': config['min_free_bytes']}
        if config.get('min_c_free_bytes', 0) > 0 or Path('C:/').exists():
            targets.append(('C', 'C:/'))
            reserves['C'] = config.get('min_c_free_bytes', 0)
        if config.get('min_e_free_bytes', 0) > 0 or Path('E:/').exists():
            targets.append(('E', 'E:/'))
            reserves['E'] = config.get('min_e_free_bytes', 0)
        disks = {label: shutil.disk_usage(path).free for label, path in targets}
        return disks, reserves
    disks = {'work': shutil.disk_usage(root).free}
    reserves = {'work': config['min_free_bytes']}
    if configured_checkpoint_root(config):
        disks['checkpoint'] = shutil.disk_usage(checkpoint_base(configured_checkpoint_root(config))).free
    return disks, reserves


def resident_has_space(disks, reserves, checkpoint_reserve):
    return disks['work'] >= reserves['work'] and disks.get('checkpoint', disks['work']) >= checkpoint_reserve


def preflight_work_root(root, state, *, check_native_exec=True, check_device=True):
    """Read-only verification of source pins, Linux release, provenance, Adam state, and device."""
    config = state['config']
    validate_plan(config)
    continuation = verify_continuation(root, state)
    verify_freeze(config)
    assets = release_assets(state['release'])
    verify_committed_artifacts(state)
    parent = training_parent(state)
    verify_artifact(parent)
    npz_info = inspect_room_npz(parent['path'])
    disks, reserves = check_disk_space(root, config)
    disk_ok = all(disks[label] >= reserve for label, reserve in reserves.items())
    require(disk_ok, f'Insufficient free disk space: {disks} < {reserves}')
    require(state['next_seed'] + config['episodes_per_batch'] <= config['train_seed_end'],
            'Reserved training seed range is exhausted')
    profile = config.get('reference_profile')
    if profile is not None:
        from practice_room.advisor import jc_auto_reference
        jc_auto_reference._archived_player(local_path(profile['path']), profile['sha256'])
    env = work_environment(root, state['release'], config)
    native_catalog = None
    if check_native_exec:
        from practice_room.japan_cup import jc_training_release
        binding = jc_training_release.prepare(env)
        require(binding is not None and binding['descriptor_sha256'] == assets.descriptor_sha256 and
                binding['native_sha256'] == assets.exe_sha256 and binding['no_rival'] is True,
                'Native training release preflight binding failed')
        native_catalog = dict(release_id=assets.release_id, engine_revision=assets.engine_revision,
                              native_sha256=assets.exe_sha256,
                              native_catalog_sha256=binding['native_catalog_sha256'],
                              partial_count=len(binding['catalog_partial_ids']))
    device_summary = dict(requested=config['update_device'], checked=False)
    if check_device and config['update_device'] != 'numpy':
        from practice_room.advisor import jc_ppo_torch as backend
        dev = backend.resolve_device(config['update_device'])
        info = backend.device_info(dev)
        device_backend = config['update_device'].split(':')[0]
        if device_backend in {'cuda', 'dml'}:
            require(info.get('backend') == device_backend and info.get('cpu_fallback') is False,
                    f'Update device {config["update_device"]} fell back or differs: {info}')
        device_summary = dict(info, requested=config['update_device'], checked=True)
    rollout_probe = None
    if check_device and uses_gpu_rollout(config):
        from practice_room.advisor import jc_rollout_inference
        rollout_probe = jc_rollout_inference.resolve_config(env, update_device=config['update_device']).info()
        require(rollout_probe['backend'] == 'cuda' and not rollout_probe['cpu_fallback'],
                'CUDA rollout device verification failed')
    return dict(
        status='ok',
        rollout_probe=rollout_probe,
        schema='jc-room-auto-preflight/v1',
        platform=sys.platform,
        root=str(local_path(root)),
        repo=str(REPO),
        rounds_completed=state['rounds_completed'],
        next_seed=state['next_seed'],
        state_status=state['status'],
        pause_requested=(root / 'PAUSE').exists(),
        stop_requested=(root / 'STOP').exists(),
        runtime=config['runtime'],
        runtime_sha256=config['runtime_sha256'],
        source_sha256=hashlib.sha256(json_bytes(config['sources'])).hexdigest(),
        source_count=len(config['sources']),
        gpu_rollout_enabled=uses_gpu_rollout(config),
        gpu_rollout_env=env.get(GPU_ROLLOUT_ENV),
        reference_profile_env=env.get(REFERENCE_PROFILE_ENV),
        current_checkpoint=parent,
        adam_state=dict(present=npz_info['adam_present'], member_count=npz_info['adam_member_count'],
                        iteration=npz_info['adam_iteration']),
        continuation_verified=continuation is not None,
        origin_state_sha256=(continuation['origin_state']['sha256'] if continuation else None),
        native_release=native_catalog or dict(release_id=assets.release_id,
                                              engine_revision=assets.engine_revision,
                                              native_sha256=assets.exe_sha256),
        update_device=device_summary,
        disk_free_bytes=disks,
        disk_reserve_bytes=reserves,
        committed_artifacts_verified=True,
    )


def resident_history(state):
    record = state.get('report')
    if record is None:
        return []
    verify_artifact(record)
    return read_json(record['path']).get('resident_curve', [])


def resident_point(number, seed, batch, preferred, wall_seconds):
    phase = batch['phase_timing']
    point = dict(round=number, seed=seed, source='training_match',
                 trained_seconds=preferred['mean_raw_seconds'],
                 reference_seconds=preferred['reference_mean_raw_seconds'],
                 selected_count=preferred['selected_count'], eligible_count=preferred['eligible_count'],
                 train_wall_seconds=wall_seconds, rollout_seconds=phase['collection_seconds'],
                 ppo_seconds=phase['ppo_seconds'], adam_iteration=batch['adam_persistence']['output_iteration'],
                 parameter_sha256=batch['checkpoint_parameter_sha256'])
    for key in ('outcomes', 'manifest_sha256'):
        if key in preferred:
            point[key] = preferred[key]
    return point


def save_resident_selection(root, state, batch, point):
    """Publish the completed batch's choice records independently of serializing its weights."""
    rollout = batch.report['batches'][0]['rollout']
    directory = local_path(batch.output / 'batch-0001')
    manifest = directory / 'manifest.json'
    pin(manifest, rollout['manifest_sha256'])
    require(rollout == dict(read_json(manifest), manifest_sha256=rollout['manifest_sha256']) and
            point['manifest_sha256'] == rollout['manifest_sha256'] and
            len(rollout['episodes']) == state['config']['episodes_per_batch'],
            'Selection manifest differs from the completed batch')
    members = {'manifest.json': rollout['manifest_sha256']}
    for i, row in enumerate(rollout['episodes']):
        name = f'episode-{i:04d}.json.gz'
        require(row['path'] == name and row['job']['seed'] == point['seed'] + i,
                'Selection episode path or seed differs')
        members[name] = row['sha256']
    receipt = dict(schema='room-resident-selection/v1', round=point['round'], seed=point['seed'],
                   base_round=state['rounds_completed'], base_report_sha256=state['report']['sha256'],
                   parent_parameter_sha256=rollout['checkpoint_sha256'], point=point, files=members)
    identity = hashlib.sha256(json_bytes(receipt)).hexdigest()
    ledger = local_path(root / '.sparse-retention' / 'selections')
    ledger.mkdir(parents=True, exist_ok=True)
    destination = local_path(ledger / f'r{point["round"]:06d}-{identity}')
    if not destination.exists():
        staging_parent = root / 'temp'
        if staging_parent.stat().st_dev != ledger.stat().st_dev:
            staging_parent = ledger
        with tempfile.TemporaryDirectory(dir=staging_parent, prefix='.selection-') as temporary:
            stage = Path(temporary) / 'record'
            stage.mkdir()
            for name, digest in members.items():
                src = local_path(directory / name)
                target = stage / name
                try:
                    os.link(src, target)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOSYS, errno.EOPNOTSUPP,
                                         errno.EMLINK, errno.ENOTSUP} and getattr(exc, 'winerror', None) not in {1, 50, 1314}:
                        raise
                    with src.open('rb') as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                        output.flush()
                        os.fsync(output.fileno())
                pin(target, digest)
            atomic_json(stage / 'selection.json', receipt)
            _fsync_directory(stage)
            stage.rename(destination)
            _fsync_directory(ledger)
    else:
        for name, digest in members.items():
            pin(destination / name, digest)
    pin(destination / 'selection.json', identity)
    return dict(path=str(destination / 'selection.json'), sha256=identity)


def commit_resident_round(root, state, batch, number, seed, timing, disks, points, status, selections=None,
                          *, _async_checkpoint=None):
    config = state['config']
    attempt = new_attempt(root, f'round-{number:06d}-train')
    destination = attempt / 'train'
    checkpoint_dir = new_checkpoint_directory(config, f'resident-round-{number:06d}-{seed}-{os.getpid()}-{time.time_ns()}')
    batch.output.rename(destination)
    batch.output = destination
    batch.checkpoint_output = checkpoint_dir or destination
    seal_started = time.perf_counter()
    seal_options = {'_async_checkpoint': _async_checkpoint} if _async_checkpoint is not None else {}
    parent_path, parent_sha = batch.seal(**seal_options)
    timing = dict(timing, finished_utc=utc(),
                  wall_seconds=timing['wall_seconds'] + time.perf_counter() - seal_started)
    pending = dict(round=number, parent=dict(path=str(parent_path), sha256=parent_sha),
                   release=state['release'], seed_start=seed, seed_end=seed + config['episodes_per_batch'])
    if checkpoint_dir is not None:
        pending['checkpoint_dir'] = str(checkpoint_dir)
    verified, trainer_report, frozen = verify_training(config, pending, destination)
    child_sha = verified['checkpoint']['sha256']
    update = trainer_report['batches'][0]
    child_param_sha = batch.rl_state['source_parameter_sha256']
    iteration = batch.adam['adam_iteration'].item()
    committed = validate_rl_state(
        read_json(destination / 'rl_state.json'), expected_round_id=number, expected_file_sha256=child_sha,
        expected_parameter_sha256=child_param_sha, expected_adam_iteration=iteration,
        expected_objective_version=config.get('race_objective', OBJECTIVE))
    transient = dict(committed, source_checkpoint_file_sha256=None)
    transient['state_sha256'] = rl_state_digest(transient)
    require(transient == batch.rl_state and trainer_report['training_round_id'] == number
            and update['adam_persistence']['output_iteration'] == iteration,
            'Sealed resident state differs from the completed update')
    binding = dict(checkpoint_sha256=child_sha, checkpoint_parameter_sha256=child_param_sha,
                   rl_state=committed, rl_state_sha256=committed['state_sha256'], source_adam_iteration=iteration)
    require(all(all(record.get(key) == value for key, value in binding.items())
                for record in (trainer_report, frozen, update)), 'Sealed resident receipts disagree')
    receipt = dict(verified, **binding, exit_code=0, timing=timing, training_round_id=number)
    success = attempt / 'trainer-success.json'
    atomic_json_fsync(success, receipt)
    pending['trained'] = artifact(success)
    acl_tree(attempt)
    output, result, models, panel = score_from_training_preferred(
        root, dict(state, pending=pending), receipt, trainer_report, frozen, [timing], resident_score=batch.preferred)
    result.update(**binding, training_round_id=number, resident_curve=points, group_time=[timing],
                  group_time_overlaps=False, resumed=False,
                  optimizer=trainer_report['optimizer'], update_device=trainer_report['update_device'],
                  train_seed_range=dict(start=seed, end_exclusive=pending['seed_end']),
                  holdout_opening_seeds=config['holdout_seeds'], trainer_success=pending['trained'],
                  release=pending['release'], skill_maintenance=dict(status='skipped_for_diagnostics', switch_allowed=False),
                  disk_free_bytes=disks, storage=state['storage'],
                  orchestrator_wall_seconds=timing['wall_seconds'],
                  orchestrator_wall_scope='resident round through checkpoint')
    report = output / 'round-report.json'
    if 'rl_state_migration' in trainer_report:
        result['rl_state_migration'] = trainer_report['rl_state_migration']
    atomic_json_fsync(report, result)
    # Persist new attempt directory entries before the state pointer can reach them.
    _sync_checkpoint_dir(attempt.parent)
    verify_freeze(config)
    state = dict(state, **models, status=boundary_mode(root, state) or status, panel=panel,
                 pending=None, report=artifact(report), rounds_completed=number, next_seed=pending['seed_end'],
                 head_to_head=result['previous']['head_to_head'], rl_state=committed, resident_curve=list(points),
                 source_adam_iteration=iteration)
    if selections:
        state['resident_selections'] = {**state.get('resident_selections', {}), **selections}
    state.pop('migration', None)
    commit_checkpoint_state(root, state, verified['checkpoint'])
    show_round(result, report)
    return state


def run_resident_rounds(root, state, limit, minutes, *, init_rl_state=False):
    import finetune_jc_ppo256 as fine

    with ExitStack() as resources:
        if jc_opt_profiles.PRESET_ENV in os.environ:
            import torch

            args = SimpleNamespace(update_device=state.get('config', {}).get('update_device', ''))
            profile = (fine._apply_trainer_opt_profile(args) if torch.cuda.is_available()
                       else jc_opt_profiles.resolve_opt_profile())
            resources.enter_context(jc_opt_profiles.scoped_opt_environment(profile.env))
        config = fine.resolve_async_checkpoint_config()
        options = {}
        if init_rl_state:
            options['init_rl_state'] = True
        if fine.persistent_workers_enabled():
            options['persistent_pool'] = resources.enter_context(fine.PersistentRolloutPool())
        if config.enabled:
            options['_async_checkpoint'] = resources.enter_context(fine.AsyncCheckpointWriter(config.max_bytes))
        return _run_resident_rounds(root, state, limit, minutes, **options)


def _run_resident_rounds(root, state, limit, minutes, *, persistent_pool=None, _async_checkpoint=None,
                         init_rl_state=False):
    trainer_options = {'persistent_pool': persistent_pool} if persistent_pool is not None else {}
    seal_options = {'_async_checkpoint': _async_checkpoint} if _async_checkpoint is not None else {}
    config = state['config']
    validate_plan(config)
    parent_round = state.get('rounds_completed')
    require(type(parent_round) is int and parent_round > 0, 'Invalid resident parent round_id')
    require(IS_LINUX and uses_gpu_rollout(config) and uses_training_preferred(config)
            and config['skip_luna']
            and not state.get('compact_transition') and PERFORMANCE_TRANSITION not in config
            and BEST_OF_THREE_TRANSITION not in config
            and os.path.samefile(sys.executable, runtime_binary(config['runtime'])),
            'Resident mode requires an existing Linux Room run with CUDA, same-race scoring and no maintenance')
    verify_continuation(root, state)
    completed = 0
    if state['pending'] is not None:
        old_round = state['rounds_completed']
        state = run_rounds(root, state, 1)
        if state['rounds_completed'] == old_round or state['status'] != 'ready':
            return state
        completed = 1
    history = resident_history(state)
    progress = root / 'resident-progress.json'
    environment = work_environment(root, state['release'], config)
    threads = config.get('update_blas_threads')
    if threads is not None:
        environment.update(dict.fromkeys((UPDATE_BLAS_ENV, *BLAS_ENV), str(threads)))

    while limit is None or completed < limit:
        resident = (None, None, None)
        if status := boundary_mode(root, state):
            state['status'] = status
            save_state(root, state)
            return state
        state['storage'] = archive_boundary(root, state)
        verify_freeze(config)
        parent = training_parent(state)
        verify_artifact(parent)
        parent_path = local_path(parent['path'])
        with zipfile.ZipFile(parent_path) as archive:
            measured_parent_bytes = sum(item.file_size for item in archive.infolist()
                                        if not item.filename.startswith('adam_'))
        checkpoint_reserve = parent_path.stat().st_size + measured_parent_bytes + GIB
        adam_iteration = inspect_room_npz(parent_path)['adam_iteration']
        require(type(adam_iteration) is int and adam_iteration > 0, 'Resident training needs trained Adam state')
        deadline = time.monotonic() + 60 * minutes
        number, seed = state['rounds_completed'], state['next_seed']
        incoming = state.get('rl_state')
        if incoming is not None:
            validate_rl_state(incoming, expected_round_id=number, expected_file_sha256=parent['sha256'],
                              expected_adam_iteration=adam_iteration,
                              expected_objective_version=config.get('race_objective', OBJECTIVE))
        latest = None
        migration = None
        points = []
        latest_cohort = None
        selections = {}
        sealing = False
        with ExitStack() as retained:
            try:
                while True:
                    disks, reserves = check_disk_space(root, config)
                    state['disk_free_bytes'] = disks
                    status = boundary_mode(root, state)
                    if status is None and not resident_has_space(disks, reserves, checkpoint_reserve):
                        status = 'low_disk'
                    if status is None and seed + config['episodes_per_batch'] > config['train_seed_end']:
                        status = 'seed_range_exhausted'
                    if latest is not None and (status or time.monotonic() >= deadline or completed == limit):
                        sealing = True
                        state = commit_resident_round(root, state, latest, number, latest_seed, latest_time,
                                                      disks, history + points[:-1], status or 'ready', selections,
                                                      **seal_options)
                        history.extend(points[:-1])
                        del candidate
                        latest = None
                        resident = (None, None, None)
                        progress.unlink(missing_ok=True)
                        if state['status'] != 'ready':
                            return state
                        break
                    if status is not None:
                        state['status'] = status
                        save_state(root, state)
                        return state
                    if latest is None:
                        state.update(status='running', last_error=None)
                        save_state(root, state)
                    atomic_json(progress, dict(base_round=state['rounds_completed'],
                                               base_report_sha256=state['report']['sha256'],
                                               collecting_round=number + 1, points=points, latest_cohort=latest_cohort))
                    with ExitStack() as attempt:
                        folder = Path(attempt.enter_context(tempfile.TemporaryDirectory(prefix='resident-', dir=root / 'temp')))
                        arguments = trainer_command(config, dict(parent=parent, seed_start=seed), folder / 'train')
                        print(f'Round {number + 1}: collecting {config["episodes_per_batch"]} OPEN careers '
                              f'with {config["workers"]} rollout workers (resident CUDA)', flush=True)
                        times = []
                        disk_options = (dict(incoming_rl_state=incoming, parent_checkpoint_sha256=parent['sha256'],
                                             init_rl_state=init_rl_state) if latest is None else {})
                        with hook_environment(environment), timed(times, 'train'):
                            candidate = trainer_child(arguments[arguments.index('--_trainer-child') + 1:],
                                                      resident=resident, training_round_id=number + 1,
                                                      **disk_options, **trainer_options)
                        batch = candidate.report['batches'][0]
                        adam = batch['adam_persistence']
                        require(adam['input_iteration'] == adam_iteration and
                                candidate.adam['adam_iteration'].item() == adam['output_iteration'] > adam_iteration,
                                'Adam clocks diverged between resident rounds')
                        migration = candidate.report.get('rl_state_migration', migration)
                        if migration is not None:
                            candidate.report['rl_state_migration'] = migration
                        point = resident_point(number + 1, seed, batch, candidate.preferred, times[0]['wall_seconds'])
                        if (number + 1) % 20 == 0:
                            selections[str(number + 1)] = save_resident_selection(root, state, candidate, point)
                        retained.close()
                        retained.callback(attempt.pop_all().close)
                    latest, latest_seed, latest_time = candidate, seed, times[0]
                    resident = (latest.child, latest.adam, batch['checkpoint_parameter_sha256'], latest.rl_state)
                    adam_iteration = adam['output_iteration']
                    number += 1
                    points.append(point)
                    latest_cohort = dict(round=number, seed=seed, manifest_sha256=latest.preferred.get('manifest_sha256'),
                                         train=latest.preferred.get('train_cohort'))
                    atomic_json(progress, dict(base_round=state['rounds_completed'],
                                               base_report_sha256=state['report']['sha256'],
                                               collecting_round=None, points=points, latest_cohort=latest_cohort))
                    print(f'Round {number}: {point["trained_seconds"]:.6f}s; PPO {point["ppo_seconds"]:.1f}s; '
                          'resident weights and Adam', flush=True)
                    seed += config['episodes_per_batch']
                    completed += 1
            except (Exception, KeyboardInterrupt, CoordinatorTerminated) as exc:
                error = f'{type(exc).__name__}: {exc}'
                if latest is not None and not sealing:
                    try:
                        commit_resident_round(root, state, latest, number, latest_seed, latest_time, disks,
                                              history + points[:-1], 'failed', selections, **seal_options)
                    except (Exception, KeyboardInterrupt, CoordinatorTerminated) as save_error:
                        error += f'; recovery checkpoint: {type(save_error).__name__}: {save_error}'
                failed = read_json(root / 'state.json')
                failed.update(status='failed', last_error=error)
                save_state(root, failed)
                raise
    return state


def run_rounds(root, state, limit, admission=None):
    config = state['config']
    validate_plan(config)
    verify_continuation(root, state)
    best_of_three = config.get('race_objective') == BEST_OF_THREE_OBJECTIVE
    completed = 0
    while limit is None or completed < limit:
        boundary = boundary_mode(root, state)
        if boundary is not None:
            state['status'] = boundary
            save_state(root, state)
            return state
        if config.get(PERFORMANCE_TRANSITION) is not None:
            require(admission is None and (state['pending'] is None or state['pending']['release'] == state['release']),
                    'Finish the performance evaluation transition before rotating the release')
        if best_of_three:
            require(admission is None and (state['pending'] is None or state['pending']['release'] == state['release']),
                    'Best-of-three requires the committed native release and cached evaluation panel')
        if state['pending'] is None and (config.get('owned_archive_owner') or config.get('storage_registry')):
            verify_freeze(config)
        state['storage'] = archive_boundary(root, state)
        disks, reserves = check_disk_space(root, config)
        state['disk_free_bytes'] = disks
        if any(disks[label] < reserve for label, reserve in reserves.items()):
            state['status'] = 'low_disk'
            save_state(root, state)
            return state
        if state['next_seed'] + config['episodes_per_batch'] > config['train_seed_end']:
            state['status'] = 'seed_range_exhausted'
            save_state(root, state)
            return state

        started = time.perf_counter()
        verify_freeze(config)
        parent = training_parent(state)
        verify_artifact(parent)
        if best_of_three and not uses_training_preferred(config):
            best_of_three_references(state, importlib.import_module(REPORT_MODULE))
        fresh_round = state['pending'] is None
        if fresh_round:
            release = maybe_release(state, admission)
            state['pending'] = dict(round=state['rounds_completed'] + 1, phase='planned', release=release,
                                    seed_start=state['next_seed'],
                                    seed_end=state['next_seed'] + config['episodes_per_batch'],
                                    parent=parent)
        validate_pending(root, state, admission)
        pending = state['pending']
        release_assets(pending['release'])
        state.update(status='running', last_error=None)
        save_state(root, state)
        try:
            source = None
            if not config['skip_luna']:
                skills = importlib.import_module(SKILL_MODULE)
                source = skills.freeze_runtime_source(REPO)
            # A pause can arrive while the next round is still in preflight.
            boundary = boundary_mode(root, state)
            if boundary is not None:
                state['status'] = boundary
                if fresh_round:
                    state['pending'] = None
                save_state(root, state)
                return state
            resumed = pending.get('attempt') is not None
            trained, child_report, frozen = train_phase(root, state)
            rl_binding = {}
            if (incoming := state.get('rl_state')) is not None:
                info = inspect_room_npz(trained['checkpoint']['path'])
                iteration = info['adam_iteration']
                require(info['adam_present'] and iteration > incoming['source_adam_iteration'] and
                        frozen.get('rl_state', {}).get('incoming') == incoming and
                        child_report.get('input_parameter_sha256') == incoming['source_parameter_sha256'],
                        'Trainer did not continue the committed RL state and advance Adam')
                sealed = validate_rl_state(
                    child_report.get('rl_state'), require_committed=True, expected_round_id=pending['round'],
                    expected_file_sha256=trained['checkpoint']['sha256'], expected_adam_iteration=iteration,
                    expected_parameter_sha256=child_report['batches'][-1]['checkpoint_parameter_sha256'],
                    expected_objective_version=incoming['objective_version'])
                rl_binding = dict(rl_state=sealed, source_adam_iteration=iteration)
            times = [trained['timing']]
            if uses_training_preferred(config):
                output, result, models, panel = score_from_training_preferred(
                    root, state, trained, child_report, frozen, times)
            else:
                output, result, models, panel = evaluate_phase(root, state, trained, child_report, frozen, times)
            maintenance = skill_phase(root, state, trained, child_report, frozen, source, times)
            times.sort(key=lambda item: item['started_utc'])
            require(all(math.isfinite(item['wall_seconds']) and item['wall_seconds'] >= 0 and
                        item['started_utc'] <= item['finished_utc'] for item in times) and
                    all(left['finished_utc'] <= right['started_utc'] for left, right in zip(times, times[1:])),
                    'Measured round groups overlap or their wall clock changed')
            result.update(group_time=times, group_time_overlaps=False, resumed=resumed,
                          optimizer=child_report['optimizer'], update_device=child_report['update_device'],
                          train_seed_range=dict(start=pending['seed_start'], end_exclusive=pending['seed_end']),
                          holdout_opening_seeds=config['holdout_seeds'], trainer_success=pending['trained'],
                          release=pending['release'], skill_maintenance=maintenance, disk_free_bytes=disks,
                          storage=state['storage'])
            if config.get('owned_archive_owner') and child_report.get('owned_spills'):
                result['owned_spills'] = child_report['owned_spills']
            if state.get('compact_transition') is not None:
                result['compact_transition'] = state['compact_transition']
            if history := resident_history(state):
                result['resident_curve'] = history
            acl_tree(output)
            verify_freeze(config)
            validate_pending(root, state, admission)
            release_assets(pending['release'])
            verify_artifact(pending['parent'])
            verify_artifact(trained['checkpoint'])
            verify_artifact(trained['report'])
            for role, model in models.items():
                if model is not None:
                    if role == 'current' and uses_training_preferred(config):
                        require(model.get('evaluation') is None and model.get('measurement_status') == 'unmeasured' and
                                {key: model[key] for key in ('path', 'sha256')} == trained['checkpoint'],
                                'Preferred round must keep the unmeasured child as its next training checkpoint')
                    else:
                        require(isinstance(model.get('evaluation'), dict), 'Evaluated reference lacks an evaluation')
                        verify_artifact(model['evaluation'])
            result['orchestrator_wall_seconds'] = time.perf_counter() - started
            result['orchestrator_wall_scope'] = 'current attempt through round preparation; resumed train keeps its own wall'
            round_path = output / 'round-report.json'
            atomic_json(round_path, result)
            report_record = artifact(round_path)
        except (Exception, KeyboardInterrupt, CoordinatorTerminated) as exc:
            state.update(status='failed', last_error=f'{type(exc).__name__}: {exc}')
            save_state(root, state)
            raise

        # Commit the new report and checkpoint together. Any pre-commit failure
        # leaves the last current/best/report pointers and the train seed intact.
        require(models['current']['sha256'] == trained['checkpoint']['sha256'], 'Round success SHA differs')
        hold_for_skill = maintenance.get('reason') == 'timeout_requires_process_tree_check'
        boundary = boundary_mode(root, state)
        status = boundary or ('skill_paused' if hold_for_skill else 'ready')
        state = dict(state, **models, panel=panel, status=status, pending=None, report=report_record,
                     release=pending['release'], rounds_completed=pending['round'], next_seed=pending['seed_end'],
                     head_to_head=result['previous']['head_to_head'] if uses_training_preferred(config)
                     else result['current']['head_to_head'])
        state.update(rl_binding)
        state.pop('compact_transition', None)
        if PERFORMANCE_TRANSITION in config or BEST_OF_THREE_TRANSITION in config:
            config = {key: value for key, value in config.items()
                      if key not in (PERFORMANCE_TRANSITION, BEST_OF_THREE_TRANSITION)}
            state['config'] = config
        if 'owned_spills' in result:
            state['owned_spill_reports'] = [*state.get('owned_spill_reports', ()), report_record]
        state.pop('migration', None)
        commit_checkpoint_state(root, state, trained['checkpoint'])
        emit_coordinator_timing(root, pending, 'round_total', time.perf_counter() - started)
        if not hold_for_skill and (config.get('owned_archive_owner') or config.get('storage_registry')):
            verify_freeze(config)
            state['storage'] = archive_boundary(root, state)
            save_state(root, state)
        show_round(result, round_path)
        completed += 1
        if boundary or hold_for_skill:
            break
    return state


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['launch'], default='launch')
    parser.add_argument('--root', type=Path, required=True, help='exclusive work directory for this training run')
    parser.add_argument('--init', action='store_true', help='freeze the configuration in an empty work root')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='run or resume this work root')
    parser.add_argument('--resident-checkpoint-minutes', type=int, choices=range(1, 61), metavar='1..60',
                        help='keep weights and Adam in memory between checkpoints (Linux CUDA Room)')
    parser.add_argument('--init-rl-state', action='store_true', help='explicitly initialize legacy resident RL state')
    mode.add_argument('--status', action='store_true', help='show committed and pending progress, read only')
    mode.add_argument('--preflight', action='store_true',
                      help='read-only check of source pins, native release, provenance, Adam state, and device')
    mode.add_argument('--pause', action='store_true', help='pause after the current round commits')
    for target in MIGRATIONS:
        mode.add_argument('--migrate-' + target.replace('_', '-'), dest='migration', action='store_const',
                          const=target, help=f'add {target.replace("_", " ")} to the committed checkpoint between rounds')
    parser.add_argument('--migration-seed', type=int, help='RNG seed for turn-context migration (default 0)')
    mode.add_argument('--enable-owned-archive', action='store_true', help='enable owned spill archive at an idle boundary')
    parser.add_argument('--skip-device-check', action='store_true',
                        help='with --preflight, skip Torch/CUDA device allocation probe')
    parser.add_argument('--skip-native-exec', action='store_true',
                        help='with --preflight, verify native asset hashes only without spawning --skill-catalog')
    parser.add_argument('--expected-old-launcher-sha256', help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true', help='resume a paused work root with optional training settings')
    adoption = parser.add_mutually_exclusive_group()
    adoption.add_argument('--adopt-performance-profile', nargs=2, metavar=('FINETUNE_SHA256', 'TORCH_SHA256'),
                        help='on --resume, adopt 4 BLAS threads and a 128-candidate cap for training-ready-8 '
                             'using the reviewed new SHA-256 pins')
    adoption.add_argument('--adopt-best-of-three-profile', nargs=2, metavar=('FINETUNE_SHA256', 'REPORT_SHA256'),
                          help='adopt best-of-three at the pinned round 6 pause with the existing plan and release')
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument('--rounds', type=int, help='successful rounds for this invocation (default 1)')
    limit.add_argument('--continuous', action='store_true', help='run until STOP, a failure, or a boundary limit')
    params = parser.add_argument_group('configuration frozen by --init (or adjusted on --resume)')
    params.add_argument('--checkpoint', type=Path, default=INITIAL)
    params.add_argument('--checkpoint-sha256', default=INITIAL_SHA)
    params.add_argument('--checkpoint-root', '--checkpoint-directory', dest='checkpoint_root', type=Path,
                        help='local directory for active round checkpoints; omit to retain the existing layout')
    params.add_argument('--release', type=Path, default=default_native_path())
    params.add_argument('--release-sha256', default=NATIVE_SHA)
    params.add_argument('--reference-profile', type=Path, default=default_reference_profile_path(),
                        help='pinned fixed rival profile JSON')
    params.add_argument('--runtime', type=Path, default=default_runtime_path())
    params.add_argument('--episodes-per-batch', type=int,
                        help='OPEN careers per round (initial default 8; may change on --resume)')
    params.add_argument('--workers', type=int,
                        help='parallel rollout workers (default min(8, episodes per batch))')
    params.add_argument('--update-device',
                        help=f'optimizer device (init default: {default_update_device()}; may change on --resume)')
    rollout_group = params.add_mutually_exclusive_group()
    rollout_group.add_argument('--gpu-rollout', dest='gpu_rollout', action='store_true', default=None,
                               help='force ROOM256_GPU_ROLLOUT=1 on CUDA (default on CUDA)')
    rollout_group.add_argument('--no-gpu-rollout', dest='gpu_rollout', action='store_false',
                               help='set ROOM256_GPU_ROLLOUT=0 on CUDA to force CPU rollout')
    params.add_argument('--gpu-option-batch', type=int, help='GPU candidates per update batch (32..8192)')
    params.add_argument('--update-blas-threads', type=int, help='BLAS threads during updates on --resume (1..32)')
    params.add_argument('--ppo-batch-size', type=int, help='PPO minibatch size on --resume (1..8192)')
    params.add_argument('--ppo-epochs', type=int, help='PPO epochs on --resume (1..64)')
    params.add_argument('--ppo-learning-rate', type=float, help='PPO learning rate on --resume (> 0)')
    params.add_argument('--train-seed', type=int, default=1800000000)
    params.add_argument('--train-seed-count', type=int, default=1000000)
    params.add_argument('--holdout-seed', type=int, action='append', help='repeat for each fixed holdout seed')
    params.add_argument('--pool-preferences', type=Path, help='override the snapshot of your local pool preferences')
    params.add_argument('--min-free-gib', type=int, default=3)
    params.add_argument('--min-c-free-gib', type=int, default=4 if IS_WINDOWS else 0,
                        help='Windows C: free-space floor in GiB (ignored on Linux)')
    params.add_argument('--min-e-free-gib', type=int, default=6 if IS_WINDOWS else 0,
                        help='Windows E: free-space floor in GiB (ignored on Linux)')
    params.add_argument('--skip-luna', action='store_true', help='diagnostics only; skip receipt-driven Luna maintenance')
    params.add_argument('--skill-inputs', type=Path,
                        help='freeze reviewed race_evidence, native_inputs, and optional allowlist_by_skill JSON')
    params.add_argument('--skill-inputs-sha256', help='optional expected SHA-256 of the skill input file')
    params.add_argument('--archive-root', type=Path, default=ARCHIVE_ROOT, help='unused archive path placeholder')
    params.add_argument('--storage-manifest', type=Path, help='explicit registry JSON of finalized owned C:/E: spools')
    params.add_argument('--storage-manifest-sha256', help='SHA-256 pin for the storage registry')
    parser.add_argument('--release-admission', type=Path, help='independently reviewed release admission JSON at a boundary')
    parser.add_argument('--release-admission-sha256', help='explicit pin of the admission JSON')
    args = parser.parse_args(argv)
    if args.migration and (args.init or args.resume or args.init_rl_state):
        flag = '--migrate-' + args.migration.replace('_', '-')
        parser.error(f'{flag} requires an existing committed state and runs on its own')
    if args.migration_seed is not None and args.migration != 'turn_context':
        parser.error('--migration-seed requires --migrate-turn-context')
    if args.resume and (args.init or args.status or args.preflight or args.pause or args.enable_owned_archive):
        parser.error('--resume may be used with --run, but requires an existing idle work root')
    if (args.skip_device_check or args.skip_native_exec) and not args.preflight:
        parser.error('--skip-device-check and --skip-native-exec require --preflight')
    if args.update_blas_threads is not None and not args.resume:
        parser.error('use --resume to set --update-blas-threads')
    if args.checkpoint_root is not None and not (args.init or args.resume):
        parser.error('use --init or --resume to set --checkpoint-root')
    if args.gpu_option_batch is not None and not (args.init or args.resume):
        parser.error('use --init or --resume to set --gpu-option-batch')
    if args.gpu_rollout is not None and not (args.init or args.resume):
        parser.error('use --init or --resume to set --gpu-rollout or --no-gpu-rollout')
    if args.update_device is not None and not (args.init or args.resume):
        parser.error('use --init or --resume to set --update-device')
    if args.ppo_learning_rate is not None:
        if not args.resume:
            parser.error('use --resume to set --ppo-learning-rate')
        if not math.isfinite(args.ppo_learning_rate) or args.ppo_learning_rate <= 0:
            parser.error('--ppo-learning-rate must be finite and positive')
    for key, maximum in PPO_LIMITS.items():
        value = getattr(args, 'ppo_' + key)
        if value is not None:
            flag = '--ppo-' + key.replace('_', '-')
            if not args.resume:
                parser.error(f'use --resume to set {flag}')
            if not 1 <= value <= maximum:
                parser.error(f'{flag} must be an integer in 1..{maximum}')
    for option in ('adopt_performance_profile', 'adopt_best_of_three_profile'):
        peer_hashes = getattr(args, option)
        if peer_hashes is not None:
            flag = '--' + option.replace('_', '-')
            if not args.resume or any(value is not None for value in (
                    args.workers, args.episodes_per_batch, args.gpu_option_batch, args.update_blas_threads,
                    args.ppo_batch_size, args.ppo_epochs, args.ppo_learning_rate, args.update_device,
                    args.gpu_rollout, args.release_admission)):
                parser.error(f'{flag} requires --resume with the existing training plan and release')
    args.run = args.run or args.resume
    if not (args.init or args.run or args.status or args.preflight or args.pause or args.enable_owned_archive
            or args.migration) or (
            args.init and (args.status or args.preflight or args.pause or args.enable_owned_archive)):
        parser.error('choose a mode such as --run, --status, or --migrate-turn-context (see --help)')
    if not (args.init or args.resume) and (args.workers is not None or args.episodes_per_batch is not None):
        parser.error('use --init or --resume to set --workers or --episodes-per-batch')
    if args.init:
        if args.episodes_per_batch is None:
            args.episodes_per_batch = 8
        if args.workers is None:
            args.workers = min(8, args.episodes_per_batch)
        if args.update_device is None:
            args.update_device = default_update_device()
    if (args.rounds is not None and args.rounds < 1 or
            (args.rounds is not None or args.continuous) and not args.run):
        parser.error('--rounds must be positive; --rounds and --continuous require --run')
    if bool(args.release_admission) != bool(args.release_admission_sha256) or args.release_admission and not args.run:
        parser.error('the two release-admission arguments must be supplied together with --run')
    if bool(args.storage_manifest) != bool(args.storage_manifest_sha256) or args.storage_manifest and not args.init:
        parser.error('the two storage-manifest arguments must be supplied together with --init')
    if args.skill_inputs is not None and not args.init or args.skill_inputs_sha256 and args.skill_inputs is None:
        parser.error('--skill-inputs requires --init; a skill input pin requires --skill-inputs')
    return args


def show_status(root, state):
    keys = ('schema', 'status', 'rounds_completed', 'next_seed', 'release', 'pending', 'last_error',
            'baseline', 'best', 'current', 'previous', 'report')
    config = state['config']
    status = {key: state[key] for key in keys}
    if state.get('compact_transition') is not None:
        status['next_training_parent'] = training_parent(state)
    if state.get('continuation') is not None:
        status['continuation'] = state['continuation']
    disk_reserve = (dict(D=config['min_free_bytes'], C=config.get('min_c_free_bytes', 0),
                         E=config.get('min_e_free_bytes', 0))
                    if IS_WINDOWS else dict(work=config['min_free_bytes']))
    status.update(stop_requested=(root / 'STOP').exists(), runtime=config['runtime'],
                  pause_requested=(root / 'PAUSE').exists(),
                  training_plan=dict(episodes_per_batch=config['episodes_per_batch'], workers=config['workers'],
                                     batches_per_round=1, update_device=config['update_device'],
                                     gpu_rollout=uses_gpu_rollout(config),
                                     gpu_option_batch=config['gpu_option_batch'],
                                     update_blas_threads=config.get('update_blas_threads'),
                                     optimizer_overrides=config['optimizer_overrides']),
                  disk_free_bytes=state.get('disk_free_bytes'),
                  disk_reserve_bytes=disk_reserve,
                  skill_inputs_pin=config.get('skill_inputs_pin'),
                  reference_profile=config.get('reference_profile'),
                  head_to_head=state.get('head_to_head'),
                  owned_archive_owner=config.get('owned_archive_owner'),
                  storage=state.get('storage'),
                  lanes=dict(train_start=config['train_seed_start'], train_end_exclusive=config['train_seed_end'],
                             holdout_seeds=config['holdout_seeds']),
                  source_sha256=hashlib.sha256(json_bytes(config['sources'])).hexdigest())
    print(json_bytes(status).decode('utf-8'), end='', flush=True)


def _check_safe_work_root(root, *, read_only=False):
    require(root != REPO and root not in REPO.parents, f'Work root cannot overlap source repo: {root}')
    require(root.parent.is_dir(), f'Work root parent directory must exist: {root.parent}')
    if IS_WINDOWS:
        forbidden_repo = str(unchecked_abs(PERFORMANCE_REPO)).casefold()
        require(str(REPO).casefold() != forbidden_repo, 'Refusing to run from production repository')
        forbidden_roots = {str(unchecked_abs(PERFORMANCE_ROOT)).casefold()}
        if not read_only:
            forbidden_roots.add(str(unchecked_abs(TRIAL_ROOT)).casefold())
        require(str(root).casefold() not in forbidden_roots,
                f'Refusing to mutate protected production/baseline root: {root}')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--_trainer-child']:
        trainer_child(argv[1:])
        return 0
    args = arguments(argv)
    require(os.name in ('nt', 'posix'), f'Unsupported platform: {os.name}')
    root = local_path(args.root)
    read_only = bool(args.status or args.preflight)
    _check_safe_work_root(root, read_only=read_only)
    require(not (args.enable_owned_archive or args.adopt_performance_profile or args.adopt_best_of_three_profile
                 or args.release_admission or args.storage_manifest), 'Production transitions are disabled in this trial')
    state_path = root / 'state.json'
    if args.migration:
        migrated = publish_migration(root, args.migration, seed=args.migration_seed)
        print(json_bytes(migrated['migration']).decode('utf-8'), end='', flush=True)
        return 0
    if args.pause:
        request_pause(root)
        print(f'Pause requested at the next committed round boundary: {root / "PAUSE"}', flush=True)
        return 0
    if args.status:
        state = read_json(state_path)
        require(state['schema'] == SCHEMA, 'Unknown work root schema')
        show_status(root, state)
        return 0
    if args.preflight:
        state = read_json(state_path)
        require(state['schema'] == SCHEMA, 'Unknown work root schema')
        receipt = preflight_work_root(root, state, check_native_exec=not args.skip_native_exec,
                                      check_device=not args.skip_device_check)
        print(json_bytes(receipt).decode('utf-8'), end='', flush=True)
        return 0
    with writer_lock(root):
        if args.run:
            contain_child_processes()
        if args.init:
            init_state(root, args)
        state = read_json(state_path)
        require(state['schema'] == SCHEMA, 'Unknown work root schema')
        if state['config'].get('trial_root') is not None:
            require(local_path(state['config']['trial_root']) == root,
                    'State trial_root differs from --root; import continuation for this root first')
        if args.run and state.get('migration') is not None:
            verify_committed_artifacts(state)
        if args.enable_owned_archive:
            state = enable_owned_archive(root, state)
            show_status(root, state)
            return 0
        require(args.release_admission is None or state['config'].get('race_objective') is None,
                'Best-of-three requires the committed native release and cached evaluation panel')
        acl(root, root / 'work', root / 'temp', root / 'profile', state_path)
        if args.resume:
            state = resume_training(root, state, workers=args.workers, episodes=args.episodes_per_batch,
                                    gpu_option_batch=args.gpu_option_batch, update_blas_threads=args.update_blas_threads,
                                    ppo_batch_size=args.ppo_batch_size, ppo_epochs=args.ppo_epochs,
                                    ppo_learning_rate=args.ppo_learning_rate, update_device=args.update_device,
                                    gpu_rollout=args.gpu_rollout, checkpoint_directory=args.checkpoint_root)
        if args.run:
            admission = (dict(path=str(local_path(args.release_admission)),
                              sha256=args.release_admission_sha256.lower()) if args.release_admission else None)
            limit = None if args.continuous else args.rounds or 1
            minutes = args.resident_checkpoint_minutes or state['config'].get('resident_checkpoint_minutes')
            if minutes is None:
                require(not args.init_rl_state, '--init-rl-state requires resident mode')
                state = run_rounds(root, state, limit, admission)
            else:
                require(admission is None, 'Resident mode requires the same native release throughout')
                state = run_resident_rounds(root, state, limit, minutes, init_rl_state=args.init_rl_state)
        if state['status'] != 'ready' or not args.run:
            show_status(root, state)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except CoordinatorTerminated as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(143)
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        if sys.argv[1:2] == ['--_trainer-child']:
            traceback.print_exc()
            if isinstance(exc, UnicodeDecodeError):
                encoding = 'mbcs' if IS_WINDOWS else locale.getpreferredencoding(False)
                native_message = exc.object.decode(encoding, errors='replace')
                print(f'Native error bytes in {encoding}: {native_message}', file=sys.stderr, flush=True)
        else:
            print(f'{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
