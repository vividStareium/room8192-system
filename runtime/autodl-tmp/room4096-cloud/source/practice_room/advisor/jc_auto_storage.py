"""Archive explicitly owned, terminal training spill from dedicated Windows spools.

The caller owns manifest issuance and the round commit. Use a unique owner ID
per run, record only paths exclusively produced for that run, and save these
records outside the spill before calling. Retain them for recovery and pass
only durably committed rounds after all producers have stopped.
"""

from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes as win
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
from types import MappingProxyType
from uuid import uuid4


DEFAULT_ARCHIVE_ROOT = Path("F:/Uma-Training-Ops/room-auto-archives-v1")
DEFAULT_SOURCE_ROOTS = MappingProxyType({
    "c": Path("C:/Uma-Training-Ops/room-auto-20261128/owned-spool"),
    "e": Path("E:/Uma-Training-Ops/room-auto-20261128/owned-spool"),
})
_TEST_SOURCE = Path("D:/Uma-Training-Ops/room-auto-20261128/storage-test")
_TEST_ARCHIVE = DEFAULT_ARCHIVE_ROOT / "storage-test"
_DELL = "desktop-vrf8g7n\\dell"
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_SHA = re.compile(r"[a-f0-9]{64}")
_PROTECTED = frozenset(
    "anchor anchors baseline best checkpoint checkpoints control current freeze head history "
    "journal lock manifest manifests model models pending previous receipt receipts release "
    "releases runtime state stop weight weights".split()
)
_FORMATS = (".bin", ".csv", ".csv.gz", ".json", ".json.gz", ".jsonl", ".jsonl.gz",
            ".log", ".log.gz", ".ndjson", ".ndjson.gz", ".out", ".trace", ".trace.gz", ".txt")
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class OwnedArtifact:
    spool: str
    owner_id: str
    round_id: int | str
    artifact_id: str
    relative_path: str
    size: int
    sha256: str


class _Blocked(ValueError):
    pass


def _component(value):
    if (not isinstance(value, str) or not _COMPONENT.fullmatch(value) or value.endswith(".")
            or re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", value.split(".")[0])):
        raise _Blocked("invalid path component or ID")
    return value


def _absolute(path):
    raw = os.fspath(path)
    if not re.match(r"^[A-Za-z]:[/\\]", raw) or ".." in re.split(r"[/\\]", raw):
        raise _Blocked("a local absolute path without parent traversal is required")
    return PureWindowsPath(raw)


def _entry(roots, item, terminal_rounds, pins, test_mode):
    for value in (item.spool, item.owner_id, item.artifact_id):
        _component(value)
    if type(item.round_id) is int:
        if item.round_id < 1:
            raise _Blocked("round ID must be positive")
        round_dir = str(item.round_id)
    else:
        round_dir = _component(item.round_id)
    if (item.owner_id, item.round_id) not in terminal_rounds:
        raise _Blocked("round is not terminal")
    if type(item.size) is not int or item.size < 0 or not isinstance(item.sha256, str) or not _SHA.fullmatch(item.sha256):
        raise _Blocked("invalid size or SHA-256 pin")
    expected = {"test": _TEST_SOURCE}.get(item.spool) if test_mode else DEFAULT_SOURCE_ROOTS.get(item.spool)
    if expected is None or item.spool not in roots or _absolute(roots[item.spool]) != PureWindowsPath(expected):
        raise _Blocked("source root is not a registered trainer spool")
    parts = re.split(r"[/\\]", item.relative_path)
    for part in parts:
        _component(part)
        if _PROTECTED.intersection(re.split(r"[_.-]+", part.lower())):
            raise _Blocked("protected artifact path")
    if not parts[-1].lower().endswith(_FORMATS):
        raise _Blocked("file format is outside the spill allowlist")
    if any(_PROTECTED.intersection(re.split(r"[_.-]+", value.lower()))
           for value in (item.owner_id, round_dir, item.artifact_id)):
        raise _Blocked("protected owner, round or artifact ID")
    source = Path(expected) / item.owner_id / round_dir / Path(*parts)
    if any(pin == PureWindowsPath(source) or pin in PureWindowsPath(source).parents for pin in pins):
        raise _Blocked("pinned artifact path")
    return source


class _FileInfo(ctypes.Structure):
    _fields_ = [("attributes", win.DWORD), ("created", win.FILETIME), ("accessed", win.FILETIME),
                ("written", win.FILETIME), ("volume", win.DWORD), ("size_high", win.DWORD),
                ("size_low", win.DWORD), ("links", win.DWORD), ("index_high", win.DWORD),
                ("index_low", win.DWORD)]


class _Windows:
    """Pin local paths and use the exact open handle for source deletion."""

    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        security = ctypes.WinDLL("advapi32", use_last_error=True)
        shell = ctypes.WinDLL("user32", use_last_error=True)
        names = ctypes.WinDLL("secur32", use_last_error=True)
        ptr = ctypes.c_void_p
        dword_ptr = ctypes.POINTER(win.DWORD)
        handle_ptr = ctypes.POINTER(win.HANDLE)
        self.open = self._bind(kernel, "CreateFileW", win.HANDLE,
                               win.LPCWSTR, win.DWORD, win.DWORD, ptr, win.DWORD, win.DWORD, win.HANDLE)
        self.close = self._bind(kernel, "CloseHandle", win.BOOL, win.HANDLE)
        self.info = self._bind(kernel, "GetFileInformationByHandle", win.BOOL, win.HANDLE, ptr)
        self.disposition = self._bind(kernel, "SetFileInformationByHandle", win.BOOL,
                                      win.HANDLE, ctypes.c_int, ptr, win.DWORD)
        self.move = self._bind(kernel, "MoveFileExW", win.BOOL, win.LPCWSTR, win.LPCWSTR, win.DWORD)
        self.drive_type = self._bind(kernel, "GetDriveTypeW", win.UINT, win.LPCWSTR)
        self.device = self._bind(kernel, "QueryDosDeviceW", win.DWORD, win.LPCWSTR, win.LPWSTR, win.DWORD)
        self.volume_info = self._bind(kernel, "GetVolumeInformationW", win.BOOL, win.LPCWSTR, win.LPWSTR,
                                      win.DWORD, dword_ptr, dword_ptr, dword_ptr, win.LPWSTR, win.DWORD)
        self.current_process = self._bind(kernel, "GetCurrentProcess", win.HANDLE)
        self.open_process = self._bind(kernel, "OpenProcess", win.HANDLE, win.DWORD, win.BOOL, win.DWORD)
        self.shell_window = self._bind(shell, "GetShellWindow", win.HWND)
        self.window_pid = self._bind(shell, "GetWindowThreadProcessId", win.DWORD, win.HWND, dword_ptr)
        self.open_token = self._bind(security, "OpenProcessToken", win.BOOL, win.HANDLE, win.DWORD, handle_ptr)
        self.token_info = self._bind(security, "GetTokenInformation", win.BOOL,
                                     win.HANDLE, ctypes.c_int, ptr, win.DWORD, dword_ptr)
        self.impersonate = self._bind(security, "ImpersonateLoggedOnUser", win.BOOL, win.HANDLE)
        self.revert = self._bind(security, "RevertToSelf", win.BOOL)
        self.username = self._bind(names, "GetUserNameExW", ctypes.c_ubyte,
                                   ctypes.c_int, win.LPWSTR, dword_ptr)

    @staticmethod
    def _bind(dll, name, result, *args):
        function = getattr(dll, name)
        function.restype, function.argtypes = result, args
        return function

    @staticmethod
    def _check(result):
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())

    def local_volume(self, path):
        target = ctypes.create_unicode_buffer(1024)
        if self.drive_type(path.anchor) not in (2, 3):
            raise _Blocked(f"local volume unavailable: {path.anchor}")
        self._check(self.device(path.drive, target, len(target)))
        if not target.value.casefold().startswith(("\\device\\harddiskvolume", "\\device\\removablemedia")):
            raise _Blocked(f"unexpected drive mapping: {path.drive}")

    def filesystem(self, path):
        self.local_volume(path)
        name = ctypes.create_unicode_buffer(32)
        self._check(self.volume_info(path.anchor, None, 0, None, None, None, name, len(name)))
        return name.value.casefold()

    def _metadata(self, handle, directory):
        info = _FileInfo()
        self._check(self.info(handle, ctypes.byref(info)))
        if (info.attributes & 0x400 or bool(info.attributes & 0x10) != directory
                or not directory and info.links != 1):
            raise _Blocked("reparse point, unexpected file type, or multiple hard links")

    def _open_path(self, path, *, directory=False, delete=False, traverse=False):
        # OPEN_REPARSE_POINT, BACKUP_SEMANTICS for directories, and no delete sharing.
        access = (0x80 | (0x21 if traverse else 0)) if directory else (0x80000000 | (0x10000 if delete else 0))
        share = 3 if directory else (0 if delete else 1)
        handle = self.open(str(path), access, share, None, 3,
                           0x00200000 | (0x02000000 if directory else 0), None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            self._metadata(handle, directory)
        except BaseException:
            self.close(handle)
            raise
        return handle

    @contextmanager
    def directory(self, path, *, create=False, traverse=False):
        with ExitStack() as stack:
            for part in (*reversed(path.parents), path):
                try:
                    handle = self._open_path(part, directory=True, traverse=traverse and part == path)
                except FileNotFoundError:
                    if not create or part == Path(part.anchor):
                        raise
                    part.mkdir(exist_ok=True)
                    handle = self._open_path(part, directory=True, traverse=traverse and part == path)
                stack.callback(self.close, handle)
            yield

    @contextmanager
    def file(self, path, *, delete=False):
        import msvcrt

        handle = self._open_path(path, delete=delete)
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            self.close(handle)
            raise
        with os.fdopen(descriptor, "rb") as stream:
            yield stream, handle

    def publish(self, staging, final):
        # MOVEFILE_WRITE_THROUGH, without REPLACE_EXISTING or COPY_ALLOWED.
        self._check(self.move(str(staging), str(final), 0x8))

    def delete_source(self, handle):
        self._metadata(handle, directory=False)
        delete = ctypes.c_ubyte(1)  # FILE_DISPOSITION_INFO.DeleteFile
        self._check(self.disposition(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete)))

    def _normal_token(self, process, stack):
        token = win.HANDLE()
        self._check(self.open_token(process, 0xA, ctypes.byref(token)))  # TOKEN_QUERY | TOKEN_DUPLICATE
        stack.callback(self.close, token)
        elevated, length = win.DWORD(), win.DWORD()
        self._check(self.token_info(token, 20, ctypes.byref(elevated),
                                    ctypes.sizeof(elevated), ctypes.byref(length)))
        return token if not elevated.value else None

    @contextmanager
    def normal_dell(self):
        """Do the actual read under DELL's non-elevated token, including on exFAT."""
        with ExitStack() as stack:
            token = self._normal_token(self.current_process(), stack)
            if token is None:
                pid = win.DWORD()
                self._check(self.window_pid(self.shell_window(), ctypes.byref(pid)))
                process = self.open_process(0x1000, False, pid.value)  # QUERY_LIMITED_INFORMATION
                self._check(process)
                stack.callback(self.close, process)
                token = self._normal_token(process, stack)
            if token is None:
                raise _Blocked("normal DELL token unavailable")
            self._check(self.impersonate(token))
            try:
                account = ctypes.create_unicode_buffer(256)
                length = win.DWORD(len(account))
                self._check(self.username(2, account, ctypes.byref(length)))  # NameSamCompatible
                if account.value.casefold() != _DELL:
                    raise _Blocked("normal token does not belong to DELL")
                yield
            finally:
                self._check(self.revert())


def _digest(stream, copy_to=None):
    size = 0
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(_CHUNK), b""):
        digest.update(chunk)
        size += len(chunk)
        if copy_to is not None:
            copy_to.write(chunk)
    return size, digest.hexdigest()


def _match(stream, item, what, copy_to=None):
    if _digest(stream, copy_to) != (item.size, item.sha256):
        raise _Blocked(f"{what} size or SHA-256 differs")


def _publish(windows, final, write):
    stage = final.with_name(f".{final.name}.{uuid4().hex}.part")
    created = False
    try:
        with stage.open("xb") as stream:
            created = True
            identity = os.fstat(stream.fileno())
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            windows.publish(stage, final)
        except FileExistsError:
            pass  # The caller checks the existing bytes and binding.
    finally:
        if created:
            try:
                found = stage.lstat()
                if (found.st_nlink == 1 and not found.st_file_attributes & 0x400
                        and os.path.samestat(identity, found)):
                    stage.unlink()
            except FileNotFoundError:
                pass


def _existing(windows, stack, path):
    try:
        return stack.enter_context(windows.file(path))[0]
    except FileNotFoundError:
        return None


def _archive_one(windows, archive_root, item, source, row, dry_run):
    final, receipt = Path(row["archive"]), Path(row["receipt"])
    record = dict(schema="jc-auto-owned-archive/v1", artifact=asdict(item),
                  source=str(source), archive=final.name)
    payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    windows.local_volume(source)
    with ExitStack() as source_stack:
        try:
            source_stack.enter_context(windows.directory(source.parent))
            original, handle = source_stack.enter_context(windows.file(source, delete=not dry_run))
        except FileNotFoundError:
            original = None
        if original is not None:
            _match(original, item, "source")
            original.seek(0)
        if dry_run and original is not None:
            try:
                with windows.directory(archive_root):
                    pass
            except FileNotFoundError:
                pass  # A real call can create the missing plain directories.
            return "planned"
        with windows.directory(archive_root, create=original is not None):
            with ExitStack() as existing:
                already = _existing(windows, existing, receipt)
                if already is not None and already.read(len(payload) + 1) != payload:
                    raise _Blocked("receipt identity collision")
                archived = _existing(windows, existing, final)
                if archived is None and (already is not None or original is None):
                    raise _Blocked("archive missing for receipt or absent source")
                if archived is None:
                    _publish(windows, final, lambda stream: _match(original, item, "source", stream))

            # Pin archive and receipt handles through source deletion. Read them
            # under the normal token, after publication, on either filesystem.
            with ExitStack() as verified:
                with windows.normal_dell(), windows.directory(archive_root, traverse=True):
                    archived = verified.enter_context(windows.file(final))[0]
                    _match(archived, item, "archive")
                if already is None:
                    if original is None:
                        raise _Blocked("receipt missing for absent source")
                    _publish(windows, receipt, lambda stream: stream.write(payload))
                with windows.normal_dell(), windows.directory(archive_root, traverse=True):
                    proof = verified.enter_context(windows.file(receipt))[0]
                    if proof.read(len(payload) + 1) != payload:
                        raise _Blocked("receipt readback differs")
                row["access_verified"] = True
                if original is None:
                    return "already_archived"
                windows.delete_source(handle)
    return "archived"


def auto_archive_owned(roots, archive_root=DEFAULT_ARCHIVE_ROOT, manifest=(), *,
                       terminal_rounds, dry_run=False, protected_paths=()):
    """Process explicit OwnedArtifact objects or equivalent JSON dictionaries.

    Source paths are relative to spool/owner_id/round_id. Only the default C/E
    roots (and the paired D/F canary roots) are accepted. Pin any additional
    protected file or subtree with protected_paths. Empty manifests write
    nothing. The returned entries expose stable F data and receipt references;
    only those with archived/already_archived status are ready for consumers.
    """
    summary = dict(counts={}, reclaimed_bytes_by_drive={}, entries=[], filesystem=None, access=None)
    items = list(manifest)
    if not items:
        return summary
    archive = _absolute(archive_root)
    test_mode = archive == PureWindowsPath(_TEST_ARCHIVE) or PureWindowsPath(_TEST_ARCHIVE) in archive.parents
    if test_mode:
        for part in archive.relative_to(PureWindowsPath(_TEST_ARCHIVE)).parts:
            _component(part)
    elif archive != PureWindowsPath(DEFAULT_ARCHIVE_ROOT):
        raise _Blocked("archive root is outside the dedicated F archive")
    pins = tuple(_absolute(path) for path in protected_paths)
    terminal = set(terminal_rounds)
    candidates = []
    identities, sources = Counter(), Counter()
    for raw in items:
        row = dict(status="blocked")
        summary["entries"].append(row)
        try:
            item = OwnedArtifact(**raw) if isinstance(raw, Mapping) else raw
            if not isinstance(item, OwnedArtifact):
                raise _Blocked("invalid manifest entry")
            row.update(owner_id=item.owner_id, round_id=item.round_id, artifact_id=item.artifact_id)
            source = _entry(roots, item, terminal, pins, test_mode)
            identity = json.dumps([item.spool, item.owner_id.casefold(), str(item.round_id).casefold(),
                                   item.artifact_id.casefold()], separators=(",", ":"))
            key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            row.update(source=str(source), archive=str(archive / f"{key}.data"),
                       receipt=str(archive / f"{key}.receipt.json"))
            candidates.append((item, source, key, row))
            identities[key] += 1
            sources[PureWindowsPath(source)] += 1
        except (TypeError, ValueError) as error:
            row["reason"] = str(error)

    windows = None
    unavailable = None
    for item, source, key, row in candidates:
        try:
            if identities[key] != 1 or sources[PureWindowsPath(source)] != 1:
                raise _Blocked("duplicate manifest identity or source")
            if unavailable is not None:
                raise _Blocked(unavailable)
            if windows is None:
                try:
                    if os.name != "nt":
                        raise _Blocked("Windows is required")
                    windows = _Windows()
                    filesystem = windows.filesystem(Path(archive))
                    if filesystem not in {"exfat", "ntfs"}:
                        raise _Blocked(f"unsupported archive filesystem: {filesystem}")
                except (OSError, _Blocked) as error:
                    unavailable = f"archive unavailable: {error}"
                    raise _Blocked(unavailable) from error
                summary.update(filesystem=filesystem,
                               access="normal_dell_readback_no_persistent_acl" if filesystem == "exfat"
                               else "normal_dell_effective_acl_readback")
            row["status"] = _archive_one(windows, Path(archive), item, source, row, dry_run)
            if row["status"] == "archived":
                drives = summary["reclaimed_bytes_by_drive"]
                drives[source.drive] = drives.get(source.drive, 0) + item.size
        except (OSError, _Blocked) as error:
            row["reason"] = str(error)
    summary["counts"] = dict(Counter(row["status"] for row in summary["entries"]))
    return summary
