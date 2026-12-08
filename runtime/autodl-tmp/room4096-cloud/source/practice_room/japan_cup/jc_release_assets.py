"""Provisional offline release asset gate. Validation alone grants no execution.

This deliberately does not launch a process, modify globals, install a backend,
or infer the unreleased native CLI. Integration must provide the real contract.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import stat

SCHEMA = 'jc-release-assets-candidate/v1'
_HEX = re.compile(r'^[0-9a-f]{64}$')
_REV = re.compile(r'^[0-9a-f]{40}$')
_REPARSE = 0x400
_MAX_DOCUMENT = 262144

class ReleaseError(ValueError):
    pass

def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ReleaseError('duplicate JSON key')
        out[key] = value
    return out

def _path(value):
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        raise ReleaseError('absolute path required')
    path = Path(value)
    if '..' in path.parts:
        raise ReleaseError('parent path forbidden')
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except OSError as exc:
            raise ReleaseError('missing path') from exc
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & _REPARSE:
            raise ReleaseError('links and reparse points forbidden')
    return path

def _regular(path):
    path = _path(str(path))
    if not path.is_file():
        raise ReleaseError('regular file required')
    return path

def file_stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
            getattr(info, 'st_file_attributes', 0))


def _hash_file(path, limit=None, *, stamps=None):
    path = _regular(path)
    try:
        before = path.stat()
        h = sha256()
        with path.open('rb') as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                if limit is not None and f.tell() > limit:
                    raise ReleaseError('document exceeds size limit')
        after = path.stat()
    except OSError as exc:
        raise ReleaseError('file unreadable') from exc
    current = file_stamp(after)
    if file_stamp(before) != current:
        raise ReleaseError('file changed while hashing')
    if stamps is not None:
        previous = stamps.setdefault(str(path), current)
        if previous != current:
            raise ReleaseError('file changed while verifying release')
    return h.hexdigest()

def _document(path):
    path = _regular(path)
    try:
        with path.open('rb') as f:
            data = f.read(_MAX_DOCUMENT + 1)
        if len(data) > _MAX_DOCUMENT:
            raise ReleaseError('document exceeds size limit')
        return json.loads(data, object_pairs_hook=_pairs), sha256(data).hexdigest()
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReleaseError('invalid JSON document') from exc

def _sha(value):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ReleaseError('lowercase SHA256 required')
    return value

@dataclass(frozen=True)
class VerifiedAssets:
    descriptor_sha256: str
    release_id: str
    engine_revision: str
    exe_path: str
    exe_sha256: str
    manifest_path: str
    manifest_sha256: str
    data_dir: str
    data_sha256: tuple

    @property
    def cache_namespace(self):
        # Includes descriptor SHA, so two releases never share a cache entry.
        return (self.descriptor_sha256, self.exe_sha256, self.manifest_sha256, self.data_sha256)

def verify_candidate(descriptor_path, expected_descriptor_sha256, *, stamps=None):
    """Check explicitly pinned candidate files, with no trusted default release.

    The schema is provisional. Success proves only these bytes matched these pins;
    it does not make a release eligible for training, execute a binary, or assert
    that the native executable actually consumes the supplied manifest/data.
    """
    expected = _sha(expected_descriptor_sha256)
    descriptor_path = _regular(descriptor_path)
    if _hash_file(descriptor_path, _MAX_DOCUMENT, stamps=stamps) != expected:
        raise ReleaseError('descriptor SHA mismatch')
    d, parsed_digest = _document(descriptor_path)
    if parsed_digest != expected:
        raise ReleaseError('descriptor changed during parsing')
    if type(d) is not dict or set(d) != {'schema','release_id','engine_revision','exe_path','exe_sha256',
                                          'manifest_path','manifest_sha256','data_dir'} or d['schema'] != SCHEMA:
        raise ReleaseError('unexpected descriptor schema')
    if not isinstance(d['release_id'], str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', d['release_id']):
        raise ReleaseError('invalid release id')
    if not isinstance(d['engine_revision'], str) or not _REV.fullmatch(d['engine_revision']):
        raise ReleaseError('invalid engine revision')
    exe = _regular(d['exe_path']); manifest = _regular(d['manifest_path']); data = _path(d['data_dir'])
    if not data.is_dir():
        raise ReleaseError('data directory required')
    exe_hash, manifest_hash = _sha(d['exe_sha256']), _sha(d['manifest_sha256'])
    if (_hash_file(exe, stamps=stamps) != exe_hash
            or _hash_file(manifest, _MAX_DOCUMENT, stamps=stamps) != manifest_hash):
        raise ReleaseError('exe or manifest SHA mismatch')
    m, parsed_manifest_digest = _document(manifest)
    if parsed_manifest_digest != manifest_hash:
        raise ReleaseError('manifest changed during parsing')
    if type(m) is not dict or m.get('engine_revision') != d['engine_revision'] or type(m.get('files')) is not dict:
        raise ReleaseError('manifest revision or file table invalid')
    files = m['files']
    if not {'master_sim.db', 'alpha_selected.json'} <= files.keys() or len(files) > 64:
        raise ReleaseError('manifest missing required data or too many files')
    hashes = []
    for name, digest in sorted(files.items()):
        if not isinstance(name, str) or '\\' in name or ':' in name:
            raise ReleaseError('unsafe manifest name')
        rel = PurePosixPath(name)
        if rel.is_absolute() or not rel.parts or any(part in ('.', '..') for part in rel.parts) or str(rel) != name:
            raise ReleaseError('unsafe manifest name')
        expected_data = _sha(digest)
        path = _regular(data.joinpath(*rel.parts))
        if not path.resolve().is_relative_to(data.resolve()):
            raise ReleaseError('data path escapes root')
        if _hash_file(path, stamps=stamps) != expected_data:
            raise ReleaseError('data SHA mismatch: ' + name)
        hashes.append((name, expected_data))
    # Catch descriptor/manifest changes that occurred during the file walk.
    if (_hash_file(descriptor_path, _MAX_DOCUMENT, stamps=stamps) != expected
            or _hash_file(manifest, _MAX_DOCUMENT, stamps=stamps) != manifest_hash):
        raise ReleaseError('release changed during verification')
    return VerifiedAssets(expected, d['release_id'], d['engine_revision'], str(exe), exe_hash,
                          str(manifest), manifest_hash, str(data), tuple(hashes))
