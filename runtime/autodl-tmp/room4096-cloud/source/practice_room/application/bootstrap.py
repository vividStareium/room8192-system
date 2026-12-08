"""Fail-closed Windows practice-room bootstrap under a cooperative owner lock.

The caller must supply an already verified, private, dedicated local directory;
this module is not a directory chooser, ACL validator, or network filesystem
detector. All cooperating processes must use RoomOwner. No files are repaired
or removed. Whole-directory rollback and hostile same-user writers are outside
this contract. The factory owns its DB connection and must close it on errors.
"""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys

from . import identity
from .ownership import RoomOwner
from .storage import SQLiteStore


class BootstrapError(RuntimeError):
    """The directory is incomplete, inconsistent, or does not match configuration."""


LOCK = '.practice-room-owner.lock'
INIT = 'initializing.marker'
MANIFEST = 'manifest.json'
IDENTITY = 'identity.bin'
DATABASE = 'room.sqlite3'
READY = 'ready.marker'
_INIT_BYTES = b'practice-room-initializing-v1\n'


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def _write_new(path, data):
    # An interrupted write is deliberately retained and rejected on next open.
    with path.open('xb') as stream:
        if stream.write(data) != len(data):
            raise OSError('short write')
        stream.flush()
        os.fsync(stream.fileno())


def _read(path, limit=4096):
    if not path.is_file() or path.is_symlink():
        raise BootstrapError('missing or unsafe bootstrap file')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise BootstrapError('oversized bootstrap file')
    return data


def _config(port, behavior_id, content_id):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('port must be fixed in 1..65535')
    for value in (behavior_id, content_id):
        if type(value) is not str or not value or len(value) > 512:
            raise ValueError('configuration identifiers must be nonempty text')
    return dict(origin=f'http://127.0.0.1:{port}', behavior_id=behavior_id, content_id=content_id)


def _manifest(raw, config):
    try:
        data = json.loads(raw.decode('ascii'))
        if (type(data) is not dict or set(data) != {'version', 'store_id', 'room_id', *config}
                or type(data['version']) is not int or data['version'] != 1
                or any(type(data[k]) is not type(v) or data[k] != v for k, v in config.items())
                or type(data['room_id']) is not str
                or not re.fullmatch('[0-9a-f]{64}', data['room_id'])
                or data['store_id'] != data['room_id'] or _canonical(data) != raw):
            raise ValueError('manifest mismatch')
        return data
    except (ValueError, TypeError, UnicodeError, KeyError) as exc:
        raise BootstrapError('invalid or mismatched manifest') from exc


def _public_id(data):
    return hashlib.sha256(b'practice-room-public-id-v1\0' + _canonical(data)).hexdigest()


@dataclass
class BootstrappedRoom:
    room: object
    origin: str
    public_id: str
    _owner: RoomOwner = field(repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self):
        if not self._closed:
            # If room.close fails, retain ownership: DB use may still be active.
            self.room.close()
            self._owner.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _check_local_path(path):
    # The caller verifies the local volume and ACL; reject UNC and every
    # existing reparse point before creating or opening the leaf directory.
    if not path.is_absolute() or str(path).startswith('\\\\'):
        raise BootstrapError('verified absolute local directory required')
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise BootstrapError('reparse points are not allowed')


def bootstrap(trusted_directory, *, port, behavior_id, content_id, factory, allow_init=False, storage_version=2):
    """Open or explicitly initialize a room, returning an owner-holding handle.

    factory.create/open(path, *, room_id, key, token, behavior_id, content_id)
    returns a room that owns and closes its DB; on exceptions it must close any
    opened connection. No token or key belongs in behavior/content identifiers.
    For explicit V3, factory.create/open additionally receive storage_version=3.
    V2 keeps its historical factory signature and manifest shape. No migration
    or version detection is performed.
    The factory must authenticate and validate its own room history on open.
    Callers must verify the local volume, dedicated directory and access controls,
    and must not rename it or its files while owned. Initialization requires a
    trusted existing parent and an exclusively created new leaf directory.
    """
    if type(storage_version) is not int or storage_version not in (2, 3):
        raise ValueError('storage_version must be 2 or 3')
    config = _config(port, behavior_id, content_id)
    if storage_version == 3:
        config['storage_version'] = 3
    version_options = {'schema_version': 3} if storage_version == 3 else {}
    factory_options = {'storage_version': 3} if storage_version == 3 else {}
    if type(allow_init) is not bool:
        raise ValueError('allow_init must be boolean')
    path = Path(trusted_directory)
    if sys.platform != 'win32':
        raise BootstrapError('Windows local directory required')
    _check_local_path(path)
    if allow_init:
        try:
            # No parents and no exist_ok: only this call can earn init authority.
            path.mkdir()
        except OSError as exc:
            raise BootstrapError('exclusive directory creation failed') from exc
        _check_local_path(path)
    elif not path.is_dir():
        raise BootstrapError('existing local directory required')
    owner = RoomOwner(path).acquire()
    room = None
    try:
        path = owner.directory
        names = {p.name for p in path.iterdir()} - {LOCK}
        initializing = allow_init
        if initializing:
            if names:
                raise BootstrapError('new directory is not empty')
            _write_new(path / INIT, _INIT_BYTES)
            room_id = secrets.token_hex(32)
            manifest = dict(version=1, store_id=room_id, room_id=room_id, **config)
            raw = _canonical(manifest)
            _write_new(path / MANIFEST, raw)
            ident = identity.initialize(path / IDENTITY, store_id=room_id, room_id=room_id, origin=config['origin'])
            operation = factory.create
        else:
            if names != {INIT, MANIFEST, IDENTITY, DATABASE, READY}:
                raise BootstrapError('incomplete or unexpected directory contents')
            if _read(path / INIT) != _INIT_BYTES:
                raise BootstrapError('invalid initialization marker')
            raw = _read(path / MANIFEST)
            manifest = _manifest(raw, config)
            if _read(path / READY) != hashlib.sha256(raw).hexdigest().encode('ascii') + b'\n':
                raise BootstrapError('invalid completion marker')
            _read(path / IDENTITY, 65536)
            if not (path / DATABASE).is_file() or (path / DATABASE).is_symlink():
                raise BootstrapError('missing or unsafe database')
            ident = identity.open_identity(path / IDENTITY, store_id=manifest['store_id'],
                                           room_id=manifest['room_id'], origin=config['origin'])
            # Verify selected storage identity independently before handing it to factory.
            with SQLiteStore.open_room(path / DATABASE, manifest['store_id'], **version_options):
                pass
            operation = factory.open
        room = operation(path / DATABASE, room_id=manifest['room_id'], key=ident.auth_key,
                         token=ident.token, behavior_id=behavior_id, content_id=content_id, **factory_options)
        # A successful factory must have opened a valid bound selected-version store.
        with SQLiteStore.open_room(path / DATABASE, manifest['store_id'], **version_options) as store:
            if store.latest() is None:
                raise BootstrapError('room creation did not commit initial state')
        if initializing:
            _write_new(path / '.ready.pending', hashlib.sha256(raw).hexdigest().encode('ascii') + b'\n')
            os.rename(path / '.ready.pending', path / READY)
        return BootstrappedRoom(room, config['origin'], _public_id(manifest), owner)
    except BaseException:
        if room is not None:
            try:
                room.close()
            except BaseException:
                # Keep the lock until process exit if room shutdown is uncertain.
                raise
        owner.close()
        raise
