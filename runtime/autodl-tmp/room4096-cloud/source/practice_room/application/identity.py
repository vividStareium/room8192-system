"""Current-user protected room identity, separate from the room database.

The caller must hold the parent directory's cooperative ownership lock across
initialization/open and store operations, and supply the expected store, room
and origin from an independent trusted context. DPAPI does not defend against
malicious code running as the same account or rollback of the entire store.
"""

import base64
import ctypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile


class IdentityError(Exception):
    """Missing, invalid, mismatched or inaccessible identity."""


class UnsupportedPlatform(IdentityError):
    pass


@dataclass(frozen=True)
class RoomIdentity:
    store_id: str
    room_id: str
    origin: str
    auth_key: bytes = field(repr=False)
    token: str = field(repr=False)


_MAGIC = b'PRACTICE-ROOM-IDENTITY\x00\x01'
_MAX_SIZE = 65536
_FIELDS = frozenset(('version', 'store_id', 'room_id', 'origin', 'auth_key', 'token'))


def _bindings(store_id, room_id, origin):
    for value in (store_id, room_id, origin):
        if type(value) is not str or not value or len(value) > 2048:
            raise ValueError('identity bindings must be nonempty text')


def _dpapi(data, *, protect):
    if sys.platform != 'win32':
        raise UnsupportedPlatform('room identity requires Windows DPAPI CurrentUser')
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]

    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    func = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    func.argtypes = [ctypes.POINTER(Blob), ctypes.c_wchar_p if protect else ctypes.c_void_p,
                     ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                     wintypes.DWORD, ctypes.POINTER(Blob)]
    func.restype = wintypes.BOOL
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    out = Blob()
    try:
        # CRYPTPROTECT_UI_FORBIDDEN; omitting LOCAL_MACHINE selects CurrentUser.
        if not func(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(out)):
            raise IdentityError('Windows credential protection failed') from ctypes.WinError(ctypes.get_last_error())
        return ctypes.string_at(out.data, out.size)
    finally:
        ctypes.memset(buf, 0, len(buf))
        if out.data:
            try:
                if not protect:
                    ctypes.memset(out.data, 0, out.size)
            finally:
                kernel.LocalFree(out.data)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate identity field')
        result[key] = value
    return result


def initialize(path, *, store_id, room_id, origin):
    """Create one identity exclusively; never overwrite or repair an existing file.

    Publish only a completely flushed ciphertext using Windows' non-replacing
    rename. A crash may leave an ignored temporary file. No directories or
    permission rules are created. Python bytes/str copies of credentials cannot
    be reliably wiped; only the controllable native DPAPI buffers are cleared.
    """
    _bindings(store_id, room_id, origin)
    key = secrets.token_bytes(32)
    token = secrets.token_urlsafe(32)
    payload = dict(version=1, store_id=store_id, room_id=room_id, origin=origin,
                   auth_key=base64.b64encode(key).decode('ascii'), token=token)
    raw = json.dumps(payload, ensure_ascii=True, separators=(',', ':')).encode('ascii')
    encrypted = _MAGIC + _dpapi(raw, protect=True)
    target = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + target.name + '.', suffix='.tmp', dir=target.parent)
    published = False
    try:
        try:
            stream = os.fdopen(fd, 'wb')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            if stream.write(encrypted) != len(encrypted):
                raise OSError('incomplete identity write')
            stream.flush()
            os.fsync(stream.fileno())
        # On Windows os.rename fails if the destination already exists.
        os.rename(temporary, target)
        published = True
    finally:
        if not published and os.path.exists(temporary):
            os.unlink(temporary)
    return RoomIdentity(store_id, room_id, origin, key, token)


def open_identity(path, *, store_id, room_id, origin):
    """Open an existing identity and require exact bindings; never create one."""
    _bindings(store_id, room_id, origin)
    if sys.platform != 'win32':
        raise UnsupportedPlatform('room identity requires Windows DPAPI CurrentUser')
    try:
        with Path(path).open('rb') as stream:
            raw = stream.read(_MAX_SIZE + 1)
        if len(raw) > _MAX_SIZE or not raw.startswith(_MAGIC) or len(raw) == len(_MAGIC):
            raise ValueError('invalid identity envelope')
        data = json.loads(_dpapi(raw[len(_MAGIC):], protect=False).decode('ascii'),
                          object_pairs_hook=_unique_object)
        if type(data) is not dict or data.keys() != _FIELDS or type(data['version']) is not int or data['version'] != 1:
            raise ValueError('invalid identity metadata')
        if (data['store_id'], data['room_id'], data['origin']) != (store_id, room_id, origin):
            raise ValueError('identity binding mismatch')
        key = base64.b64decode(data['auth_key'], validate=True)
        token = data['token']
        if len(key) != 32 or type(token) is not str or len(token) != 43 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_' for c in token):
            raise ValueError('invalid identity credentials')
    except (OSError, ValueError, TypeError, UnicodeError, KeyError) as exc:
        raise IdentityError('identity unavailable or invalid') from exc
    return RoomIdentity(store_id, room_id, origin, key, token)
