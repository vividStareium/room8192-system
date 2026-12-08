"""Authenticated, bounded P3 checkpoint envelope; this module does not restore a room.

Example (caller holds its own consistent snapshot/commit lock)::

    blob = seal_checkpoint(key, room_id='r', game_id='g', commit=1,
        behavior_id='engine/v1', content_id='content/v1',
        journal_header_sha256='0'*64, journal_tail_sha256='1'*64,
        ledger_sha256='2'*64, state=fields, game_rng=game_rng.getstate(),
        auto_rng=auto_rng.getstate(), history=history)
    checked = open_checkpoint(blob, key, room_id='r', game_id='g', commit=1,
        behavior_id='engine/v1', content_id='content/v1')

Persist the exact blob and a separate durable secret key. References are
caller-supplied digests, not verified journal/ledger contents. Consumers must
verify those references and validate/restore state against their own contract.
A valid old envelope is still valid: HMAC alone cannot prevent whole-store
rollback. This format neither accepts legacy traces nor uses HTTP credentials.
"""

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass

from .codec import decode_value, encode_value

SCHEMA = 'practice-room-checkpoint/v1'
MAX_BYTES = 8 * 1024 * 1024
MAX_DEPTH = 64
MAX_NODES = 200000
MAX_STRING = 1024 * 1024
MAX_INTEGER_BITS = 4096
_HASH = re.compile(r'[0-9a-f]{64}\Z')
_FIELDS = frozenset(('schema', 'room_id', 'game_id', 'commit', 'behavior_id',
                     'content_id', 'journal_header_sha256', 'journal_tail_sha256',
                     'ledger_sha256', 'state', 'game_rng', 'auto_rng', 'history'))


def _bounded(value):
    """Bound values before encoding and after parsing, including mapping keys."""
    remaining = MAX_NODES
    string_bytes = 0
    active = set()

    def visit(item, depth):
        nonlocal remaining, string_bytes
        remaining -= 1
        if remaining < 0 or depth > MAX_DEPTH:
            raise ValueError('checkpoint structure exceeds limits')
        kind = type(item)
        if item is None or kind is bool:
            return
        if kind is int:
            if item.bit_length() > MAX_INTEGER_BITS:
                raise ValueError('integer exceeds limit')
            return
        if kind is float:
            if not math.isfinite(item):
                raise ValueError('non-finite number')
            return
        if kind is str:
            if len(item) > MAX_STRING:
                raise ValueError('string exceeds limit')
            try:
                string_bytes += len(item.encode('utf-8'))
            except UnicodeEncodeError as exc:
                raise ValueError('invalid Unicode') from exc
            if string_bytes > MAX_BYTES:
                raise ValueError('checkpoint strings exceed size limit')
            return
        if kind not in (dict, list, tuple, set, frozenset):
            raise ValueError('unsupported checkpoint value')
        ident = id(item)
        if ident in active:
            raise ValueError('cyclic checkpoint value')
        active.add(ident)
        try:
            if kind is dict:
                for key, val in item.items():
                    visit(key, depth + 1)
                    visit(val, depth + 1)
            else:
                for val in item:
                    visit(val, depth + 1)
        finally:
            active.remove(ident)
    visit(value, 0)


def _key(key):
    if type(key) is not bytes or not 32 <= len(key) <= 1024:
        raise ValueError('a separate persistent key of 32..1024 bytes is required')


def _identity(value):
    if type(value) is not str or not value or len(value) > 256:
        raise ValueError('invalid identity')


def _metadata(payload):
    if type(payload) is not dict or set(payload) != _FIELDS or payload['schema'] != SCHEMA:
        raise ValueError('invalid checkpoint schema or fields')
    for field in ('room_id', 'game_id', 'behavior_id', 'content_id'):
        _identity(payload[field])
    if type(payload['commit']) is not int or not 0 <= payload['commit'] < 2**63:
        raise ValueError('invalid commit sequence')
    for field in ('journal_header_sha256', 'journal_tail_sha256', 'ledger_sha256'):
        if type(payload[field]) is not str or not _HASH.fullmatch(payload[field]):
            raise ValueError('invalid reference digest')


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result


def _constant(value):
    raise ValueError('non-finite number')


@dataclass(frozen=True)
class CheckedCheckpoint:
    """Authenticated original bytes and detached decoded payload; no restore implied."""
    original_bytes: bytes
    payload: dict


def seal_checkpoint(key, *, room_id, game_id, commit, behavior_id, content_id,
                    journal_header_sha256, journal_tail_sha256, ledger_sha256,
                    state, game_rng, auto_rng, history):
    _key(key)
    if type(state) is not dict or type(game_rng) is not tuple or type(auto_rng) is not tuple or type(history) not in (dict, list):
        raise ValueError('state, dual RNG and history are required')
    payload = dict(schema=SCHEMA, room_id=room_id, game_id=game_id, commit=commit,
                   behavior_id=behavior_id, content_id=content_id,
                   journal_header_sha256=journal_header_sha256,
                   journal_tail_sha256=journal_tail_sha256, ledger_sha256=ledger_sha256,
                   state=state, game_rng=game_rng, auto_rng=auto_rng, history=history)
    _metadata(payload)
    _bounded(payload)
    encoded = {name: encode_value(value) if name in ('state', 'game_rng', 'auto_rng', 'history') else value
               for name, value in payload.items()}
    _bounded(encoded)
    signed = _json(encoded)
    tag = hmac.new(key, signed, hashlib.sha256).hexdigest()
    blob = _json({'payload': encoded, 'hmac_sha256': tag})
    if len(blob) > MAX_BYTES:
        raise ValueError('checkpoint exceeds size limit')
    return blob


def open_checkpoint(blob, key, *, room_id, game_id, commit, behavior_id, content_id):
    _key(key)
    if type(blob) is not bytes or not 0 < len(blob) <= MAX_BYTES:
        raise ValueError('invalid checkpoint size or type')
    try:
        envelope = json.loads(blob.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_constant)
        _bounded(envelope)
        if type(envelope) is not dict or set(envelope) != {'payload', 'hmac_sha256'}:
            raise ValueError('invalid envelope')
        payload, tag = envelope['payload'], envelope['hmac_sha256']
        _metadata(payload)
        if type(tag) is not str or not _HASH.fullmatch(tag):
            raise ValueError('invalid authentication tag')
        if not hmac.compare_digest(tag, hmac.new(key, _json(payload), hashlib.sha256).hexdigest()):
            raise ValueError('checkpoint authentication failed')
        if _json(envelope) != blob:
            raise ValueError('noncanonical checkpoint bytes')
        expected = dict(room_id=room_id, game_id=game_id, commit=commit,
                        behavior_id=behavior_id, content_id=content_id)
        for field, value in expected.items():
            if field == 'commit':
                if type(value) is not int or not 0 <= value < 2**63:
                    raise ValueError('invalid expected commit')
            else:
                _identity(value)
            if type(value) is not type(payload[field]) or value != payload[field]:
                raise ValueError('checkpoint identity mismatch')
        result = dict(payload)
        for field in ('state', 'game_rng', 'auto_rng', 'history'):
            result[field] = decode_value(payload[field])
        _bounded(result)
        if type(result['state']) is not dict or type(result['game_rng']) is not tuple or type(result['auto_rng']) is not tuple or type(result['history']) not in (dict, list):
            raise ValueError('incomplete checkpoint')
        return CheckedCheckpoint(blob, result)
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError, TypeError) as exc:
        raise ValueError('invalid checkpoint') from exc
