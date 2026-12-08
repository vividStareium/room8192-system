"""Authenticated composition for V3 training payloads (offline only).

Use a private, externally managed >=32 byte key and a V3 RoomSQLiteStore whose
storage_id equals record.room_id. stage() commits one raw payload and its signed
manifest in the *same* SQLite commit. The reference ID is also its commit ID.
publish() authenticates and reads every referenced staged payload in one strict
transaction, checks the job semantics, then commits a signed final record with
no payload. Only read_final() returns a published record. Staged objects are not
published records; abandoned stages require a separate retention policy.

Caller owns job revision/CAS, single-writer ownership, trusted execution,
key management, rollback protection and integration with the room checkpoint.
No scheduling, game operations, database migration, or model execution occurs.
A matching HMAC does not prove training happened or protect against restoring an
older valid database. Never put the key in SQLite. Memory use is O(payload size).
"""
import hashlib
import hmac
import io
import json

from . import training_job_record as job, training_payload as wire
from practice_room.policies import training_checkpoint as tc

STAGE = 'training-blob-stage/v1'
FINAL = 'training-blob-final/v1'
_FIELDS = ('initial', 'checkpoint', 'model', 'report')
_TYPES = {'initial': 'initial_model', 'checkpoint': 'checkpoint', 'model': 'model', 'report': 'report'}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _sign(body, key):
    wire._key(key)
    mac = hmac.new(key, b'training-blob-store/v1\0' + _json(body), hashlib.sha256).hexdigest()
    return _json({'body': body, 'mac': mac})


def _open(data, key):
    wire._key(key)
    if type(data) is not bytes or len(data) > 256 * 1024:
        raise ValueError('invalid authenticated envelope')
    try:
        envelope = json.loads(data.decode('ascii'), object_pairs_hook=wire._pairs)
        if type(envelope) is not dict or set(envelope) != {'body', 'mac'} or type(envelope['mac']) is not str:
            raise ValueError('invalid authenticated envelope')
        expected = hmac.new(key, b'training-blob-store/v1\0' + _json(envelope['body']), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, envelope['mac']):
            raise ValueError('authentication failed')
        return envelope['body']
    except (UnicodeError, json.JSONDecodeError, TypeError, RecursionError) as exc:
        raise ValueError('invalid authenticated envelope') from exc


def _binding(store, record):
    job.validate(record)
    if store.schema_version != 3 or store.storage_id != record['room_id']:
        raise ValueError('wrong storage identity or schema')
    return {k: record[k] for k in ('room_id', 'game_id', 'job_id', 'environment', 'config')}


def stage(store, *, record, kind, ref, data, key, expected, _fault=None):
    """Atomically stage raw bytes; return a training_job_record reference.

    ref is a unique, caller-chosen commit ID. Retry with identical arguments is
    idempotent per V3 commit rules. A stage is not a completed job publication.
    """
    binding = _binding(store, record)
    if kind not in _TYPES.values() or type(data) is not bytes or len(data) > wire.MAX_BYTES:
        raise ValueError('invalid payload type or size')
    reference = job.reference(ref, kind, data, room_id=record['room_id'], game_id=record['game_id'], job_id=record['job_id'])
    wire_type = 'report' if kind == 'report' else 'checkpoint'
    manifest = wire.prepare(io.BytesIO(data), room_id=record['room_id'], job_id=record['job_id'],
                            payload_type=wire_type, key=key, put_chunk=lambda _i, _b: None)
    body = dict(format=STAGE, binding=binding, reference=reference, manifest=manifest.decode('ascii'), commit_id=ref)
    store.commit(expected=expected, commit_id=ref, game_id=record['game_id'], checkpoint=_sign(body, key),
                 journal=(), kind=STAGE, request_id=ref, request=b'', result=b'',
                 payload=(record['job_id'], kind, ref, data), _fault=_fault)
    return reference


def _read(store, record, reference, key):
    binding = _binding(store, record)
    if type(reference) is not dict or reference.get('type') not in _TYPES.values():
        raise ValueError('invalid reference')
    job._ref(reference, reference['type'], record)
    item = store.get(reference['ref'])
    if item is None or item.kind != STAGE or item.game_id != record['game_id'] or item.request_id != item.commit_id or item.request != b'' or item.result != b'' or item.journal:
        raise ValueError('staged commit missing or invalid')
    body = _open(item.checkpoint, key)
    if type(body) is not dict or set(body) != {'format', 'binding', 'reference', 'manifest', 'commit_id'} or body['format'] != STAGE or body['binding'] != binding or body['reference'] != reference or body['commit_id'] != item.commit_id:
        raise ValueError('staged binding mismatch')
    data = store.read_payload(game_id=record['game_id'], job_id=record['job_id'], payload_type=reference['type'], ref=reference['ref'])
    job._bytes(reference, data, reference['type'])
    if type(body['manifest']) is not str:
        raise ValueError('invalid manifest')
    chunks = ((i, data[start:start + wire.CHUNK_SIZE]) for i, start in enumerate(range(0, len(data), wire.CHUNK_SIZE)))
    wire.verify_chunks(body['manifest'].encode('ascii'), chunks, room_id=record['room_id'], job_id=record['job_id'],
                       payload_type='report' if reference['type'] == 'report' else 'checkpoint', key=key, put_chunk=lambda _i, _b: None)
    return data


def read_payload(store, *, record, reference, key):
    """Read an authenticated staged reference in one locked SQLite snapshot."""
    result, _ = store.strict_transaction(None, lambda s: _read(s, record, reference, key))
    return result


def _verify_record(store, record, key, *, archive=False):
    # Only authenticated read paths select archive decoding. Publication retains
    # current-environment checks and shares every other semantic validator.
    decoder = tc._decode_archive if archive else tc.decode
    _binding(store, record)
    data = {field: _read(store, record, record[field], key) if record[field] is not None else None for field in _FIELDS}
    job.verify_initial(record, data['initial'])
    if data['checkpoint'] is not None:
        episode, _ = job._verify_checkpoint(record, record['checkpoint'], data['checkpoint'], decoder)
        if episode != record['episode']:
            raise ValueError('checkpoint progress mismatch')
    if record['phase'] == 'completed':
        previous = dict(record, phase='running', revision=record['revision'] - 1, model=None, report=None)
        checked = job._complete(previous, checkpoint_bytes=data['checkpoint'], model_ref=record['model'], model_bytes=data['model'],
                                report_ref=record['report'], report_bytes=data['report'], initial_bytes=data['initial'], decoder=decoder)
        if checked != record:
            raise ValueError('completed job mismatch')


def publish(store, *, record, commit_id, key, expected, _fault=None):
    """Verify all referenced stages and atomically commit one final record.

    Caller must authenticate the preceding job record and enforce revision and
    transition CAS; expected is the global V3 sequence, not a job revision.
    """
    _binding(store, record)
    job._id(commit_id)
    body = dict(format=FINAL, binding=_binding(store, record), commit_id=commit_id, record=record,
                staged_ids=[record[field]['ref'] for field in _FIELDS if record[field] is not None])
    signed = _sign(body, key)
    def transaction(s):
        tc._require_current_environment(record['environment'])
        _verify_record(s, record, key)
        return s.commit(expected=expected, commit_id=commit_id, game_id=record['game_id'], checkpoint=signed,
                        journal=(), kind=FINAL, request_id=commit_id, request=b'', result=b'', _fault=_fault)
    result, _ = store.strict_transaction(None, transaction)
    return result


def read_final(store, *, commit_id, room_id, game_id, job_id, environment, config, key):
    """Fetch a final record and revalidate its owner, stages and raw bytes."""
    def transaction(s):
        item = s.get(commit_id)
        if item is None or item.kind != FINAL or item.commit_id != commit_id or item.game_id != game_id or item.request_id != commit_id or item.request != b'' or item.result != b'' or item.journal:
            raise ValueError('final commit missing or invalid')
        body = _open(item.checkpoint, key)
        if type(body) is not dict or set(body) != {'format', 'binding', 'commit_id', 'record', 'staged_ids'} or body['format'] != FINAL or body['commit_id'] != commit_id:
            raise ValueError('invalid final envelope')
        record = body['record']
        binding = _binding(s, record)
        if binding != dict(room_id=room_id, game_id=game_id, job_id=job_id, environment=environment, config=config) or body['binding'] != binding:
            raise ValueError('final binding mismatch')
        if body['staged_ids'] != [record[field]['ref'] for field in _FIELDS if record[field] is not None]:
            raise ValueError('final stage list mismatch')
        _verify_record(s, record, key, archive=True)
        return record
    result, _ = store.strict_transaction(None, transaction)
    return result

# v2 finals carry enough authenticated information to rederive every transition.
# The v1 public functions above remain explicitly legacy and do not enforce CAS.
FINAL_V2 = 'training-blob-final/v2'


def _derive(store, previous, record, transition, key, *, archive=False):
    """Rebuild a typed transition using authenticated staged bytes."""
    decoder = tc._decode_archive if archive else tc.decode
    if transition == 'create':
        if previous is not None:
            raise ValueError('create requires no previous final')
        initial = _read(store, record, record['initial'], key) if record['initial'] else None
        return job.create(room_id=record['room_id'], game_id=record['game_id'], job_id=record['job_id'],
                          environment=record['environment'], config=record['config'],
                          initial=record['initial'], initial_bytes=initial)
    if previous is None or _binding(store, previous) != _binding(store, record):
        raise ValueError('previous final binding mismatch')
    if transition == 'start':
        return job.start(previous)
    if transition == 'checkpoint':
        return job._commit_checkpoint(previous, record['checkpoint'], _read(store, record, record['checkpoint'], key), decoder)
    if transition == 'fail':
        return job.fail(previous, record['failure'])
    if transition == 'resume':
        initial = _read(store, previous, previous['initial'], key) if previous['initial'] else None
        checkpoint = _read(store, previous, previous['checkpoint'], key) if previous['checkpoint'] else None
        return job._resume(previous, checkpoint, initial_bytes=initial, decoder=decoder)
    if transition == 'complete':
        initial = _read(store, previous, previous['initial'], key) if previous['initial'] else None
        return job._complete(previous, checkpoint_bytes=_read(store, previous, previous['checkpoint'], key),
                            model_ref=record['model'], model_bytes=_read(store, record, record['model'], key),
                            report_ref=record['report'], report_bytes=_read(store, record, record['report'], key),
                            initial_bytes=initial, decoder=decoder)
    raise ValueError('unsupported typed transition')


def _authenticate_v2(store, commit_id, binding, key):
    # The requested final must exist; only a predecessor may be None.
    job._id(commit_id)
    # Iterative traversal avoids recursion limits and rejects cycles/forward links.
    chain, seen = [], set()
    current = commit_id
    while current is not None:
        job._id(current)
        if current in seen:
            raise ValueError('cyclic final chain')
        seen.add(current)
        item = store.get(current)
        if (item is None or item.kind != FINAL_V2 or item.commit_id != current or
                item.game_id != binding['game_id'] or item.request_id != current or
                item.request != b'' or item.result != b'' or item.journal):
            raise ValueError('final commit missing or invalid')
        body = _open(item.checkpoint, key)
        fields = {'format', 'binding', 'commit_id', 'record', 'staged_ids',
                  'previous_final', 'expected_revision', 'transition'}
        if (type(body) is not dict or set(body) != fields or body['format'] != FINAL_V2 or
                body['commit_id'] != current or body['binding'] != binding or
                _binding(store, body['record']) != binding or
                body['staged_ids'] != [body['record'][f]['ref'] for f in _FIELDS if body['record'][f] is not None]):
            raise ValueError('invalid final envelope')
        if chain and item.sequence >= chain[-1][0].sequence:
            raise ValueError('final chain order mismatch')
        chain.append((item, body))
        current = body['previous_final']
    previous = None
    for _, body in reversed(chain):
        expected = None if previous is None else previous['revision']
        if type(body['expected_revision']) is not type(expected) or body['expected_revision'] != expected:
            raise ValueError('expected job revision mismatch')
        record = body['record']
        _verify_record(store, record, key, archive=True)
        if (_derive(store, previous, record, body['transition'], key, archive=True) != record or
                (previous is not None and record['revision'] != previous['revision'] + 1)):
            raise ValueError('typed transition mismatch')
        previous = record
    return previous


import threading

_scope = threading.local()


class _Transaction:
    """Callback-scoped capability; trusted callers must not introspect internals."""
    def __init__(self, store):
        import threading
        if getattr(_scope, 'store', None) is not store:
            raise RuntimeError('capability requires controlled strict callback')
        self.__store = store
        self.__thread = threading.get_ident()
        self.__active = True

    def __check(self):
        import threading
        if (not self.__active or threading.get_ident() != self.__thread or
                getattr(_scope, 'capability', None) is not self):
            raise RuntimeError('training transaction capability is inactive')
        return self.__store

    def _close(self):
        self.__active = False
        self.__store = None

    def stage(self, **kwargs):
        return stage(self.__check(), **kwargs)

    def read(self, *, record, reference, key):
        return _read(self.__check(), record, reference, key)

    def authenticate(self, *, commit_id, room_id, game_id, job_id, environment, config, key):
        binding = dict(room_id=room_id, game_id=game_id, job_id=job_id, environment=environment, config=config)
        return _authenticate_v2(self.__check(), commit_id, binding, key)

    def final(self, *, record, commit_id, key, expected, previous_final, expected_revision, transition):
        store = self.__check()
        binding = _binding(store, record)
        # Only an explicit abandonment of the authenticated empty job below
        # may be published with a historical environment.
        abandon = (transition == 'fail' and previous_final is not None and
                   record['episode'] == 0 and record['checkpoint'] is None and
                   record['failure'] == job.ABANDONED_FAILURE)
        if not abandon:
            tc._require_current_environment(record['environment'])
        job._id(commit_id)
        if previous_final is None:
            previous = None
        else:
            previous = _authenticate_v2(store, previous_final, binding, key)
        actual = None if previous is None else previous['revision']
        if type(expected_revision) is not type(actual) or expected_revision != actual:
            raise ValueError('expected job revision mismatch')
        _verify_record(store, record, key)
        if _derive(store, previous, record, transition, key) != record or (previous is not None and record['revision'] != actual + 1):
            raise ValueError('typed transition mismatch')
        if abandon:
            # Derivation has proved the predecessor was running at episode 0
            # with no checkpoint. A later final for that job supersedes it.
            for item in store.history(after=store.get(previous_final).sequence):
                if (item.kind in (FINAL, FINAL_V2) and
                        _open(item.checkpoint, key)['binding']['job_id'] == record['job_id']):
                    raise ValueError('latest job final changed')
        body = dict(format=FINAL_V2, binding=binding, commit_id=commit_id, record=record,
                    staged_ids=[record[f]['ref'] for f in _FIELDS if record[f] is not None],
                    previous_final=previous_final, expected_revision=expected_revision, transition=transition)
        return store.commit(expected=expected, commit_id=commit_id, game_id=record['game_id'],
                            checkpoint=_sign(body, key), journal=(), kind=FINAL_V2,
                            request_id=commit_id, request=b'', result=b'')


def strict_training_transaction(store, lease, callback):
    """Run callback(store, capability) in one strict transaction; result is provisional until return.

    Integrators must route their owning strict transaction through this wrapper;
    there is no public storage accessor for safely adopting an existing callback.
    The room still owns latest-final CAS, single-writer ownership and publication of
    in-memory state only after this function returns successfully. This is an API
    misuse guard for trusted callers, not a Python introspection security boundary.
    """
    if not callable(callback):
        raise TypeError('callback must be callable')
    if getattr(_scope, 'capability', None) is not None:
        raise RuntimeError('nested training transaction is not supported')
    def controlled(s):
        _scope.store = s
        capability = _Transaction(s)
        _scope.capability = capability
        try:
            return callback(s, capability)
        finally:
            capability._close()
            _scope.capability = None
            _scope.store = None
    return store.strict_transaction(lease, controlled)
