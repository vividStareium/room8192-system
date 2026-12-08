"""Candidate-only offline Room persistence; no server or ownership integration.

The caller must provide an exclusive database and private stable key/token.  The
checkpoint authenticates but does not encrypt its contents. Whole-store rollback
requires an external monotonic anchor and is outside this adapter's contract.
"""
import copy
import hashlib
import hmac
import json
import random
import secrets
import threading

from practice_journal import AuthenticatedJournalBytes, PracticeJournal
from practice_room.application.room_record import snapshot_room, decode_room_record, require_configuration_version
from practice_room.application.session import Room, PRACTICE_JOURNAL_MAX_BYTES
from practice_room.application.storage import SQLiteStore, Commit
from practice_room.core.restore import capture_practice, restore_practice
from practice_room.content import load_content, DEFAULT_CONTENT_DIR
from practice_room.journal.checkpoint import seal_checkpoint, open_checkpoint
from practice_room.policies.checkpoint import encode_checkpoint
from practice_room.application.room_model_record import encode_model_record, decode_model_record
from train_demo import TinyPolicy
from practice_room.policies.training_checkpoint import content_identity


_DEFAULT_CONFIGURATION = object()


def _require_behavior(configuration_version, episode_behavior):
    if episode_behavior is not None:
        from practice_room.unified_config import IDENTITY, require_episode_behavior
        if configuration_version != 3:
            raise ValueError('episode behavior requires configuration 3')
        require_episode_behavior(episode_behavior, IDENTITY)


def _require_contract(storage_version, configuration_version, episode_behavior, behavior_id, content_id):
    # Keep custom legacy IDs supported by the original adapter API. Reserved
    # product contracts (and every new behavior) must match before opening SQLite.
    if episode_behavior is not None or any(
            type(value) is str and value.startswith('practice-durable-')
            for value in (behavior_id, content_id)):
        from durable_serve import identifiers
        if (behavior_id, content_id) != identifiers(
                storage_version, configuration_version, episode_behavior=episode_behavior):
            raise ValueError('owner behavior and archive contract differ')


def _require_room_behavior(room, episode_behavior):
    """Compare owner expectations; never select a version from a candidate."""
    if type(room.configuration_version) is not int or room.configuration_version not in (1, 2, 3):
        raise ValueError('invalid room configuration')
    _require_behavior(room.configuration_version, episode_behavior)
    if getattr(room, '_episode_behavior', None) != episode_behavior:
        raise ValueError('room episode behavior differs from owner')
    snapshot = room.game.runtime_config_snapshot()
    if type(snapshot) is not dict:
        raise ValueError('missing full runtime snapshot')
    if episode_behavior is None:
        if 'episode_behavior' in snapshot:
            raise ValueError('legacy room cannot accept a versioned snapshot')
    elif (type(snapshot.get('episode_behavior')) is not str
          or snapshot['episode_behavior'] != episode_behavior):
        raise ValueError('snapshot episode behavior differs from owner')


def _storage_configuration(storage_version, configuration_version):
    if configuration_version is _DEFAULT_CONFIGURATION:
        return 3 if storage_version == 3 else 1
    if (type(configuration_version) is not int or configuration_version not in (1, 2, 3)
            or configuration_version >= 2 and storage_version != 3):
        raise ValueError('configuration version 2 requires V3 storage')
    return configuration_version


class CommitUncertain(RuntimeError):
    """The adapter is stopped; inspect commit_id and reopen, never replay input."""
    def __init__(self, commit_id, observed):
        super().__init__('commit outcome requires inspection; adapter stopped')
        self.commit_id, self.observed = commit_id, observed


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def _ledger_extend(h, item):
    for value in (str(item.sequence).encode(), item.commit_id.encode(), item.game_id.encode(),
                  item.checkpoint, item.kind.encode(), item.request_id.encode(), item.request,
                  item.result, *item.journal):
        h.update(len(value).to_bytes(8, 'big')); h.update(value)


def _ledger(items):
    h = hashlib.sha256(b'durable-room-history-v1')
    for item in items:
        _ledger_extend(h, item)
    return h.hexdigest()


def _refs(header, records):
    history = tuple((i, _sha(raw)) for i, raw in enumerate(records, 1))
    return history, _sha(header), _sha(_json(history))


def _evidence(header, records):
    history, _, _ = _refs(header, records)
    return AuthenticatedJournalBytes(header, records, history)


def _model_record(room):
    # Explicit domains retain an independently pinned default policy for reset.
    if room.configuration_version == 3:
        if getattr(room, '_legacy_model', None) is not None:
            raise ValueError('configuration 3 cannot retain an inactive legacy model')
        return encode_model_record(room.model, room.game.content_identity)
    if type(room.model) is not TinyPolicy:
        legacy = getattr(room, '_legacy_model', None)
        if legacy is None:
            raise ValueError('explicit room missing inactive legacy model')
        return encode_model_record(room.model, room.game.content_identity,
            inactive_legacy_model=legacy, legacy_identity=content_identity())
    # Retain the old v3 wire representation and its strict identity validation.
    return encode_checkpoint(room.model, room.game.content_identity).hex()


def _install_model(room, record):
    # Do not derive the inactive identity from serialized input or from the story.
    has_inactive = type(record) is dict and record.get('inactive_legacy') is not None
    if room.configuration_version == 3 and (
            has_inactive or getattr(room, '_legacy_model', None) is not None):
        raise ValueError('configuration 3 cannot install an inactive legacy model')
    model, legacy = decode_model_record(record, room.game.content_identity,
        legacy_identity=content_identity() if has_inactive else None)
    if room.configuration_version == 3 and legacy is not None:
        raise ValueError('configuration 3 cannot install an inactive legacy model')
    if type(model) is not TinyPolicy and legacy is None and room.configuration_version != 3:
        raise ValueError('explicit room missing inactive legacy model')
    room.model = model
    if legacy is not None:
        room._legacy_model = legacy


def _restore_game(material, game_id, *, expected_episode_behavior=None):
    # Only named built-in selections are admitted as explicit content.
    # restore_practice compares the entire resolved configuration with the record.
    selection = material.get('selection') if type(material) is dict else None
    if (type(selection) is dict and selection.get('implicit_default') is False
            and selection.get('preset_id') == 'chrono-stories-practice-v1'):
        return restore_practice(material, game_id=game_id, content=load_content(),
                                expected_episode_behavior=expected_episode_behavior)
    if (type(selection) is dict and selection.get('implicit_default') is False
            and selection.get('preset_id') == 'island-rules-practice-v1'):
        return restore_practice(material, game_id=game_id,
            content=load_content(DEFAULT_CONTENT_DIR.parent / 'content-island-rules'),
            expected_episode_behavior=expected_episode_behavior)
    if (type(selection) is dict and selection.get('implicit_default') is False
            and selection.get('preset_id') == 'island-unified-all-enabled-v1'):
        return restore_practice(material, game_id=game_id,
            content=load_content(DEFAULT_CONTENT_DIR.parent / 'content-unified'),
            expected_episode_behavior=expected_episode_behavior)
    return restore_practice(material, game_id=game_id,
                            expected_episode_behavior=expected_episode_behavior)


def _clone(room, *, expected_episode_behavior=None):
    # Explicit projection avoids copying lock, DB, and shared live objects.
    _require_room_behavior(room, expected_episode_behavior)
    record = decode_room_record(snapshot_room(room),
        configuration_version=getattr(room, 'configuration_version', 2),
        episode_behavior=expected_episode_behavior)
    game = _restore_game(capture_practice(room.game, game_id=room.game_id), room.game_id,
                         expected_episode_behavior=expected_episode_behavior)
    header, records = room.journal.export_parts()
    journal = PracticeJournal.restore_authenticated(game, game_id=room.game_id,
        verify_checkpoint=lambda: _evidence(header, records), max_bytes=PRACTICE_JOURNAL_MAX_BYTES)
    other = Room.__new__(Room)
    other.lock = threading.RLock()
    other.configuration_version = getattr(room, 'configuration_version', 2)
    other._episode_behavior = expected_episode_behavior
    for field in ('game_id', 'state_revision', 'auto_considered', 'skill_purchases',
                  'plan_submissions', 'race_actions', 'evolution_actions', 'training_jobs',
                  'progress', 'report', 'report_job_id'):
        setattr(other, field, record[field])
    other.started_at = None
    other.auto_rng = random.Random(); other.auto_rng.setstate(record['auto_rng'])
    other.game, other.journal, other.token = game, journal, room.token
    _install_model(other, _model_record(room))
    _require_room_behavior(other, expected_episode_behavior)
    return other


class DurableRoom:
    """Exclusive, offline adapter. dispatch matches Room.dispatch for non-training routes."""
    _TRAINING = frozenset(('/api/train', '/api/train-resolve', '/api/training-episode'))
    _QUERIES = frozenset(('/api/state', '/api/trace', '/api/trace-export',
                          '/api/presentation-zh',
                          '/api/history-zh',
                          '/api/skill-purchase-status', '/api/plan-status',
                          '/api/race-status', '/api/evolution-status'))

    def __init__(self, store, *, room_id, key, token, behavior_id, content_id,
                 configuration_version=1, episode_behavior=None):
        if type(token) is not str or len(token) < 16:
            raise ValueError('caller must supply a stable private token')
        if type(key) is not bytes or not 32 <= len(key) <= 1024:
            raise ValueError('caller must supply a private checkpoint key')
        self.store, self.room_id, self.key, self.token = store, room_id, key, token
        self.behavior_id, self.content_id = behavior_id, content_id
        if (type(configuration_version) is not int or configuration_version not in (1, 2, 3)
                or configuration_version >= 2 and store.schema_version != 3):
            raise ValueError('configuration version 2 requires V3 storage')
        self.configuration_version = configuration_version
        _require_behavior(configuration_version, episode_behavior)
        _require_contract(store.schema_version, configuration_version, episode_behavior, behavior_id, content_id)
        self._episode_behavior = episode_behavior
        self.lock = threading.RLock()
        self.stopped = False
        self.room = None
        self._uncommitted_candidate = None
        self.sequence = 0
        self.pending = None
        self._lease = None
        self._items = ()
        self._ledger_prefix = hashlib.sha256(b'durable-room-history-v1')
        self._lifecycle = (None, set(), set(), None)
        self._operations = {}
        self._training_records = {}
        self._training_active = None
        self._last_training_job = None

    @classmethod
    def create(cls, path, *, room_id, key, token, behavior_id, content_id, storage_version=2,
               configuration_version=_DEFAULT_CONFIGURATION, episode_behavior=None):
        configuration_version = _storage_configuration(storage_version, configuration_version)
        _require_behavior(configuration_version, episode_behavior)
        _require_contract(storage_version, configuration_version, episode_behavior, behavior_id, content_id)
        store = SQLiteStore.create_room(path, room_id, schema_version=storage_version)
        try:
            obj = cls(store, room_id=room_id, key=key, token=token,
                      behavior_id=behavior_id, content_id=content_id,
                      configuration_version=configuration_version, episode_behavior=episode_behavior)
            room = Room(configuration_version=configuration_version, episode_behavior=episode_behavior)
            room.token = token
            obj._commit(room, (), 'create', b'create', b'created')
            return obj
        except BaseException:
            store.close(); raise

    @classmethod
    def open(cls, path, *, room_id, key, token, behavior_id, content_id, storage_version=2,
             configuration_version=_DEFAULT_CONFIGURATION, episode_behavior=None):
        configuration_version = _storage_configuration(storage_version, configuration_version)
        _require_behavior(configuration_version, episode_behavior)
        _require_contract(storage_version, configuration_version, episode_behavior, behavior_id, content_id)
        store = SQLiteStore.open_room(path, room_id, schema_version=storage_version)
        try:
            obj = cls(store, room_id=room_id, key=key, token=token,
                      behavior_id=behavior_id, content_id=content_id,
                      configuration_version=configuration_version, episode_behavior=episode_behavior)
            from practice_room.application.durable_training import authenticate_history
            def authenticate(store, tx):
                items = store.history()
                if not items:
                    raise ValueError('missing authenticated history')
                if storage_version == 3:
                    room, items, lifecycle, records = authenticate_history(obj, store, tx, items)
                else:
                    room = obj._restore(items)
                    lifecycle = obj._validate_operations(
                        items, return_index=True, configuration_version=obj.configuration_version)
                    records = {}
                pending = lifecycle[0]
                if pending is not None:
                    _, request, _ = pending
                    if json.loads(request)['revision'] != room.state_revision:
                        raise ValueError('pending operation revision mismatch')
                return room, items, lifecycle, records
            from practice_room.application.training_blob_store import strict_training_transaction
            authenticated, lease = strict_training_transaction(store, None, authenticate)
            obj.room, obj._items, obj._lifecycle, obj._training_records = authenticated
            obj.sequence, obj.pending = obj._items[-1].sequence, obj._lifecycle[0]
            for item in obj._items:
                _ledger_extend(obj._ledger_prefix, item)
                if item.kind in ('operation', 'operation-result'):
                    obj._operations[item.request_id] = item
            obj._lease = lease
            if obj._training_records:
                from practice_room.application.training_blob_store import FINAL_V2, _open
                obj._last_training_job = next(_open(item.checkpoint, obj.key)['record']['job_id']
                    for item in reversed(obj._items) if item.kind == FINAL_V2)
            return obj
        except BaseException:
            store.close(); raise

    def close(self):
        self.store.close()

    def _token_tag(self):
        return hmac.new(self.key, b'durable-room-token-v1\0' + self.token.encode('utf-8'), hashlib.sha256).hexdigest()

    def _restore(self, items, *, ledger_digest=None):
        latest = items[-1]
        checked = open_checkpoint(latest.checkpoint, self.key, room_id=self.room_id,
            game_id=latest.game_id, commit=latest.sequence, behavior_id=self.behavior_id,
            content_id=self.content_id).payload
        if checked['ledger_sha256'] != (ledger_digest if ledger_digest is not None else _ledger(items[:-1])):
            raise ValueError('authenticated history mismatch')
        state = checked['state']
        state_fields = {'room', 'practice', 'model', 'token_tag', 'commit_binding'}
        if self.configuration_version >= 2:
            state_fields.add('configuration_version')
            if type(state.get('configuration_version')) is not int or state['configuration_version'] != self.configuration_version:
                raise ValueError('configuration version mismatch; no automatic migration')
        if set(state) != state_fields:
            raise ValueError('invalid state')
        if not hmac.compare_digest(state['token_tag'], self._token_tag()):
            raise ValueError('token mismatch')
        binding = _sha(_json([latest.commit_id, latest.game_id, latest.kind, latest.request_id,
                              latest.request.hex(), latest.result.hex(), [x.hex() for x in latest.journal]]))
        if state['commit_binding'] != binding:
            raise ValueError('commit binding mismatch')
        # A game begins with exactly one header; later commits carry only deltas.
        chunks = [item for item in items if item.game_id == latest.game_id]
        if not chunks or not chunks[0].journal:
            raise ValueError('missing journal header')
        header, records = chunks[0].journal[0], tuple(chunks[0].journal[1:])
        for item in chunks[1:]:
            records += item.journal
        history, header_hash, tail_hash = _refs(header, records)
        if (checked['journal_header_sha256'] != header_hash or checked['journal_tail_sha256'] != tail_hash
                or checked['history'] != list(history)):
            raise ValueError('missing or altered journal history')
        data = decode_room_record(state['room'], configuration_version=self.configuration_version,
                                  episode_behavior=self._episode_behavior)
        if data['game_id'] != latest.game_id or data['training_interrupted_pending']:
            raise ValueError('game mismatch or unsupported training')
        game = _restore_game(state['practice'], latest.game_id,
                             expected_episode_behavior=self._episode_behavior)
        if ((game.content_identity['preset_id'] == 'island-unified-all-enabled-v1')
                != (self.configuration_version == 3)):
            raise ValueError('unified preset requires its own configuration version')
        if self.configuration_version == 1 and game.content_identity['preset_id'] == 'island-rules-practice-v1':
            raise ValueError('rules preset requires configuration version 2')
        if game.rng.getstate() != checked['game_rng'] or data['auto_rng'] != checked['auto_rng']:
            raise ValueError('RNG mismatch')
        journal = PracticeJournal.restore_authenticated(game, game_id=latest.game_id,
            verify_checkpoint=lambda: _evidence(header, records), max_bytes=PRACTICE_JOURNAL_MAX_BYTES)
        room = Room.__new__(Room); room.lock = threading.RLock(); room.started_at = None
        room.configuration_version = self.configuration_version
        room._episode_behavior = self._episode_behavior
        for name in ('game_id', 'state_revision', 'auto_considered', 'skill_purchases',
                     'plan_submissions', 'race_actions', 'evolution_actions', 'training_jobs',
                     'progress', 'report', 'report_job_id'):
            setattr(room, name, data[name])
        room.auto_rng = random.Random(); room.auto_rng.setstate(data['auto_rng'])
        room.game, room.journal, room.token = game, journal, self.token
        _install_model(room, state['model'])
        _require_room_behavior(room, self._episode_behavior)
        return room

    def _prepare_commit(self, candidate, previous, kind, request, result, request_id=None, *, ledger=None):
        if candidate.configuration_version != self.configuration_version:
            raise ValueError('candidate configuration differs from owner')
        _require_room_behavior(candidate, self._episode_behavior)
        cid = secrets.token_urlsafe(24)
        request_id = request_id or cid
        ledger = self._ledger_prefix if ledger is None else ledger
        header, records = candidate.journal.export_parts()
        if not previous or candidate.game_id != previous[-1].game_id:
            delta = (header, *records)
        else:
            old_header, old_records = self.room.journal.export_parts()
            if header != old_header or records[:len(old_records)] != old_records:
                raise ValueError('journal history changed')
            delta = records[len(old_records):]
        binding = _sha(_json([cid, candidate.game_id, kind, request_id, request.hex(), result.hex(),
                              [x.hex() for x in delta]]))
        history, hh, th = _refs(header, records)
        state = dict(room=snapshot_room(candidate), practice=capture_practice(candidate.game, game_id=candidate.game_id),
                     model=_model_record(candidate),
                     token_tag=self._token_tag(), commit_binding=binding)
        if self.configuration_version >= 2:
            state['configuration_version'] = self.configuration_version
        blob = seal_checkpoint(self.key, room_id=self.room_id, game_id=candidate.game_id,
            commit=len(previous)+1, behavior_id=self.behavior_id, content_id=self.content_id,
            journal_header_sha256=hh, journal_tail_sha256=th, ledger_sha256=ledger.hexdigest(),
            state=state, game_rng=candidate.game.rng.getstate(), auto_rng=candidate.auto_rng.getstate(),
            history=list(history))
        token_bytes = (self.token.encode('utf-8'), json.dumps(self.token, ensure_ascii=True)[1:-1].encode('ascii'))
        if any(secret in payload for secret in token_bytes for payload in (blob, header, *records, request, result, request_id.encode('utf-8'))):
            raise ValueError('token appears in durable material')
        proposed = Commit(len(previous)+1, cid, blob, tuple(delta), kind, request_id, request, result, candidate.game_id)
        # Prove complete restore and the operation transition before storage.
        lifecycle = (self._lifecycle if kind in ('training-room', 'training-cancel') else
                     self._validate_operations((proposed,), index=self._lifecycle, return_index=True,
                                               configuration_version=self.configuration_version))
        installed = self._restore((*previous, proposed), ledger_digest=ledger.hexdigest())
        if kind == 'training-cancel':
            from practice_room.application.durable_training import validate_cancel
            validate_cancel(self.room, installed, proposed, self._training_records, self.pending)
        next_ledger = ledger.copy()
        _ledger_extend(next_ledger, proposed)
        return proposed, lifecycle, installed, next_ledger

    def _commit(self, candidate, previous, kind, request, result, request_id=None):
        proposed, lifecycle, installed, next_ledger = self._prepare_commit(
            candidate, previous, kind, request, result, request_id)
        cid, blob, delta = proposed.commit_id, proposed.checkpoint, proposed.journal
        request_id = proposed.request_id
        def write(store):
            if self._lease is None and store.history():
                raise ValueError('new room is not empty')
            store.commit(expected=len(previous), commit_id=cid, game_id=candidate.game_id,
                checkpoint=blob, journal=delta, kind=kind, request_id=request_id, request=request, result=result)
        try:
            _, lease = self.store.strict_transaction(self._lease, write)
        except BaseException as exc:
            self.stopped = True
            try:
                observed = self.store.get(cid)
                observed = 'matching' if observed == proposed else ('absent' if observed is None else 'different')
            except BaseException:
                observed = 'unavailable'
            raise CommitUncertain(cid, observed) from exc
        self.room, self.sequence, self._lease = installed, proposed.sequence, lease
        self._items = (*previous, proposed)
        self._ledger_prefix = next_ledger
        self._lifecycle = lifecycle
        self.pending = lifecycle[0]
        if kind in ('operation', 'operation-result'):
            self._operations[request_id] = proposed

    def state(self):
        return self.dispatch('/api/state', {})

    def training_status(self):
        with self.lock:
            if self.stopped:
                raise RuntimeError('adapter stopped')
            from practice_room.application.durable_training import status
            return self._guarded_read(lambda store: status(self))

    @staticmethod
    def _validate_operations(items, *, index=None, return_index=False, configuration_version=None):
        if index is None:
            pending, seen, games, current_game = None, set(), set(), None
        else:
            pending, old_seen, old_games, current_game = index
            seen, games = old_seen.copy(), old_games.copy()
        for item in items:
            if item.kind not in ('operation', 'operation-result'):
                if pending is not None:
                    raise ValueError('commit after unresolved operation')
                if current_game is not None or item.kind != 'create':
                    raise ValueError('unexpected non-operation commit')
                current_game = item.game_id
                games.add(current_game)
                continue
            try:
                request = json.loads(item.request)
                result = json.loads(item.result)
                if (not isinstance(request, dict) or set(request) != {'digest', 'body_digest', 'route', 'game_id', 'revision'}
                        or type(request['route']) is not str or request['route'] not in Room._REQUEST_FIELDS
                        or request['route'] in DurableRoom._TRAINING or request['route'] in DurableRoom._QUERIES
                        or type(request['game_id']) is not str or not request['game_id']
                        or type(request['revision']) is not int or request['revision'] < 0
                        or any(type(request[k]) is not str or len(request[k]) != 64
                               or any(c not in '0123456789abcdef' for c in request[k])
                               for k in ('digest', 'body_digest'))
                        or request['digest'] != _sha(_json([request['route'], request['body_digest']]))
                        or not isinstance(result, dict)):
                    raise ValueError('invalid operation binding')
                if item.kind == 'operation':
                    if (result != {'phase': 'pending'} or pending is not None
                            or item.request_id in seen or item.journal
                            or item.game_id != current_game or request['game_id'] != current_game):
                        raise ValueError('invalid pending operation')
                    pending = (item.request_id, item.request, item.game_id)
                    seen.add(item.request_id)
                else:
                    if (pending is None or pending[:2] != (item.request_id, item.request)
                            or set(result) != {'phase', 'outcome', 'response'}
                            or result['phase'] != 'terminal' or result['outcome'] not in ('success', 'error')
                            or (result['outcome'] == 'error' and result['response'] != 'operation failed')):
                        raise ValueError('invalid terminal operation')
                    if configuration_version is not None:
                        require_configuration_version(result['response'], configuration_version)
                    changed = item.game_id != pending[2]
                    if changed:
                        response = result['response']
                        if (request['route'] != '/api/reset' or result['outcome'] != 'success'
                                or item.game_id in games or len(item.journal) != 1
                                or not isinstance(response, dict) or response.get('game_id') != item.game_id):
                            raise ValueError('invalid reset transition')
                        games.add(item.game_id)
                    elif request['route'] == '/api/reset' and result['outcome'] == 'success':
                        raise ValueError('reset did not create a new game')
                    current_game = item.game_id
                    pending = None
            except (TypeError, KeyError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError('invalid operation record') from exc
        return (pending, seen, games, current_game) if return_index else pending

    def _history(self):
        try:
            def authenticate(store):
                if store.history(after=self.sequence):
                    raise RuntimeError('external writer detected')
                return self._items
            items, lease = self.store.strict_transaction(self._lease, authenticate)
            self._lease = lease
            return items
        except BaseException:
            self.stopped = True
            raise

    def _guarded_read(self, callback):
        try:
            result, lease = self.store.strict_transaction(self._lease, lambda store: callback(store))
            self._lease = lease
            return result
        except BaseException:
            self.stopped = True
            raise

    def operation_status(self, operation_id):
        if type(operation_id) is not str or not operation_id:
            raise ValueError('invalid operation id')
        with self.lock:
            if self.stopped:
                raise RuntimeError('adapter stopped')
            matches = self._guarded_read(lambda store: sorted(
                (*store.requests('operation', operation_id), *store.requests('operation-result', operation_id)),
                key=lambda item: item.sequence))
            if not matches:
                return {'operation_id': operation_id, 'status': 'not_found'}
            item = matches[-1]
            receipt = json.loads(item.result)
            return {'operation_id': operation_id, 'game_id': item.game_id,
                    'request': json.loads(item.request), 'status': receipt['phase'],
                    'outcome': receipt.get('outcome'), 'response': receipt.get('response')}

    def execute(self, route, body, *, operation_id, expected_game_id, expected_revision):
        """Execute once; repeated terminal success returns its original response, errors raise safely.

        A repeated pending request returns its queryable receipt without executing.
        The compatibility dispatch creates a new ID and cannot provide retry identity.
        """
        if (type(operation_id) is not str or not operation_id or len(operation_id) > 200
                or type(expected_game_id) is not str or not expected_game_id
                or type(expected_revision) is not int or expected_revision < 0):
            raise ValueError('invalid operation identity')
        if (type(route) is not str or route not in Room._REQUEST_FIELDS
                or route in self._TRAINING or route in self._QUERIES):
            raise ValueError('route unsupported by durable operation')
        with self.lock:
            if self.stopped:
                raise RuntimeError('adapter stopped')
            body_digest = _sha(_json(body))
            def contains_token(value):
                if isinstance(value, str):
                    return self.token in value
                if isinstance(value, dict):
                    return any(contains_token(k) or contains_token(v) for k, v in value.items())
                if isinstance(value, (list, tuple)):
                    return any(contains_token(v) for v in value)
                return False
            if contains_token([operation_id, expected_game_id, route, body]):
                raise ValueError('token must not be included in request')
            request = _json(dict(digest=_sha(_json([route, body_digest])), body_digest=body_digest,
                                 route=route, game_id=expected_game_id, revision=expected_revision))
            items = self._history()
            match = self._operations.get(operation_id)
            if match:
                if match.request != request:
                    raise ValueError('operation id reused with different request')
                receipt = self.operation_status(operation_id)
                if receipt['status'] == 'pending':
                    return receipt
                if receipt['outcome'] == 'error':
                    raise RuntimeError('operation failed')
                return receipt['response']
            if self.pending is not None:
                raise RuntimeError('unresolved durable operation')
            if self._training_active is not None or any(r['phase'] in ('created', 'running', 'interrupted') for _, r in self._training_records.values()):
                raise RuntimeError('training context is reserved')
            if (self.room.game_id != expected_game_id or self.room.state_revision != expected_revision):
                raise ValueError('stale game or revision')
            # Validate the whole clone (snapshot, journal and model) before pending.
            # Predictable version failures must not reserve an unknown operation.
            if self.room.configuration_version != self.configuration_version:
                raise ValueError('room configuration differs from owner')
            candidate = _clone(self.room, expected_episode_behavior=self._episode_behavior)
            self._commit(self.room, items, 'operation', request, _json({'phase': 'pending'}), operation_id)
            self.pending = (operation_id, request, expected_game_id)
            try:
                previous = self._history()
                error = None
                try:
                    response = candidate.dispatch(route, copy.deepcopy(body))
                except Exception as exc:
                    error = exc
                # A failed reset must not install a partially modified old game.
                if error and route == '/api/reset':
                    candidate = _clone(self.room, expected_episode_behavior=self._episode_behavior)
                # Serialization failures must leave pending unresolved, never a fabricated error.
                terminal = _json(dict(phase='terminal', outcome='error' if error else 'success',
                                      response='operation failed' if error else response))
                # Validate the actual game transition and initial journal before storing it.
                _, records = candidate.journal.export_parts()
                changed = candidate.game_id != expected_game_id
                if changed and (route != '/api/reset' or error or records
                                or candidate.game_id in self._lifecycle[2]
                                or not isinstance(response, dict)
                                or response.get('game_id') != candidate.game_id):
                    raise ValueError('invalid game transition')
                if route == '/api/reset' and not error and not changed:
                    raise ValueError('reset did not create a new game')
                self._commit(candidate, previous, 'operation-result', request, terminal, operation_id)
                self.pending = None
            except BaseException:
                self._uncommitted_candidate = locals().get('candidate')
                self.stopped = True
                raise
            if error:
                raise error
            # Return the same JSON value that a later receipt replay will return.
            return json.loads(terminal)['response']

    def dispatch(self, route, body):
        if route == '/api/operation-status':
            if type(body) is not dict or set(body) != {'operation_id'}:
                raise ValueError('invalid operation status request')
            return self.operation_status(body['operation_id'])
        if route in self._TRAINING:
            if self._episode_behavior is not None and route in ('/api/train', '/api/train-resolve'):
                # Resolve can register/cancel/resume a job; it is not a query.
                from practice_room.application.errors import TrainingBusy
                raise TrainingBusy('当前练习房的规则版本暂不支持网络训练或任务恢复。')
            if self.store.schema_version != 3:
                raise ValueError('training persistence requires V3')
            from practice_room.application.durable_training import dispatch
            return dispatch(self, route, body)
        if route in self._QUERIES:
            with self.lock:
                if self.stopped:
                    raise RuntimeError('adapter stopped')
                if route == '/api/history-zh':
                    from practice_room.presentation.history_query import HistoryRequestError
                    def read_history(store):
                        try:
                            return self.room.dispatch(route, copy.deepcopy(body)), None
                        except HistoryRequestError as exc:
                            # Complete the existing guard before reporting client errors.
                            # Storage, journal and generic business exceptions still stop.
                            return None, exc
                    response, client_error = self._guarded_read(read_history)
                    if client_error is not None:
                        raise client_error
                    return response
                result = self._guarded_read(lambda store: self.room.dispatch(route, copy.deepcopy(body)))
                if route == '/api/state':
                    from practice_room.application.durable_training import decorate
                    return decorate(self, result)
                return result
        # Compatibility only: callers must use execute() to recover a stable ID.
        return self.execute(route, body, operation_id=secrets.token_urlsafe(24),
                            expected_game_id=self.room.game_id, expected_revision=self.room.state_revision)
