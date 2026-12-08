"""Isolated offline practice snapshots, not the live controller's safety journal.

Capture under Room.lock (or an equivalent single-writer lock). snapshot_practice
reads the Practice instance and its RNG without invoking view() or mutating it.
It records mutable fields, including full logs and pending events. The legacy
adapter preserves every instance field; a runtime can supply serialize_state()
to name its recordable fields explicitly. Unsupported values fail closed.
Tuple, set and non-string-key mappings use tagged JSON values for inspection;
ordinary mappings containing '$type' are escaped as tagged mappings too.
Ordinary exported traces are archival and are not restore credentials.
v2 consumers may use decode_value on individual encoded metadata, action,
result, fields or rng_state values. Plain string-key dictionaries without a
'$type' key and JSON scalar/list values retain their v1 representation; v1
documents must be handled as v1 because its tags can be ambiguous.
When the reporter one-shot marker is absent, v3 snapshots explicitly mark it
unknown; absence cannot distinguish a legacy object from a damaged new one.
Their seal covers captured bytes and the diagnostic, not missing state. v3 uses
the same encoded field representation as v2 and does not backfill the marker.

The full runtime_config_snapshot() is recorded once as runtime_config in the
header, or in metadata.content if an existing caller already supplied the
identical selection there. Frames carry content_identity and the full config
digest, including active card slots. A missing runtime field on an old record
means unrecorded, with no inference about its contents or ability to resume.

Integration: pass the same Room.game_id to the journal and every snapshot
(or use journal.capture(game)); read game and ID together under Room.lock.
Reset must use a fresh game_id. Never relabel snapshots. The process-local seal
covers game ID, seed, runtime binding and state; altered snapshots and old
process snapshots cannot be appended after a restart. Authenticated restoration
preserves old bytes and requires freshly captured snapshots for new appends.
The caller still owns game_id
allocation: equal ID, seed and configuration cannot prove object provenance.
Create a journal once per episode, capture before each attempted
operation, execute it, capture afterward even on failure, then append a record
with the actual status and result/error. Include all automatic operations, event
choices and settlements. The caller owns ordering, locking and action semantics.
An append failure after an action means that action is NOT recorded: stop further
operations, retain/export the existing journal, and report the gap. No eviction,
rollback, implicit retry, automatic success or durable storage is provided.
Replay/simulation must use origin='offline_replay'; neither origin establishes
real-game behavior. Preserve upstream source, uncertainty and negative evidence
in state/result. The seed alone does not guarantee reproducibility.

max_bytes bounds the compact UTF-8 JSON document retained/exported, not Python
heap usage or transient allocations during snapshot/append/export. max_records
bounds record count. Caller must also bound its input data and export promptly.
"""

import json
import hashlib
import hmac
import random
import secrets
from dataclasses import dataclass
from evolution_rules import RULES
import evolution_facts
from practice_room.journal.capture import capture_record
from practice_room.journal.codec import decode_value, encode_value, json_text, require_wire_value


_SNAPSHOT_KEY = secrets.token_bytes(32)
_PREPARED_KEY = secrets.token_bytes(32)


@dataclass(frozen=True, slots=True)
class _PreparedAppend:
    owner: bytes
    record_count: int
    size: int
    encoded: bytes
    seal: bytes


@dataclass(frozen=True, slots=True)
class AuthenticatedJournalBytes:
    """Data returned by a trusted durable verifier, not a proof by itself.

    The verifier must authenticate and bind these exact bytes and the ordered
    (one-based sequence, SHA-256 hex) ledger to the checkpoint, its owner,
    game/config and current candidate. Never construct this from a trace or a
    flag. Python callers are the trust boundary.
    """
    header: bytes
    records: tuple
    history: tuple


def _strict_json_bytes(raw):
    if type(raw) is not bytes:
        raise ValueError('journal evidence must be bytes')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError('invalid number')))
        require_wire_value(value)
        if json_text(value).encode('utf-8') != raw:
            raise ValueError('noncanonical journal bytes')
        return value
    except (UnicodeError, TypeError, RecursionError) as exc:
        raise ValueError('invalid journal bytes') from exc


def _same_frame(left, right):
    # Old process seals are kept verbatim, not checked with this process key.
    return json_text({k: v for k, v in left.items() if k != 'integrity'}, canonical=True) == \
           json_text({k: v for k, v in right.items() if k != 'integrity'}, canonical=True)


def _prepared_seal(owner, record_count, size, encoded):
    # Length-prefix the variable fields; this is process-local authentication,
    # not a durable proof or a security boundary against arbitrary Python code.
    message = (len(owner).to_bytes(8, 'big') + owner
               + str(record_count).encode('ascii') + b':'
               + str(size).encode('ascii') + b':'
               + len(encoded).to_bytes(8, 'big') + encoded)
    return hmac.digest(_PREPARED_KEY, message, 'sha256')
# Practice fields at the current integration baseline. New fields are captured;
# removal of a required field fails closed and requires a reviewed migration.
_REQUIRED_FIELDS = frozenset('''
_last_ordinary_outing _outing_requested _preview_cache affinity aptitudes bonds
bonus_hint bonus_pioneer bonus_training boost branches built_full built_half
card_event_stages cards christmas_turn conditions counts crane_game_queued done
ending_processed ending_records ending_rule evaluation_great evaluation_settled_turns
evaluations event_outcomes facilities failed fans_complete fans_estimate
final_evaluation_delta_settled final_shop friend_event friend_unlocked goal_results
guest_arrival_probability guest_positions guest_types hint_marks hints hp
inheritance_log inherited_hint_conflicts inherited_hints inherited_learned log
max_hp mood npc npc_bond outing_stage passed pending_events pioneer plan plan_phase
plan_space plan_used planning positions race_conflict_source race_results seed
seen_random_events selected skill_pt skills stats ticket turn turn_in_progress
unique_initial_level unique_level_delta unique_stars ura_expired_tickets
'''.split())
_FIELD_TYPES = {}
for _kind, _names in (
    (bool, '''_last_ordinary_outing _outing_requested built_full built_half
       crane_game_queued done ending_processed failed fans_complete
       final_evaluation_delta_settled final_shop friend_event friend_unlocked
       planning turn_in_progress'''),
    (int, '''affinity bonus_hint bonus_pioneer bonus_training hp max_hp mood
       outing_stage passed pioneer plan_phase plan_space plan_used seed skill_pt
       ticket turn unique_initial_level unique_level_delta unique_stars fans_estimate'''),
    (list, '''bonds boost branches card_event_stages cards counts ending_records
       evaluation_great evaluations event_outcomes facilities goal_results guest_positions
       guest_types hint_marks inheritance_log log pending_events plan positions
       race_results skills stats'''),
    (dict, '''aptitudes hints inherited_hints npc npc_bond'''),
    (set, '''conditions evaluation_settled_turns inherited_hint_conflicts
       inherited_learned seen_random_events selected'''),
):
    _FIELD_TYPES.update({name: (_kind,) for name in _names.split()})
_FIELD_TYPES.update({name: (int, type(None)) for name in ('christmas_turn', 'ura_expired_tickets')})
_FIELD_TYPES.update({name: (str, type(None)) for name in ('ending_rule', 'race_conflict_source')})
_FIELD_TYPES['_preview_cache'] = (list, type(None))
_FIELD_TYPES['guest_arrival_probability'] = (int, float)
assert frozenset(_FIELD_TYPES) == _REQUIRED_FIELDS


class JournalCapacityError(ValueError):
    """No record was appended; the caller must handle the missing record."""


def _game_id(value):
    if type(value) is not str or not value or len(value) > 256:
        raise ValueError('game_id must be a non-empty string of at most 256 characters')
    return value


def _seal(snapshot):
    return hmac.new(_SNAPSHOT_KEY, json_text(snapshot, canonical=True).encode('utf-8'),
                    hashlib.sha256).hexdigest()


def _evolution_diagnostics(fields):
    result = {}
    marker = fields.get('practice_character_identity')
    if 'practice_character_identity' not in fields:
        result['practice_character_identity'] = 'unknown_missing'
    elif type(marker) is not str or marker != '时代创世':
        result['practice_character_identity'] = 'unknown_invalid'
    history = fields.get('evolution_history')
    if 'evolution_history' not in fields:
        result['evolution_history'] = 'unknown_missing'
    elif (type(history) is not dict or set(history) != {'version', 'records'}
          or type(history['version']) is not int or history['version'] not in (1, 2)
          or type(history['records']) is not list):
        result['evolution_history'] = 'unknown_invalid'
    elif history['version'] == 1:
        result['evolution_history'] = 'unknown_legacy'
    else:
        seen, originals = set(), set()
        index = evolution_facts._index()
        def ids(name):
            if type(name) is not str:
                return set()
            key = name.replace('○', '◯').replace('〇', '◯')
            if key.isascii() and key.isdigit():
                return {key} if any(row[1] == key for row in evolution_facts.BWIKI_ROWS) else set()
            return index.get(key, set())
        for record in history['records']:
            if type(record) is not dict or set(record) != {'kind', 'original_id', 'target_id', 'original_name', 'target_name'}:
                result['evolution_history'] = 'unknown_invalid'; break
            target = record['target_id']
            rule = RULES.get(target) if type(target) is str else None
            if (rule is None or record['kind'] != rule.kind or record['original_id'] != rule.original_id
                or type(record['original_name']) is not str or type(record['target_name']) is not str
                or target in seen or rule.original_id in originals):
                result['evolution_history'] = 'unknown_invalid'; break
            if any(ids(name) != {sid} for name, sid in
                   ((record['original_name'], rule.original_id), (record['target_name'], target))):
                result['evolution_history'] = 'unknown_invalid'; break
            seen.add(target); originals.add(rule.original_id)
        if sum(RULES[target].kind == 'scenario' for target in seen) > 2:
            result['evolution_history'] = 'unknown_invalid'
        # Reconcile only identities relevant to the controlled evolution rules.
        # Other unknown skills (including another character's unique skill) do
        # not, by themselves, assert a contradictory evolution history.
        if 'evolution_history' not in result:
            matches = [ids(name) for name in fields['skills']]
            inherited = [ids(name) for name in fields['inherited_learned']]
            for target, rule in RULES.items():
                original = rule.original_id
                target_count = sum(ids == {target} for ids in matches)
                original_count = sum(ids == {original} for ids in matches)
                ambiguous = any((target in ids or original in ids) and len(ids) != 1 for ids in matches)
                if (ambiguous or original_count > 1 or target_count > 1
                        or (target in seen and (target_count != 1 or original_count != 0))
                        or (target not in seen and target_count != 0)
                        or (target in seen and any(original in ids for ids in inherited))):
                    result['evolution_history'] = 'unknown_invalid'
                    break
    return result


def snapshot_practice(game, *, game_id):
    """Return detached, JSON-ready Practice state; do not call game.view().

    Recordable fields include the full log. The RNG state is captured separately
    without drawing. Current runtimes provide a detached config to validate the
    identity; only its digest is retained in the frame.
    """
    snapshot, _ = _capture_snapshot(game, game_id)
    return snapshot


def _capture_snapshot(game, game_id):
    _game_id(game_id)
    capture = capture_record(game)
    fields = capture.fields
    if not _REQUIRED_FIELDS.issubset(fields):
        raise ValueError('Practice instance is missing required fields')
    if any(type(fields[name]) not in types for name, types in _FIELD_TYPES.items()):
        raise ValueError('Practice instance has a malformed field type')
    marker = fields.get('_reporter_ending_once')
    missing_marker = '_reporter_ending_once' not in fields
    if not missing_marker and (type(marker) is not dict or set(marker) != {'version', 'state'}
            or type(marker['version']) is not int or marker['version'] != 1
            or type(marker['state']) is not str or marker['state'] not in ('unprocessed', 'settled')):
        raise ValueError('Practice reporter ending marker is malformed')
    diagnostic = _evolution_diagnostics(fields)
    if missing_marker:
        diagnostic['reporter_ending_once'] = 'unknown_missing'
    snapshot = {'schema': 'practice-snapshot/v3' if diagnostic else 'practice-snapshot/v2', 'game_id': game_id,
                'fields': encode_value(fields), 'rng_state': encode_value(capture.rng_state)}
    if capture.runtime_config_sha256 is not None:
        snapshot['runtime_config_sha256'] = capture.runtime_config_sha256
    if diagnostic:
        snapshot['completeness'] = diagnostic
    snapshot['integrity'] = _seal(snapshot)
    return snapshot, capture.runtime_config


class PracticeJournal:
    """Append-only, in-memory offline episode record; no game mutation."""

    def __init__(self, game, *, game_id, origin, metadata=None, max_bytes=16 * 1024 * 1024,
                 max_records=2048):
        if origin not in ('offline_recording', 'offline_replay'):
            raise ValueError('origin must explicitly identify recording or replay')
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('max_bytes must be a positive integer')
        if type(max_records) is not int or max_records < 1:
            raise ValueError('max_records must be a positive integer')
        initial, config = _capture_snapshot(game, game_id)
        encoded_metadata = encode_value(metadata)
        header = {'schema': 'practice-journal/v2', 'origin': origin, 'game_id': game_id,
                  'seed': initial['fields']['seed'], 'metadata': encoded_metadata, 'initial_state': initial}
        if config is not None:
            # Preserve the earlier opt-in metadata contract without writing a second copy.
            old_location = metadata.get('content') if type(metadata) is dict else None
            if json_text(encode_value(old_location), canonical=True) != json_text(config, canonical=True):
                header['runtime_config'] = config
        # A serialized representation ensures callers cannot mutate old records.
        self._prefix = (json_text(header)[:-1] + ',"records":[').encode('utf-8')
        self._suffix = b']}'
        self._records = []
        self._prepare_owner = secrets.token_bytes(32)
        self._seed = header['seed']
        self._game_id = game_id
        self._field_names = frozenset(initial['fields'])
        self._snapshot_schema = initial['schema']
        self._completeness = initial.get('completeness')
        self._runtime_config_sha256 = initial.get('runtime_config_sha256')
        self._content_identity = initial['fields'].get('content_identity')
        self._max_bytes, self._max_records = max_bytes, max_records
        self._size = len(self._prefix) + len(self._suffix)
        if self._size > self._max_bytes:
            raise JournalCapacityError('initial snapshot exceeds max_bytes')

    def export_parts(self):
        """Return header and raw records for durable binding under the owner lock.

        The caller must authenticate these bytes, their sequence, checkpoint
        state and ledger together. This is not a restore credential by itself.
        """
        return self._prefix[:-len(b',"records":[')] + b'}', tuple(self._records)

    @classmethod
    def restore_authenticated(cls, game, *, game_id, verify_checkpoint,
                              max_bytes=16 * 1024 * 1024, max_records=2048):
        """Restore only through a trusted durable checkpoint verifier.

        verify_checkpoint() must authenticate ownership, complete header, tail,
        ordered ledger, candidate and game/config binding before returning
        AuthenticatedJournalBytes, and raise on failure. A flag or ordinary
        trace is not evidence. Call under the single-writer lock. Old seals are
        retained verbatim; only new captures use the current process key.
        Unverified state gaps, including unrecorded mutations, are rejected.
        """
        if not callable(verify_checkpoint):
            raise ValueError('trusted checkpoint verifier required')
        evidence = verify_checkpoint()
        if type(evidence) is not AuthenticatedJournalBytes:
            raise ValueError('authenticated byte evidence required')
        if type(evidence.records) is not tuple or type(evidence.history) is not tuple:
            raise ValueError('ordered immutable evidence required')
        if type(max_bytes) is not int or max_bytes < 1 or type(max_records) is not int or max_records < 1:
            raise ValueError('invalid journal capacity')
        if len(evidence.records) != len(evidence.history):
            raise ValueError('incomplete journal history')
        header = _strict_json_bytes(evidence.header)
        required = {'schema', 'origin', 'game_id', 'seed', 'metadata', 'initial_state'}
        if (type(header) is not dict or set(header) not in (required, required | {'runtime_config'})
                or header['schema'] != 'practice-journal/v2'
                or header['origin'] not in ('offline_recording', 'offline_replay')
                or header['game_id'] != _game_id(game_id)
                or type(header['seed']) is not int):
            raise ValueError('invalid journal header')
        decode_value(header['metadata'])
        current, config = _capture_snapshot(game, game_id)
        saved_config = header.get('runtime_config')
        if saved_config is None and type(header['metadata']) is dict:
            saved_config = header['metadata'].get('content')
        if config is not None and json_text(saved_config, canonical=True) != json_text(config, canonical=True):
            raise ValueError('runtime configuration mismatch')
        if config is None and 'runtime_config' in header:
            raise ValueError('unexpected runtime configuration')
        # The temporary candidate header is not the retained header and may
        # have a different size. Apply the limit to retained bytes below.
        temporary_limit = max(max_bytes, len(evidence.header) + len(json_text(current).encode('utf-8')) * 2 + 4096)
        journal = cls(game, game_id=game_id, origin=header['origin'], max_bytes=temporary_limit,
                      max_records=max_records)
        journal._max_bytes = max_bytes
        if header['seed'] != journal._seed:
            raise ValueError('journal seed mismatch')

        def check_frame(frame):
            journal._check_episode(frame)
            proof = frame['integrity']
            if type(proof) is not str or len(proof) != 64 or any(c not in '0123456789abcdef' for c in proof):
                raise ValueError('invalid old snapshot seal')
            fields = decode_value(frame['fields'])
            if (type(fields) is not dict or not _REQUIRED_FIELDS.issubset(fields)
                    or any(type(fields[name]) not in types for name, types in _FIELD_TYPES.items())):
                raise ValueError('invalid snapshot fields')
            marker = fields.get('_reporter_ending_once')
            if '_reporter_ending_once' in fields and (type(marker) is not dict or set(marker) != {'version', 'state'}
                    or type(marker['version']) is not int or marker['version'] != 1
                    or type(marker['state']) is not str or marker['state'] not in ('unprocessed', 'settled')):
                raise ValueError('invalid reporter diagnostic')
            diagnostic = _evolution_diagnostics(fields)
            if '_reporter_ending_once' not in fields:
                diagnostic['reporter_ending_once'] = 'unknown_missing'
            if frame.get('completeness') != (diagnostic or None):
                raise ValueError('invalid snapshot diagnostic')
            rng = decode_value(frame['rng_state'])
            try:
                random.Random().setstate(rng)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError('invalid snapshot RNG state') from exc

        previous = header['initial_state']
        check_frame(previous)
        for index, (raw, entry) in enumerate(zip(evidence.records, evidence.history), 1):
            if (type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not int
                    or entry[0] != index or type(entry[1]) is not str
                    or type(raw) is not bytes or entry[1] != hashlib.sha256(raw).hexdigest()):
                raise ValueError('journal history mismatch')
            record = _strict_json_bytes(raw)
            if type(record) is not dict or set(record) != {'action', 'before', 'after', 'status', 'result', 'error'}:
                raise ValueError('invalid journal record')
            if (record['status'] not in ('succeeded', 'failed', 'unknown')
                    or (record['status'] == 'succeeded' and record['error'] is not None)
                    or (record['status'] == 'failed' and (type(record['error']) is not str or not record['error']))
                    or (record['error'] is not None and type(record['error']) is not str)):
                raise ValueError('invalid record status or error')
            decode_value(record['action'])
            decode_value(record['result'])
            check_frame(record['before'])
            check_frame(record['after'])
            if not _same_frame(previous, record['before']):
                raise ValueError('unverified journal state gap')
            previous = record['after']
        if not _same_frame(previous, current):
            raise ValueError('current candidate does not match journal tail')
        prefix = evidence.header[:-1] + b',"records":['
        size = len(prefix) + len(journal._suffix) + sum(map(len, evidence.records)) + max(0, len(evidence.records) - 1)
        if len(evidence.records) > max_records or size > max_bytes:
            raise JournalCapacityError('restored journal exceeds capacity')
        journal._prefix, journal._records, journal._size = prefix, list(evidence.records), size
        return journal

    def append(self, *, action, before, after, status, result=None, error=None):
        """Append one caller-observed attempt atomically or raise without append.

        Use snapshot_practice or capture for before/after. Take both even after
        exceptions. status describes the operation, not game success.
        Unknown results and sources belong in result/state and are never inferred.
        """
        self.publish_append(self.prepare_append(action=action, before=before, after=after,
                                                status=status, result=result, error=error))

    def prepare_append(self, *, action, before, after, status, result=None, error=None):
        """Validate and encode an attempt without changing the journal.

        Prepare and publish must both run under the caller's single-writer lock.
        Several preparations may share a baseline; only one can be published.
        Prepared values are process-local and cannot be used after a restart.
        """
        if status not in ('succeeded', 'failed', 'unknown'):
            raise ValueError('status must be succeeded, failed or unknown')
        if status == 'succeeded' and error is not None:
            raise ValueError('a successful operation cannot have an error')
        if status == 'failed' and (type(error) is not str or not error):
            raise ValueError('failed operations require a non-empty error')
        if error is not None and type(error) is not str:
            raise TypeError('error must be a string or None')
        for state in (before, after):
            self._check_episode(state)
            proof = state['integrity']
            if (type(proof) is not str or len(proof) != 64 or
                    any(char not in '0123456789abcdef' for char in proof)):
                raise ValueError('invalid snapshot integrity')
            try:
                # Before sealing, reject values JSON would coerce (such as a raw
                # tuple in place of a list). Otherwise the seal could still match.
                require_wire_value(state)
                expected = _seal({k: v for k, v in state.items() if k != 'integrity'})
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError('invalid snapshot contents') from exc
            if not hmac.compare_digest(proof, expected):
                raise ValueError('snapshot was altered or is from another process')
        record = {'action': encode_value(action), 'before': before,
                  'after': after, 'status': status,
                  'result': encode_value(result), 'error': error}
        encoded = json_text(record).encode('utf-8')
        new_size = self._size + len(encoded) + bool(self._records)
        if len(self._records) >= self._max_records or new_size > self._max_bytes:
            raise JournalCapacityError('journal capacity reached; record was not appended')
        count, size = len(self._records), self._size
        return _PreparedAppend(self._prepare_owner, count, size, encoded,
                               _prepared_seal(self._prepare_owner, count, size, encoded))

    def publish_append(self, prepared):
        """Publish one authentic, current preparation under the caller's lock."""
        if (type(prepared) is not _PreparedAppend
                or type(prepared.owner) is not bytes
                or type(prepared.record_count) is not int or prepared.record_count < 0
                or type(prepared.size) is not int or prepared.size < 0
                or type(prepared.encoded) is not bytes
                or type(prepared.seal) is not bytes):
            raise ValueError('invalid prepared append')
        expected = _prepared_seal(prepared.owner, prepared.record_count,
                                  prepared.size, prepared.encoded)
        if (not hmac.compare_digest(prepared.seal, expected)
                or not hmac.compare_digest(prepared.owner, self._prepare_owner)):
            raise ValueError('invalid prepared append')
        if prepared.record_count != len(self._records) or prepared.size != self._size:
            raise ValueError('stale prepared append')
        self._records.append(prepared.encoded)
        self._size = prepared.size + len(prepared.encoded) + bool(prepared.record_count)

    def capture(self, game):
        """Read an episode frame under the caller's lock, without appending."""
        state = snapshot_practice(game, game_id=self._game_id)
        self._check_episode(state)
        return state

    def _check_episode(self, state):
        keys = {'schema', 'game_id', 'fields', 'rng_state', 'integrity'}
        if self._snapshot_schema == 'practice-snapshot/v3':
            keys.add('completeness')
        if self._runtime_config_sha256 is not None:
            keys.add('runtime_config_sha256')
        if type(state) is not dict or set(state) != keys:
            raise ValueError('before and after must match the episode snapshot format')
        if state['schema'] != self._snapshot_schema or state['game_id'] != self._game_id:
            raise ValueError('snapshot schema or game_id does not match this episode')
        if state.get('completeness') != self._completeness:
            raise ValueError('invalid snapshot completeness diagnostic')
        fields = state['fields']
        if (type(fields) is not dict or frozenset(fields) != self._field_names
                or type(fields.get('seed')) is not int or fields['seed'] != self._seed):
            raise ValueError('snapshot fields or seed do not match this episode')
        if (state.get('runtime_config_sha256') != self._runtime_config_sha256
                or fields.get('content_identity') != self._content_identity):
            raise ValueError('snapshot runtime configuration or identity does not match this episode')

    def export_json(self):
        """Return the complete compact UTF-8 JSON document as text."""
        return (self._prefix + b','.join(self._records) + self._suffix).decode('utf-8')

    def export(self):
        """Return a detached, JSON-compatible value suitable for inspection."""
        return json.loads(self.export_json())

    @property
    def record_count(self):
        return len(self._records)

    @property
    def size_bytes(self):
        return self._size
