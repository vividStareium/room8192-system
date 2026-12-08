"""Offline transactional byte storage; callers own encoding and validation.

Hashes detect accidental damage, not malicious edits or whole-database rollback.
An authentication/validation layer may wrap checkpoint bytes before commit and
verify them after read; this module neither signs bytes nor resumes a game.
"""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sqlite3
import threading


class StorageError(Exception):
    pass


class Conflict(StorageError):
    pass


class CorruptStore(StorageError):
    pass


@dataclass(frozen=True)
class Commit:
    sequence: int
    commit_id: str
    checkpoint: bytes
    journal: tuple[bytes, ...]
    kind: str
    request_id: str
    request: bytes
    result: bytes
    game_id: str | None = None


_META = "CREATE TABLE metadata (version INTEGER NOT NULL, game_id TEXT NOT NULL)"
_COMMITS = ("CREATE TABLE commits (sequence INTEGER PRIMARY KEY, commit_id TEXT NOT NULL UNIQUE, "
            "checkpoint BLOB NOT NULL, kind TEXT NOT NULL, request_id TEXT NOT NULL, "
            "request BLOB NOT NULL, result BLOB NOT NULL, digest BLOB NOT NULL)")
_JOURNAL = ("CREATE TABLE journal (sequence INTEGER NOT NULL REFERENCES commits(sequence), "
            "ordinal INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY(sequence, ordinal))")
_SCHEMA = {'metadata': _META, 'commits': _COMMITS, 'journal': _JOURNAL}
_ZERO = bytes(32)


def _is_corrupt_database(exc):
    # SQLite extended result codes retain the primary code in the low byte.
    code = getattr(exc, 'sqlite_errorcode', None)
    return (isinstance(exc, sqlite3.DatabaseError) and type(code) is int
            and (code & 0xff) in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB))


def _digest(previous, commit):
    h = hashlib.sha256(previous)
    fields = (str(commit.sequence).encode(), commit.commit_id.encode(), commit.checkpoint,
              commit.kind.encode(), commit.request_id.encode(), commit.request, commit.result,
              str(len(commit.journal)).encode(), *commit.journal)
    for value in fields:
        h.update(len(value).to_bytes(8, 'big'))
        h.update(value)
    return h.digest()


def _text(value):
    if not isinstance(value, str) or not value:
        raise ValueError('identity must be nonempty text')
    return value


def _bytes(value):
    if not isinstance(value, bytes):
        raise TypeError('payload must be bytes')
    return value


class SQLiteStore:
    """One game per database. create() never overwrites; open() never creates.

    commit() is idempotent by commit_id and exact payload even if expected is
    stale. Other stale commits raise Conflict. A fresh caller must separately
    validate game/request bindings, checkpoint authenticity and runtime config.
    Instances own their connection and must be closed (or used as a context).
    """

    @classmethod
    def create_room(cls, path, storage_id, **options):
        return RoomSQLiteStore.create(path, storage_id, **options)

    @classmethod
    def open_room(cls, path, storage_id, **options):
        return RoomSQLiteStore.open(path, storage_id, **options)

    def __init__(self, connection, game_id):
        self._db = connection
        self.game_id = game_id

    @classmethod
    def create(cls, path, game_id):
        _text(game_id)
        path = Path(path).absolute()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        db = None
        try:
            db = sqlite3.connect(path, isolation_level=None)
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE')
            for sql in _SCHEMA.values():
                db.execute(sql)
            db.execute('INSERT INTO metadata VALUES (?, ?)', (1, game_id))
            db.execute('COMMIT')
            return cls(db, game_id)
        except BaseException:
            if db is not None:
                db.close()
            # Leave a failed creation in place: it must not be silently reused.
            raise

    @classmethod
    def open(cls, path, game_id):
        _text(game_id)
        uri = Path(path).absolute().as_uri() + '?mode=rw'
        db = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            db.execute('PRAGMA foreign_keys=ON')
            obj = cls(db, game_id)
            obj._validate()
            return obj
        except BaseException:
            db.close()
            raise

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _validate(self):
        try:
            self._db.execute('BEGIN')
            self._validate_locked()
            self._db.execute('COMMIT')
        except BaseException as exc:
            if self._db.in_transaction:
                self._db.execute('ROLLBACK')
            if _is_corrupt_database(exc):
                raise CorruptStore('invalid database') from exc
            raise

    def _validate_locked(self):
        if self._db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise CorruptStore('integrity check failed')
        objects = self._db.execute("SELECT name, sql FROM sqlite_master WHERE type IN ('table','view','trigger') AND name NOT LIKE 'sqlite_%'").fetchall()
        if dict(objects) != _SCHEMA or len(objects) != len(_SCHEMA):
            raise CorruptStore('unexpected schema')
        if self._db.execute('SELECT version, game_id FROM metadata').fetchall() != [(1, self.game_id)]:
            raise CorruptStore('wrong version or game id')
        if self._db.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise CorruptStore('orphan journal')
        previous = _ZERO
        rows = self._db.execute('SELECT sequence, commit_id, checkpoint, kind, request_id, request, result, digest FROM commits ORDER BY sequence').fetchall()
        for number, row in enumerate(rows, 1):
            journal_rows = self._db.execute('SELECT ordinal, data FROM journal WHERE sequence=? ORDER BY ordinal', (number,)).fetchall()
            if row[0] != number or [x[0] for x in journal_rows] != list(range(len(journal_rows))):
                raise CorruptStore('history gap')
            try:
                item = Commit(*row[:3], tuple(x[1] for x in journal_rows), *row[3:7])
                if any(not isinstance(v, bytes) for v in (item.checkpoint, item.request, item.result, *item.journal)):
                    raise ValueError('invalid bytes')
                for value in (item.commit_id, item.kind, item.request_id):
                    _text(value)
                previous = _digest(previous, item)
            except (TypeError, ValueError, AttributeError, OverflowError) as exc:
                raise CorruptStore('invalid history') from exc
            if previous != row[7]:
                raise CorruptStore('history checksum mismatch')

    def _item(self, row):
        if row is None:
            return None
        entries = self._db.execute('SELECT data FROM journal WHERE sequence=? ORDER BY ordinal', (row[0],)).fetchall()
        return Commit(*row[:3], tuple(x[0] for x in entries), *row[3:7])

    def get(self, commit_id):
        _text(commit_id)
        return self._read('SELECT * FROM commits WHERE commit_id=?', (commit_id,))

    def latest(self):
        return self._read('SELECT * FROM commits ORDER BY sequence DESC LIMIT 1', ())

    def _read(self, sql, args):
        self._db.execute('BEGIN')
        try:
            self._validate_locked()
            item = self._item(self._db.execute(sql, args).fetchone())
            self._db.execute('COMMIT')
            return item
        except BaseException as exc:
            if self._db.in_transaction:
                self._db.execute('ROLLBACK')
            if _is_corrupt_database(exc):
                raise CorruptStore('invalid database') from exc
            raise

    def commit(self, *, expected, commit_id, checkpoint, journal, kind, request_id, request, result, _fault=None):
        if type(expected) is not int or expected < 0:
            raise ValueError('expected must be a nonnegative integer')
        for value in (commit_id, kind, request_id):
            _text(value)
        for value in (checkpoint, request, result):
            _bytes(value)
        journal = tuple(_bytes(value) for value in journal)
        self._db.execute('BEGIN IMMEDIATE')
        try:
            self._validate_locked()
            existing = self._item(self._db.execute('SELECT * FROM commits WHERE commit_id=?', (commit_id,)).fetchone())
            if existing:
                candidate = Commit(existing.sequence, commit_id, checkpoint, journal, kind, request_id, request, result)
                if candidate != existing:
                    raise Conflict('commit id reused with different payload')
                self._db.execute('COMMIT')
                return existing
            last = self._db.execute('SELECT sequence, digest FROM commits ORDER BY sequence DESC LIMIT 1').fetchone()
            if (last[0] if last else 0) != expected:
                raise Conflict('stale sequence')
            item = Commit(expected + 1, commit_id, checkpoint, journal, kind, request_id, request, result)
            self._db.execute('INSERT INTO commits VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                             (item.sequence, commit_id, checkpoint, kind, request_id, request, result, _digest(last[1] if last else _ZERO, item)))
            if _fault:
                _fault('after_commit_row')
            for ordinal, entry in enumerate(journal):
                self._db.execute('INSERT INTO journal VALUES (?, ?, ?)', (item.sequence, ordinal, entry))
                if _fault:
                    _fault('after_journal_row')
            if _fault:
                _fault('before_commit')
            self._db.execute('COMMIT')
            return item
        except BaseException:
            if self._db.in_transaction:
                self._db.execute('ROLLBACK')
            raise

_ROOM_META = "CREATE TABLE metadata (version INTEGER NOT NULL, storage_id TEXT NOT NULL)"
_ROOM_COMMITS = ("CREATE TABLE commits (sequence INTEGER PRIMARY KEY, commit_id TEXT NOT NULL UNIQUE, "
                 "checkpoint BLOB NOT NULL, kind TEXT NOT NULL, request_id TEXT NOT NULL, "
                 "request BLOB NOT NULL, result BLOB NOT NULL, digest BLOB NOT NULL, game_id TEXT NOT NULL)")
_ROOM_SCHEMA = {'metadata': _ROOM_META, 'commits': _ROOM_COMMITS, 'journal': _JOURNAL}
_ROOM_INDEX = 'CREATE INDEX request_lookup ON commits(kind, request_id, sequence)'
_PAYLOADS = ("CREATE TABLE payloads (sequence INTEGER PRIMARY KEY REFERENCES commits(sequence), "
             "job_id TEXT NOT NULL, payload_type TEXT NOT NULL, ref TEXT NOT NULL UNIQUE, "
             "length INTEGER NOT NULL, chunk_count INTEGER NOT NULL, sha256 BLOB NOT NULL)")
_CHUNKS = ("CREATE TABLE payload_chunks (sequence INTEGER NOT NULL REFERENCES payloads(sequence), "
           "ordinal INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY(sequence, ordinal))")
_ROOM_SCHEMA_V3 = {**_ROOM_SCHEMA, 'payloads': _PAYLOADS, 'payload_chunks': _CHUNKS}
CHUNK_SIZE = 1024 * 1024
MAX_PAYLOAD_BYTES = 128 * CHUNK_SIZE
DEFAULT_TOTAL_PAYLOAD_BYTES = 1024 * 1024 * 1024


def _payload_digest(previous, item, manifest):
    h = hashlib.sha256(b'room-v3' + _room_digest(previous, item))
    h.update(b'0' if manifest is None else b'1')
    if manifest is not None:
        for value in manifest:
            value = value if isinstance(value, bytes) else str(value).encode('utf-8')
            h.update(len(value).to_bytes(8, 'big'))
            h.update(value)
    return h.digest()



def _room_digest(previous, item):
    game = item.game_id.encode()
    return hashlib.sha256(b'room-v2' + _digest(previous, item) + len(game).to_bytes(8, 'big') + game).digest()


class RoomSQLiteStore(SQLiteStore):
    """Multi-game store. Version 2 remains the default; version 3 is opt-in.

    Version 3 adds one optional (job_id, payload_type, ref, bytes) payload per
    commit. It is bound to this storage identity, commit game and history.
    References are unique in the database. Data is checked when read by
    reference, while ordinary history validation checks manifests and chunk
    structure without materializing payload bytes. The per-instance total
    logical payload limit defaults to 1 GiB and must be configured consistently
    by all writers; it does not limit SQLite file overhead or provide retention.
    No implicit migration from versions 1 or 2 is performed.

    Instance methods serialize across threads. SQLite CAS rejects stale writes,
    but does not provide process ownership: Room must supply an ownership gate.
    Open and verify scan all history. Normal operations share the instance lock
    and revalidate on SQLite data_version changes from another connection. The
    private connection must not be mutated directly. Hashes detect accidents,
    not malicious edits or rollback. Payloads must not contain HTTP tokens or
    secret keys; Room owns authentication and business replay decisions.
    """

    def __init__(self, connection, storage_id, schema_version=2, max_total_payload_bytes=DEFAULT_TOTAL_PAYLOAD_BYTES):
        if type(schema_version) is not int or schema_version not in (2, 3) or type(max_total_payload_bytes) is not int or max_total_payload_bytes < 0:
            raise ValueError('invalid schema version or total payload limit')
        self.schema_version = schema_version
        self.max_total_payload_bytes = max_total_payload_bytes
        self._db = connection
        self.storage_id = storage_id
        self._lock = threading.RLock()
        self._data_version = None
        self._strict_active = False
        self._strict_lease = None
        self._strict_anchor = None

    @classmethod
    def create(cls, path, storage_id, *, schema_version=2, max_total_payload_bytes=DEFAULT_TOTAL_PAYLOAD_BYTES):
        _text(storage_id)
        if type(schema_version) is not int or schema_version not in (2, 3) or type(max_total_payload_bytes) is not int or max_total_payload_bytes < 0:
            raise ValueError('invalid schema version or total payload limit')
        path = Path(path).absolute()
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        db = None
        try:
            db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('BEGIN IMMEDIATE')
            for sql in (_ROOM_SCHEMA if schema_version == 2 else _ROOM_SCHEMA_V3).values():
                db.execute(sql)
            db.execute(_ROOM_INDEX)
            db.execute('INSERT INTO metadata VALUES (?, ?)', (schema_version, storage_id))
            db.execute('COMMIT')
            return cls(db, storage_id, schema_version, max_total_payload_bytes)
        except BaseException:
            if db is not None:
                db.close()
            raise

    @classmethod
    def open(cls, path, storage_id, *, schema_version=2, max_total_payload_bytes=DEFAULT_TOTAL_PAYLOAD_BYTES):
        _text(storage_id)
        db = sqlite3.connect(Path(path).absolute().as_uri() + '?mode=rw', uri=True,
                             isolation_level=None, check_same_thread=False)
        try:
            db.execute('PRAGMA foreign_keys=ON')
            obj = cls(db, storage_id, schema_version, max_total_payload_bytes)
            obj.verify()
            return obj
        except BaseException:
            db.close()
            raise

    def close(self):
        with self._lock:
            self._db.close()

    def _item(self, row):
        if row is None:
            return None
        entries = self._db.execute('SELECT data FROM journal WHERE sequence=? ORDER BY ordinal', (row[0],)).fetchall()
        return Commit(*row[:3], tuple(x[0] for x in entries), *row[3:7], row[8])

    def _validate_locked(self):
        if self._db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise CorruptStore('integrity check failed')
        objects = self._db.execute("SELECT name, sql FROM sqlite_master WHERE type IN ('table','view','trigger') AND name NOT LIKE 'sqlite_%'").fetchall()
        schema = _ROOM_SCHEMA if self.schema_version == 2 else _ROOM_SCHEMA_V3
        if dict(objects) != schema or len(objects) != len(schema):
            raise CorruptStore('unexpected schema')
        indexes = self._db.execute("SELECT name, sql FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'").fetchall()
        if indexes != [('request_lookup', _ROOM_INDEX)]:
            raise CorruptStore('unexpected indexes')
        if self._db.execute('SELECT version, storage_id FROM metadata').fetchall() != [(self.schema_version, self.storage_id)]:
            raise CorruptStore('wrong version or storage identity')
        if self._db.execute('PRAGMA foreign_key_check').fetchone() is not None:
            raise CorruptStore('orphan journal')
        previous = _ZERO
        bindings = {}
        rows = self._db.execute('SELECT * FROM commits ORDER BY sequence')
        for number, row in enumerate(rows, 1):
            journal = self._db.execute('SELECT ordinal, data FROM journal WHERE sequence=? ORDER BY ordinal', (number,)).fetchall()
            if row[0] != number or [x[0] for x in journal] != list(range(len(journal))):
                raise CorruptStore('history gap')
            try:
                item = Commit(*row[:3], tuple(x[1] for x in journal), *row[3:7], row[8])
                for value in (item.commit_id, item.kind, item.request_id, item.game_id):
                    _text(value)
                for value in (item.checkpoint, item.request, item.result, *item.journal):
                    _bytes(value)
                binding = (item.game_id, item.request)
                key = (item.kind, item.request_id)
                if key in bindings and bindings[key] != binding:
                    raise ValueError('request binding changed')
                bindings[key] = binding
                manifest = self._manifest_locked(number) if self.schema_version == 3 else None
                previous = (_room_digest(previous, item) if self.schema_version == 2 else _payload_digest(previous, item, manifest))
            except (TypeError, ValueError, AttributeError, OverflowError) as exc:
                raise CorruptStore('invalid history') from exc
            if previous != row[7]:
                raise CorruptStore('history checksum mismatch')

    def _manifest_locked(self, sequence):
        row = self._db.execute('SELECT job_id, payload_type, ref, length, chunk_count, sha256 FROM payloads WHERE sequence=?', (sequence,)).fetchone()
        if row is None:
            return None
        job, kind, ref, length, count, digest = row
        try:
            for value in (job, kind, ref):
                _text(value)
                if len(value.encode('utf-8')) > 1024:
                    raise ValueError('identity too long')
            if (type(length) is not int or not 0 <= length <= MAX_PAYLOAD_BYTES or
                type(count) is not int or count != (length + CHUNK_SIZE - 1) // CHUNK_SIZE or
                not isinstance(digest, bytes) or len(digest) != 32):
                raise ValueError('invalid payload manifest')
            chunks = self._db.execute('SELECT ordinal, length(data), typeof(data) FROM payload_chunks WHERE sequence=? ORDER BY ordinal', (sequence,)).fetchall()
            if len(chunks) != count or any(n != i or typ != 'blob' or size != min(CHUNK_SIZE, length - i * CHUNK_SIZE) for i, (n, size, typ) in enumerate(chunks)):
                raise ValueError('invalid payload chunks')
        except (TypeError, ValueError, UnicodeError) as exc:
            raise CorruptStore('invalid payload manifest or chunks') from exc
        return row

    def read_payload(self, *, game_id, job_id, payload_type, ref):
        """Read by bound reference; checksums are not authentication."""
        for value in (game_id, job_id, payload_type, ref):
            _text(value)
        if self.schema_version != 3:
            raise ValueError('payloads require room schema version 3')
        with self._lock:
            try:
                self._begin_operation()
                self._refresh_locked()
                row = self._db.execute('SELECT p.sequence, c.game_id FROM payloads p JOIN commits c ON c.sequence=p.sequence WHERE p.ref=? AND p.job_id=? AND p.payload_type=?', (ref, job_id, payload_type)).fetchone()
                if row is None or row[1] != game_id:
                    raise Conflict('payload binding not found')
                manifest = self._manifest_locked(row[0])
                data = b''.join(chunk[0] for chunk in self._db.execute('SELECT data FROM payload_chunks WHERE sequence=? ORDER BY ordinal', (row[0],)))
                if len(data) != manifest[3] or hashlib.sha256(data).digest() != manifest[5]:
                    raise CorruptStore('payload checksum mismatch')
                self._finish_operation()
                return data
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute('ROLLBACK')
                if _is_corrupt_database(exc):
                    raise CorruptStore('invalid database') from exc
                raise

    def _head_locked(self):
        row = self._db.execute(
            'SELECT sequence, digest, commit_id FROM commits ORDER BY sequence DESC LIMIT 1'
        ).fetchone()
        return row if row is not None else (0, _ZERO, None)

    def strict_transaction(self, lease, callback):
        """Run callback(store) under BEGIN IMMEDIATE; return (result, new_lease).

        None starts cold: full storage verification and the callback share the
        locked snapshot. The callback must authenticate the relevant history
        before relying on the lease. Later calls require the exact latest opaque
        lease from this store; successful calls consume it. External commits,
        including rewrites with recomputed digests, invalidate it without refresh.
        Guarded reads and writes belong inside the callback. The private connection
        must not be accessed. This is not protection against file replacement,
        hostile same-connection access, or whole-database rollback.
        """
        if not callable(callback):
            raise TypeError('callback must be callable')
        with self._lock:
            if self._strict_active:
                raise Conflict('nested strict transaction')
            try:
                self._db.execute('BEGIN IMMEDIATE')
                self._db.execute('SELECT count(*) FROM metadata').fetchone()
                version = self._db.execute('PRAGMA data_version').fetchone()[0]
                if lease is None:
                    self._validate_locked()
                elif lease is not self._strict_lease or self._strict_anchor != (version, self._head_locked()):
                    raise Conflict('strict lease invalid or database changed')
                self._strict_active = True
                result = callback(self)
                if not self._db.in_transaction:
                    raise Conflict('strict transaction was aborted')
                if self._db.execute('PRAGMA data_version').fetchone()[0] != version:
                    raise Conflict('database changed during strict transaction')
                head = self._head_locked()
                self._db.execute('COMMIT')
                new_lease = object()
                self._strict_lease = new_lease
                self._strict_anchor = (version, head)
                self._data_version = version
                return result, new_lease
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute('ROLLBACK')
                if _is_corrupt_database(exc):
                    raise CorruptStore('invalid database') from exc
                raise
            finally:
                self._strict_active = False

    def _begin_operation(self, write=False):
        if self._strict_active:
            if not self._db.in_transaction:
                raise Conflict('strict transaction was aborted')
        else:
            self._db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')

    def _finish_operation(self):
        if self._strict_active:
            if not self._db.in_transaction:
                raise Conflict('strict transaction was aborted')
        else:
            self._db.execute('COMMIT')

    def _refresh_locked(self):
        # Establish the read snapshot before consulting data_version. A writer
        # that commits after this snapshot is observed on the next operation.
        if self._strict_active:
            return
        self._db.execute('SELECT count(*) FROM metadata').fetchone()
        version = self._db.execute('PRAGMA data_version').fetchone()[0]
        if version != self._data_version:
            self._validate_locked()
            self._data_version = version

    def verify(self):
        with self._lock:
            try:
                self._db.execute('BEGIN')
                self._db.execute('SELECT count(*) FROM metadata').fetchone()
                version = self._db.execute('PRAGMA data_version').fetchone()[0]
                self._validate_locked()
                self._db.execute('COMMIT')
                self._data_version = version
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute('ROLLBACK')
                if _is_corrupt_database(exc):
                    raise CorruptStore('invalid database') from exc
                raise

    def _read_many(self, sql, args):
        with self._lock:
            try:
                self._begin_operation()
                self._refresh_locked()
                items = tuple(self._item(row) for row in self._db.execute(sql, args).fetchall())
                self._finish_operation()
                return items
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute('ROLLBACK')
                if _is_corrupt_database(exc):
                    raise CorruptStore('invalid database') from exc
                raise

    def _read(self, sql, args):
        items = self._read_many(sql, args)
        return items[0] if items else None

    def history(self, *, after=0):
        if type(after) is not int or after < 0:
            raise ValueError('after must be a nonnegative integer')
        return self._read_many('SELECT * FROM commits WHERE sequence>? ORDER BY sequence', (after,))

    def requests(self, kind, request_id):
        _text(kind)
        _text(request_id)
        return self._read_many('SELECT * FROM commits WHERE kind=? AND request_id=? ORDER BY sequence', (kind, request_id))

    def commit(self, *, expected, commit_id, game_id, checkpoint, journal, kind, request_id, request, result, payload=None, _fault=None):
        if type(expected) is not int or expected < 0:
            raise ValueError('expected must be a nonnegative integer')
        for value in (commit_id, game_id, kind, request_id):
            _text(value)
        for value in (checkpoint, request, result):
            _bytes(value)
        journal = tuple(_bytes(value) for value in journal)
        manifest = None
        if payload is not None:
            if self.schema_version != 3:
                raise ValueError('payloads require room schema version 3')
            if type(payload) is not tuple or len(payload) != 4:
                raise ValueError('payload must be (job_id, payload_type, ref, bytes)')
            job, payload_type, ref, data = payload
            for value in (job, payload_type, ref):
                _text(value)
                if len(value.encode('utf-8')) > 1024:
                    raise ValueError('identity too long')
            _bytes(data)
            if len(data) > MAX_PAYLOAD_BYTES:
                raise ValueError('payload too large')
            manifest = (job, payload_type, ref, len(data), (len(data) + CHUNK_SIZE - 1) // CHUNK_SIZE, hashlib.sha256(data).digest())
        with self._lock:
            try:
                self._begin_operation(write=True)
                self._refresh_locked()
                existing = self._item(self._db.execute('SELECT * FROM commits WHERE commit_id=?', (commit_id,)).fetchone())
                if existing:
                    candidate = Commit(existing.sequence, commit_id, checkpoint, journal, kind, request_id, request, result, game_id)
                    if candidate != existing or (self.schema_version == 3 and self._manifest_locked(existing.sequence) != manifest):
                        raise Conflict('commit id reused with different payload')
                    if manifest is not None:
                        stored = b''.join(row[0] for row in self._db.execute('SELECT data FROM payload_chunks WHERE sequence=? ORDER BY ordinal', (existing.sequence,)))
                        if stored != data:
                            raise CorruptStore('stored payload differs')
                    self._finish_operation()
                    return existing
                binding = self._db.execute('SELECT game_id, request FROM commits WHERE kind=? AND request_id=? LIMIT 1', (kind, request_id)).fetchone()
                if binding is not None and binding != (game_id, request):
                    raise Conflict('request identity reused with different game or payload')
                last = self._db.execute('SELECT sequence, digest FROM commits ORDER BY sequence DESC LIMIT 1').fetchone()
                if (last[0] if last else 0) != expected:
                    raise Conflict('stale sequence')
                if manifest is not None:
                    total = self._db.execute('SELECT COALESCE(sum(length), 0) FROM payloads').fetchone()[0]
                    if total + len(data) > self.max_total_payload_bytes:
                        raise Conflict('total payload limit exceeded')
                    if self._db.execute('SELECT 1 FROM payloads WHERE ref=?', (ref,)).fetchone():
                        raise Conflict('payload reference already used')
                item = Commit(expected + 1, commit_id, checkpoint, journal, kind, request_id, request, result, game_id)
                self._db.execute('INSERT INTO commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                                 (item.sequence, commit_id, checkpoint, kind, request_id, request, result,
                                  (_room_digest(last[1] if last else _ZERO, item) if self.schema_version == 2 else _payload_digest(last[1] if last else _ZERO, item, manifest)), game_id))
                if _fault:
                    _fault('after_commit_row')
                for ordinal, entry in enumerate(journal):
                    self._db.execute('INSERT INTO journal VALUES (?, ?, ?)', (item.sequence, ordinal, entry))
                    if _fault:
                        _fault('after_journal_row')
                if manifest is not None:
                    self._db.execute('INSERT INTO payloads VALUES (?, ?, ?, ?, ?, ?, ?)', (item.sequence, *manifest))
                    if _fault:
                        _fault('after_payload_manifest')
                    for ordinal, start in enumerate(range(0, len(data), CHUNK_SIZE)):
                        self._db.execute('INSERT INTO payload_chunks VALUES (?, ?, ?)', (item.sequence, ordinal, data[start:start + CHUNK_SIZE]))
                        if _fault:
                            _fault('after_payload_chunk')
                if _fault:
                    _fault('before_commit')
                self._finish_operation()
                return item
            except BaseException as exc:
                if self._db.in_transaction:
                    self._db.execute('ROLLBACK')
                if _is_corrupt_database(exc):
                    raise CorruptStore('invalid database') from exc
                raise
