"""Bounded, data-only training payload format, independent of storage.

The reference is authenticated with an externally managed HMAC key. SHA-256
alone is not authentication or rollback protection. The caller must validate
its durable training job and original model/parameters, and bind the reference
and all chunks to the SAME SQLite transaction before publishing either. Chunk
sinks are provisional until the entire operation and transaction succeed; do
not use a file plus SQLite as an atomic commit. No payload bytes are executed.
"""
import hashlib
import hmac
import json
import re

FORMAT = 'training-payload/v1'
CHUNK_SIZE = 1024 * 1024
MAX_BYTES = 128 * CHUNK_SIZE
MAX_CHUNKS = MAX_BYTES // CHUNK_SIZE
MAX_REFERENCE_BYTES = 32768
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_ID = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
_FIELDS = {'format', 'room_id', 'job_id', 'type', 'length', 'count', 'sha256', 'chunks', 'root'}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def _identity(room_id, job_id, payload_type):
    if any(type(x) is not str or not _ID.fullmatch(x) for x in (room_id, job_id)):
        raise ValueError('invalid room or job identity')
    if payload_type not in ('checkpoint', 'report') or type(payload_type) is not str:
        raise ValueError('invalid payload type')


def _key(key):
    if type(key) is not bytes or len(key) < 32:
        raise ValueError('authentication key must be at least 32 bytes')


def _root(chunks):
    return hashlib.sha256(b'training-payload-chunks/v1\0' + _canonical(chunks)).hexdigest()


def _manifest(m):
    if type(m) is not dict or set(m) != _FIELDS or m['format'] != FORMAT:
        raise ValueError('invalid manifest')
    _identity(m['room_id'], m['job_id'], m['type'])
    length, count, chunks = m['length'], m['count'], m['chunks']
    if (type(length) is not int or not 0 <= length <= MAX_BYTES or
            type(count) is not int or count != (length + CHUNK_SIZE - 1) // CHUNK_SIZE or
            count > MAX_CHUNKS or type(chunks) is not list or len(chunks) != count):
        raise ValueError('invalid payload length or count')
    if any(type(x) is not str or not _HEX.fullmatch(x) for x in chunks):
        raise ValueError('invalid chunk digest')
    if any(type(m[x]) is not str or not _HEX.fullmatch(m[x]) for x in ('sha256', 'root')):
        raise ValueError('invalid digest')
    if not hmac.compare_digest(m['root'], _root(chunks)):
        raise ValueError('invalid digest root')


def _read_chunk(source, limit):
    # Some streams legally return fewer bytes than requested before EOF.
    parts, size = [], 0
    while size < limit:
        part = source.read(limit - size)
        if type(part) is not bytes or len(part) > limit - size:
            raise ValueError('invalid stream read')
        if not part:
            break
        parts.append(part)
        size += len(part)
    return b''.join(parts)


def prepare(source, *, room_id, job_id, payload_type, key, put_chunk):
    """Stream source to provisional put_chunk(index, bytes); return small reference.

    A failure may have called put_chunk already. The caller must roll back or
    discard all provisional chunks and must never publish a partial payload.
    """
    _identity(room_id, job_id, payload_type)
    _key(key)
    digests, total, whole = [], 0, hashlib.sha256()
    while True:
        chunk = _read_chunk(source, CHUNK_SIZE)
        if not chunk:
            break
        if total + len(chunk) > MAX_BYTES:
            raise ValueError('payload too large')
        whole.update(chunk)
        digests.append(hashlib.sha256(chunk).hexdigest())
        put_chunk(len(digests) - 1, chunk)
        total += len(chunk)
    manifest = dict(format=FORMAT, room_id=room_id, job_id=job_id, type=payload_type,
                    length=total, count=len(digests), sha256=whole.hexdigest(),
                    chunks=digests, root=_root(digests))
    mac = hmac.new(key, b'training-payload-reference/v1\0' + _canonical(manifest), hashlib.sha256).hexdigest()
    return _canonical({'manifest': manifest, 'hmac_sha256': mac})


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate key')
        result[k] = v
    return result


def open_reference(reference, *, room_id, job_id, payload_type, key):
    """Authenticate and validate a reference against caller-supplied identity."""
    _identity(room_id, job_id, payload_type)
    _key(key)
    if type(reference) is not bytes or len(reference) > MAX_REFERENCE_BYTES:
        raise ValueError('invalid reference size or type')
    try:
        envelope = json.loads(reference.decode('ascii'), object_pairs_hook=_pairs,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
        if type(envelope) is not dict or set(envelope) != {'manifest', 'hmac_sha256'}:
            raise ValueError('invalid reference')
        manifest, mac = envelope['manifest'], envelope['hmac_sha256']
        _manifest(manifest)
        expected = hmac.new(key, b'training-payload-reference/v1\0' + _canonical(manifest), hashlib.sha256).hexdigest()
        if type(mac) is not str or not hmac.compare_digest(mac, expected):
            raise ValueError('reference authentication failed')
        if (manifest['room_id'], manifest['job_id'], manifest['type']) != (room_id, job_id, payload_type):
            raise ValueError('reference identity mismatch')
        return manifest
    except (UnicodeError, json.JSONDecodeError, RecursionError, TypeError, KeyError) as exc:
        raise ValueError('invalid reference') from exc


def verify_chunks(reference, chunks, *, room_id, job_id, payload_type, key, put_chunk):
    """Validate ordered (index, bytes) records, streaming to a provisional sink.

    The sink must not expose or consume bytes until this function succeeds;
    on error discard its output. The authenticated manifest alone does not prove
    that the durable job or its model and parameters are the intended ones.
    """
    m = open_reference(reference, room_id=room_id, job_id=job_id, payload_type=payload_type, key=key)
    whole, total, seen = hashlib.sha256(), 0, 0
    for record in chunks:
        if type(record) not in (tuple, list) or len(record) != 2:
            raise ValueError('invalid chunk record')
        index, data = record
        if type(index) is not int or index != seen or seen >= m['count'] or type(data) is not bytes:
            raise ValueError('unexpected chunk')
        expected_size = min(CHUNK_SIZE, m['length'] - total)
        if len(data) != expected_size or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), m['chunks'][seen]):
            raise ValueError('damaged chunk')
        whole.update(data)
        total += len(data)
        seen += 1
        put_chunk(index, data)
    if seen != m['count'] or total != m['length'] or not hmac.compare_digest(whole.hexdigest(), m['sha256']):
        raise ValueError('incomplete or damaged payload')
    return m
