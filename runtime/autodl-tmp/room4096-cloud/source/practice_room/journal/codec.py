"""Tagged JSON values for inspection and deterministic revision fingerprints."""

import json
import math


def json_text(value, *, canonical=False):
    """Serialize a JSON-ready value compactly (canonical sorts object keys)."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'), sort_keys=canonical)


def canonical_value_bytes(value):
    """Canonical UTF-8 for supported Python values, including RNG getstate()."""
    return json_text(encode_value(value), canonical=True).encode('utf-8')


def encode_value(value):
    """Detach supported types; reject cycles, arbitrary objects and non-finite values."""
    return _encode(value, set())


def _encode(value, active):
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError('non-finite numbers are not JSON values')
        return value
    if kind not in (dict, list, tuple, set, frozenset):
        raise TypeError('unsupported snapshot type: ' + kind.__name__)
    ident = id(value)
    if ident in active:
        raise ValueError('cyclic snapshot value')
    active.add(ident)
    try:
        if kind is list:
            return [_encode(item, active) for item in value]
        if kind in (tuple, set, frozenset):
            items = [_encode(item, active) for item in value]
            if kind is not tuple:
                items.sort(key=lambda item: json_text(item, canonical=True))
            return {'$type': kind.__name__, 'items': items}
        if '$type' not in value and all(type(key) is str for key in value):
            return {key: _encode(item, active) for key, item in value.items()}
        pairs = [[_encode(key, active), _encode(item, active)] for key, item in value.items()]
        pairs.sort(key=lambda pair: json_text(pair[0], canonical=True))
        return {'$type': 'mapping', 'items': pairs}
    finally:
        active.remove(ident)


def require_wire_value(value):
    """Reject Python-only types that json.dumps would silently coerce."""
    try:
        _check_wire(value)
    except RecursionError as exc:
        raise ValueError('cyclic or excessively nested encoded value') from exc


def _check_wire(value):
    kind = type(value)
    if value is None or kind in (bool, int, str) or (kind is float and math.isfinite(value)):
        return
    if kind is list:
        for item in value:
            _check_wire(item)
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError('encoded object keys must be strings')
            _check_wire(item)
        return
    raise ValueError('invalid encoded value')


def decode_value(value):
    """Decode one v2/v3 encoded value for inspection; reject malformed tags."""
    require_wire_value(value)
    try:
        return _decode(value)
    except (TypeError, RecursionError) as exc:
        raise ValueError('invalid encoded value') from exc


def _decode(value):
    kind = type(value)
    if kind is list:
        return [_decode(item) for item in value]
    if kind is not dict:
        return value
    if '$type' not in value:
        return {key: _decode(item) for key, item in value.items()}
    if set(value) != {'$type', 'items'} or type(value['items']) is not list:
        raise ValueError('invalid encoded tag')
    tag, items = value['$type'], value['items']
    if tag == 'tuple':
        return tuple(_decode(item) for item in items)
    if tag in ('set', 'frozenset'):
        result = (set if tag == 'set' else frozenset)(_decode(item) for item in items)
        if len(result) != len(items):
            raise ValueError('duplicate encoded set member')
        return result
    if tag == 'mapping':
        result = {}
        for pair in items:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError('invalid encoded mapping pair')
            key, item = _decode(pair[0]), _decode(pair[1])
            if key in result:
                raise ValueError('duplicate encoded mapping key')
            result[key] = item
        return result
    raise ValueError('unknown encoded tag')
