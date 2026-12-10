"""Bounded, episode-scoped reuse of visible-panel fact rows."""

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import json
from math import copysign, isfinite
import os
from sys import getsizeof
from threading import Lock
import weakref

from .jc_decision_cache import _ProjectedRows
from .jc_visible_room import fact_rows, fact_rows_at, _emit_string_fact_row, _small_numeric_list


_CACHES = weakref.WeakKeyDictionary()
_CACHES_LOCK = Lock()
visible_cache_namespace = ContextVar('visible_cache_namespace', default=None)


@contextmanager
def episode_cache_namespace(namespace):
    token = visible_cache_namespace.set(namespace)
    try:
        yield
    finally:
        visible_cache_namespace.reset(token)


def _limit(name, default):
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _entry_size(key, rows):
    # Charge mapping bookkeeping plus the retained key and rows. Shared
    # objects are counted once within an entry and conservatively per entry.
    size = 128
    seen = set()
    pending = [key, rows]
    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        size += getsizeof(value)
        if type(value) in (tuple, list):
            pending.extend(value)
    return size


class _OwnerFactCache:
    def __init__(self):
        self.max_entries = min(65536, _limit('UMA_VISIBLE_CACHE_MAX_ENTRIES', 16384))
        self.max_bytes = _limit('UMA_VISIBLE_CACHE_MAX_BYTES', 32 * 1024 * 1024)
        self.lock = Lock()
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return entry[0]

    def put(self, key, rows):
        if not self.max_entries or not self.max_bytes:
            return
        size = _entry_size(key, rows)
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.bytes -= old[1]
            if size > self.max_bytes:
                return
            while len(self.entries) >= self.max_entries or self.bytes + size > self.max_bytes:
                _, (_, removed_size) = self.entries.popitem(last=False)
                self.bytes -= removed_size
            self.entries[key] = (rows, size)
            self.bytes += size


def _cache(owner, *, create=True):
    try:
        with _CACHES_LOCK:
            cache = _CACHES.get(owner)
            if cache is None and create:
                cache = _OwnerFactCache()
                _CACHES[owner] = cache
            return cache
    except TypeError:
        return None


def clear_owner_cache(owner):
    try:
        with _CACHES_LOCK:
            _CACHES.pop(owner, None)
    except TypeError:
        pass


def cache_stats(owner):
    cache = _cache(owner, create=False)
    if cache is None:
        return dict(entries=0, bytes=0, max_entries=0, max_bytes=0)
    with cache.lock:
        return dict(entries=len(cache.entries), bytes=cache.bytes,
                    max_entries=cache.max_entries, max_bytes=cache.max_bytes)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


class _UnsupportedFingerprint(Exception):
    pass


_BOOL, _FLOAT, _LIST, _TUPLE, _MAP = range(5)


def _sorted_keys(value):
    if type(value) is dict and all(type(key) is str for key in value):
        return sorted(value)
    return sorted(value, key=lambda key: (type(key).__name__, key))


def _fingerprint(value):
    kind = type(value)
    if kind is int or kind is str or value is None:
        return value
    if kind is bool:
        return (_BOOL, value)
    if kind is float and isfinite(value):
        return (_FLOAT, value, copysign(1., value) if value == 0. else None)
    if isinstance(value, (list, tuple)):
        return (_LIST if isinstance(value, list) else _TUPLE, *map(_fingerprint, value))
    if isinstance(value, Mapping):
        keys = _sorted_keys(value)
        if any(type(key) not in (int, str) for key in keys):
            raise _UnsupportedFingerprint
        return (_MAP, *((key, _fingerprint(value[key])) for key in keys))
    raise _UnsupportedFingerprint


def _ordered_fingerprint(value):
    """Use the same type tags, while preserving projected mapping order."""
    kind = type(value)
    if kind is int or kind is str or value is None:
        return value
    if kind is bool:
        return (_BOOL, value)
    if kind is float and isfinite(value):
        return (_FLOAT, value, copysign(1., value) if value == 0. else None)
    if kind is dict:
        pairs = []
        for key, child in value.items():
            if type(key) is not str and type(key) is not int:
                raise _UnsupportedFingerprint
            pairs.append((key, _ordered_fingerprint(child)))
        return (_MAP, *pairs)
    if kind is list or kind is tuple:
        return (_LIST if kind is list else _TUPLE, *map(_ordered_fingerprint, value))
    raise _UnsupportedFingerprint


def _cached_rows(cache, key, build, *args):
    rows = cache.get(key)
    if rows is None:
        rows = tuple(build(*args))
        cache.put(key, rows)
    return rows


def _whole_rows(cache, namespace, section, value):
    try:
        fingerprint = _fingerprint(value)
    except _UnsupportedFingerprint:
        return fact_rows(section, value)
    return _cached_rows(cache, (namespace, 'fact', section, fingerprint), fact_rows, section, value)


def _field_rows(cache, namespace, section, key, child):
    try:
        fingerprint = _fingerprint(child)
    except _UnsupportedFingerprint:
        return fact_rows_at(section, child, (key,), ())
    return _cached_rows(cache, (namespace, 'field', section, key, fingerprint),
                        fact_rows_at, section, child, (key,), ())


def fact_rows_cached(owner, section, value):
    cache = _cache(owner)
    if cache is None:
        return fact_rows(section, value)
    return list(_whole_rows(cache, visible_cache_namespace.get(), section, value))


def _sequence_rows(cache, namespace, section, value, path):
    if type(value) is _ProjectedRows:
        for i, (child, fingerprint) in enumerate(zip(value, value.fingerprints, strict=True)):
            positions = (i,)
            if fingerprint is None:
                yield from fact_rows_at(section, child, path, positions)
            else:
                key = (namespace, 'elem', section, path, i, fingerprint)
                yield from _cached_rows(cache, key, fact_rows_at, section, child, path, positions)
        return
    if all(type(child) is str for child in value):
        for i, child in enumerate(value):
            yield _emit_string_fact_row(section, path, (i,), child)
        return
    for i, child in enumerate(value):
        positions = (i,)
        try:
            fingerprint = _fingerprint(child)
        except _UnsupportedFingerprint:
            yield from fact_rows_at(section, child, path, positions)
        else:
            key = (namespace, 'elem', section, path, i, fingerprint)
            yield from _cached_rows(cache, key, fact_rows_at, section, child, path, positions)


def split_fact_rows(owner, section, value):
    """Reuse unchanged fields and list elements at their original positions."""
    cache = _cache(owner)
    if cache is None:
        return fact_rows(section, value)
    namespace = visible_cache_namespace.get()
    if isinstance(value, dict) and value:
        rows = []
        for key in _sorted_keys(value):
            if type(key) not in (int, str):
                return fact_rows(section, value)
            child = value[key]
            if isinstance(child, (list, tuple)) and child and not _small_numeric_list(child):
                rows.extend(_sequence_rows(cache, namespace, section, child, (key, None)))
            else:
                rows.extend(_field_rows(cache, namespace, section, key, child))
        return rows
    if isinstance(value, (list, tuple)) and value and not _small_numeric_list(value):
        return list(_sequence_rows(cache, namespace, section, value, (None,)))
    return list(_whole_rows(cache, namespace, section, value))


def list_cached(owner, name, fingerprint, build):
    cache = _cache(owner)
    if cache is None:
        return build()
    try:
        token = _fingerprint(fingerprint)
    except _UnsupportedFingerprint:
        return build()
    return list(_cached_rows(cache, (visible_cache_namespace.get(), 'list', name, token), build))
