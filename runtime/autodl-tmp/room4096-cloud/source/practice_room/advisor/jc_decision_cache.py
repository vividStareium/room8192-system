"""Opt-in caches for read-only decisions and settled public panel records."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import os
from sys import getsizeof


_DEFAULT_PANEL_BYTES = 8 * 1024 * 1024
_MAX_PANEL_BYTES = 16 * 1024 * 1024
_MISSING = object()
_ATOMIC = frozenset((int, float, str, bool, bytes, type(None)))


def _enabled(name, environ):
    return (os.environ if environ is None else environ).get(name, '0').strip().lower() in (
        '1', 'true', 'on')


def decision_read_cache_enabled(environ=None):
    return _enabled('UMA_DECISION_READ_CACHE', environ)


def incremental_panel_proj_enabled(environ=None):
    return _enabled('UMA_INCREMENTAL_PANEL_PROJ', environ)


def panel_projection_cache_max_bytes(environ=None):
    env = os.environ if environ is None else environ
    try:
        limit = int(env.get('UMA_PANEL_PROJ_CACHE_MAX_BYTES', _DEFAULT_PANEL_BYTES))
    except (TypeError, ValueError):
        return _DEFAULT_PANEL_BYTES
    return min(_MAX_PANEL_BYTES, max(0, limit))


def _state_guard(game):
    return (
        getattr(game, 'turn', None), getattr(game, 'hp', None),
        getattr(game, 'max_hp', None), getattr(game, 'mood', None),
        getattr(game, 'skill_pt', None),
        len(getattr(game, 'skills', ())), len(getattr(game, 'hints', ())),
        len(getattr(game, 'conditions', ())), len(getattr(game, 'event_outcomes', ())),
        len(getattr(game, 'race_results', ())), len(getattr(game, 'log', ())),
        bool(getattr(game, 'pending_events', False)), bool(getattr(game, 'final_shop', False)),
        bool(getattr(game, 'done', False)), bool(getattr(game, 'failed', False)),
        tuple(getattr(game, 'stats', ())),
    )


def _copy_value(value):
    kind = type(value)
    if kind in _ATOMIC:
        return value
    if kind is list:
        return [child if type(child) in _ATOMIC else _copy_value(child) for child in value]
    if kind is dict:
        return {key: child if type(child) in _ATOMIC else _copy_value(child)
                for key, child in value.items()}
    if kind is tuple:
        return tuple(map(_copy_value, value))
    return deepcopy(value)


class _DecisionReadCache:
    def __init__(self, game):
        self.game = game
        self.guard = _MISSING
        self.values = {}
        self.hits = self.misses = 0

    def read(self, method_name, args=(), kwargs=(), *, borrow=False):
        """Borrowed snapshots are for audited read-only callers within this scope."""
        guard = _state_guard(self.game)
        if guard != self.guard:
            self.values.clear()
            self.guard = guard
        key = (id(self.game), guard, method_name, args, kwargs)
        snapshot = self.values.get(key, _MISSING)
        if snapshot is _MISSING:
            self.misses += 1
            value = getattr(self.game, method_name)(*args, **dict(kwargs))
            snapshot = _copy_value(value)
            self.values[key] = snapshot
        else:
            self.hits += 1
        return snapshot if borrow else _copy_value(snapshot)


_DECISION_CACHE: ContextVar[_DecisionReadCache | None] = ContextVar(
    'room256_decision_read_cache', default=None)


@contextmanager
def decision_read_scope(game, *, enabled=None):
    if enabled is None:
        enabled = decision_read_cache_enabled()
    if not enabled and _DECISION_CACHE.get() is None:
        yield None
        return
    cache = _DecisionReadCache(game) if enabled else None
    token = _DECISION_CACHE.set(cache)
    try:
        yield cache
    finally:
        _DECISION_CACHE.reset(token)


def cached_previews(game, *, cache=False, _borrow=False):
    scope = _DECISION_CACHE.get()
    if scope is None or scope.game is not game or type(cache) is not bool:
        return game.previews(cache=cache)
    return scope.read('previews', kwargs=(('cache', cache),), borrow=_borrow)


def cached_skill_shop(game, *, _borrow=False):
    scope = _DECISION_CACHE.get()
    if scope is None or scope.game is not game:
        return game.skill_shop()
    return scope.read('skill_shop', borrow=_borrow)


def cached_legal_actions(game, *, _borrow=False):
    scope = _DECISION_CACHE.get()
    if scope is None or scope.game is not game:
        return game.legal_actions()
    return scope.read('legal_actions', borrow=_borrow)


def decision_cache_stats():
    cache = _DECISION_CACHE.get()
    return dict(hits=0, misses=0) if cache is None else dict(hits=cache.hits, misses=cache.misses)


def _retained_size(key, value):
    # Conservatively charge shared objects again when they occur in different entries.
    size = 0
    seen = set()
    pending = [key, value]
    while pending:
        child = pending.pop()
        identity = id(child)
        if identity in seen:
            continue
        seen.add(identity)
        size += getsizeof(child)
        if type(child) in (list, tuple):
            pending.extend(child)
        elif type(child) is dict:
            pending.extend(child.keys())
            pending.extend(child.values())
    # The mapping value is a pair holding the snapshot and its size charge.
    return size + getsizeof((None, None)) + getsizeof(size)


class _BoundedPanelProjCache:
    __slots__ = ('max_bytes', 'entries', '_payload_bytes', 'hits', 'misses')

    def __init__(self, max_bytes):
        self.max_bytes = min(_MAX_PANEL_BYTES, max(0, max_bytes))
        self.entries = OrderedDict()
        self._payload_bytes = self.hits = self.misses = 0

    @property
    def bytes(self):
        if not self.entries:
            return 0
        return getsizeof(self) + getsizeof(self.entries) + self._payload_bytes

    def project(self, prefix, record, build, *, borrow=False):
        from .jc_visible_cache import _fingerprint, _ordered_fingerprint, _UnsupportedFingerprint

        if not self.max_bytes:
            value = build(record)
            return (value, None) if borrow else value
        try:
            key = (*prefix, _ordered_fingerprint(record))
        except (_UnsupportedFingerprint, RecursionError):
            value = build(record)
            return (value, None) if borrow else value
        entry = self.entries.get(key)
        if entry is not None:
            self.hits += 1
            self.entries.move_to_end(key)
            return entry[0] if borrow else _copy_value(entry[0][0])
        self.misses += 1
        snapshot = _copy_value(build(record))
        # The fact encoder can reuse this exact key for a borrowed row at any position.
        prepared = (snapshot, _fingerprint(snapshot))
        size = _retained_size(key, prepared)
        if size + getsizeof(self) + _SINGLE_ENTRY_BYTES <= self.max_bytes:
            self.entries[key] = prepared, size
            self._payload_bytes += size
            while self.bytes > self.max_bytes:
                _, (_, removed) = self.entries.popitem(last=False)
                self._payload_bytes -= removed
            if not self.entries:
                self.entries.clear()
        return prepared if borrow else _copy_value(snapshot)


class _ProjectedRows(list):
    """Borrowed only between room_items and split_fact_rows in the same call."""

    def __init__(self, prepared):
        super().__init__()
        self.fingerprints = []
        for row, fingerprint in prepared:
            if row is not None:
                self.append(row)
                self.fingerprints.append(fingerprint)


_SINGLE_ENTRY_BYTES = getsizeof(OrderedDict.fromkeys((None,)))
_PANEL_PROJ_CACHE: ContextVar[_BoundedPanelProjCache | None] = ContextVar(
    'room256_panel_projection_cache', default=None)


@contextmanager
def panel_projection_scope(*, enabled=None, max_bytes=None):
    if enabled is None:
        enabled = incremental_panel_proj_enabled()
    existing = _PANEL_PROJ_CACHE.get()
    if not enabled and existing is None:
        yield None
        return
    # Nested rollouts share one budget. Full value keys allow forked games to share safely.
    cache = None
    if enabled:
        cache = existing
        if cache is None or max_bytes is not None:
            cache = _BoundedPanelProjCache(
                panel_projection_cache_max_bytes() if max_bytes is None else max_bytes)
    token = _PANEL_PROJ_CACHE.set(cache)
    try:
        yield cache
    finally:
        _PANEL_PROJ_CACHE.reset(token)
