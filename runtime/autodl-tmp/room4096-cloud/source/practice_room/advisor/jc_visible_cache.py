"""Reuse visible-panel fact rows when a section value is unchanged.

The fingerprint is the canonical JSON of the exact value passed to fact_rows.
A hit returns the previous rows and does not hash that section again. Dict
sections are split by key, so an unchanged key survives a change in another key.
"""
import json
import weakref

_CACHES = weakref.WeakKeyDictionary()


def _cache(owner):
    try:
        cache = _CACHES.get(owner)
        if cache is None:
            cache = {}
            _CACHES[owner] = cache
        return cache
    except TypeError:
        return None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def fact_rows_cached(owner, section, value):
    from .jc_visible_room import fact_rows

    token = canonical(value)
    cache = _cache(owner)
    if cache is None:
        return fact_rows(section, value)
    key = (section, token)
    hit = cache.get(key)
    if hit is not None:
        return hit
    rows = fact_rows(section, value)
    cache[key] = rows
    return rows


def split_fact_rows(owner, section, value):
    """Match fact_rows(section, value), reusing any unchanged dict key."""
    if not isinstance(value, dict) or not value:
        return fact_rows_cached(owner, section, value)
    rows = []
    for key in sorted(value, key=lambda item: (type(item).__name__, item)):
        rows.extend(fact_rows_cached(owner, section, {key: value[key]}))
    return rows


def list_cached(owner, name, fingerprint, build):
    cache = _cache(owner)
    if cache is None:
        return build()
    key = (name, fingerprint)
    hit = cache.get(key)
    if hit is not None:
        return hit
    rows = build()
    cache[key] = rows
    return rows
