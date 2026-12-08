"""Official Taiwan Traditional Chinese (台服) skill name lookup table.

Built deterministically from the pinned BWIKI snapshot (`BWIKI_ROWS` and
`BWIKI_JP_ROWS` in `skill_prices.py`). Supports lookup by Japanese name,
Simplified Chinese name, Traditional Chinese name, circle variants (`◯`/`○`),
or numeric skill ID string/int. Display-only; does not alter engine keys.
"""
from __future__ import annotations

from functools import lru_cache
import unicodedata

from skill_prices import BWIKI_JP_ROWS, BWIKI_ROWS, canonical_skill_name


def _norm(name: str) -> str:
    return unicodedata.normalize('NFKC', name).replace('◯', '○').strip()


@lru_cache(maxsize=1)
def build_tw_skill_map() -> dict[str, str]:
    """Return a normalized-key -> Taiwan Traditional Chinese skill name map."""
    mapping: dict[str, str] = {}
    # 1. All 1,815 BWIKI rows: (page, id, traditional, simplified, ...)
    for row in BWIKI_ROWS:
        sid, tw, simp = row[1], row[2], row[3]
        if not tw:
            continue
        if sid:
            mapping.setdefault(str(sid), tw)
        for alias in (tw, simp):
            if alias:
                mapping.setdefault(alias, tw)
                mapping.setdefault(_norm(alias), tw)
                mapping.setdefault(canonical_skill_name(alias), tw)
    # 2. All 1,589 JP -> TW rows: (id, jp, tw)
    for sid, jp, tw in BWIKI_JP_ROWS:
        if not tw:
            continue
        if sid:
            mapping.setdefault(str(sid), tw)
        for alias in (jp, tw):
            if alias:
                mapping.setdefault(alias, tw)
                mapping.setdefault(_norm(alias), tw)
                mapping.setdefault(canonical_skill_name(alias), tw)
    return mapping


def taiwan_skill_name(name_or_id: str | int) -> str:
    """Resolve a skill name or numeric ID to its Taiwan Traditional Chinese name.

    Falls back to the input string unchanged if no Taiwan name is recorded.
    """
    raw = str(name_or_id)
    table = build_tw_skill_map()
    for key in (raw, _norm(raw), canonical_skill_name(raw)):
        hit = table.get(key)
        if hit is not None:
            return hit
    # Handle composite labels like "飞跃的预感（飛躍の予感）"
    if '（' in raw:
        head = raw.split('（', 1)[0].strip()
        hit = table.get(head) or table.get(_norm(head))
        if hit is not None:
            return hit
    return raw
