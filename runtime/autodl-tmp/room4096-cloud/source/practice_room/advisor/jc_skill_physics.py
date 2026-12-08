"""Offline Japan Cup (2400m Turf Middle Senko) physical-effect features for skills.

Reads directly from the pinned native SkillCatalog (`master_sim.db` +
`alpha_selected.json`) when installed, with graceful zero-fallback if native
data is absent. Purely read-only and cached.
"""
from __future__ import annotations

from functools import lru_cache
import os
import re

from practice_room.japan_cup import skills as jc_skills


SKILL_PHYSICS_FIELDS = (
    'phys_jc_applicable',
    'phys_is_gold_or_evo',
    'phys_is_speed',
    'phys_speed_val',
    'phys_is_accel',
    'phys_accel_val',
    'phys_is_recovery',
    'phys_recovery_val',
    'phys_duration',
    'phys_phase_early',
    'phys_phase_mid',
    'phys_phase_late',
)
SKILL_PHYSICS_DIM = len(SKILL_PHYSICS_FIELDS)

CARD_EXTRA_FIELDS = (
    'char_id_0', 'char_id_1', 'char_id_2', 'char_id_3',
    'card_jc_skills_div8',
    'card_jc_speed_max',
    'card_jc_accel_max',
    'card_jc_recovery_div4',
    'card_jc_gold_div4',
    'card_jc_late_div4',
    'card_jc_mid_div4',
    'card_jc_duration_mean',
)
CARD_EXTRA_DIM = len(CARD_EXTRA_FIELDS)

_ZERO_PHYS = (0.0,) * SKILL_PHYSICS_DIM
_CACHED_CATALOG = None


def _safe_catalog():
    global _CACHED_CATALOG
    if _CACHED_CATALOG is not None:
        return _CACHED_CATALOG
    try:
        from practice_room.japan_cup import jc_training_release
        try:
            cat = jc_training_release.shop_catalog()
        except Exception:
            cat = None
        if cat is not None:
            _CACHED_CATALOG = cat
            return cat
        selection = jc_training_release._selection(os.environ)
        if selection is not None:
            cat = jc_training_release._binding(*selection).catalog
            if cat is not None:
                _CACHED_CATALOG = cat
                return cat
    except Exception:
        pass
    try:
        cat = jc_skills.load_skill_catalog()
        if cat is not None:
            _CACHED_CATALOG = cat
            return cat
    except Exception:
        pass
    return None


def _parse_alpha_row(row: dict) -> tuple[float, ...]:
    rarity = int(row.get('rarity') or 1)
    is_gold = 1.0 if rarity >= 2 else 0.0
    alts = row.get('alternatives') or []
    if not alts:
        return _ZERO_PHYS
    best_speed = 0.0
    best_accel = 0.0
    best_rec = 0.0
    best_dur = 0.0
    p_early = p_mid = p_late = 0.0
    applicable = 0.0
    for alt in alts:
        cond = str(alt.get('condition') or '')
        pre = str(alt.get('precondition') or '')
        if not jc_skills._impossible(cond) and not jc_skills._impossible(pre):
            applicable = 1.0
        full_c = cond + '&' + pre
        if any(k in full_c for k in ('phase==0', 'phase_random==0', 'phase_firsthalf_random==0', 'distance_rate<=30')):
            p_early = 1.0
        if any(k in full_c for k in ('phase==1', 'phase_random==1', 'phase_firsthalf_random==1', 'phase_laterhalf_random==1', 'phase_firstquarter_random==1', 'corner_random', 'all_corner_random')):
            p_mid = 1.0
        if any(k in full_c for k in ('phase>=2', 'phase==2', 'phase==3', 'phase_random==2', 'phase_firsthalf_random==2', 'phase_firstquarter_random==2', 'is_lastspurt', 'is_finalcorner', 'is_last_straight', 'remain_distance<=', 'lastspurt')):
            p_late = 1.0
        dur = max(0.0, float(alt.get('baseDuration') or 0)) / 50000.0
        if dur > best_dur:
            best_dur = min(2.0, dur)
        for ef in alt.get('effects') or []:
            t = int(ef.get('type') or 0)
            val = float(ef.get('modifier') or 0)
            if t in (27, 22):
                best_speed = max(best_speed, min(2.0, val / 5000.0))
            elif t == 31:
                best_accel = max(best_accel, min(2.0, val / 5000.0))
            elif t == 9:
                best_rec = max(best_rec, min(2.0, val / 550.0))
    return (
        applicable,
        is_gold,
        1.0 if best_speed > 0 else 0.0,
        best_speed,
        1.0 if best_accel > 0 else 0.0,
        best_accel,
        1.0 if best_rec > 0 else 0.0,
        best_rec,
        best_dur,
        p_early,
        p_mid,
        p_late,
    )


def _parse_global_row(row: dict) -> tuple[float, ...]:
    rarity = int(row.get('rarity') or 1)
    is_gold = 1.0 if rarity >= 2 else 0.0
    cond = str(row.get('condition_1') or '')
    pre = str(row.get('precondition_1') or '')
    applicable = 1.0 if (not jc_skills._impossible(cond) and not jc_skills._impossible(pre)) else 0.0
    full_c = cond + '&' + pre
    p_early = 1.0 if any(k in full_c for k in ('phase==0', 'phase_random==0')) else 0.0
    p_mid = 1.0 if any(k in full_c for k in ('phase==1', 'phase_random==1', 'corner_random', 'all_corner_random')) else 0.0
    p_late = 1.0 if any(k in full_c for k in ('phase>=2', 'phase==2', 'phase==3', 'is_lastspurt', 'is_finalcorner', 'is_last_straight', 'remain_distance<=')) else 0.0
    dur = min(2.0, max(0.0, float(row.get('float_ability_time_1') or 0)) / 50000.0)
    best_speed = best_accel = best_rec = 0.0
    for slot in (1, 2, 3):
        t = int(row.get(f'ability_type_1_{slot}') or 0)
        val = float(row.get(f'float_ability_value_1_{slot}') or 0)
        if t in (27, 22):
            best_speed = max(best_speed, min(2.0, val / 5000.0))
        elif t == 31:
            best_accel = max(best_accel, min(2.0, val / 5000.0))
        elif t == 9:
            best_rec = max(best_rec, min(2.0, val / 550.0))
    return (
        applicable,
        is_gold,
        1.0 if best_speed > 0 else 0.0,
        best_speed,
        1.0 if best_accel > 0 else 0.0,
        best_accel,
        1.0 if best_rec > 0 else 0.0,
        best_rec,
        dur,
        p_early,
        p_mid,
        p_late,
    )


@lru_cache(maxsize=2048)
def _lookup_skill_physics(s: str) -> tuple[float, ...]:
    cat = _CACHED_CATALOG
    if cat is None:
        return _ZERO_PHYS
    ids = jc_skills._ids(s)
    if not ids and '（' in s:
        ids = jc_skills._ids(s.split('（', 1)[0].strip())
    if not ids:
        return _ZERO_PHYS
    sid = sorted(ids)[0]
    if sid in cat.alpha_rows:
        return _parse_alpha_row(cat.alpha_rows[sid])
    if sid in cat.global_rows:
        return _parse_global_row(cat.global_rows[sid])
    return _ZERO_PHYS


def skill_physics_vector(name_or_id: str | int | None) -> tuple[float, ...]:
    """Return the 12-dim Japan Cup physics vector for a skill name or numeric ID."""
    if name_or_id is None:
        return _ZERO_PHYS
    if _safe_catalog() is None:
        return _ZERO_PHYS
    s = str(name_or_id).strip()
    if not s:
        return _ZERO_PHYS
    return _lookup_skill_physics(s)


def summarize_skill_list_physics(skill_names) -> tuple[float, ...]:
    """Summarize a collection of skill names into an 8-dim card/event physics vector."""
    if not skill_names:
        return (0.0,) * 8
    jc_cnt = 0
    spd_max = acc_max = 0.0
    rec_cnt = gold_cnt = late_cnt = mid_cnt = 0
    dur_sum = 0.0
    for nm in skill_names:
        v = skill_physics_vector(nm)
        if v[0] > 0.5:
            jc_cnt += 1
            spd_max = max(spd_max, v[3])
            acc_max = max(acc_max, v[5])
            if v[6] > 0.5:
                rec_cnt += 1
            if v[1] > 0.5:
                gold_cnt += 1
            if v[11] > 0.5:
                late_cnt += 1
            if v[10] > 0.5:
                mid_cnt += 1
            dur_sum += v[8]
    return (
        min(2.0, jc_cnt / 8.0),
        spd_max,
        acc_max,
        min(2.0, rec_cnt / 4.0),
        min(2.0, gold_cnt / 4.0),
        min(2.0, late_cnt / 4.0),
        min(2.0, mid_cnt / 4.0),
        (dur_sum / jc_cnt) if jc_cnt else 0.0,
    )
