"""V2 non-colliding neural feature expansion for zero-init migration.

Appends new structured features exclusively to brand-new tail coordinates so
that zero-initializing the newly added first-layer weight rows guarantees exact
mathematical equivalence (max |delta| < 1e-12) at step 0 when migrating any
trained Room256 / Room512 / Room1024 / Room4096 checkpoint:

- Card tokens (`CARD_DIM`: 80 -> 92, +12 dims at indices 80..91):
    * 4-dim stable `character_id` hash (lets multi-card characters share identity)
    * 8-dim Japan Cup physical summary of the card's hint/event skill pool
- Global visible state (`GLOBAL_DIM`: 94 -> 104, +10 dims at indices 94..103):
    * 7-dim evolution progress & readiness (G1 wins, front/mid/long/speed skill
      counts, scenario evolutions used, currently eligible evolution count)
    * 3-dim Japan Cup readiness (stamina ratio, learned speed/accel skill sum)
- Shared trunk option features (`FEATURE_DIM`: 256 -> 284, +28 dedicated tail slots):
    * `shop_mid` / `shop_final` / `turn buy:` / `shop_final evolve:` [256..269] (+14 dims):
      12-dim skill physics + speed/accel Pt efficiency
    * `turn` [270..277] (+8 dims): 5 stat-cap margins + JC stamina gap +
      countdowns to next camp / evaluation
    * `event` [278..283] (+6 dims): physics summary of event-granted skills
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import blake2b
import json
from pathlib import Path
from struct import unpack
import sys
from types import FunctionType, MethodType

from . import jc_skill_physics as phys

EXPANSION_VERSION = 'jc-feature-expansion/v2'

OLD_CARD_DIM = 80
NEW_CARD_DIM = 92       # +12 (indices 80..91)

OLD_GLOBAL_DIM = 94
NEW_GLOBAL_DIM = 104    # +10 (indices 94..103)

OLD_FEATURE_DIM = 256
NEW_FEATURE_DIM = 284   # +28 dedicated tail slots (indices 256..283)

SHOP_EXTRA_OFFSET = 256  # 256..269 (14 dims)
TURN_EXTRA_OFFSET = 270  # 270..277 (8 dims)
EVENT_EXTRA_OFFSET = 278 # 278..283 (6 dims)

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CAPS = (1850.0, 1700.0, 1700.0, 1600.0, 1350.0)


def _append_unique_skill(out: list[str], seen: set[str], raw) -> None:
    if not raw:
        return
    name = str(raw).strip()
    if name and name not in seen:
        seen.add(name)
        out.append(name)


def _extract_choice_hints(choice: dict) -> list[str]:
    """Extract hinted/granted skill names from a Practice event choice (nested or flat)."""
    found: list[str] = []
    seen: set[str] = set()
    if not isinstance(choice, dict):
        return found

    containers: list[dict] = [choice]
    eff = choice.get('effect')
    if isinstance(eff, dict):
        containers.append(eff)
    for out in choice.get('outcomes') or ():
        if isinstance(out, dict):
            containers.append(out)
            if isinstance(out.get('effect'), dict):
                containers.append(out['effect'])

    for box in containers:
        single = box.get('hint')
        if isinstance(single, str):
            _append_unique_skill(found, seen, single)
        elif isinstance(single, (list, tuple)) and single:
            _append_unique_skill(found, seen, single[0])
        elif isinstance(single, dict) and single.get('name'):
            _append_unique_skill(found, seen, single['name'])

        multi = box.get('hints')
        if isinstance(multi, (list, tuple)):
            for h in multi:
                if isinstance(h, str):
                    _append_unique_skill(found, seen, h)
                elif isinstance(h, (list, tuple)) and h:
                    _append_unique_skill(found, seen, h[0])
                elif isinstance(h, dict) and h.get('name'):
                    _append_unique_skill(found, seen, h['name'])
    return found


@lru_cache(maxsize=1)
def _slug_to_skill_name() -> dict[str, str]:
    """Map content-unified English skill slugs (e.g. 'corner-adept') to JA skill names."""
    mapping: dict[str, str] = {}
    p = _ROOT / 'content-unified/skills.json'
    if not p.is_file():
        return mapping
    for row in json.loads(p.read_text(encoding='utf-8')):
        if not isinstance(row, dict):
            continue
        sid = row.get('id')
        name = row.get('legacy_name') or row.get('name') or row.get('name_ja')
        if sid and name:
            mapping[str(sid)] = str(name)
    return mapping


@lru_cache(maxsize=1)
def _card_event_skills() -> dict[str, list[str]]:
    """Collect hint/gold skills from support card event definitions (chain + random)."""
    by_card: dict[str, list[str]] = {}
    cards_dir = _ROOT / 'practice_room/events/cards'
    if not cards_dir.is_dir():
        return by_card
    for ep in sorted(cards_dir.glob('*.json')):
        try:
            data = json.loads(ep.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        cid = str(data.get('card_id') or '').strip()
        if not cid:
            continue
        skills = by_card.setdefault(cid, [])
        seen = set(skills)
        for bucket in ('chain', 'random'):
            for ev in data.get(bucket) or ():
                if not isinstance(ev, dict):
                    continue
                for ch in ev.get('choices') or ():
                    for sk in _extract_choice_hints(ch):
                        _append_unique_skill(skills, seen, sk)
    return by_card


@lru_cache(maxsize=1)
def _card_meta_index() -> dict[str, dict]:
    """Load card_id -> {character_id, skills[]} from all local card & event catalogs."""
    slugs = _slug_to_skill_name()
    ev_skills = _card_event_skills()
    idx: dict[str, dict] = {}
    for rel in (
        'content-unified/cards.json',
        'practice_room/content/user_island_cards.json',
        'practice_room/content/user_island_expanded_cards.json',
    ):
        p = _ROOT / rel
        if not p.is_file():
            continue
        for c in json.loads(p.read_text(encoding='utf-8')):
            cid = c.get('card_id')
            if not cid:
                continue
            sks: list[str] = []
            seen: set[str] = set()
            for key in ('hint_skill_names_ja', 'hint_skill_ids', 'hints', 'gold_skills', 'skills', 'event_skills'):
                for item in c.get(key) or ():
                    if isinstance(item, str):
                        mapped = slugs.get(item, item) if key == 'hint_skill_ids' else item
                        _append_unique_skill(sks, seen, mapped)
                    elif isinstance(item, dict):
                        raw = item.get('name') or item.get('legacy_name') or item.get('id')
                        if raw:
                            mapped = slugs.get(str(raw), str(raw))
                            _append_unique_skill(sks, seen, mapped)
            for sk in ev_skills.get(cid, ()):
                _append_unique_skill(sks, seen, sk)
            idx[cid] = {
                'character_id': str(c.get('character_id') or cid),
                'skills': tuple(sks),
            }
    return idx


@lru_cache(maxsize=256)
def _char_identity(character_id: str) -> tuple[float, float, float, float]:
    digest = blake2b(character_id.encode('utf-8'), digest_size=8, person=b'jc-v2-char').digest()
    return tuple(word / 65536.0 for word in unpack('>4H', digest))


@lru_cache(maxsize=256)
def card_extra_features(card_id: str) -> tuple[float, ...]:
    """Return 12-dim tail features for a support card (4-dim char_id + 8-dim skill physics)."""
    meta = _card_meta_index().get(card_id)
    if not meta:
        return (*_char_identity(card_id), *((0.0,) * 8))
    return (*_char_identity(meta['character_id']), *phys.summarize_skill_list_physics(meta['skills']))


def expand_card_row(card_id: str, row80: list[float]) -> list[float]:
    if len(row80) == NEW_CARD_DIM:
        return list(row80)
    if len(row80) != OLD_CARD_DIM:
        raise ValueError(f'Expected 80-dim card token, got {len(row80)}')
    return [*row80, *card_extra_features(card_id)]


_STANDARD_EVOLUTION_VIEWS = {}


def _standard_evolution_view(cls):
    name = cls.__module__
    engine = sys.modules.get(name) if name in ('engine', 'practice_room.engine') else None
    if cls is not getattr(engine, 'Practice', None):
        return None

    # Resolve lazily so the engine can finish importing first. Cache only the original.
    if cls not in _STANDARD_EVOLUTION_VIEWS:
        method = vars(cls).get('evolution_view')
        if not (isinstance(method, FunctionType) and method.__globals__ is vars(engine)
                and method.__qualname__ == 'Practice.evolution_view' and not hasattr(method, '__wrapped__')):
            return None
        _STANDARD_EVOLUTION_VIEWS[cls] = method
    return _STANDARD_EVOLUTION_VIEWS[cls]


def _known_empty_evolution_view(game, view_method) -> bool:
    return (
        isinstance(view_method, MethodType)
        and view_method.__self__ is game
        and view_method.__func__ is _standard_evolution_view(type(game))
        and 'evolution_view' not in getattr(game, '__dict__', ())
        and getattr(game, 'final_shop', None) is False
    )


def global_extra_features(game) -> tuple[float, ...]:
    """Return 10-dim global tail features (7-dim evolution readiness + 3-dim JC readiness)."""
    g1_wins = sum(
        1 for r in getattr(game, 'race_results', ()) or ()
        if r.get('rank') == 1 and r.get('key') != 'debut'
    )
    learned = list(getattr(game, 'skills', ()) or ())
    spd_sum = acc_sum = 0.0
    front_cnt = mid_cnt = long_cnt = spd_cnt = 0
    for sk in learned:
        v = phys.skill_physics_vector(sk)
        if v[0] > 0.5:
            spd_sum += v[3]
            acc_sum += v[5]
            if v[2] > 0.5:
                spd_cnt += 1
        s = str(sk)
        if any(w in s for w in ('先行', '前列')):
            front_cnt += 1
        if any(w in s for w in ('中距離', '中距离')):
            mid_cnt += 1
        if any(w in s for w in ('長距離', '长距离')):
            long_cnt += 1

    ev_hist = getattr(game, 'evolution_history', None) or {}
    ev_recs = ev_hist.get('records', ()) if isinstance(ev_hist, dict) else ()
    scen_used = sum(1 for r in ev_recs if isinstance(r, dict) and r.get('kind') == 'scenario')
    elig_cnt = 0
    if hasattr(game, 'evolution_view'):
        try:
            view_method = game.evolution_view
            if not _known_empty_evolution_view(game, view_method):
                view = view_method()
                if isinstance(view, dict):
                    elig_cnt = sum(1 for c in view.get('candidates', ()) if c.get('selectable') is True)
        except Exception:
            elig_cnt = 0

    disp = getattr(game, 'display_stats', (0, 0, 0, 0, 0))
    stamina = float(disp[1]) if len(disp) > 1 else 0.0
    jc_sta_ratio = min(2.0, stamina / 950.0)
    return (
        min(2.0, g1_wins / 4.0),
        min(2.0, front_cnt / 3.0),
        min(2.0, mid_cnt / 2.0),
        min(2.0, long_cnt / 2.0),
        min(2.0, spd_cnt / 3.0),
        min(1.0, scen_used / 2.0),
        min(2.0, elig_cnt / 4.0),
        jc_sta_ratio,
        min(3.0, spd_sum / 3.0),
        min(3.0, acc_sum / 2.0),
    )


def expand_global_row(game, row94: list[float]) -> list[float]:
    if len(row94) == NEW_GLOBAL_DIM:
        return list(row94)
    if len(row94) != OLD_GLOBAL_DIM:
        raise ValueError(f'Expected 94-dim global state, got {len(row94)}')
    return [*row94, *global_extra_features(game)]


def _pad_to_new_feature_dim(feats: list[float]) -> list[float]:
    if len(feats) >= NEW_FEATURE_DIM:
        return list(feats[:NEW_FEATURE_DIM])
    return [*feats, *([0.0] * (NEW_FEATURE_DIM - len(feats)))]


def _resolve_caps(game) -> tuple[float, ...]:
    cfg_fn = getattr(game, '_config', None)
    if callable(cfg_fn):
        try:
            caps = cfg_fn().values.get('CAPS')
            if isinstance(caps, (list, tuple)) and len(caps) == 5:
                return tuple(float(c) for c in caps)
        except Exception:
            pass
    return _DEFAULT_CAPS


def expand_option_features(game, kind: str, option: dict) -> list[float]:
    """Pad option features to 284 and populate dedicated non-colliding tail slots."""
    out = _pad_to_new_feature_dim(list(map(float, option['features'])))
    oid = str(option.get('id') or '')
    choice = option.get('choice') if isinstance(option.get('choice'), dict) else {}

    if kind in ('shop_mid', 'shop_final', 'turn') and oid.startswith('buy:'):
        sk_name = choice.get('name') or oid[4:]
        cost = max(1.0, float(choice.get('cost') or 160.0))
        pv = phys.skill_physics_vector(sk_name)
        spd_eff = pv[3] * (100.0 / cost)
        acc_eff = pv[5] * (100.0 / cost)
        out[SHOP_EXTRA_OFFSET:SHOP_EXTRA_OFFSET + 14] = [*pv, min(2.0, spd_eff), min(2.0, acc_eff)]
    elif kind == 'shop_final' and oid.startswith('evolve:'):
        sk_key = str(choice.get('target_id') or oid[7:])
        pv = phys.skill_physics_vector(sk_key)
        out[SHOP_EXTRA_OFFSET:SHOP_EXTRA_OFFSET + 14] = [*pv, min(2.0, pv[3]), min(2.0, pv[5])]

    if kind == 'turn':
        disp = list(getattr(game, 'display_stats', (0, 0, 0, 0, 0)))
        caps = _resolve_caps(game)
        margins = [max(0.0, (caps[i] - float(disp[i])) / caps[i]) for i in range(5)]
        sta_gap = max(-1.0, min(1.0, (950.0 - float(disp[1])) / 950.0))
        turn = int(getattr(game, 'turn', 1))
        next_camps = [t for t in (37, 61) if t >= turn]
        to_camp = ((next_camps[0] - turn) / 24.0) if next_camps else 0.0
        next_evals = [t for t in (12, 24, 36, 48, 60) if t >= turn]
        to_eval = ((next_evals[0] - turn) / 12.0) if next_evals else 0.0
        out[TURN_EXTRA_OFFSET:TURN_EXTRA_OFFSET + 8] = [*margins, sta_gap, min(1.0, to_camp), min(1.0, to_eval)]
    elif kind == 'event':
        ev = (getattr(game, 'pending_events', None) or [None])[0]
        sks: list[str] = []
        if isinstance(ev, dict):
            choices = ev.get('choices') or []
            cid = option.get('choice')
            if isinstance(cid, int) and 0 <= cid < len(choices):
                sks = _extract_choice_hints(choices[cid])
        if sks:
            s8 = phys.summarize_skill_list_physics(sks)
            # 6 dims: jc_app, speed, accel, recovery, late, gold
            out[EVENT_EXTRA_OFFSET:EVENT_EXTRA_OFFSET + 6] = [
                1.0 if s8[0] > 0 else 0.0, s8[1], s8[2], s8[3], s8[5], s8[4]
            ]
    return out


def expand_options(game, kind: str, options: list[dict], *, deck_card_ids: list[str] | None = None) -> list[dict]:
    """Upgrade an encoded option list from V1 (80/256/94) to V2 (92/284/104)."""
    if deck_card_ids is None and getattr(game, 'cards', None):
        deck_card_ids = [str(c.get('card_id') or c.get('id') or '') for c in game.cards]
    expanded = []
    for opt in options:
        new_opt = dict(opt)
        new_opt['features'] = expand_option_features(game, kind, opt)
        cards = opt.get('cards') or []
        cids = deck_card_ids or [''] * len(cards)
        new_opt['cards'] = [expand_card_row(cids[i] if i < len(cids) else '', row) for i, row in enumerate(cards)]
        if 'visible_state' in opt and isinstance(opt['visible_state'], dict):
            vs = dict(opt['visible_state'])
            vs['global'] = expand_global_row(game, vs['global'])
            new_opt['visible_state'] = vs
        expanded.append(new_opt)
    return expanded
