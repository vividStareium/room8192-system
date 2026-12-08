"""Process-local Taiwan master tables and JP mechanics for the training backend."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from types import MappingProxyType

_DATA_FILES = ("characters", "support_cards", "effect_type_map", "skills", "races")


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def _read(path):
    return _freeze(json.loads(path.read_bytes()))


def _index(rows, field):
    result = {r[field]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError(f"duplicate master {field}")
    return MappingProxyType(result)


def _panels(card):
    """Interpolate directly between the nonmissing master anchors, including Lv0."""
    maximum = card["max_level_limit_break_4"]
    values = [{} for _ in range(maximum + 1)]
    for row in card["ordinary_effects"]:
        raw = row["raw_anchor_values"]
        if "0" not in raw:
            raise ValueError(f"Lv0 anchor missing for card {card['id']}")
        anchors = sorted((int(k), v) for k, v in raw.items() if v not in (None, -1))
        first = anchors[0][0] if anchors else maximum + 1
        for level in range(min(first, maximum + 1)):
            values[level][row["type_id"]] = 0
        for i, (low, start) in enumerate(anchors):
            high, end = anchors[i + 1] if i + 1 < len(anchors) else (maximum + 1, start)
            for level in range(low, min(maximum + 1, high)):
                values[level][row["type_id"]] = (start * (high-level) + end * (level-low)) // (high-low)
    return tuple(map(MappingProxyType, values))


@dataclass(frozen=True, slots=True)
class TWData:
    root: Path
    data: MappingProxyType
    config: MappingProxyType
    character_by_id: MappingProxyType
    support_by_id: MappingProxyType
    skill_by_id: MappingProxyType
    positive_costs: MappingProxyType
    predecessors: MappingProxyType
    aliases: MappingProxyType
    inherited_ids: MappingProxyType
    _panels: MappingProxyType

    def resolve_skill(self, name, *, inherited=False):
        if type(name) is int or (isinstance(name, str) and name.isascii() and name.isdecimal()):
            sid = int(name)
            return sid if sid in self.skill_by_id else None
        if not isinstance(name, str):
            return None
        from skill_prices import canonical_skill_name
        key = canonical_skill_name(name)
        if inherited:
            return self.inherited_ids.get(key)
        ids = self.aliases.get(key, ())
        return ids[0] if len(ids) == 1 else None

    def panel(self, support_id, level):
        levels = self._panels[support_id]
        if type(level) is not int or not 1 <= level < len(levels):
            raise ValueError(f"unsupported card level: {support_id}@{level}")
        return levels[level]

    def __deepcopy__(self, memo):
        return self


def _skill_indexes(skills):
    from skill_prices import (BWIKI_ROWS, BWIKI_JP_ROWS, INHERITED_SKILL_PRICES,
                              canonical_skill_name)
    aliases = defaultdict(set)
    positive, groups = {}, defaultdict(list)
    for sid, row in skills.items():
        if row['name_zh_tw']:
            aliases[canonical_skill_name(row['name_zh_tw'])].add(sid)
        cost = row['need_skill_point']
        if cost is None or cost <= 0:
            continue
        positive[sid] = cost
        raw = row['source']['skill_data']
        if raw['group_rate'] > 0:
            groups[raw['group_id']].append((raw['group_rate'], sid))
    parents = {}
    for tiers in groups.values():
        tiers.sort()
        for (low, parent), (high, child) in zip(tiers, tiers[1:]):
            if low == high:
                raise ValueError(f'ambiguous TW skill tier {parent}, {child}')
            parents[child] = parent
    pages = {}
    for page, ident, traditional, simplified, rarity, *_ in BWIKI_ROWS:
        sid = int(ident)
        if sid in skills:
            if rarity == '普通·继承':
                pages[page] = sid
            for alias in (traditional, simplified):
                if alias:
                    aliases[canonical_skill_name(alias)].add(sid)
    for ident, jp, tw in BWIKI_JP_ROWS:
        if int(ident) in skills:
            for alias in (jp, tw):
                if alias:
                    aliases[canonical_skill_name(alias)].add(int(ident))
    inherited = {}
    for name, row in INHERITED_SKILL_PRICES.items():
        page = row['source_url'].split('/umamusume/')[-1].replace('_', ' ')
        if page in pages:
            inherited[canonical_skill_name(name)] = pages[page]
    return (MappingProxyType(positive), MappingProxyType(parents),
            MappingProxyType({k: tuple(sorted(v)) for k, v in aliases.items()}),
            MappingProxyType(inherited))


def load_tw_data(root):
    """Explicit asset root for tests and deployment. No dependency on process cwd."""
    root = Path(root).resolve(strict=True)
    data = MappingProxyType({k: _read(root / "data" / (k + ".json")) for k in _DATA_FILES})
    config = MappingProxyType({"game_mechanics": _read(root / "config" / "game_mechanics.json")})
    cards = _index(data["support_cards"], "id")
    skills = _index(data["skills"], "id")
    return TWData(root, data, config, _index(data["characters"], "card_id"), cards,
                  skills, *_skill_indexes(skills),
                  MappingProxyType({sid: _panels(card) for sid, card in cards.items()}))


@lru_cache(maxsize=1)
def get_tw_data():
    override = os.environ.get("UMA_TW_ROOT")
    if override:
        return load_tw_data(override)
    # Both the restored workspace and AutoDL /root/.../source have an asset ancestor.
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "support_cards.json").is_file():
            return load_tw_data(parent)
    raise FileNotFoundError("Taiwan training data not installed; set UMA_TW_ROOT")


# Numeric master effect types in the historical five-stat and SP wire order.
_PANEL_FIELDS = {1:'friendship', 2:'motivation', 8:'training', 14:'bond', 15:'race',
                 16:'fans', 17:'hint_lv', 18:'hint_rate', 19:'specialty', 25:'event_heal',
                 26:'event_effect', 27:'fail_drop', 28:'cost_drop', 31:'wisdom_heal'}
_APT_FIELDS = ('proper_ground_turf', 'proper_ground_dirt', 'proper_distance_short',
               'proper_distance_mile', 'proper_distance_middle', 'proper_distance_long',
               'proper_running_style_nige', 'proper_running_style_senko',
               'proper_running_style_sashi', 'proper_running_style_oikomi')
_APT_LABELS = ('草地', '沙地', '短距离', '一哩', '中距离', '长距离', '领头', '前列', '居中', '后追')
_STAT_FIELDS = ('speed', 'stamina', 'pow', 'guts', 'wiz')


def project_card_profile(support_id, level):
    data = get_tw_data()
    card = data.support_by_id[support_id]
    effects = dict(data.panel(support_id, level))
    unique = card['unique_effect_raw']
    # Static ordinary and unconditional unique bonuses are combined once.
    # Conditional slots (101+) are consumed at action time by tw_kernel.
    if unique and level >= unique['lv']:
        for slot in range(2):
            typ, gain = unique[f'type_{slot}'], unique[f'value_{slot}']
            if not 1 <= typ <= 32:
                continue
            base = effects.get(typ, 0)
            effects[typ] = base + gain + (base * gain / 100 if typ == 1 else 0)
    panel = {field: effects.get(t, 0) for t, field in _PANEL_FIELDS.items()
             if t != 31 or card['support_type'] == 'wit'}
    panel['bonus'] = [effects.get(t, 0) for t in (3, 4, 5, 6, 7, 30)]
    panel['initial'] = [effects.get(t, 0) for t in range(9, 14)]
    return panel, effects.get(32, 0)


def character_inputs(card_id, stars, awakening_ids):
    data = get_tw_data()
    actor = data.character_by_id[card_id]
    variant = next((row for row in actor['rarity_variants'] if row['rarity'] == stars), None)
    if variant is None:
        raise ValueError(f'no TW card variant {card_id}@{stars}')
    available = actor['available_skill_ids']
    awakening = set(map(int, awakening_ids))
    if not awakening.issubset(available):
        raise ValueError('awakening selection disagrees with TW available skill set')
    unique = data.config['game_mechanics']['unique']
    island = next(r for r in data.data['races']['scenarios'] if r['id'] == 11)
    cap_keys = ['max_' + k for k in _STAT_FIELDS]
    # JP scenarios.base.cap_bonus_for_scenario adds the scenario bonus to card caps.
    return dict(CAPS=[variant['max_stats'][k] + island[k] for k in cap_keys],
                INITIAL=[variant['base_stats'][k] for k in _STAT_FIELDS],
                GROWTH=[actor['growth_rates'][k] for k in ('speed','stamina','power','guts','wit')],
                APTITUDES={label: 'GFEDCBAS'[variant['aptitudes'][key] - 1]
                           for label, key in zip(_APT_LABELS, _APT_FIELDS, strict=True)},
                unique_initial_level=unique['start_by_star'][stars-1],
                starting_skill_ids=[sid for sid in available if sid not in awakening],
                character_card_id=card_id, tw_kernel_version=1)
