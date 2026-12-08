"""Factor activation and grade rules. Practice applies the effects in order."""

from dataclasses import dataclass
from functools import lru_cache
from practice_room.tw_data import get_tw_data

CURRENT_BEHAVIOR = 'current-lineage-effects/v1'
_FACTOR_TYPES = {'blue': 1, 'red': 2, 'green': 3, 'white': 4}


def bound_behavior(config, public_identity):
    """Validate the fixed episode identity before any inheritance draw.

    This is consistency checking of trusted local configuration, not
    authentication of arbitrary injected Python objects.
    """
    if config is None:
        if public_identity is not None:
            raise ValueError('inheritance content identity requires a bound configuration')
        return None
    identity = config.identity
    if type(public_identity) is not dict or public_identity != identity:
        raise ValueError('inheritance content identity does not match bound configuration')
    if identity.get('selected_sha256') != config.selected_content_digest():
        raise ValueError('inheritance bound selection hash mismatch')
    if 'inheritance_effect_behavior' not in identity:
        return None
    behavior = identity['inheritance_effect_behavior']
    if (type(behavior) is not str or behavior != CURRENT_BEHAVIOR or
            identity.get('selection') != 'custom' or config.legacy_injections):
        raise ValueError('unsupported inheritance effect behavior')
    return behavior


def probability(kind, stars, affinity, base_prob):
    """JP mid-run rate for one member. base_prob is a historical caller argument."""
    kind_id = _FACTOR_TYPES.get(kind)
    if kind_id is None:
        return 0.0
    rates = get_tw_data().config['game_mechanics']['inheritance']['midrun_rates']
    return _member_probability(rates, kind_id, stars, affinity)


def _member_probability(rates, kind_id, stars, compatibility):
    return min(1.0, rates[str(kind_id)][stars - 1] * (1 + compatibility / 100))


@dataclass(frozen=True)
class StatGain:
    gains: list[int]
    note: str


@dataclass(frozen=True)
class CapGain:
    gains: list[int]
    note: str | None = None


@dataclass(frozen=True)
class AptitudeChange:
    name: str
    grade: str
    note: str | None = None


@dataclass(frozen=True)
class HintGain:
    name: str
    inherited_factor: bool
    note: str | None = None
    level: int = 1


# Source: umamusume_ps 7bb6298 (AGPL-3.0), single_mode_team.py
# _apply_inheritance, _roll_inspiration and _proc_spark. The persisted lineage
# uses the local labels below; only exact, bound identities receive JP effects.
_PARENT_CARDS = {'亲代：爱丽速子［tach-nology］': 103201, '亲代：好歌剧［初晴·湛蓝绚烂］': 101502}
_RED_GROUPS = dict(zip(('草地', '沙地', '领头', '前列', '居中', '后追', '短距离', '一哩', '中距离', '长距离'),
                       (11, 12, 21, 22, 23, 24, 31, 32, 33, 34)))


@lru_cache(maxsize=1)
def _factor_skills():
    rules = get_tw_data().config['game_mechanics']['inheritance']
    groups = {}
    for row in rules['factor_by_id'].values():
        if row['factor_type'] in (3, 4):
            groups[row['factor_group_id']] = row['factor_type']
    matches = {}
    for group, kind in groups.items():
        effect = next((r for r in rules['factor_effects'].get(str(group), ())
                       if r['target_type'] == 41), None)
        if effect:
            key = kind, effect['value_1']
            matches[key] = group if key not in matches else None
    return matches


def effects(legacies, labels, aptitudes, non_skill_factors, *, initial, rng, affinity, chance,
            behavior=None, learned_skills=None):
    """Apply JP inheritance. Omitted learned_skills means no known learned skills.

    affinity and chance are accepted for older callers. Member compatibility and
    trigger probabilities come from the bound lineage and JP mechanics.
    """
    if behavior is not None and (type(behavior) is not str or behavior != CURRENT_BEHAVIOR):
        raise ValueError('unsupported inheritance effect behavior')
    if not legacies:
        return
    data = get_tw_data()
    rules = data.config['game_mechanics']['inheritance']
    points = rules['relation_points']
    members = rules['relation_members']

    def pair(a, b):
        shared = set(members.get(str(a), ())).intersection(members.get(str(b), ()))
        return sum(points[str(relation)] for relation in shared)

    # This adapter is bound to the two named parents and Chrono Genesis.
    parents = [_PARENT_CARDS.get(h['name']) for h in legacies[:2]]
    if len(legacies) != 6 or None in parents:
        raise ValueError('unbound current-lineage parent identity')
    p1, p2 = (card // 100 for card in parents)
    common = pair(p1, p2) // 2
    a, b = pair(1133, p1) + common, pair(1133, p2) + common
    scores = (a, b, a//2, a//2, b//2, b//2)
    learned_names = set(() if learned_skills is None else learned_skills)
    learned = {data.resolve_skill(n) for n in learned_names}
    gains, caps = [0]*5, [0]*5
    reds, hints, missed_green = {}, {}, []
    for index in (0, 2, 3, 1, 4, 5):
        for f in legacies[index]['factors']:
            kind, name, stars = f['kind'], f['name'], f['stars']
            star = str(stars)
            sid = None
            if kind == 'blue':
                slot = labels.index(name)
                typ, group = 1, slot + 1
            elif kind == 'red':
                typ, group = 2, _RED_GROUPS.get(name)
            elif kind in ('green', 'white') and name not in non_skill_factors:
                typ = 3 if kind == 'green' else 4
                sid = data.resolve_skill(name, inherited=typ == 3)
                group = _factor_skills().get((typ, sid))
            else:
                continue
            if group is None:
                continue
            if initial:
                if typ == 1:
                    gains[slot] += rules['blue_start'][star]
                    caps[slot] += rules['cap_start'][star]
                elif typ == 2:
                    reds[name] = reds.get(name, 0) + stars
                elif typ == 3 and index < 2 and group == parents[index]:
                    hints[name] = max(hints.get(name, 0), min(3, stars))
                continue
            if rng.random() >= _member_probability(rules['midrun_rates'], typ, stars, scores[index]):
                if typ == 3:
                    missed_green.append(group)
                continue
            # Select the last eligible effect tier for each cap target.
            tiers = {}
            for row in rules['factor_effects'].get(str(group), ()):
                target = row['target_type'] - 61
                if 0 <= target < 5 and (target not in tiers or row['effect_id'] <= stars):
                    tiers[target] = row['value_1']
            for target, value in tiers.items():
                caps[target] = max(caps[target], value)
            if typ == 1:
                gains[slot] += rng.randint(1, rules['midrun_blue_max'][star])
            elif typ == 2:
                reds[name] = max(reds.get(name, 0), rules['midrun_red_steps'][stars-1])
            elif sid in learned or name in learned_names:
                slot = rng.randrange(5)
                gains[slot] += rng.randint(*rules['known_skill_random_stat_range'])
            else:
                level = rng.randint(*rules['hint_level_range'])
                yield HintGain(name if typ == 3 else str(sid), typ == 3, f'{name}提示+{level}', level)
    if not initial:
        rng.shuffle(missed_green)
    if any(caps):
        yield CapGain(caps, f'属性上限增加 {caps}')
    if any(gains):
        yield StatGain(gains, f'继承属性增加 {gains}')
    grades = 'GFEDCBAS'
    for name, amount in reds.items():
        old = grades.index(aptitudes[name])
        steps = sum(amount >= x for x in rules['red_thresholds']) if initial else amount
        limit = rules['start_apt_cap' if initial else 'midrun_apt_cap'] - 1
        new = max(old, min(limit, old + steps))
        if new > old:
            yield AptitudeChange(name, grades[new], f'{name} {grades[old]}→{grades[new]}')
    for name, level in hints.items():
        yield HintGain(name, True, f'{name}提示+{level}', level)
