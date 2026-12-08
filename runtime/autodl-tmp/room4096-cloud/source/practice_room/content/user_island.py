"""Independent, manual-only deck assembled from local, level-specific profiles."""
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from . import DEFAULT_CONTENT_DIR, ContentValidationError, _copy, _freeze, load_content
from ._schema import _CARD_TYPES, validate_card_effects
from .user_island_hints import add_user_hints
from practice_room.unified_config import PRESET

USER_PRESET = 'user-island-six-v1'
DATA = Path(__file__).with_name('user_island_cards.json')
EXPANDED_DATA = Path(__file__).with_name('user_island_expanded_cards.json')
_FINE = 'fine-motion-gratitude'
DEFAULT_DECK = (
    ('support-30186', 50), ('support-30259', 50), ('support-30256', 30),
    ('support-30217', 50), ('support-30019', 50), ('tucker-bryne-instinct', 50),
)

# Numeric support IDs from the existing six-card RC04 source audit.
_BASE_NUMBERS = {
    'kitasan-black-passion': 30028, 'tosen-jordan-in-my-way': 30084,
    'narita-brian-arrow': 30069, 'sirius-symboli-first-star': 20038,
    _FINE: 30010, 'tucker-bryne-instinct': 30257,
}
_BOND_CONDITIONS = ({'bond_at_least': 80}, {'bond_at_least': 100})
_FRIENDSHIP_CONDITION = {'participates_in_friendship_training': True}
_SPEED_SKILL_CONDITION = {'owned_speed_skill_cap': 3}
_DECK_SUPPORT_TYPE_CONDITION = {'bond_at_least': 80, 'deck_support_type_count_cap': 2}


def deck_selection(instances):
    return [dict(card_id=row['card_id'], level=row['level']) for row in instances]


def user_deck_pool(*, expanded=False):
    bundle = user_island_content(expanded=expanded)
    cards = [dict(card_id=row['card_id'], support_card_id=row['support_card_id'],
                  character_id=row['character_id'], name=row['name'], title=row['title'],
                  type=row['type'], rarity=row['rarity'], levels=[p['level'] for p in row['profiles']])
             for row in bundle.cards.values()]
    default = deck_selection(bundle.presets[USER_PRESET]['card_instances'])
    return dict(cards=cards, default_deck=default)


def _selected_instances(deck, cards, *, character_id=None):
    if type(deck) is not list or len(deck) != 6:
        raise ContentValidationError('请选择六张支援卡。')
    owners = set()
    instances = []
    for item in deck:
        if type(item) is not dict or set(item) != {'card_id', 'level'}:
            raise ContentValidationError('每个卡位须仅指定卡号和等级。')
        key, level = item['card_id'], item['level']
        card = cards.get(key) if type(key) is str else None
        if card is None:
            raise ContentValidationError('所选支援卡未收录。')
        if type(level) is not int or not any(p['level'] == level for p in card['profiles']):
            raise ContentValidationError('所选支援卡的等级未收录。')
        if card['character_id'] == character_id:
            raise ContentValidationError('所选支援卡的角色不能与育成角色相同。')
        if card['character_id'] in owners:
            raise ContentValidationError('同一角色仅可选择一张支援卡。')
        owners.add(card['character_id'])
        instances.append(dict(instance_id=f'deck-{key}', card_id=key, level=level))
    return instances


def _validate_profile(profile, kind, card_id):
    validate_card_effects(profile['effects'], kind, card_id)
    points = profile['initial_skill_pt']
    if type(points) is not int or points < 0:
        raise ContentValidationError('用户牌组开局技能点无效。')
    rules = profile['conditional_effects']
    if (type(profile['includes_unique']) is not bool or type(rules) is not list
            or profile['mode'] not in ('effective_snapshot', 'base_plus_conditional')
            or profile['includes_unique'] != (profile['mode'] == 'effective_snapshot')
            or bool(rules) == profile['includes_unique']):
        raise ContentValidationError('支援卡固有效果与面板模式不符。')
    for rule in rules:
        condition, additions = rule['when'], rule['add']
        if condition == _DECK_SUPPORT_TYPE_CONDITION:
            if profile['level'] < 30 or additions != {'bonus': [1, 1, 1, 1, 1, 1]}:
                raise ContentValidationError('Invalid deck-type support unique effect.')
            validate_card_effects({**profile['effects'], **additions}, kind, card_id)
            continue
        if (condition not in (*_BOND_CONDITIONS, _FRIENDSHIP_CONDITION, _SPEED_SKILL_CONDITION)
                or len(additions) != 1 or not additions.keys() <= {'bonus', 'training', 'motivation'}
                or (condition == _SPEED_SKILL_CONDITION and additions != {'bonus': [1, 0, 0, 0, 0, 0]})):
            raise ContentValidationError('用户牌组条件效果尚未支持。')
        validate_card_effects({**profile['effects'], **additions}, kind, card_id)


def user_island_content(deck=None, *, expanded=False):
    """Load the expanded catalog on request or when resolving an expanded selection."""
    base = load_content(DEFAULT_CONTENT_DIR.parent / 'content-unified')
    rows = json.loads(DATA.read_text(encoding='utf-8'))
    if deck is None:
        deck = [dict(card_id=key, level=level) for key, level in DEFAULT_DECK]
    if not expanded and type(deck) is list:
        legacy_ids = _BASE_NUMBERS.keys() | {row['card_id'] for row in rows}
        expanded = any(
            type(item) is dict and type(item.get('card_id')) is str
            and (item['card_id'] not in legacy_ids or (item['card_id'] == _FINE and item.get('level') == 30))
            for item in deck
        )
    expanded_rows = json.loads(EXPANDED_DATA.read_text(encoding='utf-8')) if expanded else []
    skills = [_copy(row) for row in base.skills.values()]
    add_user_hints(skills, [*rows, *expanded_rows])
    from practice_room.events.user_support_events import load_pack

    events = dict(base.events)
    sources = dict(base.sources)
    cards = {key: _freeze(dict(row, support_card_id=_BASE_NUMBERS[key])) for key, row in base.cards.items()}
    numbers = {row['support_card_id'] for row in cards.values()}
    for row in (*rows, *expanded_rows):
        number, card_id = row['support_card_id'], row['card_id']
        fine_overlay = expanded and card_id == _FINE
        if (type(number) is not int or number <= 0
                or (not fine_overlay and (number in numbers or card_id in cards or card_id != f'support-{number}'))
                or row['source']['lookup']['id'] != number
                or not isinstance(row['character_id'], str) or not row['character_id'].strip()
                or row['type'] not in _CARD_TYPES or row['rarity'] not in ('R', 'SR', 'SSR')
                or row['effect_units'] != 'legacy-card-units-v1'):
            raise ContentValidationError('用户卡池卡号、角色或类型无效。')
        numbers.add(number)
        levels = set()
        for profile in row['profiles']:
            level = profile['level']
            if type(level) is not int or not 1 <= level <= 50 or level in levels:
                raise ContentValidationError('用户卡池等级无效或重复。')
            levels.add(level)
            _validate_profile(profile, row['type'], card_id)
        if not levels:
            raise ContentValidationError('用户支援卡缺少等级资料。')
        if fine_overlay:
            original = cards[_FINE]
            if (levels != {30} or any(p['level'] in levels for p in original['profiles'])
                    or any(row[key] != original[key] for key in
                           ('support_card_id', 'character_id', 'type', 'rarity'))
                    or tuple(row['event_ids']) != original['event_ids']
                    or set(row['hint_skill_ids']) != set(original['hint_skill_ids'])):
                raise ContentValidationError('智美妙 Lv30 与原卡身份或来源契约不符。')
        elif row['event_ids']:
            event_id = f'events-{card_id}'
            if row['event_ids'] != [event_id] or row['coverage']['events'] != 'sourced_practice_pack':
                raise ContentValidationError('用户支援卡的事件登记与卡号不符。')
            pack = load_pack(card_id)
            if not pack or pack['card_id'] != card_id:
                raise ContentValidationError(f'用户支援卡缺少已登记的事件包：{card_id}。')
            references = []
            for i, url in enumerate(pack['source_urls']):
                ref = f'{event_id}-source-{i + 1}'
                sources[ref] = _freeze(dict(id=ref, reference=url))
                references.append(ref)
            events[event_id] = _freeze(dict(id=event_id, binding_id='user.card.' + card_id,
                                            owner_kind='card', owner_id=card_id, source_ids=references,
                                            support_event_pack=pack))
        elif row['coverage']['events'] == 'sourced_practice_pack':
            raise ContentValidationError('用户支援卡缺少事件模块标识。')
        source_id, = row['source_ids']
        source = _freeze(dict(id=source_id, reference=row['source']['url'], note=row['source']['scope']))
        if source_id in sources and sources[source_id] != source:
            raise ContentValidationError('同一支援卡来源标识对应不同资料。')
        sources[source_id] = source
        if fine_overlay:
            profile = dict(row['profiles'][0], source_ids=[source_id])
            cards[card_id] = _freeze(dict(original, profiles=[*original['profiles'], profile]))
        else:
            cards[card_id] = _freeze(row)

    base_preset = base.presets[PRESET]
    character, _ = base.resolve_character(base_preset['variant_id'], base_preset['stars'])
    instances = _selected_instances(deck, cards, character_id=character['character_id'])
    preset = dict(base_preset, id=USER_PRESET, card_instances=instances)
    return replace(base, default_preset_id=USER_PRESET, cards=MappingProxyType(cards),
                   skills=MappingProxyType({row['id']: _freeze(row) for row in skills}),
                   events=MappingProxyType(events), sources=MappingProxyType(sources),
                   presets=MappingProxyType({USER_PRESET: _freeze(preset)}))


def resolve_deck_effects(rules, deck_types):
    # Bind deck counts once so training previews use the existing bond rule.
    if not any(rule['when'] == _DECK_SUPPORT_TYPE_CONDITION for rule in rules):
        return rules
    counts = Counter('friend' if kind == 'group' else kind for kind in deck_types)
    cap = _DECK_SUPPORT_TYPE_CONDITION['deck_support_type_count_cap']
    return tuple(
        dict(when={'bond_at_least': _DECK_SUPPORT_TYPE_CONDITION['bond_at_least']},
             add={'bonus': [min(cap, counts[kind]) for kind in _CARD_TYPES]})
        if rule['when'] == _DECK_SUPPORT_TYPE_CONDITION else rule
        for rule in rules
    )


def apply_user_card_effect(effect, rules, bond, friendship, *, speed_skill_count=0):
    for rule in rules:
        condition = rule['when']
        if 'bond_at_least' in condition:
            times = int(bond >= condition['bond_at_least'])
        elif 'owned_speed_skill_cap' in condition:
            times = max(0, min(speed_skill_count, condition['owned_speed_skill_cap']))
        else:
            times = int(bool(friendship))
        if times:
            for field, value in rule['add'].items():
                if field == 'bonus':
                    effect['bonus'] = [x + times * y for x, y in zip(effect['bonus'], value, strict=True)]
                else:
                    effect[{'training': 'xunLian', 'motivation': 'ganJing'}[field]] += times * value
