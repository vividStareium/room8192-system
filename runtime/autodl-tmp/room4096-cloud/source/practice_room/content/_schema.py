"""Schema v1 validation; the only legacy dependencies are rule ID registries."""

from dataclasses import dataclass
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import re
from typing import Mapping

from awakening_rules import AWAKENING_SKILLS
from evolution_rules import RULES as EVOLUTION_RULES
from practice_room.events import (
    EFFECT_BINDING_ID, EFFECT_CONDITION_LIMITS, EFFECT_MAX_TURN, EFFECT_PHASES,
    LEGACY_FAN_LETTER_TERMS,
)
from practice_room.events.handlers import validate_handler_definition
from race_rules import GOALS as LEGACY_RACE_GOALS


class ContentValidationError(ValueError):
    """The content directory or a referenced configuration is invalid."""


@dataclass(frozen=True, slots=True)
class EventBinding:
    """A registered event handler's owner kind and optional fixed owner ID."""
    owner_kind: str
    owner_id: str | None = None


_CARD_TYPES = ('speed', 'stamina', 'power', 'guts', 'wisdom', 'friend')
_LEVEL_CAPS = {'R': 40, 'SR': 45, 'SSR': 50}
_CHRONO_VARIANT = 'chrono-genesis-historian'
_CHRONO_STORY_VARIANT = 'chrono-genesis-historian-stories-v1'
_CHRONO_LEGACY_EVENT = 'chrono-genesis-legacy-events'
_CHRONO_ACTORS = frozenset({('chrono-genesis', _CHRONO_VARIANT),
                            ('chrono-genesis', _CHRONO_STORY_VARIANT)})
_CHRONO_AWAKENING_IDS = frozenset({'202472', '202981', '203642', '203441'})
_CHRONO_EVOLUTION_IDS = frozenset({'113301111', '113301211'})
_CHRONO_SOURCES = {
    'baseline': 'data.py @ e44c74da730c694db6e931990972ae653ee9ebf6; SOURCES.md',
    'chrono-community': 'https://gamewith.jp/uma-musume/article/show/502422 | https://game8.jp/umamusume/697314',
}
_CHRONO_ALIAS_FIELDS = ('profiles', 'growth_pct', 'aptitudes', 'unique_skill_id',
                        'starting_skill_ids', 'schedule_id')
_CARD_IDS = (
    'kitasan-black-passion', 'tosen-jordan-in-my-way', 'narita-brian-arrow',
    'sirius-symboli-first-star', 'fine-motion-gratitude', 'tucker-bryne-instinct',
)
_EVENT_BINDINGS = {
    **{f'legacy.card.{cid}': EventBinding('card', cid) for cid in _CARD_IDS},
    'legacy.character.chrono-genesis': EventBinding('character', _CHRONO_VARIANT),
    'legacy.common.fan-letter': EventBinding('common'),
}
_OWNER_SECTIONS = {'card': 'cards', 'character': 'characters', 'ruleset': 'rulesets'}
_AWAKENING = {skill.skill_id for skill in AWAKENING_SKILLS}
_RACE_IDS = {goal.key for goal in LEGACY_RACE_GOALS}
_ID = re.compile(r'[a-z0-9]+(?:[._-][a-z0-9]+)*')
_STATS = ('速度', '持久力', '力量', '意志力', '智力')
_APTITUDES = ('草地', '沙地', '短距离', '一哩', '中距离', '长距离', '领头', '前列', '居中', '后追')
_FACTOR_KINDS = ('blue', 'red', 'green', 'race', 'white')
_SECTIONS = ('sources', 'skills', 'schedules', 'inheritances', 'rulesets',
             'characters', 'cards', 'events', 'presets')
_SECTION_KEYS = {'characters': 'variant_id', 'cards': 'card_id'}


def _fail(path, message):
    raise ContentValidationError(f'{path}: {message}')


def _record(value, path, required, optional=''):
    if not isinstance(value, dict):
        _fail(path, 'expected an object')
    missing = set(required.split()) - value.keys()
    extra = value.keys() - set(required.split()) - set(optional.split())
    if missing or extra:
        _fail(path, f'missing fields {sorted(missing)}; unknown fields {sorted(extra)}')
    return value


def _array(value, path, *, size=None, minimum=0):
    if not isinstance(value, list):
        _fail(path, 'expected an array')
    if size is not None and len(value) != size:
        _fail(path, f'expected exactly {size} entries')
    if len(value) < minimum:
        _fail(path, f'expected at least {minimum} entries')
    return value


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        _fail(path, 'expected a nonempty string')
    return value


def _id(value, path):
    if not _ID.fullmatch(_text(value, path)):
        _fail(path, 'expected a stable lowercase ASCII ID')
    return value


def _enum(value, path, allowed):
    if _text(value, path) not in allowed:
        _fail(path, f'unsupported value {value!r}; expected one of {list(allowed)}')
    return value


def _number(value, path, minimum=0, maximum=None, *, fractional=False):
    types = (int, float) if fractional else (int,)
    if type(value) not in types or (type(value) is float and not isfinite(value)):
        _fail(path, f'expected a finite {"number" if fractional else "integer"}')
    if value < minimum or (maximum is not None and value > maximum):
        _fail(path, f'value must be >= {minimum}' + (f' and <= {maximum}' if maximum is not None else ''))
    return value


def _integers(values, path, size, minimum=0, maximum=None):
    for i, value in enumerate(_array(values, path, size=size)):
        _number(value, f'{path}[{i}]', minimum, maximum)


def _ref(value, path, index):
    key = _id(value, path)
    if key not in index:
        _fail(path, f'unknown reference {key!r}')
    return index[key] if isinstance(index, Mapping) else key


def _refs(values, path, index, *, minimum=0):
    found = set()
    for i, value in enumerate(_array(values, path, minimum=minimum)):
        field = f'{path}[{i}]'
        _ref(value, field, index)
        if value in found:
            _fail(field, f'duplicate reference {value!r}')
        found.add(value)


def _indexed(rows, path, key_field='id', *, size=None, minimum=0, row_paths=None):
    index = {}
    for i, row in enumerate(_array(rows, path, size=size, minimum=minimum)):
        field = f'{path}[{i}]'
        if not isinstance(row, dict) or key_field not in row:
            _fail(field, f'expected an object with {key_field}')
        key = _id(row[key_field], f'{field}.{key_field}')
        if key in index:
            _fail(f'{field}.{key_field}', f'duplicate ID {key!r}')
        index[key] = row
        if row_paths is not None:
            row_paths[key] = field
    return index


def _sources(row, path, sections):
    _refs(row['source_ids'], f'{path}.source_ids', sections['sources'], minimum=1)


def _events(row, path, sections, owner_kind, owner_id):
    field = f'{path}.event_ids'
    _refs(row['event_ids'], field, sections['events'])
    for i, event_id in enumerate(row['event_ids']):
        event = sections['events'][event_id]
        kind, owner = event['owner_kind'], event['owner_id']
        if kind == 'common' and owner_kind == 'ruleset':
            continue
        shared_chrono = (owner_kind == kind == 'character'
                         and owner_id == _CHRONO_STORY_VARIANT and owner == _CHRONO_VARIANT
                         and event_id == _CHRONO_LEGACY_EVENT
                         and event['binding_id'] == 'legacy.character.chrono-genesis')
        if (kind != owner_kind or owner != owner_id) and not shared_chrono:
            _fail(f'{field}[{i}]', f'event {event_id!r} is not owned by {owner_kind} {owner_id!r}')


def _evolutions(values, path, kind, awakening_ids=()):
    _refs(values, path, EVOLUTION_RULES)
    for i, rule_id in enumerate(values):
        rule = EVOLUTION_RULES[rule_id]
        if rule.kind != kind or (kind == 'character' and rule.original_id not in awakening_ids):
            _fail(f'{path}[{i}]', f'evolution {rule_id!r} does not belong to this {kind}')


def _profiles(row, path, field, maximum, validate):
    found = set()
    for i, profile in enumerate(_array(row['profiles'], f'{path}.profiles', minimum=1)):
        item = f'{path}.profiles[{i}]'
        if not isinstance(profile, dict) or field not in profile:
            _fail(item, f'expected an object with {field}')
        level = _number(profile[field], f'{item}.{field}', 1, maximum)
        if level in found:
            _fail(f'{item}.{field}', f'duplicate {field} {level}')
        found.add(level)
        validate(profile, item)


def _validate_character(row, path, sections):
    _record(row, path, 'character_id variant_id name profiles growth_pct aptitudes unique_skill_id '
                       'starting_skill_ids awakening_skill_ids evolution_rule_ids schedule_id event_ids source_ids')
    _id(row['character_id'], f'{path}.character_id')
    _text(row['name'], f'{path}.name')

    def profile(value, field):
        _record(value, field, 'stars initial_stats unique_initial_level')
        _integers(value['initial_stats'], f'{field}.initial_stats', 5)
        _number(value['unique_initial_level'], f'{field}.unique_initial_level', 1, 6)

    _profiles(row, path, 'stars', 5, profile)
    _integers(row['growth_pct'], f'{path}.growth_pct', 5, 0, 100)
    _record(row['aptitudes'], f'{path}.aptitudes', ' '.join(_APTITUDES))
    for key, grade in row['aptitudes'].items():
        _enum(grade, f'{path}.aptitudes.{key}', tuple('SABCDEFG'))
    _ref(row['unique_skill_id'], f'{path}.unique_skill_id', sections['skills'])
    _refs(row['starting_skill_ids'], f'{path}.starting_skill_ids', sections['skills'])
    if row['unique_skill_id'] in row['starting_skill_ids']:
        _fail(f'{path}.starting_skill_ids', 'the unique skill is granted separately')
    awakening_ids = row['awakening_skill_ids']
    _refs(awakening_ids, f'{path}.awakening_skill_ids', _AWAKENING)
    actor = (row['character_id'], row['variant_id'])
    if (awakening_ids or row['evolution_rule_ids']) and actor not in _CHRONO_ACTORS:
        _fail(path, 'the registered legacy awakening and character evolution rules belong to Chrono')
    if row['variant_id'] == _CHRONO_STORY_VARIANT:
        origin = sections['characters'].get(_CHRONO_VARIANT)
        if (actor not in _CHRONO_ACTORS or origin is None
                or origin['character_id'] != 'chrono-genesis'
                or row['unique_skill_id'] != 'weaving-history'
                or origin['unique_skill_id'] != 'weaving-history'
                or not {'baseline', 'chrono-community'} <= set(row['source_ids'])
                or not {'baseline', 'chrono-community'} <= set(origin['source_ids'])
                or any(sections['sources'].get(key, {}).get('reference') != ref
                       for key, ref in _CHRONO_SOURCES.items())
                or any(row[field] != origin[field] for field in _CHRONO_ALIAS_FIELDS)
                or not set(awakening_ids) <= _CHRONO_AWAKENING_IDS
                or not set(row['evolution_rule_ids']) <= _CHRONO_EVOLUTION_IDS):
            _fail(path, 'story alias must identify the sourced Chrono character and its registered rules')
    _evolutions(row['evolution_rule_ids'], f'{path}.evolution_rule_ids', 'character', awakening_ids)
    _ref(row['schedule_id'], f'{path}.schedule_id', sections['schedules'])
    _events(row, path, sections, 'character', row['variant_id'])


def _validate_card(row, path, sections):
    _record(row, path, 'card_id character_id name title type rarity note effect_units profiles '
                       'hint_skill_ids event_ids source_ids')
    _id(row['character_id'], f'{path}.character_id')
    for key in ('name', 'title'):
        _text(row[key], f'{path}.{key}')
    kind = _enum(row['type'], f'{path}.type', _CARD_TYPES)
    rarity = _enum(row['rarity'], f'{path}.rarity', _LEVEL_CAPS)
    if row['note'] is not None:
        _text(row['note'], f'{path}.note')
    _enum(row['effect_units'], f'{path}.effect_units', ('legacy-card-units-v1',))
    _refs(row['hint_skill_ids'], f'{path}.hint_skill_ids', sections['skills'])
    _events(row, path, sections, 'card', row['card_id'])

    def profile(value, field):
        _record(value, field, 'level mode includes_unique effects')
        _enum(value['mode'], f'{field}.mode', ('effective_snapshot',))
        if value['includes_unique'] is not True:
            _fail(f'{field}.includes_unique', 'an effective snapshot must already include the unique effect')
        validate_card_effects(value['effects'], kind, field)

    _profiles(row, path, 'level', _LEVEL_CAPS[rarity], profile)


def validate_card_effects(effects, kind, field):
    effect_path = f'{field}.effects'
    effects = _record(effects, effect_path,
                      'friendship training motivation bond specialty bonus race fans hint_lv hint_rate initial',
                      'wisdom_heal event_heal event_effect fail_drop cost_drop')
    for key, item in effects.items():
        p = f'{effect_path}.{key}'
        if key in ('bonus', 'initial'):
            _integers(item, p, 6 if key == 'bonus' else 5)
        elif key == 'bond':
            _number(item, p, 0, 100)
        elif key == 'hint_lv':
            _number(item, p, 0, 5)
        elif key in ('specialty', 'wisdom_heal'):
            _number(item, p)
        else:
            _number(item, p, maximum=100 if key in ('fail_drop', 'cost_drop') else None,
                    fractional=True)
    if 'wisdom_heal' in effects and kind != 'wisdom':
        _fail(f'{effect_path}.wisdom_heal', 'only a wisdom card can grant wisdom training HP')


def _validate_schedule(row, path, _sections):
    _record(row, path, 'id goals source_ids')
    goals = _indexed(row['goals'], f'{path}.goals', minimum=1)
    prev_turn = 0
    for i, goal in enumerate(goals.values()):
        field = f'{path}.goals[{i}]'
        _record(goal, field, 'id legacy_rule_id turn name legacy_max_rank distance_m distance_type')
        if goal['legacy_rule_id'] is not None:
            _ref(goal['legacy_rule_id'], f'{field}.legacy_rule_id', _RACE_IDS)
        prev_turn = _number(goal['turn'], f'{field}.turn', prev_turn + 1, 72)
        _text(goal['name'], f'{field}.name')
        _number(goal['legacy_max_rank'], f'{field}.legacy_max_rank', 1, 18)
        distance = _number(goal['distance_m'], f'{field}.distance_m', 1)
        expected = '短距离' if distance <= 1400 else '一哩' if distance <= 1800 else (
            '中距离' if distance <= 2400 else '长距离')
        _enum(goal['distance_type'], f'{field}.distance_type', (expected,))


def _validate_inheritance(row, path, _sections):
    _record(row, path, 'id holders source_ids')
    holders = _indexed(row['holders'], f'{path}.holders', size=6)
    parents = list(holders)[:2]
    counts = dict.fromkeys(parents, 0)
    for i, holder in enumerate(holders.values()):
        field = f'{path}.holders[{i}]'
        _record(holder, field, 'id parent_id name identity factors')
        if i < 2:
            if holder['parent_id'] is not None:
                _fail(f'{field}.parent_id', 'the first two holders are the parents')
        else:
            _ref(holder['parent_id'], f'{field}.parent_id', counts)
            counts[holder['parent_id']] += 1
        _text(holder['name'], f'{field}.name')
        _text(holder['identity'], f'{field}.identity')
        seen = set()
        for j, factor in enumerate(_array(holder['factors'], f'{field}.factors')):
            p = f'{field}.factors[{j}]'
            _record(factor, p, 'kind name stars')
            kind = _enum(factor['kind'], f'{p}.kind', _FACTOR_KINDS)
            name = _text(factor['name'], f'{p}.name')
            if kind == 'blue':
                _enum(name, f'{p}.name', _STATS)
            if kind == 'red':
                _enum(name, f'{p}.name', _APTITUDES)
            if (kind, name) in seen:
                _fail(p, f'duplicate {kind} factor {name!r} for this holder')
            seen.add((kind, name))
            _number(factor['stars'], f'{p}.stars', 1, 3)
    if any(count != 2 for count in counts.values()):
        _fail(f'{path}.holders', 'each parent must have two grandparents')


def _validate_ruleset(row, path, sections):
    _record(row, path, 'id scenario_id labels extra_actions extra_facilities caps plan_turns eval_turns space eval_status eval_pt eval_bonus '
                       'non_skill_factors inheritance_base_pct race_assumptions scenario_evolution_rule_ids '
                       'event_ids source_ids')
    _enum(row['scenario_id'], f'{path}.scenario_id', ('design-your-island',))
    if _array(row['labels'], f'{path}.labels', size=5) != list(_STATS):
        _fail(f'{path}.labels', 'expected the fixed runtime stat order')
    for key, size in (('extra_actions', 4), ('extra_facilities', 1)):
        for i, label in enumerate(_array(row[key], f'{path}.{key}', size=size)):
            _text(label, f'{path}.{key}[{i}]')
    _integers(row['caps'], f'{path}.caps', 5, 1)
    _integers(row['space'], f'{path}.space', 5, 1)
    for key in ('plan_turns', 'eval_turns'):
        _integers(row[key], f'{path}.{key}', 5, 1, 72)
        if sorted(set(row[key])) != row[key]:
            _fail(f'{path}.{key}', 'expected distinct turns in increasing order')
    if any(not plan < evaluation or (i and plan <= row['eval_turns'][i-1])
           for i, (plan, evaluation) in enumerate(zip(row['plan_turns'], row['eval_turns']))):
        _fail(f'{path}.plan_turns', 'planning and evaluation turns must alternate')
    for key in ('eval_status', 'eval_pt', 'eval_bonus'):
        for i, band in enumerate(_array(row[key], f'{path}.{key}', size=2)):
            p = f'{path}.{key}[{i}]'
            if key == 'eval_bonus':
                for j, vector in enumerate(_array(band, p, size=6)):
                    _integers(vector, f'{p}[{j}]', 3)
            else:
                _integers(band, p, 6)
    if not isinstance(row['non_skill_factors'], dict):
        _fail(f'{path}.non_skill_factors', 'expected an object')
    for key, note in row['non_skill_factors'].items():
        _text(key, f'{path}.non_skill_factors key')
        _text(note, f'{path}.non_skill_factors.{key}')
    probabilities = _record(row['inheritance_base_pct'], f'{path}.inheritance_base_pct',
                            ' '.join(_FACTOR_KINDS))
    for kind, values in probabilities.items():
        _integers(values, f'{path}.inheritance_base_pct.{kind}', 3, 0, 100)
    ranks = _record(row['race_assumptions'], f'{path}.race_assumptions', 'ordinary_finish_rank ura_finish_rank')
    for key, value in ranks.items():
        _number(value, f'{path}.race_assumptions.{key}', 1, 18)
    _evolutions(row['scenario_evolution_rule_ids'], f'{path}.scenario_evolution_rule_ids', 'scenario')
    _events(row, path, sections, 'ruleset', row['id'])


def _event_label(value, path):
    value = _text(value, path)
    if len(value) > 120 or not value.isprintable():
        _fail(path, 'expected a single printable label of at most 120 characters')
    if any(term in value for term in LEGACY_FAN_LETTER_TERMS):
        _fail(path, 'contains a reserved legacy fan-letter term')


def _validate_effect_trigger(trigger, path, kind, sections):
    _record(trigger, path, 'phase', 'turn conditions probability')
    _enum(trigger['phase'], f'{path}.phase', EFFECT_PHASES)
    if 'turn' in trigger:
        _number(trigger['turn'], f'{path}.turn', 1, EFFECT_MAX_TURN)
    conditions_path = f'{path}.conditions'
    conditions = _record(trigger.get('conditions', {}), conditions_path, '',
                         ' '.join(EFFECT_CONDITION_LIMITS))
    if ('turn' in trigger) == ('turn' in conditions):
        _fail(path, 'expected exactly one of turn or conditions.turn')
    for name, bounds in conditions.items():
        field = f'{conditions_path}.{name}'
        if name == 'owner_bond' and kind != 'card':
            _fail(field, 'only a card event can read its owning instance bond')
        _record(bounds, field, '', 'min max')
        if not bounds:
            _fail(field, 'expected at least one inclusive min or max')
        minimum, maximum = EFFECT_CONDITION_LIMITS[name]
        for key, value in bounds.items():
            _number(value, f'{field}.{key}', minimum, maximum)
        if 'min' in bounds and 'max' in bounds and bounds['min'] > bounds['max']:
            _fail(field, 'min must not exceed max')
    if 'probability' in trigger:
        field = f'{path}.probability'
        probability = _record(trigger['probability'], field, 'value source_ids practice_assumption')
        if probability['value'] is not None:
            _number(probability['value'], f'{field}.value', 0, 1, fractional=True)
        _sources(probability, field, sections)
        _text(probability['practice_assumption'], f'{field}.practice_assumption')


def _validate_effect_event(row, path, sections):
    _record(row, path, 'id binding_id owner_kind owner_id source_ids title trigger choices', 'note')
    kind = _enum(row['owner_kind'], f'{path}.owner_kind', ('character', 'card'))
    _ref(row['owner_id'], f'{path}.owner_id', sections[_OWNER_SECTIONS[kind]])
    _event_label(row['title'], f'{path}.title')
    if 'note' in row:
        _text(row['note'], f'{path}.note')
    _validate_effect_trigger(row['trigger'], f'{path}.trigger', kind, sections)
    choices_path = f'{path}.choices'
    choices = _indexed(row['choices'], choices_path, minimum=1)
    if len(choices) > 8:
        _fail(choices_path, 'expected at most 8 choices')
    for i, choice in enumerate(choices.values()):
        field = f'{choices_path}[{i}]'
        _record(choice, field, 'id label effect')
        _event_label(choice['label'], f'{field}.label')
        effect_path = f'{field}.effect'
        effect = _record(choice['effect'], effect_path, '', 'hp stats pt mood hint card_bond handler')
        if 'handler' in effect:
            if set(effect) != {'handler'}:
                _fail(effect_path, 'handler is mutually exclusive with static effects')
            try:
                validate_handler_definition(
                    effect['handler'], owner_kind=kind,
                    condition_names=row['trigger'].get('conditions', {}).keys())
            except (TypeError, ValueError) as exc:
                _fail(f'{effect_path}.handler', str(exc))
            continue
        for key, minimum, maximum in (('hp', -120, 120), ('pt', 0, 500), ('mood', -4, 4),
                                      ('card_bond', -100, 100)):
            if key in effect:
                if key == 'card_bond' and kind != 'card':
                    _fail(f'{effect_path}.{key}', 'only the owning card can receive a card bond change')
                _number(effect[key], f'{effect_path}.{key}', minimum, maximum)
        if 'stats' in effect:
            _integers(effect['stats'], f'{effect_path}.stats', 5, -100, 100)
        if 'hint' in effect:
            hint_path = f'{effect_path}.hint'
            hint = _record(effect['hint'], hint_path, 'skill_id level')
            _ref(hint['skill_id'], f'{hint_path}.skill_id', sections['skills'])
            _number(hint['level'], f'{hint_path}.level', 1, 5)


def _validate_event(row, path, sections, bindings):
    binding_id = _id(row.get('binding_id'), f'{path}.binding_id')
    if binding_id == EFFECT_BINDING_ID:
        _validate_effect_event(row, path, sections)
        return
    binding = _ref(binding_id, f'{path}.binding_id', bindings)
    _record(row, path, 'id binding_id owner_kind owner_id source_ids')
    kind = _enum(row['owner_kind'], f'{path}.owner_kind', (*_OWNER_SECTIONS, 'common'))
    if kind != binding.owner_kind:
        _fail(f'{path}.owner_kind', 'owner kind does not match the registered binding')
    if kind == 'common':
        if row['owner_id'] is not None:
            _fail(f'{path}.owner_id', 'common events have no fixed owner')
    else:
        _ref(row['owner_id'], f'{path}.owner_id', sections[_OWNER_SECTIONS[kind]])
        if binding.owner_id is not None and row['owner_id'] != binding.owner_id:
            _fail(f'{path}.owner_id', 'owner ID does not match the registered binding')


def _selected_profile(definition, value, field, path):
    if not any(profile[field] == value for profile in definition['profiles']):
        _fail(path, f'unsupported {field} {value} for the selected definition')


def _validate_preset(row, path, sections):
    _record(row, path, 'id ruleset_id variant_id stars awakening_level inheritance_id '
                       'card_instances initial notes source_ids', 'card_effect_behavior inheritance_effect_behavior unified_behavior')
    if 'unified_behavior' in row:
        _enum(row['unified_behavior'], f'{path}.unified_behavior', ('all-enabled/v1',))
    if 'card_effect_behavior' in row:
        _enum(row['card_effect_behavior'], f'{path}.card_effect_behavior',
              ('legacy-card-base-effects/v1',))
    if 'inheritance_effect_behavior' in row:
        _enum(row['inheritance_effect_behavior'], f'{path}.inheritance_effect_behavior',
              ('current-lineage-effects/v1',))
    rules = _ref(row['ruleset_id'], f'{path}.ruleset_id', sections['rulesets'])
    character = _ref(row['variant_id'], f'{path}.variant_id', sections['characters'])
    stars = _number(row['stars'], f'{path}.stars', 1, 5)
    _selected_profile(character, stars, 'stars', f'{path}.stars')
    _number(row['awakening_level'], f'{path}.awakening_level', 1, 5)
    _ref(row['inheritance_id'], f'{path}.inheritance_id', sections['inheritances'])
    cards = _indexed(row['card_instances'], f'{path}.card_instances', 'instance_id', size=6)
    seen = set()
    for i, instance in enumerate(cards.values()):
        p = f'{path}.card_instances[{i}]'
        _record(instance, p, 'instance_id card_id level')
        card = _ref(instance['card_id'], f'{p}.card_id', sections['cards'])
        if instance['card_id'] in seen:
            _fail(f'{p}.card_id', 'duplicate card in the deck')
        seen.add(instance['card_id'])
        level = _number(instance['level'], f'{p}.level', 1)
        _selected_profile(card, level, 'level', f'{p}.level')
    initial = _record(row['initial'], f'{path}.initial', 'turn hp max_hp mood fans skill_pt')
    _number(initial['turn'], f'{path}.initial.turn', 1,
            min(rules['plan_turns'][0], sections['schedules'][character['schedule_id']]['goals'][0]['turn']))
    max_hp = _number(initial['max_hp'], f'{path}.initial.max_hp', 1)
    _number(initial['hp'], f'{path}.initial.hp', 0, max_hp)
    _number(initial['mood'], f'{path}.initial.mood', 1, 5)
    for key in ('fans', 'skill_pt'):
        _number(initial[key], f'{path}.initial.{key}')
    for i, note in enumerate(_array(row['notes'], f'{path}.notes')):
        _text(note, f'{path}.notes[{i}]')


def _read(directory, name):
    path = directory / f'{name}.json'

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail(path, f'duplicate JSON field {key!r}')
            result[key] = value
        return result

    def finite(value, field):
        if type(value) is float and not isfinite(value):
            _fail(field, 'expected a finite number')
        if isinstance(value, dict):
            for key, item in value.items():
                finite(item, f'{field}.{key}')
        elif isinstance(value, list):
            for i, item in enumerate(value):
                finite(item, f'{field}[{i}]')

    try:
        value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_keys)
    except ContentValidationError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        _fail(path, str(exc))
    try:
        finite(value, str(path))
    except RecursionError:
        _fail(path, 'content exceeds the supported nesting depth')
    return value


def _bindings(additions):
    bindings = dict(_EVENT_BINDINGS)
    if additions is None:
        return bindings
    if not isinstance(additions, Mapping):
        _fail('event_bindings', 'expected a mapping of binding IDs to EventBinding values')
    for key, binding in additions.items():
        path = f'event_bindings[{key!r}]'
        _id(key, path)
        if key in bindings or key == EFFECT_BINDING_ID:
            _fail(path, 'cannot override a built-in binding')
        if not isinstance(binding, EventBinding):
            _fail(path, 'expected EventBinding')
        kind = _enum(binding.owner_kind, path, (*_OWNER_SECTIONS, 'common'))
        if binding.owner_id is not None:
            if kind == 'common':
                _fail(path, 'common bindings cannot constrain an owner ID')
            _id(binding.owner_id, path)
        bindings[key] = binding
    return bindings


_USER_CONTENT_DIR = Path(__file__).resolve().parents[2] / 'content-unified'


@lru_cache(maxsize=1)
def _bundled_sections():
    # All consumers may share this built-in catalog. External content is validated per load.
    from . import _freeze
    manifest, sections = _read_content(_USER_CONTENT_DIR, None)
    return _freeze(manifest), _freeze(sections)


def read_content(directory, event_bindings):
    if directory == _USER_CONTENT_DIR and event_bindings is None:
        return _bundled_sections()
    return _read_content(directory, event_bindings)


def _read_content(directory, event_bindings):
    bindings = _bindings(event_bindings)
    manifest_path = str(directory / 'manifest.json')
    manifest = _record(_read(directory, 'manifest'), manifest_path,
                       'schema_version content_version default_preset_id')
    _number(manifest['schema_version'], f'{manifest_path}.schema_version', 1, 1)
    _id(manifest['content_version'], f'{manifest_path}.content_version')

    sections, paths = {}, {}
    for name in _SECTIONS:
        paths[name] = {}
        sections[name] = _indexed(_read(directory, name), str(directory / f'{name}.json'),
                                  _SECTION_KEYS.get(name, 'id'),
                                  minimum=0 if name in ('skills', 'events') else 1,
                                  row_paths=paths[name])
    for key, row in sections['sources'].items():
        path = paths['sources'][key]
        _record(row, path, 'id reference note')
        _text(row['reference'], f'{path}.reference')
        _text(row['note'], f'{path}.note')
    names = set()
    for key, row in sections['skills'].items():
        path = paths['skills'][key]
        _record(row, path, 'id legacy_name source_ids', 'legacy_starting_name')
        for name in {_text(row[field], f'{path}.{field}') for field in
                     ('legacy_name', 'legacy_starting_name') if field in row}:
            if name in names:
                _fail(path, f'duplicate legacy skill name {name!r}')
            names.add(name)
        _sources(row, path, sections)
    for key, row in sections['events'].items():
        path = paths['events'][key]
        _validate_event(row, path, sections, bindings)
        _sources(row, path, sections)

    for name, validator in (
        ('schedules', _validate_schedule), ('inheritances', _validate_inheritance),
        ('rulesets', _validate_ruleset), ('characters', _validate_character),
        ('cards', _validate_card), ('presets', _validate_preset),
    ):
        if name == 'presets' and directory == _USER_CONTENT_DIR:
            from practice_room.tw_data import get_tw_data
            data = get_tw_data()
            actor = data.character_by_id[113301]
            levels = data.config['game_mechanics']['unique']['start_by_star']
            for character in sections['characters'].values():
                if (character['character_id'], character['variant_id']) in _CHRONO_ACTORS:
                    character['profiles'] = [
                        dict(stars=r['rarity'], unique_initial_level=levels[r['rarity']-1],
                             initial_stats=[r['base_stats'][k] for k in ('speed','stamina','pow','guts','wiz')])
                        for r in actor['rarity_variants']]
        for key, row in sections[name].items():
            path = paths[name][key]
            validator(row, path, sections)
            _sources(row, path, sections)
    _ref(manifest['default_preset_id'], f'{manifest_path}.default_preset_id', sections['presets'])
    return manifest, sections
