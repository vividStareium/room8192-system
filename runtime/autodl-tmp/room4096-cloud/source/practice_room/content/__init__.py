"""Validated, immutable practice content and the legacy data projection."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ._schema import _CARD_TYPES, ContentValidationError, EventBinding, read_content


DEFAULT_CONTENT_DIR = Path(__file__).resolve().parents[2] / 'content'


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _copy(value):
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_copy(item) for item in value]
    return value


Definition = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class ContentBundle:
    content_version: str
    default_preset_id: str
    presets: Mapping[str, Definition]
    characters: Mapping[str, Definition]
    cards: Mapping[str, Definition]
    skills: Mapping[str, Definition]
    schedules: Mapping[str, Definition]
    events: Mapping[str, Definition]
    inheritances: Mapping[str, Definition]
    rulesets: Mapping[str, Definition]
    sources: Mapping[str, Definition]

    def resolve_character(self, variant_id: str, stars: int) -> tuple[Definition, Definition]:
        """Return the exact variant definition and star profile, both read only."""
        return _resolve(self.characters, 'characters', variant_id, 'stars', stars)

    def resolve_card(self, card_id: str, level: int) -> tuple[Definition, Definition]:
        """Return the exact card definition and effective level profile, both read only."""
        return _resolve(self.cards, 'cards', card_id, 'level', level)

    def make_legacy_data(self, preset_id: str | None = None) -> dict[str, object]:
        """Return independent mutable values in the historical data.py shapes."""
        key = self.default_preset_id if preset_id is None else preset_id
        preset = _lookup(self.presets, 'presets', key)
        rules = self.rulesets[preset['ruleset_id']]
        char, profile = self.resolve_character(preset['variant_id'], preset['stars'])
        schedule = self.schedules[char['schedule_id']]
        inheritance = self.inheritances[preset['inheritance_id']]
        labels = _copy(rules['labels'])
        card_rows, hints = [], []
        for instance in preset['card_instances']:
            card, snapshot = self.resolve_card(instance['card_id'], instance['level'])
            row = dict(name=card['name'], title=card['title'], type=_CARD_TYPES.index(card['type']),
                       level=snapshot['level'], rarity=card['rarity'], **_copy(snapshot['effects']))
            if card['note'] is not None:
                row['note'] = card['note']
            card_rows.append(row)
            hints.append([self.skills[skill_id]['legacy_name'] for skill_id in card['hint_skill_ids']])

        skills = [self.skills[char['unique_skill_id']]['legacy_name']]
        for skill_id in char['starting_skill_ids']:
            skill = self.skills[skill_id]
            skills.append(skill.get('legacy_starting_name', skill['legacy_name']))
        return dict(
            LABELS=labels,
            ACTIONS=labels + _copy(rules['extra_actions']),
            FACILITIES=[label + '设施' for label in labels] + _copy(rules['extra_facilities']),
            INITIAL=_copy(profile['initial_stats']),
            GROWTH=_copy(char['growth_pct']),
            CAPS=_copy(rules['caps']),
            APTITUDES=_copy(char['aptitudes']),
            OWN_SKILLS=skills,
            GOALS=[(goal['turn'], goal['name'], goal['legacy_max_rank'],
                    goal['distance_m'], goal['distance_type']) for goal in schedule['goals']],
            PLAN_TURNS=_copy(rules['plan_turns']),
            EVAL_TURNS=_copy(rules['eval_turns']),
            SPACE=_copy(rules['space']),
            EVAL_STATUS=_copy(rules['eval_status']),
            EVAL_PT=_copy(rules['eval_pt']),
            EVAL_BONUS=_copy(rules['eval_bonus']),
            CARDS=card_rows,
            TRAINING_HINT_SKILLS=hints,
            LEGACIES=[{k: _copy(holder[k]) for k in ('name', 'identity', 'factors')}
                      for holder in inheritance['holders']],
            NON_SKILL_FACTORS=_copy(rules['non_skill_factors']),
            BASE_PROB=_copy(rules['inheritance_base_pct']),
            NOTES=_copy(preset['notes']),
        )


def _lookup(index, section, key):
    if not isinstance(key, str) or key not in index:
        raise ContentValidationError(f'{section}.json: unknown ID {key!r}')
    return index[key]


def _resolve(index, section, key, field, value):
    definition = _lookup(index, section, key)
    for profile in definition['profiles']:
        if type(value) is int and profile[field] == value:
            return definition, profile
    raise ContentValidationError(f'{section}.json: {key}.profiles: unsupported {field} {value!r}')


def load_content(
    directory: str | Path | None = None,
    *,
    event_bindings: Mapping[str, EventBinding] | None = None,
) -> ContentBundle:
    """Load one directory with no fallback, validate all records, and freeze the result."""
    directory = DEFAULT_CONTENT_DIR if directory is None else Path(directory)
    manifest, sections = read_content(directory, event_bindings)
    return ContentBundle(manifest['content_version'], manifest['default_preset_id'],
                         **{name: _freeze(index) for name, index in sections.items()})
