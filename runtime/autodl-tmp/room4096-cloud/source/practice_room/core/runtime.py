"""Resolved inputs for one episode, separate from the mutable Practice state."""
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Mapping

from practice_room.tw_data import character_inputs, get_tw_data, project_card_profile
from practice_room import support_cards
from practice_room.content import ContentBundle, ContentValidationError, DEFAULT_CONTENT_DIR, load_content
from practice_room.content._schema import _CHRONO_ACTORS
from practice_room.core import internal
from practice_room.events.dispatch import pin_effect_events
from practice_room.races import bind_schedule
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR, require_episode_behavior
from practice_room.content.user_island import (USER_PRESET, _selected_instances, resolve_deck_effects,
                                               user_island_content)

_CHRONO_VARIANT = 'chrono-genesis-historian'
_OFFICIAL_DEFAULT_SELECTED_SHA256 = '301ceace54524a525770dea9a9e7bf32ff836f41fb3d8680cf7aa371be124e1c'
_LEGACY_CARD_ORDER = (
    'kitasan-black-passion', 'tosen-jordan-in-my-way', 'narita-brian-arrow',
    'sirius-symboli-first-star', 'fine-motion-gratitude', 'tucker-bryne-instinct',
)


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def detached(value):
    if isinstance(value, Mapping):
        return {key: detached(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [detached(item) for item in value]
    return value


@lru_cache(maxsize=1)
def _user_catalog():
    return user_island_content(expanded=True)


def _user_content(deck):
    bundle = _user_catalog()
    preset = bundle.presets[USER_PRESET]
    actor = bundle.characters[preset['variant_id']]
    instances = _selected_instances(deck, bundle.cards, character_id=actor['character_id'])
    selected = _freeze(dict(preset, card_instances=instances))
    return replace(bundle, presets=MappingProxyType({USER_PRESET: selected}))


@lru_cache(maxsize=32)
def _verified_selection(deck, stars):
    bundle = _user_content([dict(card_id=cid, level=level) for cid, level in deck])
    preset = dict(bundle.presets[USER_PRESET], stars=stars)
    bundle = replace(bundle, presets=MappingProxyType({USER_PRESET: _freeze(preset)}))
    return resolve_runtime(bundle, USER_PRESET)


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    identity: Mapping
    values: Mapping
    goals: tuple
    legacy_injections: bool
    episode_behavior: str | None = None
    _computed_selected_sha256: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.episode_behavior is not None and self.identity.get('preset_id') == USER_PRESET:
            # Rebuild from the trusted local profiles, retaining the chosen slot order.
            deck = tuple((r['card_id'], r['level']) for r in self.values['card_instances'])
            expected = _verified_selection(deck, self.values['stars'])
            if (self.episode_behavior != CURRENT_EPISODE_BEHAVIOR or self.identity != expected.identity
                    or self.values != expected.values or self.goals != expected.goals or self.legacy_injections):
                raise ValueError('unsupported manual deck or episode behavior')
        elif self.episode_behavior is not None:
            require_episode_behavior(self.episode_behavior, self.identity)

    def __deepcopy__(self, memo):
        # All selected definitions and the bound schedule are immutable.
        return self

    @property
    def chrono_events(self):
        return ((self.identity['character_id'], self.identity['variant_id']) in _CHRONO_ACTORS
                and 'legacy.character.chrono-genesis' in self.values['character_event_bindings'])

    @property
    def legacy_card_events(self):
        instances = self.values['card_instances']
        return (tuple(row['card_id'] for row in instances) == _LEGACY_CARD_ORDER
                and all(f'legacy.card.{cid}' in row['event_bindings']
                        for cid, row in zip(_LEGACY_CARD_ORDER, instances)))

    def __reduce__(self):
        # Preserve trusted local pickle compatibility without pickling mappingproxy.
        args = (detached(self.identity), detached(self.values), self.goals, self.legacy_injections)
        if self.episode_behavior is not None:
            args += (self.episode_behavior,)
        return (_restore_config, args)

    def snapshot(self):
        """The three-key content projection used by the existing selection digests."""
        return {'identity': detached(self.identity), 'selected': detached(self.values),
                'goals': [asdict(goal) for goal in self.goals]}

    def selected_content_digest(self):
        """Return the computed digest of this immutable configuration."""
        digest = self._computed_selected_sha256
        if digest is None:
            snapshot = self.snapshot()
            snapshot['identity'].pop('selected_sha256', None)
            encoded = json.dumps(snapshot, ensure_ascii=False, sort_keys=True,
                                 separators=(',', ':'), allow_nan=False)
            digest = sha256(encoded.encode('utf-8')).hexdigest()
            object.__setattr__(self, '_computed_selected_sha256', digest)
        return digest

    def episode_snapshot(self):
        """Full JSON-ready inputs, including an explicitly bound behavior if new."""
        result = self.snapshot()
        if self.episode_behavior is not None:
            result['episode_behavior'] = self.episode_behavior
        return result


def _restore_config(identity, values, goals, legacy_injections, episode_behavior=None):
    return RuntimeConfig(_freeze(identity), _freeze(values), goals, legacy_injections, episode_behavior)


def resolve_runtime(content: ContentBundle | None, preset_id: str | None, *,
                    include_cards: bool = True, episode_behavior: str | None = None) -> RuntimeConfig:
    if content is None and preset_id in (None, USER_PRESET):
        content = _user_catalog()
        preset_id = USER_PRESET
    if content is None and preset_id == 'island-unified-all-enabled-v1':
        content = load_content(DEFAULT_CONTENT_DIR.parent / 'content-unified')
    if content is None and preset_id == 'island-rules-practice-v1':
        # Only this explicit built-in selector opts into the new trusted bundle.
        # Treat it identically to an explicitly loaded bundle, including restore.
        content = load_content(DEFAULT_CONTENT_DIR.parent / 'content-island-rules')
    compatibility = content is None and preset_id is None
    bundle = load_content() if content is None else content
    if not isinstance(bundle, ContentBundle):
        raise TypeError('content must be a validated ContentBundle')
    key = bundle.default_preset_id if preset_id is None else preset_id
    legacy = bundle.make_legacy_data(key)  # also validates the preset selector
    preset = bundle.presets[key]
    actor, profile = bundle.resolve_character(preset['variant_id'], preset['stars'])
    rules = bundle.rulesets[preset['ruleset_id']]
    schedule = bundle.schedules[actor['schedule_id']]
    initial = preset['initial']
    if initial['turn'] != 1:
        raise ContentValidationError(f'presets.json: {key}.initial.turn: new practice starts at turn 1')
    if rules['plan_turns'][0] <= initial['turn']:
        raise ContentValidationError(
            f"presets.json: {key}; rulesets.json: {rules['id']}.plan_turns[0] must follow the opening turn")
    goals = bind_schedule(schedule)
    instances = []
    for instance, row, hints in zip(preset['card_instances'], legacy['CARDS'],
                                    legacy['TRAINING_HINT_SKILLS'], strict=True):
        card, selected_profile = bundle.resolve_card(instance['card_id'], instance['level'])
        if key == USER_PRESET:
            sid = card['support_card_id']
            tw_card = get_tw_data().support_by_id[sid]
            effects, initial_pt = project_card_profile(sid, instance['level'])
            kind = ('speed', 'stamina', 'power', 'guts', 'wit', 'friend').index(tw_card['support_type'])
            row = dict(name=card['name'], title=card['title'], type=kind, rarity=tw_card['rarity_label'],
                       level=instance['level'], **effects)
            hint_ids = tuple(dict.fromkeys(r['skill_id'] for r in tw_card['hint_skill_list']))
            hints = list(map(str, hint_ids))
        support_cards.validate_preview_card(instance, row)
        instances.append(dict(instance_id=instance['instance_id'], card_id=instance['card_id'],
                              level=instance['level'], event_ids=card['event_ids'],
                              event_bindings=[bundle.events[i]['binding_id'] for i in card['event_ids']],
                              hint_skill_ids=card['hint_skill_ids'], hints=hints, effective=row))
        if key == USER_PRESET:
            instances[-1].update(hint_skill_ids=hint_ids, initial_skill_pt=initial_pt,
                                 character_id=card['character_id'], support_card_id=card['support_card_id'],
                                 profile_mode=selected_profile['mode'], includes_unique=selected_profile['includes_unique'])
            for event_id in card['event_ids']:
                event = bundle.events[event_id]
                if 'support_event_pack' in event:
                    instances[-1]['support_event_pack'] = event['support_event_pack']
            if card.get('coverage', {}).get('hint_skill_id_mapping') == 'no_hint_skills':
                reward = card['hint_status']
                if (card['hint_skill_ids'] or len(reward) != 6
                        or any(type(value) is not int or value < 0 for value in reward)):
                    raise ContentValidationError('空技能池属性提示配置无效。')
                instances[-1]['empty_hint_reward'] = reward
        if key == USER_PRESET and 'conditional_effects' in selected_profile:
            card_rules = resolve_deck_effects(
                selected_profile['conditional_effects'],
                (bundle.cards[slot['card_id']]['type'] for slot in preset['card_instances']),
            )
            instances[-1].update(conditional_effects=card_rules)
    if initial['max_hp'] > 120:
        raise ContentValidationError(f'presets.json: {key}.initial.max_hp exceeds the preview limit of 120')
    for i, (stat, cap) in enumerate(zip(legacy['INITIAL'], legacy['CAPS'], strict=True)):
        if not 1 <= internal(cap) <= 2800:
            raise ContentValidationError(f"rulesets.json: {rules['id']}.caps[{i}] exceeds the preview range")
        if not 1 <= stat <= internal(cap):
            raise ContentValidationError(
                f"characters.json: {actor['variant_id']} stars {profile['stars']}.initial_stats[{i}] "
                'must be positive and at or below the configured internal cap')
    for band, table in enumerate(legacy['EVAL_BONUS']):
        for phase, bonuses in enumerate(table[1:], start=1):
            for i, (value, limit) in enumerate(zip(bonuses, (500, 1000, 500), strict=True)):
                if value > limit:
                    raise ContentValidationError(
                        f"rulesets.json: {rules['id']}.eval_bonus[{band}][{phase}][{i}] "
                        f'exceeds the preview limit of {limit}')

    identity = dict(schema='practice-content-identity/v1', content_version=bundle.content_version,
                    preset_id=key, variant_id=preset['variant_id'], character_id=actor['character_id'],
                    selection=('bundled_default' if content is None and key == bundle.default_preset_id
                               else 'custom'),
                    schedule_id=actor['schedule_id'], ruleset_id=preset['ruleset_id'],
                    inheritance_id=preset['inheritance_id'])
    if 'card_effect_behavior' in preset and identity['selection'] == 'custom' and not compatibility:
        identity['card_effect_behavior'] = preset['card_effect_behavior']
    if 'inheritance_effect_behavior' in preset:
        identity['inheritance_effect_behavior'] = preset['inheritance_effect_behavior']
    if 'unified_behavior' in preset:
        identity['unified_behavior'] = preset['unified_behavior']
    retained = {key: legacy[key] for key in ('INITIAL', 'GROWTH', 'CAPS', 'APTITUDES', 'OWN_SKILLS',
                'PLAN_TURNS', 'EVAL_TURNS', 'SPACE', 'EVAL_STATUS', 'EVAL_PT', 'EVAL_BONUS',
                'LEGACIES', 'NON_SKILL_FACTORS', 'BASE_PROB', 'NOTES')}
    retained.update(initial=preset['initial'], character_name=actor['name'], stars=profile['stars'],
                    unique_initial_level=profile['unique_initial_level'], unique_name=legacy['OWN_SKILLS'][0],
                    awakening_level=preset['awakening_level'], awakening_skill_ids=actor['awakening_skill_ids'],
                    character_event_ids=actor['event_ids'], card_instances=instances,
                    character_event_bindings=[bundle.events[i]['binding_id'] for i in actor['event_ids']],
                    rule_event_ids=rules['event_ids'],
                    rule_event_bindings=[bundle.events[i]['binding_id'] for i in rules['event_ids']],
                    race_assumptions=rules['race_assumptions'],
                    character_evolution_rule_ids=actor['evolution_rule_ids'],
                    scenario_evolution_rule_ids=rules['scenario_evolution_rule_ids'])
    if key == USER_PRESET:
        if (actor['character_id'], preset['variant_id']) not in _CHRONO_ACTORS:
            raise ContentValidationError('unbound Taiwan character card')
        retained.update(character_inputs(113301, preset['stars'], actor['awakening_skill_ids']))
        retained['OWN_SKILLS'] = [legacy['OWN_SKILLS'][0]]
    if 'unified_behavior' in preset:
        from practice_room.unified_config import RULES
        retained['unified_rules'] = dict(RULES)
    authored = pin_effect_events(bundle, preset['variant_id'], instances if include_cards else ())
    if authored is not None:
        retained['effect_events'] = authored
        # The old untagged deck cannot prove the owner of an authored event.
        compatibility = False
    frozen = _freeze(retained)
    provisional = RuntimeConfig(_freeze(identity), frozen, goals, compatibility)
    selected_sha256 = provisional.selected_content_digest()
    identity['selected_sha256'] = selected_sha256
    legacy_injections = compatibility and selected_sha256 == _OFFICIAL_DEFAULT_SELECTED_SHA256
    config = RuntimeConfig(_freeze(identity), frozen, goals, legacy_injections, episode_behavior)
    # The final identity adds only the digest itself, which is excluded from the hash.
    object.__setattr__(config, '_computed_selected_sha256', selected_sha256)
    return config
