"""Content event eligibility and queue projection, with no RNG dependency."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
import re
from types import MappingProxyType
from typing import TYPE_CHECKING

from .handlers import evaluate_effect_handler

if TYPE_CHECKING:
    from practice_room.content import ContentBundle


EFFECT_BINDING_ID = 'effect.v1'
EFFECT_PHASES = ('pre_action', 'post_action')
EFFECT_MAX_TURN = 78
EFFECT_CONDITION_LIMITS = MappingProxyType({
    'turn': (1, EFFECT_MAX_TURN), 'hp': (0, 120), 'mood': (1, 5),
    'skill_pt': (0, None), 'owner_bond': (0, 100),
})
# The old engine recognizes these substrings in titles and settlement logs.
LEGACY_FAN_LETTER_TERMS = ('ファンレター', '粉丝来信', '粉絲來信')
_INSTANCE_ID = re.compile(r'[a-z0-9]+(?:[._-][a-z0-9]+)*')


@dataclass(frozen=True, slots=True)
class CardInstance:
    instance_id: str
    card_id: str


def _check_fact(name, value):
    minimum, maximum = EFFECT_CONDITION_LIMITS[name]
    if value is not None and (type(value) is not int or value < minimum
                              or (maximum is not None and value > maximum)):
        raise ValueError(f'Invalid {name} trigger fact: {value!r}')


@dataclass(frozen=True, slots=True)
class TriggerFacts:
    """Known pre-queue facts. A missing value is unknown, never zero."""
    hp: int | None = None
    mood: int | None = None
    skill_pt: int | None = None
    card_bonds: Mapping[str, int | None] = field(default_factory=dict)

    def __post_init__(self):
        for name in ('hp', 'mood', 'skill_pt'):
            _check_fact(name, getattr(self, name))
        if not isinstance(self.card_bonds, Mapping):
            raise ValueError('card_bonds must be a mapping by active instance_id')
        bonds = dict(self.card_bonds)
        for key, value in bonds.items():
            if type(key) is not str or not _INSTANCE_ID.fullmatch(key):
                raise ValueError('card_bonds must be keyed by stable instance_id')
            _check_fact('owner_bond', value)
        object.__setattr__(self, 'card_bonds', MappingProxyType(bonds))


@dataclass(frozen=True, slots=True)
class TriggerProbability:
    value: int | float | None
    source_ids: tuple[str, ...]
    practice_assumption: str


@dataclass(frozen=True, slots=True)
class EffectCandidate:
    content_version: str
    event_id: str
    owner_kind: str
    owner_id: str
    instance_id: str | None
    turn: int
    phase: str
    condition_values: tuple[tuple[str, int], ...] = ()
    probability: TriggerProbability | None = None
    episode_id: str | None = None

    @property
    def occurrence_key(self) -> str:
        """Once per episode and owner instance; never keyed by slot or title."""
        return f'{EFFECT_BINDING_ID}:{self.owner_kind}:{self.event_id}:{self.instance_id or self.owner_id}'

    @property
    def attempt_key(self) -> str:
        """At most one committed attempt per episode, owner, turn and phase."""
        return f'{self.occurrence_key}:attempt:{self.turn}:{self.phase}'


@dataclass(frozen=True, slots=True)
class _Owner:
    kind: str
    owner_id: str
    instance_id: str | None
    slot: int | None
    event_ids: tuple[str, ...]


def _active_owners(bundle, variant_id, card_instances):
    if type(variant_id) is not str or variant_id not in bundle.characters:
        raise ValueError(f'Unknown active variant_id: {variant_id!r}')
    if not isinstance(card_instances, Sequence) or isinstance(card_instances, (str, bytes)):
        raise ValueError('card_instances must be the active deck in slot order')
    owners = [_Owner('character', variant_id, None, None, bundle.characters[variant_id]['event_ids'])]
    seen = set()
    for slot, instance in enumerate(card_instances):
        if (not isinstance(instance, CardInstance) or type(instance.instance_id) is not str
                or not _INSTANCE_ID.fullmatch(instance.instance_id)):
            raise ValueError(f'card_instances[{slot}] must have a stable instance_id')
        if instance.instance_id in seen:
            raise ValueError(f'Duplicate active instance_id: {instance.instance_id!r}')
        seen.add(instance.instance_id)
        if type(instance.card_id) is not str or instance.card_id not in bundle.cards:
            raise ValueError(f'Unknown active card_id: {instance.card_id!r}')
        owners.append(_Owner('card', instance.card_id, instance.instance_id, slot,
                             bundle.cards[instance.card_id]['event_ids']))
    return owners


def _validate_point(turn, phase):
    if turn is not None and (type(turn) is not int or not 1 <= turn <= EFFECT_MAX_TURN):
        raise ValueError(f'turn must be an integer in 1..{EFFECT_MAX_TURN}, or None')
    if phase is not None and (type(phase) is not str or phase not in EFFECT_PHASES):
        raise ValueError(f'phase must be one of {EFFECT_PHASES}, or None')


def _validate_episode_id(episode_id):
    if episode_id is not None and (type(episode_id) is not str or not episode_id.strip()):
        raise ValueError('episode_id must be a nonempty local episode identity, or None')


def _probability(trigger):
    spec = trigger.get('probability')
    if spec is None:
        return None
    return TriggerProbability(spec['value'], tuple(spec['source_ids']), spec['practice_assumption'])


def _observed_values(trigger, turn, facts, instance_id):
    def read(name):
        if name == 'turn':
            return turn
        if facts is None:
            return None
        if name == 'owner_bond':
            return facts.card_bonds.get(instance_id)
        return getattr(facts, name)

    return tuple((name, read(name)) for name in trigger.get('conditions', ()))


def _match_snapshot(trigger, turn, phase, values):
    if ((turn is not None and 'turn' in trigger and turn != trigger['turn'])
            or (phase is not None and phase != trigger['phase'])):
        return False
    conditions = trigger.get('conditions', {})
    unknown = turn is None or phase is None
    for name, value in values:
        _check_fact(name, value)
        bounds = conditions[name]
        if value is None:
            unknown = True
        elif (('min' in bounds and value < bounds['min'])
              or ('max' in bounds and value > bounds['max'])):
            return False
    rate = trigger.get('probability')
    return None if unknown or (rate is not None and rate['value'] is None) else True


def match_effect_trigger(
    trigger: Mapping, *, turn: int | None, phase: str | None,
    facts: TriggerFacts | None = None, instance_id: str | None = None,
) -> bool | None:
    """Match a validated trigger without drawing. False beats unknown."""
    _validate_point(turn, phase)
    if facts is not None and not isinstance(facts, TriggerFacts):
        raise ValueError('facts must be TriggerFacts or None')
    return _match_snapshot(trigger, turn, phase, _observed_values(trigger, turn, facts, instance_id))


def select_effect_events(
    bundle: 'ContentBundle', *, variant_id: str, card_instances: Sequence[CardInstance],
    turn: int | None, phase: str | None, blocked_occurrence_keys: Collection[str | int],
    facts: TriggerFacts | None = None, episode_id: str | None = None,
) -> tuple[EffectCandidate, ...]:
    """Filter active references only; character first, then deck and reference order.

    Pass the union of pending/settled occurrence keys and committed attempt
    keys for this episode. A known zero probability remains visible to the
    bridge; an unknown probability or condition never qualifies.
    """
    _validate_point(turn, phase)
    _validate_episode_id(episode_id)
    if facts is not None and not isinstance(facts, TriggerFacts):
        raise ValueError('facts must be TriggerFacts or None')
    if (not isinstance(blocked_occurrence_keys, Collection)
            or isinstance(blocked_occurrence_keys, (str, bytes))
            or any(type(key) not in (str, int) for key in blocked_occurrence_keys)):
        raise ValueError('blocked_occurrence_keys must be the known pending and seen keys plus attempts')
    result = []
    for owner in _active_owners(bundle, variant_id, card_instances):
        for event_id in owner.event_ids:
            row = bundle.events[event_id]
            if row['binding_id'] != EFFECT_BINDING_ID:
                continue
            if (row['owner_kind'], row['owner_id']) != (owner.kind, owner.owner_id):
                raise ValueError(f'Event {event_id!r} does not belong to the active owner')
            trigger = row['trigger']
            values = _observed_values(trigger, turn, facts, owner.instance_id)
            if _match_snapshot(trigger, turn, phase, values) is not True:
                continue
            candidate = EffectCandidate(bundle.content_version, event_id, owner.kind, owner.owner_id,
                                        owner.instance_id, turn, phase, values, _probability(trigger),
                                        episode_id)
            if (candidate.occurrence_key not in blocked_occurrence_keys
                    and candidate.attempt_key not in blocked_occurrence_keys):
                result.append(candidate)
    return tuple(result)


def materialize_effect_event(
    bundle: 'ContentBundle', candidate: EffectCandidate, *, variant_id: str,
    card_instances: Sequence[CardInstance], turn: int | None, phase: str | None,
    episode_id: str | None = None, draw: float | None = None,
) -> dict:
    """Return a fresh legacy queue item, resolving the instance against current slots.

    The caller owns the attempt and RNG transaction. Materialization uses the
    captured condition values, never the later state of an already queued
    event. Use the same pinned bundle and episode identity as selection.
    """
    _validate_point(turn, phase)
    _validate_episode_id(episode_id)
    if not isinstance(candidate, EffectCandidate) or candidate.content_version != bundle.content_version:
        raise ValueError('Effect candidate does not belong to this content version')
    if candidate.episode_id != episode_id:
        raise ValueError('Effect candidate does not belong to this episode')
    row = bundle.events.get(candidate.event_id)
    if row is None or row['binding_id'] != EFFECT_BINDING_ID:
        raise ValueError(f'Unknown effect event: {candidate.event_id!r}')
    trigger = row['trigger']
    conditions = trigger.get('conditions', {})
    values = candidate.condition_values
    if ((candidate.turn, candidate.phase) != (turn, phase)
            or tuple(name for name, _ in values) != tuple(conditions)
            or ('turn' in conditions and dict(values)['turn'] != turn)
            or _match_snapshot(trigger, turn, phase, values) is not True):
        raise ValueError('Effect candidate trigger is stale or unknown')
    owner = next((o for o in _active_owners(bundle, variant_id, card_instances)
                  if (o.kind, o.owner_id, o.instance_id) ==
                     (candidate.owner_kind, candidate.owner_id, candidate.instance_id)), None)
    if (owner is None or candidate.event_id not in owner.event_ids
            or (row['owner_kind'], row['owner_id']) != (owner.kind, owner.owner_id)):
        raise ValueError('Effect candidate has no matching active owner or card instance')

    probability = _probability(trigger)
    if candidate.probability != probability:
        raise ValueError('Effect candidate probability does not match the pinned definition')
    rate = 1 if probability is None else probability.value
    if rate == 0:
        raise ValueError('Zero probability cannot enqueue an effect event')
    if rate == 1:
        if draw is not None:
            raise ValueError('A deterministic trigger must not consume a draw')
    elif (type(draw) not in (int, float) or (type(draw) is float and not isfinite(draw))
          or not 0 <= draw < rate):
        raise ValueError('Effect event requires a successful explicit trigger draw')

    choices = []
    for choice in row['choices']:
        authored_effect = dict(choice['effect'])
        if 'handler' in authored_effect:
            effect = evaluate_effect_handler(
                authored_effect['handler'], values, owner_kind=owner.kind)
        else:
            effect = authored_effect
            if 'stats' in effect:
                effect['stats'] = list(effect['stats'])
            if 'hint' in effect:
                hint = effect['hint']
                effect['hint'] = [bundle.skills[hint['skill_id']]['legacy_name'], hint['level']]
        choices.append(dict(label=choice['label'], effect=effect))
    item = dict(
        # Prefix the presentation title to avoid the legacy exact-title handlers.
        title='【资料事件】' + row['title'], kind='content_effect_v1', category='资料事件',
        choices=choices, _classified=True, classification='player_choice', automatic=False,
        source=' | '.join(bundle.sources[key]['reference'] for key in row['source_ids']),
        source_ids=list(row['source_ids']), note=row.get('note', ''),
        event_id=candidate.event_id, event_content_version=candidate.content_version,
        event_owner_kind=owner.kind, event_owner_id=owner.owner_id,
        event_instance_id=owner.instance_id, occurrence_turn=candidate.turn,
        event_phase=candidate.phase, event_choice_ids=[choice['id'] for choice in row['choices']],
        event_trigger=dict(
            episode_id=episode_id, turn=candidate.turn, phase=candidate.phase,
            attempt_key=candidate.attempt_key, draw=draw,
            conditions={name: dict(conditions[name], observed=value) for name, value in values},
            probability=None if probability is None else dict(
                value=rate, source_ids=list(probability.source_ids),
                practice_assumption=probability.practice_assumption,
            ),
        ),
        # This legacy field is the settlement deduplication key. No draw is involved.
        random_event_id=candidate.occurrence_key,
    )
    if owner.slot is not None:
        item['card_index'] = owner.slot
    return item
