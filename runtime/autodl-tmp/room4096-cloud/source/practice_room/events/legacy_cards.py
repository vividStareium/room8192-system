"""Pure adapter for the five legacy support-card chains and ordinary events."""

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite

import events
import extra_events
from practice_room.core.runtime import RuntimeConfig
from practice_room.events import CardInstance, user_support_events


# These are indices into the legacy templates, never active deck slots.
_TEMPLATE_INDEX = {
    'kitasan-black-passion': 0,
    'tosen-jordan-in-my-way': 1,
    'narita-brian-arrow': 2,
    'sirius-symboli-first-star': 3,
    'fine-motion-gratitude': 4,
}
TUCKER_CARD_ID = 'tucker-bryne-instinct'
TUCKER_BINDING_ID = 'legacy.card.tucker-bryne-instinct'
TUCKER_GUIDANCE_LEGACY_ID = 28  # In CARD_NORMAL + CHARACTER_EVENTS, not CARD_NORMAL.

# Small, explicit batch of source-base templates, addressed by stable card ID.
# Entries outside this batch have no numeric-semantics claim.
_BASE_EFFECT_SAMPLES = frozenset((
    ('kitasan-black-passion', 'chain', 0),
    ('tosen-jordan-in-my-way', 'chain', 0),
    ('tosen-jordan-in-my-way', 'chain', 2),
    ('narita-brian-arrow', 'chain', 1),
))
_NUMERIC_UNITS = {
    'hp': 'hp_point', 'pt': 'skill_point', 'max_hp': 'hp_cap_point',
    'mood': 'mood_step', 'bond': 'bond_point', 'card_bond': 'bond_point',
    'boost': 'specialty_percentage_point', 'pioneer': 'pioneer_point',
}


@dataclass(frozen=True, slots=True)
class CardEffectAmount:
    field: str
    component: int | None  # stats: speed, stamina, power, guts, wisdom, in that order
    unit: str
    source_value: int
    bonus_field: str | None
    bonus_percent: int | float | None
    resolved_value: int | None  # Unknown bonus is not zero.
    rounding: str


@dataclass(frozen=True, slots=True)
class CardEffectSemantics:
    value_basis: str  # 'base' or 'effective'; never inferred from numeric magnitude
    amounts: tuple[CardEffectAmount, ...]
    fixed_effect: tuple[tuple[str, object], ...]  # hint/condition/unlock, immutable

    @property
    def complete(self) -> bool:
        return all(amount.resolved_value is not None for amount in self.amounts)

    def final_effect(self) -> dict:
        """Return a detached effect for one settlement, or reject unknown values.

        This does not apply effects or claim an occurrence. The existing locked
        queue/history transaction remains responsible for exactly-once payment.
        """
        if not self.complete:
            raise ValueError('card event bonus is unknown; final effect is unavailable')
        result = {key: list(value) if key == 'hint' else value for key, value in self.fixed_effect}
        for amount in self.amounts:
            if amount.field == 'stats':
                result.setdefault('stats', [0] * 5)[amount.component] = amount.resolved_value
            else:
                result[amount.field] = amount.resolved_value
        return result


def parse_card_effect(effect: Mapping, *, value_basis: str, effective_card: Mapping) -> CardEffectSemantics:
    """Parse one collected effect under the scoped offline practice convention.

    Percentages use the pinned card's percentage-point scale (30 is +30%);
    finite nonnegative values are accepted without an imposed upper bound.
    For BASE positive HP use event_heal, positive stats/PT event_effect;
    multiply once using exact decimal arithmetic and floor each component.
    Negative/zero amounts and the other fields are unchanged. EFFECTIVE values
    already include their bonuses and are never multiplied or reverse-derived.
    Missing bonuses stay unknown. This convention is not Taiwan measurement.
    """
    if value_basis not in ('base', 'effective'):
        raise ValueError('card effect value_basis must be base or effective')
    if not isinstance(effective_card, Mapping):
        raise ValueError('effective_card must be a pinned effective snapshot')
    percentages = {}
    for key in ('event_heal', 'event_effect'):
        value = effective_card.get(key)
        if value is not None and (type(value) not in (int, float) or value < 0
                                  or type(value) is float and not isfinite(value)):
            raise ValueError(f'{key} must be a finite nonnegative percentage or unknown')
        percentages[key] = value
    allowed = _NUMERIC_UNITS.keys() | {'stats', 'hint', 'condition', 'unlock'}
    if not isinstance(effect, Mapping) or not effect or effect.keys() - allowed:
        raise ValueError('unsupported or empty card effect in this semantics batch')
    amounts, fixed = [], []

    def amount(key, value, component=None):
        if type(value) is not int:
            raise ValueError(f'{key} must use integer event points')
        unit = 'stat_gain_before_add_stats' if key == 'stats' else _NUMERIC_UNITS[key]
        bonus = ('event_heal' if key == 'hp' else 'event_effect') if key in ('hp', 'stats', 'pt') and value > 0 else None
        percent = percentages[bonus] if bonus is not None else None
        if value_basis == 'effective':
            resolved, rounding = value, 'already_effective_no_rescale'
        elif bonus is None:
            resolved, rounding = value, 'identity_not_bonus_target'
        elif percent is None:
            resolved, rounding = None, 'unknown_bonus'
        else:
            scaled = value * (1 + Fraction(str(percent)) / 100)
            resolved, rounding = scaled.numerator // scaled.denominator, 'floor_each_positive_component'
        amounts.append(CardEffectAmount(key, component, unit, value, bonus, percent, resolved, rounding))

    for key, value in effect.items():
        if key == 'stats':
            if not isinstance(value, (tuple, list)) or len(value) != 5:
                raise ValueError('stats must contain five integer event gains')
            for index, entry in enumerate(value):
                amount(key, entry, index)
        elif key in _NUMERIC_UNITS:
            amount(key, value)
        elif key == 'hint':
            if (not isinstance(value, (tuple, list)) or len(value) != 2
                    or type(value[0]) is not str or not value[0]
                    or type(value[1]) is not int or value[1] < 1):
                raise ValueError('hint must contain a skill name and a positive integer level')
            fixed.append((key, tuple(value)))
        else:
            if (key == 'condition' and (type(value) is not str or not value)
                    or key == 'unlock' and type(value) is not bool):
                raise ValueError(f'invalid unscaled card effect field {key}')
            fixed.append((key, value))
    return CardEffectSemantics(value_basis, tuple(amounts), tuple(fixed))


def explain_card_effects(template, semantics, *, card_id, instance_id, level):
    """Detached source explanation only; no settlement, cap prediction or RNG."""
    result = dict(schema='card-effect-explanation/v1', status='unknown' if semantics is None else 'known',
                  card_id=card_id, instance_id=instance_id, level=level, source=template['source'],
                  actual_delta='journal_before_after_only', samples=[])
    if semantics is None:
        return result
    tagged = deepcopy(template)
    for i, choice in enumerate(tagged['choices']):
        choice['_explanation_raw_index'] = i
    classified = events.classify_event(tagged)
    for choice_index, choice in enumerate(classified['choices']):
        for outcome_index, outcome in enumerate(choice.get('outcomes', [choice])):
            raw_index = outcome['_explanation_raw_index']
            semantic = semantics[raw_index]
            result['samples'].append(dict(raw_index=raw_index, choice_index=choice_index,
                outcome_index=outcome_index if 'outcomes' in choice else None,
                label=outcome['label'], value_basis=semantic.value_basis,
                amounts=[asdict(amount) for amount in semantic.amounts],
                candidate_effect=semantic.final_effect() if semantic.complete else None))
    return result


@dataclass(frozen=True, slots=True)
class LegacyCardCandidate:
    selection_sha256: str
    card_id: str
    instance_id: str
    event_id: str
    binding_id: str
    template_index: int
    kind: str  # 'chain' or 'normal'
    ordinal: int  # zero-based chain stage or legacy global normal event ID

    @property
    def occurrence_key(self) -> str:
        return (f'legacy-card.v1:{self.card_id}:{self.instance_id}:{self.event_id}:'
                f'{self.kind}:{self.ordinal}')


@dataclass(frozen=True, slots=True)
class ResolvedLegacyCardEvent:
    candidate: LegacyCardCandidate
    card_slot: int
    # Detached legacy templates, not queue entries. Both retain template card_index.
    raw_template: dict
    classified_template: dict
    # Raw-choice order, before stochastic classification; None means uncovered.
    effect_semantics: tuple[CardEffectSemantics, ...] | None = None


def _keys(values, name):
    if (not isinstance(values, Collection) or isinstance(values, (str, bytes, Mapping))
            or any(type(key) is not str for key in values)):
        raise ValueError(f'{name} must be known legacy card occurrence keys')
    keys = frozenset(values)
    if len(keys) != len(values):
        raise ValueError(f'{name} contains duplicate occurrence keys')
    return keys


def _eligible(config, card_instances, settled_keys, pending_keys, ended_keys):
    if not isinstance(config, RuntimeConfig):
        raise ValueError('legacy card events require the pinned episode runtime')
    if not isinstance(card_instances, Sequence) or isinstance(card_instances, (str, bytes)):
        raise ValueError('card_instances must be the verified active deck in current slot order')
    selected = {row['instance_id']: row for row in config.values['card_instances']}
    slots = {}
    for slot, card in enumerate(card_instances):
        if (type(card) is not CardInstance or type(card.instance_id) is not str
                or type(card.card_id) is not str):
            raise ValueError(f'card_instances[{slot}] requires explicit card and instance IDs')
        row = selected.get(card.instance_id)
        if row is None or row['card_id'] != card.card_id:
            raise ValueError(f'card_instances[{slot}] does not match the pinned card instance')
        if card.instance_id in slots:
            raise ValueError(f'duplicate active card instance {card.instance_id!r}')
        slots[card.instance_id] = slot

    settled = _keys(settled_keys, 'settled_occurrence_keys')
    pending = _keys(pending_keys, 'pending_occurrence_keys')
    if settled & pending:
        raise ValueError('legacy card occurrence cannot be both pending and settled')
    known, eligible = {}, []
    for instance_id, row in selected.items():
        card_id = row['card_id']
        template_index = _TEMPLATE_INDEX.get(card_id)
        pack = row.get('support_event_pack')
        if pack is not None:
            if pack['card_id'] != card_id:
                raise ValueError('支援卡事件包与实例不符。')
            template_index = -1  # Pack ordinals are local; no legacy template index.
            binding_id = 'user.card.' + card_id
        elif template_index is not None:
            binding_id = 'legacy.card.' + card_id
        else:
            continue
        references = [event_id for event_id, binding in zip(row['event_ids'], row['event_bindings'], strict=True)
                      if binding == binding_id]
        if not references:
            continue
        if len(references) != 1:
            raise ValueError(f'ambiguous legacy card binding for {card_id!r}')
        event_id, = references

        def candidate(kind, ordinal):
            item = LegacyCardCandidate(config.identity['selected_sha256'], card_id, instance_id,
                                       event_id, binding_id, template_index, kind, ordinal)
            known[item.occurrence_key] = item
            return item

        if pack is None:
            chain = [candidate('chain', stage) for stage in range(len(events.CARD_CHAINS[template_index][2]))]
            ordinary = [candidate('normal', i) for i, item in enumerate(extra_events.CARD_NORMAL)
                        if item['card_index'] == template_index]
        else:
            chain = [candidate('pack_chain', i) for i in range(len(pack['chain']))]
            ordinary = [candidate('pack_random', i) for i in range(len(pack['random']))]
        # A stage can follow only a contiguous prefix of confirmed settlements.
        next_index = sum(item.occurrence_key in settled for item in chain)
        if any(item.occurrence_key not in settled for item in chain[:next_index]):
            raise ValueError(f'legacy card chain history is not a settled prefix for {instance_id!r}')
        if any(item.occurrence_key in pending for item in chain[next_index + 1:]):
            raise ValueError(f'legacy card chain has an out-of-order pending stage for {instance_id!r}')
        if instance_id in slots:
            stopped = [i for i, item in enumerate(chain) if item.occurrence_key in ended_keys]
            if stopped and stopped != [next_index - 1]:
                raise ValueError('支援卡中止后的连续进度不一致。')
            if not stopped:
                eligible.extend(chain[next_index:next_index + 1])
            eligible.extend(item for item in ordinary if item.occurrence_key not in settled)

    if (settled | pending) - known.keys():
        raise ValueError('legacy card history contains an unknown occurrence key')
    if any(known[key].instance_id not in slots for key in pending):
        raise ValueError('legacy card pending occurrence has no active instance')
    # The legacy pool lists chains by template index, then ordinary events in
    # global catalogue order. Reordering slots alone does not change this order.
    eligible.sort(key=lambda item: (0, item.template_index) if item.kind == 'chain' else (1, item.ordinal))
    return slots, eligible, pending


def select_legacy_card_events(
    config: RuntimeConfig, *, card_instances: Sequence[CardInstance],
    settled_occurrence_keys: Collection[str], pending_occurrence_keys: Collection[str],
    ended_occurrence_keys: Collection[str] = (),
) -> tuple[LegacyCardCandidate, ...]:
    """Build unqueued candidates from verified slots and confirmed per-episode history."""
    _, eligible, pending = _eligible(config, card_instances, settled_occurrence_keys, pending_occurrence_keys, ended_occurrence_keys)
    return tuple(item for item in eligible if item.occurrence_key not in pending)


def resolve_legacy_card_event(
    config: RuntimeConfig, candidate: LegacyCardCandidate, *, card_instances: Sequence[CardInstance],
    settled_occurrence_keys: Collection[str], pending_occurrence_keys: Collection[str],
    from_pending: bool = False, ended_occurrence_keys: Collection[str] = (),
) -> ResolvedLegacyCardEvent:
    """Revalidate a candidate and resolve today's slot; no queue, RNG or history writes.

    Use from_pending only for the actual locked queue head before settlement.
    A new candidate must be unqueued; a pending one must still be unspent.
    """
    if (type(candidate) is not LegacyCardCandidate or type(from_pending) is not bool
            or type(candidate.template_index) is not int or type(candidate.ordinal) is not int):
        raise ValueError('invalid legacy card candidate or resolution mode')
    slots, eligible, pending = _eligible(config, card_instances, settled_occurrence_keys, pending_occurrence_keys, ended_occurrence_keys)
    item = next((item for item in eligible if item == candidate), None)
    if item is None or (item.occurrence_key in pending) != from_pending:
        raise ValueError('legacy card candidate is stale, unbound, or has the wrong pending status')

    template = _raw_template(item, config)
    classified = events.classify_event(template)
    semantics = None
    if (item.card_id, item.kind, item.ordinal) in _BASE_EFFECT_SAMPLES:
        row = next(row for row in config.values['card_instances'] if row['instance_id'] == item.instance_id)
        semantics = tuple(parse_card_effect(choice['effect'], value_basis='base', effective_card=row['effective'])
                          for choice in template['choices'])
    return ResolvedLegacyCardEvent(item, slots[item.instance_id], template, classified, semantics)


def _raw_template(candidate, config=None):
    """For candidates issued by this module; public resolution revalidates first."""
    if candidate.kind in ('pack_chain', 'pack_random'):
        row = next(row for row in config.values['card_instances'] if row['instance_id'] == candidate.instance_id)
        return user_support_events.template(row['support_event_pack'], candidate.kind, candidate.ordinal)
    if candidate.kind == 'chain':
        return events.card_event(candidate.template_index, candidate.ordinal)
    template = deepcopy(extra_events.CARD_NORMAL[candidate.ordinal])
    template['random_event_id'] = candidate.ordinal  # Exact legacy comparison only.
    return template
