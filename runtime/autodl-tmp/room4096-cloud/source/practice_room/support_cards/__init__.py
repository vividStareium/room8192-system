"""Project selected support-card instances into the legacy practice engine."""
from collections.abc import Mapping

from practice_room import adapters
from practice_room.content import ContentValidationError


_INSTANCE_KEYS = ('card_id', 'instance_id', 'level')


def validate_preview_card(instance, card):
    """Check the selected row even if opening positions will omit the card."""
    where = f"cards.json: {instance['card_id']} Lv{instance['level']}"
    effect = adapters.card_effect(card)

    def number(value, low, high, field, wire, *, integer=False):
        types = (int,) if integer else (int, float)
        if type(value) not in types or not low <= value <= high:
            kind = 'integer' if integer else 'finite number'
            raise ContentValidationError(
                f'{where}.effects.{field} ({wire}): {kind} in [{low}, {high}] required')

    # Shared limits in local preview.py _validate and island_preview.py _effect.
    # Percent values use the existing percentage-point scale; no conversion.
    for field, wire in (('friendship', 'youQing'), ('motivation', 'ganJing'),
                        ('training', 'xunLian')):
        number(effect[wire], 0, 1000, field, wire)
    for field, wire in (('fail_drop', 'failRateDrop'), ('cost_drop', 'vitalCostDrop')):
        number(effect[wire], 0, 100, field, wire)
    number(effect['vitalBonus'], 0, 200, 'wisdom_heal', 'vitalBonus', integer=True)
    if type(effect['bonus']) is not list or len(effect['bonus']) != 6:
        raise ContentValidationError(f'{where}.effects.bonus (bonus): list of six entries required')
    for i, value in enumerate(effect['bonus']):
        number(value, -100, 100, f'bonus[{i}]', 'bonus')
    number(card['bond'], 0, 100, 'bond', 'member friendship', integer=True)
    if type(card['type']) is not int or not 0 <= card['type'] <= 5:
        raise ContentValidationError(f'{where}.type (card_type/cardType): integer in [0, 5] required')
    for field in ('race', 'fans'):
        if type(card[field]) is not int or card[field] < 0:
            raise ContentValidationError(f'{where}.effects.{field}: nonnegative integer percentage points required')


def _matches_effective(value, expected):
    expected_type = type(expected)
    if expected_type in (int, float, str, bool, type(None)):
        return type(value) is expected_type and value == expected
    if isinstance(expected, Mapping):
        return (type(value) is dict and value.keys() == expected.keys()
                and all(_matches_effective(value[key], field) for key, field in expected.items()))
    if expected_type is tuple:
        return (type(value) is list and len(value) == len(expected)
                and all(_matches_effective(v, e) for v, e in zip(value, expected)))
    return type(value) is expected_type and value == expected


def _binding_error(slot, instance, message):
    return f"card instance binding: slot {slot} expects {instance['instance_id']}; {message}"


def require_instances(instances, cards):
    """Require each live explicit row to match the selected slot and profile."""
    if type(cards) is not list or len(cards) != len(instances):
        raise ValueError(f'card instance binding: slot count does not match the {len(instances)} selected instances')
    for slot, (instance, card) in enumerate(zip(instances, cards)):
        if type(card) is not dict:
            raise ValueError(_binding_error(slot, instance, 'card record is not an object'))
        for key in _INSTANCE_KEYS:
            expected = instance[key]
            if type(card.get(key)) is not type(expected) or card[key] != expected:
                raise ValueError(_binding_error(slot, instance, f'{key} must be {expected!r}'))
        effective = instance['effective']
        if card.keys() != effective.keys() | {'card_id', 'instance_id'}:
            raise ValueError(_binding_error(slot, instance, 'effective profile fields do not match'))
        for key, value in effective.items():
            if not _matches_effective(card[key], value):
                raise ValueError(_binding_error(slot, instance, f'effective profile field {key} does not match'))


def _face(row):
    return tuple(row.get(key) for key in ('name', 'title', 'type', 'rarity'))


def legacy_hint_pools(instances, cards):
    """Retain the implicit-default test and legacy row compatibility path."""
    return [list(instances[i]['hints']) if i < len(instances) and
            _face(card) == _face(instances[i]['effective']) else []
            for i, card in enumerate(cards)]
