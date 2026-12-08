"""Trusted, deterministic processors for explicitly allowlisted event effects.

JSON selects a registered identifier and validated parameters; it never names
Python modules or callables. Processors receive only immutable captured facts
and immutable parameters, and return a bounded legacy numeric effect mapping.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import re
from types import MappingProxyType


_HANDLER_ID = re.compile(r'[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*')
_FACT_LIMITS = {
    'turn': (1, 78), 'hp': (0, 120), 'mood': (1, 5),
    'skill_pt': (0, None), 'owner_bond': (0, 100),
}
_OUTPUT_LIMITS = {'hp': (-120, 120), 'pt': (0, 500), 'mood': (-4, 4),
                  'card_bond': (-100, 100)}


@dataclass(frozen=True, slots=True)
class EffectHandlerSpec:
    version: int
    required_facts: tuple[str, ...]
    parameters: Mapping[str, tuple[int, int]]
    process: Callable[[Mapping[str, int], Mapping[str, int]], Mapping]


def make_handler_registry(entries: Iterable[tuple[str, EffectHandlerSpec]]) -> Mapping:
    """Build a frozen allowlist and reject malformed or colliding registrations."""
    result = {}
    for handler_id, spec in entries:
        if type(handler_id) is not str or not _HANDLER_ID.fullmatch(handler_id):
            raise ValueError(f'Invalid effect handler ID: {handler_id!r}')
        if handler_id in result:
            raise ValueError(f'Duplicate effect handler ID: {handler_id!r}')
        if (not isinstance(spec, EffectHandlerSpec) or type(spec.version) is not int
                or spec.version < 1 or not callable(spec.process)):
            raise ValueError(f'Invalid effect handler registration: {handler_id!r}')
        if (type(spec.required_facts) is not tuple or not spec.required_facts
                or len(set(spec.required_facts)) != len(spec.required_facts)
                or any(name not in _FACT_LIMITS for name in spec.required_facts)):
            raise ValueError(f'Invalid effect handler facts: {handler_id!r}')
        if not isinstance(spec.parameters, Mapping):
            raise ValueError(f'Invalid effect handler parameter schema: {handler_id!r}')
        parameters = {}
        for name, bounds in spec.parameters.items():
            if (type(name) is not str or not _HANDLER_ID.fullmatch(name)
                    or type(bounds) is not tuple or len(bounds) != 2
                    or any(type(value) is not int for value in bounds)
                    or bounds[0] > bounds[1]):
                raise ValueError(f'Invalid effect handler parameter: {handler_id}.{name}')
            parameters[name] = tuple(bounds)
        result[handler_id] = EffectHandlerSpec(
            spec.version, tuple(spec.required_facts), MappingProxyType(parameters), spec.process)
    return MappingProxyType(result)


# Production additions belong here as reviewed Python registrations. Tests may
# substitute a temporary immutable registry but content cannot extend it.
EFFECT_HANDLERS = make_handler_registry(())


def _resolve(handler, *, owner_kind: str, condition_names) -> tuple[EffectHandlerSpec, Mapping]:
    if owner_kind not in ('character', 'card'):
        raise ValueError('Invalid effect handler owner kind')
    if not isinstance(handler, Mapping) or set(handler) != {'id', 'version', 'params'}:
        raise ValueError('Effect handler must contain exactly id, version, and params')
    handler_id, version, params = handler['id'], handler['version'], handler['params']
    if type(handler_id) is not str or not _HANDLER_ID.fullmatch(handler_id):
        raise ValueError('Invalid effect handler ID')
    if type(version) is not int or version < 1:
        raise ValueError('Invalid effect handler version')
    spec = EFFECT_HANDLERS.get(handler_id)
    if spec is None:
        raise ValueError(f'Unknown effect handler: {handler_id!r}')
    if version != spec.version:
        raise ValueError(f'Unsupported effect handler version: {handler_id!r} v{version}')
    if not isinstance(params, Mapping) or set(params) != set(spec.parameters):
        raise ValueError(f'Invalid parameters for effect handler: {handler_id!r}')
    normalized = {}
    for name, bounds in spec.parameters.items():
        value = params[name]
        if type(value) is not int or not bounds[0] <= value <= bounds[1]:
            raise ValueError(f'Invalid parameter {name!r} for effect handler: {handler_id!r}')
        normalized[name] = value
    if any(name not in condition_names for name in spec.required_facts):
        raise ValueError(f'Effect handler facts must be captured by trigger conditions: {handler_id!r}')
    if 'owner_bond' in spec.required_facts and owner_kind != 'card':
        raise ValueError('Only card handlers may read owner_bond')
    return spec, MappingProxyType(normalized)


def validate_handler_definition(handler, *, owner_kind: str, condition_names):
    """Validate a JSON handler declaration without executing its processor."""
    _resolve(handler, owner_kind=owner_kind, condition_names=condition_names)


def _validated_output(value, *, owner_kind: str) -> dict:
    if not isinstance(value, Mapping) or not value:
        raise ValueError('Effect handler must return a nonempty effect mapping')
    result = dict(value)
    if result.keys() - {'hp', 'stats', 'pt', 'mood', 'card_bond'}:
        raise ValueError('Effect handler returned an unsupported effect')
    for key, bounds in _OUTPUT_LIMITS.items():
        if key in result:
            number = result[key]
            if type(number) is not int or not bounds[0] <= number <= bounds[1]:
                raise ValueError(f'Effect handler returned an invalid {key} value')
    if 'stats' in result:
        stats = result['stats']
        if (not isinstance(stats, (list, tuple)) or len(stats) != 5
                or any(type(number) is not int or not -100 <= number <= 100 for number in stats)):
            raise ValueError('Effect handler returned invalid stats; expected five bounded integers')
        result['stats'] = list(stats)
    if 'card_bond' in result and owner_kind != 'card':
        raise ValueError('Only a card handler may change its owner bond')
    return result


def evaluate_effect_handler(handler, condition_values, *, owner_kind: str) -> dict:
    """Recompute an effect from the candidate's captured facts, never live Game/RNG."""
    if not isinstance(condition_values, (tuple, list)):
        raise ValueError('Effect handler facts must be captured condition values')
    facts = {}
    for pair in condition_values:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or type(pair[0]) is not str or pair[0] not in _FACT_LIMITS
                or pair[0] in facts):
            raise ValueError('Invalid captured effect handler facts')
        name, value = pair
        minimum, maximum = _FACT_LIMITS[name]
        if (type(value) is not int or value < minimum
                or (maximum is not None and value > maximum)):
            raise ValueError(f'Missing or invalid captured effect handler fact: {name}')
        facts[name] = value
    spec, params = _resolve(handler, owner_kind=owner_kind, condition_names=facts)
    read_only_facts = MappingProxyType({name: facts[name] for name in spec.required_facts})
    try:
        value = spec.process(read_only_facts, params)
    except Exception as exc:
        raise ValueError('Effect handler failed') from exc
    return _validated_output(value, owner_kind=owner_kind)
