"""Strict, data-only codec for the supported v3 TinyPolicy weights.

The caller supplies the actual bundled content identity on both operations.
This format stores model parameters only, not RNG, training progress or reports.
"""
import json
import math

from .network import EVENT_FEATURE_SIZE, FEATURE_VERSION
from .observations import (LEGACY_CONTENT_VERSION, STORY_CONTENT_VERSION,
                           require_v3_bundled_identity, require_story_identity)

SCHEMA = 'tiny-policy-weights/v1'
MAX_CHECKPOINT_BYTES = 1024 * 1024
_SHAPES = {'w1': (12, 24), 'b1': (12,), 'w2': (10, 12), 'b2': (10,),
           'choice_weights': (EVENT_FEATURE_SIZE,), 'skill_weights': (6,)}
_FIELDS = {'schema', 'model', 'feature_version', 'content_version',
           'content_identity', 'dimensions', 'weights'}
_DIMENSIONS = {'inputs': 24, 'hidden': 12, 'outputs': 10,
               'event_features': EVENT_FEATURE_SIZE, 'skill_features': 6}


def _identity(value):
    if type(value) is not dict or any(type(k) is not str or type(v) is not str
                                      for k, v in value.items()):
        raise ValueError('content identity must be a string dictionary')
    require_v3_bundled_identity(value)
    return dict(value)


def _number(value):
    if type(value) not in (int, float):
        raise ValueError('weight must be a finite number')
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        raise ValueError('weight must be a finite number') from None
    if not math.isfinite(converted):
        raise ValueError('weight must be a finite number')
    if type(value) is int and converted != value:
        raise ValueError('integer weight cannot be represented exactly')
    return converted


def _array(value, shape):
    if type(value) is not list or len(value) != shape[0]:
        raise ValueError('invalid weight shape')
    if len(shape) == 1:
        return [_number(item) for item in value]
    return [_array(item, shape[1:]) for item in value]


def _pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def _reject_constant(value):
    raise ValueError('non-finite JSON number')


def encode_checkpoint(model, content_identity):
    """Return UTF-8 JSON bytes for an exact supported model and identity."""
    from train_demo import TinyPolicy

    identity = _identity(content_identity)
    if type(model) is not TinyPolicy:
        raise ValueError('unsupported model class')
    expected = {'feature_version', 'inputs', 'hidden', 'outputs', *_SHAPES}
    if set(vars(model)) not in (expected, expected | {'content_version'}):
        raise ValueError('unsupported model state')
    if (type(model.feature_version) is not int or model.feature_version != FEATURE_VERSION
            or model.content_version != LEGACY_CONTENT_VERSION
            or type(model.content_version) is not str):
        raise ValueError('unsupported model version')
    for name in ('inputs', 'hidden', 'outputs'):
        if type(getattr(model, name)) is not int or getattr(model, name) != _DIMENSIONS[name]:
            raise ValueError('invalid model dimensions')
    weights = {name: _array(getattr(model, name), shape) for name, shape in _SHAPES.items()}
    payload = {'schema': SCHEMA, 'model': 'train_demo.TinyPolicy',
               'feature_version': FEATURE_VERSION, 'content_version': LEGACY_CONTENT_VERSION,
               'content_identity': identity, 'dimensions': _DIMENSIONS, 'weights': weights}
    result = json.dumps(payload, ensure_ascii=True, allow_nan=False,
                        separators=(',', ':'), sort_keys=True).encode('utf-8')
    if len(result) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint too large')
    return result


def decode_checkpoint(data, content_identity):
    """Validate bytes and reconstruct a TinyPolicy; never execute serialized code."""
    from train_demo import TinyPolicy

    identity = _identity(content_identity)
    if type(data) is not bytes or len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint must be bounded UTF-8 bytes')
    try:
        payload = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs,
                             parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError('invalid checkpoint JSON') from exc
    if type(payload) is not dict or set(payload) != _FIELDS:
        raise ValueError('invalid checkpoint schema')
    if (payload['schema'] != SCHEMA or type(payload['schema']) is not str
            or payload['model'] != 'train_demo.TinyPolicy' or type(payload['model']) is not str
            or type(payload['feature_version']) is not int or payload['feature_version'] != FEATURE_VERSION
            or type(payload['content_version']) is not str or payload['content_version'] != LEGACY_CONTENT_VERSION):
        raise ValueError('unsupported checkpoint version or model')
    saved_identity = _identity(payload['content_identity'])
    if saved_identity != identity:
        raise ValueError('content identity mismatch')
    dimensions = payload['dimensions']
    if (type(dimensions) is not dict or set(dimensions) != set(_DIMENSIONS)
            or any(type(dimensions[key]) is not int or dimensions[key] != value
                   for key, value in _DIMENSIONS.items())):
        raise ValueError('invalid checkpoint dimensions')
    weights = payload['weights']
    if type(weights) is not dict or set(weights) != set(_SHAPES):
        raise ValueError('invalid checkpoint weights')
    validated = {name: _array(weights[name], shape) for name, shape in _SHAPES.items()}
    model = TinyPolicy(0)
    for name, value in validated.items():
        setattr(model, name, value)
    return model


def encode_story_checkpoint(model, content_identity):
    """Encode only a v4 StoryTinyPolicy bound to the exact story selection."""
    from .legacy import StoryTinyPolicy
    require_story_identity(content_identity)
    if type(content_identity) is not dict or type(model) is not StoryTinyPolicy:
        raise ValueError('unsupported story identity or model class')
    expected = {'feature_version', 'inputs', 'hidden', 'outputs', *_SHAPES}
    if set(vars(model)) != expected or type(model.feature_version) is not int or model.feature_version != 4 or model.content_version != STORY_CONTENT_VERSION:
        raise ValueError('unsupported story model state')
    if any(type(getattr(model, k)) is not int or getattr(model, k) != _DIMENSIONS[k] for k in ('inputs', 'hidden', 'outputs')):
        raise ValueError('invalid model dimensions')
    weights = {name: _array(getattr(model, name), shape) for name, shape in _SHAPES.items()}
    payload = {'schema': SCHEMA, 'model': 'practice_room.policies.legacy.StoryTinyPolicy',
               'feature_version': 4, 'content_version': STORY_CONTENT_VERSION,
               'content_identity': dict(content_identity), 'dimensions': _DIMENSIONS, 'weights': weights}
    result = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    if len(result) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint too large')
    return result


def decode_story_checkpoint(data, content_identity):
    """Strictly decode v4 without executing serialized code."""
    from .legacy import StoryTinyPolicy
    if type(content_identity) is not dict:
        raise ValueError('invalid story identity')
    require_story_identity(content_identity)
    if type(data) is not bytes or len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint must be bounded UTF-8 bytes')
    try:
        payload = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError('invalid checkpoint JSON') from exc
    if type(payload) is not dict or set(payload) != _FIELDS:
        raise ValueError('invalid checkpoint schema')
    if (type(payload['schema']) is not str or payload['schema'] != SCHEMA
            or type(payload['model']) is not str or payload['model'] != 'practice_room.policies.legacy.StoryTinyPolicy'
            or type(payload['feature_version']) is not int or payload['feature_version'] != 4
            or type(payload['content_version']) is not str or payload['content_version'] != STORY_CONTENT_VERSION):
        raise ValueError('unsupported checkpoint version or model')
    if type(payload['content_identity']) is not dict:
        raise ValueError('invalid story identity')
    require_story_identity(payload['content_identity'])
    if payload['content_identity'] != content_identity:
        raise ValueError('content identity mismatch')
    dimensions = payload['dimensions']
    if (type(dimensions) is not dict or set(dimensions) != set(_DIMENSIONS)
            or any(type(dimensions[k]) is not int or dimensions[k] != v for k, v in _DIMENSIONS.items())):
        raise ValueError('invalid checkpoint dimensions')
    weights = payload['weights']
    if type(weights) is not dict or set(weights) != set(_SHAPES):
        raise ValueError('invalid checkpoint weights')
    validated = {name: _array(weights[name], shape) for name, shape in _SHAPES.items()}
    model = StoryTinyPolicy(0)
    for name, value in validated.items():
        setattr(model, name, value)
    return model


from .observations import RULES_CONTENT_VERSION, require_rules_identity

def encode_rules_checkpoint(model, content_identity):
    """Encode only a v5 RulesTinyPolicy bound to the exact rules selection."""
    from .legacy import RulesTinyPolicy
    require_rules_identity(content_identity)
    if type(content_identity) is not dict or type(model) is not RulesTinyPolicy:
        raise ValueError('unsupported rules identity or model class')
    expected = {'feature_version', 'inputs', 'hidden', 'outputs', *_SHAPES}
    if set(vars(model)) != expected or type(model.feature_version) is not int or model.feature_version != 5 or model.content_version != RULES_CONTENT_VERSION:
        raise ValueError('unsupported rules model state')
    if any(type(getattr(model, k)) is not int or getattr(model, k) != _DIMENSIONS[k] for k in ('inputs', 'hidden', 'outputs')):
        raise ValueError('invalid model dimensions')
    weights = {name: _array(getattr(model, name), shape) for name, shape in _SHAPES.items()}
    payload = {'schema': SCHEMA, 'model': 'practice_room.policies.legacy.RulesTinyPolicy',
               'feature_version': 5, 'content_version': RULES_CONTENT_VERSION,
               'content_identity': dict(content_identity), 'dimensions': _DIMENSIONS, 'weights': weights}
    result = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(',', ':'), sort_keys=True).encode('utf-8')
    if len(result) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint too large')
    return result


def decode_rules_checkpoint(data, content_identity):
    """Strictly decode v5 without executing serialized code."""
    from .legacy import RulesTinyPolicy
    if type(content_identity) is not dict:
        raise ValueError('invalid rules identity')
    require_rules_identity(content_identity)
    if type(data) is not bytes or len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint must be bounded UTF-8 bytes')
    try:
        payload = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise ValueError('invalid checkpoint JSON') from exc
    if type(payload) is not dict or set(payload) != _FIELDS:
        raise ValueError('invalid checkpoint schema')
    if (type(payload['schema']) is not str or payload['schema'] != SCHEMA
            or type(payload['model']) is not str or payload['model'] != 'practice_room.policies.legacy.RulesTinyPolicy'
            or type(payload['feature_version']) is not int or payload['feature_version'] != 5
            or type(payload['content_version']) is not str or payload['content_version'] != RULES_CONTENT_VERSION):
        raise ValueError('unsupported checkpoint version or model')
    if type(payload['content_identity']) is not dict:
        raise ValueError('invalid rules identity')
    require_rules_identity(payload['content_identity'])
    if payload['content_identity'] != content_identity:
        raise ValueError('content identity mismatch')
    dimensions = payload['dimensions']
    if (type(dimensions) is not dict or set(dimensions) != set(_DIMENSIONS)
            or any(type(dimensions[k]) is not int or dimensions[k] != v for k, v in _DIMENSIONS.items())):
        raise ValueError('invalid checkpoint dimensions')
    weights = payload['weights']
    if type(weights) is not dict or set(weights) != set(_SHAPES):
        raise ValueError('invalid checkpoint weights')
    validated = {name: _array(weights[name], shape) for name, shape in _SHAPES.items()}
    model = RulesTinyPolicy(0)
    for name, value in validated.items():
        setattr(model, name, value)
    return model
