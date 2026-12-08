"""Bounded JSON-only V6 codec; exact domain, class, version and shapes."""
import json
from practice_room.unified_config import CONTENT_VERSION, require_identity
from .checkpoint import (_array, _pairs, _reject_constant, MAX_CHECKPOINT_BYTES, _FIELDS)
from .network import EVENT_FEATURE_SIZE
from .unified import UnifiedTinyPolicy, INPUTS, OUTPUTS

SCHEMA = 'unified-tiny-policy-weights/v1'
MODEL = 'practice_room.policies.unified.UnifiedTinyPolicy'
DIMENSIONS = {'inputs': INPUTS, 'hidden': 12, 'outputs': OUTPUTS,
              'event_features': EVENT_FEATURE_SIZE, 'skill_features': 6}
SHAPES = {'w1': (12, INPUTS), 'b1': (12,), 'w2': (OUTPUTS, 12), 'b2': (OUTPUTS,),
          'choice_weights': (EVENT_FEATURE_SIZE,), 'skill_weights': (6,)}


def encode(model, identity):
    require_identity(identity)
    if type(identity) is not dict or type(model) is not UnifiedTinyPolicy:
        raise ValueError('unsupported unified identity/model')
    if set(vars(model)) != {'feature_version', 'inputs', 'hidden', 'outputs', *SHAPES}:
        raise ValueError('unsupported unified model state')
    model._check_version()
    if any(type(getattr(model, k)) is not int for k in ('inputs', 'hidden', 'outputs')):
        raise ValueError('invalid unified dimensions')
    weights = {key: _array(getattr(model, key), shape) for key, shape in SHAPES.items()}
    raw = json.dumps(dict(schema=SCHEMA, model=MODEL, feature_version=6,
                         content_version=CONTENT_VERSION, content_identity=identity,
                         dimensions=DIMENSIONS, weights=weights),
                     allow_nan=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint too large')
    return raw


def decode(data, identity):
    require_identity(identity)
    if type(data) is not bytes or len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError('checkpoint must be bounded bytes')
    try:
        payload = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError('invalid unified checkpoint JSON') from exc
    if (type(payload) is not dict or set(payload) != _FIELDS
            or payload['schema'] != SCHEMA or payload['model'] != MODEL
            or type(payload['feature_version']) is not int or payload['feature_version'] != 6
            or payload['content_version'] != CONTENT_VERSION
            or type(payload['content_identity']) is not dict or payload['content_identity'] != identity
            or type(payload['dimensions']) is not dict or payload['dimensions'] != DIMENSIONS
            or any(type(x) is not int for x in payload['dimensions'].values())
            or type(payload['weights']) is not dict or set(payload['weights']) != set(SHAPES)):
        raise ValueError('invalid unified checkpoint contract')
    model = UnifiedTinyPolicy(0)
    for key, shape in SHAPES.items():
        setattr(model, key, _array(payload['weights'][key], shape))
    return model
