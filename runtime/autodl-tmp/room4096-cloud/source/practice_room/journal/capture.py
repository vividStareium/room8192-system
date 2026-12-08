"""Read-only interface between the practice runtime and its offline journal."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from .codec import json_text, require_wire_value


@dataclass(frozen=True)
class RecordCapture:
    fields: dict
    rng_state: tuple
    runtime_config: dict | None
    runtime_config_sha256: str | None


def capture_record(game):
    """Read under the caller's single-writer lock; serialize before releasing it.

    The optional serialize_state() hook returns all recordable mutable fields,
    including seed and content_identity when present. RNG is read separately
    from game.rng; selected content comes from runtime_config_snapshot().
    Older engines still use the vars adapter so extra state isn't silently lost.
    """
    serialize = getattr(game, 'serialize_state', None)
    if serialize is None:
        fields = {key: value for key, value in vars(game).items() if key != 'rng'}
    else:
        fields = serialize()
    if (type(fields) is not dict or not all(type(key) is str for key in fields)
            or {'rng', '_runtime_config', '$type'} & fields.keys()):
        raise ValueError('serialize_state must return named Practice fields only')
    rng = getattr(game, 'rng', None)
    if type(fields.get('seed')) is not int or type(rng) is not Random:
        raise TypeError('expected a Practice-like instance with integer seed and random.Random rng')
    provider = getattr(game, 'runtime_config_snapshot', None)
    config = None if provider is None else provider()
    digest = _runtime_digest(config, fields)
    return RecordCapture(fields, rng.getstate(), config, digest)


def _digest(value):
    return sha256(json_text(value, canonical=True).encode('utf-8')).hexdigest()


def _runtime_digest(config, fields):
    if config is None:
        if 'content_identity' in fields:
            raise ValueError('Practice runtime configuration missing for content identity')
        return None
    require_wire_value(config)
    if (type(config) is not dict or not {'identity', 'selected', 'goals', 'active_card_instances'} <= config.keys()
            or type(config['identity']) is not dict or type(config['selected']) is not dict
            or type(config['goals']) is not list or type(config['active_card_instances']) is not list):
        raise ValueError('invalid Practice runtime configuration snapshot')
    identity = config['identity']
    frame_identity = fields.get('content_identity')
    require_wire_value(frame_identity)
    if (type(frame_identity) is not dict or identity.get('schema') != 'practice-content-identity/v1'
            or json_text(frame_identity, canonical=True) != json_text(identity, canonical=True)):
        raise ValueError('Practice content identity does not match runtime configuration')
    # Mirror the v1 runtime's selection hash (computed before active slots are
    # added). Separately bind the entire provider snapshot, including active slots.
    selected = {'identity': {k: v for k, v in identity.items() if k != 'selected_sha256'},
                'selected': config['selected'], 'goals': config['goals']}
    if identity.get('selected_sha256') != _digest(selected):
        raise ValueError('Practice runtime selection hash does not match selected configuration')
    cards = fields.get('cards')
    instances = config['selected'].get('card_instances')
    if type(cards) is not list or type(instances) is not list or len(cards) > len(instances):
        raise ValueError('invalid Practice runtime card selection')
    keys = ('instance_id', 'card_id', 'level')
    expected = [{key: row[key] for key in keys} for row in instances[:len(cards)]
                if type(row) is dict and all(key in row for key in keys)]
    if (len(expected) != len(cards)
            or json_text(config['active_card_instances'], canonical=True) != json_text(expected, canonical=True)):
        raise ValueError('Practice runtime active slots do not match selected configuration')
    return _digest(config)
