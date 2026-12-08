"""Strict Room model projection for the legacy, story and rules domains.

Legacy bare hex remains v3-only. Explicit domain records identify v4 or v5
and preserve a separately pinned inactive v3 policy. The caller supplies the
restored game's full identity and authenticates the projection with its Room
record before installation. V5 requires the new configuration contract; no
existing archive is upgraded by this codec.
"""
from practice_room.policies.checkpoint import (
    MAX_CHECKPOINT_BYTES, decode_checkpoint, decode_story_checkpoint,
    encode_checkpoint, encode_story_checkpoint,
)
from practice_room.policies.legacy import StoryTinyPolicy
from train_demo import TinyPolicy

SCHEMA = 'practice-room-model-record/v1'
V3 = 'tiny-policy-v3'
V4 = 'story-tiny-policy-v4'
V5 = 'rules-tiny-policy-v5'
V6 = 'unified-tiny-policy-v6'


def _hex_bytes(value):
    # bytes.fromhex preserves compatibility with the existing durable reader,
    # including ASCII whitespace. The authenticated outer layer must bound
    # its input; imposing a hex-text limit would reject valid old records.
    if type(value) is not str:
        raise ValueError('invalid model checkpoint hex')
    try:
        data = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError('invalid model checkpoint hex') from exc
    if len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError('model checkpoint too large')
    return data


def encode_model_record(current_model, game_identity, *, inactive_legacy_model=None,
                        legacy_identity=None):
    """Project exact supported models; do not manufacture an inactive model."""
    if type(current_model) is TinyPolicy:
        if inactive_legacy_model is not None or legacy_identity is not None:
            raise ValueError('inactive legacy model only belongs to an explicit domain record')
        codec = V3
        data = encode_checkpoint(current_model, game_identity)
    elif type(current_model) is StoryTinyPolicy:
        codec = V4
        data = encode_story_checkpoint(current_model, game_identity)
    elif game_identity.get('preset_id') == 'island-unified-all-enabled-v1':
        if inactive_legacy_model is not None or legacy_identity is not None:
            raise ValueError('v6 record cannot have an inactive legacy model or identity')
        from practice_room.policies.unified_checkpoint import encode
        codec, data = V6, encode(current_model, game_identity)
    elif game_identity.get('preset_id') == 'island-rules-practice-v1':
        from practice_room.policies.legacy import RulesTinyPolicy
        from practice_room.policies.checkpoint import encode_rules_checkpoint
        if type(current_model) is not RulesTinyPolicy:
            raise ValueError('unsupported rules model class')
        codec = V5
        data = encode_rules_checkpoint(current_model, game_identity)
    else:
        raise ValueError('unsupported current model class')
    if inactive_legacy_model is None:
        if legacy_identity is not None:
            raise ValueError('legacy identity supplied without inactive model')
        inactive = None
    else:
        if legacy_identity is None:
            raise ValueError('inactive model requires its own pinned identity')
        inactive = encode_checkpoint(inactive_legacy_model, legacy_identity).hex()
    return {'schema': SCHEMA, 'codec': codec, 'current': data.hex(),
            'inactive_legacy': inactive}


def decode_model_record(record, game_identity, *, legacy_identity=None):
    """Return (current, inactive legacy or None); never install either model.

    Legacy bare hex is a v3-only input. New mappings have exact keys, explicit
    codec, and an optional v3 checkpoint that requires its own identity. Model
    decoders independently verify feature version and full content identity.
    """
    if type(record) is str:
        if legacy_identity is not None:
            raise ValueError('legacy record has no inactive model')
        return decode_checkpoint(_hex_bytes(record), game_identity), None
    if (type(record) is not dict or set(record) != {'schema', 'codec', 'current', 'inactive_legacy'}
            or type(record['schema']) is not str or record['schema'] != SCHEMA
            or type(record['codec']) is not str or record['codec'] not in (V3, V4, V5, V6)):
        raise ValueError('invalid room model record')
    if record['codec'] == V3:
        if record['inactive_legacy'] is not None or legacy_identity is not None:
            raise ValueError('v3 record cannot have an inactive legacy model')
        current = decode_checkpoint(_hex_bytes(record['current']), game_identity)
    elif record['codec'] == V4:
        current = decode_story_checkpoint(_hex_bytes(record['current']), game_identity)
    elif record['codec'] == V6:
        if record['inactive_legacy'] is not None or legacy_identity is not None:
            raise ValueError('v6 record cannot have an inactive legacy model or identity')
        from practice_room.policies.unified_checkpoint import decode
        current = decode(_hex_bytes(record['current']), game_identity)
    else:
        from practice_room.policies.checkpoint import decode_rules_checkpoint
        current = decode_rules_checkpoint(_hex_bytes(record['current']), game_identity)
    if record['inactive_legacy'] is None:
        if legacy_identity is not None:
            raise ValueError('legacy identity supplied without inactive model')
        inactive = None
    else:
        if legacy_identity is None:
            raise ValueError('inactive model requires its own pinned identity')
        inactive = decode_checkpoint(_hex_bytes(record['inactive_legacy']), legacy_identity)
    return current, inactive
