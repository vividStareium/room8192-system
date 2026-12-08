"""Data-only, episode-boundary training checkpoint; caller persists and confirms candidates."""
import hashlib
import json
import sys
from pathlib import Path

from practice_room.journal.codec import canonical_value_bytes, decode_value
from practice_room.policies.checkpoint import (encode_checkpoint, decode_checkpoint,
    encode_story_checkpoint, decode_story_checkpoint, encode_rules_checkpoint, decode_rules_checkpoint)
from practice_room.policies.observations import require_story_identity, require_v3_bundled_identity
from practice_room.core.runtime import detached, resolve_runtime
from practice_room.policies.observations import RULES_PRESET, require_rules_identity
from practice_room.content import load_content
from practice_room.unified_config import PRESET as UNIFIED_PRESET, require_identity as require_unified_identity

SCHEMA = 'training-boundary/v1'
MAX_BYTES = 128 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]


def content_identity(preset_id=None):
    if preset_id == UNIFIED_PRESET:
        identity = detached(resolve_runtime(None, preset_id, include_cards=True).identity)
        require_unified_identity(identity)
        return identity
    content = load_content(ROOT / 'content-island-rules') if preset_id == RULES_PRESET else None
    identity = detached(resolve_runtime(content, preset_id, include_cards=True).identity)
    if preset_id == RULES_PRESET:
        require_rules_identity(identity)
        return identity
    (require_story_identity if identity['preset_id'] == 'chrono-stories-practice-v1'
     else require_v3_bundled_identity)(identity)
    return identity


def model_class(identity):
    if identity['preset_id'] == UNIFIED_PRESET:
        require_unified_identity(identity)
        from .unified import UnifiedTinyPolicy
        return UnifiedTinyPolicy
    if identity['preset_id'] == RULES_PRESET:
        require_rules_identity(identity)
        from practice_room.policies.legacy import RulesTinyPolicy
        return RulesTinyPolicy
    if identity['preset_id'] == 'chrono-stories-practice-v1':
        require_story_identity(identity)
        from practice_room.policies.legacy import StoryTinyPolicy
        return StoryTinyPolicy
    require_v3_bundled_identity(identity)
    from train_demo import TinyPolicy
    return TinyPolicy


def encode_model(model, identity):
    model_class(identity)
    if identity['preset_id'] == UNIFIED_PRESET:
        from . import unified_checkpoint as codec
        return codec.encode(model, identity)
    if identity['preset_id'] == RULES_PRESET:
        return encode_rules_checkpoint(model, identity)
    return (encode_story_checkpoint if identity['preset_id'] == 'chrono-stories-practice-v1'
            else encode_checkpoint)(model, identity)


def decode_model(data, identity):
    model_class(identity)
    if identity['preset_id'] == UNIFIED_PRESET:
        from . import unified_checkpoint as codec
        return codec.decode(data, identity)
    if identity['preset_id'] == RULES_PRESET:
        return decode_rules_checkpoint(data, identity)
    return (decode_story_checkpoint if identity['preset_id'] == 'chrono-stories-practice-v1'
            else decode_checkpoint)(data, identity)


def environment(preset_id=None):
    # Hash all application Python, bundled content and the two external preview sources.
    files = list(ROOT.glob('*.py')) + list((ROOT / 'practice_room').rglob('*.py'))
    files = [p for p in files if not p.name.startswith('test_') and '__pycache__' not in p.parts]
    files += [p for p in (ROOT / 'content').rglob('*') if p.is_file()]
    if preset_id == RULES_PRESET:
        content_identity(preset_id)  # reject changed content before hashing
        files += [p for p in (ROOT / 'content-island-rules').rglob('*') if p.is_file()]
    if preset_id == UNIFIED_PRESET:
        content_identity(preset_id)
        files += [p for p in (ROOT / 'content-unified').rglob('*') if p.is_file()]
    files += [p for p in (ROOT / 'practice_room').rglob('*.json') if p.is_file()]
    external = ROOT / 'shared-project/integrations/legend_autoderby/src/legend_autoderby_island'
    files += [external / 'preview.py', external / 'island_preview.py']
    files += [external.parents[1] / 'data/island/preview-source.json',
              external.parents[1] / 'data/island/island-preview-source.json']
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: str(p)):
        label = (path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT)
                 else 'external/' + path.relative_to(external.parents[1]).as_posix())
        data = path.read_bytes()
        digest.update(canonical_value_bytes([label, hashlib.sha256(data).hexdigest()]))
    return {'code_content_sha256': digest.hexdigest(),
            'python': list(sys.version_info[:3]), 'implementation': sys.implementation.name,
            'content_identity': content_identity(preset_id)}


def encode(state, model, env):
    _require_current_environment(env)
    model_json = encode_model(model, env['content_identity']).decode('utf-8')
    payload = {'schema': SCHEMA, 'environment': env, 'state': state, 'model_json': model_json}
    body = canonical_value_bytes(payload)
    result = canonical_value_bytes({'payload': payload, 'sha256': hashlib.sha256(body).hexdigest()})
    if len(result) > MAX_BYTES:
        raise ValueError('training checkpoint too large')
    return result


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate key')
        result[key] = value
    return result


def _validate_environment(env):
    """Validate recorded metadata without treating it as the current runtime."""
    if (type(env) is not dict or
            set(env) != {'code_content_sha256', 'python', 'implementation', 'content_identity'} or
            type(env['code_content_sha256']) is not str or len(env['code_content_sha256']) != 64 or
            any(c not in '0123456789abcdef' for c in env['code_content_sha256']) or
            type(env['python']) is not list or len(env['python']) != 3 or
            any(type(x) is not int or x < 0 for x in env['python']) or
            type(env['implementation']) is not str or not env['implementation'] or
            type(env['content_identity']) is not dict):
        raise ValueError('invalid training environment: schema mismatch')
    try:
        model_class(env['content_identity'])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('unsupported content identity') from exc


def _require_current_environment(env):
    _validate_environment(env)
    if environment(env['content_identity']['preset_id']) != env:
        raise ValueError('training code, content or runtime mismatch')


def decode(data, env):
    """Execution/resume decoder: historical authentication never grants execution."""
    _require_current_environment(env)
    return _decode_archive(data, env)


def _decode_archive(data, env):
    """Internal data-only reconstruction for authenticated job history.

    The blob reader authenticates owner, HMAC and typed transitions separately.
    This only checks the recorded environment and payload, never running training
    or replacing that environment. New execution must use decode/encode above.
    """
    _validate_environment(env)
    if type(data) is not bytes or len(data) > MAX_BYTES:
        raise ValueError('invalid training checkpoint size or type')
    try:
        wire = json.loads(data.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
        envelope = decode_value(wire)
        if type(envelope) is not dict or set(envelope) != {'payload', 'sha256'}:
            raise ValueError('invalid envelope')
        payload = envelope['payload']
        if type(payload) is not dict or set(payload) != {'schema', 'environment', 'state', 'model_json'}:
            raise ValueError('invalid payload')
        if envelope['sha256'] != hashlib.sha256(canonical_value_bytes(payload)).hexdigest():
            raise ValueError('checkpoint digest mismatch')
        _validate_environment(payload['environment'])
        if payload['schema'] != SCHEMA or payload['environment'] != env:
            raise ValueError('training code, content or runtime mismatch')
        model = decode_model(payload['model_json'].encode('utf-8'), env['content_identity'])
        return payload['state'], model
    except (KeyError, TypeError, AttributeError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('invalid training checkpoint') from exc
