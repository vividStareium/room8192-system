"""Offline Practice restoration after an outer layer authenticates the material.

Not a Room, database, journal, token, or provenance recovery API. Capture under
an equivalent single-writer lock. No process-local journal seal is included.
Legacy missing optional fields remain absent; required event histories cannot
be reconstructed. The caller supplies trusted content, game ID and behavior.
"""
from random import Random

import events
from engine import Practice, _EVENT_RECORD_FIELDS, PLAN_TURNS
from practice_journal import _FIELD_TYPES, _REQUIRED_FIELDS, _game_id, snapshot_practice
from practice_room.content import ContentBundle
from practice_room.core.runtime import RuntimeConfig, resolve_runtime
from practice_room.core.state_record import STATE_RECORD_VERSION, project_practice_state
from practice_room.events import dispatch, legacy_dispatch
from practice_room.journal.codec import decode_value, encode_value, json_text, require_wire_value

_SCHEMA = 'practice-restore/v1'


def _same(a, b):
    return json_text(encode_value(a), canonical=True) == json_text(encode_value(b), canonical=True)


def _rng(state):
    if (type(state) is not tuple or len(state) != 3 or type(state[0]) is not int
            or state[0] != 3 or type(state[1]) is not tuple or len(state[1]) != 625
            or any(type(x) is not int for x in state[1])
            or any(not 0 <= x <= 0xffffffff for x in state[1][:-1])
            or not 0 <= state[1][-1] <= 624
            or (state[2] is not None and type(state[2]) is not float)):
        raise ValueError('invalid RNG state')
    rng = Random()
    rng.setstate(state)
    return rng


def _check_shapes_and_phase(fields, config):
    turn, active = fields['turn'], fields['turn_in_progress']
    queue = fields['pending_events']
    if not 1 <= turn <= 78 or (active and not queue):
        raise ValueError('invalid turn or unfinished action without pending events')
    versioned = config.episode_behavior is not None
    if versioned:
        attempted = fields.get('_pre_action_event_turn')
        if type(attempted) is not int or attempted != turn:
            raise ValueError('invalid pre-action attempt marker')
    opening_without_mixed_pool = versioned and turn == 1
    if fields['done'] and (active or fields['final_shop']):
        raise ValueError('invalid terminal phase')
    if fields['final_shop'] and (turn != 78 or active or queue):
        raise ValueError('invalid final shop phase')
    turns = config.values.get('PLAN_TURNS', PLAN_TURNS)
    phase = sum(turn >= boundary for boundary in turns) - 1
    if (fields['plan_phase'] != phase or
            fields['planning'] and (phase < 0 or turn != turns[phase] or active or fields['done'])):
        raise ValueError('invalid planning phase')
    stages = fields['card_event_stages']
    if (len(stages) != len(events.CARD_CHAINS) or
            any(type(stage) is not int or not 0 <= stage <= len(chain[2])
                for stage, chain in zip(stages, events.CARD_CHAINS))):
        raise ValueError('invalid card event stages')
    for item in queue:
        if (type(item.get('title')) is not str or not item['title'] or
                type(item.get('choices')) is not list or not item['choices'] or
                any(type(choice) is not dict or type(choice.get('label')) is not str or
                    type(choice.get('effect')) is not dict for choice in item['choices'])):
            raise ValueError('invalid pending event shape')
        if item.get('kind') == 'chrono_training_practice':
            if (not active or item.get('occurrence_turn') != turn or
                    type(item.get('occurrence_turn')) is not int or
                    type(item.get('training_action')) is not int or
                    item['training_action'] not in range(5)):
                raise ValueError('training event outside its post-action phase')
        if (('failure_stat' in item or item.get('kind') == 'chrono_optional_g1_choice')
                and not active):
            raise ValueError('post-action event outside its phase')
        if item.get('kind') in ('fan_letter_practice', 'island_choice') and active:
            raise ValueError('pre-action event outside its phase')
        if 'pre_action_turn' in item and (active or opening_without_mixed_pool
                                          or type(item['pre_action_turn']) is not int
                                          or item['pre_action_turn'] != turn):
            raise ValueError('pre-action event outside its phase')
        if item.get('kind') == 'content_effect_v1' and (
                item.get('event_phase') != ('post_action' if active else 'pre_action') or
                type(item.get('occurrence_turn')) is not int or item['occurrence_turn'] != turn):
            raise ValueError('authored event outside its phase')
    for history_name in ('_legacy_card_event_history', '_tucker_event_history'):
        history = fields.get(history_name)
        if type(history) is dict and type(history.get('pending')) is list:
            if any(type(ref) is dict and ref.get('pre_action') is True
                   and (active or opening_without_mixed_pool)
                   for ref in history['pending']):
                raise ValueError('pre-action card event outside its phase')
    cache = fields['_preview_cache']
    if cache is not None:
        numeric = ('training_level', 'trainVitalChange', 'failRate', 'trainHeadNum',
                   'trainShiningNum', 'mj_trainPioneerPt')
        if (len(cache) != 5 or any(
                type(row) is not dict or type(row.get('training_type')) is not int or
                row['training_type'] != index or type(row.get('camp')) is not bool or
                any(type(row.get(key)) is not int for key in numeric) or
                not 0 <= row['training_level'] <= 4 or not 0 <= row['failRate'] <= 100 or
                not 0 <= row['trainShiningNum'] <= row['trainHeadNum'] or
                any(type(row.get(key)) is not list or len(row[key]) != 6 or
                    any(type(value) is not int for value in row[key])
                    for key in ('trainValue', 'trainValueLower'))
                for index, row in enumerate(cache))):
            raise ValueError('invalid training preview cache')


def _check(game, config):
    fields = project_practice_state(game, extensions=(_EVENT_RECORD_FIELDS,))
    if not _REQUIRED_FIELDS <= fields.keys() or any(type(fields[k]) not in t for k, t in _FIELD_TYPES.items()):
        raise ValueError('invalid Practice field types')
    if not _same(fields.get('content_identity'), dict(config.identity)):
        raise ValueError('content identity mismatch')
    if (type(fields['pending_events']) is not list or any(type(x) is not dict for x in fields['pending_events'])
            or any(type(x) is not dict for x in fields['event_outcomes'])
            or len(fields['stats']) != 5 or any(type(x) is not int for x in fields['stats'])
            or len(fields['cards']) != len(fields['bonds'])
            or len(fields['positions']) != len(fields['cards'])
            or len(fields['hint_marks']) != len(fields['cards'])
            or len(fields['boost']) != len(fields['cards'])):
        raise ValueError('invalid Practice state structure')
    game._validated_clinic()
    if 'unified_rules' in config.values:
        from practice_room.unified_config import require_rules
        require_rules(game)
    _check_shapes_and_phase(fields, config)
    # snapshot_practice validates the existing required types, reporter marker,
    # config digest and active card slots; it does not establish authenticity.
    snapshot_practice(game, game_id='restore-semantic-validation')
    if not config.legacy_injections:
        if legacy_dispatch._history(game) is None or legacy_dispatch._tucker_history(game) is None:
            raise ValueError('missing or inconsistent protected card event history')
    elif ('_legacy_card_event_history' in fields or '_tucker_event_history' in fields):
        raise ValueError('unexpected card event history for legacy configuration')
    if 'effect_events' in config.values:
        if dispatch._history(game, dispatch._selection(game)) is None:
            raise ValueError('missing or inconsistent protected effect event history')
    elif '_effect_event_history' in fields:
        raise ValueError('unexpected effect event history for configuration')
    return fields


def capture_practice(game, *, game_id):
    """Return detached JSON wire material for an actual Practice, without a seal."""
    _game_id(game_id)
    if type(game) is not Practice:
        raise TypeError('expected exact Practice')
    config = Practice._config(game)
    if type(config) is not RuntimeConfig or type(game.rng) is not Random:
        raise ValueError('missing fixed runtime configuration or RNG')
    fields = _check(game, config)
    state = game.rng.getstate()
    _rng(state)
    # Selection distinguishes implicit default (which permits legacy injections)
    # from an explicit bundle, even if both choose the same preset.
    identity = dict(config.identity)
    selection = {'implicit_default': identity['selection'] == 'bundled_default',
                 'preset_id': identity['preset_id'],
                 'include_cards': bool(fields['cards'])}
    return {'schema': _SCHEMA, 'record_version': STATE_RECORD_VERSION, 'game_id': game_id,
            'selection': selection, 'runtime_config': config.episode_snapshot(),
            'legacy_injections': config.legacy_injections,
            'fields': encode_value(fields), 'rng_state': encode_value(state)}


def restore_practice(material, *, game_id, content=None, expected_episode_behavior=None):
    """Validate authenticated material against trusted content, then restore it.

    `content=None` selects the built-in default only; pass a validated ContentBundle
    for an explicit selection. The caller must authenticate the full material and
    expected game_id, and handle journal/Room state independently. Supply the
    expected episode behavior from the trusted caller contract; None means only
    legacy behavior. The material's behavior field is checked, never selected.
    """
    _game_id(game_id)
    require_wire_value(material)
    keys = {'schema', 'record_version', 'game_id', 'selection', 'runtime_config',
            'legacy_injections', 'fields', 'rng_state'}
    if type(material) is not dict or set(material) != keys or material['schema'] != _SCHEMA:
        raise ValueError('invalid restore material')
    if type(material['record_version']) is not int or material['record_version'] != STATE_RECORD_VERSION:
        raise ValueError('unsupported state record version')
    if type(material['game_id']) is not str or material['game_id'] != game_id:
        raise ValueError('game identity mismatch')
    selection = material['selection']
    if (type(selection) is not dict or set(selection) != {'implicit_default', 'preset_id', 'include_cards'}
            or type(selection['implicit_default']) is not bool or type(selection['include_cards']) is not bool
            or type(selection['preset_id']) is not str or not selection['preset_id']
            or type(material['legacy_injections']) is not bool):
        raise ValueError('invalid runtime selection')
    if selection['implicit_default']:
        if content is not None:
            raise ValueError('implicit default requires built-in content')
        preset_id = None
    else:
        if type(content) is not ContentBundle:
            raise ValueError('explicit selection requires a validated content bundle')
        preset_id = selection['preset_id']
    config = resolve_runtime(content, preset_id, include_cards=selection['include_cards'],
                             episode_behavior=expected_episode_behavior)
    if (config.identity['preset_id'] != selection['preset_id']
            or config.legacy_injections is not material['legacy_injections']
            or not _same(config.episode_snapshot(), material['runtime_config'])):
        raise ValueError('resolved runtime configuration mismatch')
    fields = decode_value(material['fields'])
    if (type(fields) is not dict or any(type(k) is not str for k in fields)
            or {'rng', '_runtime_config'} & fields.keys()):
        raise ValueError('invalid field map')
    rng = _rng(decode_value(material['rng_state']))
    # Reject extra/undeclared/missing fields using the same projection contract.
    candidate = Practice.__new__(Practice)
    candidate._runtime_config = config
    candidate.__dict__.update(fields)
    candidate.__dict__['rng'] = rng
    _check(candidate, config)
    if bool(fields['cards']) is not selection['include_cards']:
        raise ValueError('card selection mismatch')
    return candidate
