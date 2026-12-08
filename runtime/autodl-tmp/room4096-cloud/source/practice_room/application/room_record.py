"""Private, detached Room metadata projection; this module never resumes a Room.

Call snapshot_room while holding room.lock. Store the returned tagged mapping only
inside an authenticated, confidential checkpoint. The outer store must bound
size/depth and keep its key and the HTTP token separately in private storage;
this mapping is not a public JSON response or a trace. The receiver must check
its game_id and authenticated Practice, journal and model references together
before any atomic installation. A running job is retained verbatim and flagged
for an upper layer to resolve as interrupted, never automatically restarted.
"""
import math
import random
import re
import time

from practice_room.journal.codec import encode_value, decode_value
from practice_room.unified_config import OPENING_GUARD_BEHAVIORS
from .transaction import validate_response

SCHEMA = 'practice-room-record/v1'
_ID = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
_JOB = re.compile(r'[A-Za-z0-9_-]{16,128}\Z')
_FIELDS = frozenset(('schema', 'game_id', 'state_revision', 'auto_rng',
    'auto_considered', 'skill_purchases', 'plan_submissions', 'race_actions',
    'evolution_actions', 'training_jobs', 'progress', 'report', 'report_job_id',
    'training_interrupted_pending'))
_STATE_FIELDS = frozenset(('game', 'race_simulation', 'report', 'game_id', 'state_revision',
                           'report_job_id', 'training_job_id'))


# Practice.view fields directly consumed by the current UI.  These are shape
# checks, not engine rules; nullable values are legitimate unknown states.
# evolution and awakening_practice have explicit UI fallbacks for older views;
# optional_races is not emitted by every view.  Validate them when present.
_GAME_REQUIRED = {
    list: ('stats', 'caps', 'skills', 'shop', 'legal', 'goal_results', 'cards',
           'previews', 'guests', 'conditions', 'inheritance', 'legacies', 'log',
           'facilities', 'branches', 'plan', 'choices', 'evaluations', 'race_results',
           'ending_records'),
    dict: ('aptitudes', 'hints', 'score_breakdown'),
    int: ('seed', 'turn', 'hp', 'max_hp', 'mood', 'skill_pt', 'score', 'passed',
          'pioneer', 'ticket', 'plan_space', 'plan_used', 'outing_stage'),
    bool: ('camp', 'camp_training', 'done', 'final_shop', 'turn_in_progress',
           'positions_available', 'planning', 'friend_unlocked', 'fans_complete'),
    str: ('fans_note',),
    (int, type(None)): ('fans_estimate', 'ura_expired_tickets'),
    (str, type(None)): ('ura_stage', 'race_conflict_source', 'ending_rule'),
    (dict, type(None)): ('event', 'island'),
    (list, tuple, type(None)): ('goal', 'next_goal'),
}
_GAME_OPTIONAL = {
    'evolution': (dict, type(None)), 'awakening_practice': (dict, type(None)),
    'optional_races': (list,),
}


def _fail():
    raise ValueError('invalid room record')


def _identity(value, pattern=_ID):
    if type(value) is not str or not pattern.fullmatch(value):
        _fail()


def _rng(state):
    if (type(state) is not tuple or len(state) != 3 or type(state[0]) is not int
            or state[0] != 3 or type(state[1]) is not tuple or len(state[1]) != 625
            or any(type(n) is not int or not 0 <= n < 2**32 for n in state[1][:-1])
            or not any(state[1][:-1]) or type(state[1][-1]) is not int
            or not 0 <= state[1][-1] <= 624 or
            (state[2] is not None and (type(state[2]) is not float or not math.isfinite(state[2])))):
        _fail()
    random.Random().setstate(state)


def _configuration_response(value, game):
    # A historical response is validated as its declared version, never rebuilt
    # from today's Room/defaults. Unknown versions/fields cannot grant capability.
    if (type(value) is not dict
            or set(value) != {'schema', 'capabilities', 'selected', 'clinic_preview'}
            or value['schema'] not in ('practice-config.v1', 'practice-config.v2', 'practice-config.v3')):
        _fail()
    presets = ['current-practice', 'chrono-stories-practice-v1']
    if value['schema'] == 'practice-config.v2':
        presets.append('island-rules-practice-v1')
    unified = value['schema'] == 'practice-config.v3'
    if unified:
        presets = ['island-unified-all-enabled-v1']
    capabilities = value['capabilities']
    if (type(capabilities) is not dict or set(capabilities) != {
            'reset_presets', 'laziness_training', 'clinic', 'training_with_laziness_or_clinic'}
            or type(capabilities['reset_presets']) is not list
            or capabilities['reset_presets'] != presets
            or capabilities['laziness_training'] is not True
            or capabilities['clinic'] is not True
            or capabilities['training_with_laziness_or_clinic'] is not unified):
        _fail()
    game_rules = {'race_conflict_source': (None, 'gamewith', 'game8'),
                  'ending_rule': (None, 'final_evaluation', 'all_evaluations')}
    selected_fields = {'preset_id', 'laziness_training_enabled', 'laziness_refusal_probability',
                       'clinic_enabled', 'clinic_success_probability'}
    if not unified:
        selected_fields.update(game_rules)
    selected = value['selected']
    if (type(selected) is not dict or set(selected) != selected_fields
            or selected['preset_id'] not in (None, *presets)
            or type(selected['laziness_training_enabled']) is not bool
            or type(selected['clinic_enabled']) is not bool):
        _fail()
    # Unified receipts keep these rules in game only. Legacy receipts include
    # a second copy in selected and must still match the original game view.
    for key, allowed in game_rules.items():
        if (type(game) is not dict or key not in game or game[key] not in allowed
                or not unified and (selected[key] not in allowed or selected[key] != game[key])):
            _fail()
    for key in ('laziness_refusal_probability', 'clinic_success_probability'):
        probability = selected[key]
        if probability is not None and (type(probability) not in (int, float)
                                        or not 0 <= probability <= 1):
            _fail()
    if ((selected['laziness_refusal_probability'] is not None)
            != selected['laziness_training_enabled']
            or not selected['clinic_enabled'] and selected['clinic_success_probability'] is not None):
        _fail()
    if unified:
        from practice_room.unified_config import RULES
        if (selected['preset_id'] != presets[0]
                or any(type(selected[k]) is not type(v) or selected[k] != v
                       for k, v in RULES.items() if k != 'version')):
            _fail()
    previews = value['clinic_preview']
    if type(previews) is not dict or set(previews) != {'なまけ癖', '懒散', '懶散'}:
        _fail()
    # The existing view duplicates this preview only for opted-in games.
    copies = [previews]
    if selected['clinic_enabled']:
        if type(game.get('clinic_preview')) is not dict or game['clinic_preview'] != previews:
            _fail()
        copies.append(game['clinic_preview'])
    elif 'clinic_preview' in game:
        _fail()
    for preview in (item for group in copies for item in group.values()):
        if (type(preview) is not dict or set(preview) != {
                'available', 'reason', 'success_probability', 'source'}
                or type(preview['available']) is not bool
                or preview['reason'] not in (None, 'not_enabled', 'unsupported_or_unknown_round',
                                             'missing_or_unsupported_target', 'unknown_probability')
                or preview['available'] != (preview['reason'] is None)
                or preview['source'] != 'simulated_assumption'):
            _fail()
        probability = preview['success_probability']
        if (probability is not None and (type(probability) not in (int, float)
                                         or not 0 <= probability <= 1)
                or probability != selected['clinic_success_probability']
                or not selected['clinic_enabled'] and preview['reason'] != 'not_enabled'
                or preview['available'] and probability is None
                or preview['reason'] == 'unknown_probability' and probability is not None):
            _fail()


def _purchase_response(result, game_id, *, network_training_disabled):
    # This is the original detached Room.state response, not the current Room.
    if type(result) is not dict:
        _fail()
    fields = _STATE_FIELDS
    if network_training_disabled:
        fields |= {'configuration', 'network_training_available'}
        if result.get('network_training_available') is not False:
            _fail()
    elif 'configuration' in result:
        fields |= {'configuration'}
    if result.keys() != fields or result['game_id'] != game_id:
        _fail()
    if type(result['state_revision']) is not int or result['state_revision'] < 1:
        _fail()
    for key in ('report_job_id', 'training_job_id'):
        if result[key] is not None:
            _identity(result[key], _JOB)
    if (type(result['race_simulation']) is not dict
            or (result['report'] is not None and type(result['report']) is not dict)
            or (result['report'] is None) != (result['report_job_id'] is None)):
        _fail()
    game = result['game']
    if type(game) is not dict:
        _fail()
    for expected, keys in _GAME_REQUIRED.items():
        types = expected if type(expected) is tuple else (expected,)
        if any(key not in game or type(game[key]) not in types for key in keys):
            _fail()
    for key, types in _GAME_OPTIONAL.items():
        if key in game and type(game[key]) not in types:
            _fail()
    if 'configuration' in result:
        _configuration_response(result['configuration'], game)
    # Existing bounded checks protect the original purchase response.
    for key, low, high in (('turn', 1, 78), ('hp', 0, 120), ('max_hp', 1, 120),
                           ('mood', 1, 5), ('skill_pt', 0, None)):
        value = game.get(key)
        if type(value) is not int or value < low or (high is not None and value > high):
            _fail()
    if game['hp'] > game['max_hp']:
        _fail()
    for key in ('skills', 'shop'):
        if type(game.get(key)) is not list:
            _fail()
    if any(type(name) is not str for name in game['skills']):
        _fail()
    for row in game['shop']:
        if (type(row) is not dict or type(row.get('name')) is not str
                or type(row.get('learned')) is not bool
                or (row.get('cost') is not None
                    and (type(row['cost']) is not int or row['cost'] < 0))
                or 'cost' not in row):
            _fail()
    for key in ('done', 'turn_in_progress'):
        if type(game.get(key)) is not bool:
            _fail()
    for key in ('stats', 'caps'):
        if (type(game.get(key)) is not list or len(game[key]) != 5
                or any(type(n) is not int or n < 0 for n in game[key])):
            _fail()
    try:
        validate_response(result)
    except (TypeError, ValueError, OverflowError, UnicodeError):
        _fail()


def require_configuration_version(response, version):
    """Bind a versioned response to its authenticated outer Room contract.

    Historical v1/v2 state responses may have no configuration and stay readable.
    A declared configuration is validated in full, never relabelled on restore.
    """
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError('unsupported practice configuration version')
    if type(response) is not dict:
        return
    nested = False
    if 'state' in response:
        # Only a newly committed evolution wraps Room.state. Plan and race
        # successes add their receipt to the top-level state instead.
        state = response['state']
        if (response.keys() == {'evolution_action', 'state'}
                and type(response['evolution_action']) is dict
                and type(state) is dict and 'state' not in state):
            response = state
            nested = True
        elif version == 3:
            raise ValueError('invalid nested response state under Room seal')
    if 'configuration' not in response:
        # No-state outcomes keep identifiers in their receipt. For a known
        # envelope the state is required even if its fields are all missing.
        if version == 3 and (nested or not _STATE_FIELDS.isdisjoint(response)):
            raise ValueError('missing response configuration for state under Room seal')
        return
    value = response['configuration']
    if type(value) is not dict or value.get('schema') != f'practice-config.v{version}':
        raise ValueError('response configuration version does not match Room seal')
    _configuration_response(value, response['game'])


def _receipts(records, kind, *, network_training_disabled):
    if type(records) is not dict:
        _fail()
    identity = {'skill_purchases': 'purchase_id', 'plan_submissions': 'id',
                'race_actions': 'action_id', 'evolution_actions': 'action_id'}[kind]
    for key, rec in records.items():
        _identity(key)
        if type(rec) is not dict or rec.get(identity) != key:
            _fail()
        _identity(rec.get('game_id'))
        status = rec.get('status')
        if kind == 'skill_purchases':
            if (set(rec) != {identity, 'game_id', 'name', 'status', 'result'}
                    or status != 'committed' or type(rec['name']) is not str
                    or not rec['name']):
                _fail()
            _purchase_response(rec['result'], rec['game_id'],
                               network_training_disabled=network_training_disabled)
        elif kind == 'plan_submissions':
            if (set(rec) != {identity, 'game_id', 'status', 'error'}
                    or status not in ('committed', 'rejected')
                    or (status == 'committed' and rec['error'] is not None)
                    or (status == 'rejected' and type(rec['error']) is not str)):
                _fail()
        elif kind == 'race_actions':
            if (set(rec) != {identity, 'game_id', 'route', 'status', 'error', 'result'}
                    or status not in ('committed', 'rejected')
                    or rec['route'] not in (None, '/api/race-accept')
                    or (rec['error'] is not None and type(rec['error']) is not str)):
                _fail()
            if status == 'committed':
                if rec['route'] != '/api/race-accept' or rec['error'] is not None or type(rec['result']) is not dict:
                    _fail()
                result = rec['result']
                if (set(result) != {'race_id', 'attempt_version', 'rank', 'rank_source', 'clocks_remaining'}
                        or type(result['race_id']) is not str or not re.fullmatch(r'turn:[0-9]+', result['race_id'])
                        or type(result['attempt_version']) is not int or not 1 <= result['attempt_version'] <= 6
                        or type(result['rank']) is not int or result['rank'] != 1
                        or result['rank_source'] != 'user_first_assumption'
                        or type(result['clocks_remaining']) is not int or not 0 <= result['clocks_remaining'] <= 5):
                    _fail()
            elif rec['result'] is not None or type(rec['error']) is not str:
                _fail()
        else:
            base = {identity, 'game_id', 'payload', 'status'}
            extra = {'committed': {'result', 'state_revision'}, 'rejected': {'error'},
                     'unknown': {'error'}, 'pending': set()}
            if status not in extra or set(rec) != base | extra[status] or type(rec['payload']) is not dict:
                _fail()
            payload = rec['payload']
            if (set(payload) != {'action_id', 'game_id', 'state_revision', 'evolution_revision', 'target_id'}
                    or payload['action_id'] != key or payload['game_id'] != rec['game_id']):
                _fail()
            # Rejected requests can contain invalid caller fields; preserve them.
            if status == 'committed':
                if (type(rec['state_revision']) is not int or rec['state_revision'] < 1
                        or type(rec['result']) is not dict or type(payload['state_revision']) is not int
                        or rec['state_revision'] != payload['state_revision'] + 1
                        or type(payload['target_id']) is not str or not re.fullmatch(r'[0-9]{1,32}', payload['target_id'])
                        or type(payload['evolution_revision']) is not str or not re.fullmatch(r'[0-9a-f]{64}', payload['evolution_revision'])):
                    _fail()
            if status in ('rejected', 'unknown') and type(rec['error']) is not str:
                _fail()


def _training(data):
    jobs, p, report, owner = (data[k] for k in ('training_jobs', 'progress', 'report', 'report_job_id'))
    if type(jobs) is not dict or type(p) is not dict:
        _fail()
    for key, status in jobs.items():
        _identity(key, _JOB)
        if status not in ('running', 'completed', 'failed', 'rejected', 'cancelled'):
            _fail()
    status = p.get('status')
    fields = {'status', 'phase', 'episode', 'episodes', 'elapsed_seconds', 'error', 'failed_phase'}
    if status != 'idle':
        fields.add('job_id')
    if set(p) != fields or status not in ('idle', 'running', 'completed', 'failed'):
        _fail()
    if type(p['phase']) is not str or not p['phase']:
        _fail()
    if (type(p['elapsed_seconds']) not in (int, float) or not math.isfinite(p['elapsed_seconds'])
            or p['elapsed_seconds'] < 0):
        _fail()
    for key in ('episode', 'episodes'):
        if p[key] is not None and (type(p[key]) is not int or not 1 <= p[key] <= 200):
            _fail()
    if p['episode'] is not None and (p['episodes'] is None or p['episode'] > p['episodes']):
        _fail()
    if status == 'idle':
        if (p != dict(status='idle', phase='idle', episode=None, episodes=None,
                      elapsed_seconds=0.0, error=None, failed_phase=None)
                or any(value != 'cancelled' for value in jobs.values())
                or report is not None or owner is not None):
            _fail()
    else:
        _identity(p['job_id'], _JOB)
        if jobs.get(p['job_id']) != status:
            _fail()
        if status == 'running' and (p['error'] is not None or p['failed_phase'] is not None
                or p['phase'] not in ('setup', 'evaluate_before', 'evaluate_random', 'evaluate_simple',
                                      'episode', 'model_update', 'evaluate_after')):
            _fail()
        if status == 'completed' and (p['phase'] != 'completed' or p['error'] is not None or p['failed_phase'] is not None):
            _fail()
        if status == 'failed' and (p['phase'] != 'failed' or type(p['error']) is not str or type(p['failed_phase']) is not str):
            _fail()
    running = [k for k, v in jobs.items() if v == 'running']
    if running != ([p['job_id']] if status == 'running' else []):
        _fail()
    if type(data['training_interrupted_pending']) is not bool or data['training_interrupted_pending'] != (status == 'running'):
        _fail()
    if (report is None) != (owner is None):
        _fail()
    if owner is not None:
        _identity(owner, _JOB)
        if jobs.get(owner) not in ('completed', 'failed') or type(report) is not dict:
            _fail()
        if type(report.get('episode_traces')) is not list or type(report.get('history')) is not list:
            _fail()
        if jobs[owner] == 'failed' and report.get('status') != 'failed':
            _fail()
        if jobs[owner] == 'completed' and report.get('status') == 'failed':
            _fail()
        traces = report['episode_traces']
        if any(type(trace) is not dict or type(trace.get('episode')) is not int
               or trace['episode'] != i for i, trace in enumerate(traces, 1)):
            _fail()
    if status == 'completed' and owner != p['job_id']:
        _fail()
    if report is None and any(value == 'completed' for value in jobs.values()):
        _fail()


def _validate(data, *, network_training_disabled):
    if type(data) is not dict or set(data) != _FIELDS or data['schema'] != SCHEMA:
        _fail()
    _identity(data['game_id'])
    if type(data['state_revision']) is not int or data['state_revision'] < 0:
        _fail()
    _rng(data['auto_rng'])
    if type(data['auto_considered']) is not set or any(type(x) is not str for x in data['auto_considered']):
        _fail()
    for name in ('skill_purchases', 'plan_submissions', 'race_actions', 'evolution_actions'):
        _receipts(data[name], name, network_training_disabled=network_training_disabled)
    for rec in data['skill_purchases'].values():
        if rec['game_id'] == data['game_id'] and rec['result']['state_revision'] > data['state_revision']:
            _fail()
    for rec in data['evolution_actions'].values():
        if (rec['game_id'] == data['game_id'] and rec['status'] == 'committed'
                and rec['state_revision'] > data['state_revision']):
            _fail()
    _training(data)


def snapshot_room(room):
    """Project under the caller-held room lock; no business object is serialized."""
    data = {name: getattr(room, name) for name in (
        'game_id', 'state_revision', 'auto_considered', 'skill_purchases',
        'plan_submissions', 'race_actions', 'evolution_actions', 'training_jobs',
        'progress', 'report', 'report_job_id')}
    data.update(schema=SCHEMA, auto_rng=room.auto_rng.getstate(),
                training_interrupted_pending=data['progress']['status'] == 'running')
    if data['training_interrupted_pending']:
        if type(room.started_at) not in (int, float) or not math.isfinite(room.started_at):
            _fail()
        data['progress'] = dict(data['progress'], elapsed_seconds=round(max(0.0, time.monotonic() - room.started_at), 2))
    wire = encode_value(data)
    # HTTP token is never part of this record, including nested caller data.
    def contains_token(value):
        if type(value) is str:
            return room.token in value
        if type(value) is list:
            return any(contains_token(v) for v in value)
        if type(value) is dict:
            return any(contains_token(k) or contains_token(v) for k, v in value.items())
        return False
    if type(room.token) is not str or not room.token or contains_token(wire):
        _fail()
    episode_behavior = getattr(room, '_episode_behavior', None)
    configuration_version = room.configuration_version if episode_behavior is not None else None
    decode_room_record(wire, configuration_version=configuration_version, episode_behavior=episode_behavior)
    return wire


def decode_room_record(wire, *, configuration_version=None, episode_behavior=None):
    """Validate a detached tagged mapping; returns detached data, never a Room."""
    try:
        # The caller supplies the Room behavior independently of the receipt.
        if episode_behavior is not None and (
                type(configuration_version) is not int or configuration_version != 3
                or type(episode_behavior) is not str or episode_behavior not in OPENING_GUARD_BEHAVIORS):
            _fail()
        data = decode_value(wire)
        _validate(data, network_training_disabled=episode_behavior is not None)
        if configuration_version is not None:
            if type(configuration_version) is not int or configuration_version not in (1, 2, 3):
                raise ValueError('unsupported practice configuration version')
            for receipt in data['skill_purchases'].values():
                require_configuration_version(receipt['result'], configuration_version)
        return data
    except (TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError('invalid room record') from exc
