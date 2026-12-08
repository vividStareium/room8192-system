"""Offline training-job contract; no persistence or scheduling is performed here.

Store encode(record) with an optimistic expected revision. V3 payloads are raw
(job_id, type, ref, bytes), with game_id on the commit. refs below bind those
exact bytes by SHA-256 and length. A caller must atomically publish each new
record and its payload(s), or stage multiple payloads before the record is
made visible; V3 currently accepts only one payload per commit. Authenticate
storage separately. training_payload's HMAC reference is a different wire format:
verify its chunks first and pass the recovered raw bytes here. Do not confuse
its manifest sha256 with a V3 reference string.
"""
import copy
import hashlib
import json
import math
import re
import statistics
from types import MappingProxyType

from practice_room.journal.codec import require_wire_value
from practice_room.policies import training_checkpoint as tc
from train_demo import (
    _model_identity, _seed_plan, _paired_report, UPDATE_SCOPE, EXPLANATION, WEIGHT_NOTICE, RULES_REPORT_NOTE,
)

SCHEMA = 'training-job-record/v1'
MAX_RECORD = 128 * 1024
MAX_REPORT = 128 * 1024 * 1024
ID = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
HEX = re.compile(r'[0-9a-f]{64}\Z')
PHASES = {'created', 'running', 'interrupted', 'failed', 'completed'}
ABANDONED_FAILURE = MappingProxyType(dict(type='UserAbandonedTraining',
                                        message='User abandoned interrupted training without a checkpoint.',
                                        phase='interrupted_no_checkpoint'))
CONFIG = {'episodes', 'seed', 'affinity', 'event_policy', 'record_traces',
          'evaluation_seeds', 'evaluation_policy_seeds', 'seed_plan',
          'initial_model', 'initial_codec_sha256', 'preset_id', 'content_identity'}


def _pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError('duplicate JSON key')
        obj[k] = v
    return obj


def _loads(data, limit):
    if type(data) is not bytes or len(data) > limit:
        raise ValueError('invalid JSON size or type')
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('invalid JSON') from exc


def _dump(value, limit):
    try:
        require_wire_value(value)
        data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=True, allow_nan=False).encode('ascii')
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError('invalid JSON value') from exc
    if len(data) > limit:
        raise ValueError('JSON too large')
    return data


def _id(value):
    if type(value) is not str or not ID.fullmatch(value):
        raise ValueError('invalid identity')


def _ref(value, kind, record=None):
    if type(value) is not dict or set(value) != {'ref', 'type', 'sha256', 'length', 'room_id', 'game_id', 'job_id'}:
        raise ValueError('invalid payload reference')
    for k in ('ref', 'room_id', 'game_id', 'job_id'):
        _id(value[k])
    if record is not None and any(value[k] != record[k] for k in ('room_id', 'game_id', 'job_id')):
        raise ValueError('payload owner mismatch')
    if (value['type'] != kind or type(value['sha256']) is not str or
            not HEX.fullmatch(value['sha256']) or type(value['length']) is not int or
            not 0 <= value['length'] <= MAX_REPORT):
        raise ValueError('invalid payload reference')


def reference(ref, kind, data, *, room_id, game_id, job_id):
    """Describe raw V3 payload bytes; the caller still must store and verify them."""
    if kind not in ('initial_model', 'checkpoint', 'model', 'report') or type(data) is not bytes:
        raise ValueError('invalid payload')
    result = dict(ref=ref, type=kind, sha256=hashlib.sha256(data).hexdigest(), length=len(data),
                  room_id=room_id, game_id=game_id, job_id=job_id)
    _ref(result, kind)
    return result


def _bytes(ref, data, kind):
    _ref(ref, kind)
    if type(data) is not bytes or len(data) != ref['length'] or hashlib.sha256(data).hexdigest() != ref['sha256']:
        raise ValueError('payload bytes do not match reference')


def _config(config, initial):
    if type(config) is not dict or set(config) != CONFIG:
        raise ValueError('invalid or unsupported legacy training configuration')
    n, seed = config['episodes'], config['seed']
    if (type(n) is not int or not 1 <= n <= 200 or type(seed) is not int or
            type(config['affinity']) is not int or type(config['record_traces']) is not bool or
            config['event_policy'] not in ('first', 'uniform', 'network')):
        raise ValueError('invalid training parameters')
    for k in ('evaluation_seeds', 'evaluation_policy_seeds'):
        if config[k] is not None and (type(config[k]) is not list or len(config[k]) > 10000):
            raise ValueError('invalid evaluation seeds')
    if _dump(config['seed_plan'], MAX_RECORD) != _dump(_seed_plan(seed, n, config['evaluation_seeds'], config['evaluation_policy_seeds']), MAX_RECORD):
        raise ValueError('seed plan mismatch')
    if initial is None:
        if config['initial_model'] is not None or config['initial_codec_sha256'] is not None:
            raise ValueError('initial model mismatch')
        if any(seed + 100 in group for group in config['seed_plan'].values()):
            raise ValueError('initial seed overlaps seed plan')
    elif config['initial_codec_sha256'] != initial['sha256'] or type(config['initial_model']) is not dict:
        raise ValueError('initial model mismatch')


def validate(record):
    """Validate bounded record shape; referenced bytes need separate verification."""
    _dump(record, MAX_RECORD)
    fields = {'schema', 'room_id', 'game_id', 'job_id', 'codec', 'environment', 'config',
              'initial', 'phase', 'revision', 'episode', 'checkpoint', 'failure', 'model', 'report'}
    if type(record) is not dict or set(record) != fields or record['schema'] != SCHEMA:
        raise ValueError('invalid job record')
    for k in ('room_id', 'game_id', 'job_id'):
        _id(record[k])
    if record['codec'] != tc.SCHEMA or type(record['environment']) is not dict:
        raise ValueError('invalid codec or environment')
    env = record['environment']
    tc._validate_environment(env)
    if record['initial'] is not None:
        _ref(record['initial'], 'initial_model', record)
    _config(record['config'], record['initial'])
    identity = env['content_identity']
    if (record['config']['content_identity'] != identity or
            record['config']['preset_id'] != identity.get('preset_id')):
        raise ValueError('configuration content identity mismatch')
    try:
        tc.model_class(identity)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('unsupported content identity') from exc
    if record['phase'] not in PHASES or type(record['revision']) is not int or record['revision'] < 0:
        raise ValueError('invalid phase or revision')
    ep = record['episode']
    if type(ep) is not int or not 0 <= ep <= record['config']['episodes']:
        raise ValueError('invalid episode')
    if (record['checkpoint'] is None) != (ep == 0):
        raise ValueError('checkpoint boundary missing')
    if ep:
        _ref(record['checkpoint'], 'checkpoint', record)
    if record['phase'] == 'created' and (ep or record['revision']):
        raise ValueError('invalid created job')
    if record['phase'] == 'failed':
        f = record['failure']
        if type(f) is not dict or set(f) != {'type', 'message', 'phase'} or any(type(v) is not str or not v or len(v) > 4096 for v in f.values()):
            raise ValueError('failure reason required')
    elif record['failure'] is not None:
        raise ValueError('unexpected failure')
    if record['phase'] == 'completed':
        if ep != record['config']['episodes']:
            raise ValueError('incomplete episodes')
        _ref(record['model'], 'model', record)
        _ref(record['report'], 'report', record)
    elif record['model'] is not None or record['report'] is not None:
        raise ValueError('unexpected result')
    refs = [record[k]['ref'] for k in ('initial', 'checkpoint', 'model', 'report') if record[k] is not None]
    if len(set(refs)) != len(refs):
        raise ValueError('payload references must be distinct')
    return record


def encode(record):
    validate(record)
    return _dump(record, MAX_RECORD)


def decode(data):
    record = _loads(data, MAX_RECORD)
    validate(record)
    return record


def create(*, room_id, game_id, job_id, environment, config, initial=None, initial_bytes=None):
    if initial is not None:
        _ref(initial, 'initial_model', dict(room_id=room_id, game_id=game_id, job_id=job_id))
        _bytes(initial, initial_bytes, 'initial_model')
        model = tc.decode_model(initial_bytes, environment['content_identity'])
        if _model_identity(model) != config['initial_model']:
            raise ValueError('initial model identity mismatch')
    elif initial_bytes is not None:
        raise ValueError('unexpected initial bytes')
    r = dict(schema=SCHEMA, room_id=room_id, game_id=game_id, job_id=job_id,
             codec=tc.SCHEMA, environment=environment, config=config, initial=initial,
             phase='created', revision=0, episode=0, checkpoint=None, failure=None, model=None, report=None)
    return decode(encode(r))


def _next(record, phase, **changes):
    validate(record)
    result = copy.deepcopy(record)
    result.update(changes, phase=phase, revision=record['revision'] + 1)
    validate(result)
    return result


def verify_initial(record, data):
    """Recheck the original model after loading a persisted record."""
    validate(record)
    if record['initial'] is None:
        if data is not None:
            raise ValueError('unexpected initial model')
        return
    _bytes(record['initial'], data, 'initial_model')
    model = tc.decode_model(data, record['environment']['content_identity'])
    if _model_identity(model) != record['config']['initial_model']:
        raise ValueError('initial model identity mismatch')


def start(record):
    if record['phase'] != 'created':
        raise ValueError('job is not new')
    return _next(record, 'running')


def verify_checkpoint(record, ref, data):
    return _verify_checkpoint(record, ref, data, tc.decode)


def _verify_checkpoint(record, ref, data, decoder):
    _ref(ref, 'checkpoint', record)
    _bytes(ref, data, 'checkpoint')
    state, model = decoder(data, record['environment'])
    required = {'config', 'next_episode', 'baseline', 'history', 'episode_traces', 'before', 'random', 'simple'}
    if type(state) is not dict or set(state) != required or _dump(state.get('config'), MAX_RECORD) != _dump(record['config'], MAX_RECORD):
        raise ValueError('checkpoint configuration mismatch')
    episode = state.get('next_episode')
    if (type(episode) is not int or not 1 <= episode <= record['config']['episodes'] or
            type(state.get('history')) is not list or len(state['history']) != episode):
        raise ValueError('invalid checkpoint progress')
    history = state['history']
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in history):
        raise ValueError('invalid checkpoint history')
    baseline = history[0]
    for score in history:
        baseline = .85 * baseline + .15 * score
    if (type(state['baseline']) not in (int, float) or state['baseline'] != baseline or
            type(state['episode_traces']) is not list or
            len(state['episode_traces']) != (episode if record['config']['record_traces'] else 0)):
        raise ValueError('invalid checkpoint state')
    _checkpoint_content(state, record['config'], episode)
    return episode, model


def commit_checkpoint(record, ref, data):
    return _commit_checkpoint(record, ref, data, tc.decode)


def _commit_checkpoint(record, ref, data, decoder):
    validate(record)
    if record['phase'] != 'running':
        raise ValueError('job is not running')
    episode, _ = _verify_checkpoint(record, ref, data, decoder)
    if episode == record['episode'] and ref == record['checkpoint']:
        return copy.deepcopy(record)
    if record['checkpoint'] is not None and ref['ref'] == record['checkpoint']['ref']:
        raise ValueError('checkpoint reference reused')
    if episode != record['episode'] + 1:
        raise ValueError('checkpoint progress conflict')
    return _next(record, 'running', episode=episode, checkpoint=copy.deepcopy(ref))


def fail(record, failure):
    if record['phase'] != 'running':
        raise ValueError('job is not running')
    failure = copy.deepcopy(failure)
    if type(failure) is dict and failure.get('message') == '':
        failure['message'] = '(empty exception message)'
    return _next(record, 'failed', failure=failure)


def cold_start(record, checkpoint_bytes=None):
    """Return an observational view only; never write, rerun, or claim completion."""
    validate(record)
    phase = 'interrupted' if record['phase'] == 'running' else record['phase']
    reason = 'no_checkpoint' if record['checkpoint'] is None else 'checkpoint_not_verified'
    if record['checkpoint'] is not None and checkpoint_bytes is not None:
        ep, _ = _verify_checkpoint(record, record['checkpoint'], checkpoint_bytes, tc._decode_archive)
        if ep != record['episode']:
            raise ValueError('checkpoint progress mismatch')
        reason = 'checkpoint_verified'
    return dict(phase=phase, episode=record['episode'], recovery=reason,
                failure=copy.deepcopy(record['failure']))


def resume(record, checkpoint_bytes, *, initial_bytes=None):
    """Explicitly resume only from an independently verified committed boundary."""
    return _resume(record, checkpoint_bytes, initial_bytes=initial_bytes, decoder=tc.decode)


def _resume(record, checkpoint_bytes, *, initial_bytes, decoder):
    validate(record)
    if record['phase'] not in ('running', 'interrupted', 'failed') or record['checkpoint'] is None:
        raise ValueError('no resumable checkpoint')
    verify_initial(record, initial_bytes)
    ep, _ = _verify_checkpoint(record, record['checkpoint'], checkpoint_bytes, decoder)
    if ep != record['episode']:
        raise ValueError('checkpoint progress mismatch')
    return _next(record, 'running', failure=None)


def _event_control(config, name):
    policy = config['event_policy']
    if name in ('random', 'simple') and policy == 'network':
        policy = 'uniform'
    adapter = ('engine classified uniform'
               if policy == 'uniform' and config['preset_id'] in ('chrono-stories-practice-v1', tc.RULES_PRESET, tc.UNIFIED_PRESET)
               else None)
    return policy, adapter


def _checkpoint_content(state, config, episode):
    identity = config['content_identity']
    expected_before = (config['initial_model'] if config['initial_model'] is not None else
                       _model_identity(tc.model_class(identity)(config['seed'] + 100)))
    plan = config['seed_plan']
    for name in ('before', 'random', 'simple'):
        group = state[name]
        if type(group) is not dict or group.get('model') != (expected_before if name == 'before' else None):
            raise ValueError('checkpoint model identity mismatch')
        policy, adapter = _event_control(config, name)
        if (group.get('effective_event_policy') != policy or
                'event_control_adapter' not in group or group['event_control_adapter'] != adapter):
            raise ValueError('checkpoint event control mismatch')
        samples = group.get('samples')
        if type(samples) is not list or len(samples) != len(plan['evaluation_game']):
            raise ValueError('checkpoint sample mismatch')
        for i, sample in enumerate(samples):
            if (type(sample) is not dict or sample.get('content_identity') != identity or
                    type(sample.get('seed')) is not int or sample['seed'] != plan['evaluation_game'][i] or
                    type(sample.get('policy_seed')) is not int or sample['policy_seed'] != plan['evaluation_policy'][i]):
                raise ValueError('checkpoint sample attribution mismatch')
    _traces(state['episode_traces'], state['history'], config, episode)


def _trace_step_shape(step):
    # Successful engine._trace_step shape; this does not establish provenance.
    fields = {'index', 'turn', 'stage', 'kind', 'description', 'before', 'after', 'logs',
              'included_in_trajectory', 'used_for_training', 'execution_succeeded',
              'decision_source', 'proposal', 'executed'}
    if type(step) is not dict:
        raise ValueError('trace step shape mismatch')
    kind, source = step.get('kind'), step.get('decision_source')
    if source == 'fallback':
        fields.add('proposal_source')
    if (set(step) != fields or type(step['stage']) is not str or not step['stage'] or
            type(kind) is not str or type(step['description']) is not str or
            type(step['logs']) is not list or any(type(line) is not str for line in step['logs']) or
            type(source) is not str):
        raise ValueError('trace step shape mismatch')
    proposal, executed = step['proposal'], step['executed']

    def shaped(value, types):
        return (type(value) is dict and set(value) == set(types) and
                all(type(value[k]) is t for k, t in types.items()))

    valid = False
    if kind == 'event':
        if source == 'automatic_event':
            valid = proposal is None and executed is None
        elif source in ('first', 'uniform', 'model_event'):
            shape = {'index': int, 'label': str}
            valid = shaped(proposal, shape) and shaped(executed, shape) and proposal == executed
    elif kind == 'facility':
        valid = source == 'facility_recommend' and proposal is None and executed == {'action': 'recommend'}
    elif kind == 'source_decision':
        valid = (source == 'source_policy' and proposal is None and
                 shaped(executed, {'turn': int, 'source': str}) and executed['source'] == 'gamewith')
    elif kind == 'skill':
        shape = {'skill': str, 'buy': bool}
        valid = (source in ('uniform', 'model_skill') and shaped(proposal, shape) and
                 shaped(executed, shape) and proposal == executed)
    elif kind == 'finish':
        valid = source == 'deterministic' and proposal is None and executed == {'action': 'finish'}
    elif kind == 'action':
        valid = (source in ('deterministic', 'uniform', 'model_action', 'fallback') and
                 shaped(proposal, {'action': int}) and type(executed) is dict and
                 set(executed) == {'action', 'race_id'} and type(executed['action']) is int and
                 (executed['race_id'] is None or type(executed['race_id']) is str))
        if source == 'fallback':
            valid = valid and step['proposal_source'] in ('deterministic', 'uniform', 'model_action')
    if not valid:
        raise ValueError('trace step decision mismatch')


def _traces(traces, history, config, episode):
    plan = config['seed_plan']
    if type(traces) is not list or len(traces) != (episode if config['record_traces'] else 0):
        raise ValueError('trace count mismatch')
    fields = {'episode', 'seed', 'policy_seed', 'model_updates_before', 'updates_scope', 'status',
              'failure_reason', 'initial_logs', 'result', 'steps'}
    for i, trace in enumerate(traces):
        if (type(trace) is not dict or set(trace) != fields or
                type(trace['episode']) is not int or trace['episode'] != i + 1 or
                type(trace['seed']) is not int or trace['seed'] != plan['training_game'][i] or
                type(trace['policy_seed']) is not int or trace['policy_seed'] != plan['training_policy'][i] or
                type(trace['model_updates_before']) is not int or trace['model_updates_before'] != i or
                trace['updates_scope'] != UPDATE_SCOPE or trace['status'] != 'complete' or
                type(trace['initial_logs']) is not list or
                any(type(line) is not str for line in trace['initial_logs']) or type(trace['result']) is not dict or
                trace['result'].get('score') != history[i] or
                type(trace['steps']) is not list or not trace['steps']):
            raise ValueError('trace attribution mismatch')
        final = trace['result'].get('final_state')
        if (type(final) is not dict or final.get('done') is not True or
                type(final.get('failed')) is not bool or
                trace['failure_reason'] != ('\u7ec3\u4e60\u76ee\u6807\u6216\u8d44\u683c\u5931\u8d25' if final['failed'] else None) or
                type(trace['steps'][0]) is not dict or
                type(trace['steps'][0].get('before')) is not dict or
                trace['steps'][0]['before'].get('turn') != 1 or
                trace['result'].get('goal_results') != final.get('goal_results') or
                type(trace['steps'][-1]) is not dict or trace['steps'][-1].get('after') != final):
            raise ValueError('trace final state mismatch')
        for j, step in enumerate(trace['steps']):
            _trace_step_shape(step)
            if (type(step) is not dict or type(step.get('index')) is not int or step['index'] != j + 1 or
                    type(step.get('before')) is not dict or type(step.get('after')) is not dict or
                    type(step.get('turn')) is not int or step['turn'] != step['before'].get('turn') or
                    step['before'].get('done') is not False or type(step['after'].get('done')) is not bool or
                    (j and step['before'] != trace['steps'][j-1]['after']) or
                    type(step['after'].get('turn')) is not int or
                    step['after']['turn'] not in (step['turn'], step['turn'] + 1) or
                    (j < len(trace['steps']) - 1 and step['after']['done']) or
                    type(step.get('included_in_trajectory')) is not bool or
                    step.get('used_for_training') is not step['included_in_trajectory'] or
                    step.get('execution_succeeded') is not True):
                raise ValueError('trace step mismatch')


def _report(report, state, config, output):
    """Check train_demo's data contract, not provenance or execution of training."""
    fields = {'seed', 'affinity', 'episodes', 'seconds', 'random', 'simple', 'before', 'after',
              'history', 'episode_traces', 'updates_scope', 'evaluation', 'explanation', 'event_policy', 'note'}
    if type(report) is not dict or set(report) != fields:
        raise ValueError('report content shape mismatch')
    # Reject non-finite numbers anywhere, including nested trace data.
    _dump(report, MAX_REPORT)
    note = report['note']
    from train_demo import UNIFIED_REPORT_NOTE
    valid_note = type(note) is str and (note == UNIFIED_REPORT_NOTE if config['preset_id'] == tc.UNIFIED_PRESET
                                       else note == RULES_REPORT_NOTE if config['preset_id'] == tc.RULES_PRESET
                                       else note.startswith(WEIGHT_NOTICE))
    if (any(type(report[k]) is not type(config[k]) or report[k] != config[k]
            for k in ('seed', 'affinity', 'episodes', 'event_policy')) or
            type(report['seconds']) not in (int, float) or not 0 <= report['seconds'] <= 1e9 or
            report['updates_scope'] != UPDATE_SCOPE or report['explanation'] != EXPLANATION or
            not valid_note or
            report['history'] != state['history'] or
            report['episode_traces'] != json.loads(json.dumps(state['episode_traces'], allow_nan=False))):
        raise ValueError('report content mismatch')
    plan = config['seed_plan']
    evaluation = report['evaluation']
    ev_fields = {'seed_sets', 'paired', 'model_initialization_seed', 'model_initialization_note',
                 'action_budget', 'content', 'content_identity', 'requested_event_policy', 'control_event_policy_note'}
    is_new = config['initial_model'] is None
    if (type(evaluation) is not dict or set(evaluation) != ev_fields or evaluation['seed_sets'] != plan or
            evaluation['model_initialization_seed'] != (config['seed'] + 100 if is_new else None) or
            evaluation['model_initialization_note'] != ('new ' + tc.model_class(config['content_identity']).__name__ if is_new else 'existing model origin unknown') or
            evaluation['requested_event_policy'] != config['event_policy'] or
            evaluation['action_budget'] != 'run until game.done; no numeric action cap; same engine rule for all groups' or
            evaluation['content'] != 'per-sample content_identity' or
            evaluation['content_identity'] != config['content_identity'] or
            evaluation['control_event_policy_note'] != ('network without model uses uniform' if config['event_policy'] == 'network' else 'same requested event policy')):
        raise ValueError('report evaluation mismatch')
    group_fields = {'mean', 'practice_finished', 'goals_passed', 'episodes', 'failure_rate',
                    'score_distribution', 'effective_event_policy', 'model', 'samples', 'event_control_adapter'}
    sample_fields = {'seed', 'policy_seed', 'score', 'failed', 'practice_finished', 'goals_passed', 'score_coverage', 'content_identity'}
    coverage_fields = {'unknown', 'missing_aptitudes', 'chain_conflicts', 'unverified_details',
                       'ordinary_complete', 'raw_members_complete', 'fully_verified', 'unique_status', 'note'}
    for name in ('before', 'after', 'random', 'simple'):
        group = report[name]
        if type(group) is not dict or set(group) != group_fields:
            raise ValueError('report group shape mismatch')
        if name != 'after' and group != state[name]:
            raise ValueError('report checkpoint evaluation mismatch')
        expected_model = _model_identity(output) if name == 'after' else (None if name in ('random', 'simple') else state['before']['model'])
        policy, adapter = _event_control(config, name)
        samples = group['samples']
        if (group['event_control_adapter'] != adapter or group['model'] != expected_model or group['effective_event_policy'] != policy or
                type(samples) is not list or len(samples) != len(plan['evaluation_game'])):
            raise ValueError('report group mismatch')
        for i, sample in enumerate(samples):
            if (type(sample) is not dict or set(sample) != sample_fields or
                    type(sample['seed']) is not int or sample['seed'] != plan['evaluation_game'][i] or
                    type(sample['policy_seed']) is not int or sample['policy_seed'] != plan['evaluation_policy'][i] or
                    type(sample['score']) not in (int, float) or not 0 <= sample['score'] <= 1e9 or
                    any(type(sample[k]) is not bool for k in ('failed', 'practice_finished', 'goals_passed')) or
                    sample['practice_finished'] is not True or
                    sample['content_identity'] != config['content_identity'] or
                    type(sample['score_coverage']) is not dict or set(sample['score_coverage']) != coverage_fields):
                raise ValueError('report sample mismatch')
            coverage = sample['score_coverage']
            if (type(coverage['unknown']) is not list or any(type(coverage[k]) is not dict for k in ('missing_aptitudes', 'chain_conflicts', 'unverified_details')) or
                    any(coverage[k] is not None and type(coverage[k]) is not bool for k in ('ordinary_complete', 'raw_members_complete', 'fully_verified')) or
                    type(coverage['unique_status']) is not str or type(coverage['note']) is not str):
                raise ValueError('report coverage mismatch')
        scores = [s['score'] for s in samples]
        expected = dict(mean=round(statistics.mean(scores), 1), practice_finished=sum(s['practice_finished'] for s in samples),
                        goals_passed=sum(s['goals_passed'] for s in samples), episodes=len(samples),
                        failure_rate=sum(s['failed'] for s in samples) / len(samples),
                        score_distribution=dict(min=min(scores), median=statistics.median(scores), max=max(scores)))
        if any(type(group[k]) is bool or group[k] != v for k, v in expected.items()):
            raise ValueError('report summary mismatch')
    if evaluation['paired'] != _paired_report(report['before'], report['after'], report['random'], report['simple']):
        raise ValueError('report paired mismatch')
    _traces(report['episode_traces'], report['history'], config, config['episodes'])


def complete(record, *, checkpoint_bytes, model_ref, model_bytes, report_ref, report_bytes, initial_bytes=None):
    """Verify final checkpoint, output model and report envelope before completion.

    report_bytes is JSON {schema:'training-job-report/v1', room_id, game_id,
    job_id, model_sha256, report:<train_demo report>}; model bytes use the
    identity-selected v3/v4/v5 codec. The caller must authenticate the trusted local training
    execution chain and fetch bytes using the full reference and owner. Hashes
    and internal consistency alone do not establish provenance or execution.
    """
    return _complete(record, checkpoint_bytes=checkpoint_bytes, model_ref=model_ref, model_bytes=model_bytes,
                     report_ref=report_ref, report_bytes=report_bytes, initial_bytes=initial_bytes, decoder=tc.decode)


def _complete(record, *, checkpoint_bytes, model_ref, model_bytes, report_ref, report_bytes, initial_bytes, decoder):
    validate(record)
    if record['phase'] != 'running' or record['episode'] != record['config']['episodes']:
        raise ValueError('job has not reached final checkpoint')
    verify_initial(record, initial_bytes)
    ep, model = _verify_checkpoint(record, record['checkpoint'], checkpoint_bytes, decoder)
    if ep != record['episode']:
        raise ValueError('checkpoint progress mismatch')
    _ref(model_ref, 'model', record)
    _bytes(model_ref, model_bytes, 'model')
    output = tc.decode_model(model_bytes, record['environment']['content_identity'])
    if tc.encode_model(model, record['environment']['content_identity']) != tc.encode_model(output, record['environment']['content_identity']):
        raise ValueError('output model differs from final checkpoint')
    _ref(report_ref, 'report', record)
    _bytes(report_ref, report_bytes, 'report')
    envelope = _loads(report_bytes, MAX_REPORT)
    if (type(envelope) is not dict or set(envelope) != {'schema', 'room_id', 'game_id', 'job_id', 'model_sha256', 'report'} or
            envelope['schema'] != 'training-job-report/v1' or
            any(envelope[k] != record[k] for k in ('room_id', 'game_id', 'job_id')) or
            envelope['model_sha256'] != model_ref['sha256']):
        raise ValueError('report binding mismatch')
    report = envelope['report']
    state, _ = decoder(checkpoint_bytes, record['environment'])
    _report(report, state, record['config'], output)
    if (type(report) is not dict or report.get('episodes') != ep or
            report.get('seed') != record['config']['seed'] or report.get('affinity') != record['config']['affinity'] or
            report.get('event_policy') != record['config']['event_policy'] or
            type(report.get('after')) is not dict or report['after'].get('model') != _model_identity(output) or
            type(report.get('evaluation')) is not dict or report['evaluation'].get('seed_sets') != record['config']['seed_plan'] or
            type(report.get('history')) is not list or _dump(report['history'], MAX_REPORT) != _dump(state['history'], MAX_REPORT)):
        raise ValueError('report content mismatch')
    return _next(record, 'completed', model=copy.deepcopy(model_ref), report=copy.deepcopy(report_ref))
