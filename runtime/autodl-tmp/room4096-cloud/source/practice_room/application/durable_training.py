"""V3 offline durable training, with episode-boundary commits."""
import copy
import hashlib
import json
import secrets

from train_demo import train_demo, _model_identity, _seed_plan
from practice_room.policies import training_checkpoint as tc
from practice_room.application import training_blob_store as blobs, training_job_record as job
from practice_room.application.errors import TrainingBusy

_ABANDONED_FAILURE = dict(job.ABANDONED_FAILURE)


def _id():
    return secrets.token_urlsafe(24)


def _binding(record):
    return {k: record[k] for k in ('room_id', 'game_id', 'job_id', 'environment', 'config')}


def validate_cancel(previous, candidate, item, records, pending):
    """A cancellation reserves only an unused ID; it is not a training job."""
    from practice_room.application.durable import _json, _model_record
    from practice_room.application.room_record import snapshot_room, decode_room_record
    from practice_room.application.training import _training_id
    from practice_room.core.restore import capture_practice
    ident = item.request_id
    _training_id(ident)
    if (previous is None or pending is not None or ident in records or
            ident in previous.training_jobs or item.kind != 'training-cancel' or
            item.game_id != previous.game_id or item.journal or
            item.request != b'cancel-training' or
            item.result != _json(dict(job_id=ident, status='cancelled'))):
        raise ValueError('invalid training cancellation')
    expected = decode_room_record(snapshot_room(previous))
    expected['training_jobs'][ident] = 'cancelled'
    if (decode_room_record(snapshot_room(candidate)) != expected or
            _model_record(candidate) != _model_record(previous) or
            capture_practice(candidate.game, game_id=candidate.game_id) !=
            capture_practice(previous.game, game_id=previous.game_id)):
        raise ValueError('training cancellation changed room context')


def _cancel_unknown(owner, ident):
    from practice_room.application.durable import _clone, _json
    if owner.pending is not None:
        raise TrainingBusy('unresolved room operation')
    owner.room._require_no_unresolved_evolution_locked()
    candidate = _clone(owner.room)
    candidate.training_jobs[ident] = 'cancelled'
    response = dict(job_id=ident, status='cancelled')
    owner._commit(candidate, owner._items, 'training-cancel', b'cancel-training',
                  _json(response), ident)
    # _commit installs the candidate only after the strict transaction returns.
    return response


def _room_report(report, recorded):
    if not recorded:
        return report
    projection = {k: copy.deepcopy(v) for k, v in report.items() if k != 'episode_traces'}
    projection['episode_traces'] = []
    projection['trace_storage'] = 'authenticated_training_blob'
    projection['stored_episode_summaries'] = [dict(
        episode=trace.get('episode'), seed=trace.get('seed'), policy_seed=trace.get('policy_seed'),
        status=trace.get('status'), model_updates_before=trace.get('model_updates_before'),
        result={k: v for k, v in (trace.get('result') if isinstance(trace.get('result'), dict) else {}).items()
                if k in ('score', 'fans_estimate', 'fans_complete', 'all_goal_results_passed')
                and (v is None or type(v) in (int, float, bool, str))})
        for trace in report['episode_traces']]
    return projection


def authenticate_history(owner, store, tx, items):
    """Authenticate every mixed row and require a Room seal after every batch."""
    from practice_room.application.durable import _ledger_extend
    import hashlib as _hashlib
    ledger = _hashlib.sha256(b'durable-room-history-v1')
    records, stages, pending_finals, origins = {}, [], [], {}
    payload_sequences = {row.sequence for row in store._read_many(
        'SELECT c.* FROM commits c WHERE EXISTS (SELECT 1 FROM payloads p WHERE p.sequence=c.sequence)', ())}
    if payload_sequences != {item.sequence for item in items if item.kind == blobs.STAGE}:
        raise ValueError('training payloads attached to invalid history row')
    lifecycle = None
    room = None
    room_rows = []
    for i, item in enumerate(items):
        if item.sequence != i + 1:
            raise ValueError('noncontiguous history')
        if item.kind == blobs.STAGE:
            body = blobs._open(item.checkpoint, owner.key)
            if (type(body) is not dict or body.get('format') != blobs.STAGE or
                    body.get('commit_id') != item.commit_id or item.journal or
                    item.request_id != item.commit_id or item.request or item.result):
                raise ValueError('invalid stage')
            stages.append((item, body))
        elif item.kind == blobs.FINAL_V2:
            body = blobs._open(item.checkpoint, owner.key)
            record = body.get('record') if type(body) is dict else None
            if type(record) is not dict:
                raise ValueError('invalid final')
            binding = _binding(record)
            if binding['room_id'] != owner.room_id:
                raise ValueError('wrong training room')
            previous = records.get(record['job_id'])
            if previous is None:
                if room is None or record['game_id'] != room.game_id:
                    raise ValueError('training origin game mismatch')
                if record['job_id'] in room.training_jobs:
                    raise ValueError('training job id already reserved')
                origins[record['job_id']] = room
            if body.get('previous_final') != (previous[0] if previous else None):
                raise ValueError('latest job final conflict')
            if any(store.get(record[field]['ref']).sequence >= item.sequence
                   for field in blobs._FIELDS if record[field] is not None):
                raise ValueError('training payload must precede final')
            if pending_finals and pending_finals[0]['job_id'] != record['job_id']:
                raise ValueError('mixed job batch')
            if previous is None and any(r['phase'] in ('created', 'running', 'interrupted') for _, r in records.values()):
                raise ValueError('multiple reserved jobs')
            checked = tx.authenticate(commit_id=item.commit_id, key=owner.key, **binding)
            if checked != record:
                raise ValueError('invalid authenticated final')
            if (body['transition'] == 'fail' and record['failure'] is not None and
                    record['failure']['type'] == 'UserAbandonedTraining' and
                    (record['checkpoint'] is not None or record['failure'] != _ABANDONED_FAILURE)):
                raise ValueError('invalid empty-checkpoint abandonment')
            records[record['job_id']] = (item.commit_id, record)
            pending_finals.append(record)
        elif item.kind in ('create', 'operation', 'operation-result', 'training-room', 'training-cancel'):
            if item.kind == 'training-room':
                if not pending_finals or not room_rows or lifecycle[0] is not None:
                    raise ValueError('orphan training room checkpoint')
                for stage, body in stages:
                    matches = [r for r in pending_finals if _binding(r) == body.get('binding') and
                               any(r[k] == body.get('reference') for k in blobs._FIELDS)]
                    if not matches or stage.game_id != matches[0]['game_id']:
                        raise ValueError('orphan or wrong-owner training payload')
                    tx.read(record=matches[0], reference=body['reference'], key=owner.key)
                if item.request != b'training' or item.result != b'committed':
                    raise ValueError('invalid training room binding')
                batch_last = pending_finals[-1]
                stages, pending_finals = [], []
            elif item.kind == 'training-cancel':
                if stages or pending_finals or lifecycle is None:
                    raise ValueError('invalid training cancellation position')
            else:
                if stages or pending_finals:
                    raise ValueError('training batch missing room checkpoint')
                if any(r['phase'] in ('created', 'running', 'interrupted') for _, r in records.values()) and item.kind != 'create':
                    raise ValueError('operation changed reserved training context')
                lifecycle = owner._validate_operations((item,), index=lifecycle, return_index=True,
                    configuration_version=owner.configuration_version)
            previous_room = room
            room = owner._restore(items[:i + 1], ledger_digest=ledger.hexdigest())
            room_rows.append(item)
            if previous_room is not None and any(
                    value == 'cancelled' and room.training_jobs.get(ident) != 'cancelled'
                    for ident, value in previous_room.training_jobs.items()):
                raise ValueError('training cancellation was removed or changed')
            if previous_room is not None and item.kind != 'training-cancel' and any(
                    value == 'cancelled' and previous_room.training_jobs.get(ident) != 'cancelled'
                    for ident, value in room.training_jobs.items()):
                raise ValueError('training cancellation requires its own record')
            if item.kind == 'training-cancel':
                validate_cancel(previous_room, room, item, records, lifecycle[0])
            if item.kind == 'training-room':
                latest = batch_last
                if latest['game_id'] != room.game_id:
                    raise ValueError('training game mismatch')
                if latest['phase'] != 'completed':
                    from practice_room.application.room_record import snapshot_room
                    from practice_room.application.durable import _model_record
                    from practice_room.core.restore import capture_practice
                    if (snapshot_room(room) != snapshot_room(previous_room) or
                            _model_record(room) != _model_record(previous_room) or
                            capture_practice(room.game, game_id=room.game_id) != capture_practice(previous_room.game, game_id=previous_room.game_id)):
                        raise ValueError('training context changed')
                    origin = origins[latest['job_id']]
                    if (room.game_id != origin.game_id or room.state_revision != origin.state_revision or
                            capture_practice(room.game, game_id=room.game_id) != capture_practice(origin.game, game_id=origin.game_id)):
                        raise ValueError('training origin context changed')
                    if tc.encode_model(room.model, room.game.content_identity) != tx.read(record=latest, reference=latest['initial'], key=owner.key):
                        raise ValueError('training initial model mismatch')
                if latest['phase'] == 'completed':
                    from practice_room.core.restore import capture_practice
                    if (room.state_revision != previous_room.state_revision + 1 or
                            capture_practice(room.game, game_id=room.game_id) != capture_practice(previous_room.game, game_id=previous_room.game_id) or
                            room.journal.export_parts() != previous_room.journal.export_parts()):
                        raise ValueError('completion changed game context')
                    model_bytes = tx.read(record=latest, reference=latest['model'], key=owner.key)
                    report_bytes = tx.read(record=latest, reference=latest['report'], key=owner.key)
                    report = json.loads(report_bytes)['report']
                    if (tc.encode_model(room.model, room.game.content_identity) != model_bytes or
                            room.report_job_id != latest['job_id'] or
                            room.report != _room_report(report, latest['config']['record_traces'])):
                        raise ValueError('completed Room publication mismatch')
        else:
            raise ValueError('unauthenticated history kind')
        _ledger_extend(ledger, item)
    if stages or pending_finals or not room_rows or items[-1].kind not in ('create', 'operation', 'operation-result', 'training-room', 'training-cancel'):
        raise ValueError('unsealed training history')
    return room, items, lifecycle, records


def _publish(owner, previous, transition, staged, build, candidate=None):
    """Commit stages, typed final and Room seal as one outer transaction."""
    from practice_room.application.durable import _ledger_extend, CommitUncertain
    if owner.pending is not None:
        raise TrainingBusy('unresolved room operation')
    old_final, old_record = previous if previous else (None, None)
    cid = _id()
    def transaction(store, tx):
        seq = owner.sequence
        refs = {}
        for name, kind, data, record_for_binding in staged:
            ref = _id()
            refs[name] = tx.stage(record=record_for_binding, kind=kind, ref=ref,
                                  data=data, key=owner.key, expected=seq)
            seq += 1
        record = build(refs)
        current = owner._training_records.get(record['job_id'])
        if current != previous:
            raise ValueError('latest job final changed')
        tx.final(record=record, commit_id=cid, key=owner.key, expected=seq,
                 previous_final=old_final, expected_revision=old_record['revision'] if old_record else None,
                 transition=transition)
        new_items = store.history(after=owner.sequence)
        ledger = owner._ledger_prefix.copy()
        for item in new_items:
            _ledger_extend(ledger, item)
        base = (*owner._items, *new_items)
        proposed, lifecycle, installed, new_ledger = owner._prepare_commit(
            candidate or owner.room, base, 'training-room', b'training', b'committed', ledger=ledger)
        store.commit(expected=len(base), commit_id=proposed.commit_id, game_id=proposed.game_id,
                     checkpoint=proposed.checkpoint, journal=proposed.journal, kind=proposed.kind,
                     request_id=proposed.request_id, request=proposed.request, result=proposed.result)
        return record, proposed, lifecycle, installed, new_ledger, (*base, proposed)
    try:
        values, lease = blobs.strict_training_transaction(owner.store, owner._lease, transaction)
    except BaseException as exc:
        owner.stopped = True
        raise CommitUncertain(cid, 'reopen_required') from exc
    record, proposed, lifecycle, installed, ledger, items = values
    owner.room, owner.sequence, owner._lease = installed, proposed.sequence, lease
    owner._items, owner._ledger_prefix, owner._lifecycle = items, ledger, lifecycle
    owner._training_records[record['job_id']] = (cid, record)
    owner._last_training_job = record['job_id']
    return record


def _read(owner, record, reference):
    if reference is None:
        return None
    def read(store, tx):
        return tx.read(record=record, reference=reference, key=owner.key)
    try:
        result, owner._lease = blobs.strict_training_transaction(owner.store, owner._lease, read)
        return result
    except BaseException:
        owner.stopped = True
        raise


def decorate(owner, response):
    if type(response) is dict and type(response.get('report')) is dict:
        ident = response.get('report_job_id')
        if ident in owner._training_records:
            recorded = owner._training_records[ident][1]['config']['record_traces']
            response['report']['trace_recording'] = 'recorded' if recorded else 'not_recorded'
            if recorded:
                response['report']['episode_summaries'] = response['report'].pop('stored_episode_summaries')
    return response


def status(owner):
    if owner._training_active:
        ident = owner._training_active
    elif owner._training_records:
        ident = owner._last_training_job
    else:
        return owner.room.training_status()
    record = owner._training_records[ident][1]
    phase = record['phase']
    if phase == 'running' and owner._training_active != ident:
        phase = 'interrupted'
    return dict(job_id=ident, status=phase, phase=phase, episode=record['episode'] or None,
                episodes=record['config']['episodes'], elapsed_seconds=0.0,
                error=record['failure']['message'] if record['failure'] else None,
                failed_phase=record['failure']['phase'] if record['failure'] else None,
                recovery=_recovery(record),
                record_traces=record['config']['record_traces'])


def _recovery(record):
    if (record['phase'] == 'failed' and record['checkpoint'] is None and
            record['failure']['type'] == 'UserAbandonedTraining'):
        return 'abandoned'
    return 'checkpoint_available' if record['checkpoint'] else 'no_checkpoint'


def _abandon_empty(owner, ident):
    previous = owner._training_records.get(ident)
    if previous is None or previous[1]['checkpoint'] is not None:
        raise ValueError('abandon requires a known interrupted job without a checkpoint')
    record = previous[1]
    # Terminal no-checkpoint failures already release the Room. Repeated requests
    # only return that original outcome, including after another task has started.
    if record['phase'] != 'failed':
        if record['phase'] != 'running':
            raise ValueError('job is not an interrupted empty-checkpoint job')
        if owner._training_active is not None or owner.pending is not None:
            raise TrainingBusy('active training or unresolved room operation')
        failed = job.fail(record, _ABANDONED_FAILURE)
        record = _publish(owner, previous, 'fail', [], lambda _: failed)
    return dict(job_id=ident, status=record['phase'], recovery=_recovery(record))


def _new(owner, body):
    if set(body) - {'job_id', 'episodes', 'event_policy', 'record_traces', 'evaluation_seeds', 'evaluation_policy_seeds'}:
        raise ValueError('unsupported training fields')
    if any(owner.token in str(v) for v in body.values()):
        raise ValueError('token must not be included in training request')
    ident = body.get('job_id') or _id()
    from practice_room.application.training import _training_id
    _training_id(ident)
    if ident in owner._training_records or ident in owner.room.training_jobs:
        raise TrainingBusy('job id already used')
    if owner.pending is not None or owner._training_active or any(r['phase'] in ('created', 'running', 'interrupted') for _, r in owner._training_records.values()):
        raise TrainingBusy('training or room operation already pending')
    episodes, policy = body.get('episodes', 40), body.get('event_policy')
    if type(episodes) is not int or not 1 <= episodes <= 200 or policy not in ('first', 'uniform', 'network'):
        raise ValueError('invalid training parameters')
    if type(body.get('record_traces', False)) is not bool:
        raise ValueError('record_traces must be a boolean')
    seed, affinity = owner.room.training_context_locked()
    identity = owner.room.game.content_identity
    preset = identity['preset_id']
    if identity != tc.content_identity(preset):
        raise ValueError('unsupported training content')
    env = tc.environment(preset)
    model_bytes = tc.encode_model(owner.room.model, identity)
    initial_ref = job.reference(_id(), 'initial_model', model_bytes, room_id=owner.room_id,
                                game_id=owner.room.game_id, job_id=ident)
    es, ps = body.get('evaluation_seeds'), body.get('evaluation_policy_seeds')
    config = dict(episodes=episodes, seed=seed, affinity=affinity, event_policy=policy,
                  record_traces=body.get('record_traces', False), evaluation_seeds=es, evaluation_policy_seeds=ps,
                  seed_plan=_seed_plan(seed, episodes, es, ps), initial_model=_model_identity(owner.room.model),
                  initial_codec_sha256=hashlib.sha256(model_bytes).hexdigest(), preset_id=preset,
                  content_identity=identity)
    created = job.create(room_id=owner.room_id, game_id=owner.room.game_id, job_id=ident,
                         environment=env, config=config, initial=initial_ref, initial_bytes=model_bytes)
    # The stage reference must be known before create; stage it directly in the same transaction.
    def transaction(store, tx):
        tx.stage(record=created, kind='initial_model', ref=initial_ref['ref'], data=model_bytes,
                 key=owner.key, expected=owner.sequence)
        fid = _id()
        tx.final(record=created, commit_id=fid, key=owner.key, expected=owner.sequence + 1,
                 previous_final=None, expected_revision=None, transition='create')
        started = job.start(created)
        sid = _id()
        tx.final(record=started, commit_id=sid, key=owner.key, expected=owner.sequence + 2,
                 previous_final=fid, expected_revision=0, transition='start')
        from practice_room.application.durable import _ledger_extend
        extra = store.history(after=owner.sequence)
        ledger = owner._ledger_prefix.copy()
        for item in extra: _ledger_extend(ledger, item)
        base = (*owner._items, *extra)
        proposed, lifecycle, installed, ledger = owner._prepare_commit(owner.room, base, 'training-room', b'training', b'committed', ledger=ledger)
        store.commit(expected=len(base), commit_id=proposed.commit_id, game_id=proposed.game_id,
                     checkpoint=proposed.checkpoint, journal=proposed.journal, kind=proposed.kind,
                     request_id=proposed.request_id, request=proposed.request, result=proposed.result)
        return started, sid, proposed, lifecycle, installed, ledger, (*base, proposed)
    try:
        result, lease = blobs.strict_training_transaction(owner.store, owner._lease, transaction)
    except BaseException as exc:
        from practice_room.application.durable import CommitUncertain
        owner.stopped = True
        raise CommitUncertain(initial_ref['ref'], 'reopen_required') from exc
    started, sid, proposed, lifecycle, installed, ledger, items = result
    owner.room, owner.sequence, owner._lease = installed, proposed.sequence, lease
    owner._items, owner._ledger_prefix, owner._lifecycle = items, ledger, lifecycle
    owner._training_records[ident] = (sid, started)
    owner._last_training_job = ident
    return started


def _origin_room(owner, ident):
    for i, item in enumerate(owner._items):
        if item.kind == blobs.FINAL_V2:
            body = blobs._open(item.checkpoint, owner.key)
            if body['record']['job_id'] == ident and body['transition'] == 'create':
                for j in range(i - 1, -1, -1):
                    if owner._items[j].kind in ('create', 'operation', 'operation-result', 'training-room', 'training-cancel'):
                        return owner._restore(owner._items[:j + 1])
    raise ValueError('training origin unavailable')


def _run(owner, record, resume):
    ident = record['job_id']
    config = record['config']
    with owner.lock:
        initial = _read(owner, record, record['initial'])
        checkpoint = _read(owner, record, record['checkpoint']) if resume else None
        if resume:
            from practice_room.core.restore import capture_practice
            origin = _origin_room(owner, ident)
            if (owner.room.game_id != origin.game_id or owner.room.state_revision != origin.state_revision or
                    capture_practice(owner.room.game, game_id=owner.room.game_id) != capture_practice(origin.game, game_id=origin.game_id) or
                    tc.encode_model(owner.room.model, config['content_identity']) != initial):
                raise TrainingBusy('original training context changed; resume refused')
            prior = owner._training_records[ident]
            resumed = job.resume(record, checkpoint, initial_bytes=initial)
            record = _publish(owner, prior, 'resume', [], lambda _: resumed)
        owner._training_active = ident
        initial_model = tc.decode_model(initial, config['content_identity'])
        expected_revision = owner.room.state_revision
        expected_game = owner.room.game_id
    def ensure_context():
        if (owner.stopped or owner._training_active != ident or owner.pending is not None or
                owner.room.game_id != expected_game or owner.room.state_revision != expected_revision or
                owner.room.game.content_identity != config['content_identity'] or
                tc.encode_model(owner.room.model, config['content_identity']) != initial):
            raise RuntimeError('training context changed')
    def checkpoint_callback(data):
        with owner.lock:
            ensure_context()
            prior = owner._training_records[ident]
            _publish(owner, prior, 'checkpoint', [('checkpoint', 'checkpoint', data, prior[1])],
                     lambda refs: job.commit_checkpoint(prior[1], refs['checkpoint'], data))
    try:
        model, report = train_demo(config['episodes'], config['seed'], config['affinity'], initial_model,
            config['event_policy'], config['record_traces'], config['evaluation_seeds'], config['evaluation_policy_seeds'],
            checkpoint_callback=checkpoint_callback, resume_checkpoint=checkpoint, preset_id=config['preset_id'])
        with owner.lock:
            ensure_context()
            prior = owner._training_records[ident]
            record = prior[1]
            model_data = tc.encode_model(model, config['content_identity'])
            report_data = json.dumps(dict(schema='training-job-report/v1', room_id=record['room_id'],
                game_id=record['game_id'], job_id=ident, model_sha256=hashlib.sha256(model_data).hexdigest(),
                report=report), ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('ascii')
            if len(report_data) > job.MAX_REPORT:
                raise ValueError('training report exceeds durable payload limit; last committed checkpoint is preserved')
            checkpoint_data = _read(owner, record, record['checkpoint'])
            from practice_room.application.durable import _clone
            candidate = _clone(owner.room)
            candidate.model = model
            candidate.report, candidate.report_job_id = _room_report(report, config['record_traces']), ident
            candidate.training_jobs[ident] = 'completed'
            candidate.progress = dict(job_id=ident, status='completed', phase='completed', episode=config['episodes'],
                                      episodes=config['episodes'], elapsed_seconds=0.0, error=None, failed_phase=None)
            candidate.state_revision += 1
            def completed(refs):
                return job.complete(record, checkpoint_bytes=checkpoint_data, model_ref=refs['model'],
                    model_bytes=model_data, report_ref=refs['report'], report_bytes=report_data, initial_bytes=initial)
            _publish(owner, prior, 'complete', [('model', 'model', model_data, record),
                     ('report', 'report', report_data, record)], completed, candidate)
            return decorate(owner, owner.room.state())
    except Exception as exc:
        with owner.lock:
            if not owner.stopped:
                prior = owner._training_records[ident]
                failure = getattr(exc, 'partial_traces', {}).get('failure') or dict(type=type(exc).__name__, message=str(exc), phase='publication')
                failed = job.fail(prior[1], failure)
                _publish(owner, prior, 'fail', [], lambda _: failed)
        raise
    finally:
        with owner.lock:
            owner._training_active = None


def dispatch(owner, route, body):
    if type(body) is not dict:
        raise ValueError('invalid training request')
    with owner.lock:
        if owner.stopped:
            raise RuntimeError('adapter stopped')
        owner._history()
        if route == '/api/training-episode':
            if set(body) not in ({'episode'}, {'job_id', 'episode'}):
                raise ValueError('invalid episode query')
            ident = body.get('job_id', owner.room.report_job_id)
            from practice_room.application.training import episode_trace
            if ident == owner.room.report_job_id and ident not in owner._training_records:
                return episode_trace(owner.room.report, {'episode': body['episode']})
            if ident in owner._training_records:
                record = owner._training_records[ident][1]
                if record['phase'] != 'completed':
                    raise ValueError('training report not found')
                if not record['config']['record_traces']:
                    raise ValueError('episode traces were not recorded in compact mode')
                report = json.loads(_read(owner, record, record['report']))['report']
                return episode_trace(report, {'episode': body['episode']})
            # Older Room records predate typed training blobs. Their original sealed
            # checkpoints retain the report and its owner, even after replacement.
            for i in range(len(owner._items) - 1, -1, -1):
                item = owner._items[i]
                if item.kind not in ('create', 'operation', 'operation-result', 'training-room', 'training-cancel'):
                    continue
                old = owner._restore(owner._items[:i + 1])
                if old.report_job_id == ident:
                    return episode_trace(old.report, {'episode': body['episode']})
            raise ValueError('training report not found')
        if route == '/api/train-resolve':
            abandon = set(body) == {'job_id', 'abandon'} and body['abandon'] is True
            if set(body) != {'job_id'} and not abandon:
                raise ValueError('invalid training query')
            ident = body['job_id']
            from practice_room.application.training import _training_id
            _training_id(ident)
            if abandon:
                return _abandon_empty(owner, ident)
            if ident not in owner._training_records:
                if ident in owner.room.training_jobs:
                    return dict(job_id=ident, status=owner.room.training_jobs[ident])
                return _cancel_unknown(owner, ident)
            record = owner._training_records[ident][1]
            result = status(owner) if ident == owner._last_training_job else dict(job_id=ident, status=record['phase'])
            if _recovery(record) == 'abandoned':
                result['recovery'] = 'abandoned'
            if record['phase'] == 'completed':
                report = json.loads(_read(owner, record, record['report']))['report']
                result['report'] = _room_report(report, record['config']['record_traces'])
                result['report_job_id'] = ident
                result['trace_recording'] = 'recorded' if record['config']['record_traces'] else 'not_recorded'
            return result
        ident = body.get('job_id')
        if ident in owner._training_records:
            if set(body) != {'job_id'} or owner._training_active or any(
                    key != ident and rec['phase'] in ('created', 'running', 'interrupted')
                    for key, (_, rec) in owner._training_records.items()):
                raise TrainingBusy('resume requires the original job id only')
            record = owner._training_records[ident][1]
            if record['phase'] not in ('running', 'interrupted', 'failed'):
                raise ValueError('job is not resumable')
            resume = True
        else:
            record = _new(owner, body)
            resume = False
        owner._training_active = record['job_id']
    try:
        return _run(owner, record, resume)
    finally:
        with owner.lock:
            owner._training_active = None
