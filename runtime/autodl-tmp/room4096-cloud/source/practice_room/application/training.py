"""Training job lifecycle; computation runs outside the shared session lock."""

from __future__ import annotations

import copy
import re
import secrets
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Protocol

from train_demo import TinyPolicy, _model_identity, _seed_plan, train_demo, training_progress
from practice_room.policies import training_checkpoint as tc

from .errors import TrainingBusy
from .transaction import validate_response


class TrainingSession(Protocol):
    """Session state that training may read or publish under the room lock."""

    lock: AbstractContextManager
    model: TinyPolicy
    report: dict | None
    report_job_id: str | None
    state_revision: int
    progress: dict
    started_at: float | None
    training_jobs: dict
    game: object
    game_id: str

    def training_context_locked(self) -> tuple[int, int]: ...
    def state(self, *, report: dict) -> dict: ...


def initial_progress():
    return dict(status='idle', phase='idle', episode=None, episodes=None,
                elapsed_seconds=0.0, error=None, failed_phase=None)


def run(session: TrainingSession, body):
    with session.lock:
        seed, affinity = session.training_context_locked()
        ident = body.get('job_id')
        if ident is None:
            ident = secrets.token_urlsafe(24)
        _training_id(ident)
        if ident in session.training_jobs:
            raise TrainingBusy('训练请求ID已使用，请查询原请求。')
        if session.progress['status'] == 'running':
            session.training_jobs[ident] = 'rejected'
            raise TrainingBusy('训练已在进行中。')
        episodes = body.get('episodes', 40)
        event_policy = body.get('event_policy')
        game = session.game
        game_id = session.game_id
        identity = copy.deepcopy(game.content_identity)
        preset = identity['preset_id']
        explicit = preset in ('chrono-stories-practice-v1', 'island-rules-practice-v1', 'island-unified-all-enabled-v1')
        if explicit:
            if type(episodes) is not int or not 1 <= episodes <= 200:
                raise ValueError('练习局数须为1到200。默认40局。')
            if event_policy not in ('first', 'uniform', 'network'):
                raise ValueError('请明确选择事件练习策略：first、uniform 或 network。')
            _seed_plan(seed, episodes)
            if identity != tc.content_identity(preset):
                raise ValueError('训练内容身份不匹配。')
            initial_model = tc.encode_model(session.model, identity)
            candidate = copy.deepcopy(session.model)
            initial_model_identity = _model_identity(candidate)
        session.training_jobs[ident] = 'running'
        session.started_at = time.monotonic()
        session.progress = dict(job_id=ident, status='running', phase='setup', episode=None,
                                episodes=episodes if type(episodes) is int and 1 <= episodes <= 200 else None,
                                elapsed_seconds=0.0, error=None, failed_phase=None)
    try:
        if not explicit:
            with session.lock:
                candidate = copy.deepcopy(session.model)
        with training_progress(lambda phase, episode: _set_progress(session, ident, phase, episode)):
            if explicit:
                model, report = train_demo(episodes, seed, affinity, candidate, event_policy, preset_id=preset)
            else:
                model, report = train_demo(episodes, seed, affinity, candidate, event_policy)
        with session.lock:
            if explicit:
                _require_owner(session, ident, game, game_id, identity, initial_model)
                tc.encode_model(model, identity)
                if (not isinstance(report, dict) or
                        (report.get('seed'), report.get('affinity'), report.get('episodes'), report.get('event_policy')) !=
                        (seed, affinity, episodes, event_policy) or
                        not isinstance(report.get('evaluation'), dict) or
                        report['evaluation'].get('content_identity') != identity or
                        not isinstance(report.get('before'), dict) or not isinstance(report.get('after'), dict) or
                        report['before'].get('model') != initial_model_identity or
                        report['after'].get('model') != _model_identity(model)):
                    raise ValueError('训练报告与任务、内容或模型不匹配。')
            # 在锁内先完成候选响应和严格 JSON 预检，再一起发布模型、报告与版本。
            next_revision = session.state_revision + 1
            response = session.state(report=report)
            response['state_revision'] = next_revision
            response['report_job_id'] = ident
            validate_response(response)
            _finish_progress(session, 'completed')
            session.model, session.report, session.report_job_id, session.state_revision = (
                model, report, ident, next_revision)
            return response
    except Exception as exc:
        with session.lock:
            partial = getattr(exc, 'partial_traces', None)
            owned = True
            if explicit:
                try:
                    _require_owner(session, ident, game, game_id, identity, initial_model)
                except (ValueError, RuntimeError):
                    owned = False
            if owned and isinstance(partial, dict):
                session.report_job_id = ident
                session.report = dict(episode_traces=partial.get('episode_traces', []),
                                      history=partial.get('history', []), failure=partial.get('failure'),
                                      updates_scope=partial.get('updates_scope'), status='failed',
                                      episodes=episodes, seed=seed, affinity=affinity,
                                      event_policy=event_policy)
                if explicit:
                    session.report['content_identity'] = identity
            if session.progress.get('job_id') == ident and session.training_jobs.get(ident) == 'running':
                _finish_progress(session, 'failed', str(exc))
            elif session.training_jobs.get(ident) == 'running':
                session.training_jobs[ident] = 'failed'
        raise


def _require_owner(session, ident, game, game_id, identity, initial_model):
    if (session.game is not game or session.game_id != game_id or
            session.game.content_identity != identity or
            session.progress.get('job_id') != ident or session.progress.get('status') != 'running' or
            session.training_jobs.get(ident) != 'running' or
            tc.encode_model(session.model, identity) != initial_model):
        raise RuntimeError('训练上下文或任务归属已变化，拒绝发布。')


def _set_progress(session: TrainingSession, ident, phase, episode):
    with session.lock:
        if session.progress.get('job_id') == ident and session.training_jobs.get(ident) == 'running':
            session.progress.update(phase=phase, episode=episode)


def _finish_progress(session: TrainingSession, status, error=None):
    elapsed = max(0.0, time.monotonic() - session.started_at)
    failed_phase = session.progress['phase'] if status == 'failed' else None
    session.training_jobs[session.progress['job_id']] = status
    session.progress.update(status=status, phase=status, elapsed_seconds=round(elapsed, 2),
                            error=error, failed_phase=failed_phase)


def status(session: TrainingSession):
    with session.lock:
        result = session.progress.copy()
        if result['status'] == 'running':
            result['elapsed_seconds'] = round(max(0.0, time.monotonic() - session.started_at), 2)
        return result


def _training_id(ident):
    if type(ident) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{16,128}', ident):
        raise ValueError('训练请求ID无效。')


def resolve_locked(session: TrainingSession, body, *, before_cancel: Callable[[], None]):
    # The caller holds the session lock across lookup, guard and any insert.
    if set(body) != {'job_id'}:
        raise ValueError('训练查询格式无效。')
    ident = body['job_id']
    _training_id(ident)
    jobs = session.training_jobs
    if ident not in jobs:
        before_cancel()
        # Cancel a missing ID so a delayed submit cannot run.
        jobs[ident] = 'cancelled'
    return dict(job_id=ident, status=jobs[ident])


def episode_trace(report, body):
    episode = body.get('episode')
    traces = report.get('episode_traces') if isinstance(report, dict) else None
    if type(episode) is not int or not isinstance(traces, list) or not 1 <= episode <= len(traces):
        raise ValueError('训练记录不存在或局数无效。')
    trace = traces[episode - 1]
    if not isinstance(trace, dict) or trace.get('episode') != episode:
        raise ValueError('训练记录局号无效。')
    return dict(episode_trace=trace)
