"""Facility, legacy race and evolution commands and result lookup."""

from __future__ import annotations

import copy
import hashlib
import hmac
import re
from typing import TYPE_CHECKING

from .errors import RaceInputError, RaceResponseEncodingError, TrainingBusy
from .transaction import CandidateTransaction, validate_response

if TYPE_CHECKING:
    from .session import Room


RACE_ACTIONS_MAX = 2048
EVOLUTION_ACTIONS_MAX = 2048


def evolution_locked(room: Room, route, body):
    keys = {'action_id', 'game_id'}
    if route == '/api/evolve':
        keys |= {'state_revision', 'evolution_revision', 'target_id'}
    if set(body) != keys:
        raise ValueError('进化请求格式无效。')
    ident, game_id = body['action_id'], body['game_id']
    if any(type(v) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', v) for v in (ident, game_id)):
        raise ValueError('进化动作或局标识无效。')
    record = room.evolution_actions.get(ident)
    if record is not None and record['game_id'] != game_id:
        raise ValueError('进化动作ID已绑定其他局。')
    if route == '/api/evolution-status':
        return {'evolution_action': copy.deepcopy(record) if record else
                dict(action_id=ident, game_id=game_id, status='unknown')}
    if record is not None:
        if record['payload'] != body:
            raise ValueError('进化动作ID已绑定其他请求。')
        return {'evolution_action': copy.deepcopy(record)}
    if len(room.evolution_actions) >= EVOLUTION_ACTIONS_MAX:
        raise TrainingBusy('进化回执已满，不能登记新动作。')
    if any(r['status'] in ('pending', 'unknown') for r in room.evolution_actions.values()):
        raise TrainingBusy('其他进化结果未知，操作已暂停。')
    record = dict(action_id=ident, game_id=game_id, payload=copy.deepcopy(body), status='pending')
    room.evolution_actions[ident] = record
    record = room.evolution_actions[ident]
    try:
        if (game_id != room.game_id or type(body['state_revision']) is not int
                or body['state_revision'] != room.state_revision
                or type(body['target_id']) is not str or not re.fullmatch(r'[0-9]{1,32}', body['target_id'])
                or type(body['evolution_revision']) is not str
                or not re.fullmatch(r'[0-9a-f]{64}', body['evolution_revision'])):
            raise ValueError('局、版本或进化目标无效，请刷新。')
        if room.progress['status'] == 'running' or room.game._race_pending():
            raise ValueError('当前状态不允许进化。')
        txn = CandidateTransaction(room.game, game_id, room.state_revision, room.journal)
        candidate = txn.fork()
        result = candidate.evolve_skill(body['target_id'], body['evolution_revision'])
        after = txn.snapshot(candidate)
        response = txn.response(room.state, candidate)
        committed = dict(record, status='committed', result=result, state_revision=txn.revision)
        validate_response({'evolution_action': committed, 'state': response})
        safe_id = hmac.new(room.token.encode(), (game_id + '\0evolution\0' + ident).encode(), hashlib.sha256).hexdigest()
    except Exception:
        record['status'] = 'rejected'
        record['error'] = '进化未提交；状态、条件或记录不可用，请重新核对。'
        return {'evolution_action': copy.deepcopy(record)}
    # From the instant append is attempted, neither an exception nor a partial
    # publication proves that the journal and game agree. Keep the same
    # receipt object as the fail-closed guard until every publication succeeds.
    record['status'] = 'unknown'
    record['error'] = '进化结果未知；记录与状态可能不一致，请勿重发。'
    try:
        txn.append_success(dict(route=route, game_id=game_id, id_ref=safe_id,
                                target_id=body['target_id']), after, result)
        room.game.__dict__ = candidate.__dict__
        room.state_revision = txn.revision
        record.update(committed)
        record.pop('error', None)
        return {'evolution_action': copy.deepcopy(record), 'state': response}
    except Exception:
        record['status'] = 'unknown'
        record['error'] = '进化结果未知；记录与状态可能不一致，请勿重发。'
        return {'evolution_action': copy.deepcopy(record)}


def _trace_error(exc):
    if isinstance(exc, ValueError):
        detail = '输入、当前阶段或记录容量无效'
    elif isinstance(exc, TypeError):
        detail = '输入或数据类型无效'
    else:
        detail = '内部计算错误'
    return '操作失败（' + detail + '）；候选状态已回滚。'


def _race_identity(body):
    ident, game_id = body.get('action_id'), body.get('game_id')
    if (type(ident) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', ident)
            or type(game_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', game_id)):
        raise RaceInputError('比赛动作ID或局标识无效。')
    return ident, game_id


def race_query_locked(room: Room, route, body):
    ident, game_id = _race_identity(body)
    if set(body) != {'action_id', 'game_id'}:
        raise RaceInputError('比赛动作查询或取消格式无效。')
    record = room.race_actions.get(ident)
    if route == '/api/race-status':
        if record is None or record['game_id'] != game_id:
            record = dict(action_id=ident, game_id=game_id, route=None,
                          status='unknown', error=None, result=None)
    elif record is not None:
        if record['game_id'] != game_id:
            raise RaceInputError('比赛动作ID已绑定其他练习局。')
    else:
        if len(room.race_actions) >= RACE_ACTIONS_MAX:
            raise TrainingBusy('比赛动作记录已满，无法登记新请求；请保留已有记录并重启练习房。')
        record = dict(action_id=ident, game_id=game_id, route=None, status='rejected',
                      error='比赛动作已取消；迟到的请求不会执行。', result=None)
        room.race_actions[ident] = record
    return dict(race_action=copy.deepcopy(dict(record, current_game=game_id == room.game_id)))


def race_action_locked(room: Room, route, body):
    if route != '/api/race-accept':
        raise ValueError('没有这个操作。')
    ident, game_id = _race_identity(body)
    if ident in room.race_actions:
        raise TrainingBusy('比赛动作ID已使用，请查询原动作结果。')
    if len(room.race_actions) >= RACE_ACTIONS_MAX:
        raise TrainingBusy('比赛动作记录已满，无法登记新请求；请保留已有记录并重启练习房。')
    record = dict(action_id=ident, game_id=game_id, route=route,
                  status='rejected', error=None, result=None)
    safe_id = hmac.new(room.token.encode('utf-8'),
                       (room.game_id + '\0race\0' + ident).encode('utf-8'), hashlib.sha256).hexdigest()
    action = dict(route=route, game_id=room.game_id, id_ref=safe_id)
    txn = None
    try:
        txn = CandidateTransaction(room.game, room.game_id, room.state_revision, room.journal)
        if game_id != room.game_id:
            raise RaceInputError('练习局已变化，请刷新比赛状态。')
        if room.progress['status'] == 'running':
            raise RaceInputError('训练进行中，不能执行比赛动作。')
        race_id = f'turn:{room.game.turn}'
        action['race_id'] = race_id
        # Recover only the exact legacy attempt already present in this game.
        if set(body) != {'action_id', 'game_id', 'race_id', 'expected_attempt_version'}:
            raise RaceInputError('比赛动作请求格式无效。')
        version = body['expected_attempt_version']
        if (type(body['race_id']) is not str or body['race_id'] != race_id
                or type(version) is not int or not 1 <= version <= 6):
            raise RaceInputError('赛事或尝试版本无效，请刷新比赛状态。')
        action['expected_attempt_version'] = version
        old_view = room.game.race_simulation_view(room.game_id)
        old_race = old_view['session']['current_race']
        old_attempt = copy.deepcopy(old_race['attempts'][-1])
        if old_race['race_id'] != race_id or old_attempt['number'] != version:
            raise RaceInputError('赛事或尝试版本无效，请刷新比赛状态。')
        candidate = txn.fork()
        candidate.accept_race_simulation(room.game_id, race_id, expected_attempt_version=version)
        view = candidate.race_simulation_view(room.game_id)
        session = view['session']
        race = session['accepted_races'][-1]
        attempt = race['attempts'][-1]
        if (race['race_id'] != race_id or type(attempt['number']) is not int
                or not 1 <= attempt['number'] <= 6 or type(attempt['result']['rank']) is not int
                or attempt['result']['rank'] not in (1, 2)
                or type(view['clocks_remaining']) is not int or not 0 <= view['clocks_remaining'] <= 5):
            raise RuntimeError('invalid race result')
        if attempt != old_attempt:
            raise RaceInputError('旧比赛结果与结算不一致；原结果已保留，请等待兼容修复。')
        expected_race = copy.deepcopy(old_race)
        expected_race['accepted'] = True
        if race != expected_race:
            raise RaceInputError('旧比赛结果与结算不一致；原结果已保留，请等待兼容修复。')
        result = dict(race_id=race_id, attempt_version=attempt['number'],
                      rank=1, rank_source='user_first_assumption',
                      clocks_remaining=view['clocks_remaining'])
        after = txn.snapshot(candidate)
        if (len(after['fields']['race_results']) != len(txn.before['fields']['race_results']) + 1
                or after['fields']['race_results'][-1].get('turn') != txn.before['fields']['turn']
                or session['current_race'] is not None):
            raise RuntimeError('invalid race settlement')
        settled = after['fields']['race_results'][-1]
        diagnostic = settled.get('unmodelled_rank_candidate')
        if (settled.get('rank') != 1 or settled.get('rank_source') != 'user_first_assumption'
                or type(diagnostic) is not dict
                or diagnostic.get('rank') != old_attempt['result']['rank']
                or diagnostic.get('source') != 'two_runner_simulation'):
            raise RaceInputError('旧比赛结果与结算不一致；原结果已保留，请等待兼容修复。')
        record = dict(record, status='committed', result=result)
        response = txn.response(room.state, candidate)
        response['race_action'] = copy.deepcopy(dict(record, current_game=True))
        try:
            validate_response(response)
        except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
            raise RaceResponseEncodingError() from None
        txn.append_success(action, after, result)
    except Exception as exc:
        allowed = frozenset(('练习局已变化，请刷新比赛状态。', '训练进行中，不能执行比赛动作。', '比赛开始请求格式无效。',
                             '练习状态已变化，请刷新比赛状态。', '比赛参与者参数无效。',
                             '比赛假设技能数量或格式无效。', '比赛假设技能参数无效。',
                             '比赛动作请求格式无效。', '赛事或尝试版本无效，请刷新比赛状态。',
                             '旧比赛结果与结算不一致；原结果已保留，请等待兼容修复。'))
        error = (exc.args[0] if type(exc) is RaceInputError and len(exc.args) == 1
                 and type(exc.args[0]) is str and exc.args[0] in allowed else
                 '比赛操作未完成，请检查当前比赛状态和输入。')
        if txn is not None:
            try:
                txn.append_failure(action, error)
            except Exception:
                error = '比赛记录容量或序列化失败；本次操作未提交，请导出已有记录。'
        record = dict(action_id=ident, game_id=game_id, route=route,
                      status='rejected', error=error, result=None)
        room.race_actions[ident] = record
        rejected = dict(record, current_game=game_id == room.game_id)
        if isinstance(exc, RaceResponseEncodingError):
            raise RaceResponseEncodingError(rejected) from None
        return dict(race_action=rejected)
    room.race_actions[ident] = record
    room.game, room.state_revision = candidate, txn.revision
    return response


def _plan_identity(body):
    ident, game_id = body.get('id'), body.get('game_id')
    if (type(ident) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', ident)
            or type(game_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', game_id)):
        raise ValueError('设施提交ID或局标识无效。')
    return ident, game_id


def submit_plan_locked(room: Room, body):
    ident, game_id = _plan_identity(body)
    if ident in room.plan_submissions:
        raise TrainingBusy('设施提交ID已使用，请查询原提交结果。')
    record = dict(id=ident, game_id=game_id, status='rejected', error=None)
    # A keyed digest correlates attempts without recording caller-supplied IDs.
    safe_id = hmac.new(room.token.encode('utf-8'),
                       (room.game_id + '\0' + ident).encode('utf-8'), hashlib.sha256).hexdigest()
    trace_game_id = room.game_id if game_id == room.game_id else '[invalid input]'
    raw_choices = body.get('choices')
    safe_choices = []
    if type(raw_choices) is list:
        for choice in raw_choices[:6]:
            if type(choice) is dict:
                safe_choices.append({k: (choice[k] if (k == 'type' and type(choice[k]) is int and 0 <= choice[k] <= 5)
                                               or (k == 'branch' and type(choice[k]) is bool)
                                           else '[invalid input]')
                                     for k in ('type', 'branch') if k in choice})
            else:
                safe_choices.append('[invalid input]')
    action = {'route': '/api/plan-submit', 'game_id': trace_game_id,
              'id_ref': safe_id, 'choices': safe_choices}
    txn = None
    try:
        txn = CandidateTransaction(room.game, room.game_id, room.state_revision, room.journal)
        if game_id != room.game_id:
            raise ValueError('练习局已变化，不能提交旧局计划。')
        choices = body.get('choices')
        if (set(body) != {'id', 'game_id', 'choices'} or type(choices) is not list
                or len(choices) > 6):
            raise ValueError('设施计划格式无效。')
        candidate = txn.fork()
        for choice in choices:
            if (type(choice) is not dict or set(choice) != {'type', 'branch'}
                    or type(choice['type']) is not int or type(choice['branch']) is not bool):
                raise ValueError('设施选择格式无效。')
            candidate.choose_facility(choice['type'], choice['branch'])
        candidate.finish_plan()
        result = dict(record, status='committed', current_game=True)
        after = txn.snapshot(candidate)
        response = txn.response(room.state, candidate)
        response['plan_submission'] = result
        validate_response(response)
        txn.append_success(action, after, {'status': 'committed'})
    except Exception as exc:
        record['error'] = _trace_error(exc)
        if txn is not None:
            try:
                txn.append_failure(action, record['error'])
            except Exception:
                record['error'] = '记录容量或序列化失败；本次提交未执行，请导出已有记录。'
        room.plan_submissions[ident] = record
        return dict(plan_submission=dict(record, current_game=game_id == room.game_id))
    record['status'] = 'committed'
    room.plan_submissions[ident] = record
    room.game, room.state_revision = candidate, txn.revision
    return response


def plan_query_locked(room: Room, route, body):
    if route == '/api/plan-status':
        ident, game_id = _plan_identity(body)
        record = room.plan_submissions.get(ident)
        if record is not None and record['game_id'] == game_id:
            result = dict(record, current_game=game_id == room.game_id)
        else:
            result = dict(id=ident, game_id=game_id, status='unknown',
                          error=None, current_game=game_id == room.game_id)
        return dict(plan_submission=result)
    if route == '/api/plan-cancel':
        ident, game_id = _plan_identity(body)
        if set(body) != {'id', 'game_id'}:
            raise ValueError('取消设施提交格式无效。')
        record = room.plan_submissions.get(ident)
        if record is not None:
            if record['game_id'] != game_id:
                raise ValueError('设施提交ID已绑定其他练习局。')
            return dict(plan_submission=dict(
                record, current_game=game_id == room.game_id))
        record = dict(id=ident, game_id=game_id, status='rejected',
                      error='设施提交已取消；迟到的提交不会执行。')
        room.plan_submissions[ident] = record
        return dict(plan_submission=dict(
            record, current_game=game_id == room.game_id))
