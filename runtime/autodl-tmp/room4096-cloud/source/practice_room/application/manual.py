"""Ordinary actions, their trace records and skill purchase receipts."""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING

import optional_races
from engine import Practice, automatic_step, SKILL_REGISTRY, INHERITED_FIXED, skill_id
from practice_room.skills.catalog import purchase_quote
from practice_room.training import CLINIC_LAZY_IDENTITIES, clinic_result

from .errors import TraceUnavailable
from .transaction import CandidateTransaction, validate_response

if TYPE_CHECKING:
    from .session import Room


_TRACE_FIELDS = {
    '/api/action': ('action', 'race_id', 'race_rank', 'rank_source'),
    '/api/race-conflict': ('turn', 'source'), '/api/event': ('choice',),
    '/api/resolve-event': (), '/api/friend-outing': (),
    '/api/clinic': ('target',),
    '/api/buy-skill': ('name',), '/api/finish-episode': (),
    '/api/build': ('type', 'branch'), '/api/recommend': (),
    '/api/finish-plan': (), '/api/auto-step': (),
}


def is_traced_action(route):
    return route in _TRACE_FIELDS


def _skill_purchase_identity(body):
    ident, game_id = body.get('purchase_id'), body.get('game_id')
    if (type(ident) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', ident)
            or type(game_id) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', game_id)):
        raise ValueError('技能购买标识或局标识无效。')
    return ident, game_id


def skill_purchase_locked(room: Room, route, body):
    expected = {'purchase_id', 'game_id'} | ({'name'} if route == '/api/buy-skill' else set())
    if set(body) != expected:
        raise ValueError('技能购买请求格式无效。')
    ident, game_id = _skill_purchase_identity(body)
    record = room.skill_purchases.get(ident)
    if record is not None and record['game_id'] != game_id:
        raise ValueError('技能购买标识已绑定其他练习局。')
    if route == '/api/skill-purchase-status':
        if record is None:
            return {'skill_purchase': {'purchase_id': ident, 'game_id': game_id, 'status': 'unknown', 'current_game': game_id == room.game_id}}
        return {'skill_purchase': dict(copy.deepcopy(record), current_game=game_id == room.game_id)}
    if game_id != room.game_id:
        raise ValueError('技能购买局标识不匹配。')
    if record is not None:
        if record['name'] != body['name']:
            raise ValueError('技能购买标识已绑定其他技能。')
        return copy.deepcopy(record['result'])
    return traced_action_locked(room, route, {'name': body['name']}, purchase_id=ident)


def _trace_action(room: Room, route, body, *, succeeded=False, purchased_skill=None):
    # Never persist arbitrary caller strings, including in failed attempts.
    def clean(key, value):
        if value is None and key in ('race_id', 'race_rank', 'rank_source'):
            return None
        if key in ('action', 'choice', 'turn', 'race_rank', 'type'):
            bounds = {'action': (0, 9), 'choice': (0, 1023),
                      'turn': (1, 78), 'race_rank': (1, 999), 'type': (0, 5)}
            low, high = bounds[key]
            return value if type(value) is int and low <= value <= high else '[invalid input]'
        if key == 'branch':
            return value if type(value) is bool else '[invalid input]'
        if type(value) is not str or len(value) > 128 or room.token in value:
            return '[invalid input]'
        if key == 'source' and value in ('gamewith', 'game8'):
            return value
        if key == 'target' and value in CLINIC_LAZY_IDENTITIES:
            return value
        if key == 'rank_source' and value in ('manual', 'caller_reported'):
            return value
        if key == 'race_id' and any(value == race.race_id for race in optional_races.RACES):
            return value
        if key == 'name' and succeeded:
            canonical = skill_id(value)
            if (canonical == purchased_skill and
                    (canonical in SKILL_REGISTRY or canonical in INHERITED_FIXED) and
                    len(canonical) <= 128 and room.token not in canonical):
                return canonical
        return '[invalid input]'
    return {'route': route, 'game_id': room.game_id,
            'selection': {key: clean(key, body[key]) for key in _TRACE_FIELDS[route] if key in body}}


def traced_action_locked(room: Room, route, body, *, purchase_id=None):
    # Identity and race guards have already been checked under the room lock.
    # This branch executes no action, automatic decision, or journal write.
    if route == '/api/auto-step' and room.game.done:
        response = room.state(game=copy.deepcopy(room.game))
        validate_response(response)
        return response
    action = _trace_action(room, route, body)
    try:
        txn = CandidateTransaction(room.game, room.game_id, room.state_revision, room.journal)
        candidate = txn.fork()
        rng = copy.deepcopy(room.auto_rng)
        considered = copy.deepcopy(room.auto_considered)
        model = copy.deepcopy(room.model) if route == '/api/auto-step' else None
    except Exception as exc:
        raise TraceUnavailable('记录准备失败；本次操作未提交，请导出已有记录。') from exc
    auto_before = {'rng_state': rng.getstate(), 'considered': sorted(considered)}
    decision = {}
    try:
        room._perform_action(candidate, route, body, rng, considered, model, decision)
        try:
            after = txn.snapshot(candidate)
        except Exception as exc:
            raise TraceUnavailable('记录准备失败；本次操作未提交，请导出已有记录。') from exc
        # An executed action may replace an event with an equal-valued one.
        response = txn.response(room.state, candidate)
        validate_response(response)
        if purchase_id is not None:
            # Detach the result before publishing the deduction or record.
            purchase = dict(purchase_id=purchase_id, game_id=room.game_id,
                            name=body['name'], status='committed', result=copy.deepcopy(response))
    except Exception as exc:
        try:
            public = public_action_error(exc)
            trace_error = ('操作失败（' + public + '）；候选状态已回滚。'
                           if public is not None else
                           '操作失败（内部计算错误）；候选状态已回滚。')
            txn.append_failure(action, trace_error)
        except Exception as journal_exc:
            raise TraceUnavailable('记录失败；本次操作未提交，请导出已有记录。') from journal_exc
        raise
    purchased_skill = None
    if route == '/api/buy-skill' and type(body.get('name')) is str and len(body['name']) <= 128:
        key = skill_id(body['name'])
        # buy_skill appends exactly the canonical purchased identity.  A
        # successful return alone does not make caller-provided text safe.
        if candidate.skills == room.game.skills + [key]:
            purchased_skill = key
    action = _trace_action(room, route, body, succeeded=True, purchased_skill=purchased_skill)
    result = {'decision': decision} if route == '/api/auto-step' else None
    if route == '/api/auto-step':
        result['reproducibility'] = '模型权重未记录，自动决策不保证可重现。'
        result['auto_before'] = auto_before
        result['auto_after'] = {'rng_state': rng.getstate(), 'considered': sorted(considered)}
    try:
        txn.append_success(action, after, result)
    except Exception as exc:
        raise TraceUnavailable('记录容量或序列化失败；本次操作未提交，请导出已有记录。') from exc
    # Preserve the Practice object identity used by existing offline callers.
    room.game.__dict__ = candidate.__dict__
    if route == '/api/auto-step':
        room.auto_rng, room.auto_considered, room.model = rng, considered, model
    room.state_revision = txn.revision
    if purchase_id is not None:
        room.skill_purchases[purchase_id] = purchase
    return response


def perform_action(game, route, body, rng, considered, model, decision):
    if route == '/api/action':
        if 'race_rank' in body or 'rank_source' in body:
            raise ValueError('比赛名次由练习假设确定，不能手动提供。')
        game.step(body.get('action'), race_id=body.get('race_id'))
    elif route == '/api/race-conflict':
        if game.pending_events or game.turn_in_progress or game.done:
            raise ValueError('事件或回合处理中，或练习已结束，不能补结算。')
        turn, source = body.get('turn'), body.get('source')
        if type(turn) is not int or type(source) is not str or source not in ('gamewith', 'game8'):
            raise ValueError('请选择比赛回合和有效来源。')
        game.resolve_race_conflict(turn, source)
    elif route == '/api/event':
        game.choose_event(body.get('choice'))
    elif route == '/api/clinic':
        game.clinic_visit(body['target'])
    elif route == '/api/resolve-event':
        if body:
            raise ValueError('自动事件不接受选择或结果参数。')
        game.resolve_automatic_event()
    elif route == '/api/friend-outing':
        game.friend_outing()
    elif route == '/api/buy-skill':
        game.buy_skill(body.get('name'))
    elif route == '/api/finish-episode':
        game.finish_episode()
    elif route == '/api/build':
        typ, branch = body.get('type'), body.get('branch', False)
        if type(typ) is not int or type(branch) is not bool:
            raise ValueError('设施输入无效。')
        game.choose_facility(typ, branch)
    elif route == '/api/recommend':
        game.recommend()
    elif route == '/api/finish-plan':
        game.finish_plan()
    elif route == '/api/auto-step' and not game.done:
        automatic_step(game, 'random', model, rng, considered, 'network', decision)


# Only fixed, reviewed validation messages from the actual raising code are
# public. Exceptions from response construction, dependencies or patched code
# remain internal even when their type is ValueError/TypeError.
_EVENT_RESOLVE_CODE = Practice._resolve_event_impl.__code__
_PUBLIC_ACTION_ERRORS = {
    _skill_purchase_identity.__code__: frozenset(('技能购买标识或局标识无效。',)),
    skill_purchase_locked.__code__: frozenset(('技能购买请求格式无效。', '技能购买标识已绑定其他练习局。', '技能购买局标识不匹配。', '技能购买标识已绑定其他技能。')),
    perform_action.__code__: frozenset((
        '事件或回合处理中，或练习已结束，不能补结算。', '请选择比赛回合和有效来源。',
        '自动事件不接受选择或结果参数。', '设施输入无效。',
        '比赛名次由练习假设确定，不能手动提供。')),
    Practice.choose_facility.__code__: frozenset(('请先处理事件。', '不能这样建设。请点当前可选设施。')),
    Practice.finish_plan.__code__: frozenset(('请先处理事件。', '请先选择至少一项设施。')),
    Practice.recommend.__code__: frozenset(('请先处理事件。', '现在不是建设回合。')),
    purchase_quote.__code__: frozenset((
        '技能不可购买、已学会、点数不足或本局已结束。',
        '技能不可购买、已学会、点数不足或本局已结束。请先处理待处理事件。')),
    Practice.finish_episode.__code__: frozenset(('现在不能结束练习。',)),
    Practice._classified_pending.__code__: frozenset(('没有待处理事件。',)),
    _EVENT_RESOLVE_CODE: frozenset((
        '此事件需要玩家选择。', '此事件没有玩家选项，不能指定结果。', '事件选项无效。')),
    Practice.friend_outing.__code__: frozenset(('塔可外出未开放或已完成。',)),
    clinic_result.__code__: frozenset(('医疗预览不可用或概率未知，不能结算。',)),
    Practice._step_impl.__code__: frozenset((
        '这个按钮现在不能点。必达比赛不能跳过。', '这个按钮现在不能点。请先处理待处理事件。',
        '赛事身份只能用于目标外普通比赛。',
        '该回合没有此已收录赛事。', '估计粉丝未达到该赛事门槛。',
        '比赛名次须指定 manual 或 caller_reported 来源。', '比赛名次须为正整数。',
        '本回合比赛已结算。', '目标比赛已结算，不能重复发放收益。')),
    Practice.resolve_race_conflict.__code__: frozenset((
        '当前事件、回合或结束状态不允许补发比赛奖励。', '请选择有效来源。',
        '本场没有未结算的来源冲突。', '来源选择方式无效。',
        '比赛时保存的来源候选缺失或技能点未知。')),
    Practice._record_goal_result.__code__: frozenset((
        '不是目标比赛回合。', '没有名次时不能指定名次来源。', '名次来源无效。',
        '目标比赛已结算，不能重复或覆盖结果。')),
    Practice._apply_ending_reward.__code__: frozenset(('无人岛结局已结算。',)),
    Practice._choose_ending_rule.__code__: frozenset((
        '没有待处理的结局来源冲突。', '所选规则的结局仍未知。')),
    optional_races.race_at.__code__: frozenset(('race_id须为字符串或None',)),
    automatic_step.__code__: frozenset(('事件选择未指定，不能自动跳过。',
                                        '无已核可选赛事及其他合法动作。')),
}


def public_action_error(exc):
    if type(exc) is not ValueError or len(exc.args) != 1 or type(exc.args[0]) is not str:
        return None
    tb = exc.__traceback__
    if tb is None:
        return None
    while tb.tb_next is not None:
        tb = tb.tb_next
    code, message = tb.tb_frame.f_code, exc.args[0]
    if message in _PUBLIC_ACTION_ERRORS.get(code, ()):
        return message
    if code is _EVENT_RESOLVE_CODE and message.startswith('事件含未支持效果，保持待处理：'):
        return '事件含未支持效果，保持待处理。'
    return None
