"""Player-action policy for offline Practice episodes using the room checkpoint."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
import json
from time import perf_counter

from practice_room.events import legacy_dispatch

from . import jc_coach_runner as runner
from . import jc_decision_features, jc_feature_expansion as _v2_exp, jc_joint_v3_model, jc_joint_v3_shop, jc_joint_v3_state
from . import jc_ppo256, jc_visible_room, jc_visible_state
from .jc_decision_cache import decision_read_scope, panel_projection_scope


ARCHITECTURE = 'deep256_room256_trial'
ROOM_ACTION_SCHEMA = 'jc-room-action/v1'
KINDS = jc_ppo256.KINDS
_EPISODE_ROOM_POLICY = object()
_MODULES = {
    'race': ('turn', ('turn',)),
    'clinic': ('turn', ('turn',)),
    'buy_skill': ('skills', ('turn', 'shop_final')),
    'evolve_skill': ('skills', ('shop_final',)),
    **{tag: ('facility', ('facility',)) for tag in (
        'plan_select', 'plan_finish')},
}


@contextmanager
def rollout_caches():
    """Bound derived facts to one offline career, including nested fork replays."""
    score = jc_visible_room._rollout_score.set({})
    explanations = legacy_dispatch._rollout_explanations.set({})
    try:
        with panel_projection_scope():
            yield
    finally:
        legacy_dispatch._rollout_explanations.reset(explanations)
        jc_visible_room._rollout_score.reset(score)


def checkpoint_shapes():
    """Read the six-head tensor contract without loading weights."""
    from . import jc_ppo_deep

    return dict(jc_ppo_deep._shapes(ARCHITECTURE))


def checkpoint_metadata():
    """Read the room-specific NPZ contract without loading weights."""
    from . import jc_ppo_deep

    return jc_ppo_deep._metadata(ARCHITECTURE)


def _module(name):
    return import_module(f'.jc_room_{name}', __package__)


def _require_room(ep):
    if ep.pool is not True:
        raise ValueError('练习房策略需要卡池模式')
    runner.require_pool_coach(ep.game)


def _event_revision(game, event):
    state = (event, len(game.event_outcomes), len(game.log))
    return sha256(json.dumps(state, sort_keys=True).encode('utf-8')).hexdigest()


def _require_current(ep, stop):
    _require_room(ep)
    if (not isinstance(stop, runner.Stop) or ep.pending != stop
            or stop.turn != ep.game.turn or stop.serial != ep.serial):
        raise ValueError('停点已失效，不能应用选择')
    if stop.kind == 'shop_mid':
        raise ValueError('练习房策略不使用固定中期购物停点')
    if stop.kind != 'event':
        runner._require_current(ep, stop)
        return False

    game = ep.game
    event = game._event_view() if not (game.done or game.failed or game._race_pending()) else None
    if not event or event['automatic'] or not event['choices']:
        raise ValueError('当前不是可执行的手选事件停点')
    if stop._event_revision is not None and stop._event_revision != _event_revision(game, event):
        raise ValueError('事件停点已失效，请重新读取')
    return len(event['choices']) == 1


def next_stop(ep):
    """Keep the coach lifecycle and disable the fixed shop intercepts locally."""
    _require_room(ep)
    if ep.pending is not None:
        if ep.pending.kind == 'shop_mid':
            raise ValueError('练习房策略不使用固定中期购物停点')
        return ep.pending
    before = jc_visible_room.public_step_before(ep.game)
    view = replace(ep, handled_mid=ep.handled_mid.union(runner.MID_SHOP_TURNS))
    stop = runner.next_stop(view, stop_at_single_event=True)
    if stop.kind == 'event':
        stop = replace(stop, _event_revision=_event_revision(ep.game, ep.game._event_view()))
    ep.pending = stop
    if jc_visible_room.public_step_before(ep.game) != before:
        ep.room_policy = jc_visible_room.record_public_step(
            ep.game, before, 'automatic_settlement', room_policy=ep.room_policy)
    return ep.pending


def _route(choice, kind):
    if not isinstance(choice, dict) or 'room_action' not in choice:
        return None
    tag = choice['room_action']
    target = _MODULES.get(tag) if isinstance(tag, str) else None
    if target is None or kind not in target[1]:
        raise ValueError(f'动作 {tag!r} 不适用于 {kind} 停点')
    return target[0]


def options(ep, stop, space, *, room_policy=_EPISODE_ROOM_POLICY, _for_rollout=False):
    """Build the complete legal room set before adding its single visible payload."""
    with decision_read_scope(ep.game):
        return _read_options(ep, stop, space, room_policy, _for_rollout)


def _read_options(ep, stop, space, room_policy, _for_rollout):
    single_event = _require_current(ep, stop)
    game, kind = ep.game, stop.kind
    if room_policy is _EPISODE_ROOM_POLICY:
        room_policy = ep.room_policy
    rng_before = game.rng.getstate()
    if kind == 'facility':
        rows = _module('facility').one_shot_options(ep, stop, space)
    elif kind == 'shop_final':
        rows = jc_joint_v3_shop.options(game, kind, team_space=space,
                                       card_tokens=jc_joint_v3_state.card_tokens)
    else:
        rows = jc_joint_v3_state.neural_episode_options(
            game, kind, team_space=space, allow_single_event=single_event)

    if kind in ('event', 'shop_final'):
        rows = jc_decision_features.with_decision_features(game, kind, rows)
    if kind == 'turn':
        rows = _module('turn').expand(ep, stop, space, rows)
    if kind in ('turn', 'shop_final'):
        rows = _module('skills').expand(ep, stop, space, rows, complete_shop=kind == 'shop_final')

    jc_joint_v3_model._check_options(rows)
    if not rows:
        raise ValueError(f'{kind} 停点缺少合法动作')
    normalized = []
    for row in rows:
        choice = row['choice']
        _route(choice, kind)
        if not _for_rollout:
            vector = jc_joint_v3_model._array(row['features'], 'option features')
            if vector.ndim != 1 or vector.size > jc_joint_v3_model.FEATURE_DIM:
                raise ValueError('候选特征最多 256 维')
        row = dict(row, id=str(row['id']))
        if single_event and stop._event_revision is not None:
            row['event_ticket'] = stop._ticket
        if isinstance(choice, dict) and choice.get('room_action') == 'evolve_skill':
            row.setdefault('decision_features', [0.0] * 32)
        if not _for_rollout and kind in ('event', 'shop_final'):
            side = jc_joint_v3_model._array(row.get('decision_features'), 'decision features')
            if side.shape != (32,):
                raise ValueError('事件和最终购物的侧输入须为 32 维')
        row = dict(row, features=_v2_exp.expand_option_features(game, kind, row))
        normalized.append(row)
    rows = jc_visible_state.with_room_state(
        game, kind, normalized, room_draft=ep.room_draft, room_policy=room_policy,
        _pack_checks_rows=_for_rollout)
    if ep.pending != stop or game.rng.getstate() != rng_before:
        raise ValueError('构建候选时改变了停点或引擎随机状态')
    return rows


def execute(ep, stop, step, stats):
    """Execute the sampled action once, returning the standard rollout step."""
    single_event = _require_current(ep, stop)
    index = step.get('selected')
    rows = step.get('options', ())
    if (step.get('kind') != stop.kind or step.get('sampled') is not True
            or step.get('policy_mode') != jc_ppo256._NETWORK_SAMPLE
            or step.get('reference_id') is not None or step.get('reference_probability') is not None
            or type(index) is not int or not 0 <= index < len(rows)
            or step.get('selected_id') != str(rows[index]['id'])):
        raise ValueError('练习房只执行当前停点的网络采样动作')

    choice = rows[index]['choice']
    target = _route(choice, stop.kind)
    action = choice['room_action'] if target is not None else stop.kind
    start = perf_counter()
    try:
        before = jc_visible_room.public_step_before(ep.game)
        if target == 'facility':
            executed = _module('facility').apply_one_shot(ep, stop, choice)
        elif target is not None:
            executed = _module(target).apply(ep, choice)
            # Take ownership of the next stop even when an action module updates it.
            ep.serial = stop.serial + 1
            ep.pending = None
        elif stop.kind == 'shop_final':
            before_points, before_skills = ep.game.skill_pt, len(ep.game.skills)
            left = jc_joint_v3_shop.apply(ep, stop, choice)
            executed = dict(left=left, purchased=list(ep.game.skills[before_skills:]),
                            points_before=before_points, points_after=ep.game.skill_pt)
        elif stop.kind == 'turn':
            executed = _module('turn').apply(ep, choice)
        elif stop.kind == 'event':
            if single_event:
                if (stop._event_revision is None or len(rows) != 1
                        or rows[index].get('event_ticket') != stop._ticket
                        or type(choice) is not int or choice != 0):
                    raise ValueError('请先取得当前单选事件停点并采样第 0 项')
                ep.game.choose_event(choice, selected_by='advisor')
                ep.serial += 1
                ep.pending = None
            else:
                runner.apply_choice(ep, stop, choice)
            executed = choice
        else:
            raise ValueError('设施停点需要单次选择或提交现有队列')
        ep.room_policy = jc_visible_room.record_public_step(
            ep.game, before, action, room_policy=ep.room_policy)
    finally:
        stats['engine_progression'] = stats.get('engine_progression', 0.0) + (perf_counter() - start)
    return dict(step, turn=stop.turn, serial=stop.serial, choice=choice, executed=executed)


def rollout(ep, model, space, stats, rng, *, decision_budget):
    """Run bounded sampled decisions and record explicit truncation on exhaustion."""
    if getattr(model, 'architecture', None) not in (ARCHITECTURE, 'deep512_room512_trial', 'deep1024_room1024_trial', 'deep4096_room4096_trial', 'deep8192_room8192_trial'):
        raise ValueError('练习房回放需要 deep256_room256_trial')
    if type(decision_budget) is not int or decision_budget < 0:
        raise ValueError('决策预算须为非负整数')
    if rng is ep.game.rng:
        raise ValueError('策略 RNG 必须独立于引擎 RNG')

    trace = []
    while (stop := next_stop(ep)).kind != 'done':
        if len(trace) == decision_budget:
            trace.append(dict(kind='truncated', reason='decision_budget_exhausted',
                              turn=stop.turn, serial=stop.serial, pending_kind=stop.kind,
                              decision_budget=decision_budget))
            return dict(status='truncated', trace=trace)
        rows = options(ep, stop, space, _for_rollout=True)
        step = jc_ppo256._decide_room(model, stop.kind, rows, rng=rng)
        trace.append(execute(ep, stop, step, stats))
    return dict(status='failed' if ep.game.failed else 'done', trace=trace)
