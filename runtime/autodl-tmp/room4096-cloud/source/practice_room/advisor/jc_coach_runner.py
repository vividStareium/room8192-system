"""In-memory decision checkpoints for the Japan Cup coach."""
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from math import isfinite
from uuid import uuid4

from . import event_runner, planning_runner, runner
from .skill_budget import skill_advice


KINDS = frozenset(('turn', 'event', 'facility', 'shop_mid', 'shop_final'))
MID_SHOP_TURNS = (48, 60)
NATIVE_SHA256 = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'


@dataclass(frozen=True)
class Stop:
    kind: str
    turn: int
    serial: int
    # Distinguish independent visits, even two successive events on the same turn.
    # Kept outside the game and the policy observation. Forks inherit their pending stop.
    _ticket: str = field(default_factory=lambda: uuid4().hex, repr=False)
    _event_revision: str | None = field(default=None, repr=False)


@dataclass
class Episode:
    game: object
    handled_mid: set = field(default_factory=set)
    serial: int = 0
    pending: Stop | None = None
    pool: bool = False
    room_draft: list = field(default_factory=list)
    room_policy: dict | None = None


def require_pool_coach(game):
    """Require the real, ordered pool deck and its locked Tucker Lv50."""
    from practice_room.japan_cup.timing import require_timing_domain
    from .jc_deck_trial import LOCKED_CARD

    require_timing_domain(game)
    deck = tuple((row['card_id'], row['level']) for row in game.card_instances)
    if LOCKED_CARD not in deck:
        raise ValueError('卡池日本杯教练需要塔克 Lv50')
    return deck


def _require_domain(game, pool):
    if pool is True:
        return require_pool_coach(game)
    if pool is not False:
        raise ValueError('卡池推理必须明确指定布尔值')
    event_runner._require_six_card_episode(game)


def resume_episode(game, *, handled_mid=(), pool=False):
    """Take ownership of a Practice; pass the prior opportunity ledger on mid-turn restore."""
    _require_domain(game, pool)
    used = set(handled_mid)
    if any(type(t) is not int or t not in MID_SHOP_TURNS or t > game.turn for t in used):
        raise ValueError('中期购物履历与当前局面不符')
    return Episode(game, used, pool=pool)


def new_episode(seed):
    return resume_episode(runner.new_game(seed))


def fork_episode(ep, future_seed=None):
    return Episode(runner.fork_game(ep.game, future_seed), ep.handled_mid.copy(),
                   ep.serial, ep.pending, pool=ep.pool, room_draft=deepcopy(ep.room_draft),
                   room_policy=deepcopy(ep.room_policy))


def next_stop(ep, *, stop_at_single_event=False):
    """Settle automatic work in V2 order, then pause before taking a policy action."""
    if ep.pool:
        require_pool_coach(ep.game)
    if ep.pending is not None:
        return ep.pending
    game = ep.game
    while True:
        if game.done:
            kind = 'done'
        else:
            game._require_no_race_pending()
            if game.pending_events:
                current = game._classified_pending()
                if current['automatic']:
                    game.resolve_automatic_event()
                    continue
                count = len(current['choices'])
                if count == 1 and not stop_at_single_event:
                    game.choose_event(0, selected_by='first')
                    continue
                if count == 0:
                    raise ValueError('手选事件缺少选项')
                kind = 'event'
            elif (conflict := runner._conflict(game)) is not None:
                game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
                continue
            elif game.planning:
                kind = 'facility'
            elif game.final_shop:
                kind = 'shop_final'
            elif game.turn_in_progress:
                raise ValueError('回合尚在进行，缺少可结算的事件')
            elif game.turn in MID_SHOP_TURNS and game.turn not in ep.handled_mid:
                kind = 'shop_mid'
            else:
                kind = 'turn'
        ep.pending = Stop(kind, game.turn, ep.serial)
        return ep.pending


def _require_current(ep, stop):
    if not isinstance(stop, Stop) or ep.pending != stop or stop.turn != ep.game.turn or stop.kind not in KINDS:
        raise ValueError('停点已失效，不能应用选择')
    if ep.pool:
        require_pool_coach(ep.game)
        _require_pool_stop(ep.game, stop.kind)


def _can_shop_mid(game):
    return (game.turn in MID_SHOP_TURNS and not game.done and not game.failed
            and not game.pending_events and not game.planning and not game.turn_in_progress
            and not game.final_shop and not game._race_pending() and runner._conflict(game) is None)


def _require_pool_stop(game, kind):
    if game.done or game.failed:
        raise ValueError('育成已经结束')
    if kind in ('facility', 'shop_final'):
        planning_runner._require_stable_stop(game, shop=kind == 'shop_final')
        return
    if ((kind == 'turn' and runner.legal_actions(game))
            or (kind == 'event' and event_runner.event_indices(game))
            or (kind == 'shop_mid' and _can_shop_mid(game) and runner.legal_actions(game))):
        return
    raise ValueError(f'当前不是可执行的 {kind} 停点')


def baseline_choice(ep, stop):
    """Read the established comparison policy at this exact decision."""
    _require_current(ep, stop)
    game = ep.game
    if ep.pool and stop.kind in ('turn', 'event'):
        from .jc_coach import encode_decision
        candidates = encode_decision(game, stop.kind, pool=True)['candidates']
        return next(row['id'] for row in candidates if row['baseline'])
    if stop.kind == 'turn':
        return event_runner.frozen_turn_action(game)
    if stop.kind == 'event':
        return planning_runner._event_choice(game)
    if stop.kind == 'facility':
        plan = planning_runner._baseline_plan if ep.pool else planning_runner.baseline_plan
        return dict(steps=plan(game), finish=True)
    if stop.kind == 'shop_mid':
        return dict(status='wait', steps=[])
    return skill_advice(game)


def _buy(game, choice, final, *, pool=False):
    if not isinstance(choice, dict) or type(choice.get('steps')) is not list:
        raise ValueError('购物选择必须给出有序步骤')
    steps = choice['steps']
    status = choice.get('status', 'ready')
    if status not in ('wait', 'ready') or status == 'wait' and steps:
        raise ValueError('购物选择不可执行')
    if 'points_before' in choice and choice['points_before'] != game.skill_pt:
        raise ValueError('技能点与购物建议不符')
    if final and not pool:
        planning_runner._require_stop(game, shop=True)
    elif not final and not _can_shop_mid(game):
        raise ValueError('不是本局的合法中期购物停点')
    if not steps and not final:
        if choice.get('points_after', game.skill_pt) != game.skill_pt:
            raise ValueError('等待操作不能改变技能点')
        return
    with planning_runner._transaction(game):
        for step in steps:
            if type(step) is not dict or type(step.get('name')) is not str or type(step.get('cost')) is not int:
                raise ValueError('技能或报价无效')
            before = game.skill_pt
            game.buy_skill(step['name'])
            if before - game.skill_pt != step['cost']:
                raise ValueError('成交价格与报价不符')
        if 'points_after' in choice and choice['points_after'] != game.skill_pt:
            raise ValueError('成交后余额与建议不符')
        if final:
            game.finish_episode()


def apply_choice(ep, stop, choice):
    """Commit one real choice; a failed purchase or plan leaves its ticket available."""
    _require_current(ep, stop)
    if stop.kind == 'turn':
        runner.apply_action(ep.game, choice)
    elif stop.kind == 'event':
        apply_event = event_runner._apply_event if ep.pool else event_runner.apply_event
        apply_event(ep.game, choice)
    elif stop.kind == 'facility':
        if not isinstance(choice, dict) or choice.get('finish') is not True:
            raise ValueError('建设后缀缺少确认')
        apply_plan = planning_runner._apply_plan if ep.pool else planning_runner.apply_plan
        apply_plan(ep.game, choice['steps'])
    else:
        _buy(ep.game, choice, stop.kind == 'shop_final', pool=ep.pool)
        if stop.kind == 'shop_mid':
            ep.handled_mid.add(stop.turn)
    ep.serial += 1
    ep.pending = None


def deployed_advice(game, kind, coach_model, shop_model, *, pool=False):
    """Read a visible decision; return the same choice to the UI, training and evaluation."""
    _require_domain(game, pool)
    if kind not in KINDS:
        raise ValueError('未知的日本杯决策类别')
    if pool:
        _require_pool_stop(game, kind)
    domain = {'model_domain': 'fixed_six_extrapolation'} if pool else {}
    if kind in ('turn', 'event', 'facility'):
        from .jc_coach import coach_advice
        advice = coach_advice(game, coach_model, kind, pool=True) if pool else coach_advice(game, coach_model, kind)
        best = advice['best']
        if best is None:
            raise ValueError(f'当前局面没有可执行的 {kind} 候选')
        choice = dict(steps=best['steps'], finish=best['finish']) if kind == 'facility' else best['id']
        return {**advice, **domain, 'choice': choice}
    if kind == 'shop_mid':
        if not _can_shop_mid(game):
            raise ValueError('当前没有中期购物机会')
        mode = coach_model['profile']['midshop_mode']
        if mode == 'wait':
            choice = dict(status='wait', steps=[], points_before=game.skill_pt, points_after=game.skill_pt)
            return dict(kind=kind, mode=mode, choice=choice, **domain)
        if mode != 'early_candidate':
            raise ValueError('未知中期购物配置')
    elif kind == 'shop_final':
        if not pool:
            planning_runner._require_stop(game, shop=True)
        mode = 'official'
    from .jc_shop import shop_advice
    advice = shop_advice(game, shop_model, mode=mode, pool=True) if pool else shop_advice(game, shop_model, mode=mode)
    if advice['status'] not in ('wait', 'ready'):
        raise ValueError('购物模型无法给出可执行的选择')
    return dict(kind=kind, mode=mode, choice=advice, **domain)


def _deployed_choice(game, kind, *, coach_model, shop_model, pool):
    return deployed_advice(game, kind, coach_model, shop_model, pool=pool)['choice']


def make_policy(coach_model, shop_model, *, pool=False):
    return partial(_deployed_choice, coach_model=coach_model, shop_model=shop_model, pool=pool)


def advance(ep, stop_at=(), *, choose=None, trace=None):
    """Run through unrequested decisions; an optional read-only policy returns the executed choice."""
    targets = {stop_at} if isinstance(stop_at, str) else set(stop_at)
    if not targets <= KINDS | {'done'}:
        raise ValueError('未知停点类别')
    while True:
        stop = next_stop(ep)
        if stop.kind == 'done' or stop.kind in targets:
            return stop
        if choose is None:
            choice = baseline_choice(ep, stop)
        else:
            # Keep speculative code and failures off the authoritative episode. The deployed
            # encoders read only visible features; a chooser must use its own exploration RNG.
            observation_game = runner.fork_game(ep.game)
            rng = observation_game.rng.getstate()
            choice = choose(observation_game, stop.kind)
            if observation_game.rng.getstate() != rng:
                raise ValueError('决策函数不得消耗本局随机数')
        if trace is not None:
            if isinstance(choice, dict):
                selected = {'steps': deepcopy(choice['steps'])}
                if stop.kind == 'facility':
                    selected['finish'] = choice['finish']
            else:
                selected = choice
            if stop.kind.startswith('shop_'):
                prior_skills, prior_points = len(ep.game.skills), ep.game.skill_pt
            elif stop.kind == 'facility':
                prior_plan = len(ep.game.plan)
        apply_choice(ep, stop, choice)
        if trace is not None:
            if stop.kind.startswith('shop_'):
                executed = dict(purchased=list(ep.game.skills[prior_skills:]),
                                points_before=prior_points, points_after=ep.game.skill_pt)
            elif stop.kind == 'facility':
                executed = dict(steps=deepcopy(ep.game.plan[prior_plan:]), finish=not ep.game.planning)
            else:
                executed = selected
            trace.append(dict(kind=stop.kind, turn=stop.turn, serial=stop.serial,
                              choice=selected, executed=executed))


def reward(ep):
    """Require a real finished product and its 36 personal crossing times."""
    from practice_room.japan_cup.timing import evaluate_finished, is_finished_product
    _require_domain(ep.game, ep.pool)
    if not is_finished_product(ep.game):
        raise ValueError('需要已结算的完整育成成品')
    result = evaluate_finished(ep.game)
    if result['status'] != 'ok':
        raise ValueError(f"成品计时失败：{result.get('reason')}")
    times = [s['raw_seconds'] for s in result['samples']]
    if (len(times) != 36 or result['engine']['native_sha256'] != NATIVE_SHA256
            or not all(isfinite(t) and t > 0 for t in times)
            or abs(sum(times) / 36 - result['mean_raw_seconds']) > 1e-8
            or result['score'] != -result['mean_raw_seconds']):
        raise ValueError('成品计时证据与冻结口径不符')
    return result


def replay(ep, stop, choice, *, choose=None, future_seed=None):
    """Clone the current checkpoint, intervene once, and time only the finished fork."""
    branch = fork_episode(ep, future_seed)
    apply_choice(branch, stop, choice)
    advance(branch, choose=choose)
    return branch, reward(branch)


def play_timed(ep, *, choose=None, trace=None):
    advance(ep, choose=choose, trace=trace)
    return reward(ep)
