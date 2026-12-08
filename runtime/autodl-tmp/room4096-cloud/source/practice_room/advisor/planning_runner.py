"""Offline planning and final-shop checkpoints with the deployed V1/V2 policies."""
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import event_policy, event_runner, runner
from .event_features import encode_event
from .runner import fork_game, new_game


EVENT_MODEL_SHA256 = 'a5db35d282abe3da2145cf3ce808f96eb710da675d2fb4c332c5e582c255671e'
_EVENT_MODEL = Path(__file__).resolve().parents[2] / 'models' / 'island-six-events-v2.json'


@lru_cache(maxsize=1)
def _event_model():
    if sha256(_EVENT_MODEL.read_bytes()).hexdigest() != EVENT_MODEL_SHA256:
        raise ValueError('事件权重与冻结的 V2 不符')
    model = event_policy.load_event_model(_EVENT_MODEL)
    if sha256(_EVENT_MODEL.read_bytes()).hexdigest() != EVENT_MODEL_SHA256:
        raise ValueError('加载期间事件权重发生变化')
    return model


def _event_choice(game):
    rng = game.rng.getstate()
    labels = [row['label'] for row in game._event_view()['choices']]
    obs = encode_event(game)
    options = obs['actions']
    if ([a['id'] for a in options] != list(range(len(labels)))
            or [a['label'] for a in options] != labels):
        raise ValueError('事件选项与本局页面不符')
    ranked = event_policy.rank_event(_event_model(), obs)
    valid = [a['id'] for a in options if a['selectable']]
    if not ranked or sorted(r['id'] for r in ranked) != valid:
        raise ValueError('事件排序未覆盖全部可选项')
    scores = [r['score'] for r in ranked]
    if not all(isfinite(v) for v in scores) or scores != sorted(scores, reverse=True):
        raise ValueError('事件排序分数无效')
    if rng != game.rng.getstate():
        raise ValueError('事件推荐消耗了游戏随机数')
    return ranked[0]['id']


def advance_to_planning(game, *, trace=None):
    """Stop before a facility decision or final purchase, or return 'done' on termination."""
    event_runner._require_six_card_episode(game)
    while not game.done:
        game._require_no_race_pending()
        turn = game.turn
        if game.pending_events:
            current = game._classified_pending()
            if current['automatic']:
                kind, index = 'automatic', None
                game.resolve_automatic_event()
            elif len(current['choices']) == 1:
                kind, index = 'single', 0
                game.choose_event(index, selected_by='first')
            elif len(current['choices']) >= 2:
                kind, index = 'multi', _event_choice(game)
                event_runner.apply_event(game, index)
            else:
                raise ValueError('手选事件缺少选项')
            if trace is not None:
                trace.append(dict(turn=turn, kind=kind, title=current['title'], index=index))
        elif (conflict := runner._conflict(game)) is not None:
            game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
            if trace is not None:
                trace.append(dict(turn=turn, kind='conflict', race_turn=conflict['turn'], source='gamewith'))
        elif game.planning:
            return 'facility'
        elif game.final_shop:
            return 'shop'
        else:
            action = event_runner.frozen_turn_action(game)
            runner.apply_action(game, action)
            if trace is not None:
                trace.append(dict(turn=turn, kind='turn', action=action))
    return 'done'


def _require_stop(game, *, shop=False):
    event_runner._require_six_card_episode(game)
    _require_stable_stop(game, shop=shop)


def _require_stable_stop(game, *, shop=False):
    game._require_no_race_pending()
    if (game.done or game.pending_events or game.turn_in_progress or runner._conflict(game) is not None
            or not (game.final_shop and not game.planning if shop else game.planning and not game.final_shop)):
        raise ValueError('当前不是可执行的终局商店或建设停点')


@contextmanager
def _transaction(game):
    # Keep the original live RNG object on rollback as in Practice.step.
    rng = game.rng
    rng_state = rng.getstate()
    state = deepcopy(vars(game), {id(rng): rng})
    try:
        yield
    except Exception:
        vars(game).clear()
        vars(game).update(state)
        rng.setstate(rng_state)
        raise


def baseline_plan(game):
    """Preview the real legacy recommender's suffix, preserving the existing prefix."""
    _require_stop(game)
    return _baseline_plan(game)


def _baseline_plan(game):
    copy = fork_game(game)
    copy.recommend()
    return copy.plan[len(game.plan):]


def apply_plan(game, steps, *, finish=True):
    """Append actual engine steps atomically; optionally stop again at a longer prefix."""
    _require_stop(game)
    _apply_plan(game, steps, finish=finish)


def _apply_plan(game, steps, *, finish=True):
    if type(steps) not in (tuple, list) or type(finish) is not bool:
        raise ValueError('建设后缀或确认标志无效')
    with _transaction(game):
        for step in steps:
            if (not isinstance(step, dict) or type(step.get('type')) is not int
                    or type(step.get('branch')) is not bool):
                raise ValueError('建设项必须指定设施类型和分支')
            game.choose_facility(step['type'], step['branch'])
            actual = game.plan[-1]
            if any(k in step and (type(step[k]) is not int or actual[k] != step[k])
                   for k in ('level', 'cost')):
                raise ValueError('本局可建设等级或消耗已变化')
        if finish:
            game.finish_plan()


def apply_facility(game, mode='old', model=None):
    """Execute one complete phase and return the suffix that was actually appended."""
    _require_stop(game)
    prefix_size = len(game.plan)
    if mode == 'old':
        with _transaction(game):
            game.recommend()
    elif mode == 'new':
        from .facility_planner import facility_advice
        advice = facility_advice(game, model)
        if advice['finish'] is not True:
            raise ValueError('建设推荐缺少确认')
        apply_plan(game, advice['steps'])
    else:
        raise ValueError('未知建设策略')
    return deepcopy(game.plan[prefix_size:])


def advance_to_shop(game, facility='old', model=None, *, trace=None):
    """Finish remaining phases once per construction arm, leaving the shop untouched."""
    if facility not in ('old', 'new'):
        raise ValueError('未知建设策略')
    while (stop := advance_to_planning(game, trace=trace)) == 'facility':
        steps = apply_facility(game, facility, model)
        if trace is not None:
            trace.append(dict(turn=game.turn, phase=game.plan_phase, kind='facility', steps=steps))
    return stop


def finish_shop(game, mode='old', *, advice=None):
    """Settle one shop arm on its own fork; return the engine's terminal known score."""
    _require_stop(game, shop=True)
    if mode not in ('old', 'new') or mode == 'old' and advice is not None:
        raise ValueError('未知购物策略或额外建议')
    with _transaction(game):
        if mode == 'old':
            runner._buy_final_skills(game)
        else:
            if advice is None:
                from .skill_budget import skill_advice
                advice = skill_advice(game)
            if (advice['status'] != 'ready' or advice['phase'] != 'final_shop'
                    or advice['points_before'] != game.skill_pt):
                raise ValueError('技能建议与本局终局商店不符')
            for step in advice['steps']:
                points = game.skill_pt
                game.buy_skill(step['name'])
                if type(step['cost']) is not int or points - game.skill_pt != step['cost']:
                    raise ValueError('技能实际价格与建议不符')
            if game.skill_pt != advice['points_after']:
                raise ValueError('技能点余额与建议不符')
        game.finish_episode()
        return game.score()
