"""纯 Python 小型 REINFORCE。终局练习分是唯一学习奖励。"""
import sys
sys.dont_write_bytecode = True
if __name__ == '__main__':
    sys.modules['train_demo'] = sys.modules[__name__]
import argparse
import copy
import hashlib
import json
import random
import statistics
import time
from contextvars import ContextVar
from contextlib import contextmanager

import race_rules as race_rules  # Legacy public and mock entry point.

from engine import Practice, trace_result, run_episode as engine_run_episode
from practice_room.policies.legacy import (
    LegacyRandomPolicy as _RandomLegalPolicy, LegacyTinyPolicy, features,
)
from practice_room.policies.network import (
    EVENT_FEATURE_SIZE, FEATURE_VERSION, WEIGHT_NOTICE, _event_base_features,
    event_features, stable_text_features,
)

EXPLANATION = '它打完一局后，会按最后练习分微调选择，下一局更倾向选高分按钮。'
UPDATE_SCOPE = 'model_updates_before仅统计本次train_demo调用中已完成的更新，不代表模型历史累计版本。'
RULES_REPORT_NOTE = (
    '网络特征版本5使用独立初始化权重，仅支持固定的新规则内容身份。'
    ' 事件网络选择分类后的玩家选项，系统随机结果由引擎结算；事件来源和真实概率仍须独立核验。'
    '事件选项轨迹标签尚未独立校准，不能认定选项标签完全准确；奖励为属性分加可计算技能分的部分估计；不能证明完整评分或购技策略有效。')

UNIFIED_REPORT_NOTE = '独立V6统一完整配置：六剧情、卡值、继承、懒散及医疗；练习概率与部分评分非台服真值。'

_progress_callback = ContextVar('training_progress_callback', default=None)

@contextmanager
def training_progress(callback):
    token = _progress_callback.set(callback)
    try:
        yield
    finally:
        _progress_callback.reset(token)

def _progress(phase, episode=None):
    callback = _progress_callback.get()
    if callback is not None:
        callback(phase, episode)


class TinyPolicy(LegacyTinyPolicy):
    """Compatibility entry point; preserve train_demo.TinyPolicy for old weights."""


def run_episode(seed=1, policy='random', affinity=0, model=None, policy_rng=None,
                collect=False, event_policy=None, trace_steps=None, trace_context=None, *, preset_id=None):
    if policy == 'random' and model is None:
        model = _RandomLegalPolicy()
    if preset_id == 'island-rules-practice-v1':
        from practice_room.policies.training_checkpoint import content_identity, ROOT
        from practice_room.content import load_content
        content_identity(preset_id)
        return engine_run_episode(seed, policy, affinity, model, policy_rng, collect, event_policy, trace_steps, trace_context, preset_id=preset_id, content=load_content(ROOT / 'content-island-rules'))
    return engine_run_episode(seed, policy, affinity, model, policy_rng, collect, event_policy, trace_steps, trace_context, preset_id=preset_id)


def _model_identity(model):
    if model is None:
        return None
    fields = ('feature_version', 'inputs', 'hidden', 'outputs', 'w1', 'b1',
              'w2', 'b2', 'choice_weights', 'skill_weights')
    values = {key: getattr(model, key) for key in fields}
    payload = json.dumps(values, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return dict(type=type(model).__name__, feature_version=values['feature_version'],
                weights_sha256=hashlib.sha256(payload.encode('utf-8')).hexdigest())


def _seed_plan(seed, episodes, evaluation_seeds=None, evaluation_policy_seeds=None):
    groups = dict(training_game=[seed + 1000 + i for i in range(episodes)],
                  training_policy=[seed + 3000 + i for i in range(episodes)],
                  evaluation_game=list(range(seed + 9000, seed + 9012)) if evaluation_seeds is None else list(evaluation_seeds))
    groups['evaluation_policy'] = ([x + 700000 for x in groups['evaluation_game']]
                                   if evaluation_policy_seeds is None else list(evaluation_policy_seeds))
    if not groups['evaluation_game'] or len(groups['evaluation_game']) != len(groups['evaluation_policy']):
        raise ValueError('评估环境与策略种子须为相同长度的非空列表。')
    seen = set()
    for name, values in groups.items():
        if any(type(value) is not int for value in values) or len(set(values)) != len(values) or seen.intersection(values):
            raise ValueError('训练环境、训练策略、评估环境及评估策略种子须为互不重叠的整数集合：' + name)
        seen.update(values)
    return groups


def _score_coverage(game):
    breakdown = game.score_breakdown()
    ordinary = breakdown['ordinary']
    unknown = [{'skill': name, 'reason': ordinary.get('details', {}).get(name, {}).get('status', 'reason_unavailable')}
               for name in ordinary.get('unknown_skills', [])]
    unique = breakdown['unique']
    if unique.get('learned') and unique.get('value') is None:
        unknown.append({'skill': unique.get('name'), 'reason': unique.get('status', 'reason_unavailable')})
    return dict(unknown=unknown, missing_aptitudes=copy.deepcopy(ordinary.get('missing_aptitudes', {})),
                chain_conflicts=copy.deepcopy(ordinary.get('chain_conflicts', {})),
                unverified_details={name: detail.get('status', 'reason_unavailable')
                                    for name, detail in ordinary.get('details', {}).items()
                                    if detail.get('status') != 'community_table'},
                ordinary_complete=ordinary.get('complete'),
                raw_members_complete=ordinary.get('raw_members_complete'),
                fully_verified=ordinary.get('fully_verified'), unique_status=unique.get('status'),
                note='已知部分估计；完整官方分和台服收益未验证，未知链可能影响已计部分。')


def evaluate(seeds, affinity=0, policy='random', model=None, event_policy=None, policy_seeds=None, *, preset_id=None):
    seeds = list(seeds)
    policy_seeds = [seed + 700000 for seed in seeds] if policy_seeds is None else list(policy_seeds)
    if (not seeds or len(seeds) != len(policy_seeds) or
            any(type(x) is not int for x in seeds + policy_seeds) or
            len(set(seeds)) != len(seeds) or len(set(policy_seeds)) != len(policy_seeds) or
            set(seeds).intersection(policy_seeds)):
        raise ValueError('评估环境与策略种子须为相同长度、互不重叠的非空整数集合。')
    active_policy = event_policy if model is not None or event_policy != 'network' else 'uniform'
    story_uniform = preset_id in ('chrono-stories-practice-v1', 'island-rules-practice-v1', 'island-unified-all-enabled-v1') and active_policy == 'uniform'
    samples = []
    for seed, policy_seed in zip(seeds, policy_seeds):
        game = run_episode(seed, policy, affinity, model, random.Random(policy_seed), event_policy=active_policy, preset_id=preset_id)[0]
        samples.append(dict(seed=seed, policy_seed=policy_seed, score=game.score(),
                            failed=game.failed, practice_finished=game.done,
                            goals_passed=game.all_goal_results_passed,
                            score_coverage=_score_coverage(game),
                            content_identity=copy.deepcopy(getattr(game, 'content_identity', None))))
    scores = [sample['score'] for sample in samples]
    return dict(mean=round(statistics.mean(scores), 1),
                practice_finished=sum(s['practice_finished'] for s in samples),
                goals_passed=sum(s['goals_passed'] for s in samples), episodes=len(samples),
                failure_rate=sum(s['failed'] for s in samples) / len(samples),
                score_distribution=dict(min=min(scores), median=statistics.median(scores), max=max(scores)),
                effective_event_policy=active_policy, model=_model_identity(model), samples=samples,
                event_control_adapter='engine classified uniform' if story_uniform else None)


def _paired_report(before, after, random_result, simple_result):
    groups = dict(before=before, after=after, random=random_result, simple=simple_result)
    # Compatibility with callers that stub the legacy evaluate API in tests.
    if any('samples' not in group for group in groups.values()):
        return None
    rows = []
    if len({len(group['samples']) for group in groups.values()}) != 1 or not before['samples']:
        raise ValueError('配对评估样本数量不一致或为空。')
    for samples in zip(*(groups[name]['samples'] for name in ('before', 'after', 'random', 'simple'))):
        first = samples[0]
        if any((s['seed'], s['policy_seed']) != (first['seed'], first['policy_seed']) for s in samples):
            raise ValueError('配对评估种子不一致。')
        if any(s['content_identity'] != first['content_identity'] for s in samples):
            raise ValueError('配对评估内容身份不一致。')
        scores = dict(zip(('before', 'after', 'random', 'simple'), (s['score'] for s in samples)))
        rows.append(dict(seed=first['seed'], policy_seed=first['policy_seed'], scores=scores,
                         after_minus_before=scores['after'] - scores['before'],
                         after_minus_random=scores['after'] - scores['random'],
                         after_minus_simple=scores['after'] - scores['simple']))
    delta = statistics.mean(row['after_minus_before'] for row in rows)
    return dict(samples=rows, mean_after_minus_before=delta,
                conclusion='known_partial_score_improved' if delta > 0 else
                           'known_partial_score_declined' if delta < 0 else 'no_known_partial_score_change',
                note='配对差值仅为练习环境已知部分估计，非统计显著性、完整评分或台服收益。')


def _train_demo_impl(episodes=40, seed=1, affinity=0, model=None, event_policy=None, record_traces=True,
                     evaluation_seeds=None, evaluation_policy_seeds=None, *,
                     checkpoint_callback=None, resume_checkpoint=None, preset_id=None):
    if type(episodes) is not int or not 1 <= episodes <= 200:
        raise ValueError('练习局数须为1到200。默认40局。')
    if event_policy not in ('first','uniform','network'):
        raise ValueError('请明确选择事件练习策略：first、uniform 或 network。')
    if isinstance(model, TinyPolicy):
        model._check_version()
    evaluation_seeds = None if evaluation_seeds is None else list(evaluation_seeds)
    evaluation_policy_seeds = None if evaluation_policy_seeds is None else list(evaluation_policy_seeds)
    seeds_plan = _seed_plan(seed, episodes, evaluation_seeds, evaluation_policy_seeds)
    if model is None and any(seed + 100 in group for group in seeds_plan.values()):
        raise ValueError('新模型初始化种子须与训练及评估种子隔离。')
    from practice_room.policies import training_checkpoint as tc
    checkpointing = checkpoint_callback is not None or resume_checkpoint is not None
    identity = tc.content_identity(preset_id)
    env = tc.environment(preset_id) if checkpointing else None
    initial_identity = _model_identity(model)
    if model is not None:
        if type(model) is not tc.model_class(identity):
            raise ValueError('model and preset mismatch')
        model._check_version()
    initial_bytes = tc.encode_model(model, identity) if checkpointing and model is not None else None
    initial_codec_sha256 = hashlib.sha256(initial_bytes).hexdigest() if initial_bytes is not None else None
    config = dict(episodes=episodes, seed=seed, affinity=affinity, event_policy=event_policy,
                  record_traces=record_traces, evaluation_seeds=evaluation_seeds,
                  evaluation_policy_seeds=evaluation_policy_seeds, seed_plan=seeds_plan,
                  initial_model=initial_identity, initial_codec_sha256=initial_codec_sha256,
                  preset_id=identity['preset_id'], content_identity=identity)
    start = time.perf_counter()
    model_was_new = model is None
    model = copy.deepcopy(model) if model is not None else tc.model_class(identity)(seed+100)
    seeds = seeds_plan['evaluation_game']
    policy_seeds = seeds_plan['evaluation_policy']
    baseline, history, episode_traces = None, [], []
    phase = 'evaluate_before'
    current = None
    context = None
    scope = UPDATE_SCOPE
    try:
        if resume_checkpoint is not None:
            state, model = tc.decode(resume_checkpoint, env)
            required = {'config', 'next_episode', 'baseline', 'history', 'episode_traces',
                        'before', 'random', 'simple'}
            if (type(state) is not dict or set(state) != required or
                    tc.canonical_value_bytes(state['config']) != tc.canonical_value_bytes(config)):
                raise ValueError('training configuration mismatch')
            next_episode = state['next_episode']
            history, episode_traces = state['history'], state['episode_traces']
            if (type(next_episode) is not int or not 1 <= next_episode <= episodes
                    or type(history) is not list or len(history) != next_episode):
                raise ValueError('invalid training history')
            if any(type(x) not in (int, float) for x in history):
                raise ValueError('invalid training score')
            baseline = history[0]
            for score in history:
                baseline = .85 * baseline + .15 * score
            if type(state['baseline']) not in (int, float) or baseline != state['baseline']:
                raise ValueError('invalid moving baseline')
            if type(episode_traces) is not list or len(episode_traces) != (next_episode if record_traces else 0):
                raise ValueError('invalid training traces')
            before, random_result, simple_result = state['before'], state['random'], state['simple']
        else:
            next_episode = 0
            _progress(phase)
            before = evaluate(seeds,affinity,model=model,event_policy=event_policy,policy_seeds=policy_seeds,preset_id=preset_id)
            phase = 'evaluate_random'
            _progress(phase)
            random_result = evaluate(seeds,affinity,event_policy=event_policy,policy_seeds=policy_seeds,preset_id=preset_id)
            phase = 'evaluate_simple'
            _progress(phase)
            simple_result = evaluate(seeds,affinity,'simple',event_policy=event_policy,policy_seeds=policy_seeds,preset_id=preset_id)
        for episode in range(next_episode, episodes):
            steps = [] if record_traces else None
            context = {} if record_traces else None
            game_seed, policy_seed = seeds_plan['training_game'][episode], seeds_plan['training_policy'][episode]
            current = (dict(episode=episode+1, seed=game_seed, policy_seed=policy_seed,
                            model_updates_before=episode, updates_scope=scope, status='in_progress',
                            failure_reason=None, initial_logs=[], result=None, steps=steps)
                       if record_traces else None)
            if current is not None:
                episode_traces.append(current)
            phase = 'episode'
            _progress(phase, episode + 1)
            g,trajectory = run_episode(game_seed,affinity=affinity,model=model,
                                       policy_rng=random.Random(policy_seed),collect=True,
                                       event_policy=event_policy, trace_steps=steps, trace_context=context, preset_id=preset_id)
            score = g.score()
            if current is not None:
                current.update(initial_logs=context.get('initial_logs', []), result=trace_result(g),
                               status='complete', failure_reason='练习目标或资格失败' if g.failed else None)
            if baseline is None:
                baseline = score
            advantage = max(-3.0,min(3.0,(score-baseline)/1000))
            phase = 'model_update'
            _progress(phase, episode + 1)
            try:
                model.update(trajectory,advantage)
            except Exception:
                if current is not None:
                    for step in current['steps']:
                        if step['included_in_trajectory']:
                            step['used_for_training'] = None  # 更新中失败，部分应用与否未知。
                raise
            if current is not None:
                for step in current['steps']:
                    step['used_for_training'] = step['included_in_trajectory']
            baseline = .85*baseline+.15*score
            history.append(score)
            current = None
            if checkpoint_callback is not None:
                phase = 'checkpoint_callback'
                candidate = dict(config=config, next_episode=episode + 1, baseline=baseline,
                                 history=history, episode_traces=episode_traces, before=before,
                                 random=random_result, simple=simple_result)
                checkpoint_callback(tc.encode(candidate, model, env))
        phase = 'evaluate_after'
        _progress(phase)
        after = evaluate(seeds,affinity,model=model,event_policy=event_policy,policy_seeds=policy_seeds,preset_id=preset_id)
    except Exception as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc), 'phase': phase}
        if current is not None:
            current['status'] = 'failed'
            current['failure_reason'] = failure.copy()
            if context is not None:
                current['initial_logs'] = context.get('initial_logs', [])
                if current['result'] is None:
                    current['result'] = context.get('result')
        # 保留原异常类型和堆栈；调用方可序列化该属性并恢复已收集的记录。
        exc.partial_traces = {'episode_traces': episode_traces, 'history': history.copy(),
                              'failure': failure, 'updates_scope': scope}
        raise
    report = dict(seed=seed,affinity=affinity,episodes=episodes,seconds=round(time.perf_counter()-start,2),
                  random=random_result,simple=simple_result,before=before,after=after,history=history,
                  episode_traces=episode_traces, updates_scope=scope,
                  evaluation=dict(seed_sets=seeds_plan, paired=_paired_report(before, after, random_result, simple_result),
                                  model_initialization_seed=seed+100 if model_was_new else None,
                                  model_initialization_note='existing model origin unknown' if not model_was_new else 'new ' + type(model).__name__,
                                  action_budget='run until game.done; no numeric action cap; same engine rule for all groups',
                                  content='per-sample content_identity', content_identity=identity,
                                  requested_event_policy=event_policy,
                                  control_event_policy_note='network without model uses uniform' if event_policy == 'network' else 'same requested event policy'),
                  explanation=EXPLANATION,event_policy=event_policy,
                  note=(UNIFIED_REPORT_NOTE if identity['preset_id'] == 'island-unified-all-enabled-v1' else RULES_REPORT_NOTE if identity['preset_id'] == 'island-rules-practice-v1' else WEIGHT_NOTICE
                        +' 事件选项轨迹标签尚未独立校准，不能认定选项标签完全准确。事件网络把未知结果当作可选练习分支；奖励为属性分加可计算技能分的部分估计；不能证明完整评分或购技策略有效。'))
    return model,report


def train_demo(episodes=40, seed=1, affinity=0, model=None, event_policy=None, record_traces=True,
               evaluation_seeds=None, evaluation_policy_seeds=None, *, checkpoint_callback=None,
               resume_checkpoint=None, preset_id=None):
    try:
        return _train_demo_impl(episodes, seed, affinity, model, event_policy, record_traces,
                                evaluation_seeds, evaluation_policy_seeds, checkpoint_callback=checkpoint_callback,
                                resume_checkpoint=resume_checkpoint, preset_id=preset_id)
    except Exception as exc:
        if not hasattr(exc, 'partial_traces'):
            exc.partial_traces = {'episode_traces': [], 'history': [], 'updates_scope': UPDATE_SCOPE,
                                  'failure': {'type': type(exc).__name__, 'message': str(exc),
                                              'phase': 'validation_or_setup'}}
        raise


def main():
    parser = argparse.ArgumentParser(description=EXPLANATION)
    parser.add_argument('--episodes',type=int,default=40)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--affinity',type=int,default=0)
    parser.add_argument('--event-policy',choices=['first','uniform','network'],required=True,help='事件练习策略，不代表真实概率')
    parser.add_argument('--evaluation-seeds', type=int, nargs='+', help='留出环境种子；默认12个')
    parser.add_argument('--evaluation-policy-seeds', type=int, nargs='+', help='对应的策略种子')
    parser.add_argument('--preset-id', choices=['island-unified-all-enabled-v1'], default='island-unified-all-enabled-v1')
    parser.add_argument('--json', action='store_true', help='输出完整报告 JSON')
    parser.add_argument('--no-traces', action='store_true', help='省略逐动作训练轨迹')
    args = parser.parse_args()
    _,r = train_demo(args.episodes,args.seed,args.affinity,event_policy=args.event_policy,
                     record_traces=not args.no_traces, evaluation_seeds=args.evaluation_seeds,
                     evaluation_policy_seeds=args.evaluation_policy_seeds, preset_id=args.preset_id)
    if args.json:
        print(json.dumps(r, ensure_ascii=True, allow_nan=False))
        return
    for key,label in [('random','乱点'),('simple','简单规则'),('before','训练前'),('after','训练后')]:
        v = r[key]
        print(f'{label}：平均练习分 {v["mean"]}；练习结束 {v["practice_finished"]}/{v["episodes"]}；九目标有记录达标 {v["goals_passed"]}/{v["episodes"]}（URA比赛名次为练习假设）')
    print(f'训练{r["episodes"]}局，用时{r["seconds"]}秒。种子{args.seed}。')
    print(r['note'])


if __name__ == '__main__':
    main()
