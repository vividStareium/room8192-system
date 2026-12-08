"""Offline deck search. Source episodes, tournament episodes and confirmation are disjoint."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics

from practice_room.advisor import jc_deck_trial as trial
from practice_room.content.user_island import DEFAULT_DECK, user_deck_pool


FIT = (101000, 101001)
TOURNAMENT = tuple(range(101500, 101504))
CONFIRM = tuple(range(102000, 102016))
SCHEMA = trial.SCHEMA
WIDE_SHA = 'ac24e6b7d752628273da638c2886dae27b40cbadb7f67bcc0e81b5b97881d467'
BENCHMARK_SHA = 'ece737c88b82883ff36c3f9d7c8f034d5a9ebe4c23d3dcece346d7f48681d737'


SCORER_HASHES = {
    'timing.py':'7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
    'skills.py':'90242f4f04ee3c1c165ce74003da484882af3fdc6d468f8e1c437077e4009c6d',
}


def check_scorer():
    base = Path(trial.timing.__file__).parent
    if any(sha256((base/name).read_bytes()).hexdigest() != expected
           for name,expected in SCORER_HASHES.items()):
        raise ValueError('正式日本杯计时或技能映射与冻结版本不符')


@cache
def check_neutral_shop():
    import inspect
    from practice_room.advisor import jc_shop, skill_budget
    names=('neutral_shop_advice','_compare','_purchase','_resolve')
    code='\n'.join(inspect.getsource(getattr(jc_shop,name)) for name in names)
    observed=sha256(code.encode()).hexdigest()
    budget=sha256(Path(skill_budget.__file__).read_bytes()).hexdigest()
    if (observed!='308d69f16d24f1e08987ad9b2855de3c7ca52ddbd9bbf83f8ad93b45a090aaab'
            or budget!='c1d97c23008164b1340c2cecad3ca1d02f924fe6a322f8453e2e059edf124608'
            or set(jc_shop.ADMITTED)!={'global','approximate','partial'}):
        raise ValueError('公共终局购技实现与候选赛前冻结来源不一致')
    return observed


def labels():
    return {row['card_id']: row for row in user_deck_pool()['cards']}


def deck_id(deck):
    return '|'.join(f'{cid}@{lv}' for cid, lv in deck)


def distance(deck):
    return len(set(deck) - set(DEFAULT_DECK))


def design(decks):
    """Greedy deterministic coverage of pair identities, type counts and friend strata."""
    from itertools import combinations
    pool = labels()
    quotas = (1, 25, 12, 12, 12, 1)
    if not set(decks) <= set(trial.candidates()):
        raise ValueError("训练牌组须锁定塔克 Lv50")
    covered = Counter()
    features = {}
    for deck in decks:
        ids = sorted(cid for cid, _ in deck)
        types = tuple(sorted(pool[cid]['type'] for cid in ids))
        features[deck] = [('card', cid) for cid in ids]
        features[deck] += [('pair', a, b) for a, b in combinations(ids, 2)]
        features[deck] += [('mix', types), ('friend', 'tucker-bryne-instinct' in ids)]
    order = (5, 0, 4, 2, 3, 1)
    selected = []
    for lap in range(max(quotas)):
        for n in order:
            if lap >= quotas[n]:
                continue
            options = (d for d in decks if distance(d) == n and d not in selected)
            def priority(d):
                features_d = features[d]
                balance = sum((8 if f[0] == 'mix' else 4 if f[0] == 'friend' else 1)
                              / (1 + covered[(n, f)]) for f in features_d)
                return -balance, deck_id(d)
            best = min(options, key=priority)
            selected.append(best)
            covered.update((n, feature) for feature in features[best])
    return selected


def compact(game):
    receipt = trial.evaluate_pool_finished(game)
    if (receipt['status'] != 'ok' or receipt['sample_count'] != 36
            or receipt['preset']['gate_schedule_sha256'] != trial.timing.GATE_SHA
            or receipt['engine']['native_sha256'] != trial.NATIVE_SHA):
        raise ValueError('未获得固定36场计时：' + str(receipt.get('reason')))
    return dict(mean_raw_seconds=receipt['mean_raw_seconds'],
                raw_seconds=[s['raw_seconds'] for s in receipt['samples']],
                native_input_sha256=receipt['export']['native_input_sha256'],
                opponents_sha256=receipt['preset']['opponents_sha256'],
                selected_sha256=game.content_identity['selected_sha256'],
                skill_coverage=receipt['skill_coverage']['counts'],
                deck=receipt['export']['deck'], stats=receipt['export']['display_stats'])


def natural(deck, seed, timed_shop=False):
    shop_sha = check_neutral_shop() if timed_shop else None
    game = trial.grow(deck, seed, timed_shop=timed_shop)
    row = compact(game)
    row.update(seed=seed, deck_id=deck_id(deck), shop='pool_time' if timed_shop else 'budget')
    if timed_shop:
        row['neutral_functions_sha256'] = shop_sha
        row['shop_candidates'] = game.deck_trial_portfolios
        best = game.deck_trial_portfolios[0]
        if (best['native_input_sha256'] != row['native_input_sha256'] or
                abs(best['mean_raw_seconds'] - row['mean_raw_seconds']) > 1e-8):
            raise ValueError('实际购买后成品与封存套餐计时不一致')
    return row


def key(deck, seed):
    return f'{seed}/{deck_id(deck)}'


def save(path, payload):
    # Only the coordinator writes the formal report; a failed replace preserves the prior receipt.
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent,
                                     prefix=path.name+'.', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def card_rows(deck, pool):
    return [dict(card_id=cid, name=pool[cid]['name'], level=lv) for cid, lv in deck]



def predict_decks(all_decks, fitted, records):
    import numpy as np
    from itertools import combinations, combinations_with_replacement
    if not set(fitted) <= set(all_decks) <= set(trial.candidates()):
        raise ValueError('训练及排序只接受锁塔克的组合')
    pool = labels()
    ids = sorted(pool)
    types = sorted({r['type'] for r in pool.values()})
    features = ([('card', cid) for cid in ids] + [('pair', a,b) for a,b in combinations(ids, 2)]
                + [('type_pair', a,b) for a,b in combinations_with_replacement(types,2)])

    def vector(deck):
        found = {cid for cid, _ in deck}
        counts = Counter(pool[cid]['type'] for cid in found)
        values = []
        for kind, *args in features:
            if kind == 'card':
                values.append(float(args[0] in found))
            elif kind == 'pair':
                values.append(0.5 * all(a in found for a in args))
            else:
                a, b = args
                pairs = counts[a]*counts[b] if a != b else counts[a]*(counts[a]-1)/2
                values.append(0.4*pairs)
        return values

    x_all = np.array([vector(d) for d in all_decks])
    x = np.array([vector(d) for d in fitted])
    y = np.array([statistics.fmean(records[key(d,s)]['mean_raw_seconds'] for s in FIT) for d in fitted])
    # Leave out entire decks (including both source episodes) to select ridge strength.
    center = x.mean(axis=0)
    x0 = x-center
    u, singular, vt = np.linalg.svd(x0,full_matrices=False)
    u_y = u.T @ (y-y.mean())
    errors = {}
    for alpha in (0.1, 1.0, 5.0, 20.0, 80.0):
        smoother = singular**2 / (singular**2 + alpha)
        residual = y - (y.mean() + u @ (smoother*u_y))
        leverage = 1/len(y) + (u**2) @ smoother
        errors[alpha] = float(np.sqrt(np.mean((residual/(1-leverage))**2)))
    alpha = min(errors, key=errors.get)
    weights = vt.T @ (singular/(singular**2+alpha)*u_y)
    intercept = float(y.mean() - center @ weights)
    predictions = x_all @ weights + intercept
    order = sorted(range(len(all_decks)), key=lambda i:(float(predictions[i]), deck_id(all_decks[i])))
    ranked = [dict(deck_id=deck_id(all_decks[i]), predicted_seconds=float(predictions[i]),
                   in_fit=all_decks[i] in fitted) for i in order]
    model = dict(kind='ridge_card_identity_card_pair_type_pair',features=features, weights=weights.tolist(),
                 intercept=intercept,alpha=alpha,loo_deck_rmse_seconds=errors[alpha],
                 loo_grid={str(k):v for k,v in errors.items()},ranking=ranked)
    return model


def tournament_decks(model, fitted, all_decks, records):
    if not set(fitted) <= set(all_decks) <= set(trial.candidates()):
        raise ValueError('候选赛只接受锁塔克的组合')
    by_id = {deck_id(d):d for d in all_decks}
    # Guarantee that at least six previously unmeasured predictions get direct timing.
    unseen = [by_id[r['deck_id']] for r in model['ranking'] if not r['in_fit']][:6]
    measured = sorted((d for d in fitted if d != DEFAULT_DECK),
                      key=lambda d: (statistics.fmean(records[key(d,s)]['mean_raw_seconds'] for s in FIT),
                                     deck_id(d)))[:3]
    predicted_best = by_id[model['ranking'][0]['deck_id']]
    primary = list(dict.fromkeys([DEFAULT_DECK, predicted_best, *unseen, *measured]))
    finalists = list(primary)
    ranking = [by_id[row['deck_id']] for row in model['ranking']]
    # Coverage checks inspect card identity only, before any tournament clock is read.
    if all(distance(d)<4 for d in primary):
        finalists.append(next(d for d in ranking if distance(d)>=4 and d not in finalists))
    return finalists


def means(decks, seeds, records):
    return sorted([(statistics.fmean(records[key(d,s)]['mean_raw_seconds'] for s in seeds), d)
                   for d in decks], key=lambda item:(item[0], deck_id(item[1])))


def summarize(report, challenger, records, ranked):
    pool = labels()
    base = [records[key(DEFAULT_DECK,s)]['mean_raw_seconds'] for s in CONFIRM]
    other = [records[key(challenger,s)]['mean_raw_seconds'] for s in CONFIRM]
    diffs = [b-a for a,b in zip(base,other,strict=True)]
    delta = statistics.fmean(diffs)
    half = 2.13144954556 * statistics.stdev(diffs) / math.sqrt(len(diffs))
    result = 'swap' if delta+half < 0 else 'keep' if delta-half > 0 else 'inconclusive'
    outgoing = [card for card in DEFAULT_DECK if card not in challenger]
    incoming = [card for card in challenger if card not in DEFAULT_DECK]
    interpretation = ('独立复核支持入围挑战组用时更短。' if result == 'swap' else
                      '入围挑战组的留出均值更慢，保留原组。' if delta > 0 else
                      '独立复核尚不足以支持替换，保留原组并可试用入围挑战组。')
    stages = {
        'fit':dict(decks=len(report['protocol']['fit_decks']),source_seeds=list(FIT),shop='skill_budget.skill_advice',
                   role='旧初筛中含塔克的实测组，预测沿用原组合模型的冻结顺序'),
        'tournament':dict(decks=len(ranked),source_seeds=list(TOURNAMENT),
                          shop='jc_shop.neutral_shop_advice',
                          role='公共计时购物，比较原组与候选，按实测封存非原组中的样本最快组'),
        'confirmation':dict(decks=2,source_seeds=list(CONFIRM),shop='jc_shop.neutral_shop_advice',
                            role='按原组和同一封存挑战组复用既有16对公共计时购物回执'),
    }
    limits = [interpretation, '入围挑战组在候选赛非原组中样本最快，原组也参加同场排名。',
              '封存挑战组在独立育成种子上与原组配对；95% t区间以16个育成差为样本。',
              '塔克 Lv50 约束在采样后追加。252套沿用旧预测排序；实测数量按含塔克的不同牌组计。独立确认沿用原回执。',
              '训练初筛共用终局评价预算；候选赛和独立复核统一用终局候选实测购技。各阶段内同养法。',
              '采用当前练习收录等级、原槽位保留规则、17个原合成对手与固定36场；台服效果尚未实证。',
              '技能身份、发动和效果覆盖受正式计时器限制；逐匹覆盖计数随回执保存。']
    return dict(status='ready', reason=None, policy='共用面板规则、首项事件和推荐建设。初筛用评价预算，候选赛及复核用日本杯实测选购',
                stages=stages, candidate_role='入围挑战组（候选赛非原组中样本最快）',
                interpretation=interpretation, recommended_deck=card_rows(challenger if result=='swap' else DEFAULT_DECK,pool),
                candidate_tournament_rank=next(i for i,(_,d) in enumerate(ranked,1) if d==challenger),
                reference_tournament_rank=next(i for i,(_,d) in enumerate(ranked,1) if d==DEFAULT_DECK),
                metric='mean_raw_seconds',races_per_horse=36,screen_n=len(FIT),validation_n=len(CONFIRM),
                recommendation=result, deck=card_rows(challenger,pool), reference_deck=card_rows(DEFAULT_DECK,pool),
                outgoing_cards=card_rows(outgoing,pool), incoming_cards=card_rows(incoming,pool),
                outgoing=card_rows(outgoing,pool)[0] if len(outgoing)==1 else None,
                incoming=card_rows(incoming,pool)[0] if len(incoming)==1 else None,
                reference_mean_seconds=statistics.fmean(base),candidate_mean_seconds=statistics.fmean(other),
                delta_seconds=delta, ci95_seconds=[delta-half,delta+half], differences_seconds=diffs,
                faster_seeds=sum(d<0 for d in diffs), top3=[dict(deck=card_rows(d,pool),mean_raw_seconds=m)
                                                            for m,d in ranked[:3]],
                measured_combinations=len({r['deck_id'] for r in records.values()}),
                universe_size=len(trial.candidates()),limitations=limits, schema=SCHEMA,
                locked_card=dict(card_id=trial.LOCKED_CARD[0],level=trial.LOCKED_CARD[1]),
                confirmation_reused=True,historical_universe_size=462,historical_measured_combinations=80)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def validate_receipt(row, deck, seed, timed):
    expected = [dict(card_id=cid,level=level) for cid,level in deck]
    seconds = row['raw_seconds']
    if (row['seed'] != seed or row['deck_id'] != deck_id(deck) or row['deck'] != expected
            or row['shop'] != ('pool_time' if timed else 'budget') or len(seconds) != 36
            or not all(math.isfinite(v) and v>0 for v in seconds)
            or not math.isclose(statistics.fmean(seconds),row['mean_raw_seconds'],rel_tol=0,abs_tol=1e-9)):
        raise ValueError('原回执牌组、顺序、等级、种子、购技路径或逐场计时不符')
    if timed:
        best = row['shop_candidates'][0]
        if (row['neutral_functions_sha256'] != check_neutral_shop() or best['sample_count']!=36
                or row['native_input_sha256'] != best['native_input_sha256']
                or row['mean_raw_seconds'] != best['mean_raw_seconds']):
            raise ValueError('原终局购物策略或正式计时输入不符')


def restricted_selection(wide_rank, wide_finalists, tournament_rows):
    """The selector receives only frozen predictions and pre-confirmation tournament data."""
    eligible = {deck_id(d):d for d in trial.candidates()}
    ranking = [row for row in wide_rank if row['deck_id'] in eligible]
    if len(ranking)!=252 or {r['deck_id'] for r in ranking} != set(eligible):
        raise ValueError('锁定后的冻结排名未完整覆盖252组')
    finalists = [eligible[d] for d in wide_finalists if d in eligible]
    expected = {key(d,s) for d in finalists for s in TOURNAMENT}
    if set(tournament_rows) != expected:
        raise ValueError('受限择优只接受四个候选赛种子的完整合格回执')
    for d in finalists:
        for seed in TOURNAMENT:
            validate_receipt(tournament_rows[key(d,seed)],d,seed,True)
    ranked = means(finalists,TOURNAMENT,tournament_rows)
    challenger = next(d for _,d in ranked if d != DEFAULT_DECK)
    return ranking, finalists, ranked, challenger


def restrict_report(wide):
    # The original file was written using these exact JSON serialization settings.
    raw = json.dumps(wide,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    if sha256(raw).hexdigest()!=WIDE_SHA:
        raise ValueError('历史全卡池文件与已交付的字节指纹不符')
    protocol = wide['protocol']
    observation = wide['execution_evidence']['pre_confirmation_observation']
    if (digest(wide['frozen'])!=wide['frozen_sha256'] or observation['confirmation_records']!=0
            or observation['frozen_sha256']!=wide['frozen_sha256']
            or protocol['fit']!=list(FIT) or protocol['tournament']!=list(TOURNAMENT)
            or protocol['confirm']!=list(CONFIRM) or protocol['policy']!=trial.POLICY
            or protocol['scorer_files']!=SCORER_HASHES or protocol['gate_sha256']!=trial.timing.GATE_SHA
            or protocol['native_sha256']!=trial.NATIVE_SHA):
        raise ValueError('旧封存、种子区间、规则养法或计时来源不符')
    eligible = {deck_id(d):d for d in trial.candidates()}
    wide_records = wide['records']
    selection_rows = {key(eligible[d],s):wide_records[key(eligible[d],s)]
                      for d in wide['tournament_decks'] if d in eligible for s in TOURNAMENT}
    ranking,finalists,ranked,challenger = restricted_selection(
        wide['model']['ranking'],wide['tournament_decks'],selection_rows)
    if deck_id(challenger)!=wide['frozen']['challenger']:
        raise ValueError('最快合格挑战组有变，不能沿用旧确认成绩')
    old_times = {row['deck_id']:row['mean_raw_seconds'] for row in wide['frozen']['tournament_ranking']}
    if any(old_times[deck_id(d)]!=m for m,d in ranked):
        raise ValueError('候选赛均值与原封存不符')

    fitted = [eligible[d] for d in protocol['fit_decks'] if d in eligible]
    records = dict(selection_rows)
    for deck in fitted:
        for seed in FIT:
            k = key(deck,seed)
            validate_receipt(wide_records[k],deck,seed,False)
            records[k] = wide_records[k]
    # Confirmation is accessed only after the tournament winner matches the old freeze.
    confirmation_hashes = {}
    for deck in (DEFAULT_DECK,challenger):
        for seed in CONFIRM:
            k = key(deck,seed)
            validate_receipt(wide_records[k],deck,seed,True)
            records[k] = wide_records[k]
            confirmation_hashes[k] = digest(records[k])
    frozen = dict(challenger=deck_id(challenger),criterion='fastest eligible non-reference tournament mean',
                  tournament_ranking=[dict(deck_id=deck_id(d),mean_raw_seconds=m) for m,d in ranked])
    report = dict(schema=SCHEMA,status='complete',native_sha256=trial.NATIVE_SHA,
                  protocol=dict(protocol,fit_decks=[deck_id(d) for d in fitted],
                                constraint_added_after_collection=True,
                                locked_card=dict(card_id=trial.LOCKED_CARD[0],level=trial.LOCKED_CARD[1])),
                  model=dict(wide['model'],ranking=ranking,training_universe_size=462,
                             original_fit_count=len(protocol['fit_decks']),refitted=False),
                  tournament_decks=[deck_id(d) for d in finalists],records=records,
                  frozen=frozen,frozen_sha256=digest(frozen),
                  reuse=dict(wide_file_sha256=WIDE_SHA,original_frozen_sha256=wide['frozen_sha256'],
                             original_observation=observation,challenger_unchanged=True,
                             source_receipt_hashes=confirmation_hashes,new_episodes=0),
                  historical_wide_report=wide)
    report['summary']=summarize(report,challenger,records,ranked)
    return report


def run(jobs=1, scratch=None, *, source=None):
    """Rebuild the current report from the pinned prior experiment, without adding episodes."""
    check_scorer()
    current=json.loads((source or trial.REPORT).read_bytes())
    wide=current['historical_wide_report'] if current.get('schema')==SCHEMA else current
    result=restrict_report(wide)
    if source is not None or current!=result:
        save(trial.REPORT,result)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='已封存的原462组报告或含完整历史证据的受限报告')
    parser.add_argument('--jobs',type=int,choices=range(1,7),default=1,help=argparse.SUPPRESS)
    parser.add_argument('--scratch',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    run(args.jobs,args.scratch,source=args.source)
