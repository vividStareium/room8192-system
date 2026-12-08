"""Train the local six-card shop surrogate on paired, balanced-gate time differences.

Run as python -m practice_room.advisor.jc_shop_fit --stage collect|fit.
Archived source snapshots are checksum-checked; no live room or holdout is opened.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import tempfile

from practice_room.japan_cup import timing
from . import skill_budget

WORK = Path(tempfile.gettempdir()) / 'chrono-jc-shop-coach-training-v1'
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/island-six-jc-shop-v1.json'
TRAIN = tuple(range(85000, 85032))
BENCH = 'ece737c88b82883ff36c3f9d7c8f034d5a9ebe4c23d3dcece346d7f48681d737'
NATIVE = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'
TIMING_SOURCE = '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239'
MAPPING_SOURCE = '90242f4f04ee3c1c165ce74003da484882af3fdc6d468f8e1c437077e4009c6d'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')
    temp.replace(path)


def archive(seed):
    import evaluate_six_japan_cup as previous
    if seed not in TRAIN:
        raise ValueError('outside the authorized historical training split')
    report = previous.v3()
    receipt = report['source_pairs'][seed - TRAIN[0]]['arms']['old_new']
    path = previous.planning.WORK / report['receipt_keys']['old'] / f'{seed}-shop.json'
    game, actual = previous.planning.load_game(path, seed)
    if actual != receipt['shop_snapshot_sha256'] or not game.final_shop:
        raise ValueError('terminal shop identity differs')
    return game, [s['name'] for s in receipt['steps']], actual


def closure(name, rows):
    names = [name]
    while not rows[names[-1]]['prerequisite_met']:
        pre = rows[names[-1]]['prerequisite']
        if pre not in rows or pre in names or rows[pre]['cost'] is None:
            return ()
        names.append(pre)
    return tuple(reversed(names))


def collect(seed, verify=False):
    path = WORK / f'{seed}.json'
    if path.exists() and not verify:
        return seed
    game, baseline, snapshot = archive(seed)
    rows = {r['name']: r for r in game.skill_shop()}
    rng = random.Random(seed)  # sampling interventions, never passed to a decision function
    legal = sorted(n for n, r in rows.items() if not r['learned'] and r['cost'] is not None)
    packages = dict.fromkeys(closure(n, rows) for n in legal)
    packages = [p for p in packages if p and sum(rows[n]['cost'] for n in p) <= game.skill_pt]
    rng.shuffle(packages)
    plans = {'wait': (), 'budget': tuple(baseline)}
    for i, p in enumerate(packages[:9]):
        plans[f'add-{i}'] = p
    def omit(names):
        chosen = []
        for n in baseline:
            if n not in names and (rows[n]['prerequisite_met'] or rows[n]['prerequisite'] in chosen):
                chosen.append(n)
        return tuple(chosen)
    for i,n in enumerate(rng.sample(baseline,min(5,len(baseline)))):
        plans[f'drop-{i}'] = omit({n})
    plans['half'] = omit(set(rng.sample(baseline,len(baseline)//2)))
    plans['pair'] = tuple(dict.fromkeys(n for p in packages[:2] for n in p))
    measured = {}
    for label, names in plans.items():
        if sum(rows[n]['cost'] for n in names) > game.skill_pt:
            continue
        sim = deepcopy(game)
        sim.skill_shop = skill_budget._shop_reader(sim, rows)
        for n in names:
            sim.buy_skill(n)
        del sim.skill_shop
        sim.finish_episode()
        r = timing.evaluate_finished(sim)
        if (r['status'] != 'ok' or r['engine']['native_sha256'] != NATIVE or
                r['preset']['gate_schedule_sha256'] != timing.GATE_SHA or len(r['samples']) != 36):
            raise ValueError(r.get('reason') or 'paired race identity differs')
        measured[label] = dict(plan=names, input=r['export']['native_input_sha256'],
                               ids=[x['id'] for x in r['skill_coverage']['skills']],
                               raw=[x['raw_seconds'] for x in r['samples']],
                               active=r['skill_coverage']['activation_races_by_id'])
    data=dict(seed=seed, snapshot=snapshot, stats=game.display_stats,
              aptitude={k:game.aptitudes[k] for k in ('中距离','草地','前列')}, plans=measured)
    if verify:
        exact=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        if exact!=path.read_text('utf8'):
            raise ValueError(f'paired training evidence changed for {seed}')
    else:
        save(path, data)
    return seed


def fit():
    import numpy as np
    from .jc_shop import SCHEMA, covariates, pair_bin
    sources = [json.loads((WORK / f'{s}.json').read_text('utf8')) for s in TRAIN]
    observations = []
    for root in sources:
        for label, end in root['plans'].items():
            if label == 'wait':
                continue
            start = root['plans']['budget' if label.startswith('drop-') else 'wait']
            a, b = set(start['ids']), set(end['ids'])
            if a == b:
                continue
            delta = [x-y for x,y in zip(start['raw'],end['raw'],strict=True)]
            observations.append((root, a, b, statistics.fmean(delta), label))
    ids = sorted(set.union(*(a ^ b for _,a,b,_,_ in observations)))
    index = {s:i for i,s in enumerate(ids)}
    def vector(root, active):
        cov = covariates(root['stats'],root['aptitude'])
        vec = np.zeros(len(ids)*len(cov)+32)
        present = sorted(active & index.keys())
        for n in present:
            offset = index[n]*len(cov)
            vec[offset:offset+len(cov)] = cov
        for i,n in enumerate(present):
            for m in present[:i]:
                vec[len(ids)*len(cov)+pair_bin(m,n)] += 1
        return vec
    X = np.stack([vector(root,b)-vector(root,a) for root,a,b,_,_ in observations])
    y = np.array([val for _,_,_,val,_ in observations])
    # Price-free ridge in seconds. Shrink stat interactions and hashed pair terms
    # more strongly than skill main effects; pairing removes the horse intercept.
    n_cov=len(covariates(sources[0]['stats'],sources[0]['aptitude']))
    penalty=np.array(([0.7]+[12.]*(n_cov-1))*len(ids)+[180.]*32)
    def solve(mask):
        x=X[mask]
        return np.linalg.solve(x.T@x + np.diag(penalty), x.T@y[mask])
    cv=np.array([row['seed'] % 4 == 3 for row,*_ in observations])
    validation = X[cv] @ solve(~cv)
    weights = solve(np.ones(len(y),dtype=bool))
    counts={str(n):sum(n in a^b for _,a,b,_,_ in observations) for n in ids}
    model=dict(schema=SCHEMA,native_sha256=NATIVE,gate_sha256=timing.GATE_SHA,
               reference_benchmark_sha256=BENCH,objective='paired_mean_raw_seconds_saved',
               weights={str(n):weights[i*n_cov:(i+1)*n_cov].tolist() for i,n in enumerate(ids)},
               pair_weights=weights[len(ids)*n_cov:].tolist(),counts=counts,
               train=dict(source_seeds=list(TRAIN),samples=len(y),timed_plans=sum(len(r['plans']) for r in sources),
                          intervention_counts={k:sum(label.split('-')[0]==k for *_,label in observations)
                                               for k in ('add','drop','budget','half','pair')},
                          source_label_sha256={str(s):digest(WORK/f'{s}.json') for s in TRAIN},
                          internal_group_check=dict(roots=[s for s in TRAIN if s%4==3],samples=int(cv.sum()),
                          rmse=float(np.sqrt(np.mean((validation-y[cv])**2))),
                          zero_rmse=float(np.sqrt(np.mean(y[cv]**2))))))
    save(MODEL, model)
    print('trained',len(ids),'native skills;',model['train']['samples'],'contrasts;',model['train']['internal_group_check'],flush=True)


def validate(seed):
    """Paired early buy/wait check with original turns/events/construction on both forks."""
    from . import jc_coach_runner as runner
    from .jc_shop import load_shop_model, shop_advice
    if seed not in range(92000,93000):
        raise ValueError('shop validation must use a development root')
    model=load_shop_model()
    root=runner.new_episode(seed)
    stop=runner.advance(root,stop_at=('shop_mid',))
    if stop.kind!='shop_mid':
        raise ValueError('no eligible development stop')
    results={}
    for mode in ('official','early_candidate'):
        episode=runner.fork_episode(root)
        decisions=[]
        while True:
            stop=runner.advance(episode,stop_at=('shop_mid','shop_final'))
            if stop.kind=='done':
                break
            advice=shop_advice(episode.game,model,mode='official' if stop.kind=='shop_final' else mode)
            decisions.append(dict(turn=stop.turn,kind=stop.kind,names=[s['name'] for s in advice['steps']],
                                  points_after=advice['points_after'],selected=advice['selected'],
                                  compared=[(r['label'],r['mean_raw_seconds']) for r in advice['candidates']]))
            runner.apply_choice(episode,stop,dict(steps=advice['steps']))
        timed=runner.reward(episode)
        results[mode]=dict(mean=timed['mean_raw_seconds'],decisions=decisions,
                           raw=[r['raw_seconds'] for r in timed['samples']])
    out=dict(source=seed,model_sha256=digest(MODEL),arms=results)
    save(WORK/f'development-{seed}.json',out)
    print('validation',seed,[(k,r['mean'],[(s['turn'],len(s['names'])) for s in r['decisions']])
                            for k,r in results.items()],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('collect','verify-labels','fit','validate'),required=True)
    p.add_argument('--seed',type=int,default=92019)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if digest(timing.NATIVE)!=NATIVE or digest(ROOT/'models/island-six-japan-cup-benchmark.json')!=BENCH:
        raise ValueError('training references differ')
    sources={name:digest(ROOT/'practice_room/japan_cup'/name) for name in ('timing.py','skills.py')}
    if sources!={'timing.py':TIMING_SOURCE,'skills.py':MAPPING_SOURCE}:
        raise ValueError('Japan Cup timing or coverage source differs')
    if args.stage in ('collect','verify-labels'):
        WORK.mkdir(exist_ok=True)
        verify=args.stage=='verify-labels'
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for seed in pool.map(collect,TRAIN,[verify]*len(TRAIN)):
                print(args.stage,seed,flush=True)
        if verify:
            save(WORK/'verified-labels.json',dict(sources=sources,model_sha256=digest(MODEL),
                 source_label_sha256={str(s):digest(WORK/f'{s}.json') for s in TRAIN}))
    elif args.stage=='fit':
        fit()
    else:
        validate(args.seed)


if __name__=='__main__':
    main()
