"""Train the fixed Japan Cup selector on measured budget-shop decks. Python 3.13 + NumPy."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import statistics

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

from practice_room.advisor import jc_deck_policy as net
from practice_room.advisor import jc_deck_trial as trial
from train_jc_deck_trial import validate_receipt


FIT_SEEDS=(101000,101001)
RIDGE=0.06
SOURCE=net.ROOT/'models/island-jc-deck-trial.json'


def observations(path,space):
    data=path.read_bytes()
    report=json.loads(data)
    protocol=report['protocol']
    if (report['schema']!=trial.SCHEMA or protocol['fit']!=list(FIT_SEEDS)
            or protocol['policy']!=trial.POLICY or protocol['gate_sha256']!=trial.timing.GATE_SHA
            or protocol['native_sha256']!=trial.NATIVE_SHA):
        raise ValueError('配卡时钟、养法或训练分区不符')
    result=[]
    seen=set()
    for group in protocol['fit_decks']:
        for seed in FIT_SEEDS:
            # Never use the old model's ranks, winner, tournament or confirmation rows.
            r=report['records'][f'{seed}/{group}']
            deck=tuple((x['card_id'],x['level']) for x in r['deck'])
            validate_receipt(r,deck,seed,False)
            deck=tuple(sorted(deck))
            if (net.TUCKER not in deck or len(deck)!=6 or not set(deck)<=space.cards.keys()
                    or len({space.cards[k][0] for k in deck})!=6 or (deck,seed) in seen):
                raise ValueError('非法或重复的实测牌组')
            times=r['raw_seconds']
            if len(times)!=36 or abs(statistics.fmean(times)-r['mean_raw_seconds'])>1e-9:
                raise ValueError('缺少完整的36场原始个人用时')
            seen.add((deck,seed))
            result.append((deck,seed,-statistics.fmean(times)))
    return result,sha256(data).hexdigest()


def fit(rows,space):
    """All subteams of each measured completion, with one unit of weight per root/deck."""
    xx=[]; yy=[]; ww=[]
    for deck,_,reward in rows:
        companions=[k for k in deck if k!=net.TUCKER]
        for depth in range(1,6):
            weight=1/(len(rows)*5*math.comb(5,depth))
            for subset in combinations(companions,depth):
                xx.append(space.after((net.TUCKER,*subset)))
                yy.append(reward)
                ww.append(weight)
    x=np.asarray(xx); y=np.asarray(yy); w=np.asarray(ww)
    center=w@x
    scale=np.maximum(0.025,np.sqrt(w@((x-center)**2)))
    z=(x-center)/scale
    intercept=float(w@y)
    # A shared ridge value head on expected card traits and nonlinear pair traits.
    weights=np.linalg.solve(z.T@(w[:,None]*z)+RIDGE*np.eye(x.shape[1]),z.T@(w*(y-intercept)))
    return dict(schema=net.SCHEMA,domain=net.DOMAIN,fields=list(net.FIELDS),center=center.tolist(),
                scale=scale.tolist(),weights=weights.tolist(),intercept=intercept)


def evaluate(model,test,space):
    preds=[net._value(model,space.after(deck)) for deck,_,_ in test]
    pred=np.array(preds)
    y=np.array([value for _,_,value in test])
    correct=0.;pairs=0
    # Rank only two measured legal final actions with the same five-card prefix and source seed.
    for i,(a,seed,va) in enumerate(test):
        for j in range(i):
            b,other,vb=test[j]
            if seed!=other or va==vb or len(set(a)&set(b))!=5:
                continue
            diff=(va-vb)*(preds[i]-preds[j])
            correct+=1 if diff>0 else 0.5 if diff==0 else 0
            pairs+=1
    return dict(n=len(test),sse=float(np.sum((pred-y)**2)),
                constant_sse=float(np.sum((model['intercept']-y)**2)),correct=correct,pairs=pairs)


def summary(metrics):
    n=sum(m['n'] for m in metrics)
    pairs=sum(m['pairs'] for m in metrics)
    return dict(n=n,rmse_seconds=math.sqrt(sum(m['sse'] for m in metrics)/n),
                constant_rmse_seconds=math.sqrt(sum(m['constant_sse'] for m in metrics)/n),
                measured_swap_pairs=pairs,swap_concordance=sum(m['correct'] for m in metrics)/pairs if pairs else None)


def diagnostics(rows,pool,space):
    decks=sorted({r[0] for r in rows},key=lambda d:net.checksum(['deck-fold-v1',d]))
    folds=[set(decks[i::5]) for i in range(5)]
    combinations_metrics=[]
    for seed in FIT_SEEDS:
        for held in folds:
            train=[r for r in rows if r[1]!=seed and r[0] not in held]
            test=[r for r in rows if r[1]==seed and r[0] in held]
            combinations_metrics.append(evaluate(fit(train,space),test,space))
    cold={}
    for card,_ in space.keys:
        if card==net.TUCKER[0] or card in cold:
            continue
        reduced=net.TeamFeatures({**pool,'cards':[r for r in pool['cards'] if r['card_id']!=card]})
        tests=[]
        for seed in FIT_SEEDS:
            train=[r for r in rows if r[1]!=seed and all(k[0]!=card for k in r[0])]
            test=[r for r in rows if r[1]==seed and any(k[0]==card for k in r[0])]
            if train and test:
                tests.append(evaluate(fit(train,reduced),test,space))
        if tests:
            cold[card]=summary(tests)
    return dict(unseen_deck_and_seed=summary(combinations_metrics),leave_card_and_seed_out=cold,
                method='五折牌组身份与另一源种子联合留出；冷启动时训练池完全移除该卡，再用完整池预测含该卡牌组。不同冷启动折的验证样本有重叠。')


def train(source=SOURCE,output=net.MODEL_PATH):
    if output.exists():
        raise FileExistsError(f'正式权重已存在：{output}')
    pool=net.make_pool()
    space=net.TeamFeatures(pool)
    rows,source_sha=observations(source,space)
    checks=diagnostics(rows,pool,space)
    model=fit(rows,space)
    decks={r[0] for r in rows}
    evidence=Counter(f'{cid}@{lv}' for deck in decks for cid,lv in deck)
    model.update(card_evidence=dict(evidence),training=dict(
        source=source.name,source_sha256=source_sha,source_seeds=list(FIT_SEEDS),decks=len(decks),
        natural_products=len(rows),race_observations=36*len(rows),native_sha256=trial.NATIVE_SHA,
        gate_schedule_sha256=trial.timing.GATE_SHA,policy=trial.POLICY,shop='budget',
        target='negative_mean_player_raw_seconds',ridge=RIDGE,feature_count=len(net.FIELDS),
        augmentation='每副实测牌组的5张非锁卡生成31个无序非空子集，等价于对前缀排列对称化；各深度等权，每个实测成品的总权重相同。',
        augmented_rows=len(rows)*31,diagnostics=checks))
    net._validate(model)
    decision=net.recommend(pool,model)
    model['frozen_default_deck_sha256']=decision['deck_identity_sha256']
    encoded=json.dumps(model,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    tmp=output.with_suffix(output.suffix+'.tmp')
    with tmp.open('xb') as f:
        f.write(encoded)
    try:
        # On Windows rename refuses an existing destination.
        tmp.rename(output)
    finally:
        tmp.unlink(missing_ok=True)
    return net.recommend(pool,net.load_selector(output))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--output',type=Path,default=net.MODEL_PATH)
    args=p.parse_args()
    r=train(args.source,args.output)
    print(json.dumps({k:r[k] for k in ('model_sha256','deck_identity_sha256','deck')},ensure_ascii=False))
