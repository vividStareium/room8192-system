"""Collect natural six-card facility choices and paired continuations in an isolated TEMP.

Source games always use the frozen V1 turn/V2 event rankings and original final shop.
Checkpoints are restored from JSON through the practice engine's normal offline API.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir())/'uma-six-facility-v3'
DATA = WORK/'dataset'
SPLITS = {'train':81000,'validation':82000}
WEIGHTS = {'island-six-v1.json':'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5',
           'island-six-events-v2.json':'a5db35d282abe3da2145cf3ce808f96eb710da675d2fb4c332c5e582c255671e'}


def packed(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')


def hash_bytes(value):
    return sha256(value).hexdigest()


def seed_for(seed,*parts):
    return int.from_bytes(sha256(packed(['six-facility-v3',seed,*parts])).digest()[:8],'big')


def save(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(raw)
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def file_versions(*names):
    paths=[ROOT/'engine.py',ROOT/'practice_room/island/__init__.py',Path(__file__)]
    paths.extend(ROOT/'practice_room/advisor'/name for name in (
        'runner.py','event_runner.py','planning_runner.py','policy.py','event_policy.py',
        'features.py','event_features.py',*names))
    return {p.relative_to(ROOT).as_posix():hash_bytes(p.read_bytes()) for p in paths}


def init_worker():
    for name,expected in WEIGHTS.items():
        if hash_bytes((ROOT/'models'/name).read_bytes())!=expected:
            raise ValueError(f'frozen model changed: {name}')


@lru_cache(maxsize=1)
def content():
    from practice_room.content.user_island import user_island_content
    return user_island_content()


def keys(steps):
    return tuple((s['type'],s['branch']) for s in steps)


def source_path(split,seed):
    return WORK/'sources'/split/f'{seed}.json'


def snapshot(game,split,seed):
    from practice_room.core.restore import capture_practice
    prefix=len(game.plan)
    state_id=f'{seed}-{game.plan_phase}-{prefix}'
    material=capture_practice(game,game_id=state_id)
    raw=gzip.compress(packed(material),compresslevel=2,mtime=0)
    path=WORK/'checkpoints'/split/(state_id+'.json.gz')
    save(path,raw)
    return dict(state_id=state_id,seed=seed,phase=game.plan_phase,turn=game.turn,
                prefix=list(game.plan),capacity=game.plan_space,used=game.plan_used,
                checkpoint=path.relative_to(WORK).as_posix(),sha256=hash_bytes(raw))


def restore(meta):
    from practice_room.core.restore import restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    raw=(WORK/meta['checkpoint']).read_bytes()
    if hash_bytes(raw)!=meta['sha256']:
        raise ValueError(f"checkpoint changed: {meta['state_id']}")
    g=restore_practice(json.loads(gzip.decompress(raw)),game_id=meta['state_id'],
                       content=content(),expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    if not g.planning or g.turn!=meta['turn'] or keys(g.plan)!=keys(meta['prefix']):
        raise ValueError('checkpoint lost planning queue or phase')
    return g


def source_plan(game,seed):
    from practice_room.advisor import planning_runner as r
    strategy=seed%5
    if strategy==0:
        return r.baseline_plan(game)
    if strategy==1:
        # Same actual items as baseline, reordered before starting the queue.
        return list(reversed(r.baseline_plan(game)))
    order=list(range(5))
    random.Random(seed_for(seed,'facility order')).shuffle(order)
    order.insert(0 if strategy==2 else (2 if strategy==3 else 5),5)
    probe=r.fork_game(game)
    sequence=[]
    for typ in order:
        choices=[c for c in probe.facility_choices() if c['type']==typ]
        if not choices:
            continue
        want_route=bool((seed+typ)%2) if strategy!=4 else True
        step=next((c for c in choices if c['branch']==want_route),choices[0])
        probe.choose_facility(step['type'],step['branch'])
        sequence.append(step)
    if not sequence:
        raise ValueError('no executable source facility queue')
    return sequence


def collect(split,seed):
    from practice_room.advisor import planning_runner as r
    dest=source_path(split,seed)
    if dest.exists():
        raise FileExistsError(dest)
    start=time.monotonic()
    g=r.new_game(seed)
    states=[]
    phases=[]
    while (stop:=r.advance_to_planning(g))=='facility':
        record=snapshot(g,split,seed)
        steps=source_plan(g,seed)
        record['behavior_steps']=steps
        states.append(record)
        phases.append(g.plan_phase)
        # Observe a real intermediate decision along this same source history.
        # Vary the length; a legal stop can also be the only remaining option.
        cut=min(len(steps),1+(seed+g.plan_phase)%2)
        r.apply_plan(g,steps[:cut],finish=False)
        partial=snapshot(g,split,seed)
        partial['behavior_steps']=steps[cut:]
        states.append(partial)
        r.apply_plan(g,steps[cut:],finish=True)
    score=r.finish_shop(g,'old') if stop=='shop' else g.score()
    if not g.done or phases!=list(range(5)):
        raise ValueError(f'unfinished source {seed}: {stop}, {phases}')
    result=dict(seed=seed,split=split,behavior_strategy=seed%5,states=states,terminal_score=score,
                cards=[[c['card_id'],c['level']] for c in g.cards],
                seconds=round(time.monotonic()-start,3),weights=WEIGHTS,sources=file_versions())
    save(dest,packed(result))
    return dict(seed=seed,mode='natural',states=len(states),seconds=result['seconds'],score=score)


def observation(g):
    from practice_room.advisor import facility_planner as model
    from practice_room.advisor import planning_runner as r
    plans=model.candidate_plans(g)
    if not plans or len({p['id'] for p in plans})!=len(plans):
        raise ValueError('empty or duplicated facility candidates')
    baseline=[p for p in plans if p['baseline']]
    if baseline:
        if len(baseline)!=1 or keys(baseline[0]['steps'])!=keys(r.baseline_plan(g)):
            raise ValueError('baseline candidate differs from the original engine')
    elif g.plan or any(not c['branch'] for c in g.facility_choices()):
        raise ValueError('missing executable original recommendation')
    return model.facility_context(g),plans


def encode(split,seed):
    from practice_room import island
    from practice_room.advisor import facility_planner as model
    from practice_room.advisor import planning_runner as runner
    src=read(source_path(split,seed))
    rows=[]
    for m in src['states']:
        g=restore(m)
        ctx,plans=observation(g)
        for p in plans:
            # Candidate validation uses the actual queue mutator and half-build rule.
            branch=runner.fork_game(g)
            runner.apply_plan(branch,p['steps'],finish=True)
            half=list(island.build_choices(branch.plan,g.plan_space,full=False))
            if (half!=p['half_steps'] or branch.plan[len(half):]!=p['full_steps'] or
                    keys(branch.plan)!=keys(g.plan)+keys(p['steps']) or not p['finish']):
                raise ValueError('invalid candidate order or half-threshold crossing')
        behavior=next((p['id'] for p in plans if keys(p['steps'])==keys(m['behavior_steps'])),None)
        teacher=max(plans,key=lambda p:p['prior'])['id']
        signature=hash_bytes(packed([ctx,plans]))
        rows.append(dict(seed=seed,split=split,state_id=m['state_id'],turn=g.turn,phase=g.plan_phase,
                         prefix=list(g.plan),capacity=g.plan_space,used=g.plan_used,facilities=list(g.facilities),
                         routes=list(g.branches),context=ctx,projection_sha256=signature,
                         feature_version=model.FEATURE_VERSION,teacher_id=teacher,behavior_id=behavior,
                         behavior_steps=m['behavior_steps'],source_score=src['terminal_score'],
                         future_seeds=[],candidates=[dict(p,returns=[]) for p in plans]))
    save(WORK/'observations'/split/f'{seed}.jsonl',b''.join(packed(row)+b'\n' for row in rows))
    return dict(seed=seed,mode='observations',rows=len(rows),candidates=sum(len(r['candidates']) for r in rows))


def rows_for(split,seed):
    return [json.loads(x) for x in (WORK/'observations'/split/f'{seed}.jsonl').read_bytes().splitlines()]


def sampling_group(row,style,limit):
    ps=row['candidates']
    baseline=next(p for p in ps if p['baseline'])
    best=max(ps,key=lambda p:p['prior'])
    chosen={baseline['id']:baseline}
    def add(p):
        if p is not None and len(chosen)<limit:
            chosen[p['id']]=p
    def best_of(test):
        return max((p for p in ps if test(p)),key=lambda p:p['prior'],default=None)
    def pair(variant):
        choices=[]
        for i,p in enumerate(ps):
            a=keys(p['steps'])
            for q in ps[i+1:]:
                b=keys(q['steps'])
                if variant=='timing':
                    ok=(sorted(a)==sorted(b) and sorted(keys(p['half_steps']))!=sorted(keys(q['half_steps'])))
                else:
                    ok=([t for t,_ in a]==[t for t,_ in b] and a!=b)
                if ok:
                    rank=(int(p['id'] in chosen)+int(q['id'] in chosen),min(p['prior'],q['prior']))
                    choices.append((rank,p,q))
        if choices:
            _,p,q=max(choices,key=lambda x:x[0])
            add(p)
            add(q)
    if style in ('timing','route'):
        pair(style)
    elif style=='size':
        add(best_of(lambda p:len(p['steps'])==1))
        add(best_of(lambda p:len(p['steps'])>=2))
    elif style=='house':
        add(best_of(lambda p:any(s['type']==5 for s in p['half_steps'])))
        add(best_of(lambda p:not any(s['type']==5 for s in p['steps'])))
    if row['prefix'] and style in ('size','finish'):
        add(best_of(lambda p:not p['steps']))
    add(best)
    # Prefer distinct facility types/routes and half-build membership.
    def distance(p,q):
        a,b=keys(p['steps']),keys(q['steps'])
        return (len(set(a)^set(b))+len(set(keys(p['half_steps']))^set(keys(q['half_steps'])))+
                int(a[:1]!=b[:1])+int(bool(a)!=bool(b)))
    while len(chosen)<min(limit,len(ps)):
        rest=[p for p in ps if p['id'] not in chosen]
        add(max(rest,key=lambda p:(min(distance(p,q) for q in chosen.values()),p['prior'])))
    return list(chosen)


def receipt_path(split,ident):
    return WORK/'returns'/split/(ident+'.json')


def rollout(split,seed,ident,ids,repeats):
    from practice_room.advisor import planning_runner as r
    started=time.monotonic()
    dest=receipt_path(split,ident)
    src=read(source_path(split,seed))
    m=next(m for m in src['states'] if m['state_id']==ident)
    row=next(row for row in rows_for(split,seed) if row['state_id']==ident)
    if dest.exists():
        saved=read(dest)
        if (saved['ids']!=ids or len(saved['future_seeds'])!=repeats or
                saved['projection_sha256']!=row['projection_sha256']):
            raise ValueError('existing receipt does not match the requested rollout')
        return dict(state=ident,mode='reused verified receipt')
    g=restore(m)
    ctx,plans=observation(g)
    if hash_bytes(packed([ctx,plans]))!=row['projection_sha256']:
        raise ValueError('candidate semantics changed; review this projection before running')
    selected=[next(p for p in plans if p['id']==i) for i in ids]
    if len(ids)<2 or len(set(ids))!=len(ids) or sum(p['baseline'] for p in selected)!=1:
        raise ValueError('paired group needs original and distinct alternative')
    futures=[seed_for(seed,'future',ident,k) for k in range(repeats)]
    scores={i:[] for i in ids}
    for rep,future in enumerate(futures):
        for ci,p in enumerate(selected):
            trial=WORK/'trials'/split/ident/f'{rep}-{ci}.json'
            signature=dict(state_id=ident,checkpoint_sha256=m['sha256'],id=p['id'],future_seed=future,
                           steps=[[typ,route] for typ,route in keys(p['steps'])],weights=WEIGHTS)
            if trial.exists():
                prior=read(trial)
                if prior['signature']!=signature or type(prior['terminal_score']) is not int:
                    raise ValueError('individual terminal trial does not match the requested candidate')
                scores[p['id']].append(prior['terminal_score'])
                continue
            clone=r.fork_game(g,future)
            r.apply_plan(clone,p['steps'])
            stop=r.advance_to_shop(clone,facility='old')
            value=r.finish_shop(clone,'old') if stop=='shop' else clone.score()
            if not clone.done or type(value) is not int or value!=clone.score():
                raise ValueError('missing actual terminal known total')
            save(trial,packed(dict(signature=signature,terminal_score=value,terminal_turn=clone.turn)))
            scores[p['id']].append(value)
    elapsed=round(time.monotonic()-started,3)
    save(dest,packed(dict(state_id=ident,seed=seed,split=split,ids=ids,returns=scores,future_seeds=futures,
                          checkpoint_sha256=m['sha256'],projection_sha256=row['projection_sha256'],
                          elapsed_seconds=elapsed)))
    return dict(state=ident,mode='terminal',candidates=len(ids),futures=repeats,rollouts=len(ids)*repeats,
                seconds=elapsed)


STYLES=('timing','route','size','house','finish')
PILOT=(('train',81000,4,False,'route'),('train',81001,0,True,'timing'),
       ('validation',82000,2,False,'house'))
EARLY=(('train',81002,1,False,'timing'),('train',81003,2,True,'route'),
       ('train',81004,3,False,'route'),('train',81005,4,True,'finish'),
       ('validation',82001,0,False,'size'),('validation',82002,1,True,'house'),
       ('validation',82003,3,True,'finish'))


def eligible(row):
    return len(row['candidates'])>=2 and any(p['baseline'] for p in row['candidates'])


def experiment(stage,train_groups=7,validation_groups=3):
    groups=[]
    for split,seed,phase,partial,style in (PILOT if stage=='pilot' else PILOT+EARLY):
        rows=[r for r in rows_for(split,seed) if r['phase']==phase and eligible(r)]
        row=max(rows,key=lambda r:bool(r['prefix'])==partial)
        groups.append((row,style,2 if (split,seed,phase,partial,style) in PILOT else 1))
    if stage=='label':
        for split,lower in SPLITS.items():
            roots=range(lower,lower+(30 if split=='train' else 10))
            rows=[r for seed in roots for r in rows_for(split,seed) if eligible(r)]
            target=train_groups if split=='train' else validation_groups
            used_states={r['state_id'] for r,_,_ in groups}
            used_seed=Counter(r['seed'] for r,_,_ in groups)
            for slot in range(target):
                for phase in range(5):
                    prev=[r for r,_,_ in groups if r['split']==split and r['phase']==phase]
                    if len(prev)>slot:
                        continue
                    pool=[r for r in rows if r['phase']==phase and r['state_id'] not in used_states
                          and all(x['seed']!=r['seed'] for x in prev)]
                    partial=sum(bool(x['prefix']) for x in prev)<(slot+1)//2
                    row=max(pool,key=lambda r:(bool(r['prefix'])==partial,-used_seed[r['seed']],
                            len(r['candidates'])>=5,seed_for(r['seed'],'pick',r['state_id'],slot)))
                    style=STYLES[(slot+phase)%len(STYLES)]
                    groups.append((row,style,2 if slot==0 or (slot==1 and split=='train') else 1))
                    used_states.add(row['state_id'])
                    used_seed[row['seed']]+=1
    config=[]
    initial={(s,seed,phase) for s,seed,phase,_,_ in PILOT+EARLY}
    for r,style,reps in groups:
        # Preserve coverage per phase under a shorter run budget, reducing
        # the number of terminal alternatives only in subsequent groups.
        limit=5 if train_groups>=7 or (r['split'],r['seed'],r['phase']) in initial else 4
        ids=sampling_group(r,style,limit)
        config.append(dict(split=r['split'],seed=r['seed'],state_id=r['state_id'],phase=r['phase'],
                           prefix_length=len(r['prefix']),style=style,ids=ids,repeats=reps))
    return config


def merged(split,seed):
    rows=rows_for(split,seed)
    for r in rows:
        path=receipt_path(split,r['state_id'])
        if not path.exists():
            continue
        receipt=read(path)
        if r['projection_sha256']!=receipt['projection_sha256']:
            raise ValueError('receipt is for another projection')
        r['future_seeds']=receipt['future_seeds']
        for p in r['candidates']:
            p['returns']=receipt['returns'].get(p['id'],[])
    return rows


def publish_pilot(stage):
    for split,seed,*_ in (PILOT if stage=='publish-pilot' else PILOT+EARLY):
        rows=merged(split,seed)
        if not any(r['future_seeds'] for r in rows):
            raise ValueError('pilot has not finished')
        save(WORK/'pilot'/split/f'{seed}.jsonl',b''.join(packed(r)+b'\n' for r in rows))


def save_schedule(schedule):
    path=WORK/'experiment-plan.json'
    if path.exists() and read(path)!=schedule:
        raise ValueError('a different formal facility schedule already exists')
    if not path.exists():
        save(path,packed(schedule))


def estimated_work(g):
    return len(g['ids'])*g['repeats']*(100-(3,13,25,37,49)[g['phase']])


def lane_groups(schedule,lane):
    # The initial groups have their own workers and exclusively own their receipts.
    initial={(s,seed,phase) for s,seed,phase,_,_ in PILOT+EARLY}
    rest=[g for g in schedule if (g['split'],g['seed'],g['phase']) not in initial]
    lanes=[[],[]]
    load=[0,0]
    for g in sorted(rest,key=estimated_work,reverse=True):
        dest=load.index(min(load))
        lanes[dest].append(g)
        load[dest]+=estimated_work(g)
    return lanes[lane]


def audit_shard(split,seed,schedule):
    """Recheck deployed features cheaply from captured JSON, without replaying an episode."""
    from practice_room.advisor import planning_runner as runner
    from practice_room.content.user_island import DEFAULT_DECK
    src=read(source_path(split,seed))
    rows=merged(split,seed)
    if (src['weights']!=WEIGHTS or src['cards']!=[list(c) for c in DEFAULT_DECK]
            or len(rows)!=10 or len(src['states'])!=len(rows)):
        raise ValueError('source domain or phase count mismatch')
    signatures=[]
    for r,m in zip(rows,src['states'],strict=True):
        state=r['state_id']
        if state!=m['state_id'] or r['seed']!=seed or r['split']!=split:
            raise ValueError('misassigned state')
        g=restore(m)
        ctx,plans=observation(g)
        if hash_bytes(packed([ctx,plans]))!=r['projection_sha256'] or r['context']!=ctx:
            raise ValueError('deployment feature projection mismatch: '+state)
        stripped=[{k:v for k,v in p.items() if k!='returns'} for p in r['candidates']]
        if stripped!=plans:
            raise ValueError('stored candidate features mismatch: '+state)
        chosen=[p for p in r['candidates'] if p['returns']]
        spec=schedule.get(state)
        if spec is None:
            if r['future_seeds'] or chosen:
                raise ValueError('unscheduled terminal observations')
            continue
        fs=[seed_for(seed,'future',state,i) for i in range(spec['repeats'])]
        if (r['future_seeds']!=fs or {p['id'] for p in chosen}!=set(spec['ids'])
                or len(chosen)<2 or sum(p['baseline'] for p in chosen)!=1
                or any(len(p['returns'])!=len(fs) or any(type(v) is not int for v in p['returns']) for p in chosen)):
            raise ValueError('incomplete scheduled comparison: '+state)
        for future in fs:
            if observation(runner.fork_game(g,future))!=(ctx,plans):
                raise ValueError('future random seed leaked into the visible facility decision')
        receipt=read(receipt_path(split,state))
        if receipt['checkpoint_sha256']!=m['sha256']:
            raise ValueError('paired results belong to a different checkpoint')
        pairs=[(p,q) for i,p in enumerate(chosen) for q in chosen[i+1:]]
        timing=any(sorted(keys(p['steps']))==sorted(keys(q['steps'])) and
                   sorted(keys(p['half_steps']))!=sorted(keys(q['half_steps'])) for p,q in pairs)
        route=any([s['type'] for s in p['steps']]==[s['type'] for s in q['steps']] and
                  keys(p['steps'])!=keys(q['steps']) for p,q in pairs)
        signatures.append(dict(state=state,phase=r['phase'],prefix=len(r['prefix']),candidates=len(chosen),
            futures=len(fs),rollouts=len(fs)*len(chosen),sea_house=any(
                any(s['type']==5 for s in p['steps']) for p in chosen),
            true_route=any(any(s['branch'] for s in p['steps']) for p in chosen),
            single=any(len(p['steps'])==1 for p in chosen),multi=any(len(p['steps'])>1 for p in chosen),
            finish_now=any(not p['steps'] for p in chosen),timing_pair=timing,route_pair=route,
            elapsed_seconds=receipt['elapsed_seconds'],receipt_sha256=hash_bytes(packed(receipt))))
    raw=b''.join(packed(r)+b'\n' for r in rows)
    path=DATA/split/f'{seed}.jsonl'
    save(path,raw)
    return dict(seed=seed,rows=len(rows),sha256=hash_bytes(raw),source_sha256=hash_bytes(packed(src)),
                candidate_rows=sum(len(r['candidates']) for r in rows),groups=signatures,
                unavailable_baseline=sum(not any(p['baseline'] for p in r['candidates']) for r in rows))


def freeze(workers):
    from practice_room.advisor import facility_planner as model
    plan=read(WORK/'experiment-plan.json')
    by_state={g['state_id']:g for g in plan}
    if len(by_state)!=len(plan):
        raise ValueError('duplicate scheduled state')
    all_futures=[seed_for(g['seed'],'future',g['state_id'],k) for g in plan for k in range(g['repeats'])]
    if len(set(all_futures))!=len(all_futures):
        raise ValueError('future seed reused across source groups')
    result={s:dict(roots=[],shard_sha256={},sources={},rows=0,candidate_rows=0,groups=[],unavailable_baseline=0)
            for s in SPLITS}
    jobs=[]
    for split,lower in SPLITS.items():
        seeds=range(lower,lower+(30 if split=='train' else 10))
        if {p.stem for p in (WORK/'sources'/split).glob('*.json')}!={str(s) for s in seeds}:
            raise ValueError('unexpected/absent source roots in '+split)
        jobs.extend((split,s) for s in seeds)
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
        fs={pool.submit(audit_shard,s,seed,by_state):s for s,seed in jobs}
        for future in as_completed(fs):
            s=fs[future]
            item=future.result()
            out=result[s]
            key=str(item['seed'])
            out['roots'].append(item['seed'])
            out['shard_sha256'][key]=item['sha256']
            out['sources'][key]=item['source_sha256']
            for field in ('rows','candidate_rows','unavailable_baseline'):
                out[field]+=item[field]
            out['groups'].extend(item['groups'])
    for s,out in result.items():
        out['roots'].sort()
        out['groups'].sort(key=lambda x:x['state'])
        if {g['state'] for g in out['groups']}!={g['state_id'] for g in plan if g['split']==s}:
            raise ValueError('freeze missing scheduled states')
        out['phase_counts']=dict(Counter(g['phase'] for g in out['groups']))
        out['terminal_rollouts']=sum(g['rollouts'] for g in out['groups'])
        if len(out['phase_counts'])!=5 or min(out['phase_counts'].values())<2:
            raise ValueError('incomplete phase coverage')
    inputs={s:sorted(v['shard_sha256'].items()) for s,v in result.items()}
    sizes={s:len(v['groups'])//5 for s,v in result.items()}
    manifest=dict(schema='six-card-facility-dataset/v3',created_utc=datetime.now(timezone.utc).isoformat(),
        baseline='2fd45eb654c07a17dded0ca97d5216b0c826d04a',weights=WEIGHTS,feature_version=model.FEATURE_VERSION,
        source_hashes=file_versions('facility_planner.py'),contract=model.contract(),split=result,
        schedule=plan,training_input_sha256=hash_bytes(packed(inputs)),
        prior='visible candidate prior for warm-start only; source_score is the observed behavior trajectory',
        target='paired final game.score() known_total; future facility and shop always original; fixed V1/V2',
        command=['py','-3.13','-B',Path(__file__).name,'rebuild','--temp-root','NEW_TEMP',
                 '--workers',str(workers),'--train-per-phase',str(sizes['train']),
                 '--validation-per-phase',str(sizes['validation'])])
    path=DATA/'dataset-manifest.json'
    if path.exists():
        raise FileExistsError(path)
    save(path,packed(manifest))
    print('frozen',hash_bytes(path.read_bytes()),'inputs',manifest['training_input_sha256'],flush=True)


def rebuild(args):
    if args.temp_root is None:
        raise ValueError('rebuild requires --temp-root')
    dest=args.temp_root.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    (dest/WORK.name).mkdir()
    env={**os.environ,'TEMP':str(dest),'TMP':str(dest),'TMPDIR':str(dest)}
    for mode in ('collect','encode','label','freeze'):
        cmd=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),mode,'--workers',str(args.workers),
             '--train-per-phase',str(args.train_per_phase),'--validation-per-phase',str(args.validation_per_phase)]
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)


def batch(jobs,workers):
    os.environ.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
        futures=[pool.submit(fn,*args) for fn,args in jobs]
        for future in as_completed(futures):
            print(json.dumps(future.result(),ensure_ascii=True),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['collect','encode','pilot','early','label','schedule','run-lane','publish-pilot',
                                  'publish-early','freeze','rebuild'])
    p.add_argument('--train-start',type=int,default=81000)
    p.add_argument('--train-count',type=int,default=30)
    p.add_argument('--validation-start',type=int,default=82000)
    p.add_argument('--validation-count',type=int,default=10)
    p.add_argument('--workers',type=int,choices=range(1,7),default=6)
    p.add_argument('--train-per-phase',type=int,choices=range(4,10),default=7)
    p.add_argument('--validation-per-phase',type=int,choices=range(2,5),default=3)
    p.add_argument('--temp-root',type=Path)
    p.add_argument('--lane',type=int,choices=(0,1))
    args=p.parse_args()
    if args.mode=='rebuild':
        rebuild(args)
        return
    if (DATA/'dataset-manifest.json').exists():
        p.error('facility dataset already frozen; select a fresh TEMP to rebuild')
    if args.mode.startswith('publish-'):
        publish_pilot(args.mode)
        return
    if args.mode in ('pilot','early','label','schedule','run-lane'):
        if args.mode=='run-lane':
            if args.lane is None:
                p.error('run-lane requires --lane')
            schedule=lane_groups(read(WORK/'experiment-plan.json'),args.lane)
        else:
            stage='label' if args.mode=='schedule' else args.mode
            schedule=experiment(stage,args.train_per_phase,args.validation_per_phase)
            if stage=='label':
                save_schedule(schedule)
            else:
                save(WORK/(stage+'-plan.json'),packed(schedule))
        if args.mode=='schedule':
            print('scheduled groups',len(schedule),'terminal trials',
                  sum(len(g['ids'])*g['repeats'] for g in schedule),flush=True)
            return
        schedule.sort(key=estimated_work,reverse=True)
        batch([(rollout,(g['split'],g['seed'],g['state_id'],g['ids'],g['repeats'])) for g in schedule],args.workers)
        return
    if args.mode=='freeze':
        DATA.mkdir(parents=True,exist_ok=True)
        lock=DATA/'.freeze.lock'
        with lock.open('x'):
            pass
        try:
            if (DATA/'dataset-manifest.json').exists():
                raise FileExistsError('facility dataset already frozen')
            freeze(args.workers)
        finally:
            lock.unlink()
        return
    jobs=[]
    for split,lower in SPLITS.items():
        first=getattr(args,split+'_start')
        count=getattr(args,split+'_count')
        if count<0 or not lower<=first<lower+1000 or first+count>lower+1000:
            p.error(f'{split} outside reserved source domain')
        jobs.extend((collect if args.mode=='collect' else encode,(split,s)) for s in range(first,first+count))
    jobs.sort(key=lambda job:(job[1][1]-SPLITS[job[1][0]],job[1][0]))
    batch(jobs,args.workers)


if __name__=='__main__':
    main()
