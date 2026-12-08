"""Offline paired decisions for the fixed six-card Japan Cup coach."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent
WORK=Path(tempfile.gettempdir())/'jc-coach-intake-20261127'
DATA=WORK/'dataset'
SPLITS={'train':91000,'validation':92000}
HEADS=('turn','event','facility')
GATES='c10cf5c04d45742ca71c44ad84d07b74d00ba150023e4d5a8377438a5305b081'
EXE='4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'
BENCH='ece737c88b82883ff36c3f9d7c8f034d5a9ebe4c23d3dcece346d7f48681d737'
TIMING_SHA='7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239'
SKILLS_SHA='90242f4f04ee3c1c165ce74003da484882af3fdc6d468f8e1c437077e4009c6d'


def raw(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(blob):
    return sha256(blob).hexdigest()


def derived(root,*parts):
    return int.from_bytes(sha256(raw(['jc-coach-data-v1',root,*parts])).digest()[:8],'big')


def write(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(b)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def initialize():
    if digest((ROOT/'practice_room/japan_cup/native/japan_cup.exe').read_bytes())!=EXE:
        raise ValueError('unexpected Japan Cup native release')
    if digest((ROOT/'models/island-six-japan-cup-benchmark.json').read_bytes())!=BENCH:
        raise ValueError('previous sealed benchmark changed')


def measurement(game,out=None):
    from practice_room.japan_cup.timing import evaluate_finished
    if out is None:
        out=evaluate_finished(game)
    if out['status']!='ok':
        raise RuntimeError(f"timing failed: {out.get('error') or out.get('reason')}")
    samples=out['samples']
    gates=[r['gate_number'] for r in samples]
    seconds=[r['raw_seconds'] for r in samples]
    if ([r['seed'] for r in samples]!=list(range(240001,240037))
            or digest(raw(gates))!=GATES or any(not math.isfinite(x) or x<=0 for x in seconds)
            or abs(sum(seconds)/36-out['mean_raw_seconds'])>1e-9 or out['score']!=-out['mean_raw_seconds']):
        raise ValueError('invalid player raw timing receipt')
    if out['engine']['native_sha256']!=EXE or out['preset']['gate_schedule_sha256']!=GATES:
        raise ValueError('timing protocol changed')
    return dict(mean_raw_seconds=out['mean_raw_seconds'],raw_seconds=seconds,
                gate_schedule_sha256=GATES,native_sha256=EXE,export=out['export'],
                submitted_skills=out['skill_coverage']['skills'])


def capture(game,split,seed,kind,serial):
    from practice_room.core.restore import capture_practice
    ident=f'{seed}-{kind}-{game.turn}-{serial}'
    wire=capture_practice(game,game_id=ident)
    data=gzip.compress(raw(wire),compresslevel=2,mtime=0)
    path=WORK/'checkpoints'/split/(ident+'.json.gz')
    write(path,data)
    return dict(state_id=ident,kind=kind,turn=game.turn,phase=min(2,(game.turn-1)//26),
                rng_sha256=digest(raw(game.rng.getstate())),path=path.relative_to(WORK).as_posix(),
                sha256=digest(data))


@lru_cache(maxsize=1)
def content():
    from practice_room.content.user_island import user_island_content
    return user_island_content()


def restore(meta):
    from practice_room.core.restore import restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    b=(WORK/meta['path']).read_bytes()
    if digest(b)!=meta['sha256']:
        raise ValueError('checkpoint checksum changed')
    g=restore_practice(json.loads(gzip.decompress(b)),game_id=meta['state_id'],content=content(),
                       expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    if g.turn!=meta['turn'] or digest(raw(g.rng.getstate()))!=meta['rng_sha256']:
        raise ValueError('checkpoint lost its natural future')
    return g


def source_file(split,seed):
    return WORK/'sources'/split/f'{seed}.json'


def collect(split,seed):
    from practice_room.advisor import planning_runner as plan, event_runner as event, runner
    path=source_file(split,seed)
    if path.exists():
        raise FileExistsError(path)
    started=time.monotonic()
    g=runner.new_game(seed)
    rng=random.Random(derived(seed,'reservoir'))
    saved=defaultdict(list)
    seen=Counter()
    history=[]
    serial=0

    def record(kind,choice):
        nonlocal serial
        key=(kind,min(2,(g.turn-1)//26))
        seen[key]+=1
        capacity=3 if kind in ('turn','event') else 20
        slot=len(saved[key]) if len(saved[key])<capacity else rng.randrange(seen[key])
        if slot<capacity:
            item=(runner.fork_game(g),serial,choice)
            if slot==len(saved[key]):
                saved[key].append(item)
            else:
                saved[key][slot]=item
        history.append([serial,g.turn,kind,choice])
        serial+=1

    while not g.done:
        if g.pending_events:
            current=g._classified_pending()
            if current['automatic']:
                g.resolve_automatic_event()
            elif len(current['choices'])==1:
                g.choose_event(0,selected_by='first')
            else:
                action=plan._event_choice(g)
                record('event',action)
                event.apply_event(g,action)
        elif (conflict:=runner._conflict(g)) is not None:
            g.resolve_race_conflict(conflict['turn'],'gamewith',selected_by='automatic_policy')
        elif g.planning:
            steps=plan.baseline_plan(g)
            record('facility',steps)
            g.recommend()
        elif g.final_shop:
            plan.finish_shop(g,'new')
        else:
            if g.turn in (48,60) and not any(h[1:3]==[g.turn,'shop_mid'] for h in history):
                record('shop_mid',[])
            action=event.frozen_turn_action(g)
            if len(runner.legal_actions(g))>1:
                record('turn',action)
            runner.apply_action(g,action)
    timed=measurement(g)
    metas=[]
    for (kind,_),items in sorted(saved.items()):
        for snapshot,idx,choice in items:
            m=capture(snapshot,split,seed,kind,idx)
            m['baseline_choice']=choice
            metas.append(m)
    if sum(m['kind']=='facility' for m in metas)!=5 or {m['kind'] for m in metas}!=set(HEADS)|{'shop_mid'}:
        raise ValueError('source did not reach all required stops')
    write(path,raw(dict(seed=seed,split=split,states=metas,history=history,timing=timed,
                        cards=[[c['card_id'],c['level']] for c in g.cards],elapsed=time.monotonic()-started)))
    return dict(seed=seed,mode='source',states=len(metas),raw=timed['mean_raw_seconds'],
                elapsed=round(time.monotonic()-started,1))


def source_episode(meta,source):
    from practice_room.advisor import jc_coach_runner as jr
    serial=int(meta['state_id'].rsplit('-',1)[1])
    handled={turn for idx,turn,kind,_ in source['history'] if idx<serial and kind=='shop_mid'}
    ep=jr.resume_episode(restore(meta),handled_mid=handled)
    stop=jr.next_stop(ep)
    if stop.kind!=meta['kind'] or stop.turn!=meta['turn']:
        raise ValueError('restoration changed the decision boundary')
    return ep,stop


def action(candidate,kind):
    if kind=='facility':
        return dict(steps=candidate['steps'],finish=True)
    return candidate['id']


def chosen_ids(obs,idx,seed,ident):
    cs=obs['candidates']
    base=[c for c in cs if c['baseline']]
    if len(base)!=1:
        raise ValueError('expected exactly one frozen baseline')
    b=base[0]
    others=sorted((c for c in cs if c['id']!=b['id']),key=lambda c:-c['prior'])
    if not others:
        return []
    kind=obs['kind']
    choice=others[0]
    if kind=='facility':
        steps=lambda c: [(v['type'],v['branch']) for v in c['steps']]
        preference=idx%4
        if preference==0:
            # Deliberately compare changing the set of early completed facilities.
            q=[c for c in others if sorted(steps(c))==sorted(steps(b))
               and {x['type'] for x in c['half_steps']}!={x['type'] for x in b['half_steps']}]
        elif preference==1:
            q=[c for c in others if any(s['type']==5 for s in c['half_steps'])]
        elif preference==2:
            q=[c for c in others if any(s['branch'] for s in c['steps'])]
        else:
            q=others
        choice=(q or others)[0]
    elif kind=='turn' and idx%3==1:
        # Sampling axes rotate; a stat is not assigned a fixed time value.
        dim=(idx//3)%5
        choice=max(others,key=lambda c:(c['display_gains'][dim],c['prior']))
    elif idx%3==2:
        choice=random.Random(derived(seed,ident,'alternative')).choice(others[:3])
    options=[b['id'],choice['id']]
    if idx%6==3:
        extra=next((c for c in others if c['id'] not in options),None)
        if extra is not None:
            options.append(extra['id'])
    return options


def group_path(split,seed,kind):
    return WORK/'groups'/split/f'{seed}-{kind}.json'


def trial(split,seed,meta,source,obs,option,rep,future,force_base=False):
    from practice_room.advisor import jc_coach_runner as jr
    from practice_room.advisor.jc_coach import encode_decision
    kind=meta['kind']
    ident=meta['state_id']
    signature=dict(seed=seed,state_id=ident,checkpoint_sha256=meta['sha256'],kind=kind,
                   id=option['id'],choice=action(option,kind),future_seed=future,rep=rep)
    token=digest(raw(signature))[:24]
    path=WORK/'trials'/split/ident/(token+'.json')
    if path.exists():
        receipt=read(path)
        if receipt['signature']!=signature:
            raise ValueError('stored intervention differs')
        return receipt['mean_raw_seconds'],path.relative_to(WORK).as_posix()
    baseline=option['baseline'] and future is None
    if baseline and not force_base:
        timing=source['timing']
    else:
        ep,stop=source_episode(meta,source)
        branch=jr.fork_episode(ep,future)
        if encode_decision(branch.game,kind)!=obs:
            raise ValueError('changing future draws changed the network input')
        jr.apply_choice(branch,stop,action(option,kind))
        jr.advance(branch)
        timing=measurement(branch.game)
        if baseline and (timing['raw_seconds']!=source['timing']['raw_seconds'] or
                         timing['export']['native_input_sha256']!=source['timing']['export']['native_input_sha256']):
            raise ValueError(f'baseline suffix failed to reproduce natural product: {ident}')
    receipt=dict(signature=signature,mean_raw_seconds=timing['mean_raw_seconds'],
                 source_timing_reference=baseline and not force_base,
                 native_input_sha256=timing['export']['native_input_sha256'])
    if not receipt['source_timing_reference']:
        receipt['timing']=timing
    write(path,raw(receipt))
    return receipt['mean_raw_seconds'],path.relative_to(WORK).as_posix()


def label(split,seed,kind):
    from practice_room.advisor.jc_coach import encode_decision,check_obs
    from practice_room.advisor import jc_coach_runner as jr
    dest=group_path(split,seed,kind)
    if dest.exists():
        return dict(seed=seed,kind=kind,mode='existing complete group')
    start=time.monotonic()
    source=read(source_file(split,seed))
    idx=seed-SPLITS[split]
    pool=[m for m in source['states'] if m['kind']==kind]
    target={'turn':(idx+2)%3,'event':(idx+1)%3,'facility':(idx+4)%5}[kind]
    def priority(m):
        stage=(3,13,25,37,49).index(m['turn']) if kind=='facility' else m['phase']
        return (stage!=target,derived(seed,kind,m['state_id'],'state'))
    for meta in sorted(pool,key=priority):
        ep,stop=source_episode(meta,source)
        obs=encode_decision(ep.game,kind)
        check_obs(obs)
        ids=chosen_ids(obs,idx,seed,meta['state_id'])
        if ids:
            break
    else:
        raise ValueError('no genuine multi-choice state')
    ident=meta['state_id']
    options={c['id']:c for c in obs['candidates']}
    base=action(options[ids[0]],kind)
    actual=jr.baseline_choice(ep,stop)
    if kind=='facility':
        ok=(base['steps']==actual['steps']==meta['baseline_choice'])
    else:
        ok=(base==actual==meta['baseline_choice'])
    if not ok:
        raise ValueError('network baseline differs from recorded source behavior')
    futures=[None]
    if (idx+HEADS.index(kind))%6==5:
        futures.append(derived(seed,ident,'paired future'))
    branches=[]
    for i in ids:
        returns=[];receipts=[]
        for rep,future in enumerate(futures):
            score,path=trial(split,seed,meta,source,obs,options[i],rep,future,
                             force_base=(split=='train' and idx==0))
            returns.append(score)
            receipts.append(path)
        branches.append(dict(id=i,returns=returns,receipts=receipts))
    row=dict(seed=seed,kind=kind,state_id=ident,turn=meta['turn'],phase=meta['phase'],obs=obs,
             branches=branches,future_seeds=futures,checkpoint_sha256=meta['sha256'],
             source_rng_sha256=meta['rng_sha256'],elapsed_seconds=time.monotonic()-start)
    write(dest,raw(row))
    return dict(seed=seed,kind=kind,state_id=ident,mode='timed',futures=len(futures),
                scores=[r['returns'] for r in branches],elapsed=round(row['elapsed_seconds'],1))


def midshop(split,seed):
    from practice_room.advisor import jc_coach_runner as jr, jc_shop
    dest=WORK/'midshop'/split/f'{seed}.json'
    if dest.exists():
        return dict(seed=seed,mode='existing shop timing')
    source=read(source_file(split,seed))
    model_path=ROOT/'models/island-six-jc-shop-v1.json'
    model_hash=digest(model_path.read_bytes())
    model=jc_shop.load_shop_model(model_path)
    desired=(48,60)[(seed-SPLITS[split])%2]
    choices=sorted((m for m in source['states'] if m['kind']=='shop_mid'),key=lambda m:m['turn']!=desired)
    for m in choices:
        ep,stop=source_episode(m,source)
        advice=jc_shop.shop_advice(ep.game,model,mode='early_candidate')
        if advice['steps']:
            break
    else:
        result=dict(seed=seed,split=split,shop_sha256=model_hash,status='no_legal_early_offer',turns=[48,60])
        write(dest,raw(result))
        return result
    if digest(model_path.read_bytes())!=model_hash:
        raise ValueError('early shop model changed while making proposal')
    choice=dict(steps=advice['steps'],points_before=advice['points_before'],points_after=advice['points_after'])
    jr.apply_choice(ep,stop,choice)
    jr.advance(ep)
    timed=measurement(ep.game)
    result=dict(seed=seed,split=split,shop_sha256=model_hash,status='paired',state_id=m['state_id'],turn=m['turn'],
                checkpoint_sha256=m['sha256'],source_rng_sha256=m['rng_sha256'],future_seeds=[None],
                wait_mean_raw_seconds=source['timing']['mean_raw_seconds'],early_mean_raw_seconds=timed['mean_raw_seconds'],
                purchase=choice,timing=timed)
    write(dest,raw(result))
    return dict(seed=seed,mode='shop timing',turn=m['turn'],wait=result['wait_mean_raw_seconds'],
                early=result['early_mean_raw_seconds'],skill=choice['steps'][0]['name'])


def checked_timing(t):
    arr=t['raw_seconds']
    if (t['native_sha256']!=EXE or t['gate_schedule_sha256']!=GATES or len(arr)!=36 or
            any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in arr) or
            abs(sum(arr)/len(arr)-t['mean_raw_seconds'])>1e-9 or
            digest(raw(t['export']['native_input']))!=t['export']['native_input_sha256']):
        raise ValueError('invalid finished product or Japan Cup crossing-time evidence')


@lru_cache(maxsize=256)
def current_native_crossings(request_bytes):
    from practice_room.japan_cup import timing
    result,binary=timing._simulate(json.loads(request_bytes))
    if binary!=EXE or result['native_metadata']['gate_schedule_sha256']!=GATES:
        raise ValueError('native verification used another field or gate schedule')
    return tuple(r['raw_seconds'] for r in result['samples'])


def verify_current_time(t):
    from practice_room.japan_cup import timing
    checked_timing(t)
    # Canonical JSON sorts object keys. Native stats are an *ordered* vector;
    # restore the public export order from names, never from serialized key order.
    export=dict(t['export'])
    export['display_stats']={name:export['display_stats'][name] for name in timing.STATS}
    req=timing._request(export,dict(skills=t['submitted_skills'],rows=[]))
    if req!=t['export']['native_input'] or current_native_crossings(timing._json(req))!=tuple(t['raw_seconds']):
        raise ValueError('widened timing domain changed stored default-six input or crossings')


def verified_shard(split,seed):
    from practice_room.advisor.jc_coach import encode_decision,check_obs
    from practice_room.advisor import jc_coach_runner as jr
    from practice_room.content.user_island import DEFAULT_DECK
    source=read(source_file(split,seed))
    if source['seed']!=seed or source['split']!=split or source['cards']!=[list(c) for c in DEFAULT_DECK]:
        raise ValueError('source identity mismatch')
    verify_current_time(source['timing'])
    witness=None
    if seed==SPLITS[split]:
        # Recheck the public product-to-skill mapping as well as the lower-level
        # native request on real terminal Practice objects, one per partition.
        last=max(source['states'],key=lambda m:int(m['state_id'].rsplit('-',1)[1]))
        ep,_=source_episode(last,source)
        fresh=measurement(ep.game,jr.play_timed(ep))
        if (fresh['export']['native_input']!=source['timing']['export']['native_input']
                or fresh['raw_seconds']!=source['timing']['raw_seconds']
                or sorted(fresh['submitted_skills'],key=lambda x:x['id'])!=
                sorted(source['timing']['submitted_skills'],key=lambda x:x['id'])):
            raise ValueError('public timing parity failure on restored six-card source')
        witness=dict(state_id=last['state_id'],native_input_sha256=fresh['export']['native_input_sha256'],
                     crossings_sha256=digest(raw(fresh['raw_seconds'])))
    records=[]
    metrics=[]
    unique_inputs={source['timing']['export']['native_input_sha256']}
    for kind in HEADS:
        r=read(group_path(split,seed,kind))
        m=next(x for x in source['states'] if x['state_id']==r['state_id'])
        ep,stop=source_episode(m,source)
        obs=encode_decision(ep.game,kind)
        check_obs(obs)
        if (r['seed']!=seed or r['kind']!=kind or m['kind']!=kind or r['checkpoint_sha256']!=m['sha256']
                or r['source_rng_sha256']!=m['rng_sha256'] or r['turn']!=m['turn']
                or set(obs)!={'schema','kind','context','candidates'}):
            raise ValueError('state lineage or inference schema mismatch')
        options={c['id']:c for c in obs['candidates']}
        expected=jr.baseline_choice(ep,stop)
        base=next(c for c in options.values() if c['baseline'])
        if action(base,kind)!=expected:
            raise ValueError('final deployment baseline differs from source policy')
        ids=[b['id'] for b in r['branches']]
        if len(ids)<2 or len(ids)!=len(set(ids)) or base['id'] not in ids:
            raise ValueError('unpaired choices')
        futures=r['future_seeds']
        if not futures or futures[0] is not None or len(set(futures))!=len(futures):
            raise ValueError('ambiguous future pairing')
        probes={derived(seed,r['state_id'],'feature invariance'),*(i for i in futures if i is not None)}
        for i in probes:
            if encode_decision(jr.fork_episode(ep,i).game,kind)!=obs:
                raise ValueError('observation depends on future random draws')
        source_reuses=0
        for b in r['branches']:
            if len(b['returns'])!=len(futures) or len(b['receipts'])!=len(futures):
                raise ValueError('missing paired terminal label')
            hashes=[]
            for rep,(sec,relative) in enumerate(zip(b['returns'],b['receipts'],strict=True)):
                p=(WORK/relative).resolve()
                if not p.is_relative_to((WORK/'trials'/split/r['state_id']).resolve()):
                    raise ValueError('receipt outside source state')
                payload=p.read_bytes()
                ticket=json.loads(payload)
                hashes.append(digest(payload))
                sig=ticket['signature']
                if (sig['seed']!=seed or sig['state_id']!=r['state_id'] or sig['checkpoint_sha256']!=m['sha256']
                        or sig['id']!=b['id'] or sig['choice']!=action(options[b['id']],kind)
                        or sig['future_seed']!=futures[rep] or sig['rep']!=rep):
                    raise ValueError('mismatched action receipt')
                if ticket['source_timing_reference']:
                    if not options[b['id']]['baseline'] or rep!=0:
                        raise ValueError('only executed natural baseline may reuse its actual time')
                    t=source['timing']
                    source_reuses+=1
                else:
                    t=ticket['timing']
                    verify_current_time(t)
                if sec!=ticket['mean_raw_seconds'] or sec!=t['mean_raw_seconds'] or (
                        ticket['native_input_sha256']!=t['export']['native_input_sha256']):
                    raise ValueError('label differs from actual 36-race reward')
                unique_inputs.add(ticket['native_input_sha256'])
            b['receipt_sha256']=hashes
        # Receipts name the executed candidate, so a reporting-only source
        # revision need not invalidate a natural continuation. Check the new
        # visible features and all executed IDs/actions above before publication.
        previous=digest(raw(r['obs']))
        r['obs']=obs
        r['source_observation_sha256']=previous
        records.append(r)
        metrics.append(dict(kind=kind,phase=m['phase'],turn=m['turn'],state_id=r['state_id'],
                            futures=len(futures),choices=len(ids),labels=len(ids)*len(futures),
                            reused_source_times=source_reuses,reencoded=previous!=digest(raw(obs))))
    blob=b''.join(raw(r)+b'\n' for r in records)
    write(WORK/'verified'/split/f'{seed}.jsonl',blob)
    return dict(seed=seed,split=split,sha256=digest(blob),source_sha256=digest(source_file(split,seed).read_bytes()),
                groups=metrics,public_domain_witness=witness,unique_native_inputs=sorted(unique_inputs))


def verification_signature(split,seed):
    src=source_file(split,seed)
    paths=[src,Path(__file__),ROOT/'practice_room/advisor/jc_coach.py',ROOT/'practice_room/advisor/jc_coach_runner.py',
           ROOT/'practice_room/japan_cup/timing.py',ROOT/'practice_room/japan_cup/skills.py',
           ROOT/'practice_room/japan_cup/native/data_manifest.json',ROOT/'practice_room/japan_cup/native/japan_cup.exe']
    for kind in HEADS:
        path=group_path(split,seed,kind)
        row=read(path)
        paths.append(path)
        paths.extend(WORK/name for b in row['branches'] for name in b['receipts'])
    paths.extend(WORK/m['path'] for m in read(src)['states'])
    return digest(raw([digest(p.read_bytes()) for p in paths]))


def cached_verification(split,seed):
    path=WORK/'verified'/split/f'{seed}.audit.json'
    shard=path.with_name(f'{seed}.jsonl')
    sig=verification_signature(split,seed)
    if path.exists() and shard.exists():
        saved=read(path)
        if saved['signature']==sig and digest(shard.read_bytes())==saved['result']['sha256']:
            return saved['result']
    result=verified_shard(split,seed)
    if verification_signature(split,seed)!=sig:
        raise ValueError('source changed during parity check')
    write(path,raw(dict(signature=sig,result=result)))
    return result


def freeze(workers):
    from practice_room.japan_cup import timing as race_timing
    # This read validates the installed cache (including data and the quarter
    # patch) against the manifest. No held-out products or results are read.
    race_timing._assets()
    data_manifest=ROOT/'practice_room/japan_cup/native/data_manifest.json'
    domain_hash=digest(data_manifest.read_bytes())
    if any(digest((ROOT/'practice_room/japan_cup'/name).read_bytes())!=expected
           for name,expected in [('timing.py',TIMING_SHA),('skills.py',SKILLS_SHA)]):
        raise ValueError('unverified timing domain release')
    result={s:dict(roots=[],shard_sha256={},source_sha256={},groups=[]) for s in SPLITS}
    distinct={s:set() for s in SPLITS}
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as ex:
        fs=[ex.submit(cached_verification,s,seed) for s,lo in SPLITS.items()
            for seed in range(lo,lo+(18 if s=='train' else 6))]
        for f in as_completed(fs):
            x=f.result();o=result[x['split']];k=str(x['seed'])
            o['roots'].append(x['seed']);o['shard_sha256'][k]=x['sha256'];o['source_sha256'][k]=x['source_sha256']
            o['groups'].extend(x['groups'])
            distinct[x['split']].update(x['unique_native_inputs'])
            if x['public_domain_witness']:
                o['public_domain_witness']=x['public_domain_witness']
            shard=(WORK/'verified'/x['split']/f"{x['seed']}.jsonl").read_bytes()
            if digest(shard)!=x['sha256']:
                raise ValueError('verified shard changed before publication')
            write(DATA/x['split']/f"{x['seed']}.jsonl",shard)
    for s,lo in SPLITS.items():
        o=result[s]
        o['roots'].sort()
        o['groups'].sort(key=lambda g:g['state_id'])
        o['head_counts']=dict(Counter(g['kind'] for g in o['groups']))
        o['labels']=sum(g['labels'] for g in o['groups'])
        o['reused_source_times']=sum(g['reused_source_times'] for g in o['groups'])
        o['distinct_three_head_native_inputs']=len(distinct[s])
        o['phase_counts']={k:dict(Counter(
            (3,13,25,37,49).index(g['turn']) if k=='facility' else g['phase']
            for g in o['groups'] if g['kind']==k)) for k in HEADS}
        o['phase_definition']='turn/event: 26-turn bands; facility: indices of planning turns 3,13,25,37,49'
        mids=[read(WORK/'midshop'/s/f'{i}.json') for i in range(lo,lo+(6 if s=='train' else 4))]
        for x in mids:
            if x['seed'] not in o['roots'] or x['split']!=s or x['shop_sha256']!=digest(
                    (ROOT/'models/island-six-jc-shop-v1.json').read_bytes()):
                raise ValueError('shopping profile or source group mismatch')
            if x['status']=='paired':
                verify_current_time(x['timing'])
                if x['wait_mean_raw_seconds']!=read(source_file(s,x['seed']))['timing']['mean_raw_seconds']:
                    raise ValueError('shopping wait score disagrees with actual source')
        buff=b''.join(raw(x)+b'\n' for x in mids)
        write(DATA/'midshop'/f'{s}.jsonl',buff)
        o['midshop_sha256']=digest(buff)
        o['midshop_paired']=sum(x['status']=='paired' for x in mids)
        deltas=[x['wait_mean_raw_seconds']-x['early_mean_raw_seconds'] for x in mids if x['status']=='paired']
        o['midshop_summary']=dict(early_faster=sum(d>0 for d in deltas),early_slower=sum(d<0 for d in deltas),
                                  ties=sum(d==0 for d in deltas),
                                  mean_seconds_saved=sum(deltas)/len(deltas) if deltas else None)
        if set(o['head_counts'])!=set(HEADS) or any(set(o['phase_counts'][k])!=set(range(5 if k=='facility' else 3)) for k in HEADS):
            raise ValueError('missing natural stage coverage')
    identity=digest(raw({s:[r['shard_sha256'],r['midshop_sha256']] for s,r in result.items()}))
    paths=[Path(__file__),*(ROOT/'practice_room/advisor'/p for p in ('jc_coach.py','jc_coach_runner.py',
           'jc_shop.py','planning_runner.py','event_runner.py','skill_budget.py')),
           ROOT/'practice_room/japan_cup/timing.py',ROOT/'practice_room/japan_cup/skills.py']
    manifest=dict(schema='jc-coach-time-dataset/v1',created_utc=datetime.now(timezone.utc).isoformat(),
        split=result,training_input_sha256=identity,native_sha256=EXE,gate_schedule_sha256=GATES,
        previous_benchmark_sha256=BENCH,native_data_manifest_sha256=domain_hash,race_seeds=[240001,240036],
        target='mean_raw_seconds',better='lower',policy_objective='negative_mean_player_raw_seconds',
        source_policy='V1 turn, V2 event, Practice.recommend facility, wait midgame, skill_budget final',
        pairing='null keeps checkpoint RNG; numeric entries reseed only the cloned future',
        timing_parity='Every archived native request and every raw crossing rechecked with the frozen widened timing module; full public-API control in each split.',
        driver_sha256={p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in paths},
        weights={p:digest((ROOT/'models'/p).read_bytes()) for p in (
            'island-six-v1.json','island-six-events-v2.json','island-six-jc-shop-v1.json')},
        midshop_proposal_training=dict(role='separate shopping model; excluded from three-head training roots',
            source_seeds=read(ROOT/'models/island-six-jc-shop-v1.json')['train']['source_seeds']),
        command=['py','-3.13','-B',Path(__file__).name,'rebuild','--temp-root','NEW_EMPTY_TEMP','--workers',str(workers)])
    path=DATA/'dataset-manifest.json'
    if path.exists():
        raise FileExistsError(path)
    write(path,raw(manifest))
    print('frozen',digest(path.read_bytes()),'inputs',identity,flush=True)


def rebuild(args):
    if args.temp_root is None:
        raise ValueError('--temp-root is required for a fresh run')
    dest=args.temp_root.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    (dest/WORK.name).mkdir()
    env={**os.environ,'TEMP':str(dest),'TMP':str(dest),'TMPDIR':str(dest)}
    for mode in ('collect','label','midshop','freeze'):
        subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),mode,
                        '--workers',str(args.workers)],env=env,cwd=ROOT,check=True)


def pool(jobs,workers):
    os.environ.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as ex:
        fs=[ex.submit(fn,*args) for fn,args in jobs]
        for future in as_completed(fs):
            print(json.dumps(future.result(),ensure_ascii=True),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('collect','label','midshop','verify-ready','freeze','rebuild'))
    parser.add_argument('--temp-root',type=Path)
    parser.add_argument('--heads',nargs='+',choices=HEADS,default=HEADS)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=4)
    parser.add_argument('--train-start',type=int,default=91000)
    parser.add_argument('--train-count',type=int,default=18)
    parser.add_argument('--validation-start',type=int,default=92000)
    parser.add_argument('--validation-count',type=int,default=6)
    args=parser.parse_args()
    if args.mode=='rebuild':
        rebuild(args)
        return
    sealed=DATA/'dataset-manifest.json'
    if sealed.exists():
        parser.error('dataset is sealed; use a fresh TEMP for another run')
    if args.mode=='freeze':
        DATA.mkdir(parents=True,exist_ok=True)
        lock=DATA/'.freeze.lock'
        with lock.open('x'):
            pass
        try:
            freeze(args.workers)
        finally:
            lock.unlink()
        return
    jobs=[]
    for split,low in SPLITS.items():
        start=getattr(args,split+'_start');count=getattr(args,split+'_count')
        if count<0 or start<low or start+count>low+1000:
            parser.error('source seed outside reserved split')
        for seed in range(start,start+count):
            if args.mode=='verify-ready':
                if all(group_path(split,seed,kind).exists() for kind in HEADS):
                    jobs.append((cached_verification,(split,seed)))
            elif args.mode=='collect':
                jobs.append((collect,(split,seed)))
            elif args.mode=='label':
                jobs.extend((label,(split,seed,k)) for k in args.heads)
            elif seed-low<(6 if split=='train' else 4):
                jobs.append((midshop,(split,seed)))
    jobs.sort(key=lambda job:(job[1][1]-SPLITS[job[1][0]],job[1][0]))
    pool(jobs,args.workers)


if __name__=='__main__':
    main()
