"""Fit the Japan Cup residual heads and choose a deployment profile on validation games.

Run with py -3.13 -B -m practice_room.advisor.jc_fit physics or all.
Intermediate receipts and candidates live under TEMP. The deployment JSON is published once.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np

from . import jc_coach as coach
from .fit import Adam

WORK = Path(tempfile.gettempdir())/'jc-coach-intake-20261127'
DATA = WORK/'dataset'
STAGE = Path(tempfile.gettempdir())/'jc-coach-model-20261127'
PHYS_ROOTS = tuple(range(91000,91006))
VALIDATION_ROOTS = tuple(range(92000,92006))
PROFILES = tuple(dict(residual_strength=s,midshop_mode=m) for s in (.35,.90) for m in ('wait','early_candidate'))
SEED = 12152026
EPOCHS = 80
TIMING_SHA = '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239'
SKILLS_SHA = '90242f4f04ee3c1c165ce74003da484882af3fdc6d468f8e1c437077e4009c6d'


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        f.write(canonical(obj))
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_bytes())


def timed_input(q):
    from practice_room.japan_cup import timing
    data,exe = timing._simulate(q)
    samples = data['samples']
    if exe!=coach.NATIVE or data['native_metadata']['gate_schedule_sha256']!=coach.GATES or len(samples)!=36:
        raise ValueError('wrong physical sensitivity engine or gate schedule')
    return [s['raw_seconds'] for s in samples]


def physics_receipt(seed):
    source_path = WORK/'sources'/'train'/f'{seed}.json'
    data = source_path.read_bytes()
    source = json.loads(data)
    if source['seed']!=seed or source['split']!='train' or seed not in PHYS_ROOTS:
        raise ValueError('physics calibration outside training roots')
    original = source['timing']['export']['native_input']
    dest = STAGE/'physics'/f'{seed}.json'
    if dest.exists():
        old = read(dest)
        if (old['source_sha256']==sha(data) and old['engine']==coach.NATIVE
                and old['gate']==coach.GATES and old['calibration_version']==1):
            return dest
    rows = []
    for variant in ('actual','stamina_stress'):
        q = deepcopy(original)
        if variant=='stamina_stress':
            q['stats'][1] = min(q['stats'][1],620 + (seed%3)*100)
            q['stats'][0] = max(q['stats'][0],1650)
        base = timed_input(q)
        if variant=='actual' and abs(np.mean(base)-source['timing']['mean_raw_seconds'])>1e-8:
            raise ValueError('source finished horse did not reproduce')
        perturb = []
        for i in range(5):
            changed = deepcopy(q)
            changed['stats'][i] += 40
            perturb.append(timed_input(changed))
        rows.append(dict(variant=variant,request=q,base_raw_seconds=base,plus_40_raw_seconds=perturb))
    save(dest,dict(seed=seed,source_sha256=sha(data),engine=coach.NATIVE,gate=coach.GATES,
                   calibration_version=1,rows=rows))
    return dest


def calibrate_physics():
    x,y,originals,files = [],[],[],{}
    for seed in PHYS_ROOTS:
        path = physics_receipt(seed)
        files[str(seed)] = coach.file_sha(path)
        for row in read(path)['rows']:
            stats = np.array(row['request']['stats'])/1000.
            if row['variant']=='actual':
                originals.append(stats)
            x.append(stats)
            y.append((np.mean(row['base_raw_seconds'])-np.mean(row['plus_40_raw_seconds'],axis=1))/40.)
    proof_path=STAGE/'physics-parity.json'
    definition=dict(timing=coach.file_sha(coach.ROOT/'practice_room/japan_cup/timing.py'),
                    skills=coach.file_sha(coach.ROOT/'practice_room/japan_cup/skills.py'),files=files)
    if definition['timing']!=TIMING_SHA or definition['skills']!=SKILLS_SHA:
        raise ValueError('physics calibration requires the frozen timing-domain release')
    if not proof_path.is_file() or read(proof_path)!=definition:
        for seed in PHYS_ROOTS:
            for row in read(STAGE/'physics'/f'{seed}.json')['rows']:
                q=row['request']
                if timed_input(q)!=row['base_raw_seconds']:
                    raise ValueError('physical calibration baseline changed')
                for j,old in enumerate(row['plus_40_raw_seconds']):
                    changed=deepcopy(q)
                    changed['stats'][j]+=40
                    if timed_input(changed)!=old:
                        raise ValueError('physical calibration perturbation changed')
        save(proof_path,definition)
    center = np.mean(originals,axis=0)
    x = np.column_stack((np.ones(len(x)),np.array(x)-center))
    penalty = np.diag([.01,1.,1.,1.,1.,1.])
    coef = np.linalg.solve(x.T@x+penalty,x.T@np.array(y)).T
    return dict(mean_stats=center.tolist(),coef=coef.tolist(),sources=files,parity_proof=coach.file_sha(proof_path),
                method='paired native +40 display points; 6 training horses and 6 synthetic stamina-stress variants',
                seconds_saved_per_display_point_range=[np.min(y,axis=0).tolist(),np.max(y,axis=0).tolist()])


def check_labels(row,split):
    source_base = None
    for branch in row['branches']:
        paths = branch['receipts']
        if len(paths)!=len(branch['returns']) or len(paths)!=len(row['future_seeds']):
            raise ValueError('missing terminal measurement receipts')
        for rep,(p,y,future) in enumerate(zip(paths,branch['returns'],row['future_seeds'],strict=True)):
            path = (WORK/p).resolve()
            if not path.is_relative_to((WORK/'trials'/split).resolve()):
                raise ValueError('branch receipt outside its source split')
            receipt = read(path)
            sig = receipt['signature']
            if (any(sig[k]!=row[k] for k in ('seed','kind','state_id','checkpoint_sha256'))
                    or sig['id']!=branch['id'] or sig['rep']!=rep or sig['future_seed']!=future):
                raise ValueError('branch receipt and decision mismatch')
            if receipt['source_timing_reference']:
                base = next(c for c in row['obs']['candidates'] if c['id']==branch['id'])
                if not base['baseline'] or future is not None:
                    raise ValueError('reused source score on a counterfactual')
                if source_base is None:
                    source_base = read(WORK/'sources'/split/(str(row['seed'])+'.json'))['timing']
                timing = source_base
            else:
                timing = receipt['timing']
            times = timing['raw_seconds']
            if (len(times)!=36 or not all(math.isfinite(x) and x>0 for x in times)
                    or timing['native_sha256']!=coach.NATIVE or timing['gate_schedule_sha256']!=coach.GATES
                    or timing['export']['native_input_sha256']!=receipt['native_input_sha256']
                    or abs(math.fsum(times)/36-y)>1e-8 or abs(receipt['mean_raw_seconds']-y)>1e-8):
                raise ValueError('target does not reproduce 36 personal raw clocks')


def load_rows(split,manifest):
    low = {'train':91000,'validation':92000}[split]
    hashes = manifest['split'][split]['shard_sha256']
    rows,seen = [],set()
    for seed_text,digest in sorted(hashes.items()):
        seed = int(seed_text)
        if seed_text!=str(seed) or not low<=seed<low+1000:
            raise ValueError('source root outside reserved split')
        raw = (DATA/split/f'{seed}.jsonl').read_bytes()
        if sha(raw)!=digest:
            raise ValueError(f'changed shard: {seed}')
        for line in raw.splitlines():
            r = json.loads(line)
            if r['seed']!=seed or r['state_id'] in seen or r['kind']!=r['obs']['kind']:
                raise ValueError('invalid source root or duplicate decision')
            seen.add(r['state_id'])
            coach.check_obs(r['obs'])
            check_labels(r,split)
            rows.append(r)
    return rows


def paired_blocks(rows,kind):
    blocks=[]
    for r in rows:
        if r['kind']!=kind:
            continue
        pool = {c['id']:c for c in r['obs']['candidates']}
        branches = [x for x in r['branches'] if x.get('returns')]
        if not branches:
            continue
        ids = [b['id'] for b in branches]
        futures = r['future_seeds']
        if (len(ids)<2 or len(ids)!=len(set(ids)) or not set(ids)<=pool.keys()
                or not futures or len(futures)!=len(set(futures))
                or any(len(b['returns'])!=len(futures) or any(type(v) not in (float,int)
                       or not math.isfinite(v) or v<=0 for v in b['returns']) for b in branches)):
            raise ValueError(f'invalid paired timing targets: {r["state_id"]}')
        candidates = [pool[i] for i in ids]
        if not any(c['baseline'] for c in candidates):
            raise ValueError(f'paired timing lacks baseline: {r["state_id"]}')
        blocks.append((r,candidates,-np.array([np.mean(b['returns']) for b in branches])))
    if not blocks:
        raise ValueError('missing true paired supervision for '+kind)
    return blocks


def fit_head(kind,blocks,physics,rng):
    # Each checkpoint gets one vote regardless of the number of paired actions.
    # Raw target is seconds saved vs this checkpoint's mean, using identical futures.
    all_x = np.array([c['features'] for _,cs,_ in blocks for c in cs])
    center = all_x.mean(axis=0)
    inv_scale = 1/np.maximum(.20,all_x.std(axis=0))
    scale = float(max(.025,np.median([np.ptp(y) for _,_,y in blocks])))
    xx,gg,ys,masses = [],[],[],[]
    spans = []
    for r,cs,y in blocks:
        start = len(xx)
        g = r['obs']['context']
        priors = np.array([c['prior']+coach._physics(physics,g,c['display_gains'])/scale for c in cs])
        target = (y-y.mean())/scale - (priors-priors.mean())
        xx.extend(c['features'] for c in cs)
        gg.extend([g]*len(cs))
        ys.extend(target)
        masses.extend([1/(len(cs)*len(blocks))]*len(cs))
        spans.append(slice(start,len(xx)))
    x = np.clip((np.array(xx)-center)*inv_scale,-5,5)
    g = np.array(gg)
    y = np.clip(np.array(ys),-4,4)
    mass=np.array(masses)
    dims=coach._shapes(kind)
    w={k:np.zeros(v) for k,v in dims.items() if k not in ('center','inv_scale')}
    for k in ('context','action','head'):
        w[k] = rng.normal(0.,.65/np.sqrt(w[k].shape[-1]),size=w[k].shape)
    optim=Adam()
    for _ in range(EPOCHS):
        h=np.tanh(x@w['action'].T+g@w['context'].T+w['bias'])
        pred=x@w['direct']+h@w['head']
        grad=np.empty_like(pred)
        for sp in spans:
            error=pred[sp]-y[sp]
            d=np.clip(error-error.mean(),-1.5,1.5)
            grad[sp]=mass[sp]*(d-d.mean())
        dh=grad[:,None]*w['head']*(1-h*h)
        grads=dict(direct=grad@x,head=grad@h,action=dh.T@x,context=dh.T@g,bias=dh.sum(axis=0))
        for k in ('direct','head','action','context'):
            grads[k]+=.12*w[k]
        optim.update(w,grads,.009)
    return {**{k:v.tolist() for k,v in w.items()},'center':center.tolist(),
            'inv_scale':inv_scale.tolist(),'target_scale':scale}


def audit(model,blocks):
    changed=[];labelled=[];pair=[];gains=[];full_gains=[];groups=set();reps=0
    for r,cs,y in blocks:
        ranked=coach.rank_decision(model,r['obs'])
        values={c['id']:v for c,v in zip(cs,y)}
        base=next(c['id'] for c in cs if c['baseline'])
        top=ranked[0]['id']
        measured=[c['id'] for c in ranked if c['id'] in values]
        changed.append(top!=base)
        labelled.append(measured[0]!=base)
        gains.append(values[measured[0]]-values[base])
        if top in values:
            full_gains.append(values[top]-values[base])
        pair.extend(float(values[a]>values[b]) for i,a in enumerate(measured) for b in measured[i+1:]
                    if values[a]!=values[b])
        groups.add(r['seed']); reps+=len(cs)*len(r['future_seeds'])
    return dict(states=len(blocks),source_roots=len(groups),terminal_branches=reps,
                unrestricted_disagreements=sum(changed),measured_disagreements=sum(labelled),
                measured_pair_accuracy=float(np.mean(pair)) if pair else None,
                measured_top_seconds_saved_vs_baseline=float(np.mean(gains)),
                unrestricted_choice_measured=len(full_gains),
                unrestricted_seconds_saved_when_measured=float(np.mean(full_gains)) if full_gains else None)


def manifest_path():
    return DATA/'dataset-manifest.json'


def check_manifest(manifest):
    spec = manifest['driver_sha256']
    expected = {'practice_room/japan_cup/timing.py':TIMING_SHA,
                'practice_room/japan_cup/skills.py':SKILLS_SHA,
                'practice_room/advisor/jc_coach.py':coach.file_sha(Path(coach.__file__))}
    for key,value in expected.items():
        if coach.file_sha(coach.ROOT/key)!=value or spec[key]!=value:
            raise ValueError('incompatible data producer: '+key)
    if (manifest['schema']!='jc-coach-time-dataset/v1' or manifest['native_sha256']!=coach.NATIVE
            or manifest['gate_schedule_sha256']!=coach.GATES or manifest['target']!='mean_raw_seconds'
            or manifest['policy_objective']!=coach.TARGET or manifest['better']!='lower'
            or manifest['race_seeds']!=[240001,240036]
            or manifest['weights']['island-six-v1.json']!=coach.V1
            or manifest['weights']['island-six-events-v2.json']!=coach.V2):
        raise ValueError('wrong coaching experiment protocol')
    inputs={key:[part['shard_sha256'],part['midshop_sha256']] for key,part in manifest['split'].items()}
    if sha(canonical(inputs))!=manifest['training_input_sha256']:
        raise ValueError('changed frozen training input list')


def train():
    manifest=read(manifest_path())
    check_manifest(manifest)
    tr,va = [load_rows(s,manifest) for s in ('train','validation')]
    if {r['seed'] for r in tr}&{r['seed'] for r in va}:
        raise ValueError('source game split overlap')
    physics=calibrate_physics()
    rng=np.random.default_rng(SEED)
    # Shop may finish later; bind its actual immutable SHA during validation.
    model=dict(heads={},physics=physics,profile=PROFILES[0],training=dict(
        seed=SEED,epochs=EPOCHS,manifest_sha256=coach.file_sha(manifest_path()),
        training_input_sha256=manifest['training_input_sha256'],
        roots={k:sorted({r['seed'] for r in rows}) for k,rows in [('train',tr),('validation',va)]},
        score_formula='visible prior + profile strength * (trained nonlinear/linear correction + simulator-calibrated stat term)',
        objective='within-state paired differences of negative mean player raw_seconds; smooth L1',
        prior='bounded V1/V2 preference or original facility suffix; no evaluation-score labels',
        selection_plan=dict(profiles=PROFILES,roots=VALIDATION_ROOTS,criterion='lowest complete paired end-to-end mean raw seconds')))
    for kind in coach.KINDS:
        model['heads'][kind]=fit_head(kind,paired_blocks(tr,kind),physics,rng)
    save(STAGE/'trained.json',model)
    return model


def profile_root(args):
    from . import jc_coach_runner as run,jc_shop
    root,model,shop_sha,model_key=args
    if root not in VALIDATION_ROOTS or coach.file_sha(coach.SHOP_PATH)!=shop_sha:
        raise ValueError('validation root or shopping weights mismatched')
    folder=STAGE/'validation'/model_key
    dest=folder/f'{root}.json'
    if dest.exists():
        return read(dest)
    shop=jc_shop.load_shop_model(coach.SHOP_PATH)
    from practice_room.core.restore import capture_practice,restore_practice
    from practice_room.content.user_island import user_island_content
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
    from practice_room.japan_cup.timing import is_finished_product
    state_id=f'coach-validation-{root}'
    opening=folder/f'{root}-opening.json'
    if not opening.exists():
        save(opening,capture_practice(run.new_episode(root).game,game_id=state_id))
    state=read(opening)
    restored=restore_practice(state,game_id=state_id,content=user_island_content(),
                              expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    initial=run.resume_episode(restored)
    opening_sha=coach.file_sha(opening)
    options=[]
    for idx,prof in enumerate((None,*PROFILES)):
        receipt=folder/f'{root}-option-{idx}.json'
        if receipt.exists():
            previous=read(receipt)
            if previous['profile']!=prof or previous['opening_sha256']!=opening_sha:
                raise ValueError('cached validation option has a different origin or profile')
            options.append(previous)
            continue
        ep=run.fork_episode(initial)
        candidate={**model,'profile':prof}
        decisions={k:dict(choice_states=0,disagreements=0) for k in coach.KINDS}
        def choose(game,kind):
            advice=run.deployed_advice(game,kind,candidate,shop)
            if kind in decisions and len(advice['ranked'])>1:
                decisions[kind]['choice_states']+=1
                decisions[kind]['disagreements']+=int(not advice['best']['baseline'])
            return advice['choice']
        chooser=None if prof is None else choose
        trace=[]
        try:
            timed=run.play_timed(ep,choose=chooser,trace=trace)
        except ValueError:
            if ep.game.done and not is_finished_product(ep.game):
                result=dict(profile=prof,status='early_exit',mean_raw_seconds=None,opening_sha256=opening_sha)
                save(receipt,result)
                options.append(result)
                continue
            raise
        if timed['sample_count']!=36 or timed['score']!=-timed['mean_raw_seconds']:
            raise ValueError('validation episode missing physical result')
        result=dict(profile=prof,status='ok',mean_raw_seconds=timed['mean_raw_seconds'],opening_sha256=opening_sha,
                            timing_request_sha256=timed['export']['native_input_sha256'],
                            native_input=timed['export']['native_input'],native_sha256=timed['engine']['native_sha256'],
                            gate_sha256=timed['preset']['gate_schedule_sha256'],decisions=decisions,
                            raw_seconds=[r['raw_seconds'] for r in timed['samples']],
                            midshop=[r['executed'] for r in trace if r['kind']=='shop_mid'])
        save(receipt,result)
        options.append(result)
    result=dict(seed=root,model_key=model_key,opening_sha256=opening_sha,options=options)
    save(dest,result)
    return result


def select(workers):
    if coach.COACH_PATH.exists():
        raise FileExistsError(coach.COACH_PATH)
    model=read(STAGE/'trained.json')
    manifest=read(manifest_path())
    check_manifest(manifest)
    if model['training']['manifest_sha256']!=coach.file_sha(manifest_path()):
        raise ValueError('head weights were fitted on a different freeze')
    model['contract']=coach.contract(coach.SHOP_PATH)
    if model['contract']['shop_sha256']!=manifest['weights']['island-six-jc-shop-v1.json']:
        raise ValueError('midgame evidence and deployed shopping weights differ')
    shopping=read(coach.SHOP_PATH)
    model['training']['shopping_training']=dict(
        source_roots=shopping['train']['source_seeds'],source_role='separately authorized historical V3 shopping supervision',
        final_selection='official candidate bundles replayed at this final shop; lowest actual 36-race mean raw seconds')
    drivers=('jc_shop.py','jc_coach_runner.py','planning_runner.py','skill_budget.py')
    runtime={k:coach.file_sha(Path(coach.__file__).with_name(k)) for k in drivers}
    model['training']['validation_runtime']=runtime
    model['training']['fit_sha256']=coach.file_sha(Path(__file__))
    key=sha(canonical(model)+canonical(PROFILES)+Path(__file__).read_bytes())
    args=[(r,model,model['contract']['shop_sha256'],key) for r in VALIDATION_ROOTS]
    os.environ['PYTHONHASHSEED']='0'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(profile_root,args_) for args_ in args]
        results=sorted((f.result() for f in as_completed(jobs)),key=lambda r:r['seed'])
    scores=[]
    for i,prof in enumerate((None,*PROFILES)):
        times=[r['options'][i]['mean_raw_seconds'] for r in results]
        scores.append(dict(profile=prof,seconds=times,mean=statistics_mean(times)))
    eligible=[row for row in scores[1:] if row['mean'] is not None]
    if not eligible:
        raise ValueError('all nonzero validation profiles have failed careers')
    if coach.contract(coach.SHOP_PATH)!=model['contract'] or any(
            coach.file_sha(Path(coach.__file__).with_name(k))!=v for k,v in runtime.items()):
        raise ValueError('validation code/weights changed before selection')
    winner=min(eligible,key=lambda row:row['mean'])
    model['profile']=winner['profile']
    model['training']['validation_profiles']=scores
    index=1+PROFILES.index(model['profile'])
    model['training']['validation_policy_decisions']={k:{
        field:sum(r['options'][index]['decisions'][k][field] for r in results)
        for field in ('choice_states','disagreements')} for k in coach.KINDS}
    model['training']['validation_midshop_buys']=sum(bool(step['purchased']) for r in results
                                                    for step in r['options'][index]['midshop'])
    model['training']['validation_receipts_sha256']=sha(canonical(results))
    manifest=read(manifest_path())
    for split in ('train','validation'):
        rows=load_rows(split,manifest)
        model['training'][split]={kind:audit(model,paired_blocks(rows,kind)) for kind in coach.KINDS}
    tmp=STAGE/'selected.json'
    save(tmp,model)
    loaded=coach.load_coach_model(tmp)
    for kind in coach.KINDS:
        for row in (r for r in rows if r['kind']==kind):
            if coach.rank_decision(loaded,row['obs'])!=coach.rank_decision(model,row['obs']):
                raise RuntimeError('deployment serialization changed ranking')
    # Publish a complete file, fail atomically if a prior release appears.
    with tempfile.NamedTemporaryFile(dir=coach.MODELS,delete=False) as stream:
        staged=Path(stream.name)
        stream.write(tmp.read_bytes())
    try:
        os.link(staged,coach.COACH_PATH)
    finally:
        staged.unlink(missing_ok=True)
    print(json.dumps(dict(sha256=coach.file_sha(coach.COACH_PATH),profile=model['profile'],
                          validation_profiles=scores,heads=model['training']['validation'])))


def statistics_mean(values):
    if any(v is None for v in values):
        return None
    return float(np.mean(values))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('physics','train','select','all'))
    p.add_argument('--workers',type=int,choices=range(1,7),default=3)
    args=p.parse_args()
    if args.stage=='physics':
        print(json.dumps(calibrate_physics()))
    if args.stage in ('train','all'):
        train()
    if args.stage in ('select','all'):
        select(args.workers)


if __name__=='__main__':
    main()