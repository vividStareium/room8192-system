"""Rebuild and freeze event training data from the practice project root.

python -m practice_room.advisor.freeze_event_dataset rebuild --temp-root NEW_DIR
python -m practice_room.advisor.freeze_event_dataset freeze

The rebuild runs only in a fresh work directory. It never writes model weights.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import train_event_advisor as t

MODULE = 'practice_room.advisor.freeze_event_dataset'
OWNED_CASES = ((61017,'強大的容器蘊藏著堅強的心','中距離直線◯'),
               (61024,'若能照亮某人的路','初期灵巧'))
# Actual event ordinals on each natural trajectory. Selection used only visible
# type/phase/choice data. Retaining the schedule avoids reselecting a new set.
BRANCH_EVENTS = {
    61000:16, 61001:34, 61002:9, 61003:1, 61004:21, 61005:22, 61007:26, 61008:8,
    61010:27, 61011:17, 61012:10, 61015:20, 61017:19, 61020:24, 61022:16, 61023:19,
    61025:10, 61028:27, 61030:0, 61031:5, 61032:2, 61033:16, 61034:12, 61035:21,
    61036:2, 61037:1, 61039:14, 61044:3, 61045:12, 61047:9,
    62000:27, 62001:2, 62002:1, 62003:4, 62004:20, 62005:20, 62006:12, 62007:21,
}


def axes(obs):
    """Consider a context axis only when offered effects differ across options."""
    state = obs['state']
    actions = [a for a in obs['actions'] if a['selectable']]
    signatures = []
    values = {}
    for a in actions:
        sig = defaultdict(set)
        for b in a['branches']:
            e = b['effect']
            if e['hp'] > 0:
                key = ('hp','hp')
                values[key] = state['hp']/state['max_hp']
                sig[key].add(e['hp'])
            for i,gain in enumerate(e['stats']):
                if gain > 0:
                    key = ('stat_room',str(i))
                    values[key] = state['stat_room'][i]
                    sig[key].add(gain)
            for h in e['hints']:
                for axis,value in [('learned',int(h['effective_owned'])),('hint_level',h['current_level'])]:
                    key = (axis,h['name'])
                    values[key] = value
                    sig[key].add(h['level'])
        signatures.append(sig)
    return {k:v for k,v in values.items() if len({tuple(sorted(s[k])) for s in signatures})>1}


def enough(axis, low, high):
    if axis=='hp':
        return low<=0.65 and high>=0.80 and high-low>=0.25
    if axis=='stat_room':
        return low<=100 and high>=300
    return high-low>=1


def endpoint(row, history):
    return {**{k:row[k] for k in ('seed','turn','event_index','obs','teacher_action','teacher_scores')},
            'source':history,'purchases':row.get('purchases',[])}


def make_pairs(split):
    groups = defaultdict(list)
    original = {}
    interventions = []
    for part,history in ((t.DATA/split,'natural'),(t.WORK/'histories'/split,'legal_purchase_history')):
        for path in sorted(part.glob('*.jsonl')):
            for row in t.read_rows(path):
                if history!='natural' and not row['purchases']:
                    continue
                obs = row['obs']
                group = (obs['event']['id'],tuple((a['id'],a['label']) for a in obs['actions']))
                end = endpoint(row,history)
                groups[group].append((end,axes(obs)))
                if history=='natural':
                    original[row['seed'],row['event_index']] = end
                elif 'paired_to_event_index' in row:
                    left=original[row['seed'],row['paired_to_event_index']]
                    skill=row['purchases'][0]['name']
                    key=('learned',skill)
                    if axes(left['obs']).get(key)!=0 or axes(obs).get(key)!=1:
                        raise ValueError('targeted purchase did not change a relevant ownership axis')
                    interventions.append(dict(kind='visible_condition_pair',axis='learned',detail=skill,
                        event_id=obs['event']['id'],source='matched legal purchase before same event on same root',
                        values=[0,1],teacher_order_changed=(left['teacher_action'] is not None and
                            end['teacher_action'] is not None and left['teacher_action']!=end['teacher_action']),
                        left=left,right=end))
    output = []
    for (event_id,labels),rows in sorted(groups.items()):
        best = {}
        for (a,va),(b,vb) in itertools.combinations(rows,2):
            for key in va.keys() & vb.keys():
                axis,detail = key
                x,y=va[key],vb[key]
                left,right,low,high=(a,b,x,y) if x<y else (b,a,y,x)
                if not enough(axis,low,high):
                    continue
                flip=left['teacher_action'] is not None and right['teacher_action'] is not None and (
                    left['teacher_action']!=right['teacher_action'])
                rank=(flip, left['seed']==right['seed'], high-low, -left['seed'], -right['seed'])
                if key not in best or rank>best[key][0]:
                    best[key]=(rank,dict(kind='visible_condition_pair',axis=axis,detail=detail,
                        event_id=event_id,source='observed pre-choice states; auxiliary warm-start only',
                        values=[low,high],teacher_order_changed=flip,left=left,right=right))
        output.extend(row for _,row in (best[k] for k in sorted(best)))
    # Preserve the actual within-root intervention even when a between-root
    # example makes a larger change to the teacher ranking.
    for intervention in interventions:
        def ref(row):
            return (row['event_id'],row['axis'],row['detail'],*((row[end]['seed'],row[end]['event_index'],
                    row[end]['source']) for end in ('left','right')))
        output=[row for row in output if ref(row)!=ref(intervention)]
        output.append(intervention)
    path=t.DATA/'auxiliary'/split/'pairs.jsonl'
    t.write_json(path,output,lines=True)
    print('pairs',split,len(output),dict(Counter(row['axis'] for row in output)),flush=True)
    return output


def collect_owned(seed,title,skill):
    from practice_room.advisor import event_runner as runner
    from practice_room.advisor.event_features import encode_event
    started=time.monotonic()
    split=next(split for split,low in t.SPLITS.items() if low<=seed<low+1000)
    hashes=t.versions()
    rows=t.read_rows(t.DATA/split/f'{seed}.jsonl')
    anchor=next(r for r in rows if r['obs']['event']['title']==title and any(
        h['name']==skill and h['cost_before'] is not None and not h['effective_owned']
        for a in r['obs']['actions'] for b in a['branches'] for h in b['effect']['hints']))
    dest=t.WORK/'histories'/split/f'{seed}.jsonl'
    if dest.exists():
        raise FileExistsError(dest)
    game=runner.new_game(seed)
    checkpoint=None
    for r in rows[:anchor['event_index']]:
        assert runner.advance_to_event(game)
        assert game._event_view()['title']==r['obs']['event']['title'] and game.turn==r['turn']
        runner.apply_event(game,r['behavior_action'])
        if game.pending_events or game.turn_in_progress or game.planning or game.done or game.final_shop:
            continue
        quote=next((q for q in game.skill_shop() if q['name']==skill and q['cost'] is not None and
                    not q['learned'] and q['prerequisite_met'] and q['cost']<=game.skill_pt),None)
        if quote is not None:
            checkpoint=(runner.fork_game(game),r['event_index']+1,quote['cost'])
    if checkpoint is None:
        return {'seed':seed,'reachable':False,'reason':'no earlier observed purchase opportunity'}
    game,index,cost=checkpoint
    before=game.skill_pt
    game.buy_skill(skill)
    assert before-game.skill_pt==cost and skill in game.skills
    purchase=dict(turn=game.turn,name=skill,cost=cost,points_before=before)
    while runner.advance_to_event(game):
        obs=encode_event(game)
        if obs['event']['id']==anchor['obs']['event']['id']:
            assert any(h['name']==skill and h['effective_owned'] for a in obs['actions']
                       for b in a['branches'] for h in b['effect']['hints'])
            scores,best=t.decision(obs)
            row=dict(seed=seed,event_index=index,turn=game.turn,obs=obs,teacher_scores=scores,
                     teacher_action=best,purchases=[purchase],kind='legal_purchase_history',
                     paired_to_event_index=anchor['event_index'])
            t.write_json(dest,[row],lines=True)
            t.write_json(dest.parent/'metadata'/f'{seed}.json',dict(seed=seed,split=split,rows=1,
                source_hashes=hashes,sha256=t.digest(dest),purchases=[purchase],
                target_title=title,target_skill=skill,targeted_aux_sha256=t.digest(Path(__file__)),
                elapsed_seconds=time.monotonic()-started))
            return dict(seed=seed,reachable=True,turn=game.turn,original_turn=anchor['turn'],purchase=purchase)
        original=next((r for r in rows if r['turn']==game.turn and r['obs']['event']['id']==obs['event']['id']),None)
        legal=[a['id'] for a in obs['actions'] if a['selectable']]
        if original is not None and original['behavior_action'] in legal:
            action=original['behavior_action']
        else:
            _,best=t.decision(obs)
            action=legal[0] if best is None else best
        runner.apply_event(game,action)
        index+=1
    return dict(seed=seed,reachable=False,reason='target did not recur after normal purchase')


def verify(split, pairs):
    root=t.DATA/split
    phases,events,real,behavior,aux_axes=Counter(),Counter(),Counter(),Counter(),Counter()
    sources,shards,selected={}, {}, []
    future_pool=set()
    obs_by_source={}
    seconds=0
    present=set()
    for path in sorted(root.glob('*.jsonl')):
        seed=int(path.stem)
        m=json.loads((root/'metadata'/f'{seed}.json').read_bytes())
        assert t.SPLITS[split]<=seed<t.SPLITS[split]+1000 and m['seed']==seed and m['split']==split
        assert m['source_hashes']==t.versions() and m['sha256']==t.digest(path)
        sources[str(seed)]=m['source_hashes']['practice_room/advisor/event_features.py']
        shards[path.relative_to(t.WORK).as_posix()]=m['sha256']
        shards[(root/'metadata'/f'{seed}.json').relative_to(t.WORK).as_posix()]=t.digest(root/'metadata'/f'{seed}.json')
        seconds+=m['elapsed_seconds']
        rows=t.read_rows(path)
        assert rows and len(rows)==m['rows'] and m['counts']['multi']==len(rows)
        assert len({r['terminal_score'] for r in rows})==1
        branch_count=0
        behavior_rng=random.Random(t.derived(seed,'behavior'))
        for i,r in enumerate(rows):
            obs=r['obs']
            assert r['event_index']==i and r['seed']==seed and obs['state']['turn']==r['turn']
            assert obs['version']=='island-six-event-visible-v2'
            assert all(a['id']==j for j,a in enumerate(obs['actions']))
            legal=[a['id'] for a in obs['actions'] if a['selectable']]
            assert r['behavior_action'] in legal and t.decision(obs)==(r['teacher_scores'],r['teacher_action'])
            best=r['teacher_action']
            expected=(behavior_rng.choice(legal) if best is None or behavior_rng.random()<m['epsilon'] else best)
            if expected!=r['behavior_action']:
                raise ValueError(f'frozen behavior recipe disagrees at {seed}/{i}')
            assert type(r['terminal_score']) is int
            obs_by_source[(seed,i,'natural')]=r
            title=obs['event']['title']
            present.add(title)
            behavior['rows']+=1
            behavior['nonfirst']+=r['behavior_action']!=0
            behavior['teacher_nonfirst']+=r['teacher_action'] not in (None,0)
            behavior['teacher_known']+=r['teacher_action'] is not None
            if not r['branches']:
                continue
            branch_count+=1
            assert BRANCH_EVENTS.get(seed)==i
            assert legal==[b['id'] for b in r['branches']]
            fs=r['future_seeds']
            assert fs==[t.derived(seed,'future',i,n) for n in range(len(fs))] and len(fs)>=2
            assert not future_pool.intersection(fs)
            future_pool.update(fs)
            for branch in r['branches']:
                assert len(branch['returns'])==len(fs) and all(type(x) is int for x in branch['returns'])
            n=len(fs)*len(legal)
            events[obs['event']['id']]+=1
            phases[min(2,(r['turn']-1)//26)]+=1
            real['states']+=1
            real['terminal_rollouts']+=n
            selected.append(dict(seed=seed,event_index=i,turn=r['turn'],title=title,futures=len(fs),rollouts=n))
        assert branch_count==int(seed in BRANCH_EVENTS)
        assert m['branch_states']==branch_count and m['rollouts']==sum(
            len(b['returns']) for r in rows for b in r['branches'])
    for path in sorted((t.WORK/'histories'/split).glob('*.jsonl')):
        hist_meta=path.parent/'metadata'/(path.stem+'.json')
        m=json.loads(hist_meta.read_bytes())
        assert m['source_hashes']==t.versions() and m['sha256']==t.digest(path) and str(m['seed']) in sources
        shards[path.relative_to(t.WORK).as_posix()]=m['sha256']
        shards[hist_meta.relative_to(t.WORK).as_posix()]=t.digest(hist_meta)
        for r in t.read_rows(path):
            assert 'terminal_score' not in r and 'branches' not in r
            obs_by_source[(r['seed'],r['event_index'],'legal_purchase_history')]=r
    for p in pairs:
        assert 'returns' not in p and 'terminal_score' not in p
        for label in ('left','right'):
            e=p[label]
            row=obs_by_source[e['seed'],e['event_index'],e['source']]
            assert row['obs']==e['obs'] and row['teacher_scores']==e['teacher_scores']
            assert e['obs']['event']['id']==p['event_id'] and 'terminal_score' not in e and 'branches' not in e
        assert enough(p['axis'],*p['values'])
        aux_axes[p['axis']]+=1
    pair_path=t.DATA/'auxiliary'/split/'pairs.jsonl'
    shards[pair_path.relative_to(t.WORK).as_posix()]=t.digest(pair_path)
    expected_roots=range(t.SPLITS[split],t.SPLITS[split]+(48 if split=='train' else 10))
    if sorted(map(int,sources))!=list(expected_roots):
        raise ValueError(f'incomplete source group {split}')
    return dict(roots=sorted(map(int,sources)),shard_sha256={
                    seed:shards[f'dataset/{split}/{seed}.jsonl'] for seed in sources},
                auxiliary_sha256=t.digest(pair_path),natural=dict(behavior),mc=dict(real),
                phase_counts=dict(phases),event_types=dict(events),selected=selected,
                target_titles_present=sorted(set(t.TARGETS)&present),
                auxiliary_pairs=dict(aux_axes),auxiliary_teacher_flips=sum(p['teacher_order_changed'] for p in pairs),
                natural_and_branch_worker_seconds=seconds,files=shards)


def commands(workers):
    sampler=['train_event_advisor.py']
    module=['-m',MODULE]
    return [
        sampler+['base','--train-start','61000','--train-count','48','--validation-start','62000',
                 '--validation-count','10','--workers',str(workers)],
        module+['branches','--workers',str(workers)],
        sampler+['aux','--train-count','12','--validation-count','3','--workers',str(workers)],
        module+['owned'],
        module+['freeze'],
    ]


def freeze():
    reports={s:verify(s,make_pairs(s)) for s in t.SPLITS}
    assert not set(reports['train']['roots']).intersection(reports['validation']['roots'])
    content={s:{'shards':r['shard_sha256'],'pairs':r['auxiliary_sha256']} for s,r in reports.items()}
    identity=sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    evidence=t.WORK/'replay-evidence'/'migration.json'
    manifest=dict(schema='six-card-event-data-v2',frozen_utc=datetime.now(timezone.utc).isoformat(),
        baseline='2fd45eb654c07a17dded0ca97d5216b0c826d04a',turn_weights_sha256=t.V1,
        event_contract='island-six-event-visible-v2',sources=t.versions(),
        artifact_root=str(t.WORK),working_directory=str(t.ROOT),
        producer=['py','-3.13','-B','-X','utf8'], commands=commands(6),
        branch_event_ordinals=BRANCH_EVENTS,paired_futures_per_option=2,
        trainer_input_sha256=identity,packager_sha256=t.digest(Path(__file__)),
        behavior='visible known choice utility with per-root exploration; unknown or tied chooses uniformly',
        branch_continuation='same V1 top turn, common event teacher with first selectable on abstention',
        rollout_target='final engine known_total, paired game.rng seed shared by options',
        auxiliary='same event and real option order. Observations only; never terminal returns.',
        split=reports)
    if evidence.is_file():
        migration=json.loads(evidence.read_bytes())
        if set(map(int,migration))!=set(reports['train']['roots']+reports['validation']['roots']):
            raise ValueError('incomplete historical replay report')
        for seed,entry in migration.items():
            meta_path=t.DATA/entry['split']/'metadata'/f'{seed}.json'
            meta=json.loads(meta_path.read_bytes())
            if (entry['rows']!=meta['rows'] or entry['original_sha256']!=meta['original_shard_sha256']
                    or entry['deployed_feature_sha256']!=meta['source_hashes']['practice_room/advisor/event_features.py']
                    or entry['evidence_sha256']!=t.digest(t.WORK/entry['evidence_path'])):
                raise ValueError(f'historical replay evidence mismatch for {seed}')
        manifest['migration_report']=dict(path=evidence.relative_to(t.WORK).as_posix(),
                                           sha256=t.digest(evidence))
    alternate=t.WORK/'fresh-verification'/t.WORK.name/'dataset'
    if alternate.is_dir():
        check={}
        for split in t.SPLITS:
            receipts={}
            for shard in sorted((alternate/split).glob('*.jsonl')):
                rows=t.read_rows(shard)
                original=t.read_rows(t.DATA/split/shard.name)
                for group in (rows,original):
                    for row in group:
                        row['branches']=[]
                        row.pop('future_seeds',None)
                if rows!=original:
                    raise ValueError(f'clean TEMP trajectory differs for {split}/{shard.name}')
                receipts[shard.stem]={'rows':len(rows),'source_sha256':t.digest(shard)}
            check[split]=receipts
        manifest['clean_temp_natural_trajectory_check']=check
    path=t.DATA/'dataset-manifest.json'
    t.write_json(path,manifest)
    print('manifest',path,t.digest(path),'trainer-input',identity,flush=True)


def branch_schedule(workers):
    with ProcessPoolExecutor(max_workers=workers,initializer=t.initialize,initargs=(t.versions(),)) as pool:
        jobs=[]
        for seed,index in BRANCH_EVENTS.items():
            split='train' if seed<62000 else 'validation'
            jobs.append(pool.submit(t.label_state,split,seed,index,2))
        for job in as_completed(jobs):
            print(job.result(),flush=True)


def rebuild(temp_root,workers):
    if temp_root is None:
        raise ValueError('rebuild requires --temp-root pointing to a fresh destination')
    dest=temp_root.expanduser().resolve()
    dest.mkdir(parents=True,exist_ok=True)
    work=dest/'island-six-event-training-20261127'
    if work.exists():
        raise FileExistsError(f'choose a fresh TEMP directory; dataset already exists: {work}')
    # Reserve the new work directory before any subprocess starts.
    work.mkdir()
    env={**os.environ,'TEMP':str(dest),'TMP':str(dest),'TMPDIR':str(dest)}
    for args in commands(workers):
        subprocess.run([sys.executable,'-B','-X','utf8',*args],cwd=t.ROOT,env=env,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('rebuild','branches','owned','pairs','freeze'))
    p.add_argument('--workers',type=int,choices=range(1,7),default=6)
    p.add_argument('--temp-root',type=Path,help='fresh parent for the isolated event data work directory')
    a=p.parse_args()
    if not __debug__:
        p.error('dataset verification requires normal Python assertion checks')
    os.environ.update(PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                      BLIS_NUM_THREADS='1')
    if a.mode=='rebuild':
        rebuild(a.temp_root,a.workers)
    elif a.mode=='branches':
        branch_schedule(a.workers)
    elif a.mode=='owned':
        for case in OWNED_CASES:
            result=collect_owned(*case)
            if not result['reachable']:
                raise ValueError(f'pre-registered purchase context did not occur: {result}')
    elif a.mode=='pairs':
        for split in t.SPLITS:
            make_pairs(split)
    else:
        freeze()


if __name__=='__main__':
    main()
