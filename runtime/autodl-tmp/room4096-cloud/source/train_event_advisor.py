"""Build offline observations and paired event-choice terminal returns for fixed V1 turns.

Run with Python 3.13 -B. All outputs live under the event-training TEMP directory.
The rows in auxiliary/ describe observed, rule-legal states and carry no terminal label.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / 'island-six-event-training-20261127'
DATA = WORK / 'dataset'
SPLITS = {'train': 61000, 'validation': 62000}
TARGETS = ('遠方閃耀的奔馳身影', '認真狀態', '強大的容器蘊藏著堅強的心')
V1 = 'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5'
HASHES = {}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def versions():
    paths = [Path(__file__), ROOT/'engine.py', ROOT/'events.py', ROOT/'models/island-six-v1.json',
             ROOT/'practice_room/content/user_island_cards.json']
    paths += sorted((ROOT/'practice_room/events/cards').glob('*.json'))
    paths += [ROOT/'practice_room/advisor'/n for n in
              ('event_features.py', 'event_runner.py', 'features.py', 'policy.py', 'runner.py')]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def initialize(expected):
    global HASHES
    if versions() != expected or expected['models/island-six-v1.json'] != V1:
        raise ValueError('event training source or turn model drift at startup')
    from practice_room.advisor import event_features, event_runner
    if versions() != expected:
        raise ValueError('event modules changed during import')
    HASHES = expected


def derived(seed, *parts):
    value = json.dumps(['island-event-data-v2', seed, *parts], ensure_ascii=True)
    return int.from_bytes(sha256(value.encode('ascii')).digest()[:8], 'big')


def write_json(path, data, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as out:
        for row in data if lines else [data]:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
    tmp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def branch_utility(state, effect):
    """Immediate visible warm-start heuristic, in arbitrary utility units."""
    if effect['unknown_fields'] or effect['condition'] or effect['specials']:
        return None
    hp_weight = 0.35 + 1.80 * (1 - state['hp'] / state['max_hp'])
    room = effect['stat_room']
    value = sum(delta * (0.9 + 0.35 / (1 + max(0, space) / 300))
                for delta, space in zip(effect['stat_delta'], room, strict=True))
    value += hp_weight * effect['hp_delta'] + 0.62 * effect['pt'] + 6 * effect['mood_delta']
    value += effect['max_hp_delta'] * state['remaining'] / 78
    value += (0.1 + 0.9 * max(0, state['remaining']) / 78) * sum(
        b['delta'] * (1 if b['current'] < 80 else 0.15) for b in effect['bonds'])
    for hint in effect['hints']:
        if hint['effective_owned'] or hint['current_level'] == hint['next_level']:
            continue
        before, after = hint['cost_before'], hint['cost_after']
        if before is None and hint['current_level'] == 0 and hint['price_status'] == 'known':
            # Previously absent shop entry: use the printed base as a reference,
            # not as a claim that the skill could already be bought.
            before = hint['base_cost']
        if before is None or after is None:
            return None
        value += 0.62 * max(0, before-after)
        # A newly offered, scoreable positive skill also adds a shop option.
        if hint['current_level'] == 0 and hint['score_increment'] is not None:
            value += 0.10 * max(0, min(150, hint['score_increment'] - 0.62 * after))
    return value


def teacher_scores(obs):
    """Abstain on unknown probabilities/effects and unsupported choice types."""
    scores = []
    for action in obs['actions']:
        if not action['selectable']:
            continue
        score = None
        if action['effect_known'] and action['kind'] in ('direct', 'random', 'conditional'):
            weighted = []
            for branch in action['branches']:
                p = branch['probability']
                if p is None:
                    break
                value = branch_utility(obs['state'], branch['effect'])
                if value is None:
                    break
                weighted.append((p, value))
            if len(weighted) == len(action['branches']) and math.isclose(sum(p for p,_ in weighted), 1):
                score = round(sum(p*v for p,v in weighted), 8)
        scores.append({'id':action['id'], 'score':score})
    return scores


def decision(obs):
    scores = teacher_scores(obs)
    if not scores:
        raise ValueError('multi-choice stop has no selectable event choice')
    vals = [s['score'] for s in scores]
    best = None
    if None not in vals and len(set(vals)) > 1 and vals.count(max(vals)) == 1:
        best = scores[vals.index(max(vals))]['id']
    return scores, best


def continuation(game):
    from practice_room.advisor.event_features import encode_event
    scores, best = decision(encode_event(game))
    return scores[0]['id'] if best is None else best


def buy_aux_skill(game, purchases):
    """Once per eligible interval, use an ordinary affordable quote on the live-in-memory game."""
    if game.pending_events or game.done or game.turn_in_progress or game.final_shop or game.planning:
        return
    if len(purchases) >= 4 or game.turn < 4 + 12*len(purchases):
        return
    from engine import skill_id
    wanted = {skill_id(s) for s in ('マイル直線○','中距離直線○','神速','真骨頂','悠久走破','会心の一歩',
                                    '下り坂巧者','伏兵○','序盤巧者','スリップストリーム','切り替え上手')}
    offers = [q for q in game.skill_shop() if not q['learned'] and q['prerequisite_met']
              and q['cost'] is not None and q['cost'] <= game.skill_pt]
    if not offers:
        return
    item = max(offers, key=lambda q:(q['name'] in wanted, q['hint'] > 0, -q['cost'], q['name']))
    before = game.skill_pt
    game.buy_skill(item['name'])
    purchases.append(dict(turn=game.turn, name=item['name'], cost=before-game.skill_pt))


def base_game(split, seed, auxiliary=False):
    from practice_room.advisor import event_runner as runner
    from practice_room.advisor.event_features import encode_event
    started = time.monotonic()
    rng = random.Random(derived(seed, 'behavior'))
    epsilon = (0.0, 0.12, 0.35, 0.60)[seed % 4]
    game = runner.new_game(seed)
    rows, purchases, counts = [], [], {}
    while runner.advance_to_event(game, counts=counts):
        obs = encode_event(game)
        scores, best = decision(obs)
        legal = [s['id'] for s in scores]
        if not set(legal) <= set(runner.event_indices(game)):
            raise ValueError('event option indices do not match the runner')
        if best is None or rng.random() < epsilon:
            action = rng.choice(legal)
        else:
            action = best
        row = dict(seed=seed, turn=game.turn, event_index=len(rows), obs=obs, teacher_action=best,
                   teacher_scores=scores, behavior_action=action)
        if auxiliary:
            row.update(kind='legal_purchase_history', purchases=list(purchases))
        else:
            row['branches'] = []
        rows.append(row)
        runner.apply_event(game, action)
        if auxiliary:
            buy_aux_skill(game, purchases)
    if not game.done or not rows:
        raise RuntimeError(f'incomplete event trajectory {seed}')
    part = WORK/'histories'/split if auxiliary else DATA/split
    path = part/f'{seed}.jsonl'
    if not auxiliary:
        total = game.score()
        for row in rows:
            row['terminal_score'] = total
    write_json(path, rows, lines=True)
    meta = dict(seed=seed, split=split, counts=counts, rows=len(rows), epsilon=epsilon,
                behavior_seed=derived(seed,'behavior'), cards=[[c['card_id'],c['level']] for c in game.cards],
                elapsed_seconds=time.monotonic()-started, source_hashes=HASHES,
                sha256=digest(path), purchases=purchases, branch_states=0, rollouts=0)
    write_json(part/'metadata'/f'{seed}.json', meta)
    return dict(split=split, seed=seed, mode='auxiliary history' if auxiliary else 'natural',
                rows=len(rows), purchases=len(purchases), elapsed=round(meta['elapsed_seconds'],2))


def refresh(split, seed, snapshot_at=None):
    """Replay recorded choices to project every original state on the frozen contract."""
    from practice_room.advisor import event_runner as runner
    from practice_room.advisor.event_features import encode_event
    start = time.monotonic()
    path = DATA/split/f'{seed}.jsonl'
    meta_path = path.parent/'metadata'/f'{seed}.json'
    meta = json.loads(meta_path.read_bytes())
    if meta['source_hashes'] == HASHES:
        return None
    changed = {key for key,value in HASHES.items() if meta['source_hashes'].get(key) != value}
    if changed - {'train_event_advisor.py','practice_room/advisor/event_features.py'}:
        raise ValueError(f'cannot reuse changed simulation {changed}')
    if meta['rollouts'] or meta['sha256'] != digest(path):
        raise ValueError('cannot refresh a changed or branched source')
    rows = read_rows(path)
    game = runner.new_game(seed)
    snapshot = None
    changed_teachers = 0
    for i,row in enumerate(rows):
        if not runner.advance_to_event(game) or game.turn != row['turn']:
            raise ValueError('recorded turn diverged')
        obs = encode_event(game)
        old = row['obs']
        if obs['event']['id']!=old['event']['id'] or [(a['id'],a['label']) for a in obs['actions']]!=[
                (a['id'],a['label']) for a in old['actions']]:
            raise ValueError('visible event identity or option order diverged')
        scores, best = decision(obs)
        if row['behavior_action'] not in [s['id'] for s in scores]:
            raise ValueError('recorded decision no longer selectable')
        changed_teachers += row['teacher_scores'] != scores
        row.update(obs=obs, teacher_scores=scores, teacher_action=best)
        if i == snapshot_at:
            snapshot = runner.fork_game(game)
        runner.apply_event(game,row['behavior_action'])
    if runner.advance_to_event(game) or not game.done or any(r['terminal_score']!=game.score() for r in rows):
        raise ValueError('recorded terminal return diverged')
    meta.update(behavior_source_hashes=meta['source_hashes'], original_shard_sha256=meta['sha256'],
                source_hashes=HASHES, replay_changed_teacher_scores=changed_teachers)
    write_json(path,rows,lines=True)
    meta['elapsed_seconds'] += time.monotonic()-start
    meta['sha256'] = digest(path)
    write_json(meta_path, meta)
    return snapshot


def refresh_only(split, seed):
    refresh(split, seed)
    return dict(split=split,seed=seed,mode='verified replay')


def label_state(split, seed, index, repeats):
    from practice_room.advisor import event_runner as runner
    from practice_room.advisor.event_features import encode_event
    game = refresh(split,seed,snapshot_at=index)
    start = time.monotonic()
    path = DATA/split/f'{seed}.jsonl'
    meta_path = path.parent/'metadata'/f'{seed}.json'
    meta = json.loads(meta_path.read_bytes())
    rows = read_rows(path)
    if digest(path) != meta['sha256']:
        raise ValueError('source game shard hash mismatch')
    if rows[index]['branches']:
        raise ValueError('attempt to relabel an existing branch')
    if game is None:
        game = runner.new_game(seed)
        for i,row in enumerate(rows[:index+1]):
            if not runner.advance_to_event(game) or game.turn != row['turn'] or encode_event(game)!=row['obs']:
                raise ValueError(f'replay mismatch at seed {seed} event {i}')
            if i < index:
                runner.apply_event(game, row['behavior_action'])
    row = rows[index]
    futures = [derived(seed,'future',index,i) for i in range(repeats)]
    for action in row['obs']['actions']:
        if not action['selectable']:
            continue
        returns = []
        for future in futures:
            branch = runner.fork_game(game, future)
            if encode_event(branch)!=row['obs']:
                raise ValueError('changing future RNG changed the visible event')
            runner.apply_event(branch, action['id'])
            value = runner.play_events(branch, continuation)
            if not branch.done or value != branch.score():
                raise ValueError('event branch did not terminate')
            returns.append(value)
        row['branches'].append(dict(id=action['id'], returns=returns))
    row['future_seeds'] = futures
    write_json(path, rows, lines=True)
    rollouts = len(futures)*len(row['branches'])
    meta['rollouts'] += rollouts
    meta['branch_states'] += 1
    meta['sha256'] = digest(path)
    meta['elapsed_seconds'] += time.monotonic()-start
    write_json(meta_path, meta)
    return dict(split=split, seed=seed, turn=row['turn'], event=row['obs']['event']['id'],
                rollouts=rollouts, elapsed=round(time.monotonic()-start,2))


def plan_branches(split, seeds, limit):
    """Use only visible state and event identity to diversify source roots and stages."""
    used, phases, jobs = Counter(), Counter(), []
    pending = {}
    for seed in seeds:
        rows = read_rows(DATA/split/f'{seed}.jsonl')
        if any(r['branches'] for r in rows):
            continue
        pending[seed] = [r for r in rows if sum(a['selectable'] for a in r['obs']['actions'])>=2]
    while len(jobs) < limit and pending:
        options = []
        for seed,rows in pending.items():
            for r in rows:
                e = r['obs']['event']
                phase = min(2, max(0,(r['turn']-1)//26))
                priority = (e['title'] in TARGETS and used[e['id']] < 2, -phases[phase],
                            -used[e['id']], e['title'] in TARGETS, r['teacher_action'] is not None,
                            -len(r['obs']['actions']), derived(seed,'plan',r['event_index']))
                options.append((priority,seed,r['event_index'],phase,e['id']))
        if not options:
            break
        _,seed,index,phase,identity=max(options)
        jobs.append((split,seed,index))
        phases[phase]+=1
        used[identity]+=1
        del pending[seed]
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('base','branches','aux','refresh'))
    parser.add_argument('--train-start',type=int,default=61000)
    parser.add_argument('--train-count',type=int,default=48)
    parser.add_argument('--validation-start',type=int,default=62000)
    parser.add_argument('--validation-count',type=int,default=10)
    parser.add_argument('--train-branches',type=int,default=32)
    parser.add_argument('--validation-branches',type=int,default=8)
    parser.add_argument('--repeats',type=int,choices=range(1,9),default=2)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=6)
    args=parser.parse_args()
    jobs=[]
    for split,lower in SPLITS.items():
        start=getattr(args,split+'_start')
        count=getattr(args,split+'_count')
        if count<0 or start<lower or start+count>lower+1000:
            parser.error(f'out-of-range {split} roots')
        seeds=range(start,start+count)
        if args.mode=='branches':
            for s,seed,i in plan_branches(split,seeds,getattr(args,split+'_branches')):
                jobs.append((label_state,(s,seed,i,args.repeats)))
        elif args.mode=='refresh':
            jobs.extend((refresh_only,(split,seed)) for seed in seeds)
        else:
            part=WORK/'histories'/split if args.mode=='aux' else DATA/split
            for seed in seeds:
                if (part/f'{seed}.jsonl').exists():
                    raise FileExistsError(part/f'{seed}.jsonl')
                jobs.append((base_game,(split,seed,args.mode=='aux')))
    # Interleave the splits so a pilot can be fit before a large batch finishes.
    jobs.sort(key=lambda job: (job[1][1]-SPLITS[job[1][0]],job[1][0]))
    os.environ.update(dict.fromkeys(('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                                     'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'),'1'))
    os.environ.update(PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(versions(),)) as pool:
        futures=[pool.submit(fn,*a) for fn,a in jobs]
        for f in as_completed(futures):
            print(json.dumps(f.result(),ensure_ascii=True),flush=True)


if __name__=='__main__':
    main()
