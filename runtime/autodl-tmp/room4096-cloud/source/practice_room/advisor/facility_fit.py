"""Fit the offline six-card construction advisor from paired terminal returns.

Run with py -3.13 -B -m practice_room.advisor.facility_fit after the data freeze.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from . import facility_planner as fp
from .fit import Adam

DATA = Path(tempfile.gettempdir())/'uma-six-facility-v3'/'dataset'
OUTPUT = fp.ROOT/'models/island-six-facilities-v3.json'
SEED, EPOCHS, RIDGE = 20261129, 48, .12


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_split(name, manifest):
    lo = {'train':81000,'validation':82000}[name]
    rows, seen = [], set()
    hashes = manifest['shard_sha256']
    for seed_text, sha in sorted(hashes.items()):
        seed = int(seed_text)
        if not lo <= seed < lo+1000 or seed_text != str(seed):
            raise ValueError('unexpected source seed in frozen split')
        raw = (DATA/name/(seed_text+'.jsonl')).read_bytes()
        if digest(raw) != sha:
            raise ValueError(f'shard changed: {seed}')
        for line in raw.splitlines():
            row = json.loads(line)
            key = row['state_id']
            if (row['seed'] != seed or key in seen or row.get('split') != name
                    or row.get('feature_version') != fp.FEATURE_VERSION):
                raise ValueError(f'wrong or duplicate source planning state: {key}')
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError(f'empty frozen split: {name}')
    return rows


class Samples:
    def __init__(self, rows):
        self.rows = rows
        self.context = []
        self.features = []
        self.priors = []
        self.spans = []
        for row in rows:
            fp.policy._vector(row['context'],fp.CONTEXT_DIM)
            self.context.append(row['context'])
            start = len(self.features)
            candidates = row['candidates']
            if not 1 <= len(candidates) <= fp.LIMIT:
                raise ValueError('bad candidate pool size')
            ids, baseline = set(), 0
            futures = row.get('future_seeds', [])
            if len(futures) != len(set(futures)):
                raise ValueError('repeated paired future')
            labelled = []
            for c in candidates:
                fp.policy._vector(c['features'],fp.PLAN_DIM)
                expected = '/'.join(f"{s['type']}{int(s['branch'])}" for s in c['steps']) or 'finish'
                if c['id'] != expected or c['id'] in ids or c['finish'] is not True:
                    raise ValueError('invalid ordered candidate')
                ids.add(c['id'])
                if type(c['baseline']) is not bool or type(c['returns']) is not list:
                    raise ValueError('invalid baseline flag or return labels')
                baseline += c['baseline']
                if c['returns']:
                    if len(c['returns']) != len(futures) or not np.isfinite(c['returns']).all():
                        raise ValueError('unpaired terminal returns')
                    labelled.append(c)
                if not fp.policy._number(c['prior']):
                    raise ValueError('invalid proposal utility')
                self.features.append(c['features'])
                self.priors.append(c['prior'])
            if baseline > 1 or labelled and (len(labelled)<2 or not any(c['baseline'] for c in labelled)):
                raise ValueError('paired supervision lacks original reference/alternative')
            self.spans.append(slice(start,len(self.features)))
        self.context = np.array(self.context)
        self.features = np.array(self.features)
        self.priors = np.array(self.priors)
        self.groups = np.repeat(np.arange(len(rows)),[s.stop-s.start for s in self.spans])


def init(rng):
    w = {k:np.zeros(shape) for k,shape in fp.shapes().items()}
    for key in ('context','plan','policy'):
        shape = w[key].shape
        w[key] = rng.normal(0,1/np.sqrt(shape[-1]),size=shape)
    return w


def forward(w, g, a):
    h = np.tanh(g @ w['context'].T + a @ w['plan'].T + w['bias'])
    return h @ w['policy'] + a @ w['direct'], h


def train_proposal(w, ds, rng):
    """Distill relative search utilities, with each state receiving equal mass."""
    usable = [i for i,sp in enumerate(ds.spans) if sp.stop-sp.start>1]
    if not usable:
        raise ValueError('no construction choices')
    scale = max(.05,np.sqrt(np.mean([np.var(ds.priors[ds.spans[i]]) for i in usable])))
    optim = Adam()
    for epoch in range(EPOCHS):
        order = rng.permutation(usable)
        for start in range(0,len(order),16):
            group = order[start:start+16]
            spans = [ds.spans[i] for i in group]
            ids = np.concatenate([np.arange(s.start,s.stop) for s in spans])
            g,a = ds.context[ds.groups[ids]],ds.features[ids]
            y = ds.priors[ids] / scale
            logits, h = forward(w,g,a)
            dl = np.empty_like(logits)
            pos = 0
            for s in spans:
                size = s.stop-s.start
                part = slice(pos,pos+size)
                difference = logits[part] - y[part]
                grad = np.clip(difference-difference.mean(),-2.,2.)
                dl[part] = (grad-grad.mean()) / (len(group)*size)
                pos += size
            dh = dl[:,None]*w['policy']*(1-h**2)
            grads = dict(policy=dl@h,direct=dl@a,bias=dh.sum(axis=0),context=dh.T@g,plan=dh.T@a)
            for k in ('policy','direct','context','plan'):
                grads[k] += 1e-4*w[k]
            optim.update(w,grads,.006 if epoch<36 else .002)
    return float(scale)


def basis(w, ds):
    logits,h = forward(w,ds.context[ds.groups],ds.features)
    return logits,np.column_stack((h,ds.features))


def terminal_rows(row):
    return [(i,float(np.mean(c['returns']))) for i,c in enumerate(row['candidates']) if c['returns']]


def train_terminal(w, ds, basis_):
    x,y,weight = [],[],[]
    for row,sp in zip(ds.rows,ds.spans):
        selected = terminal_rows(row)
        if not selected:
            continue
        pos,ret = zip(*selected)
        block = basis_[sp][list(pos)]
        x.extend(block-block.mean(axis=0))
        y.extend(np.asarray(ret)-np.mean(ret))
        weight.extend([1/len(pos)]*len(pos))
    if not weight:
        raise ValueError('no full-episode paired branch supervision')
    x,y,weight = map(np.array,(x,y,weight))
    weight /= weight.sum()
    scale = max(1.,np.sqrt(weight@(y*y)))
    w['terminal'] = np.linalg.solve(x.T@(x*weight[:,None])+RIDGE*np.eye(x.shape[1]),
                                    x.T@(weight*y/scale))
    return float(scale)


def mean(values):
    return float(np.mean(values)) if values else None


def metrics(ds, scores):
    prior_match, chose_old, selected_mc, subset_mc, random_mc, pair_accuracy = [],[],[],[],[],[]
    branch_states = returns = 0
    phases = {}
    for row,sp in zip(ds.rows,ds.spans):
        group = row['candidates']
        ranks = sorted(range(len(group)),key=lambda i:(-scores[sp][i],group[i]['id']))
        top = ranks[0]
        if len(group)>1:
            prior_match.append(group[top]['prior'] >= max(c['prior'] for c in group)-1e-9)
            chose_old.append(group[top]['baseline'])
        paired = dict(terminal_rows(row))
        if not paired:
            continue
        branch_states += 1
        returns += sum(len(c['returns']) for c in group)
        ref = next(i for i in paired if group[i]['baseline'])
        best_measured = next(i for i in ranks if i in paired)
        delta = paired[best_measured]-paired[ref]
        subset_mc.append(delta)
        random_mc.append(paired[best_measured]-np.mean(list(paired.values())))
        phases.setdefault(row['phase'],[]).append(delta)
        if top in paired:
            selected_mc.append(paired[top]-paired[ref])
        for offset,i in enumerate(ranks):
            for j in ranks[offset+1:]:
                if i in paired and j in paired and paired[i]!=paired[j]:
                    pair_accuracy.append(.5 if scores[sp][i]==scores[sp][j] else float(paired[i]>paired[j]))
    return dict(source_games=len({r['seed'] for r in ds.rows}),states=len(ds.rows),
                candidates=len(scores),choice_states=len(chose_old),baseline_fraction=mean(chose_old),
                proposal_top_agreement=mean(prior_match),paired_states=branch_states,terminal_labels=returns,
                paired_order_agreement=mean(pair_accuracy),measured_pool_delta_vs_old=mean(subset_mc),
                measured_pool_delta_vs_uniform=mean(random_mc),unrestricted_choice_labelled=len(selected_mc),
                unrestricted_delta_when_labelled=mean(selected_mc),
                measured_delta_by_phase={k:[len(v),mean(v)] for k,v in phases.items()})


def main():
    path = DATA/'dataset-manifest.json'
    raw = path.read_bytes()
    manifest = json.loads(raw)
    spec = fp.contract()
    if (manifest['schema'] != 'six-card-facility-dataset/v3' or manifest['contract'] != spec
            or manifest['weights'] != spec['upstream'] or manifest['feature_version'] != fp.FEATURE_VERSION):
        raise ValueError('frozen facility contract mismatch')
    splits = manifest['split']
    canonical = {k:sorted(v['shard_sha256'].items()) for k,v in splits.items()}
    source_hash = digest(json.dumps(canonical,ensure_ascii=False,separators=(',',':')).encode())
    if source_hash != manifest['training_input_sha256']:
        raise ValueError('frozen input list mismatch')
    train = Samples(load_split('train',splits['train']))
    valid = Samples(load_split('validation',splits['validation']))
    if {r['seed'] for r in train.rows} & {r['seed'] for r in valid.rows}:
        raise ValueError('overlapping source games')
    rng = np.random.default_rng(SEED)
    w = init(rng)
    proposal_scale = train_proposal(w,train,rng)
    logits,design = basis(w,train)
    terminal_scale = train_terminal(w,train,design)
    v_logits,v_design = basis(w,valid)
    scores = v_logits + fp.TERMINAL_WEIGHT*(v_design@w['terminal'])
    report = dict(dataset_manifest_sha256=digest(raw),training_input_sha256=source_hash,seed=SEED, epochs=EPOCHS,
                  parameters=sum(p.size for p in w.values()),proposal_scale=proposal_scale,
                  terminal_scale=terminal_scale,terminal_ridge=RIDGE,terminal_weight=fp.TERMINAL_WEIGHT,
                  train=metrics(train,logits+fp.TERMINAL_WEIGHT*(design@w['terminal'])),
                  validation=metrics(valid,scores),validation_role='report only; no model selection',
                  supervision='proposal distillation then ridge on matched centered full-episode returns',
                  deployment='learned proposal and terminal heads; no rule fallback',
                  shards={k:splits[k]['shard_sha256'] for k in ('train','validation')})
    payload = dict(contract=spec,training=report,weights={k:v.tolist() for k,v in w.items()})
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent,mode='w',encoding='utf8',delete=False) as out:
            tmp = Path(out.name)
            json.dump(payload,out,separators=(',',':'),allow_nan=False)
        model = fp.load_facility_model(tmp)
        for row,sp in zip(valid.rows,valid.spans):
            ranked = fp.rank_plans(model,row['context'],row['candidates'])
            expected = sorted(zip(scores[sp],row['candidates']),key=lambda x:(-x[0],x[1]['id']))
            if any(a[1]['id']!=b[1]['id'] or abs(a[0]-b[0])>1e-8 for a,b in zip(ranked,expected,strict=True)):
                raise ValueError('deployment parity failed')
        os.replace(tmp,OUTPUT)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    print(json.dumps({k:v for k,v in report.items() if k!='shards'}))


if __name__ == '__main__':
    main()
