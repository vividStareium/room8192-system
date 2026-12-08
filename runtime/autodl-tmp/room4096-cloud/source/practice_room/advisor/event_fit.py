"""Fit the six-card event advisor from frozen source games in TEMP.

py -3.13 -B -m practice_room.advisor.event_fit
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np
from scipy.sparse import csr_matrix

from . import event_policy as net
from .fit import Adam

ROOT = Path(tempfile.gettempdir()) / 'island-six-event-training-20261127' / 'dataset'
OUTPUT = net.PROJECT / 'models/island-six-events-v2.json'
SEED = 20261128
EPOCHS = 55


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_key(obs):
    return digest(json.dumps(obs, sort_keys=True, separators=(',', ':')).encode())


def read_split(name, contract, frozen):
    lower = {'train': 61000, 'validation': 62000}[name]
    folder = ROOT / name
    records, manifest = [], {}
    for path in sorted(folder.glob('*.jsonl')):
        raw = path.read_bytes()
        seed = int(path.stem)
        meta = json.loads((folder / 'metadata' / f'{seed}.json').read_bytes())
        if frozen['shard_sha256'].get(str(seed)) != digest(raw):
            raise ValueError(f'shard differs from frozen manifest: {path}')
        if (not lower <= seed < lower + 1000 or str(seed) != path.stem or seed != meta['seed']
                or name != meta['split'] or digest(raw) != meta['sha256']
                or sorted(meta['cards']) != contract['deck']):
            raise ValueError(f'event shard identity mismatch: {path}')
        sources = meta['source_hashes']
        if (sources['practice_room/advisor/event_features.py'] != contract['event_schema_sha256']
                or sources['models/island-six-v1.json'] != net.V1):
            raise ValueError(f'incompatible feature or turn contract: {path}')
        for p, sha in sources.items():
            # The data producer may add reporting after collection. Only its
            # sampler digest is descriptive; all simulation sources must match.
            if p != 'train_event_advisor.py' and digest((net.PROJECT / p).read_bytes()) != sha:
                raise ValueError(f'simulation source changed: {p}')
        indices = set()
        for line in raw.splitlines():
            r = json.loads(line)
            i = r['event_index']
            if r['seed'] != seed or type(i) is not int or i in indices or not np.isfinite(r['terminal_score']):
                raise ValueError(f'invalid event source index: {path}')
            indices.add(i)
            records.append(r)
        if len(indices) != meta['rows']:
            raise ValueError(f'incomplete source game: {path}')
        manifest[seed] = meta['sha256']
    if not records or set(manifest) != set(map(int, frozen['shard_sha256'])):
        raise ValueError('missing frozen source games')
    pairs_path = ROOT / 'auxiliary' / name / 'pairs.jsonl'
    pairs = []
    if frozen.get('auxiliary_sha256'):
        pair_data = pairs_path.read_bytes()
        if digest(pair_data) != frozen['auxiliary_sha256']:
            raise ValueError('auxiliary contrasts differ from frozen manifest')
        pairs = [json.loads(line) for line in pair_data.splitlines()]
        for p in pairs:
            for end in (p['left'], p['right']):
                if (end['seed'] not in manifest or end.get('branches')
                        or 'terminal_score' in end or end['obs']['event']['id'] != p['event_id']):
                    raise ValueError('invalid auxiliary contrast or source split')
    return records, manifest, pairs


def dedup_aux(natural, pairs):
    seen = {json_key(r['obs']) for r in natural}
    result = []
    for p in pairs:
        for r in (p['left'], p['right']):
            key = json_key(r['obs'])
            if key not in seen:
                result.append(r)
                seen.add(key)
    return result


def sparse_bags(rows):
    data, cols, pointers = [], [], [0]
    for row in rows:
        for k, val in row.items():
            cols.append(k)
            data.append(val)
        pointers.append(len(data))
    return csr_matrix((data, cols, pointers), shape=(len(rows), net.bucket_count()))


class Dataset:
    def __init__(self, natural, aux=()):
        self.records = [*natural, *aux]
        self.natural_count = len(natural)
        packed, self.groups, self.pairs = [], [], []
        for n, record in enumerate(self.records):
            rows = net.encode_rows(record['obs'])
            ids = {r[0]: len(packed) + i for i, r in enumerate(rows)}
            legal = set(ids)
            scores = {x['id']: x['score'] for x in record['teacher_scores']}
            if not legal or set(scores) != legal or len(scores) != len(record['teacher_scores']):
                raise ValueError('teacher and feature candidate sets differ')
            for val in scores.values():
                if val is not None:
                    net.number(val)
            if n < len(natural):
                if record['behavior_action'] not in legal:
                    raise ValueError('illegal observed event action')
                branches = record['branches']
                if branches:
                    futures = record['future_seeds']
                    if (not futures or len(set(futures)) != len(futures)
                            or {b['id'] for b in branches} != legal or len(branches) != len(legal)
                            or any(len(b['returns']) != len(futures) or not np.isfinite(b['returns']).all()
                                   for b in branches)):
                        raise ValueError('invalid paired terminal returns')
            known = [(k, v) for k, v in scores.items() if v is not None]
            pairs = [(ids[a], ids[b], av - bv) for (a, av), (b, bv) in itertools.combinations(known, 2)
                     if abs(av - bv) > 1e-8]
            # Each event contributes one unit; auxiliary contrasts get quarter weight.
            for a, b, gap in pairs:
                self.pairs.append((a, b, gap, (1. if n < len(natural) else .25) / len(pairs)))
            self.groups.append(ids)
            packed.extend(rows)
        self.dense = np.array([r[1] for r in packed], dtype=float)
        if self.dense.shape != (len(packed), net.DENSE) or not np.isfinite(self.dense).all():
            raise ValueError('event feature dimensions or values')
        self.bags = [sparse_bags([row[k] for row in packed]) for k in (2, 3, 4)]
        self.events = np.eye(net.EVENT_BUCKETS)[[r[5] for r in packed]]


def init(rng):
    w = {k: np.zeros(shape) for k, shape in net.shapes().items()}
    for k in ('embedding', 'teacher', 'transform'):
        w[k] = rng.normal(0., 1 / np.sqrt(w[k].shape[-1]), size=w[k].shape)
    return w


def forward(w, dense, bags, events):
    owned, hinted, candidates = [x @ w['embedding'] for x in bags]
    x = np.column_stack((dense, owned, hinted, candidates, owned * candidates, hinted * candidates, events))
    hidden = np.tanh(x @ w['transform'].T + w['bias'])
    actions = dense[:, len(net.GLOBAL_FIELDS):]
    logits = hidden @ w['teacher'] + actions @ w['skip']
    return logits, (x, hidden, actions, owned, hinted, candidates)


def gradients(w, cache, bags, dlogit):
    x, h, act, own, hint, candidate = cache
    dh = dlogit[:, None] * w['teacher'] * (1 - h**2)
    dx = dh @ w['transform']
    do, di, dc, doc, dic = np.split(dx[:, net.DENSE:net.DENSE + 5 * net.EMBED], 5, axis=1)
    d_emb = (bags[0].T @ (do + doc * candidate) + bags[1].T @ (di + dic * candidate)
             + bags[2].T @ (dc + doc * own + dic * hint))
    return dict(teacher=dlogit @ h, skip=dlogit @ act, bias=dh.sum(axis=0), transform=dh.T @ x,
                embedding=d_emb)


def fit_teacher(w, dataset, rng):
    if not dataset.pairs:
        raise ValueError('no comparable warm-start supervision')
    a, b, gaps, weights = np.asarray(dataset.pairs).T
    a, b = a.astype(int), b.astype(int)
    scale = max(1., np.median(np.abs(gaps)))
    target = np.clip(gaps / scale, -5, 5)
    opt = Adam()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(a))
        for start in range(0, len(order), 96):
            ix = order[start:start + 96]
            rows, reverse = np.unique(np.r_[a[ix], b[ix]], return_inverse=True)
            left, right = np.split(reverse, 2)
            bags = [bag[rows] for bag in dataset.bags]
            logits, cache = forward(w, dataset.dense[rows], bags, dataset.events[rows])
            # Huber loss on oriented, continuous utility differences.
            residual = logits[left] - logits[right] - target[ix]
            d = np.clip(residual, -1, 1) * weights[ix] / weights[ix].sum()
            dl = np.bincount(left, weights=d, minlength=len(rows)) - np.bincount(right, weights=d, minlength=len(rows))
            grad = gradients(w, cache, bags, dl)
            for k in ('teacher', 'skip', 'transform', 'embedding'):
                grad[k] += 1e-4 * w[k]
            opt.update(w, grad, .004 if epoch < 40 else .001)
    return float(scale)


def basis(w, dataset):
    logit, (_, hidden, act, *_) = forward(w, dataset.dense, dataset.bags, dataset.events)
    return logit, np.column_stack((hidden, act))


def fit_terminal(w, ds, h):
    x, y, wt = [], [], []
    for r, ids in zip(ds.records[:ds.natural_count], ds.groups):
        branches = r['branches']
        if len(branches) < 2:
            continue
        rows = h[[ids[b['id']] for b in branches]]
        returns = np.array([np.mean(b['returns']) for b in branches])
        x.extend(rows - rows.mean(axis=0))
        y.extend(returns - returns.mean())
        wt.extend([1 / len(rows)] * len(rows))
    if not wt:
        raise ValueError('no paired true terminal supervision')
    x, y, wt = map(np.array, (x, y, wt))
    wt /= wt.sum()
    scale = max(1., np.sqrt(wt @ (y**2)))
    w['terminal'] = np.linalg.solve(x.T @ (wt[:, None] * x) + .25 * np.eye(h.shape[1]),
                                    x.T @ (wt * y / scale))
    return float(scale)


def metrics(ds, scores):
    match, first_match, random_match, unknown, first_pick, pair_scores = [], [], [], 0, 0, []
    improvements, random_gains, regrets = [], [], []
    for r, ids in zip(ds.records[:ds.natural_count], ds.groups):
        chosen = min(ids, key=lambda i: (-scores[ids[i]], i))
        first = min(ids)
        first_pick += chosen == first
        teacher = {x['id']: x['score'] for x in r['teacher_scores']}
        if all(v is not None for v in teacher.values()) and max(teacher.values()) > min(teacher.values()):
            best = {k for k,v in teacher.items() if v == max(teacher.values())}
            match.append(chosen in best)
            first_match.append(first in best)
            random_match.append(len(best) / len(teacher))
        else:
            unknown += 1
        for i, j in itertools.combinations(ids, 2):
            if teacher[i] is None or teacher[j] is None or teacher[i] == teacher[j]:
                continue
            diff = scores[ids[i]] - scores[ids[j]]
            pair_scores.append(.5 if diff == 0 else float(diff * (teacher[i] - teacher[j]) > 0))
        if r.get('branches'):
            ret = {b['id']: np.mean(b['returns']) for b in r['branches']}
            improvements.append(ret[chosen] - ret[first])
            random_gains.append(ret[chosen] - np.mean(list(ret.values())))
            regrets.append(max(ret.values()) - ret[chosen])
    def mean(items):
        return float(np.mean(items)) if items else None
    return dict(states=ds.natural_count, first_pick=first_pick / ds.natural_count,
                comparable_states=len(match), teacher_abstained_or_tied=unknown,
                teacher_agreement=mean(match), first_agreement=mean(first_match), random_agreement=mean(random_match),
                comparable_pairs=len(pair_scores), pair_accuracy=mean(pair_scores), branch_states=len(improvements),
                terminal_delta_vs_first=mean(improvements), terminal_delta_vs_uniform=mean(random_gains),
                terminal_regret=mean(regrets))


def auxiliary_metrics(w, pairs):
    alignment, abs_change, by_axis = [], [], {}
    for p in pairs:
        ends = [p['left'], p['right']]
        ranks = [{x['id']: x['score'] for x in net.rank_event(w, end['obs'])} for end in ends]
        teacher = [{x['id']: x['score'] for x in end['teacher_scores']} for end in ends]
        for i, j in itertools.combinations(sorted(ranks[0].keys() & ranks[1].keys()), 2):
            if any(t[k] is None for t in teacher for k in (i, j)):
                continue
            wanted = (teacher[1][i] - teacher[1][j]) - (teacher[0][i] - teacher[0][j])
            change = (ranks[1][i] - ranks[1][j]) - (ranks[0][i] - ranks[0][j])
            if abs(wanted) <= 1e-8:
                continue
            align = float(wanted * change > 0)
            alignment.append(align)
            abs_change.append(abs(change))
            by_axis.setdefault(str(p['axis']), []).append(align)
    return dict(pairs=len(pairs), comparable_deltas=len(alignment),
                direction_agreement=float(np.mean(alignment)) if alignment else None,
                mean_absolute_gap_change=float(np.mean(abs_change)) if abs_change else None,
                direction_by_axis={k: [len(v), float(np.mean(v))] for k,v in by_axis.items()})


def main():
    spec = net.contract()
    manifest_bytes = (ROOT/'dataset-manifest.json').read_bytes()
    frozen = json.loads(manifest_bytes)
    if (frozen['turn_weights_sha256'] != net.V1 or frozen['event_contract'] != net.SCHEMA
            or frozen['schema'] != 'six-card-event-data-v2'):
        raise ValueError('incompatible frozen event dataset')
    splits = frozen.get('splits', frozen.get('split'))
    tr, train_files, tr_pairs = read_split('train', spec, splits['train'])
    va, valid_files, va_pairs = read_split('validation', spec, splits['validation'])
    if train_files.keys() & valid_files.keys():
        raise ValueError('overlapping original event games')
    aux = dedup_aux(tr, tr_pairs)
    train, val = Dataset(tr, aux), Dataset(va)
    rng = np.random.default_rng(SEED)
    w = init(rng)
    utility_scale = fit_teacher(w, train, rng)
    logits, h = basis(w, train)
    terminal_scale = fit_terminal(w, train, h)
    v_logits, vh = basis(w, val)
    v_scores = v_logits + net.BRANCH_MIX * (vh @ w['terminal'])
    weights = {k: v.tolist() for k,v in w.items()}
    report = dict(dataset_manifest_sha256=digest(manifest_bytes), seed=SEED, epochs=EPOCHS,
                  parameters=sum(v.size for v in w.values()), deployment_rule_fallback=False, teacher='paired non-tied known visible utility, Huber loss',
                  teacher_scale=utility_scale, terminal_scale=terminal_scale, terminal_ridge=.25,
                  score='teacher network + 0.35 x learned centered branch advantage',
                  train=metrics(train, logits + net.BRANCH_MIX * (h @ w['terminal'])),
                  validation=metrics(val, v_scores), validation_role='report only',
                  auxiliary_train_unique=len(aux), auxiliary_train_weight=.25,
                  auxiliary_validation=auxiliary_metrics(weights, va_pairs),
                  shards={'train':train_files, 'validation':valid_files})
    for mode in ('train', 'validation'):
        path = ROOT/'auxiliary'/mode/'pairs.jsonl'
        if path.exists():
            report[f'auxiliary_{mode}_sha256'] = digest(path.read_bytes())
    payload = dict(weights=weights, contract=spec, training=report)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, mode='w', encoding='utf8', delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(payload, stream, separators=(',', ':'), allow_nan=False)
        deployed = net.load_event_model(tmp)
        for i, r in enumerate(va):
            result = net.rank_event(deployed, r['obs'])
            expected = sorted(val.groups[i], key=lambda j: (-v_scores[val.groups[i][j]], j))
            actual = [q['id'] for q in result]
            if actual != expected:
                raise RuntimeError('deployment order mismatch')
            for row in result:
                if abs(row['score'] - v_scores[val.groups[i][row['id']]]) > 1e-8:
                    raise RuntimeError('deployment score mismatch')
        os.replace(tmp, OUTPUT)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(json.dumps({k:v for k,v in report.items() if k != 'shards'}))


if __name__ == '__main__':
    main()