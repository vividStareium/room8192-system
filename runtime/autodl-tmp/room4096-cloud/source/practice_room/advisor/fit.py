"""Fit the isolated six-card offline advisor with NumPy (Python 3.13).

Run: py -3.13 -B -m practice_room.advisor.fit
The only inference artifact is models/island-six-v1.json.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from . import policy

PROJECT = Path(__file__).resolve().parents[2]
DATA = Path(tempfile.gettempdir()) / 'island-six-training-20261127' / 'dataset'
OUTPUT = PROJECT / 'models' / 'island-six-v1.json'
SEED = 20261127
EPOCHS = 48
BATCH = 64
TAU = np.array(policy.QUANTILES)


def simulator_hashes():
    paths = ['engine.py', 'practice_room/content/user_island_cards.json',
             'practice_room/advisor/features.py', 'practice_room/advisor/rules.py',
             'practice_room/advisor/runner.py']
    return {name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() for name in paths}


def load_split(folder, expected):
    records, shards = [], {}
    sources = simulator_hashes()
    lower = {'train': 10000, 'validation': 20000}[folder.name]
    for path in sorted(folder.glob('*.jsonl')):
        seed = int(path.stem)
        if not lower <= seed < lower + 10000 or str(seed) != path.stem:
            raise ValueError(f'episode outside reserved source split: {path}')
        meta = json.loads((folder / 'metadata' / f'{seed}.json').read_text(encoding='utf8'))
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if (meta['seed'] != seed or meta['split'] != folder.name or
                meta['feature_version'] != expected['feature_version'] or
                sorted(meta['deck']) != expected['deck'] or meta['shard_sha256'] != digest):
            raise ValueError(f'shard provenance mismatch: {path}')
        if any(meta['source_hashes'].get(k) != v for k, v in sources.items()):
            raise ValueError(f'simulator/features changed since sampling: {path}')
        turns = set()
        for line in raw.splitlines():
            row = json.loads(line)
            policy.validate_obs(row['obs'], expected['dimensions'])
            ids = {a['id'] for a in row['obs']['actions']}
            if (row['seed'] != seed or row['turn'] in turns or row['teacher_action'] not in ids
                    or row['behavior_action'] not in ids or not np.isfinite(row['terminal_score'])
                    or row['terminal_score'] != meta['terminal_score']):
                raise ValueError(f'invalid turn/label: {path}')
            branches = row['branches']
            if branches and ({b['id'] for b in branches} != ids or len(branches) != len(ids)):
                raise ValueError(f'incomplete paired branch set: {path}')
            if branches:
                futures = row['future_seeds']
                if (type(futures) is not list or len(futures) != meta['repeats'] or
                        any(type(s) is not int for s in futures) or len(futures) != len(set(futures)) or
                        any(len(b['returns']) != len(futures) for b in branches)):
                    raise ValueError(f'unpaired branch futures: {path}')
            if any(not b['returns'] or not np.isfinite(b['returns']).all() for b in branches):
                raise ValueError(f'invalid branch return: {path}')
            turns.add(row['turn'])
            records.append(row)
        if not turns or len(turns) != meta['steps']:
            raise ValueError(f'incomplete source episode: {path}')
        shards[seed] = digest
    if not records:
        raise ValueError(f'empty dataset split: {folder}')
    return records, shards


def arrays(records, dims):
    n = len(records)
    glob = np.array([r['obs']['global'] for r in records])
    cards = np.array([r['obs']['cards'] for r in records])
    actions = np.zeros((n, 11, dims[2]))
    members = np.zeros((n, 11, 6))
    legal = np.zeros((n, 11), dtype=bool)
    teacher = np.array([r['teacher_action'] for r in records])
    for i, record in enumerate(records):
        for a in record['obs']['actions']:
            j = a['id']
            legal[i, j] = True
            actions[i, j] = a['features']
            if a['members']:
                members[i, j, a['members']] = 1 / len(a['members'])
    return glob, cards, actions, members, legal, teacher


def initialize(dims, rng):
    w = {}
    for key, shape in policy.shapes(dims).items():
        if len(shape) == 2 or key == 'behavior':
            w[key] = rng.normal(0, 1 / np.sqrt(shape[-1]), size=shape)
        else:
            w[key] = np.zeros(shape)
    return w


def softmax(x):
    masses = np.exp(x - x.max(axis=-1, keepdims=True))
    return masses / masses.sum(axis=-1, keepdims=True)


def forward(w, batch):
    g, c, a, m, legal, _ = batch
    k = np.tanh(c @ w['card'].T + w['card_bias'])
    q = np.tanh(a @ w['query'].T + w['query_bias'])
    att = softmax((q @ k.swapaxes(1, 2)) / np.sqrt(policy.CARD_WIDTH))
    pooled, context = m @ k, att @ k
    state = np.tanh((g @ w['global_state'].T)[:, None, :] + w['state_bias'] +
                    a @ w['action_state'].T + pooled @ w['member_state'].T +
                    context @ w['attended_state'].T)
    logit = np.where(legal, state @ w['behavior'], -np.inf)
    return logit, (k, q, att, pooled, context, state)


def outer_sum(out, inp):
    return out.reshape(-1, out.shape[-1]).T @ inp.reshape(-1, inp.shape[-1])


def behavior_grad(w, batch):
    g, c, a, members, _, teacher = batch
    logit, cache = forward(w, batch)
    k, q, att, pooled, context, state = cache
    ds = softmax(logit)
    ds[np.arange(len(ds)), teacher] -= 1
    ds /= len(ds)
    dh = (ds[..., None] * w['behavior']) * (1 - state ** 2)
    grad = dict(behavior=(ds[..., None] * state).sum(axis=(0, 1)),
                state_bias=dh.sum(axis=(0, 1)), global_state=dh.sum(axis=1).T @ g,
                action_state=outer_sum(dh, a), member_state=outer_sum(dh, pooled),
                attended_state=outer_sum(dh, context))
    dp, dv = dh @ w['member_state'], dh @ w['attended_state']
    da = dv @ k.swapaxes(1, 2)
    de = att * (da - (da * att).sum(axis=-1, keepdims=True)) / np.sqrt(policy.CARD_WIDTH)
    dq = (de @ k) * (1 - q ** 2)
    dk = (members.swapaxes(1, 2) @ dp + att.swapaxes(1, 2) @ dv +
          de.swapaxes(1, 2) @ q) * (1 - k ** 2)
    grad.update(card=outer_sum(dk, c), card_bias=dk.sum(axis=(0, 1)),
                query=outer_sum(dq, a), query_bias=dq.sum(axis=(0, 1)))
    return grad


class Adam:
    def __init__(self):
        self.m, self.v = {}, {}
        self.step = 0

    def update(self, w, grad, lr):
        self.step += 1
        for key, value in grad.items():
            m = self.m[key] = .9 * self.m.get(key, 0) + .1 * value
            v = self.v[key] = .999 * self.v.get(key, 0) + .001 * value * value
            w[key] -= lr * (m / (1 - .9 ** self.step)) / (np.sqrt(v / (1 - .999 ** self.step)) + 1e-8)


def slice_batch(batch, index):
    return tuple(v[index] for v in batch)


def train_behavior(w, batch, rng):
    choices = np.flatnonzero(batch[4].sum(axis=1) > 1)
    if not len(choices):
        raise ValueError('no turn with a genuine choice')
    adam = Adam()
    for epoch in range(EPOCHS):
        order = rng.permutation(choices)
        for start in range(0, len(order), BATCH):
            grad = behavior_grad(w, slice_batch(batch, order[start:start + BATCH]))
            for key in ('global_state', 'action_state', 'member_state', 'attended_state',
                        'card', 'query', 'behavior'):
                grad[key] += 1e-5 * w[key]
            adam.update(w, grad, .004 if epoch < 36 else .0015)


def hidden(w, batch):
    return np.concatenate([forward(w, slice_batch(batch, slice(i, i + BATCH)))[1][-1]
                           for i in range(0, len(batch[0]), BATCH)])


def fit_advantage(w, state, records):
    # Each decision contributes equal mass. Center within this decision so that
    # between-episode score levels cannot masquerade as action advantages.
    x, y, mass = [], [], []
    for i, row in enumerate(records):
        b = row['branches']
        if len(b) < 2:
            continue
        h = state[i, [r['id'] for r in b]]
        t = np.array([np.mean(r['returns']) for r in b])
        x.extend(h - h.mean(axis=0))
        y.extend(t - t.mean())
        mass.extend([1 / len(b)] * len(b))
    if not x:
        raise ValueError('missing paired terminal supervision')
    x, y, mass = np.array(x), np.array(y), np.array(mass)
    mass /= mass.sum()
    scale = max(1., np.sqrt(mass @ (y ** 2)))
    lhs = x.T @ (mass[:, None] * x) + .08 * np.eye(x.shape[1])
    w['advantage'] = np.linalg.solve(lhs, x.T @ (mass * y / scale))
    return float(scale)


def outcomes(records):
    # The behavior continuation labels exactly its executed action. A branch
    # labels only its deliberately rolled action, once per observed future.
    for i, row in enumerate(records):
        yield i, row['behavior_action'], row['terminal_score'], False
        for b in row['branches']:
            for value in b['returns']:
                yield i, b['id'], value, True


def outcome_arrays(state, records):
    rows, ids, score, branched = zip(*outcomes(records))
    return state[list(rows), list(ids)], np.array(score), np.array(branched)


def train_quantiles(w, state, records, rng):
    x, y, _ = outcome_arrays(state, records)
    offset, scale = np.median(y), max(1., np.std(y))
    w['return_location'][:] = offset
    w['return_scale'][:] = scale
    target = (y - offset) / scale
    w['quantile'][:] = 0
    w['quantile_bias'][:] = np.quantile(target, TAU)
    adam = Adam()
    for _ in range(60):
        order = rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            ids = order[start:start + BATCH]
            pred = x[ids] @ w['quantile'].T + w['quantile_bias']
            # Exact subgradient of pinball loss, averaged over observations and taus.
            derivative = ((pred > target[ids, None]).astype(float) - TAU) / pred.size
            grad = dict(quantile=derivative.T @ x[ids] + 1e-4 * w['quantile'],
                        quantile_bias=derivative.sum(axis=0))
            adam.update(w, grad, .002)


def metrics(w, state, records, legal, teacher):
    scores = np.where(legal, state @ (w['behavior'] + w['advantage']), -np.inf)
    choice = legal.sum(axis=1) > 1
    chosen = scores.argmax(axis=1)
    branch_regrets = []
    for i, row in enumerate(records):
        if row['branches']:
            by_action = {b['id']: np.mean(b['returns']) for b in row['branches']}
            branch_regrets.append(max(by_action.values()) - by_action[chosen[i]])
    x, y, branch = outcome_arrays(state, records)
    pred = np.sort(x @ w['quantile'].T + w['quantile_bias'], axis=1)
    pred = w['return_location'][0] + w['return_scale'][0] * pred
    seeds = np.array([records[i]['seed'] for i, *_ in outcomes(records)])
    calibration = {}
    for name, subset in [('behavior', ~branch), ('branch', branch)]:
        if subset.any():
            err = y[subset, None] - pred[subset]
            covered = (err[:, 0] >= 0) & (err[:, -1] <= 0)
            group = seeds[subset]
            by_seed = [covered[group == seed].mean() for seed in np.unique(group)]
            calibration[name] = dict(count=int(subset.sum()), episodes=len(by_seed),
                                     interval_coverage_episode_mean=float(np.mean(by_seed)),
                                     interval_mean_width=float((pred[subset, -1] - pred[subset, 0]).mean()),
                                     q50_mean_absolute_error=float(np.abs(err[:, 2]).mean()),
                                     coverage_by_quantile=(err <= 0).mean(axis=0).tolist(),
                                     pinball_by_quantile=np.maximum(TAU * err, (TAU - 1) * err).mean(axis=0).tolist(),
                                     interval_10_90=float(covered.mean()))
    behavior_ids = [r['behavior_action'] for r in records]
    branch_ids = [action for _, action, _, branched in outcomes(records) if branched]
    return dict(choice_turns=int(choice.sum()), branch_states=len(branch_regrets),
                teacher_counts_by_action=np.bincount(teacher, minlength=11).tolist(),
                executed_counts_by_action=np.bincount(behavior_ids, minlength=11).tolist(),
                branch_returns_by_action=np.bincount(branch_ids, minlength=11).tolist(),
                top1_teacher_choice=float((chosen[choice] == teacher[choice]).mean()) if choice.any() else None,
                mean_paired_regret=float(np.mean(branch_regrets)) if branch_regrets else None,
                terminal_calibration=calibration)


def main():
    expected = policy.contract()
    train, training_shards = load_split(DATA / 'train', expected)
    val, validation_shards = load_split(DATA / 'validation', expected)
    if training_shards.keys() & validation_shards.keys():
        raise ValueError('source episodes overlap')
    rng = np.random.default_rng(SEED)
    dims = expected['dimensions']
    tr = arrays(train, dims)
    w = initialize(dims, rng)
    train_behavior(w, tr, rng)
    st = hidden(w, tr)
    advantage_scale = fit_advantage(w, st, train)
    train_quantiles(w, st, train, rng)
    report = dict(simulator_sources=simulator_hashes(), seed=SEED,
                  model_parameter_count=sum(v.size for v in w.values()),
                  behavior_training='cross entropy on non-forced legal actions, rule labels',
                  inference_prior='none; legal candidate mask and exact six-card domain',
                  quantile_levels=list(policy.QUANTILES), behavior_epochs=EPOCHS, quantile_epochs=60, batch=BATCH,
                  source_episodes=dict(train=training_shards, validation=validation_shards),
                  score_formula='behavior_logit + ridge_standardized_centered_branch_return',
                  advantage_scale=advantage_scale, advantage_ridge=.08,
                  quantile_target='executed trajectory action and each observed rule-rollout action',
                  quantile_loss='pinball; sorted quantile predictions at inference',
                  validation_use='report only; fixed hyperparameters and epochs',
                  train=metrics(w, st, train, *tr[-2:]))
    va = arrays(val, dims)
    report['validation'] = metrics(w, hidden(w, va), val, *va[-2:])
    payload = dict(contract=expected, weights={k: v.tolist() for k, v in w.items()}, training=report)
    if not all(np.isfinite(v).all() for v in w.values()):
        raise ArithmeticError('nonfinite learned parameters')
    OUTPUT.parent.mkdir(exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False, mode='w', encoding='utf8') as f:
            tmp = Path(f.name)
            json.dump(payload, f, allow_nan=False, separators=(',', ':'))
        deployed = policy.load_model(tmp)
        for row in val[:5]:
            predicted = policy.predict(deployed, row['obs'])
            if not predicted:
                raise ValueError('deployment smoke test failed')
        os.replace(tmp, OUTPUT)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
