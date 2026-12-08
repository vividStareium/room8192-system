"""Train the joint Japan Cup policy in fresh offline Practice episodes (3.13 + NumPy)."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
import msvcrt
import multiprocessing
import os
from pathlib import Path
from random import Random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

from engine import Practice
from practice_room.advisor import jc_coach_runner as jr, jc_deck_policy, jc_deck_trial
from practice_room.content.user_island import USER_PRESET, user_deck_pool
from practice_room.japan_cup import timing
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
RELEASE = MODELS / 'island-jc-joint-v1.json'
REPORT = MODELS / 'island-jc-joint-training.json'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-joint-train-106000-v1'
HEAD = '2fd45eb654c07a17dded0ca97d5216b0c826d04a'
KINDS = ('deck', 'turn', 'event', 'facility', 'shop_mid', 'shop_final')
OPENINGS = ((106000, 106001, 106002, 106003), (106100, 106101, 106102, 106103),
            (106200, 106201, 106202, 106203), (106300, 106301, 106302, 106303))
REPLICATES = 4
HOLDOUT = tuple(range(106900, 106916))
EXPLORATION = (7., 5., 3., 0.)
LEARNING_RATE = 2.0
CLIP_NORM = 0.65
PROTECTED = {
    'practice_room/advisor/jc_coach_runner.py': '01e636d595a129ac27f445d1cfa853a4acd6f94dcd3b6b2aec8bea6c1a3353ef',
    'evaluate_jc_mixed_flow.py': '24191a9a1cdb0a5511d2f561537e89fdaa1695403852dbae3cb0a08be9967459',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def seal(path, value, *, compress=False):
    """Flush and atomically publish a checkpoint. A resumed run can only reuse identical bytes."""
    data = json_bytes(value)
    if compress:
        data = gzip.compress(data, compresslevel=4, mtime=0)
    if path.exists():
        require(path.read_bytes() == data, f'Existing checkpoint differs: {path}')
    else:
        temp = path.with_name(path.name + '.tmp')
        with temp.open('wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.rename(path)
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs(actions, model):
    protected = {name: file_sha(ROOT / name) for name in PROTECTED}
    require(protected == PROTECTED, f'Legacy source pins changed: {protected}')
    native, data, patch = timing._assets()
    paths = [Path(__file__), Path(actions.__file__), Path(model.__file__)]
    paths.extend(p for p in ROOT.glob('*.py')
                 if not p.name.startswith(('test', 'newtest', 'evaluate_', 'train_', 'serve'))
                 and p.name not in ('jc_joint_actions.py', 'jc_joint_model.py'))
    paths.extend(p for p in (ROOT / 'practice_room').rglob('*') if p.suffix in ('.py', '.json'))
    for directory in ('content', 'content-unified', 'content-island-rules', 'content-card-effects'):
        paths.extend((ROOT / directory).rglob('*.json'))
    old_weights = {p.name: file_sha(p) for p in sorted(MODELS.glob('*.json'))
                   if not p.name.startswith('island-jc-joint-')}
    return dict(sources={p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(set(paths))},
                protected=protected, old_models=old_weights, native_sha256=timing._file_hash(native),
                native_data_sha256={Path(p[0]).name: timing._file_hash(p) for p in data},
                community_patch_sha256=patch)


def card_keys(rows):
    return [[cid, level] for cid, level in rows]


def stable_distribution(logits, options, exploration):
    scores = np.asarray(logits, dtype=float) + exploration * np.asarray([o['prior'] for o in options])
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def sample(kind, turn, options, score, exploration, random):
    require(options and len({o['id'] for o in options}) == len(options), f'Invalid {kind} candidates')
    logits = score(kind, options)
    require(len(logits) == len(options) and all(math.isfinite(v) for v in logits),
            f'Invalid {kind} score')
    probabilities = stable_distribution(logits, options, exploration)
    require(np.isfinite(probabilities).all(), f'Invalid {kind} probabilities')
    index = random.choices(range(len(options)), weights=probabilities, k=1)[0]
    chosen = options[index]
    evidence = dict(kind=kind, turn=turn, ids=[o['id'] for o in options],
                    features=[list(o['features']) for o in options], priors=[o['prior'] for o in options],
                    action=index, choice=chosen['choice'], probability=float(probabilities[index]))
    return chosen['choice'], evidence


def fresh_game(seed, deck):
    game = Practice(seed=seed, content=jc_deck_trial._bundle(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require(game.turn == 1 and jr.require_pool_coach(game) == deck, 'Fresh canonical opening changed')
    return game


def collect(actions, score, space, seed, replicate, exploration):
    start = perf_counter()
    random = Random(9_007_000_000 + 16 * seed + replicate)
    chosen = (jc_deck_trial.LOCKED_CARD,)
    trace = []
    clock_before = timing._run_cached.cache_info()
    for _ in range(5):
        options = actions.card_options(space, chosen)
        legal = space.legal(chosen)
        require(len(options) == len(legal) and {o['choice'] for o in options} == set(legal),
                'Deck mask differs from the phase-one legal choice space')
        choice, evidence = sample('deck', 0, options, score, exploration, random)
        evidence.update(prefix=card_keys(chosen), legal=card_keys(legal))
        trace.append(evidence)
        chosen += (choice,)
    deck = actions.final_slots(chosen)
    game = fresh_game(seed, deck)
    opening = dict(aptitudes=dict(game.aptitudes), stats=list(game.display_stats),
                   rng_sha256=digest(game.rng.getstate()), hp=game.hp, skill_pt=game.skill_pt)
    episode = jr.resume_episode(game, pool=True)
    while (stop := jr.next_stop(episode)).kind != 'done':
        require(len(trace) < 500, 'Too many decision stops')
        rng = game.rng.getstate()
        options = actions.episode_options(game, stop.kind)
        require(rng == game.rng.getstate(), f'{stop.kind} candidate construction consumed episode RNG')
        choice, evidence = sample(stop.kind, stop.turn, options, score, exploration, random)
        if stop.kind.startswith('shop_'):
            skill_count = len(game.skills)
            evidence['points_before'] = game.skill_pt
        jr.apply_choice(episode, stop, choice)
        if stop.kind.startswith('shop_'):
            evidence.update(purchased=list(game.skills[skill_count:]), points_after=game.skill_pt)
        trace.append(evidence)
    require(timing._run_cached.cache_info() == clock_before, 'A decision candidate invoked race timing')
    require(episode.handled_mid == set(jr.MID_SHOP_TURNS) and trace[-1]['kind'] == 'shop_final'
            and sum(row['kind'] == 'shop_final' for row in trace) == 1 and timing.is_finished_product(game),
            f'Opening {seed}/{replicate} did not reach a natural final settlement')
    timing._run_cached.cache_clear()
    result = timing.evaluate_finished(game)
    require(result['status'] == 'ok', f"Terminal timing failed for {seed}/{replicate}: {result.get('reason')}")
    require(timing._run_cached.cache_info().misses == 1, 'Expected one fresh native 36-race call')
    raw = [row['raw_seconds'] for row in result['samples']]
    gates = [row['gate_number'] for row in result['samples']]
    require(result['sample_count'] == len(raw) == 36 and all(math.isfinite(v) and v > 0 for v in raw)
            and [row['seed'] for row in result['samples']] == list(timing.SEEDS)
            and result['preset']['gate_schedule_sha256'] == timing.GATE_SHA
            and result['engine']['native_sha256'] == jr.NATIVE_SHA256
            and statistics.fmean(raw) == result['mean_raw_seconds'], 'Terminal race panel differs')
    product = result['export']
    require(product['character'] == 'chrono-genesis' and deck == jr.require_pool_coach(game),
            'Terminal deck or character changed')
    return dict(seed=seed, replicate=replicate, exploration=exploration, deck=card_keys(deck),
                opening=opening, aptitude=product['aptitudes'], stats=product['display_stats'],
                native_input_sha256=product['native_input_sha256'], raw_seconds=raw, gates=gates,
                mean_raw_seconds=statistics.fmean(raw), native_calls=1, trace=trace,
                pid=os.getpid(), seconds=perf_counter()-start, completed_utc=utc())


def modules():
    # The joint interfaces are released by their respective workers.
    from practice_room.advisor import jc_joint_actions, jc_joint_model
    return jc_joint_actions, jc_joint_model


def worker_init(path, policy_sha, frozen_inputs):
    global WORKER
    actions, model = modules()
    require(file_sha(path) == policy_sha and inputs(actions, model) == frozen_inputs,
            'Rollout policy or local exercise dependencies changed')
    weights = model.load_model(path, expected_dimensions=actions.FEATURE_DIMS)
    require(weights.prior_weight == 0., 'Checkpoint carries a persistent exploration prior')
    space = jc_deck_policy.TeamFeatures()
    WORKER = (actions, model, weights, space, policy_sha)


def worker(job):
    actions, model, weights, space, policy_sha = WORKER
    score = lambda kind, rows: model.score_options(weights, kind, rows)
    seed, replicate, exploration, path = job
    record = collect(actions, score, space, seed, replicate, exploration)
    record['policy_sha256'] = policy_sha
    seal(path, record, compress=True)
    return seed, replicate, record['pid'], record['seconds'], record['mean_raw_seconds']


def batch_rollouts(folder, path, frozen_inputs, jobs, openings, exploration):
    policy_sha = file_sha(path)
    expected = [(seed, replicate, exploration, folder / f'{seed}-{replicate}.json.gz')
                for seed in openings for replicate in range(REPLICATES)]
    remaining = [job for job in expected if not job[3].is_file()]
    if remaining:
        pool = ProcessPoolExecutor(max_workers=jobs, initializer=worker_init,
                                   initargs=(path, policy_sha, frozen_inputs))
        try:
            pending = [pool.submit(worker, job) for job in remaining]
            for future in as_completed(pending):
                seed, replicate, pid, elapsed, seconds = future.result()
                print(f'{utc()} {folder.name} {seed}/{replicate} pid={pid} '
                      f'{seconds:.5f} raw seconds elapsed={elapsed:.1f}s', flush=True)
        finally:
            pool.shutdown(cancel_futures=True)
    records = []
    for seed, replicate, scale, receipt in expected:
        data = receipt.read_bytes()
        row = json.loads(gzip.decompress(data))
        require((row['seed'], row['replicate'], row['exploration'], row['policy_sha256'])
                == (seed, replicate, scale, policy_sha), f'Rollout receipt mismatch: {receipt}')
        records.append((row, sha256(data).hexdigest()))
    return records


def model_payload(model, weights):
    return json.loads(model.serialize(weights))


def protocol(frozen_inputs, actions, model):
    git_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(git_head == HEAD, f'Expected HEAD {HEAD}, found {git_head}')
    pool = user_deck_pool()['cards']
    require(len(pool) == len({row['character_id'] for row in pool}) == 11
            and all(len(row['levels']) == 1 and row['character_id'] != 'chrono-genesis' for row in pool),
            'Phase one requires the original 11 distinct profiles')
    cards = sorted((row['card_id'], row['levels'][0]) for row in pool)
    require(jc_deck_trial.LOCKED_CARD in cards and len(jc_deck_trial.candidates()) == 252,
            'Locked Tucker Lv50 or the legal deck space differs')
    source_seeds = [seed for group in OPENINGS for seed in group]
    require(len(source_seeds) == len(set(source_seeds)) and not set(HOLDOUT) & set(source_seeds)
            and all(106000 <= seed <= 106699 for seed in source_seeds), 'Opening cohorts overlap')
    require(timing.SEEDS == tuple(range(240001, 240037))
            and frozen_inputs['native_sha256'] == jr.NATIVE_SHA256, 'Physical clock binding differs')
    return dict(schema='jc-joint-training/v1', lease='JC-JOINT-TRAIN', git_head=git_head,
                character='chrono-genesis', locked_card=list(jc_deck_trial.LOCKED_CARD),
                card_pool=card_keys(cards), card_pool_sha256=digest(card_keys(cards)),
                feature_version=model.FEATURE_VERSION, dimensions=actions.FEATURE_DIMS,
                inputs=frozen_inputs, training_opening_seeds=source_seeds,
                evaluation_opening_seeds=list(HOLDOUT), batch_openings=[list(x) for x in OPENINGS],
                rollouts_per_opening=REPLICATES, race_seeds=list(timing.SEEDS),
                gate_schedule_sha256=timing.GATE_SHA, terminal_native_calls_per_rollout=1,
                exploration_prior_by_batch=list(EXPLORATION), temperature=1.,
                seed_formula='9007000000 + opening_seed * 16 + replicate', initial_model_seed=106000,
                learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM,
                reward='Negative mean of 36 player raw physical crossing seconds',
                advantage='Same opening leave-one-out mean, then batch RMS normalization',
                release_selection='Fixed final scheduled update; no validation or holdout results loaded',
                python_version=sys.version.split()[0], numpy_version=np.__version__)


def phase_traces(model, weights, records, prior_bonus):
    traces = []
    checked = set()
    for row, _ in records:
        steps = []
        for decision in row['trace']:
            kind = decision['kind']
            options = [dict(id=cid, features=values, prior=prior)
                       for cid, values, prior in zip(decision['ids'], decision['features'],
                                                     decision['priors'], strict=True)]
            selected = decision['action']
            if kind not in checked and len(options) > 1:
                p = stable_distribution(model.score_options(weights, kind, options), options, prior_bonus)
                require(abs(p[selected] - decision['probability']) <= 1e-12,
                        f'{kind} recorded probability does not replay under the batch policy')
                checked.add(kind)
            steps.append(dict(kind=kind, options=options, selected=selected))
        traces.append(steps)
    require(checked == set(KINDS), 'Missing a phase with a real choice')
    return traces


def phase_distribution(records, kind):
    rows = [step for record, _ in records for step in record['trace'] if step['kind'] == kind]
    chosen = Counter(str(row['ids'][row['action']]) for row in rows)
    return dict(decisions=len(rows), choices=dict(chosen),
                selected_probability_min=min(row['probability'] for row in rows),
                selected_probability_mean=statistics.fmean(row['probability'] for row in rows),
                selected_probability_max=max(row['probability'] for row in rows),
                option_counts=dict(Counter(str(len(row['ids'])) for row in rows)))


def episode_summary(row, trace_sha, advantage):
    receipt = {key: value for key, value in row.items() if key != 'trace'}
    receipt['advantage_raw_seconds'] = advantage
    receipt['checkpoint_sha256'] = trace_sha
    receipt['deck_mask'] = [dict(prefix=step['prefix'], legal=step['legal'], selected=step['choice'],
                                 probability=step['probability']) for step in row['trace'] if step['kind'] == 'deck']
    receipt['shop_choices'] = [dict(kind=step['kind'], turn=step['turn'], choice=step['ids'][step['action']],
                                    purchased=step['purchased'], points_before=step['points_before'],
                                    points_after=step['points_after'])
                               for step in row['trace'] if step['kind'].startswith('shop_')]
    return receipt


def fit_batch(model, weights, records, prior_bonus):
    from practice_room.advisor import jc_joint_optim

    traces = phase_traces(model, weights, records, prior_bonus)
    rewards = [-row['mean_raw_seconds'] for row, _ in records]
    groups = [row['seed'] for row, _ in records]
    require(all(n == REPLICATES for n in Counter(groups).values()), 'Incomplete same-seed rollout group')
    peer_rewards = {seed: [r for g, r in zip(groups, rewards, strict=True) if g == seed]
                    for seed in set(groups)}
    advantages = [r - (math.fsum(peer_rewards[g]) - r) / (REPLICATES - 1)
                  for g, r in zip(groups, rewards, strict=True)]
    updated, gradient = jc_joint_optim.optimize(
        weights, traces, rewards, advantages=advantages, prior_bonus=prior_bonus,
        learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM,
    )
    require(gradient['gradient_norm'] > 0, 'Missing joint policy gradient')
    effective_step = LEARNING_RATE * min(1., CLIP_NORM / gradient['gradient_norm'])
    for kind in KINDS:
        local = gradient['phases'][kind]
        local['bias_gradient_l2'] = local['bias_delta_l2'] / effective_step
        local['output_gradient_l2'] = local['output_delta_l2'] / effective_step
        require(local['output_gradient_l2'] > 0 and local['bias_gradient_l2'] > 0,
                f'Missing nonzero {kind} policy gradient')
    require(gradient['shared_weight_delta_l2'] > 0 and gradient['shared_bias_delta_l2'] > 0,
            'Missing shared parameter update')
    gradient['shared_weight_gradient_l2'] = gradient['shared_weight_delta_l2'] / effective_step
    gradient['shared_bias_gradient_l2'] = gradient['shared_bias_delta_l2'] / effective_step
    return updated, dict(gradient=gradient, mean_raw_seconds=-statistics.fmean(rewards),
                         distribution={kind: phase_distribution(records, kind) for kind in KINDS},
                         episodes=[episode_summary(row, sha, advantage)
                                   for (row, sha), advantage in zip(records, advantages, strict=True)])


def run_training(jobs):
    actions, model = modules()
    frozen_inputs = inputs(actions, model)
    plan = protocol(frozen_inputs, actions, model)
    plan_sha = seal(WORK / 'protocol.json', plan)
    fit_seeds = plan['training_opening_seeds']
    weights = model.initialize(actions.FEATURE_DIMS, seed=plan['initial_model_seed'], hidden_size=16,
                               prior_weight=0., metadata=dict(lease=plan['lease'], protocol_sha256=plan_sha,
                                                             training_opening_seeds=fit_seeds))
    initial = WORK / 'initial-model.json'
    input_sha = seal(initial, model_payload(model, weights))
    batches = []
    print(f'{utc()} pid={os.getpid()} workers={jobs} protocol={plan_sha} work={WORK}', flush=True)
    for index, (openings, prior_bonus) in enumerate(zip(OPENINGS, EXPLORATION, strict=True), 1):
        folder = WORK / f'batch-{index:02}'
        folder.mkdir(exist_ok=True)
        output = folder / 'updated-model.json'
        receipt = folder / 'batch.json'
        if receipt.exists():
            batch = read(receipt)
            expected = [(seed, rep) for seed in openings for rep in range(REPLICATES)]
            require(batch['batch'] == index and batch['input_model_sha256'] == input_sha
                    and batch['output_model_sha256'] == file_sha(output)
                    and [(row['seed'], row['replicate']) for row in batch['episodes']] == expected,
                    f'Model lineage differs: {folder}')
            for row in batch['episodes']:
                path = folder / f'{row["seed"]}-{row["replicate"]}.json.gz'
                require(file_sha(path) == row['checkpoint_sha256'], f'Rollout hash differs: {path}')
            weights = model.load_model(output, expected_dimensions=actions.FEATURE_DIMS)
            print(f'{utc()} {folder.name} resumed updated model {batch["output_model_sha256"]}', flush=True)
        else:
            print(f'{utc()} {folder.name} input={input_sha} prior_bonus={prior_bonus}', flush=True)
            records = batch_rollouts(folder, initial, frozen_inputs, jobs, openings, prior_bonus)
            require(inputs(actions, model) == frozen_inputs, 'Exercise dependencies drifted during rollout')
            weights, batch = fit_batch(model, weights, records, prior_bonus)
            batch.update(batch=index, input_model_sha256=input_sha,
                         output_model_sha256=seal(output, model_payload(model, weights)))
            seal(receipt, batch)
            print(f'{utc()} {folder.name} updated={batch["output_model_sha256"]} '
                  f'mean={batch["mean_raw_seconds"]:.5f} gradient={batch["gradient"]["gradient_norm"]:.6g}',
                  flush=True)
        initial = output
        input_sha = batch['output_model_sha256']
        batches.append(batch)

    require(inputs(actions, model) == frozen_inputs and protocol(frozen_inputs, actions, model) == plan,
            'Frozen offline inputs changed before publication')
    release_weights = replace(weights, metadata={**weights.metadata, 'updates': len(batches),
                                                'final_checkpoint_sha256': input_sha,
                                                'character': plan['character'],
                                                'card_pool_sha256': plan['card_pool_sha256']})
    model_sha = seal(RELEASE, model_payload(model, release_weights))
    release = model.load_model(RELEASE, expected_dimensions=actions.FEATURE_DIMS)
    require(release == release_weights and release.prior_weight == 0., 'Released inference policy differs')
    report = dict(schema=plan['schema'], status='complete', git_head=HEAD, protocol=plan,
                  protocol_sha256=plan_sha, opening_seeds=fit_seeds, training_opening_seeds=fit_seeds,
                  eval_opening_seeds=list(HOLDOUT), model_sha256=model_sha, release_model_sha256=model_sha,
                  final_checkpoint_sha256=input_sha, batches=batches,
                  completed_rollouts=sum(len(b['episodes']) for b in batches), updates=len(batches),
                  race_sample_count=36 * sum(len(b['episodes']) for b in batches), checkpoint_root=str(WORK))
    report_sha = seal(REPORT, report)
    print(f'{utc()} complete model={model_sha} report={report_sha} rollouts={report["completed_rollouts"]}',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 13), 'Use the training Python 3.13 interpreter with NumPy')
    WORK.mkdir(exist_ok=True)
    scratch = WORK / 'scratch'
    scratch.mkdir(exist_ok=True)
    # Child processes and their native evaluator use the same isolated temp root.
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(scratch)
    tempfile.tempdir = str(scratch)
    with (WORK / 'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run_training(args.workers)
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
