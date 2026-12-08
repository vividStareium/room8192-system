"""Collect six-card practice trajectories and paired terminal rollouts into TEMP.

Each completed source game publishes one JSONL shard. The module never loads
an existing room. Use Python -B to keep bytecode outside the working tree.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(tempfile.gettempdir()) / 'island-six-training-20261127' / 'dataset'
SPLITS = {'train': 10000, 'validation': 20000}
THREAD_LIMITS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')
LOADED_HASHES = None


def derived_seed(seed, *parts):
    material = json.dumps(['island-six-data-v1', seed, *parts]).encode('ascii')
    return int.from_bytes(hashlib.sha256(material).digest()[:8], 'big')


def source_hashes():
    paths = [Path(__file__), ROOT / 'engine.py',
             ROOT / 'practice_room/content/user_island_cards.json']
    paths.extend(ROOT / 'practice_room/advisor' / name
                 for name in ('features.py', 'rules.py', 'runner.py'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def initialize_worker(expected_hashes):
    # Import the matched implementation once per process. Later edits on disk
    # cannot relabel already-loaded functions or invalidate completed games.
    global LOADED_HASHES
    if source_hashes() != expected_hashes:
        raise RuntimeError('sampling sources changed before worker startup')
    from practice_room.advisor import features, runner, rules
    if source_hashes() != expected_hashes:
        raise RuntimeError('sampling sources changed during import')
    LOADED_HASHES = expected_hashes


def collect(split, seed, stages, repeats):
    from practice_room.advisor import features, runner
    from practice_room.advisor.rules import rule_action

    started = time.monotonic()
    if LOADED_HASHES is None:
        raise RuntimeError('worker must initialize the frozen sources first')
    choice_rng = random.Random(derived_seed(seed, 'behavior'))
    sample_rng = random.Random(derived_seed(seed, 'states'))
    # Spread even small consecutive batches across early/middle/late phases.
    selected_phases = {(seed + i) % 3 for i in range(stages)}
    snapshots = {}
    seen = [0, 0, 0]
    epsilon = (0.0, 0.10, 0.30, 0.05)[seed % 4]
    game = runner.new_game(seed)
    rows = []
    deck = [[card['card_id'], card['level']] for card in game.cards]
    while runner.advance(game):
        obs = features.encode(game)
        legal = [action['id'] for action in obs['actions']]
        if not legal or len(legal) != len(set(legal)) or legal != list(runner.legal_actions(game)):
            raise ValueError(f'candidate mismatch at seed={seed} turn={game.turn}')
        teacher = rule_action(game)
        if teacher not in legal:
            raise ValueError(f'illegal teacher action {teacher} at {seed}/{game.turn}')
        action = choice_rng.choice(legal) if choice_rng.random() < epsilon else teacher
        phase = min(2, max(0, (game.turn - 1) // 26))
        if len(legal) > 1 and phase in selected_phases:
            seen[phase] += 1
            if sample_rng.randrange(seen[phase]) == 0:
                snapshots[phase] = len(rows), runner.fork_game(game)
        rows.append(dict(seed=seed, turn=game.turn, obs=obs, teacher_action=teacher,
                         behavior_action=action, branches=[]))
        runner.apply_action(game, action)
    if not game.done or not rows:
        raise ValueError(f'incomplete source game {seed}')
    score = game.score()
    base_seconds = time.monotonic() - started
    for row in rows:
        row['terminal_score'] = score
    rollouts = 0
    for index, state in sorted(snapshots.values(), key=lambda item: item[0]):
        row = rows[index]
        futures = [derived_seed(seed, 'branch', index, rep) for rep in range(repeats)]
        row['future_seeds'] = futures
        for position, candidate in enumerate(row['obs']['actions']):
            action = candidate['id']
            returns = []
            for future in futures:
                branch = runner.fork_game(state, future)
                if position == 0 and features.encode(branch) != row['obs']:
                    raise ValueError(f'future seed changed observation at {seed}/{index}')
                runner.apply_action(branch, action)
                outcome = runner.play(branch, rule_action)
                if not branch.done or outcome != branch.score():
                    raise ValueError(f'incomplete rollout at {seed}/{index}/{action}')
                returns.append(outcome)
            rollouts += len(returns)
            row['branches'].append(dict(id=action, returns=returns))
    metadata = dict(schema=1, split=split, seed=seed, deck=deck, epsilon=epsilon,
                    steps=len(rows), terminal_score=score, terminal_turn=game.turn,
                    failed=game.failed, feature_version=features.FEATURE_VERSION,
                    sampler='uniform reservoir within requested 26-turn phases',
                    phases=sorted(selected_phases), branch_states=len(snapshots),
                    repeats=repeats, branch_rollouts=rollouts, rollout_policy='rule_action',
                    source_hashes=LOADED_HASHES, python=sys.version, hash_seed=os.environ['PYTHONHASHSEED'],
                    behavior_seed=derived_seed(seed, 'behavior'), sampling_seed=derived_seed(seed, 'states'),
                    base_seconds=base_seconds,
                    elapsed_seconds=time.monotonic() - started,
                    finished_utc=datetime.now(timezone.utc).isoformat())
    return rows, metadata


def publish(split, seed, stages, repeats):
    folder = DATA_ROOT / split
    meta_dir = folder / 'metadata'
    meta_dir.mkdir(parents=True, exist_ok=True)
    output = folder / f'{seed}.jsonl'
    metadata_path = meta_dir / f'{seed}.json'
    lock = folder / f'{seed}.lock'
    with lock.open('x'):
        pass
    try:
        if output.exists():
            raise FileExistsError(output)
        rows, metadata = collect(split, seed, stages, repeats)
        partial = output.with_suffix('.jsonl.tmp')
        with partial.open('w', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
        metadata['shard_sha256'] = hashlib.sha256(partial.read_bytes()).hexdigest()
        tmp_meta = metadata_path.with_suffix('.json.tmp')
        tmp_meta.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
        tmp_meta.replace(metadata_path)
        partial.rename(output)
        return {key: metadata[key] for key in ('split', 'seed', 'steps', 'terminal_score',
                'branch_states', 'branch_rollouts', 'base_seconds', 'elapsed_seconds')}
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-start', type=int, default=10000)
    parser.add_argument('--train-count', type=int, default=4)
    parser.add_argument('--validation-start', type=int, default=20000)
    parser.add_argument('--validation-count', type=int, default=2)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--stages', type=int, choices=range(4), default=1,
                        help='stratified branch states per game, 0 for demonstration only')
    parser.add_argument('--repeats', type=int, default=1, help='paired futures per action')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    jobs = []
    for split, lower in SPLITS.items():
        start, count = getattr(args, split + '_start'), getattr(args, split + '_count')
        if count < 0 or start < lower or start + count > lower + 10000:
            parser.error(f'{split} range must stay within [{lower},{lower + 10000})')
        jobs.extend((split, seed) for seed in range(start, start + count))
    if not jobs:
        parser.error('at least one game is required')
    os.environ.update(dict.fromkeys(THREAD_LIMITS, '1'))
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(source_hashes(),)) as pool:
        pending = [pool.submit(publish, split, seed, args.stages, args.repeats)
                   for split, seed in jobs]
        for future in as_completed(pending):
            print(json.dumps(future.result()), flush=True)


if __name__ == '__main__':
    main()
