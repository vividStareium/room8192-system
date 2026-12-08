"""Offline Japan Cup imitation, paired terminal-reward updates and checkpoint selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
from random import Random
from statistics import fmean
import subprocess
import sys
import tempfile
from time import perf_counter

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

import collect_jc_joint_teacher as teacher
from engine import Practice
from practice_room.advisor import jc_coach_runner as runner
from practice_room.advisor import jc_joint_actions as actions, jc_joint_model as model
from practice_room.advisor import jc_joint_v2_optim as optim, jc_expanded_pool as pool
from practice_room.application.ownership import RoomOwner
from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET, user_island_content
from practice_room.japan_cup import timing
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
import serve


ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / 'uma-jc-joint-v2' / 'warm-joint'
RELEASE = ROOT / 'models/island-jc-joint-v2.json'
REPORT = ROOT / 'models/island-jc-joint-v2-training.json'
BASE = 'e32d927ff355575a61e9646f92ba89c06d9743c6'
TEACHER = tuple(range(108100, 108116))
VALIDATION = tuple(range(108500, 108508))
HOLDOUT = tuple(range(108900, 108916))
BATCHES = tuple(tuple(range(start, start + 4)) for start in (108200, 108216, 108232))
REPLICATES = 4
TEMPERATURE = 0.65
LEARNING_RATE = 0.08
CLIP_NORM = 0.20
ANCHOR_STEP = 0.01
CE_EPOCHS = 80
CE_STEP = 0.008
PINS = {
    'models/island-jc-joint-v1.json': '9948727bd5d24c0fc535f8a264608550ef8f750d46ed61341a94106267424de2',
    'practice_room/advisor/jc_joint_actions.py': 'e4fcb70126f581ad1b87196550cdec8ad99b04e508f940dab4d8f1962a5f7828',
    'practice_room/advisor/jc_joint_model.py': '1552813c98f2ae9fca13c9240f66ae092ce51233474fcef8ac52f69f9e6ae5fb',
    'serve.py': '1bd21a1aeafcf4c97df868dafcbb42b6b847af0d97b548792a0240e6fc0b96ef',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
    'models/island-six-jc-coach-v1.json': '8fd00360bb7d774815523a313b5302db096e03dc64286c615c35eecc6532de2d',
    'models/island-six-jc-shop-v1.json': 'e9451a6cb8395d65b8633cf0f1b6e70574d037a20050cb494e8d08d49ef771a9',
    'models/island-jc-joint-training.json': '99c387a523fd9a4f7f5506b88dd113b12062278c07ded75c0d981a3f24934279',
    'models/island-jc-joint-evaluation.json': '3581ef86a59761d24eeddcf2485c3d56f313c3b2a361c7a4e8db7363107e8ff4',
    'practice_room/advisor/jc_joint_v2_optim.py': '933708e47dc715e41b2cbb6b5a28146613e5f50ba82701371ed92c4a81ab4115',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def wire(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def digest(data):
    return sha256(data).hexdigest()


def file_sha(path):
    return digest(path.read_bytes())


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def seal(path, data):
    if path.exists():
        require(path.read_bytes() == data, f'Sealed bytes differ: {path}')
        return digest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    require(path.read_bytes() == data, f'Seal readback failed: {path}')
    return digest(data)


def sources():
    paths = {ROOT / item for item in PINS}
    paths.add(Path(__file__).resolve())
    paths.add(Path(teacher.__file__).resolve())
    for name in ('engine.py', 'train_demo.py', 'ui/__init__.py'):
        paths.add(ROOT / name)
    for directory in ('practice_room', 'content', 'content-unified', 'content-island-rules',
                      'content-card-effects'):
        paths.update(p for p in (ROOT / directory).rglob('*') if p.suffix in ('.py', '.json'))
    for name in ('island-six-v1', 'island-six-events-v2', 'island-six-facilities-v3'):
        paths.add(ROOT / f'models/{name}.json')
    hashes = {p.relative_to(ROOT).as_posix(): file_sha(p) for p in sorted(paths)}
    require(all(hashes[path] == expected for path, expected in PINS.items()), 'Frozen input SHA mismatch')
    native, data, patch = timing._assets()
    native_hash = timing._file_hash(native)
    require(native_hash == runner.NATIVE_SHA256, 'Wrong native race engine')
    return dict(files=hashes, native_sha256=native_hash, community_patch_sha256=patch,
                native_data={Path(stamp[0]).name: timing._file_hash(stamp) for stamp in data})


def snapshot_record():
    preferences = pool.PoolPreferences()
    raw_sha = file_sha(preferences.path)
    snapshot = preferences.read()
    require(raw_sha == file_sha(preferences.path), 'Preference file changed during snapshot read')
    require(snapshot.revision == 5 and len(snapshot.active()) == 19, 'Expected revision 5 with 19 enabled profiles')
    space = pool.active_team_space(snapshot)
    require(set(DEFAULT_DECK) <= space.cards.keys() and actions.LOCKED_CARD in DEFAULT_DECK,
            'Default or locked card unavailable')
    return dict(revision=snapshot.revision, preferences_sha256=raw_sha,
                settings=[[cid, level, *flags] for (cid, level), flags in sorted(snapshot.settings.items())],
                active=sorted(space.cards))


def restore_snapshot(record):
    result = pool.PoolSnapshot(record['revision'], {(cid, level): (active, archived)
        for cid, level, active, archived in record['settings']})
    space = serve._joint_team_space(result)
    require(wire(sorted(space.cards)) == wire(record['active']), 'Active pool snapshot mismatch')
    return result, space


def protocol(snapshot):
    return dict(schema='jc-joint-warm/v2', baseline_ancestor=BASE, teacher_opening_seeds=TEACHER,
                validation_opening_seeds=VALIDATION, reserved_final_seeds=HOLDOUT, reinforcement_batch_openings=BATCHES,
                pool_revision=snapshot['revision'], pool_active_sha256=digest(wire(snapshot['active'])),
                replicates=REPLICATES, job_rng='Random(9031080000 + 16 * seed + replicate)',
                temperature=TEMPERATURE, prior_bonus=0.0, inference_prior_weight=0.0,
                learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM, anchor_learning_rate=ANCHOR_STEP,
                rl_reward='negative mean of 36 raw seconds, same-seed leave-one-out and batch RMS normalization',
                ce=dict(epochs=CE_EPOCHS, optimizer='Adam using joint phase cross-entropy gradient',
                        learning_rate=CE_STEP, init_seed=108001, hidden_size=32,
                        original_weight='3 for fastest four, 2 for next four, 1 for remaining eight',
                        replacement_weight='1 for each of the sixteen legal replacement trajectories',
                        deck_target='five cyclic orders of the faster same-seed finished six; ties use original'),
                validation='serve._rank_joint score descending then string ID, deck through finished career',
                selection='lowest validation mean raw seconds among joint-updated batches only, then earlier batch')


def freeze():
    path = WORK / 'freeze.json'
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT).returncode == 0,
            'Worktree HEAD is outside the authorized ancestry')
    if not path.exists():
        snapshot = snapshot_record()
        seal(path, wire(dict(start_head=head, created_utc=utc(), snapshot=snapshot, sources=sources(),
                            protocol=protocol(snapshot), runtime=dict(python=sys.version, numpy=np.__version__))))
    frozen = read(path)
    require(subprocess.run(['git', 'merge-base', '--is-ancestor', frozen['start_head'], head],
                           cwd=ROOT).returncode == 0, 'Current HEAD is not descended from run start')
    require(wire(frozen['protocol']) == wire(protocol(frozen['snapshot'])) and frozen['sources'] == sources(),
            'Frozen protocol or runtime dependencies drifted')
    restore_snapshot(frozen['snapshot'])
    return frozen


def check_deck(deck, space):
    require(len(deck) == 6 and actions.LOCKED_CARD in deck and set(deck) <= space.cards.keys()
            and len({space.cards[card][0] for card in deck}) == 6
            and actions.final_slots(deck) == deck, f'Illegal or unordered expanded deck: {deck}')


def terminal(game):
    require(timing.is_finished_product(game), 'Episode did not naturally settle')
    timing._run_cached.cache_clear()
    result = timing.evaluate_finished(game)
    require(result['status'] == 'ok', f'Native timing failed: {result.get("reason")}')
    samples = result['samples']
    require(timing._run_cached.cache_info().misses == 1
            and len(samples) == result['sample_count'] == 36
            and [row['seed'] for row in samples] == list(timing.SEEDS)
            and result['preset']['gate_schedule_sha256'] == timing.GATE_SHA
            and result['engine']['native_sha256'] == runner.NATIVE_SHA256
            and all(math.isfinite(row['raw_seconds']) and row['raw_seconds'] > 0 for row in samples)
            and fmean(row['raw_seconds'] for row in samples) == result['mean_raw_seconds'],
            'Expected one fresh valid 36-race terminal panel')
    product = result['export']
    require(product['character'] == 'chrono-genesis', 'Unexpected finished character')
    return dict(mean_raw_seconds=result['mean_raw_seconds'], display_stats=product['display_stats'],
                aptitudes=product['aptitudes'], native_input_sha256=product['native_input_sha256'],
                opponents_sha256=result['preset']['opponents_sha256'], gates_sha256=timing.GATE_SHA,
                samples=[dict(seed=r['seed'], gate=r['gate_number'], raw_seconds=r['raw_seconds']) for r in samples],
                learned_skills=product['learned_skills'], native_calls=1)


def choose_step(kind, turn, options, bundle, random):
    require(options and len({option['id'] for option in options}) == len(options),
            f'Empty or duplicate candidate list at {kind}/{turn}')
    ranked = serve._rank_joint(bundle, kind, options)
    greedy, greedy_score = ranked[0]
    scores = {option['id']: score for option, score in ranked}
    logits = [scores[option['id']] for option in options]
    if random is None:
        index = next(i for i, option in enumerate(options) if option is greedy)
        sampling = {}
    else:
        distribution = optim.rollout_probabilities(bundle['model'], kind, options, temperature=TEMPERATURE)
        index = random.choices(range(len(options)), weights=distribution, k=1)[0]
        sampling = dict(probability=distribution[index], probabilities=distribution)
    row = dict(kind=kind, turn=turn, options=options, selected=index, greedy=greedy['id'],
               greedy_score=greedy_score, logits=logits, **sampling)
    return options[index]['choice'], row


def play_episode(seed, replicate, mode, weights, snapshot, space):
    start = perf_counter()
    bundle = dict(model=weights, expanded=True)
    random = Random(9_031_080_000 + 16 * seed + replicate) if mode == 'rollout' else None
    trace = []
    if mode == 'coach':
        deck = DEFAULT_DECK
    else:
        chosen = (actions.LOCKED_CARD,)
        while len(chosen) < 6:
            options = actions.card_options(space, chosen)
            require({option['choice'] for option in options} == set(space.legal(chosen)), 'Deck mask differs')
            choice, step = choose_step('deck', 0, options, bundle, random)
            trace.append(dict(step, prefix=chosen))
            chosen += (choice,)
        deck = actions.final_slots(chosen)
        if mode == 'validate':
            proposal = serve._joint_deck(dict(character='chrono-genesis', selected=[]),
                                         dict(bundle, model_sha256='offline-checkpoint'), snapshot)
            require(deck == tuple((r['card_id'], r['level']) for r in proposal['deck'])
                    and [r['options'][r['selected']]['choice'] for r in trace]
                    == [(r['selected']['card_id'], r['selected']['level']) for r in proposal['steps']],
                    'Deterministic training runner differs from served deck ranking')
    check_deck(deck, space)
    game = Practice(seed=seed, content=user_island_content(
        [dict(card_id=cid, level=level) for cid, level in deck]),
        preset_id=USER_PRESET, episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require(game.turn == 1 and runner.require_pool_coach(game) == deck, 'Not a fresh expanded opening')
    opening = dict(rng_sha256=digest(wire(game.rng.getstate())), stats=game.display_stats,
                   aptitudes=dict(game.aptitudes), hp=game.hp,
                   episode_id=game._effect_event_history['episode_id'])
    episode = runner.resume_episode(game, pool=True)
    clock = timing._run_cached.cache_info()
    while (stop := runner.next_stop(episode)).kind != 'done':
        require(len(trace) < 500, 'Too many career stops')
        rng = game.rng.getstate()
        if mode == 'coach':
            choice = runner.baseline_choice(episode, stop)
            step = dict(kind=stop.kind, turn=stop.turn, choice=choice)
        else:
            # This is the expanded branch of Workspace._joint_decision. At a full
            # deck, TeamFeatures.after uses its six selected profiles without fills.
            options = actions.episode_options(game, stop.kind, team_space=pool.registered_team_space())
            choice, step = choose_step(stop.kind, stop.turn, options, bundle, random)
        require(game.rng.getstate() == rng, 'Candidate/coach inference consumed career RNG')
        prior = len(game.skills)
        runner.apply_choice(episode, stop, choice)
        if stop.kind.startswith('shop_'):
            step['purchased'] = list(game.skills[prior:])
        trace.append(step)
    require(episode.handled_mid == set(runner.MID_SHOP_TURNS) and trace[-1]['kind'] == 'shop_final'
            and sum(row['kind'] == 'shop_final' for row in trace) == 1, 'Missing shopping lifecycle')
    require(timing._run_cached.cache_info() == clock, 'A decision invoked race timing')
    return dict(seed=seed, replicate=replicate, mode=mode, deck=deck, opening=opening, trace=trace,
                terminal=terminal(game), pid=os.getpid(), elapsed_seconds=perf_counter() - start,
                completed_utc=utc())


def process_init(checkpoint, checkpoint_sha, frozen_sha, snapshot_record, mode):
    global WORKER
    weights = None
    if checkpoint is not None:
        require(file_sha(checkpoint) == checkpoint_sha, 'Checkpoint SHA drift')
        weights = model.load_model(checkpoint, expected_dimensions=actions.FEATURE_DIMS)
        require(weights.prior_weight == 0, 'Deployment checkpoint must have prior_weight=0')
    snapshot, space = restore_snapshot(snapshot_record)
    WORKER = (mode, weights, snapshot, space, checkpoint_sha, frozen_sha)


def process_episode(job):
    seed, replicate, path = job
    mode, weights, snapshot, space, checkpoint_sha, frozen_sha = WORKER
    result = play_episode(seed, replicate, mode, weights, snapshot, space)
    result.update(checkpoint_sha256=checkpoint_sha, freeze_sha256=frozen_sha)
    seal(path, gzip.compress(wire(result), compresslevel=3, mtime=0))
    return seed, replicate, result['terminal']['mean_raw_seconds'], result['pid'], result['elapsed_seconds']


def cohort(name, mode, seeds, replicas, checkpoint, frozen, workers, *, verify=False):
    checkpoint_sha = file_sha(checkpoint) if checkpoint else None
    frozen_sha = file_sha(WORK / 'freeze.json')
    jobs = [(seed, idx, WORK / name / f'{seed}-{idx}.json.gz') for seed in seeds for idx in range(replicas)]
    missing = [job for job in jobs if not job[2].exists()]
    require(not (verify and missing), f'Missing sealed {name} receipts')
    if missing:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=process_init,
                                 initargs=(checkpoint, checkpoint_sha, frozen_sha, frozen['snapshot'], mode)) as executor:
            pending = [executor.submit(process_episode, job) for job in missing]
            for future in as_completed(pending):
                seed, idx, seconds, pid, elapsed = future.result()
                print(f'{utc()} {name} {seed}/{idx} pid={pid} raw={seconds:.6f} elapsed={elapsed:.1f}s', flush=True)
    rows = []
    receipts = []
    for seed, idx, path in jobs:
        row = read(path)
        require((row['seed'], row['replicate'], row['mode'], row['checkpoint_sha256'], row['freeze_sha256'])
                == (seed, idx, mode, checkpoint_sha, frozen_sha), f'Invalid sealed receipt: {path}')
        require(len(row['terminal']['samples']) == 36, 'Incomplete sealed panel')
        rows.append(row)
        receipts.append(dict(path=path.relative_to(WORK).as_posix(), sha256=file_sha(path)))
    require(len({row['opening']['episode_id'] for row in rows}) == len(rows), 'Episode identities were reused')
    return rows, receipts


def load_teacher(frozen, space):
    directory = teacher.OUTPUT
    protocol_path = directory / 'protocol.json'
    manifest_path = directory / 'manifest.json'
    protocol_sha, manifest_sha = file_sha(protocol_path), file_sha(manifest_path)
    source = read(protocol_path)
    snapshot = frozen['snapshot']
    require(source['pool_revision'] == snapshot['revision']
            and source['active_pairs'] == snapshot['active'] and source['settings'] == snapshot['settings'],
            'Teacher and trainer do not share the frozen revision 5 pool')
    require(all(frozen['sources']['files'].get(path) == sha for path, sha in source['files_sha256'].items()),
            'The teacher and trainer used different source or prior bytes')
    require(source['timing'] == dict(native_sha256=frozen['sources']['native_sha256'],
            native_data_sha256=frozen['sources']['native_data'],
            community_patch_sha256=frozen['sources']['community_patch_sha256'],
            gate_schedule_sha256=timing.GATE_SHA, timing_seeds=list(timing.SEEDS)), 'Teacher timing differs')
    pairs = list(teacher.load_pairs(directory))
    require([original['seed'] for original, _ in pairs] == list(TEACHER), 'Wrong teacher opening partition')
    for original, replacement in pairs:
        for row in (original, replacement):
            check_deck(tuple(map(tuple, row['deck'])), space)
        require(original['opening']['rng_sha256'] == replacement['opening']['rng_sha256'],
                'Teacher pair did not start with the same opening RNG')
    require(file_sha(protocol_path) == protocol_sha and file_sha(manifest_path) == manifest_sha,
            'Teacher seal changed while it was read')
    return pairs, dict(path=str(directory), protocol_sha256=protocol_sha, manifest_sha256=manifest_sha,
                       receipts=read(manifest_path)['checkpoints'])


def deck_labels(deck, space):
    # Rotate the unordered winning deck across the five choice positions.
    cards = tuple(sorted(set(map(tuple, deck)) - {actions.LOCKED_CARD}))
    for rotation in range(len(cards)):
        prefix = (actions.LOCKED_CARD,)
        for choice in cards[rotation:] + cards[:rotation]:
            options = actions.card_options(space, prefix)
            index = next(i for i, option in enumerate(options) if option['choice'] == choice)
            yield dict(kind='deck', options=options, selected=index)
            prefix += (choice,)


def teacher_labels(pairs, space):
    order = sorted((original for original, _ in pairs), key=lambda row: (row['mean_raw_seconds'], row['seed']))
    rank = {row['seed']: index for index, row in enumerate(order)}
    labels = []
    evidence = []
    totals = {arm: Counter() for arm in teacher.ARMS}
    for original, replacement in pairs:
        seed = original['seed']
        winner = teacher.preferred_deck(original, replacement)
        deck = list(deck_labels(winner['deck'], space))
        labels.append(deck)
        entry = dict(seed=seed, paired_seconds_saved=original['mean_raw_seconds'] - replacement['mean_raw_seconds'],
                     deck_label_arm=winner['arm'], deck_label=winner['deck'], deck_labels=len(deck), arms={})
        for row, weight in ((original, 3 - min(2, rank[seed] // 4)), (replacement, 1)):
            career = row['trace'][5:]
            counts = Counter(step['kind'] for step in career if len(step['options']) > 1)
            forced = Counter(step['kind'] for step in career if len(step['options']) == 1)
            arm = row['arm']
            totals[arm].update(counts)
            labels.extend([career] * weight)
            entry['arms'][arm] = dict(deck=row['deck'], mean_raw_seconds=row['mean_raw_seconds'],
                    weight=weight, selected=counts, forced=forced, pid=row['pid'],
                    native_input_sha256=row['timing']['native_input_sha256'])
        evidence.append(entry)
    require(all(all(counts[kind] > 0 for kind in runner.KINDS) for counts in totals.values()),
            'Insufficient selectable supervision across career stages for a teacher arm')
    return labels, evidence


def summarize(rows, receipts):
    phases = {kind: Counter() for kind in model.KINDS}
    outcomes = {kind: Counter() for kind in model.KINDS}
    probabilities = {kind: [] for kind in model.KINDS}
    deck_counts = Counter()
    episodes = []
    for row, receipt in zip(rows, receipts, strict=True):
        counts = Counter()
        for step in row['trace']:
            kind = step['kind']
            counts[kind] += 1
            if 'options' in step:
                choice = step['options'][step['selected']]
                outcome = choice['id']
                phases[kind].update(decisions=1, multiple_options=int(len(step['options']) > 1),
                                    same_as_argmax=int(outcome == step['greedy']))
                if 'probability' in step and len(step['options']) > 1:
                    probabilities[kind].append(step['probability'])
            else:
                choice = step
                outcome = str(step['choice']) if kind in ('turn', 'event') else kind
                phases[kind].update(decisions=1)
            if kind == 'turn':
                phases[kind].update(regular_training=int(0 <= choice['choice'] <= 4),
                                    speed_training=int(choice['choice'] == 0))
            if kind.startswith('shop_'):
                phases[kind].update(purchases=len(step['purchased']), visits_with_purchase=int(bool(step['purchased'])))
            outcomes[kind][str(outcome)] += 1
        deck_counts[' | '.join(f'{cid}@{level}' for cid, level in row['deck'])] += 1
        episodes.append({key: row[key] for key in ('seed', 'replicate', 'deck', 'pid', 'elapsed_seconds',
                         'terminal', 'opening', 'completed_utc')} | {'receipt': receipt, 'decisions': counts})
    for kind, bucket in phases.items():
        p = probabilities[kind]
        if p:
            bucket['mean_selected_probability_multi'] = fmean(p)
            bucket['min_selected_probability_multi'] = min(p)
    turn = phases['turn']
    return dict(episodes=episodes, phase_decisions=phases, chosen_ids=outcomes, decks=deck_counts,
                pids=sorted({row['pid'] for row in rows}), raw_sample_count=36 * len(rows),
                mean_raw_seconds=fmean(row['terminal']['mean_raw_seconds'] for row in rows),
                mean_display_stats={stat: fmean(row['terminal']['display_stats'][stat] for row in rows)
                                    for stat in timing.STATS},
                speed_share_regular_training=turn['speed_training'] / max(1, turn['regular_training']),
                speed_share_all_turn_decisions=turn['speed_training'] / max(1, turn['decisions']))


def effects(before, after, rows):
    """Compare scores at the same observed states using early/middle/late stops per episode."""
    report = {}
    for kind in model.KINDS:
        changed, centered_change, shift = 0, [], []
        for row in rows:
            eligible = [step for step in row['trace'] if step['kind'] == kind and len(step['options']) > 1]
            for index in sorted({0, len(eligible)//2, len(eligible)-1}) if eligible else ():
                options = eligible[index]['options']
                old = serve._rank_joint({'model': before}, kind, options)
                new = serve._rank_joint({'model': after}, kind, options)
                changed += old[0][0]['id'] != new[0][0]['id']
                by_id = {option['id']: score for option, score in old}
                delta = [score - by_id[option['id']] for option, score in new]
                shift.append(fmean(delta))
                centered_change.append(max(delta) - min(delta))
        require(centered_change and max(centered_change) > 0, f'No effective score update for {kind}')
        report[kind] = dict(states=len(shift), argmax_flips=changed, mean_common_score_shift=fmean(shift),
                            mean_relative_logit_change=fmean(centered_change), max_relative_logit_change=max(centered_change))
    return report


def compare_validation(coach, trial):
    old = coach['episodes']
    new = trial['episodes']
    require([row['seed'] for row in old] == [row['seed'] for row in new] == list(VALIDATION),
            'Different validation opening cohorts')
    require(all(a['opening']['rng_sha256'] == b['opening']['rng_sha256']
                and a['terminal']['opponents_sha256'] == b['terminal']['opponents_sha256']
                and [(s['seed'], s['gate']) for s in a['terminal']['samples']]
                == [(s['seed'], s['gate']) for s in b['terminal']['samples']]
                for a, b in zip(old, new, strict=True)), 'Different validation opening or race conditions')
    saved = [a['terminal']['mean_raw_seconds'] - b['terminal']['mean_raw_seconds']
             for a, b in zip(old, new, strict=True)]
    return dict(paired_seconds_saved=saved, mean_seconds_saved=fmean(saved),
                faster=sum(v > 0 for v in saved), tied=saved.count(0), slower=sum(v < 0 for v in saved))


def reward_update(weights, raw_rows, anchor, teacher_traces):
    groups = [row['seed'] for row in raw_rows]
    panels = [[s['raw_seconds'] for s in row['terminal']['samples']] for row in raw_rows]
    candidate, receipt = optim.joint_update(weights, [row['trace'] for row in raw_rows], panels,
        groups=groups, anchor_model=anchor, anchor_traces=teacher_traces, temperature=TEMPERATURE,
        prior_bonus=0.0, learning_rate=LEARNING_RATE, clip_norm=CLIP_NORM, anchor_learning_rate=ANCHOR_STEP)
    gradient = receipt['policy_gradient']
    require(gradient['shared_weight_delta_l2'] > 0 and candidate.prior_weight == 0,
            'The shared model did not receive a deployable terminal update')
    raw_returns = [-fmean(panel) for panel in panels]
    advantages = [value - fmean(other for j, (group, other) in enumerate(zip(groups, raw_returns, strict=True))
                               if j != i and group == groups[i]) for i, value in enumerate(raw_returns)]
    peak = max(map(abs, advantages))
    scale = math.sqrt(fmean(v*v for v in advantages)) if peak > 1e-6 else 1.0
    step_size = LEARNING_RATE / max(1, gradient['gradient_norm'] / CLIP_NORM)
    raw_norms = {}
    for kind, phase in gradient['phases'].items():
        # Before the warm-anchor step, positive RMS normalization and global
        # clipping only rescale the terminal gradient. Recover its head norm
        # from the measured parameter delta, allowing for rounding at that delta.
        raw = math.hypot(phase['bias_delta_l2'], phase['output_delta_l2']) * scale / step_size
        require(phase['decisions'] > 0 and math.isfinite(raw) and raw > 0,
                f'No raw terminal-reward gradient on {kind}')
        raw_norms[kind] = raw
    receipt.update(raw_leave_one_out_advantages=advantages, raw_head_gradient_l2_from_delta=raw_norms)
    return candidate, receipt


def checkpoint(name, weights):
    path = WORK / 'weights' / f'{name}.json'
    seal(path, model.serialize(weights).encode('utf-8'))
    loaded = model.load_model(path, expected_dimensions=actions.FEATURE_DIMS)
    require(loaded == weights and loaded.prior_weight == 0, 'Compatibility load differs from checkpoint')
    return path


def stage_message(name, path, validation):
    print(f'{utc()} {name} validation raw={validation["mean_raw_seconds"]:.6f} '
          f'speed_share={validation["speed_share_regular_training"]:.4f} '
          f'sha256={file_sha(path)}', flush=True)


def train(frozen, workers):
    _, space = restore_snapshot(frozen['snapshot'])
    pairs, teacher_seal = load_teacher(frozen, space)
    traces, labels = teacher_labels(pairs, space)
    metadata = dict(trainer='jc-joint-warm/v2', freeze_sha256=file_sha(WORK / 'freeze.json'),
                    teacher_manifest_sha256=teacher_seal['manifest_sha256'],
                    pool_active_sha256=frozen['protocol']['pool_active_sha256'])
    coach = summarize(*cohort('validation-coach', 'coach', VALIDATION, 1, None, frozen, workers))
    print(f'{utc()} teacher sealed; fitting pickable decisions in all six phases', flush=True)
    anchor, cloning = optim.behavior_clone(traces, dimensions=actions.FEATURE_DIMS, seed=108001,
        hidden_size=32, epochs=CE_EPOCHS, learning_rate=CE_STEP, metadata=dict(metadata, phase='imitation'))
    require(all(phase['after']['full']['cross_entropy'] < phase['before']['full']['cross_entropy']
                for phase in cloning['phases'].values()), 'Imitation failed to reduce each phase cross-entropy')
    path = checkpoint('imitation', anchor)
    imitation = summarize(*cohort('validation-imitation', 'validate', VALIDATION, 1, path, frozen, workers))
    imitation.update(checkpoint_sha256=file_sha(path), vs_original=compare_validation(coach, imitation))
    stage_message('imitation', path, imitation)
    weights = anchor
    batches = []
    for batch_number, seeds in enumerate(BATCHES, 1):
        prior_sha = file_sha(path)
        rows, receipts = cohort(f'rollout-{batch_number}', 'rollout', seeds, REPLICATES, path, frozen, workers)
        prior = weights
        weights, update = reward_update(prior, rows, anchor, traces)
        weights = replace(weights, metadata=dict(metadata, phase='joint', batch=batch_number, parent_sha256=prior_sha))
        path = checkpoint(f'batch-{batch_number}', weights)
        validation = summarize(*cohort(f'validation-{batch_number}', 'validate', VALIDATION, 1, path, frozen, workers))
        validation['vs_original'] = compare_validation(coach, validation)
        batches.append(dict(batch=batch_number, parent_sha256=prior_sha, checkpoint_sha256=file_sha(path),
                            update=update, effective_logit_changes=effects(prior, weights, rows),
                            rollout=summarize(rows, receipts), validation=validation))
        stage_message(f'batch-{batch_number}', path, validation)
    best = min(batches, key=lambda row: (row['validation']['mean_raw_seconds'], row['batch']))
    path = WORK / 'weights' / f'batch-{best["batch"]}.json'
    require(freeze() == frozen and file_sha(path) == best['checkpoint_sha256'],
            'Inputs or winning checkpoint drifted before publication')
    require(file_sha(Path(teacher_seal['path']) / 'manifest.json') == teacher_seal['manifest_sha256'],
            'Teacher manifest drifted before publication')
    report = dict(schema='jc-joint-training/v2', status='complete', training_pid=os.getpid(),
                  completed_utc=utc(), workers=workers, work_path=str(WORK), freeze=frozen,
                  freeze_sha256=metadata['freeze_sha256'], protocol=frozen['protocol'],
                  teacher=dict(teacher_seal, pairs=labels), cloning=cloning, original_validation=coach,
                  imitation_validation=imitation, reinforcement=batches, selected_batch=best['batch'],
                  release_sha256=best['checkpoint_sha256'], holdout_used_for_training_or_selection=False)
    pending = WORK / 'training-report.json'
    if pending.exists():
        # Resume an interrupted publication with its original completion receipt.
        previous = read(pending)
        for key in ('training_pid', 'completed_utc', 'workers'):
            report[key] = previous[key]
    seal(pending, wire(report) + b'\n')
    seal(RELEASE, path.read_bytes())
    seal(REPORT, pending.read_bytes())


def verify(frozen):
    report = read(REPORT)
    require(REPORT.read_bytes() == (WORK / 'training-report.json').read_bytes()
            and report['freeze'] == frozen and report['freeze_sha256'] == file_sha(WORK / 'freeze.json'),
            'Publication or frozen run does not match local receipts')
    _, space = restore_snapshot(frozen['snapshot'])
    pairs, teacher_seal = load_teacher(frozen, space)
    require(wire(dict(teacher_seal, pairs=teacher_labels(pairs, space)[1])) == wire(report['teacher']),
            'Teacher weighting or evidence differs')
    coach = summarize(*cohort('validation-coach', 'coach', VALIDATION, 1, None, frozen, 0, verify=True))
    require(wire(coach) == wire(report['original_validation']), 'Coach validation differs')
    path = WORK / 'weights' / 'imitation.json'
    imitation = summarize(*cohort('validation-imitation', 'validate', VALIDATION, 1, path, frozen, 0, verify=True))
    imitation.update(checkpoint_sha256=file_sha(path), vs_original=compare_validation(coach, imitation))
    require(wire(imitation) == wire(report['imitation_validation']), 'Imitation validation differs')
    require(len(report['reinforcement']) == len(BATCHES), 'Incomplete reinforcement report')
    for batch, seeds in zip(report['reinforcement'], BATCHES, strict=True):
        number = batch['batch']
        require(file_sha(path) == batch['parent_sha256'], f'Wrong parent for batch {number}')
        rollouts = summarize(*cohort(f'rollout-{number}', 'rollout', seeds, REPLICATES, path, frozen, 0, verify=True))
        require(wire(rollouts) == wire(batch['rollout']), f'Rollout summary differs for batch {number}')
        path = WORK / 'weights' / f'batch-{number}.json'
        require(file_sha(path) == batch['checkpoint_sha256'], f'Wrong checkpoint for batch {number}')
        validation = summarize(*cohort(f'validation-{number}', 'validate', VALIDATION, 1, path, frozen, 0, verify=True))
        validation['vs_original'] = compare_validation(coach, validation)
        require(wire(validation) == wire(batch['validation']), f'Validation differs for batch {number}')
    best = min(report['reinforcement'], key=lambda batch: (batch['validation']['mean_raw_seconds'], batch['batch']))
    released = model.load_model(RELEASE, expected_dimensions=actions.FEATURE_DIMS)
    require(released.prior_weight == 0 and released.metadata['batch'] == best['batch'] == report['selected_batch']
            and file_sha(RELEASE) == report['release_sha256'] == best['checkpoint_sha256'], 'Release selection differs')
    print(wire(dict(verification='passed', pid=os.getpid(), release_sha256=file_sha(RELEASE),
                    training_report_sha256=file_sha(REPORT), selected_batch=best['batch'])).decode(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('coach', 'train', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with RoomOwner(WORK):
        frozen = freeze()
        print(f'{utc()} stage={args.stage} pid={os.getpid()} workers={args.workers} work={WORK} '
              f'freeze_sha256={file_sha(WORK / "freeze.json")}', flush=True)
        if args.stage == 'coach':
            summarize(*cohort('validation-coach', 'coach', VALIDATION, 1, None, frozen, args.workers))
        elif args.stage == 'train':
            require(not REPORT.exists(), 'Training report is already sealed; use verify')
            train(frozen, args.workers)
            verify(frozen)
        else:
            verify(frozen)


if __name__ == '__main__':
    main()
