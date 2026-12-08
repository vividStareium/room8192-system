"""Paired, offline Japan Cup holdout for the frozen 128-capacity joint policy."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True

import evaluate_jc_joint_v2 as prior_eval

evidence = prior_eval.evidence
prior = prior_eval.prior
require = evidence.require
ROOT = prior_eval.ROOT
ANCESTOR = 'a9e7efc10f86828ec114bf1ac53403261dcffc7b'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-joint-v3' / 'evaluation'
REPORT = ROOT / 'models/island-jc-joint-v3-128-evaluation.json'
RELEASE = ROOT / 'models/island-jc-joint-v3-128.json'
TRAINING = ROOT / 'models/island-jc-joint-v3-128-training.json'
SEEDS = tuple(range(109900, 109916))
CAPACITY = 128
OLD_REPORT_SHA = '47f73bff60896f0dbd434dce72f5e3371bb22cb98f3f413b2de683c14373bda1'
OLD_HELPERS = {
    'evaluate_jc_joint_v2.py': '1a2bb03ea8301c94d09b3050a250c55ff9f21a5718b34d035fc8c465b4594fc1',
    'evaluate_jc_mixed_flow.py': '24191a9a1cdb0a5511d2f561537e89fdaa1695403852dbae3cb0a08be9967459',
}


def source_reference():
    check = subprocess.run(['git', 'merge-base', '--is-ancestor', ANCESTOR, 'HEAD'],
                           cwd=ROOT, capture_output=True, check=False)
    require(check.returncode == 0, f'HEAD does not descend from {ANCESTOR}')
    prior_eval.verify_ancestry()
    require(evidence.files_sha(OLD_HELPERS) == OLD_HELPERS, 'baseline evaluator or evidence tool drift')
    raw = (ROOT / 'models/island-jc-joint-v2-evaluation.json').read_bytes()
    require(prior.cup.digest(raw) == OLD_REPORT_SHA, 'the old baseline source receipt changed')
    return json.loads(raw)


def baseline_protocol(reference):
    old = reference['protocol']
    pool = old['pool']
    prefs = prior_eval.expanded.PoolPreferences()
    pin = pool['source_file_sha256']
    require(evidence.file_sha(prefs.path) == pin, 'revision 5 pool source hash mismatch')
    live = prefs.read()
    snap = prior_eval.snapshot_from_rows(pool['settings'])
    require(live.revision == snap.revision and live.settings == snap.settings
            and evidence.file_sha(prefs.path) == pin
            and pool['active'] == [list(pair) for pair in sorted(snap.active())]
            and evidence.digest(pool['active']) == prior_eval.FROZEN_POOL_SHA256,
            'revision 5 pool snapshot differs from its pinned settings')
    require(old['race_seeds'] == list(prior_eval.timing.SEEDS)
            and old['gates'] == list(prior.cup.EXPECTED_GATES)
            and old['gate_sha256'] == prior_eval.timing.GATE_SHA, 'race panel drifted')
    plan = dict(old, schema='jc-joint-evaluation/v3-128', lease='JC128-EVAL',
                git_ancestor=ANCESTOR, opening_seeds=list(SEEDS), capacity=CAPACITY,
                joint='Frozen v3 through the deterministic training validation service and runner',
                endpoint='Baseline minus v3 mean raw player crossing seconds within each opening',
                raw_count=2 * len(SEEDS) * len(old['race_seeds']), old_source_report_sha256=OLD_REPORT_SHA,
                old_source_baseline_key=reference['baseline_key'])
    prior_eval.frozen(WORK / 'protocol.json', plan)
    return plan


def baseline_contract(plan, reference, *, running=False):
    old = reference['baseline_freeze']
    require(evidence.files_sha(old['baseline_files']) == old['baseline_files'],
            'a source file differs from the old six-card baseline')
    require(prior.checked_timer() == old['timer'], 'timer differs from the old baseline')
    require(not running or sys.version == old['python'], 'computation must use the old baseline Python')
    data = dict(old, protocol_sha256=evidence.digest(plan), evidence_files=OLD_HELPERS)
    prior_eval.frozen(WORK / 'baseline-contract.json', data)
    return evidence.digest(data), data


def load_v3(train, release_sha):
    require(evidence.file_sha(RELEASE) == release_sha, 'frozen v3 checkpoint SHA mismatch')
    weights = train.load_model(RELEASE)
    require(weights.hidden_size == CAPACITY and evidence.file_sha(RELEASE) == release_sha,
            'release changed during load or capacity differs from 128')
    return weights


def verify_training_cohort(train, cohort, stages, train_dir, checkpoint_sha, freeze_sha):
    episodes = cohort['episodes']
    manifest_shas = {}
    material = []
    for name, jobs, manifest in stages:
        manifest_path = train_dir / name / 'cohort.json'
        require(train.read(manifest_path) == manifest and len(jobs) == len(manifest['receipts']),
                f'incomplete or changed training manifest: {name}')
        manifest_shas[name] = evidence.file_sha(manifest_path)
        material.extend((name, job, receipt) for job, receipt in zip(jobs, manifest['receipts'], strict=True))
    require(len(episodes) == len(material), f'incomplete trainer cohort {list(manifest_shas)}')
    finished = []
    for row, (name, job, receipt) in zip(episodes, material, strict=True):
        path = f'{name}/{job["seed"]}-{job["arm"]}.json.gz'
        require(row['seed'] == job['seed'] and train.wire(row['job']) == train.wire(job)
                and receipt['path'] == path and evidence.file_sha(train_dir / path) == receipt['sha256'],
                f'training receipt differs: {path}')
        sealed = train.read(train_dir / path)
        require(sealed['checkpoint_sha256'] == checkpoint_sha and sealed['freeze_sha256'] == freeze_sha
                and all(sealed[k] == row[k] for k in ('seed', 'job', 'opening', 'terminal', 'deck')),
                f'training report disagrees with actual receipt: {path}')
        panel = row['terminal']
        train.verify_panel(panel)
        if panel['status'] == 'ok':
            require([sample['gate'] for sample in panel['samples']] == prior.cup.EXPECTED_GATES,
                    'training used a different ordered gate table')
            finished.append(panel['mean_raw_seconds'])
    require(cohort['completed'] == len(finished) and cohort['eliminated'] == len(material) - len(finished)
            and cohort['raw_samples'] == 36 * len(finished)
            and cohort['mean_raw_seconds'] == (fmean(finished) if finished else None),
            f'training cohort totals differ: {list(manifest_shas)}')
    require(len({row['opening']['episode_id'] for row in episodes}) == len(episodes),
            'training cohort reused an episode identity')
    return dict(manifest_sha256=manifest_shas, receipts=len(material), completed=len(finished),
                raw_samples=cohort['raw_samples'], actual_openings=sorted({row['seed'] for row in episodes}),
                worker_pids=sorted({row['pid'] for row in episodes}))


def release_contract(plan, baseline_key, release_sha, train_dir):
    require(RELEASE.is_file() and TRAINING.is_file(), 'the frozen v3 checkpoint and complete training report are required')
    import train_jc_joint_v3 as train
    from numpy import __version__ as numpy_version

    report_bytes = TRAINING.read_bytes()
    training = json.loads(report_bytes)
    freeze = training['freeze']
    freeze_path = train_dir / 'freeze.json'
    source = evidence.file_sha(Path(train.__file__))
    require(training['schema'] == 'jc-joint-training/v3-128' and training['status'] == 'complete'
            and training['release_sha256'] == release_sha
            and training['holdout_used_for_training_or_selection'] is False and freeze['holdout_used'] is False
            and freeze_path.read_bytes() == train.wire(freeze)
            and evidence.file_sha(freeze_path) == training['freeze_sha256']
            and training['source_sha256'] == source == freeze['sources']['files']['train_jc_joint_v3.py'],
            'the exact release, trainer and frozen source manifest have not been attested')
    require(freeze['base'] == ANCESTOR and freeze['hidden_size'] == CAPACITY
            and freeze['python'] == sys.version and freeze['numpy'] == numpy_version
            and freeze['race_seeds'] == plan['race_seeds'] and freeze['gate_sha256'] == plan['gate_sha256'],
            'planner, capacity, Python/NumPy or race panel differs from training')
    pool = plan['pool']
    require(freeze['pool'] == dict(revision=pool['revision'], preferences_sha256=pool['source_file_sha256'],
                                   settings=pool['settings'], active=pool['active']),
            'training used a different pool revision, preferences file or enabled cards')
    teacher = freeze['teacher']
    validation = freeze['validation']
    reinforcement = freeze['reinforcement']
    reserve = freeze['reserve']
    all_rl = [seed for batch in reinforcement + reserve for seed in batch]
    all_used = teacher + validation + all_rl
    require(teacher == list(range(109100, 109116)) == list(train.TEACHER)
            and validation == list(range(109500, 109508)) == list(train.VALIDATION)
            and len(reinforcement) == 3 and reinforcement == [list(batch) for batch in train.OPENINGS]
            and len(reserve) == 3 and reserve == [list(batch) for batch in train.RESERVE_OPENINGS]
            and all(109200 <= seed <= 109399 for seed in all_rl)
            and len(set(all_used)) == len(all_used) and set(SEEDS).isdisjoint(all_used),
            'executed training cohorts disagree with the frozen schedule or touch holdout')
    source_files = freeze['sources']['files']
    common_sources = {
        'train_jc_joint_v3.py', 'practice_room/advisor/jc_joint_v3_state.py',
        'practice_room/advisor/jc_joint_v3_shop.py', 'practice_room/advisor/jc_joint_v3_model.py',
        'practice_room/advisor/jc_coach_runner.py', 'practice_room/japan_cup/timing.py', 'serve.py',
    }
    require(common_sources <= source_files.keys() and evidence.files_sha(source_files) == source_files,
            'the trainer manifest omits a common dependency or a source changed')
    with patch.object(train, 'WORK', train_dir):
        teacher_origin = train.teacher_collection_provenance(freeze['sources'], freeze['pool'])
    require(teacher_origin == freeze['teacher_collection'], 'teacher collection provenance differs from its freeze')
    weights = load_v3(train, release_sha)
    require(weights.feature_schema == freeze['feature_schema']
            and train.wire(weights.card_fields.copy()) == train.wire(freeze['card_fields']),
            'released model does not match the frozen feature layout')
    space = train.team_space(freeze['pool'])
    valid_jobs = train.make_jobs('greedy', space)
    freeze_sha = training['freeze_sha256']

    def check(cohort, name, jobs, checkpoint_sha, reserve_stage=None, origin_sha=freeze_sha):
        stages = [(name, jobs, cohort['manifest'])]
        if reserve_stage is not None:
            stages.append(reserve_stage)
        return verify_training_cohort(train, cohort, stages, train_dir, checkpoint_sha, origin_sha)

    parent = training['warm']['checkpoint_sha256']
    warm_path = train_dir / 'weights' / 'warm.json'
    require(evidence.file_sha(warm_path) == parent, 'warm checkpoint hash differs')
    teacher_sha = teacher_origin['freeze_sha256'] if teacher_origin else freeze_sha
    proofs = {
        'teacher': check(training['teacher'], 'teacher', train.make_jobs('teacher', space), None,
                         origin_sha=teacher_sha),
        'validation-warm': check(training['warm']['validation'], 'validation-warm', valid_jobs, parent),
    }
    batches = training['reinforcement']
    require([b['batch'] for b in batches] == [1, 2, 3], 'missing reinforcement checkpoint or validation')
    for index, batch in enumerate(batches, 1):
        stage = f'batch-{index}'
        require(batch['parent_sha256'] == parent
                and batch['checkpoint_sha256'] == evidence.file_sha(train_dir / 'weights' / f'{stage}.json'),
                'reinforcement checkpoint chain differs')
        rollout = f'rollout-{stage}'
        greedy = f'validation-{stage}'
        reserve_manifest = batch['rollout']['reserve_manifest']
        reserve_stage = None if reserve_manifest is None else (
            f'{rollout}-reserve', train.make_jobs('rollout', space, index-1, reserve=True), reserve_manifest)
        proofs[rollout] = check(batch['rollout'], rollout, train.make_jobs('rollout', space, index-1),
                                parent, reserve_stage)
        parent = batch['checkpoint_sha256']
        proofs[greedy] = check(batch['validation'], greedy, valid_jobs, parent)
    eligible = [batch for batch in batches if batch['validation']['eliminated'] == 0]
    require(bool(eligible), 'no eligible frozen reinforcement checkpoint')
    winner = min(eligible, key=lambda batch: (batch['validation']['mean_raw_seconds'], batch['batch']))
    require(winner['batch'] == training['selected_batch'] and winner['checkpoint_sha256'] == release_sha
            and TRAINING.read_bytes() == report_bytes, 'release differs from the frozen validation selection')
    ui = ROOT / 'serve.py'
    defaults = ui.read_text(encoding='utf-8')
    default_model = 'models/island-jc-joint-v1.json'
    require("_JC_JOINT_PATH = _ADVISOR_PATH.with_name('island-jc-joint-v1.json')" in defaults
            and "_JC_JOINT_RELEASE_SHA256 = '" + prior_eval.PINNED[default_model] + "'" in defaults
            and 'island-jc-joint-v3-128' not in defaults, 'the pinned UI default model mapping changed')
    data = dict(release_sha256=release_sha, training_report_sha256=prior.cup.digest(report_bytes),
                baseline_key=baseline_key, evaluator_sha256=evidence.file_sha(Path(__file__)),
                training_freeze_sha256=training['freeze_sha256'], training_source_sha256=source,
                training_work=str(train_dir),
                sources=freeze['sources'], selected_batch=winner['batch'], feature_schema=weights.feature_schema,
                capacity=CAPACITY, python=sys.version, numpy=numpy_version, training_cohorts=proofs,
                teacher_collection_origin=teacher_origin, teacher_receipt_freeze_sha256=teacher_sha,
                training_openings=dict(teacher=teacher, validation=validation, reinforcement=reinforcement,
                                       eligible_reserve=reserve),
                holdout_used_for_training_or_selection=False,
                evaluation_entry='train_jc_joint_v3.play_episode',
                decision_entry='train_jc_joint_v3.rank_step -> jc_joint_v3_model.rank',
                learning_validation_entry='train_jc_joint_v3.spawn_episode (greedy) -> play_episode',
                shop_entry='train_jc_joint_v3.apply_step -> jc_joint_v3_shop.apply -> Practice.buy_skill',
                offline_experimental_entry=True, default_ui_model=default_model,
                default_ui_model_sha256=prior_eval.PINNED[default_model], serve_sha256=evidence.file_sha(ui))
    prior_eval.frozen(WORK / 'release-contract.json', data)
    return evidence.digest(data), data


def collect_joint(key, release, plan, workers, *, verify_only):
    missing = [seed for seed in SEEDS if not (prior_eval.folder_for('joint', key, seed) / 'receipt.json').is_file()]
    require(not (verify_only and missing), 'joint receipts are incomplete')
    if missing:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(execute_joint, seed, key, release['release_sha256'], plan['pool']['settings']): seed
                    for seed in missing}
            for i, job in enumerate(as_completed(jobs), 1):
                print(f'{evidence.now()} {i}/{len(jobs)} arm=joint seed={jobs[job]} worker_pid={job.result()}', flush=True)
    return [prior_eval.read_episode('joint', key, seed) for seed in SEEDS]


def verify_race_panel(row, plan, scenario):
    clock = row['timing']
    require(evidence.scenario(row) == scenario, 'race conditions, synthetic opponents or engine changed')
    preset = clock['preset']
    require((preset['name'], preset['weather'], preset['going'], preset['style']) == ('日本杯', '晴', '良', '先行'),
            'unexpected Japan Cup conditions')
    schedule = []
    for seed, gate, sample, seat in zip(plan['race_seeds'], plan['gates'], clock['samples'],
                                        preset['gate_schedule'], strict=True):
        entry = dict(seed=seed, player_id='chrono-genesis', player_index=gate-1, gate_number=gate,
                     horse_number=gate, frame_number=prior_eval.timing.FRAMES[gate-1],
                     opponent_horse_numbers=[n for n in range(1, 19) if n != gate])
        require(seat == entry and all(sample[k] == value for k, value in entry.items()),
                f'{row["arm"]}/{row["seed"]}: race seat or opponent order changed for race {seed}')
        require((sample['rank'] == 1) == (sample['winner_number'] == gate), 'winner and player rank disagree')
        schedule.append(entry)
    return schedule


def arm_outcome(row):
    return dict(mean_raw_seconds=row['timing']['mean_raw_seconds'],
                wins=sum(sample['rank'] == 1 for sample in row['timing']['samples']),
                deck=row['opening']['deck'], display_stats=row['timing']['export']['display_stats'],
                skills=row['timing']['export']['learned_skills'], points_remaining=row['skill_points'])


def summarize_pairs(pairs):
    by_arm = {arm: [p[arm] for p in pairs] for arm in ('baseline', 'joint')}
    panels = {arm: [arm_outcome(row) for row in rows] for arm, rows in by_arm.items()}
    diffs = [p['comparison']['baseline_minus_v3_raw_seconds'] for p in pairs]
    replaced = [p['comparison'] for p in pairs if p['comparison']['deck_changed']]
    return dict(
        prior.paired(diffs), paired_seconds_saved=diffs,
        sign_convention='baseline minus v3 raw seconds; positive means v3 is faster',
        arms={arm: dict(mean_raw_seconds=fmean(out['mean_raw_seconds'] for out in outcomes),
                       japan_cup_wins=sum(out['wins'] for out in outcomes),
                       display_stat_means={stat: fmean(out['display_stats'][stat] for out in outcomes)
                                           for stat in prior_eval.timing.STATS},
                       decks=[dict(deck=json.loads(deck), openings=count) for deck, count in
                              Counter(json.dumps(out['deck'], sort_keys=True) for out in outcomes).items()])
              for arm, outcomes in panels.items()},
        v3_minus_baseline_mean_display_stats={
            stat: fmean(p['comparison']['v3_minus_baseline_display_stats'][stat] for p in pairs)
            for stat in prior_eval.timing.STATS},
        replacement=dict(openings=len(replaced),
                         **prior.paired([p['baseline_minus_v3_raw_seconds'] for p in replaced]),
                         more_race_wins=sum(p['v3_minus_baseline_wins'] > 0 for p in replaced),
                         same_race_wins=sum(p['v3_minus_baseline_wins'] == 0 for p in replaced),
                         fewer_race_wins=sum(p['v3_minus_baseline_wins'] < 0 for p in replaced),
                         openings_with_post_init_rng_change=sum(p['opening']['rng_changed'] for p in replaced),
                         openings_with_initial_stats_change=sum(p['opening']['stats_changed'] for p in replaced),
                         openings_with_initial_positions_change=sum(p['opening']['positions_changed'] for p in replaced)),
        purchase_changes={name: sum(p['comparison']['purchases'][name] for p in pairs)
                          for name in ('v3_mid_visits_with_purchase', 'v3_mid_purchase_count',
                                       'final_purchase_sequence_changed', 'final_purchase_set_changed',
                                       'finished_skill_set_changed')})


def compare_pair(control, treatment, v3_shops):
    baseline = arm_outcome(control)
    joint = arm_outcome(treatment)
    original = control['audit']['final_shop']
    original_steps = [[step['name'], step['cost']] for step in original['steps']]
    mid = [shop for shop in v3_shops if shop['kind'] == 'shop_mid']
    final = next(shop for shop in v3_shops if shop['kind'] == 'shop_final')
    final_steps = final['steps']
    left, right = control['opening'], treatment['opening']
    deck_changed = baseline['deck'] != joint['deck']
    left_fields, right_fields = left['state_fields_sha256'], right['state_fields_sha256']
    history_keys = {'_effect_event_history', 'effect_event_history'}
    opening_diff = sorted(field for field in (left_fields.keys() | right_fields.keys()) - history_keys
                          if left_fields.get(field) != right_fields.get(field))
    require(left['seed'] == right['seed'], 'opening seeds differ within the pair')
    require(deck_changed or (left['rng_sha256'] == right['rng_sha256'] and not opening_diff),
            'same seed and ordered deck failed to reproduce the opening')
    opening = {arm: dict(rng_sha256=row['rng_sha256'], full_state_sha256=row['full_state_sha256'],
                         content_identity=row['content_identity'], stats=row['visible']['stats'],
                         positions=row['visible']['positions'])
               for arm, row in (('baseline', left), ('v3', right))}
    opening.update(rng_changed=left['rng_sha256'] != right['rng_sha256'], changed_state_fields=opening_diff,
                   raw_history_fingerprint_changed=any(left_fields.get(k) != right_fields.get(k) for k in history_keys),
                   stats_changed=opening['baseline']['stats'] != opening['v3']['stats'],
                   positions_changed=opening['baseline']['positions'] != opening['v3']['positions'])
    return dict(
        baseline_minus_v3_raw_seconds=baseline['mean_raw_seconds'] - joint['mean_raw_seconds'],
        v3_minus_baseline_wins=joint['wins'] - baseline['wins'],
        deck_changed=deck_changed, opening=opening,
        v3_minus_baseline_display_stats={stat: joint['display_stats'][stat] - baseline['display_stats'][stat]
                                         for stat in prior_eval.timing.STATS},
        purchases=dict(baseline_final_steps=original_steps, v3_final_steps=final_steps, v3_mid=mid,
                       v3_mid_visits_with_purchase=sum(bool(shop['steps']) for shop in mid),
                       v3_mid_purchase_count=sum(len(shop['steps']) for shop in mid),
                       final_purchase_sequence_changed=original_steps != final_steps,
                       final_purchase_set_changed={n for n, _ in original_steps} != {n for n, _ in final_steps},
                       finished_skill_set_changed=set(baseline['skills']) != set(joint['skills']),
                       v3_minus_baseline_spent=(sum(cost for shop in v3_shops for _, cost in shop['steps'])
                                               - sum(cost for _, cost in original_steps))))


def compact_trace(trace):
    rows = []
    for step in trace:
        options = step['options']
        ids = [option['id'] for option in options]
        logits = step['logits']
        index = step['selected']
        require(len(ids) == len(logits) and all(math.isfinite(value) for value in logits)
                and len(set(map(str, ids))) == len(ids) and 0 <= index < len(ids)
                and ids[index] == step['greedy']
                and index == min(range(len(ids)), key=lambda i: (-logits[i], str(ids[i])))
                and 'probabilities' not in step and 'temperature' not in step,
                'common runner trace is not a complete deterministic greedy decision')
        chosen = options[index]['choice']
        row = dict(kind=step['kind'], turn=step['turn'], selected_id=ids[index], score=logits[index],
                   candidates=[dict(id=ident, score=score) for ident, score in zip(ids, logits, strict=True)])
        if step['kind'] == 'deck':
            row.update(prefix=step['prefix'], choice=chosen)
        else:
            require(step['choice'] == chosen, 'executed choice disagrees with the selected option')
            row.update(serial=step['serial'], choice=chosen, executed=step['executed'])
        rows.append(row)
    return rows


def match_training_clock(terminal, clock):
    require(terminal['status'] == 'ok' and terminal['native_calls'] == 1
            and terminal['gates_sha256'] == clock['preset']['gate_schedule_sha256']
            and terminal['opponents_sha256'] == clock['preset']['opponents_sha256']
            and terminal['mean_raw_seconds'] == clock['mean_raw_seconds']
            and all(terminal[key] == clock['export'][key] for key in
                    ('display_stats', 'aptitudes', 'learned_skills', 'native_input_sha256'))
            and [(r['seed'], r['gate'], r['raw_seconds'], r['rank']) for r in terminal['samples']]
            == [(s['seed'], s['gate_number'], s['raw_seconds'], s['rank']) for s in clock['samples']],
            'the full timing receipt disagrees with the common validation runner')


def execute_joint(seed, key, release_sha, pool_rows):
    import train_jc_joint_v3 as train

    folder = prior_eval.folder_for('joint', key, seed)
    folder.mkdir(parents=True, exist_ok=True)
    weights = load_v3(train, release_sha)
    space = prior_eval.expanded.active_team_space(prior_eval.snapshot_from_rows(pool_rows))
    snapshots = {}
    apply_step = train.apply_step

    def observe_choice(ep, stop, choice):
        if stop.kind in train.SHOPS and stop.serial not in snapshots:
            name = f'shop-{stop.serial}.json'
            pin = prior.planning.save_snapshot(folder / name, ep.game, f'planning-{seed}')
            snapshots[stop.serial] = dict(filename=name, sha256=pin, handled_mid=sorted(ep.handled_mid),
                                          state_sha256=evidence.full_state_digest(ep.game),
                                          rng_sha256=evidence.digest(ep.game.rng.getstate()))
        return apply_step(ep, stop, choice)

    # The common runner owns every decision. The evaluator only saves the first
    # pre-action state of each shop window for later independent receipt replay.
    with patch.object(train, 'apply_step', observe_choice):
        episode = train.play_episode(seed, weights, space, include_trace=True, include_game=True)
    if episode['terminal']['status'] != 'ok':
        prior_eval.frozen(folder / 'unfinished.json', dict(seed=seed, model_sha256=release_sha,
                          terminal=episode['terminal'], worker_pid=os.getpid()))
        raise ValueError(f'joint/{seed}: no finished product; a valid 36-race panel cannot be assigned')
    game, clock = episode['game'], episode['timing']
    opening_game = episode['opening_game']
    opening = prior_eval.save_opening(opening_game, seed, folder)
    require(episode['seed'] == seed and evidence.deck_rows(game) == opening['deck']
            == clock['export']['deck'] == [dict(card_id=card, level=level) for card, level in episode['deck']],
            'the shared runner deck and actual Practice slots disagree')
    runner_opening = episode['opening']
    require(runner_opening['episode_id'] == game._effect_event_history['episode_id']
            and opening['episode_id'] in (None, runner_opening['episode_id'])
            and runner_opening['rng_sha256'] == train.digest(train.wire(opening_game.rng.getstate()))
            and runner_opening['stats'] == opening_game.display_stats
            and runner_opening['aptitudes'] == dict(opening_game.aptitudes)
            and runner_opening['hp'] == opening_game.hp
            and episode['terminal']['points_remaining'] == game.skill_pt, 'common runner state differs')
    evidence.validate_clock(clock)
    match_training_clock(episode['terminal'], clock)
    terminal_sha = prior.planning.save_snapshot(folder / 'terminal.json', game, f'planning-{seed}')
    audit = dict(trace=compact_trace(episode['trace']), model_sha256=release_sha,
                 shop_snapshots={str(k): v for k, v in snapshots.items()},
                 common_runner_opening=runner_opening, common_runner_terminal=episode['terminal'],
                 decision_counts=episode['decision_counts'])
    record = dict(seed=seed, arm='joint', worker_pid=os.getpid(), opening=opening,
                  terminal_snapshot_sha256=terminal_sha, terminal_state_sha256=evidence.full_state_digest(game),
                  career=evidence.terminal(game), skill_points=game.skill_pt, audit=audit, timing=clock)
    evidence.write_record(folder, key, record)
    return os.getpid()


def verify_shop_trace(treatment, joint_key):
    from practice_room.advisor import jc_coach_runner as runner, jc_joint_v3_shop as shop
    from practice_room.advisor.jc_joint_actions import final_slots

    seed = treatment['seed']
    folder = prior_eval.folder_for('joint', joint_key, seed)
    audit = treatment['audit']
    trace = audit['trace']
    deck = treatment['opening']['deck']
    deck_steps, career = trace[:5], trace[5:]
    require(Counter(row['kind'] for row in trace) == audit['decision_counts'], 'decision counts differ from common runner')
    prefix = [list(prior_eval.LOCKED_CARD)]
    for row in deck_steps:
        require(row['kind'] == 'deck' and row['turn'] == 0 and row['prefix'] == prefix,
                'deck decision prefix differs from the locked-card path')
        prefix = [*prefix, row['choice']]
    require(list(final_slots(tuple(tuple(pair) for pair in prefix))) ==
            [(row['card_id'], row['level']) for row in deck], 'final deck differs from the five logged choices')
    windows = []
    to_verify = dict(audit['shop_snapshots'])
    serial = 0
    handled = set()
    current_shop = None
    for row in career:
        kind = row['kind']
        require(row['serial'] == serial and kind in runner.KINDS, 'career stop kind or serial differs')
        if kind not in shop.SHOP_KINDS:
            require(current_shop is None, 'left a shop without closing it')
            choice, executed = row['choice'], row['executed']
            if kind == 'facility':
                require(choice['finish'] is True and executed['finish'] is True
                        and evidence.action_value(kind, choice) == evidence.action_value(kind, executed),
                        'committed facility queue differs')
            else:
                require(choice == executed, 'committed ordinary action differs')
            serial += 1
            continue
        if current_shop is None:
            snapshot = to_verify.pop(str(serial))
            require(snapshot['filename'] == f'shop-{serial}.json'
                    and evidence.file_sha(folder / snapshot['filename']) == snapshot['sha256']
                    and snapshot['handled_mid'] == sorted(handled), 'shop snapshot or visit ledger changed')
            game = evidence.load_snapshot(folder, snapshot['filename'], seed, deck)
            require(evidence.full_state_digest(game) == snapshot['state_sha256']
                    and evidence.digest(game.rng.getstate()) == snapshot['rng_sha256'],
                    'restored shop fork differs from the observed state or RNG')
            replay = runner.resume_episode(game, pool=True, handled_mid=handled)
            replay.serial = serial
            stop = runner.next_stop(replay)
            current_shop = dict(kind=kind, turn=stop.turn, serial=serial, steps=[], primitives=[])
            windows.append(current_shop)
        require((stop.kind, stop.turn, stop.serial) == (kind, row['turn'], serial), 'shop stop is no longer legal')
        points_before, count = game.skill_pt, len(game.skills)
        choice = row['choice']
        left = shop.apply(replay, stop, choice)
        purchased = game.skills[count:]
        observed = dict(left=left, purchased=purchased, points_before=points_before, points_after=game.skill_pt)
        require(row['executed'] == observed
                and purchased == ([] if left else [choice['name']])
                and points_before - game.skill_pt == choice['cost'], 'shop primitive or point delta differs on replay')
        current_shop['primitives'].append(dict(choice=choice, actual=observed))
        if left:
            require(choice['action'] == ('wait' if kind == 'shop_mid' else 'finish'), 'shop exit action differs')
            serial += 1
            current_shop = None
            if kind == 'shop_mid':
                handled.add(stop.turn)
            else:
                require(prior_eval.timing.is_finished_product(game)
                        and game._effect_event_history['episode_id'] == audit['common_runner_opening']['episode_id']
                        and evidence.full_state_digest(game) == treatment['terminal_state_sha256'],
                        'replayed final shop did not yield the saved product')
        else:
            require(choice['action'] == 'buy', 'shop did not commit a single purchase')
            current_shop['steps'].append([choice['name'], choice['cost']])
    require(not to_verify and handled == set(runner.MID_SHOP_TURNS)
            and career[-1]['kind'] == 'shop_final' and career[-1]['executed']['left']
            and [w['kind'] for w in windows] == ['shop_mid'] * len(handled) + ['shop_final'],
            'finished episode has incomplete or duplicate shopping evidence')
    return windows


def pair_report(plan, reference, key, baseline_freeze, baseline, baseline_proof, joint_key, release, joint):
    import train_jc_joint_v3 as train

    require([row['seed'] for row in baseline] == [row['seed'] for row in joint] == list(SEEDS),
            'the 16 predetermined opening pairs are incomplete')
    scenario = reference['same_race_scenario']
    ids = {row['episode_id'] for row in baseline_proof['material']}
    actual_joint_ids = set()
    require(len(ids) == len(SEEDS), 'duplicate baseline episode identity')
    pool = prior_eval.snapshot_from_rows(plan['pool']['settings'])
    space = prior_eval.expanded.active_team_space(pool)
    pairs = []
    for control, treatment, control_material in zip(baseline, joint, baseline_proof['material'], strict=True):
        verify_race_panel(control, plan, scenario)
        verify_race_panel(treatment, plan, scenario)
        audit = treatment['audit']
        require(audit['model_sha256'] == release['release_sha256'], 'treatment uses a different model')
        train.check_deck(tuple((row['card_id'], row['level']) for row in treatment['opening']['deck']), space)
        match_training_clock(audit['common_runner_terminal'], treatment['timing'])
        material = prior_eval.validate_product(treatment, 'joint', joint_key)
        require(material['episode_id'] not in ids, 'reused treatment episode identity')
        ids.add(material['episode_id'])
        actual_id = audit['common_runner_opening']['episode_id']
        require(actual_id not in actual_joint_ids, 'common runner reused a career identity')
        actual_joint_ids.add(actual_id)
        material['common_runner_episode_id'] = actual_id
        shops = verify_shop_trace(treatment, joint_key)
        pairs.append(dict(seed=control['seed'], baseline=control, joint=treatment,
                          material=dict(baseline=control_material, joint=material),
                          comparison=compare_pair(control, treatment, shops)))
    count = sum(len(row['timing']['samples']) for row in (*baseline, *joint))
    require(count == plan['raw_count'] == 1152, 'raw race panel is incomplete')
    return dict(schema=plan['schema'], status='complete', protocol=plan, baseline_key=key,
                baseline_freeze=baseline_freeze, joint_key=joint_key, joint_freeze=release,
                baseline_receipt_sha256=evidence.file_sha(WORK / 'baseline-complete.json'),
                same_race_scenario=scenario, verified_gate_table=scenario['preset']['gate_schedule'],
                pairing_interpretation=('Each ordered deck independently reproduces its opening for the same integer seed. '
                                        'Deck-specific post-construction RNG and visible state can differ. '
                                        'The race panel is identical; card and policy changes are evaluated jointly.'),
                summary=summarize_pairs(pairs), raw_sample_count=count, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('baseline', 'verify-baseline', 'run', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--release-sha256', help='SHA-256 of the frozen 128-wide checkpoint')
    parser.add_argument('--trainer-work', type=Path, help='read-only directory containing frozen training receipts')
    args = parser.parse_args()
    is_joint = args.stage in ('run', 'verify')
    if is_joint and re.fullmatch(r'[0-9a-f]{64}', args.release_sha256 or '') is None:
        parser.error('run and verify require the exact lowercase --release-sha256')
    if not is_joint and (args.release_sha256 or args.trainer_work):
        parser.error('training artifacts are only required by the joint stages')
    prior_eval.WORK = WORK
    prior_eval.SEEDS = SEEDS
    prior_eval.REPORT = REPORT
    prior_eval.prepare_work()
    with evidence.RoomOwner(WORK):
        reference = source_reference()
        plan = baseline_protocol(reference)
        running_baseline = args.stage == 'baseline'
        key, contract = baseline_contract(plan, reference, running=running_baseline)
        print(f'{evidence.now()} controller_pid={os.getpid()} baseline_key={key} workers={args.workers}', flush=True)
        baseline = prior_eval.collect('baseline', key, prior_eval.execute_baseline, args.workers,
                                      verify=not running_baseline)
        require(baseline_contract(plan, source_reference(), running=running_baseline) == (key, contract),
                'baseline source drifted during execution')
        baseline_proof = prior_eval.baseline_receipt(key, baseline)
        for row in baseline:
            verify_race_panel(row, plan, reference['same_race_scenario'])
        if not is_joint:
            print(f'{evidence.now()} baseline receipts verified 16/16 with {baseline_proof["raw_sample_count"]} races',
                  flush=True)
            return

        verify_only = args.stage == 'verify'
        require(REPORT.is_file() == verify_only, 'use verify for a published report, run before publication')
        train_dir = (args.trainer_work or WORK.parent / 'train').resolve()
        joint_key, release = release_contract(plan, key, args.release_sha256, train_dir)
        print(f'{evidence.now()} controller_pid={os.getpid()} joint_key={joint_key} release_sha256={args.release_sha256}',
              flush=True)
        joint = collect_joint(joint_key, release, plan, args.workers, verify_only=verify_only)
        require(baseline_protocol(source_reference()) == plan and baseline_contract(plan, reference) == (key, contract)
                and release_contract(plan, key, args.release_sha256, train_dir) == (joint_key, release),
                'frozen source, pool or release drifted during treatment')
        report = pair_report(plan, reference, key, contract, baseline, baseline_proof, joint_key, release, joint)
        if verify_only:
            require(json.loads(REPORT.read_bytes()) == report, 'published report differs from sealed evidence')
        else:
            prior_eval.save_report(report)
        print(f'{evidence.now()} {args.stage} verified 16 baseline and 16 joint receipts, 1152 raw races; '
              f'report_sha256={evidence.file_sha(REPORT)}', flush=True)


if __name__ == '__main__':
    main()
