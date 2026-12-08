"""Pre-registered paired JC-JOINT-EVAL, with isolated offline receipts."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

import evaluate_jc_coach as prior
import evaluate_jc_mixed_flow as mixed
from practice_room.advisor import jc_coach_runner as jr
from practice_room.advisor import jc_deck_policy, jc_deck_trial
from practice_room.advisor.jc_deck_trial import LOCKED_CARD
from practice_room.content.user_island import DEFAULT_DECK, user_deck_pool
from practice_room.japan_cup import timing


ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get('UMA_JC_JOINT_EVAL_WORK') or
            Path(tempfile.gettempdir()) / 'uma-jc-joint-eval-106900-v1')
REPORT = ROOT / 'models/island-jc-joint-evaluation.json'
RELEASE = ROOT / 'models/island-jc-joint-v1.json'
TRAINING = ROOT / 'models/island-jc-joint-training.json'
ACTION_SOURCE = 'practice_room/advisor/jc_joint_actions.py'
MODEL_SOURCE = 'practice_room/advisor/jc_joint_model.py'
HEAD = '2fd45eb654c07a17dded0ca97d5216b0c826d04a'
SEEDS = tuple(range(106900, 106916))
KINDS = ('deck', 'turn', 'event', 'facility', 'shop_mid', 'shop_final')
PINNED = {
    **mixed.PINNED,
    'evaluate_jc_mixed_flow.py': '24191a9a1cdb0a5511d2f561537e89fdaa1695403852dbae3cb0a08be9967459',
    'practice_room/advisor/jc_coach_runner.py': '01e636d595a129ac27f445d1cfa853a4acd6f94dcd3b6b2aec8bea6c1a3353ef',
    'models/island-jc-deck-selector-coach-v2.json': '46eba1686f220f629d5b9fe98084a0127b1b158acb2bc11916448e77e7a34b4e',
}
PLAN = {
    'schema': 'jc-joint-eval/v1', 'lease': 'JC-JOINT-EVAL', 'git_head': HEAD,
    'opening_seeds': list(SEEDS), 'race_seeds': list(timing.SEEDS),
    'gates': list(prior.cup.EXPECTED_GATES), 'gate_sha256': timing.GATE_SHA,
    'raw_sample_target': 1152, 'character': 'chrono-genesis',
    'locked_card': list(LOCKED_CARD), 'default_deck': [list(card) for card in DEFAULT_DECK],
    'pool': sorted([[row['card_id'], lv] for row in user_deck_pool()['cards'] for lv in row['levels']]),
    'baseline': 'Original six cards and evaluate_jc_coach.baseline_episode.',
    'joint': 'One frozen model, five sequential deck choices after Tucker Lv50, then every jr decision through natural settlement.',
    'selection': 'Maximum model score per stop, with lexicographically smallest string option ID breaking exact ties. Prior is excluded.',
    'endpoint': 'One paired difference per opening seed: baseline minus joint mean player raw crossing seconds over the same 36 races.',
    'inference': 'Two-sided paired Student t 95% interval with 15 degrees of freedom. All 16 complete pairs required. No substitution or early stopping.',
    'pairing': 'Independent fresh careers use the same opening seed. Deck-dependent initialization can differ. All terminal races use the same preset, opponents, gate and seed.',
    'holdout': 'No fitting or selection with these openings or evaluation outputs. Model and source hashes and disjoint fitting cohorts are checked before treatment.',
}


def frozen_receipt(path, expected):
    key = mixed.digest(expected)
    if not path.exists():
        prior.seal(path, key, expected)
    mixed.require(prior.cache(path, key) == expected, f'freeze mismatch: {path.name}')
    return mixed.file_sha(path)


def verify_legacy():
    mixed.require(mixed.files_sha(PINNED) == PINNED, 'protected legacy files drifted')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    mixed.require(head == HEAD, 'nested repository HEAD changed')


def baseline_freeze():
    mixed.require(len(PLAN['pool']) == 11 and list(LOCKED_CARD) in PLAN['pool'], 'unexpected card pool')
    plan_sha = frozen_receipt(WORK / 'protocol.json', PLAN)
    contract = mixed.baseline_contract()
    # Root-level joint modules, if present, do not participate in the old arm.
    files = {name: value for name, value in contract['files'].items() if not name.startswith('jc_joint_')}
    data = dict(protocol_sha256=plan_sha, baseline_files=files,
                legacy_files=PINNED, timer=prior.checked_timer(),
                original_evaluator=contract['evaluator_functions'],
                baseline_job_source=prior.source_sha(execute_baseline))
    key = mixed.digest(data)
    frozen_receipt(WORK / f'baseline-{key}.json', data)
    return key, data


def folder_for(key, arm, seed):
    return WORK / key / arm / str(seed)


def execute_baseline(seed, key):
    folder = folder_for(key, 'baseline', seed)
    folder.mkdir(parents=True, exist_ok=True)
    game = mixed.new_opening(seed)
    opening = mixed.opening(game)
    mixed.require(opening['deck'] == [{'card_id': c, 'level': lv} for c, lv in DEFAULT_DECK],
                  'original six-card opening drifted')
    opening['snapshot_sha256'] = prior.planning.save_snapshot(folder / 'opening.json', game, f'planning-{seed}')
    audit = prior.baseline_episode(game, seed, folder)
    record = mixed.episode_result(game, seed, 'baseline', folder, opening, audit)
    mixed.write_record(folder, key, record)
    return os.getpid()


def jobs_for(arm, key, fn, *args):
    jobs = []
    for seed in SEEDS:
        folder = folder_for(key, arm, seed)
        if (folder / 'receipt.json').exists():
            mixed.read_record(folder, key, arm, seed)
        else:
            jobs.append(((arm, seed), fn, (seed, key, *args)))
    return jobs


def choose_option(model, kind, options, score_options, dimensions):
    mixed.require(kind in KINDS and type(options) is list and options, f'{kind}: empty or invalid options')
    raw_ids = [option['id'] for option in options]
    ids = [str(value) for value in raw_ids]
    mixed.require(all(type(value) in (str, int) for value in raw_ids) and all(ids) and len(set(ids)) == len(ids),
                  f'{kind}: invalid or duplicate option ID')
    widths = set()
    for option in options:
        features = option['features']
        mixed.require(len(features) > 0 and all(type(x) is float and math.isfinite(x) for x in features)
                      and type(option['prior']) is float and math.isfinite(option['prior']),
                      f'{kind}: invalid features or prior')
        widths.add(len(features))
    mixed.require(len(widths) == 1, f'{kind}: inconsistent feature width')
    width = next(iter(widths))
    mixed.require(dimensions.setdefault(kind, width) == width, f'{kind}: changed feature width')
    scores = score_options(model, kind, options)
    mixed.require(type(scores) is list and len(scores) == len(ids)
                  and all(type(score) is float and math.isfinite(score) for score in scores),
                  f'{kind}: missing, non-finite or misaligned network scores')
    index = min(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return options[index]['choice'], dict(kind=kind, model_evaluated=True, feature_width=width,
                                          features_sha256=mixed.digest([list(o['features']) for o in options]),
                                          selected_id=ids[index], option_ids=ids, scores=scores)


def choose_deck(space, decide, final_slots):
    pool = {tuple(card) for card in PLAN['pool']}
    chosen = [LOCKED_CARD]
    trace = []
    while len(chosen) < 6:
        card, evidence = decide(space, tuple(chosen))
        mixed.require(type(card) is tuple and card in pool and card not in chosen,
                      'joint deck selected an unavailable or already chosen card')
        trace.append(dict(evidence, previous=[list(row) for row in chosen], choice=list(card)))
        chosen.append(card)
    ordered = final_slots(chosen)
    mixed.require(len(ordered) == 6 and set(ordered) == set(chosen), 'slot ordering changed the selected deck')
    return [{'card_id': card, 'level': level} for card, level in ordered], trace


def play_joint(game, model, actions, score_options, dimensions):
    episode = jr.resume_episode(game, pool=True)
    scores, committed = [], []
    clock_before = timing._run_cached.cache_info()

    def choose(observation, kind):
        option, evidence = choose_option(model, kind, actions.episode_options(observation, kind),
                                         score_options, dimensions)
        stop = episode.pending
        shadow = jr.fork_episode(episode)
        old = mixed.action_value(kind, jr.baseline_choice(shadow, stop))
        selected = mixed.action_value(kind, option)
        scores.append(dict(evidence, turn=stop.turn, serial=stop.serial,
                           old_choice=old, selected_choice=selected, differs_from_old=selected != old))
        return option

    end = jr.advance(episode, choose=choose, trace=committed)
    mixed.require(end.kind == 'done' and timing.is_finished_product(game)
                  and episode.handled_mid == set(jr.MID_SHOP_TURNS), 'joint product did not naturally finish')
    mixed.require(timing._run_cached.cache_info() == clock_before, 'a policy stop invoked the terminal race clock')
    trace = []
    for evidence, actual in zip(scores, committed, strict=True):
        mixed.require(all(evidence[k] == actual[k] for k in ('kind', 'turn', 'serial'))
                      and evidence['selected_choice'] == mixed.action_value(actual['kind'], actual['choice']),
                      'network selection differs from runner commitment')
        trace.append(dict(evidence, executed=actual['executed']))
    validate_trace(trace)
    return trace


def validate_trace(trace):
    mixed.require([row['serial'] for row in trace] == list(range(len(trace)))
                  and {row['kind'] for row in trace} == set(jr.KINDS)
                  and trace[-1]['kind'] == 'shop_final'
                  and sum(row['kind'] == 'shop_final' for row in trace) == 1
                  and all(row['model_evaluated'] for row in trace), 'incomplete joint decision evidence')
    for row in trace:
        choice, actual = row['selected_choice'], row['executed']
        kind = row['kind']
        if kind.startswith('shop_'):
            mixed.require(actual['purchased'] == [name for name, _ in choice]
                          and actual['points_before'] - actual['points_after'] == sum(cost for _, cost in choice),
                          'purchases or prices differ from the network decision')
        elif kind == 'facility':
            mixed.require(actual['finish'] and choice == [[step['type'], step['branch']] for step in actual['steps']],
                          'facility commitments differ from the network decision')
        else:
            mixed.require(actual == choice, f'{kind} commitment differs from the network decision')


def validate_seed_list(seeds, name):
    mixed.require(type(seeds) is list and seeds and all(type(seed) is int for seed in seeds)
                  and len(set(seeds)) == len(seeds) and not set(seeds).intersection(SEEDS),
                  f'{name}: missing, invalid, repeated or held-out fitting seeds')
    return seeds


@lru_cache(maxsize=1)
def runtime(release_sha, actions_sha, model_source_sha):
    from practice_room.advisor import jc_joint_actions, jc_joint_model

    mixed.require(mixed.file_sha(RELEASE) == release_sha
                  and mixed.files_sha((ACTION_SOURCE, MODEL_SOURCE)) == {
                      ACTION_SOURCE: actions_sha, MODEL_SOURCE: model_source_sha,
                  }, 'joint release or inference source changed')
    mixed.require(Path(jc_joint_actions.__file__).resolve() == ROOT / ACTION_SOURCE
                  and Path(jc_joint_model.__file__).resolve() == ROOT / MODEL_SOURCE,
                  'joint interface did not load the pinned source')
    model = jc_joint_model.load_model(RELEASE)
    mixed.require(model.prior_weight == 0.0, 'release includes an exploration prior during inference')
    mixed.require(model.dimensions == jc_joint_actions.FEATURE_DIMS and set(model.dimensions) == set(KINDS),
                  'action and model dimensions disagree')
    return jc_joint_actions, jc_joint_model, model


def verify_training(training, model, inference, release_sha):
    plan = training['protocol']
    metadata = model.metadata
    fit_seeds = validate_seed_list(plan['training_opening_seeds'], 'training opening seeds')
    plan_sha = mixed.digest(plan)
    mixed.require(training['schema'] == plan['schema'] == 'jc-joint-training/v1'
                  and training['status'] == 'complete' and plan['lease'] == metadata['lease'] == 'JC-JOINT-TRAIN'
                  and plan['git_head'] == training['git_head'] == HEAD
                  and plan_sha == training['protocol_sha256'] == metadata['protocol_sha256']
                  and training['release_model_sha256'] == training['model_sha256'] == release_sha
                  and training['training_opening_seeds'] == training['opening_seeds']
                  == metadata['training_opening_seeds'] == fit_seeds
                  and plan['evaluation_opening_seeds'] == training['eval_opening_seeds'] == list(SEEDS)
                  and plan['character'] == metadata['character'] == PLAN['character']
                  and plan['locked_card'] == PLAN['locked_card'] and plan['card_pool'] == PLAN['pool']
                  and mixed.digest(PLAN['pool']) == plan['card_pool_sha256'] == metadata['card_pool_sha256']
                  and plan['race_seeds'] == PLAN['race_seeds']
                  and plan['gate_schedule_sha256'] == PLAN['gate_sha256']
                  and plan['feature_version'] == model.feature_version and plan['dimensions'] == model.dimensions,
                  'training provenance does not bind the weight file, holdout, pool, or clock')
    batches = training['batches']
    mixed.require(len(batches) == training['updates'] == metadata['updates'] > 0
                  and [seed for group in plan['batch_openings'] for seed in group] == fit_seeds,
                  'training schedule or phase updates are incomplete')
    initial = inference.initialize(model.dimensions, seed=plan['initial_model_seed'],
                                   hidden_size=len(model.shared_bias), prior_weight=0.0,
                                   metadata={k: metadata[k] for k in ('lease', 'protocol_sha256',
                                                                     'training_opening_seeds')})
    checkpoint = mixed.digest(json.loads(inference.serialize(initial)))
    rollout_count = 0
    phase_updates = {kind: [] for kind in KINDS}
    for index, (batch, seeds) in enumerate(zip(batches, plan['batch_openings'], strict=True), 1):
        mixed.require(batch['batch'] == index and batch['input_model_sha256'] == checkpoint,
                      f'fit batch {index} breaks the model SHA lineage')
        checkpoint = batch['output_model_sha256']
        mixed.require(type(checkpoint) is str and re.fullmatch(r'[0-9a-f]{64}', checkpoint) is not None,
                      f'fit batch {index} is missing its output SHA')
        gradient = batch['gradient']
        gradient_keys = ('bias_gradient_l2', 'output_gradient_l2', 'bias_delta_l2', 'output_delta_l2')
        mixed.require(all(math.isfinite(gradient[k]) and gradient[k] > 0
                          for k in ('shared_weight_delta_l2', 'shared_bias_delta_l2')),
                      f'fit batch {index} lacks a shared parameter update')
        for kind in KINDS:
            updates = {k: gradient['phases'][kind][k] for k in gradient_keys}
            mixed.require(all(math.isfinite(v) and v > 0 for v in updates.values()),
                          f'fit batch {index} did not train the {kind} head')
            phase_updates[kind].append(updates)
        episodes = batch['episodes']
        expected = {(seed, replicate) for seed in seeds for replicate in range(plan['rollouts_per_opening'])}
        mixed.require(expected and len(episodes) == len(expected)
                      and {(r['seed'], r['replicate']) for r in episodes} == expected,
                      f'fit batch {index} did not use the planned training openings')
        for row in episodes:
            raw = row['raw_seconds']
            mixed.require(row['native_calls'] == 1 and row['gates'] == PLAN['gates'] and len(raw) == 36
                          and all(math.isfinite(value) and value > 0 for value in raw)
                          and statistics.fmean(raw) == row['mean_raw_seconds'],
                          f'fit batch {index} lacks a valid terminal 36-race objective')
        rollout_count += len(episodes)
    payload = json.loads(inference.serialize(model))
    weights_sha = mixed.digest({k: payload[k] for k in ('shared', 'phases')})
    payload['metadata'] = initial.metadata
    mixed.require(checkpoint == training['final_checkpoint_sha256'] == metadata['final_checkpoint_sha256']
                  == mixed.digest(payload) and rollout_count == training['completed_rollouts']
                  and 36 * rollout_count == training['race_sample_count']
                  and model.shared_weight != initial.shared_weight and model.shared_bias != initial.shared_bias
                  and all(model.phases[k].bias != initial.phases[k].bias
                          and model.phases[k].output != initial.phases[k].output for k in KINDS),
                  'final release parameters or training receipts do not match the fitted model')
    return dict(protocol_sha256=plan_sha, fit_seeds=fit_seeds, rollout_count=rollout_count,
                train_raw_sample_count=training['race_sample_count'], weights_sha256=weights_sha,
                final_checkpoint_sha256=checkpoint, initial_model_seed=plan['initial_model_seed'],
                rollout_seed_formula=plan['seed_formula'], phase_updates=phase_updates)


def release_freeze(baseline_key, expected_release_sha):
    release_sha = mixed.file_sha(RELEASE)
    if expected_release_sha is not None:
        mixed.require(expected_release_sha == release_sha, 'release SHA does not match the requested pin')
    raw = TRAINING.read_bytes()
    training = json.loads(raw)
    inputs = training['protocol']['inputs']
    inference_sha = mixed.files_sha((ACTION_SOURCE, MODEL_SOURCE))
    source_hashes = inputs['sources']
    native, native_data, patch = timing._assets()
    mixed.require(all(key in source_hashes for key in (ACTION_SOURCE, MODEL_SOURCE, 'train_jc_joint.py'))
                  and mixed.files_sha(source_hashes) == source_hashes
                  and mixed.files_sha('models/' + name for name in inputs['old_models'])
                  == {'models/' + n: h for n, h in inputs['old_models'].items()}
                  and inputs['native_sha256'] == timing._file_hash(native) == jr.NATIVE_SHA256
                  and inputs['native_data_sha256'] == {Path(p[0]).name: timing._file_hash(p) for p in native_data}
                  and inputs['community_patch_sha256'] == patch,
                  'training source, legacy weight, or native-engine hash drift')
    actions, inference, model = runtime(release_sha, inference_sha[ACTION_SOURCE], inference_sha[MODEL_SOURCE])
    evidence = verify_training(training, model, inference, release_sha)
    mixed.require(all(actions.final_slots(deck) == deck for deck in jc_deck_trial.candidates()),
                  'shared slot order differs from the training card combinations')
    data = dict(baseline_key=baseline_key, release_sha256=release_sha,
                training_report_sha256=prior.cup.digest(raw), inference_sources_sha256=inference_sha,
                train_source_sha256=source_hashes['train_jc_joint.py'],
                legacy_model_files_sha256=inputs['old_models'],
                evaluator_sha256=mixed.file_sha(Path(__file__)), **evidence)
    key = mixed.digest(data)
    frozen_receipt(WORK / f'joint-{key}.json', data)
    return key, data


def execute_joint(seed, key, release_sha, actions_sha, model_source_sha):
    actions, inference, model = runtime(release_sha, actions_sha, model_source_sha)
    dimensions = model.dimensions

    def decide(space, chosen):
        options = actions.card_options(space, chosen)
        legal = space.legal(chosen)
        mixed.require(len(options) == len(legal) and {o['choice'] for o in options} == set(legal),
                      'joint card options do not cover the legal choices')
        return choose_option(model, 'deck', options, inference.score_options, dimensions)

    deck, deck_trace = choose_deck(jc_deck_policy.TeamFeatures(), decide, actions.final_slots)
    chosen_deck = tuple((card['card_id'], card['level']) for card in deck)
    mixed.require(chosen_deck in jc_deck_trial.candidates(), 'joint deck slots differ from the training domain')
    folder = folder_for(key, 'joint', seed)
    folder.mkdir(parents=True, exist_ok=True)
    game = mixed.new_opening(seed, deck)
    mixed.require(game.turn == 1 and jr.require_pool_coach(game) == chosen_deck, 'wrong joint opening')
    opening = mixed.opening(game)
    opening['snapshot_sha256'] = prior.planning.save_snapshot(folder / 'opening.json', game, f'planning-{seed}')
    trace = play_joint(game, model, actions, inference.score_options, dimensions)
    audit = dict(trace=trace, deck_trace=deck_trace, release_sha256=release_sha)
    record = mixed.episode_result(game, seed, 'joint', folder, opening, audit)
    mixed.write_record(folder, key, record)
    return os.getpid()


def verify_product(seed, arm, key):
    folder = folder_for(key, arm, seed)
    record = mixed.read_record(folder, key, arm, seed)
    start = record['opening']
    deck = start['deck']
    path = folder / 'opening.json'
    opening_game = mixed.load_snapshot(folder, path.name, seed, deck)
    episode_id = opening_game._effect_event_history['episode_id']
    mixed.require(mixed.file_sha(path) == start['snapshot_sha256']
                  and mixed.full_state_digest(opening_game) == start['full_state_sha256']
                  and isinstance(episode_id, str) and bool(episode_id)
                  and start['episode_id'] in (None, episode_id),
                  'restored opening differs from receipt')
    start['episode_id'] = episode_id
    recreated = mixed.new_opening(seed, None if arm == 'baseline' else deck)
    mixed.require(mixed.normalized_opening(opening_game) == mixed.normalized_opening(recreated),
                  'restored opening differs from independently initialized career')
    game = mixed.load_snapshot(folder, 'terminal.json', seed, deck)
    clock = record['timing']
    coverage = timing._map_skills(game)
    request = timing._request(timing._export(game), coverage)
    export = clock['export']
    mixed.require(timing.is_finished_product(game) and mixed.full_state_digest(game) == record['terminal_state_sha256']
                  and all(clock['skill_coverage'].get(k) == v for k, v in coverage.items())
                  and request == export['native_input']
                  and mixed.file_sha(folder / 'terminal.json') == record['terminal_snapshot_sha256']
                  and export['native_input_sha256'] == prior.cup.digest(timing._json(request))
                  and deck == export['deck'] and list(game.skills) == export['learned_skills'],
                  'restored finish, skills or native request differs from receipt')
    if arm == 'baseline':
        final = record['audit']['final_shop']
        mixed.require(mixed.file_sha(folder / 'final-shop.json') == final['snapshot_sha256'],
                      'original final shop snapshot changed')
    else:
        validate_trace(record['audit']['trace'])
    return record


def summarize(pairs):
    mixed.require([pair['seed'] for pair in pairs] == list(SEEDS), 'incomplete paired cohort')
    baseline = [pair['baseline']['timing']['mean_raw_seconds'] for pair in pairs]
    joint = [pair['joint']['timing']['mean_raw_seconds'] for pair in pairs]
    delta = [a - b for a, b in zip(baseline, joint, strict=True)]
    mean = statistics.mean(delta)
    margin = 2.13144954556 * statistics.stdev(delta) / math.sqrt(len(SEEDS))
    return dict(pairs=len(pairs), baseline_mean_raw_seconds=statistics.mean(baseline),
                joint_mean_raw_seconds=statistics.mean(joint), mean_seconds_saved=mean,
                paired_95ci_seconds=[mean - margin, mean + margin],
                joint_faster=sum(d > 0 for d in delta), ties=delta.count(0),
                baseline_faster=sum(d < 0 for d in delta), paired_seconds_saved=delta)


def summarize_decisions(pairs):
    kinds = {kind: Counter() for kind in KINDS}
    for pair in pairs:
        audit = pair['joint']['audit']
        deck_trace = audit['deck_trace']
        mixed.require(len(deck_trace) == 5 and all(row['model_evaluated'] and row['kind'] == 'deck'
                      for row in deck_trace), 'incomplete deck inference trace')
        old_deck = {(row['card_id'], row['level']) for row in pair['baseline']['opening']['deck']}
        for row in (*deck_trace, *audit['trace']):
            bucket = kinds[row['kind']]
            bucket.update(committed=1, model_evaluated=int(row['model_evaluated']),
                          with_multiple_options=int(len(row['scores']) > 1))
            if row['kind'] == 'deck':
                bucket.update(card_outside_original_six=int(tuple(row['choice']) not in old_deck))
            else:
                bucket.update(differs_from_old=int(row['differs_from_old']))
                if row['kind'].startswith('shop_'):
                    bucket.update(purchases=len(row['executed']['purchased']),
                                  visits_with_purchase=int(bool(row['executed']['purchased'])))
    four_classes = {kind: kinds[kind] for kind in ('turn', 'event', 'facility')}
    four_classes['shop'] = kinds['shop_mid'].copy()
    four_classes['shop'].update(kinds['shop_final'])
    return dict(by_phase=kinds, four_in_career_classes=four_classes,
                old_choice_comparison='At each joint-model stop, jr.baseline_choice reads a fork of the same '
                'state. Deck comparison counts picks outside the original six. Automatic settlement, singleton '
                'events and mandatory race resolution are performed by the original runner.')


def report_data(baseline_key, baseline, joint_key, joint):
    pairs = []
    uuid_set = set()
    scenario = None
    expected_panel = None
    for seed in SEEDS:
        pair = {'seed': seed}
        for arm, key in (('baseline', baseline_key), ('joint', joint_key)):
            record = verify_product(seed, arm, key)
            episode_id = record['opening']['episode_id']
            mixed.require(episode_id and episode_id not in uuid_set, 'opening reused an episode ID')
            uuid_set.add(episode_id)
            actual_scenario = mixed.scenario(record)
            samples = record['timing']['samples']
            panel = [[r['seed'], r['gate_number'], r['opponent_horse_numbers']] for r in samples]
            if scenario is None:
                scenario, expected_panel = actual_scenario, panel
            mixed.require(actual_scenario == scenario and panel == expected_panel,
                          'race conditions, opponents or gate/seed pairing differ')
            pair[arm] = record
        mixed.require(pair['joint']['audit']['release_sha256'] == joint['release_sha256'],
                      'receipt used a different joint weight file')
        pairs.append(pair)
    sample_count = sum(len(pair[arm]['timing']['samples']) for pair in pairs for arm in ('baseline', 'joint'))
    mixed.require(sample_count == PLAN['raw_sample_target'], 'incomplete raw terminal race panel')
    return dict(schema=PLAN['schema'], status='complete', protocol=PLAN, baseline_freeze=baseline,
                joint_freeze=joint, same_race_scenario=scenario, race_panel=expected_panel,
                summary=summarize(pairs), decision_summary=summarize_decisions(pairs),
                raw_sample_count=sample_count, sources=pairs)


def save_new_report(report):
    data = prior.planning.base.wire(report)
    with REPORT.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    mixed.require(REPORT.read_bytes() == data, 'report readback differs from generated evidence')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('baseline', 'run', 'verify'))
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    parser.add_argument('--release-sha256', help='optional independent pin for the published joint release')
    args = parser.parse_args()
    if args.release_sha256 is not None and not re.fullmatch(r'[0-9a-fA-F]{64}', args.release_sha256):
        parser.error('--release-sha256 must have 64 hexadecimal digits')
    expected_release = args.release_sha256.lower() if args.release_sha256 else None
    WORK.mkdir(exist_ok=True)
    scratch = WORK / 'scratch'
    scratch.mkdir(exist_ok=True)
    os.environ['UMA_JC_JOINT_EVAL_WORK'] = str(WORK)
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(scratch)
    tempfile.tempdir = str(scratch)
    with mixed.RoomOwner(WORK):
        verify_legacy()
        baseline_key, baseline = baseline_freeze()
        print(f'{mixed.now()} pid={os.getpid()} stage={args.stage} baseline_key={baseline_key} checkpoint={WORK}',
              flush=True)
        baseline_jobs = jobs_for('baseline', baseline_key, execute_baseline)
        if args.stage == 'verify':
            mixed.require(REPORT.exists() and not baseline_jobs, 'published report or baseline receipts are missing')
        else:
            if args.stage == 'run':
                mixed.require(not REPORT.exists(), 'append-only report already exists; use verify')
            mixed.run_arms(baseline_jobs, args.workers)
        verify_legacy()
        mixed.require(baseline_freeze()[0] == baseline_key, 'baseline inputs changed during evaluation')
        print(f'{mixed.now()} baseline complete {len(SEEDS)}/{len(SEEDS)}', flush=True)
        if args.stage == 'baseline':
            return
        joint_key, joint = release_freeze(baseline_key, expected_release)
        print(f'{mixed.now()} joint_key={joint_key} release={joint["release_sha256"]} workers={args.workers}',
              flush=True)
        sources = joint['inference_sources_sha256']
        joint_jobs = jobs_for('joint', joint_key, execute_joint, joint['release_sha256'],
                              sources[ACTION_SOURCE], sources[MODEL_SOURCE])
        if args.stage == 'verify':
            mixed.require(not joint_jobs, 'joint receipts are missing')
        else:
            mixed.run_arms(joint_jobs, args.workers)
        report = report_data(baseline_key, baseline, joint_key, joint)
        verify_legacy()
        mixed.require(baseline_freeze()[0] == baseline_key
                      and release_freeze(baseline_key, expected_release)[0] == joint_key,
                      'evaluation dependencies changed before report publication')
        if args.stage == 'verify':
            mixed.require(REPORT.read_bytes() == prior.planning.base.wire(report), 'report differs from receipts')
        else:
            save_new_report(report)
        print(json.dumps(dict(report_sha256=mixed.file_sha(REPORT), raw_sample_count=report['raw_sample_count'],
                              summary=report['summary']), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
