"""Offline paired Japan Cup evaluation for the frozen revision-5 card pool."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

import evaluate_jc_coach as prior
import evaluate_jc_mixed_flow as evidence
from practice_room.advisor import jc_expanded_pool as expanded
from practice_room.advisor.jc_joint_actions import LOCKED_CARD
from practice_room.content.user_island import DEFAULT_DECK
from practice_room.japan_cup import timing


ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get('UMA_JC_V2_EVAL_WORK') or (Path(tempfile.gettempdir()) / 'uma-jc-joint-v2-evaluation'))
RELEASE = ROOT / 'models/island-jc-joint-v2.json'
TRAINING = ROOT / 'models/island-jc-joint-v2-training.json'
REPORT = ROOT / 'models/island-jc-joint-v2-evaluation.json'
FROZEN_POOL_SHA256 = '14539094186e33709303b2978166a98075a80b448007909d6a4e8d42402233da'
ANCESTOR = 'e32d927ff355575a61e9646f92ba89c06d9743c6'
SEEDS = tuple(range(108900, 108916))
DEFAULT_SLOTS = [dict(card_id=card, level=level) for card, level in DEFAULT_DECK]
PINNED = {
    'models/island-jc-joint-v1.json': '9948727bd5d24c0fc535f8a264608550ef8f750d46ed61341a94106267424de2',
    'practice_room/advisor/jc_joint_actions.py': 'e4fcb70126f581ad1b87196550cdec8ad99b04e508f940dab4d8f1962a5f7828',
    'practice_room/advisor/jc_joint_model.py': '1552813c98f2ae9fca13c9240f66ae092ce51233474fcef8ac52f69f9e6ae5fb',
    'serve.py': '1bd21a1aeafcf4c97df868dafcbb42b6b847af0d97b548792a0240e6fc0b96ef',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
    'evaluate_jc_coach.py': 'bb5451a56e19a0e30cf44587e169bfda7f5f231460ff26e58de098202cb634e2',
}
require = evidence.require


def frozen(path, data):
    key = evidence.digest(data)
    if not path.exists():
        prior.seal(path, key, data)
    require(prior.cache(path, key) == data, f'frozen contract differs: {path.name}')


def verify_ancestry():
    result = subprocess.run(['git', 'merge-base', '--is-ancestor', ANCESTOR, 'HEAD'],
                            cwd=ROOT, check=False, capture_output=True)
    require(result.returncode == 0, f'HEAD does not descend from {ANCESTOR}')
    require(evidence.files_sha(PINNED) == PINNED, 'protected SHA-256 mismatch')


def snapshot_from_rows(rows):
    settings = {}
    for card, level, enabled, archived in rows:
        require(type(card) is str and type(level) is int and type(enabled) is bool and type(archived) is bool,
                'malformed frozen pool row')
        require((card, level) not in settings, 'duplicate frozen pool row')
        settings[card, level] = enabled, archived
    snapshot = expanded.PoolSnapshot(5, settings)
    active = snapshot.active()
    space = expanded.active_team_space(snapshot)
    registered = {(row['card_id'], row['level']) for row in snapshot.public()['profiles']}
    require(set(settings) == registered and len(active) == 19 and set(DEFAULT_DECK) <= active
            and LOCKED_CARD in active and set(space.cards) == active, 'revision 5 pool is outside the agreed domain')
    return snapshot


def protocol(previous=None):
    path = WORK / 'protocol.json'
    if path.exists():
        wrapper = json.loads(path.read_bytes())
        pool = prior.cache(path, wrapper['key'])['pool']
    elif previous is not None:
        pool = previous['pool']
    else:
        preferences = expanded.PoolPreferences()
        sha = evidence.file_sha(preferences.path)
        snapshot = preferences.read()
        require(snapshot.revision == 5 and evidence.file_sha(preferences.path) == sha,
                'the original revision 5 preferences could not be read consistently')
        pool = dict(revision=snapshot.revision, source_file_sha256=sha,
                    settings=[[card, level, *flags] for (card, level), flags in sorted(snapshot.settings.items())],
                    active=[list(pair) for pair in sorted(snapshot.active())])
    snapshot = snapshot_from_rows(pool['settings'])
    require(pool['revision'] == 5 and pool['active'] == [list(pair) for pair in sorted(snapshot.active())],
            'pool receipt does not match frozen settings')
    require(evidence.digest(pool['active']) == FROZEN_POOL_SHA256,
            'active settings differ from the fixed revision 5 snapshot')
    plan = dict(schema='jc-joint-evaluation/v2', lease='JC-WARM-EVAL', git_ancestor=ANCESTOR,
                pool=pool, pool_active_sha256=evidence.digest(pool['active']), opening_seeds=list(SEEDS),
                race_seeds=list(timing.SEEDS), gates=list(prior.cup.EXPECTED_GATES), gate_sha256=timing.GATE_SHA,
                default_deck=DEFAULT_SLOTS, locked_card=list(LOCKED_CARD), character='chrono-genesis',
                baseline='DEFAULT_DECK and evaluate_jc_coach.baseline_episode',
                joint='Frozen v2 with serve._joint_deck and UserIslandRoom._joint_decision',
                endpoint='Per-opening baseline minus v2 mean player raw crossing seconds over the same 36 races',
                inference='All 16 predetermined pairs; paired two-sided Student t 95% CI (df=15)',
                raw_count=36 * len(SEEDS) * 2)
    require(previous is None or plan == previous, 'published protocol differs from the fixed evaluation')
    frozen(path, plan)
    return plan


def baseline_paths():
    # The root entry points come from the recorded e32 tree plus these named evaluators.
    # Discover data only under explicit runtime directories and freeze the first inventory.
    tree = subprocess.check_output(['git', 'ls-tree', '--name-only', ANCESTOR], cwd=ROOT, text=True)
    paths = {name for name in tree.splitlines() if name.endswith('.py') and not name.startswith('test')}
    paths.update(('evaluate_jc_coach.py', 'evaluate_jc_mixed_flow.py', 'evaluate_planning_advisor.py',
                  'evaluate_event_advisor.py', 'evaluate_island_advisor.py', 'evaluate_six_japan_cup.py',
                  'models/island-six-v1.json', 'models/island-six-events-v2.json',
                  'models/island-six-japan-cup-benchmark.json', 'practice_room/unified_config.py',
                  'practice_room/presentation/zh_cn.json', 'practice_room/japan_cup/native/japan_cup.exe'))
    paths.update(f'practice_room/advisor/{name}.py' for name in
                 ('runner', 'event_runner', 'planning_runner', 'event_policy', 'event_features',
                  'features', 'policy', 'rules', 'skill_budget'))
    folders = [f'practice_room/{name}' for name in
               ('core', 'content', 'events', 'journal', 'japan_cup', 'policies', 'scoring',
                'skills', 'presentation', 'adapters')]
    folders.extend(('content', 'content-unified', 'content-island-rules', 'content-card-effects'))
    for folder in folders:
        paths.update(path.relative_to(ROOT).as_posix() for path in (ROOT / folder).rglob('*')
                     if path.is_file() and path.suffix in ('.json', '.py')
                     and not path.name.startswith('test') and 'tests' not in path.parts)
    return paths


def baseline_contract(plan, prior_contract=None):
    path = WORK / 'baseline-contract.json'
    if prior_contract is None and path.exists():
        wrapper = json.loads(path.read_bytes())
        prior_contract = prior.cache(path, wrapper['key'])
    paths = baseline_paths() if prior_contract is None else prior_contract['baseline_files']
    data = dict(protocol_sha256=evidence.digest(plan), baseline_files=evidence.files_sha(paths),
                timer=prior.checked_timer(), python=sys.version, baseline_receipt_version=1)
    if prior_contract is not None:
        require(data == prior_contract, 'exact baseline dependencies or protocol drifted')
    frozen(path, data)
    return evidence.digest(data), data


def folder_for(arm, key, seed):
    return WORK / key / arm / str(seed)


def save_opening(game, seed, folder):
    require(game.seed == seed and game.turn == 1, 'wrong opening seed or first turn')
    opening = evidence.opening(game)
    opening['snapshot_sha256'] = prior.planning.save_snapshot(folder / 'opening.json', game, f'planning-{seed}')
    return opening


def execute_baseline(seed, key):
    folder = folder_for('baseline', key, seed)
    folder.mkdir(parents=True, exist_ok=True)
    game = evidence.new_opening(seed)
    opening = save_opening(game, seed, folder)
    require(opening['deck'] == DEFAULT_SLOTS, 'original six-card opening changed')
    audit = prior.baseline_episode(game, seed, folder)
    evidence.write_record(folder, key, evidence.episode_result(game, seed, 'baseline', folder, opening, audit))
    return os.getpid()


def read_episode(arm, key, seed):
    folder = folder_for(arm, key, seed)
    row = evidence.read_record(folder, key, arm, seed)
    require(evidence.file_sha(folder / 'opening.json') == row['opening']['snapshot_sha256']
            and row['opening']['seed'] == seed
            and row['opening']['deck'] == row['timing']['export']['deck'],
            'opening material changed')
    if arm == 'baseline':
        require(row['opening']['deck'] == DEFAULT_SLOTS, 'baseline deck changed')
        final = row['audit']['final_shop']
        require(final and evidence.file_sha(folder / 'final-shop.json') == final['snapshot_sha256'],
                'original final shop material changed')
    return row


def collect(arm, key, fn, workers, *args, verify=False):
    jobs = []
    for seed in SEEDS:
        if (folder_for(arm, key, seed) / 'receipt.json').is_file():
            read_episode(arm, key, seed)
        else:
            jobs.append(((arm, seed), fn, (seed, key, *args)))
    require(not verify or not jobs, f'{arm} receipts are incomplete')
    evidence.run_arms(jobs, workers)
    rows = [read_episode(arm, key, seed) for seed in SEEDS]
    print(f'{evidence.now()} {arm} complete {len(rows)}/{len(SEEDS)}', flush=True)
    return rows


def prepare_work():
    WORK.mkdir(parents=True, exist_ok=True)
    scratch = WORK / 'scratch'
    scratch.mkdir(exist_ok=True)
    for name in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[name] = str(scratch)
    tempfile.tempdir = str(scratch)
    os.environ['UMA_JC_V2_EVAL_WORK'] = str(WORK)


def validate_product(row, arm, key):
    seed = row['seed']
    folder = folder_for(arm, key, seed)
    opening = evidence.load_snapshot(folder, 'opening.json', seed, row['opening']['deck'])
    terminal = evidence.load_snapshot(folder, 'terminal.json', seed, row['opening']['deck'])
    episode_id = opening._effect_event_history['episode_id']
    fresh = evidence.new_opening(seed, None if arm == 'baseline' else row['opening']['deck'])
    require(evidence.normalized_opening(opening) == evidence.normalized_opening(fresh)
            and evidence.full_state_digest(opening) == row['opening']['full_state_sha256']
            and row['opening']['episode_id'] in (None, episode_id),
            f'{arm}/{seed}: restored opening differs from the deterministic opening')
    clock = row['timing']
    coverage = timing._map_skills(terminal)
    request = timing._request(timing._export(terminal), coverage)
    export = clock['export']
    require(timing.is_finished_product(terminal)
            and evidence.full_state_digest(terminal) == row['terminal_state_sha256']
            and list(terminal.skills) == export['learned_skills']
            and all(clock['skill_coverage'].get(k) == v for k, v in coverage.items())
            and request == export['native_input']
            and prior.cup.digest(timing._json(request)) == export['native_input_sha256'],
            f'{arm}/{seed}: restored product or native input differs')
    material = dict(episode_id=episode_id, opening_sha256=row['opening']['snapshot_sha256'],
                    terminal_sha256=row['terminal_snapshot_sha256'],
                    native_input_sha256=export['native_input_sha256'],
                    receipt_sha256=evidence.file_sha(folder / 'receipt.json'))
    if arm == 'baseline':
        material['final_shop_sha256'] = row['audit']['final_shop']['snapshot_sha256']
    return material


def baseline_receipt(key, rows):
    path = WORK / 'baseline-complete.json'
    materials = [dict(seed=row['seed'], worker_pid=row['worker_pid'], **validate_product(row, 'baseline', key))
                 for row in rows]
    require(len({r['episode_id'] for r in materials}) == len(SEEDS), 'baseline episodes are not independent')
    data = dict(baseline_key=key, opening_seeds=list(SEEDS), material=materials,
                raw_sample_count=sum(len(row['timing']['samples']) for row in rows))
    frozen(path, data)
    return data


def joint_bundle(expected_sha):
    from practice_room.advisor import jc_joint_actions, jc_joint_model

    require(evidence.file_sha(RELEASE) == expected_sha, 'v2 release file changed')
    model = jc_joint_model.load_model(RELEASE, expected_dimensions=jc_joint_actions.FEATURE_DIMS)
    require(model.prior_weight == 0.0 and evidence.file_sha(RELEASE) == expected_sha,
            'v2 release changed during load or has an enabled inference prior')
    return dict(model=model, model_sha256=expected_sha, expanded=True)


def execute_joint(seed, key, release_sha, pool_rows):
    import serve
    from practice_room.advisor import jc_coach_runner as runner

    folder = folder_for('joint', key, seed)
    folder.mkdir(parents=True, exist_ok=True)
    bundle = joint_bundle(release_sha)
    snapshot = snapshot_from_rows(pool_rows)
    deck = serve._joint_deck(dict(character='chrono-genesis', selected=[]), bundle, snapshot)
    require(deck['pool_revision'] == snapshot.revision and len(deck['steps']) == 5
            and all(step['candidates'][0]['score'] == max(c['score'] for c in step['candidates'])
                    and {k: step['candidates'][0][k] for k in ('card_id', 'level')} == step['selected']
                    for step in deck['steps']),
            'formal deck selection did not take its top candidate')

    game = evidence.new_opening(seed, deck['deck'])
    opening = save_opening(game, seed, folder)
    ep = runner.resume_episode(game, pool=True)
    decisions, committed = [], []
    clock_before = timing._run_cached.cache_info()

    def choose(observation, kind):
        decision = serve.UserIslandRoom._joint_decision(observation, kind, bundle)
        stop = ep.pending
        decisions.append(dict(kind=kind, turn=stop.turn, serial=stop.serial,
                              selected_id=decision['selected'], candidates=decision['count'],
                              score=decision['score'], choice=evidence.action_value(kind, decision['choice'])))
        return decision['choice']

    stop = runner.advance(ep, choose=choose, trace=committed)
    require(stop.kind == 'done' and ep.handled_mid == set(runner.MID_SHOP_TURNS)
            and timing.is_finished_product(game), 'v2 episode did not finish all normal decisions')
    require(timing._run_cached.cache_info() == clock_before, 'policy used the terminal clock before settlement')
    trace = []
    for decision, actual in zip(decisions, committed, strict=True):
        kind = decision['kind']
        require(all(decision[k] == actual[k] for k in ('kind', 'turn', 'serial'))
                and decision['choice'] == evidence.action_value(kind, actual['choice']),
                'formal selection differs from the committed choice')
        trace.append(dict(decision, executed=actual['executed']))
    validate_trace(trace)

    audit = dict(trace=trace, deck=deck, model_sha256=release_sha)
    evidence.write_record(folder, key, evidence.episode_result(game, seed, 'joint', folder, opening, audit))
    return os.getpid()


def validate_trace(trace):
    from practice_room.advisor import jc_coach_runner as runner

    require([row['serial'] for row in trace] == list(range(len(trace)))
            and {row['kind'] for row in trace} == runner.KINDS
            and [row['turn'] for row in trace if row['kind'] == 'shop_mid'] == list(runner.MID_SHOP_TURNS)
            and trace[-1]['kind'] == 'shop_final'
            and sum(row['kind'] == 'shop_final' for row in trace) == 1,
            'formal decision or purchase windows are missing')
    for row in trace:
        kind, choice, executed = row['kind'], row['choice'], row['executed']
        require(row['candidates'] > 0 and math.isfinite(row['score']), 'invalid ranked candidate')
        if kind.startswith('shop_'):
            require(executed['purchased'] == [name for name, _ in choice]
                    and executed['points_before'] - executed['points_after'] == sum(cost for _, cost in choice),
                    'actual skills or prices differ from the top option')
        elif kind == 'facility':
            require(executed['finish'] and choice == [[step['type'], step['branch']] for step in executed['steps']],
                    'actual facilities differ from the top option')
        else:
            require(executed == choice, 'actual turn or event action differs from the top option')


def training_provenance(training, release_sha, plan):
    """Confirm the release, disjoint cohorts, and exact revision-5 settings."""
    contract = training['protocol']
    freeze = training['freeze']
    snapshot = freeze['snapshot']
    require(training['schema'] == 'jc-joint-training/v2' and training['status'] == 'complete'
            and training['release_sha256'] == release_sha
            and training['holdout_used_for_training_or_selection'] is False
            and freeze['protocol'] == contract and evidence.digest(freeze) == training['freeze_sha256'],
            'the trainer has not sealed these exact final weight bytes and isolated cohorts')
    teacher = contract['teacher_opening_seeds']
    validation = contract['validation_opening_seeds']
    batches = contract['reinforcement_batch_openings']
    replicas = contract['replicates']
    require(contract['baseline_ancestor'] == ANCESTOR
            and teacher == list(range(108100, 108116)) and validation == list(range(108500, 108508))
            and contract['reserved_final_seeds'] == list(SEEDS)
            and type(replicas) is int and replicas >= 2 and len(batches) >= 3
            and all(type(batch) is list and len(batch) * replicas >= 16 for batch in batches),
            'trainer schedule disagrees with the preregistered teacher, reinforcement or validation design')
    reinforcement = [seed for batch in batches for seed in batch]
    require(all(type(seed) is int and 108200 <= seed <= 108399 for seed in reinforcement)
            and len(set(reinforcement)) == len(reinforcement)
            and set(SEEDS).isdisjoint(teacher + validation + reinforcement),
            'trainer reinforcement or validation openings are invalid, repeated or touch holdout')
    pool = plan['pool']
    require(snapshot['revision'] == contract['pool_revision'] == pool['revision']
            and snapshot['preferences_sha256'] == pool['source_file_sha256']
            and snapshot['settings'] == pool['settings'] and snapshot['active'] == pool['active']
            and contract['pool_active_sha256'] == plan['pool_active_sha256'],
            'trainer and evaluator have different fixed revision 5 pools')

    require([pair['seed'] for pair in training['teacher']['pairs']] == teacher,
            'trainer teacher receipt is incomplete')
    validate_cohort(training['original_validation'], validation, 1)
    imitation = training['imitation_validation']
    validate_cohort(imitation, validation, 1)
    previous = imitation['checkpoint_sha256']
    for index, (batch, seeds) in enumerate(zip(training['reinforcement'], batches, strict=True), 1):
        require(batch['batch'] == index and batch['parent_sha256'] == previous,
                'trainer checkpoint ancestry or batch schedule differs')
        validate_cohort(batch['rollout'], seeds, replicas)
        validate_cohort(batch['validation'], validation, 1)
        previous = batch['checkpoint_sha256']
    best = min(training['reinforcement'], key=lambda batch: (batch['validation']['mean_raw_seconds'], batch['batch']))
    require(best['batch'] == training['selected_batch'] and best['checkpoint_sha256'] == release_sha,
            'trainer release selection differs from its sealed validation results')
    return dict(teacher_openings=teacher, validation_openings=validation, reinforcement_openings=batches,
                reinforcement_replicates=replicas, pool_active_sha256=plan['pool_active_sha256'],
                selected_batch=best['batch'], freeze_sha256=training['freeze_sha256'])


def validate_cohort(cohort, seeds, replicas):
    episodes = cohort['episodes']
    require([(row['seed'], row['replicate']) for row in episodes]
            == [(seed, replicate) for seed in seeds for replicate in range(replicas)]
            and cohort['raw_sample_count'] == len(episodes) * len(timing.SEEDS)
            and math.isfinite(cohort['mean_raw_seconds']),
            'trainer executed an incomplete or different cohort')
    gates = list(prior.cup.EXPECTED_GATES)
    for row in episodes:
        clock = row['terminal']
        samples = clock['samples']
        require([s['seed'] for s in samples] == list(timing.SEEDS) and [s['gate'] for s in samples] == gates
                and clock['gates_sha256'] == timing.GATE_SHA and clock['native_calls'] == 1
                and all(math.isfinite(s['raw_seconds']) and s['raw_seconds'] > 0 for s in samples)
                and statistics.fmean(s['raw_seconds'] for s in samples) == clock['mean_raw_seconds'],
                'trainer timing material disagrees with the 36-race protocol')
    require(statistics.fmean(row['terminal']['mean_raw_seconds'] for row in episodes) == cohort['mean_raw_seconds'],
            'trainer cohort mean disagrees with its episode receipts')


def treatment_paths():
    application = subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', ANCESTOR, '--', 'practice_room/application'],
        cwd=ROOT, text=True).splitlines()
    return set(PINNED) | {
        'practice_room/advisor/jc_expanded_pool.py', 'practice_room/advisor/jc_coach_runner.py',
        'practice_room/advisor/jc_coach.py', 'practice_room/advisor/jc_deck_policy.py',
        'practice_room/advisor/jc_deck_trial.py', 'practice_room/advisor/jc_shop.py',
        'practice_room/advisor/facility_planner.py', 'models/island-six-jc-shop-v1.json',
        'train_demo.py', 'ui/__init__.py',
        *(name for name in application if name.endswith('.py')),
    }


def release_contract(plan, baseline_key, expected_sha):
    require(RELEASE.is_file() and TRAINING.is_file(), 'v2 release and final trainer report are required')
    release_sha = evidence.file_sha(RELEASE)
    require(release_sha != PINNED['models/island-jc-joint-v1.json']
            and (expected_sha is None or expected_sha == release_sha), 'v2 release SHA mismatch')
    raw_training = TRAINING.read_bytes()
    training = json.loads(raw_training)
    provenance = training_provenance(training, release_sha, plan)
    model = joint_bundle(release_sha)['model']
    pins = ('serve.py', 'models/island-jc-joint-v1.json', 'practice_room/advisor/jc_joint_actions.py',
            'practice_room/advisor/jc_joint_model.py', 'practice_room/japan_cup/timing.py')
    require(all(training['freeze']['sources']['files'][path] == PINNED[path] for path in pins)
            and model.metadata['pool_active_sha256'] == provenance['pool_active_sha256']
            and model.metadata['freeze_sha256'] == provenance['freeze_sha256']
            and model.metadata['batch'] == provenance['selected_batch'] and model.metadata['phase'] == 'joint',
            'release metadata or frozen inference dependencies differ')
    require(TRAINING.read_bytes() == raw_training, 'trainer report changed during release verification')
    data = dict(release_sha256=release_sha, training_report_sha256=prior.cup.digest(raw_training),
                baseline_key=baseline_key, evaluator_sha256=evidence.file_sha(Path(__file__)),
                treatment_files=evidence.files_sha(treatment_paths()),
                training_provenance=provenance)
    frozen(WORK / 'release-contract.json', data)
    return evidence.digest(data), data


def pair_report(plan, baseline_key, baseline_freeze, baseline, baseline_proof, joint_key, release, joint):
    require([row['seed'] for row in baseline] == [row['seed'] for row in joint] == list(SEEDS),
            'the 16 preregistered pairs are incomplete')
    scenario = evidence.scenario(baseline[0])
    races = plan['race_seeds']
    gates = plan['gates']
    ids = {row['episode_id'] for row in baseline_proof['material']}
    require(len(ids) == len(SEEDS), 'duplicate baseline episode identity')
    pairs = []
    for control, treatment, control_material in zip(baseline, joint, baseline_proof['material'], strict=True):
        require(evidence.scenario(control) == evidence.scenario(treatment) == scenario,
                'race conditions, opponents, native data or seat schedules differ')
        require([r['seed'] for r in control['timing']['samples']] == [r['seed'] for r in treatment['timing']['samples']] == races
                and [r['gate_number'] for r in control['timing']['samples']]
                == [r['gate_number'] for r in treatment['timing']['samples']] == gates,
                'paired race seed or gate differs')
        require(treatment['audit']['model_sha256'] == release['release_sha256']
                and treatment['audit']['deck']['deck'] == treatment['opening']['deck'],
                'treatment receipt refers to a different model or deck')
        validate_trace(treatment['audit']['trace'])
        material = validate_product(treatment, 'joint', joint_key)
        require(material['episode_id'] not in ids, 'reused treatment episode identity')
        ids.add(material['episode_id'])
        pairs.append(dict(seed=control['seed'], baseline=control, joint=treatment,
                          material=dict(baseline=control_material, joint=material)))
    a = [row['timing']['mean_raw_seconds'] for row in baseline]
    b = [row['timing']['mean_raw_seconds'] for row in joint]
    differences = [x - y for x, y in zip(a, b, strict=True)]
    summary = dict(prior.paired(differences), baseline_mean_raw_seconds=statistics.fmean(a),
                   joint_mean_raw_seconds=statistics.fmean(b), paired_seconds_saved=differences,
                   baseline_japan_cup_wins=sum(s['rank'] == 1 for row in baseline for s in row['timing']['samples']),
                   joint_japan_cup_wins=sum(s['rank'] == 1 for row in joint for s in row['timing']['samples']))
    count = sum(len(row['timing']['samples']) for row in (*baseline, *joint))
    require(count == plan['raw_count'], 'raw race panel is incomplete')
    return dict(schema=plan['schema'], status='complete', protocol=plan, baseline_key=baseline_key,
                baseline_freeze=baseline_freeze, joint_key=joint_key, joint_freeze=release,
                baseline_receipt_sha256=evidence.file_sha(WORK / 'baseline-complete.json'),
                evaluation_script_sha256=release['evaluator_sha256'],
                same_race_scenario=scenario, summary=summary, raw_sample_count=count, pairs=pairs)


def save_report(report):
    # Exclusive publication after all 32 episodes and their source materials validate.
    data = prior.planning.base.wire(report)
    with REPORT.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    require(REPORT.read_bytes() == data, 'evaluation report write verification failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('baseline', 'verify-baseline', 'run', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--release-sha256', help='optional independent trainer release pin')
    args = parser.parse_args()
    if args.stage in ('baseline', 'verify-baseline') and args.workers > 4:
        parser.error('baseline is limited to four workers')
    expected_sha = args.release_sha256.lower() if args.release_sha256 else None
    if expected_sha is not None and re.fullmatch(r'[0-9a-f]{64}', expected_sha) is None:
        parser.error('--release-sha256 must contain 64 hexadecimal digits')

    prepare_work()
    with evidence.RoomOwner(WORK):
        verify_ancestry()
        existing = json.loads(REPORT.read_bytes()) if REPORT.is_file() else None
        plan = protocol(existing['protocol'] if existing else None)
        key, contract = baseline_contract(plan, existing['baseline_freeze'] if existing else None)
        print(f'{evidence.now()} controller_pid={os.getpid()} baseline_key={key} workers={args.workers}', flush=True)
        baseline = collect('baseline', key, execute_baseline, min(args.workers, 4),
                           verify=args.stage != 'baseline')
        verify_ancestry()
        require(baseline_contract(plan, contract)[0] == key, 'baseline changed during execution')
        baseline_proof = baseline_receipt(key, baseline)
        if args.stage in ('baseline', 'verify-baseline'):
            return

        require(bool(existing) == (args.stage == 'verify'),
                'use verify for a published report; use run only before publication')
        joint_key, release = release_contract(plan, key, expected_sha)
        print(f'{evidence.now()} joint_key={joint_key} release_sha256={release["release_sha256"]}', flush=True)
        joint = collect('joint', joint_key, execute_joint, args.workers, release['release_sha256'],
                        plan['pool']['settings'], verify=args.stage == 'verify')
        verify_ancestry()
        require(baseline_contract(plan, contract)[0] == key
                and release_contract(plan, key, expected_sha) == (joint_key, release),
                'evaluation dependencies drifted during treatment')
        report = pair_report(plan, key, contract, baseline, baseline_proof, joint_key, release, joint)
        if args.stage == 'verify':
            require(existing == report, 'published report differs from sealed evidence')
        else:
            save_report(report)
        print(f'{evidence.now()} full evaluation verified {len(SEEDS)} pairs, {plan["raw_count"]} samples', flush=True)


if __name__ == '__main__':
    main()
