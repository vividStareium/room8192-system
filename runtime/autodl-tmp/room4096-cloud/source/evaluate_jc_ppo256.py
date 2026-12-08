"""Independent, paired offline Japan Cup evaluation of the frozen JC256 PPO policy."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import combinations
import json
import math
import os
from pathlib import Path
from random import Random
from statistics import fmean
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True

import evaluate_jc_joint_v3 as previous

prior_eval = previous.prior_eval
evidence = previous.evidence
prior = previous.prior
timing = prior_eval.timing
require = evidence.require
ROOT = previous.ROOT
HEAD = 'a087740c8401911635c924eb44162d556ea83616'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-ppo256' / 'evaluation'
REPORT = ROOT / 'models/island-jc-ppo256-evaluation.json'
SEEDS = tuple(range(110900, 110912))


def protocol():
    subprocess.run(['git', 'merge-base', '--is-ancestor', HEAD, 'HEAD'], cwd=ROOT, check=True)
    reference = previous.source_reference()
    old = reference['protocol']
    pool = old['pool']
    prefs = prior_eval.expanded.PoolPreferences()
    live = prefs.read()
    snapshot = prior_eval.snapshot_from_rows(pool['settings'])
    require(evidence.file_sha(prefs.path) == pool['source_file_sha256']
            and live.revision == snapshot.revision and live.settings == snapshot.settings
            and pool['active'] == [list(pair) for pair in sorted(snapshot.active())]
            and len(pool['active']) == 19, 'expected frozen 19-card active pool')
    require(old['race_seeds'] == list(timing.SEEDS) and old['gates'] == list(prior.cup.EXPECTED_GATES)
            and old['gate_sha256'] == timing.GATE_SHA, 'fixed race panel changed')
    plan = dict(schema='jc-ppo256-evaluation/v1', lease='JC256-PPO-EVAL', git_ancestor=HEAD,
                opening_seeds=list(SEEDS), capacity=256, joint='Frozen selected PPO checkpoint; open deck mode',
                endpoint='Baseline minus PPO mean raw seconds, one difference per co-finished opening',
                expected_raw_count=2 * len(SEEDS) * len(timing.SEEDS), pool=pool,
                race_seeds=old['race_seeds'], gates=old['gates'], gate_sha256=old['gate_sha256'],
                character=old['character'], locked_card=old['locked_card'], default_deck=old['default_deck'],
                baseline=old['baseline'])
    prior_eval.frozen(WORK / 'protocol.json', plan)
    return plan, reference


def read_clock(game):
    before = evidence.full_state_digest(game)
    timing._run_cached.cache_clear()
    clock = timing.evaluate_finished(game)
    require(evidence.full_state_digest(game) == before, 'terminal timing mutated the episode')
    if timing.is_finished_product(game):
        require(timing._run_cached.cache_info().misses == 1, 'expected fresh native timing')
        evidence.validate_clock(clock)
    else:
        require(clock['error_code'] == 'not_finished' and not clock['samples']
                and clock['mean_raw_seconds'] is None, 'unfinished product has unexpected timing')
    return clock


def folder_for(arm, key, seed):
    return WORK / key / arm / str(seed)


def execute_baseline(seed, key, work):
    folder = work / key / 'baseline' / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    game = evidence.new_opening(seed)
    opening = prior_eval.save_opening(game, seed, folder)
    require(opening['deck'] == prior_eval.DEFAULT_SLOTS, 'original six-card opening changed')
    print(f'{evidence.now()} started arm=baseline seed={seed} worker_pid={os.getpid()}', flush=True)
    audit = prior.baseline_episode(game, seed, folder)
    terminal_sha = prior.planning.save_snapshot(folder / 'terminal.json', game, f'planning-{seed}')
    record = dict(seed=seed, arm='baseline', worker_pid=os.getpid(), opening=opening,
                  terminal_snapshot_sha256=terminal_sha, terminal_state_sha256=evidence.full_state_digest(game),
                  career=evidence.terminal(game), skill_points=game.skill_pt, audit=audit, timing=read_clock(game))
    evidence.write_record(folder, key, record)
    return os.getpid()


def read_baseline(key, seed, plan, reference):
    folder = folder_for('baseline', key, seed)
    row = prior.cache(folder / 'receipt.json', key)
    require((row['arm'], row['seed'], row['opening']['deck']) == ('baseline', seed, prior_eval.DEFAULT_SLOTS)
            and evidence.file_sha(folder / 'opening.json') == row['opening']['snapshot_sha256']
            and evidence.file_sha(folder / 'terminal.json') == row['terminal_snapshot_sha256'], 'baseline receipt drift')
    if row['timing']['status'] == 'ok':
        previous.verify_race_panel(row, plan, reference['same_race_scenario'])
        row['verified_episode_id'] = prior_eval.validate_product(row, 'baseline', key)['episode_id']
    else:
        terminal = evidence.load_snapshot(folder, 'terminal.json', seed, row['opening']['deck'])
        start = evidence.load_snapshot(folder, 'opening.json', seed, row['opening']['deck'])
        require(not timing.is_finished_product(terminal) and row['timing'] == read_clock(terminal)
                and evidence.full_state_digest(terminal) == row['terminal_state_sha256'],
                'baseline unfinished receipt does not match restored state')
        row['verified_episode_id'] = start._effect_event_history['episode_id']
    return row


def collect_baseline(key, plan, reference, workers, *, verify_only):
    missing = [seed for seed in SEEDS if not (folder_for('baseline', key, seed) / 'receipt.json').exists()]
    require(not verify_only or not missing, f'baseline receipts missing: {missing}')
    evidence.run_arms([(('baseline', seed), execute_baseline, (seed, key, WORK)) for seed in missing], workers)
    return [read_baseline(key, seed, plan, reference) for seed in SEEDS]


def difference_kind(seconds):
    if seconds is None:
        return 'unavailable'
    if seconds > 0:
        return 'faster'
    if seconds < 0:
        return 'slower'
    return 'tie'


def compare_pair(baseline, ppo):
    seed = baseline['seed']
    require(ppo['seed'] == seed, 'paired opening seeds do not match')
    left, right = baseline['timing'], ppo['timing']
    same_deck = baseline['opening']['deck'] == ppo['opening']['deck']
    opening_fields = ('rng_sha256', 'content_identity')
    if same_deck:
        left_fields, right_fields = (arm['opening']['state_fields_sha256'] for arm in (baseline, ppo))
        history = {'_effect_event_history', 'effect_event_history'}
        require(all(baseline['opening'][key] == ppo['opening'][key] for key in opening_fields)
                and all(left_fields.get(k) == right_fields.get(k) for k in (left_fields.keys() | right_fields.keys()) - history),
                f'{seed}: same seed and ordered deck produced different initial state')
    before, after = ([tuple(slot[k] for k in ('card_id', 'level')) for slot in arm['opening']['deck']]
                     for arm in (baseline, ppo))
    old_ids = Counter(card for card, _ in before)
    new_ids = Counter(card for card, _ in after)
    removed = sorted((Counter(before) - Counter(after)).elements())
    added = sorted((Counter(after) - Counter(before)).elements())
    timed = left['status'] == right['status'] == 'ok'
    difference = left['mean_raw_seconds'] - right['mean_raw_seconds'] if timed else None
    race_deltas = []
    if timed:
        require(evidence.scenario(baseline) == evidence.scenario(ppo), 'paired race scenarios differ')
        for old, new in zip(left['samples'], right['samples'], strict=True):
            require(all(old[k] == new[k] for k in ('seed', 'gate_number', 'horse_number', 'frame_number',
                                                  'player_index', 'player_id', 'opponent_horse_numbers')),
                    f'{seed}: race inputs did not pair by seed, gate and opponent order')
            race_deltas.append(dict(race_seed=old['seed'], gate=old['gate_number'],
                                    baseline_minus_ppo_raw_seconds=old['raw_seconds'] - new['raw_seconds']))
    return dict(seed=seed, baseline=baseline, ppo=ppo, comparison=dict(
        baseline_minus_ppo_raw_seconds=difference, outcome=difference_kind(difference), race_deltas=race_deltas,
        rng_changed=baseline['opening']['rng_sha256'] != ppo['opening']['rng_sha256'],
        card_replacements=(old_ids - new_ids).total(), profile_replacements=len(removed),
        slots_changed=sum(a != b for a, b in zip(before, after, strict=True)),
        removed_profiles=[list(p) for p in removed], added_profiles=[list(p) for p in added]))


def summarize(pairs):
    comparisons = [row['comparison'] for row in pairs]
    differences = [c['baseline_minus_ppo_raw_seconds'] for c in comparisons]
    timed = [value for value in differences if value is not None]
    race_signs = Counter(difference_kind(row['baseline_minus_ppo_raw_seconds'])
                         for c in comparisons for row in c['race_deltas'])
    arms = {}
    for arm in ('baseline', 'ppo'):
        rows = [pair[arm] for pair in pairs]
        finishes = [row for row in rows if row['timing']['status'] == 'ok']
        deck_counts = Counter(json.dumps(row['opening']['deck'], sort_keys=True) for row in rows)
        arms[arm] = dict(finished=len(finishes),
                         unfinished=[dict(seed=row['seed'], reason=row['timing']['reason'], career=row['career'])
                                     for row in rows if row['timing']['status'] != 'ok'],
                         mean_raw_seconds=fmean(row['timing']['mean_raw_seconds'] for row in finishes)
                         if finishes else None,
                         wins=sum(sample['rank'] == 1 for row in finishes for sample in row['timing']['samples']),
                         decks=[dict(deck=json.loads(deck), openings=count)
                                for deck, count in sorted(deck_counts.items())])
    return dict(arms=arms, planned_pairs=len(pairs), both_finished=len(timed),
                baseline_only_finished=sum(row['baseline']['timing']['status'] == 'ok'
                                           and row['ppo']['timing']['status'] != 'ok' for row in pairs),
                ppo_only_finished=sum(row['ppo']['timing']['status'] == 'ok'
                                      and row['baseline']['timing']['status'] != 'ok' for row in pairs),
                neither_finished=sum(all(row[arm]['timing']['status'] != 'ok' for arm in ('baseline', 'ppo'))
                                     for row in pairs),
                full_panel_effect=prior.paired(timed) if len(timed) == len(SEEDS) == len(pairs) else None,
                co_finished_effect=prior.paired(timed),
                paired_race_outcomes={label: race_signs[label] for label in ('faster', 'tie', 'slower')},
                card_replacement_counts=dict(sorted(Counter(str(c['card_replacements']) for c in comparisons).items())),
                profile_replacement_counts=dict(sorted(Counter(str(c['profile_replacements']) for c in comparisons).items())))


def checked_deck(deck, plan):
    profiles = [tuple(slot) for slot in deck]
    require(len(profiles) == 6 and len({card for card, _ in profiles}) == 6
            and profiles.count(tuple(plan['locked_card'])) == 1
            and set(profiles) <= {tuple(pair) for pair in plan['pool']['active']},
            'actual open deck must be six distinct active cards including Tucker Lv50')
    return [dict(card_id=card, level=level) for card, level in profiles]


def application_pins():
    protected = ('serve.py', 'models/island-jc-joint-v1.json', 'models/island-jc-joint-v3-128.json',
                 'models/island-jc-joint-v3-128-training.json', 'models/island-jc-joint-v3-128-evaluation.json')
    pins = evidence.files_sha(protected)
    defaults = (ROOT / 'serve.py').read_text(encoding='utf-8')
    require("_JC_JOINT_PATH = _ADVISOR_PATH.with_name('island-jc-joint-v1.json')" in defaults
            and f"_JC_JOINT_RELEASE_SHA256 = '{pins['models/island-jc-joint-v1.json']}'" in defaults,
            'practice UI default model changed')
    for name in protected[2:]:
        original = subprocess.check_output(['git', 'show', f'{HEAD}:{name}'], cwd=ROOT)
        require(prior.cup.digest(original) == pins[name], f'128 artifact changed: {name}')
    return pins


def compact_trace(episode):
    rows = []
    for step in episode['trace']:
        options = step['options']
        log_probs = step['log_probs']
        logits = step['logits']
        selected = step['selected']
        require(step['sampled'] is False and step['draw'] is None and 'fork_baseline' not in step
                and 0 <= selected < len(options) == len(log_probs) == len(logits)
                and all(math.isfinite(p) for p in (*logits, *log_probs))
                and len({option['id'] for option in options}) == len(options)
                and log_probs[selected] == max(log_probs)
                and selected == min(range(len(options)), key=lambda i: (-logits[i], str(options[i]['id'])))
                and step['selected_id'] == step['argmax_id'] == options[selected]['id']
                and step['choice'] == options[selected]['choice'], 'trace step was not greedy deployment')
        rows.append(dict(kind=step['kind'], turn=step['turn'], selected_id=step['selected_id'],
                         candidate_count=len(options), selected_log_probability=log_probs[selected],
                         choice=step['choice'], executed=step['executed'],
                         **{name: step[name] for name in ('serial', 'swap_probability', 'multi_probability')
                            if name in step}))
    counts = dict(Counter(row['kind'] for row in rows))
    require(counts == episode['decision_counts'], 'trace does not cover the actual decisions')
    return rows


def sequential_deck_proof(episode, space, plan, *, model=None, train=None):
    from practice_room.advisor.jc_joint_actions import final_slots

    trace = episode['trace']
    require(len(trace) >= 5 and all(s['kind'] == 'deck' for s in trace[:5])
            and all(s['kind'] != 'deck' for s in trace[5:]) and episode['decision_counts']['deck'] == 5,
            'expected exactly five consecutive sequential deck decisions')
    prefix = (tuple(plan['locked_card']),)
    deck_proof = []
    for step_index, step in enumerate(trace[:5], 1):
        options = step['options']
        pairs = [tuple(v['choice']) for v in options]
        legal = {pair for pair in space.legal(prefix) if space.cards[pair][0] != plan['character']}
        require(step['deck_step'] == step_index and tuple(map(tuple, step['prefix'])) == prefix
                and set(pairs) == legal and len(pairs) == len(legal),
                'a deck prefix dropped legal card profiles, duplicated them, or changed the prefix')
        selected = step['selected']
        log_probs = step['log_probs']
        probabilities = [math.exp(logp) for logp in log_probs]
        require(0 <= selected < len(options) == len(probabilities)
                and step['selected_id'] == options[selected]['id'] and step['logp'] == log_probs[selected]
                and all(math.isfinite(p) and p > 0 for p in probabilities)
                and math.isclose(math.fsum(probabilities), 1.0, abs_tol=1e-12, rel_tol=0.0)
                and tuple(step['choice']) == tuple(step['executed']) == pairs[selected]
                and step['conditional_probability'] == probabilities[selected],
                'deck decision probabilities are not bound to its executed card')
        if step['sampled']:
            draw = step['draw']
            if len(options) == 1:
                require(draw is None and selected == 0, 'singleton deck choice must not draw RNG')
            else:
                require(type(draw) is float and 0.0 <= draw < 1.0
                        and selected == next((i for i in range(len(probabilities))
                                             if draw < math.fsum(probabilities[:i + 1])), len(options) - 1),
                        'recorded training deck draw selects a different card')
        else:
            require(step['draw'] is None and selected == step['argmax_index'], 'deck replay is not greedy')
        if model is not None:
            fresh_options = train.deck_api().card_options(space, prefix)
            reference_id = train.deck_api().reference_id(space, prefix, fresh_options)
            require(fresh_options == options and reference_id == step['reference_id']
                    and train.reference_probability('deck', len(options)) == step['reference_probability'],
                    'independent deck features or reference policy changed')
            replay = train.core_api().decide(model, 'deck', options, step['reference_id'],
                                             reference_probability=step['reference_probability'], rng=None)
            require(all(step[key] == replay[key] for key in ('selected_id', 'argmax_index', 'logits', 'log_probs', 'logp')),
                    'independent checkpoint replay changed a deck choice or probability')
        deck_proof.append(dict(prefix=[list(card) for card in prefix], chosen=list(pairs[selected]),
                               selected_id=step['selected_id'], reference_id=step['reference_id'],
                               probability=probabilities[selected], log_probability=log_probs[selected],
                               candidates=[dict(profile=list(card), id=option['id'], probability=probability)
                                           for card, option, probability in zip(pairs, options, probabilities, strict=True)]))
        prefix += (pairs[selected],)
        require(tuple(map(tuple, step['prefix_after'])) == prefix, 'recorded deck prefix did not advance by one card')
    actual = tuple(map(tuple, episode['deck']))
    original = {(slot['card_id'], slot['level']) for slot in plan['default_deck']}
    opening = episode['opening_selection']
    path_logp = math.fsum(step['log_probability'] for step in deck_proof)
    require(final_slots(prefix) == actual == tuple(map(tuple, trace[4]['final_deck']))
            and episode['deck_swaps'] == len(set(actual) - original)
            and tuple(map(tuple, opening['ordered_picks'])) == prefix[1:]
            and opening['path_logp'] == path_logp and opening['path_probability'] == math.exp(path_logp),
        'five executed deck choices did not produce the actual ordered slots and swap count')
    return dict(picks=deck_proof, path_log_probability=path_logp, path_probability=opening['path_probability'])


def execute_ppo(seed, key, work, release, plan):
    import train_jc_ppo256 as train

    # This evaluator consumes the historical argmax release and its exact trainer.
    require(release['deployment']['policy'] == 'deterministic argmax'
            and evidence.file_sha(Path(train.__file__)) == release['sources']['files']['train_jc_ppo256.py']
            and not hasattr(train, 'POLICY_MODE'),
            'Historical argmax replay requires the original frozen trainer source')
    folder = work / key / 'ppo' / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(release['checkpoint_path'])
    require(evidence.file_sha(checkpoint) == release['checkpoint_sha256'], 'checkpoint moved before load')
    model = train.load_model(checkpoint)
    require(model.hidden_size == 256 and evidence.file_sha(checkpoint) == release['checkpoint_sha256'],
            'checkpoint moved during load or has the wrong capacity')
    space = train.team_space(release['training_pool'])
    require(set(space.cards) == {tuple(pair) for pair in plan['pool']['active']}, 'deployment team space drift')
    opening_factory = train.v3.new_game
    clock = timing.evaluate_finished
    actual_games = []
    native_results = []

    def capture_opening(opening_seed, deck):
        require(opening_seed == seed and not actual_games, 'expected exactly one fresh deployment opening')
        game = opening_factory(opening_seed, deck)
        require(evidence.deck_rows(game) == checked_deck(deck, plan), 'live Practice slots changed')
        actual_games.append((game, prior_eval.save_opening(game, seed, folder), train.rng_sha(game),
                             game.display_stats, dict(game.aptitudes), game.hp))
        return game

    def capture_clock(game):
        require(actual_games and game is actual_games[0][0] and not native_results,
                'expected one native clock call on the sole deployment episode')
        result = clock(game)
        native_results.append(result)
        return result

    def reject_fork(*_args, **_kwargs):
        raise ValueError('fork estimation entered the independent greedy deployment')

    print(f'{evidence.now()} started arm=ppo seed={seed} worker_pid={os.getpid()}', flush=True)
    with (patch.object(train.v3, 'new_game', capture_opening),
          patch.object(timing, 'evaluate_finished', capture_clock),
          patch.object(train, 'estimate_forks', reject_fork),
          patch.object(train.runner, 'fork_episode', reject_fork),
          patch.object(train.runner.runner, 'fork_game', reject_fork)):
        episode = train.play_episode(seed, model, space, deck_mode='open', include_trace=True, include_game=False)
    require(len(actual_games) == 1 and episode['seed'] == seed and episode['deck_mode'] == 'open'
            and episode['action_selection'] == 'argmax' and episode['policy_seed'] is None
            and episode['forks'] is None and episode['profile']['fork_evaluation'] == 0.0
            and episode['checkpoint_sha256'] == release['model_sha256'], 'wrong greedy deployment path or checkpoint')
    game, opening, rng_sha, stats, aptitudes, hp = actual_games[0]
    deck = checked_deck(episode['deck'], plan)
    runner_opening = episode['opening']
    require(opening['deck'] == evidence.deck_rows(game) == deck and runner_opening['seed'] == seed
            and (runner_opening['rng_sha256'], runner_opening['stats'], runner_opening['aptitudes'], runner_opening['hp'])
            == (rng_sha, stats, aptitudes, hp)
            and episode['deck_swaps'] == len({(r['card_id'], r['level']) for r in deck} - set(train.DEFAULT_DECK)),
            'runner opening or chosen deck differs from the actual Practice state')
    terminal = episode['terminal']
    if terminal['status'] == 'ok':
        require(len(native_results) == 1 and timing.is_finished_product(game), 'missing native terminal clock')
        result = native_results[0]
        evidence.validate_clock(result)
        previous.match_training_clock(terminal, result)
        require(terminal['full_samples'] == result['samples'] and result['export']['deck'] == deck,
                'runner full race panel or terminal deck differs from native evidence')
    else:
        require(terminal['status'] == 'eliminated' and game.failed and not native_results
                and terminal['mean_raw_seconds'] is None and not terminal['samples'],
                'unfinished PPO terminal has a claimed timing result or is not an elimination')
        result = clock(game)
        require(result['error_code'] == 'not_finished' and not result['samples'], 'failed product cannot be timed')
    trace = compact_trace(episode)
    deck_trace = sequential_deck_proof(episode, space, plan, model=model, train=train)
    terminal_sha = prior.planning.save_snapshot(folder / 'terminal.json', game, f'planning-{seed}')
    audit = dict(trace=trace, deck_trace=deck_trace, model_sha256=release['model_sha256'],
                 checkpoint_sha256=release['checkpoint_sha256'],
                 decision_counts=episode['decision_counts'], opening_choice_swaps=episode['deck_swaps'],
                 runner_opening=runner_opening, terminal_reward=episode['terminal_reward'],
                 action_selection=episode['action_selection'], fork_count=0, native_clock_calls=len(native_results))
    row = dict(seed=seed, arm='ppo', worker_pid=os.getpid(), opening=opening, audit=audit, timing=result,
               terminal_snapshot_sha256=terminal_sha, terminal_state_sha256=evidence.full_state_digest(game),
               career=evidence.terminal(game), skill_points=game.skill_pt)
    evidence.write_record(folder, key, row)
    return os.getpid()


def read_ppo(key, release, seed, plan, reference):
    folder = folder_for('ppo', key, seed)
    row = prior.cache(folder / 'receipt.json', key)
    slots = row['opening']['deck']
    deck = [(r['card_id'], r['level']) for r in slots]
    audit = row['audit']
    require((row['arm'], row['seed'], row['opening']['seed']) == ('ppo', seed, seed)
            and checked_deck(deck, plan) == slots and audit['action_selection'] == 'argmax'
            and audit['fork_count'] == 0 and audit['model_sha256'] == release['model_sha256']
            and audit['checkpoint_sha256'] == release['checkpoint_sha256']
            and len(audit['deck_trace']['picks']) == audit['decision_counts']['deck'] == 5
            and {tuple(plan['locked_card']), *(tuple(step['chosen']) for step in audit['deck_trace']['picks'])} == set(deck)
            and evidence.file_sha(folder / 'opening.json') == row['opening']['snapshot_sha256']
            and evidence.file_sha(folder / 'terminal.json') == row['terminal_snapshot_sha256'], 'PPO receipt drift')
    if row['timing']['status'] == 'ok':
        previous.verify_race_panel(row, plan, reference['same_race_scenario'])
        row['verified_episode_id'] = prior_eval.validate_product(row, 'ppo', key)['episode_id']
    else:
        terminal = evidence.load_snapshot(folder, 'terminal.json', seed, slots)
        start = evidence.load_snapshot(folder, 'opening.json', seed, slots)
        require(terminal.failed and row['timing'] == read_clock(terminal)
                and row['terminal_state_sha256'] == evidence.full_state_digest(terminal), 'unfinished PPO receipt drift')
        row['verified_episode_id'] = start._effect_event_history['episode_id']
    return row


def collect_ppo(key, release, plan, reference, workers, *, verify_only):
    missing = [seed for seed in SEEDS if not (folder_for('ppo', key, seed) / 'receipt.json').exists()]
    require(not verify_only or not missing, f'PPO receipts missing: {missing}')
    worker_release = {k: release[k] for k in ('checkpoint_path', 'checkpoint_sha256', 'model_sha256', 'training_pool')}
    if missing:
        # The training runtime is Python 3.13, which has no terminate_workers API.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(execute_ppo, seed, key, WORK, worker_release, plan): seed for seed in missing}
            try:
                for index, job in enumerate(as_completed(jobs), 1):
                    print(f'{evidence.now()} {index}/{len(jobs)} arm=ppo seed={jobs[job]} worker_pid={job.result()}', flush=True)
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
    return [read_ppo(key, release, seed, plan, reference) for seed in SEEDS]


def assert_disjoint(sources):
    for name, ids in sources.items():
        require(all(type(seed) is int for seed in ids), f'{name} has a non-integer seed')
        overlap = sorted(set(ids) & set(SEEDS))
        require(not overlap, f'holdout seed leakage in {name}: {overlap}')


def training_panel(terminal, plan, reference):
    if terminal['status'] != 'ok':
        require(terminal['status'] == 'eliminated' and terminal['mean_raw_seconds'] is None
                and not terminal['samples'], 'training elimination has asserted a race time')
        return None
    samples = terminal['full_samples']
    previous.verify_race_panel(dict(arm='training', seed='receipt', timing=dict(
        preset=terminal['preset'], engine=terminal['engine'], samples=samples)), plan, reference['same_race_scenario'])
    seconds = [sample['raw_seconds'] for sample in samples]
    require(len(seconds) == 36 and all(math.isfinite(x) and x > 0 for x in seconds)
            and fmean(seconds) == terminal['mean_raw_seconds'], 'training raw timing material differs')
    return terminal['mean_raw_seconds']


def training_forks(row, job, plan, reference):
    forks = row.get('forks')
    expected = job['fork_seeds']
    require((forks is not None) == (bool(expected) and not row['failed']), 'targeted training branch coverage differs')
    if forks is None:
        return None
    branches = forks['branches']
    require([entry['policy_seed'] for entry in branches] == expected and len(branches) == 2
            and forks['main_unchanged'] is True and forks['pre_fork_sha256'] == forks['post_fork_sha256']
            and all(entry['pre_fork_sha256'] == forks['pre_fork_sha256'] for entry in branches),
            'training forks do not preserve a common source state with distinct policy RNG seeds')
    values = [training_panel(entry['receipt']['terminal'], plan, reference) for entry in branches]
    reward = forks['mean_reward']
    marked_steps = [step for step in row['trace'] if 'fork_baseline' in step]
    require(all(t is not None and -t == entry['receipt']['reward'] for t, entry in zip(values, branches, strict=True))
            and reward == -fmean(values) and len(marked_steps) == 1 and marked_steps[0]['kind'] == 'shop_final'
            and marked_steps[0]['fork_baseline'] == row['terminal_reward'] + row['terminal']['mean_raw_seconds'] + reward,
            'targeted value estimate differs from its finished 36-race continuations')
    main_step = marked_steps[0]
    for branch in branches:
        first = branch['receipt']['trace'][0]
        require(first['sampled'] is True and first['kind'] == 'shop_final'
                and all(first[key] == main_step[key] for key in ('options', 'logits', 'reference_id',
                        'reference_probability', 'rng_before_sha256')), 'training continuation changed the target policy state')
    return dict(opening_seed=job['seed'], policy_seeds=expected, branch_raw_mean_seconds=values,
                mean_negative_raw_reward=reward, training_value_estimate=marked_steps[0]['fork_baseline'],
                pre_fork_sha256=forks['pre_fork_sha256'])


def check_training_episodes(train, train_dir, frozen, freeze_sha, plan, reference):
    root = train_dir / 'episodes'
    inventory = set(root.glob('*/*.json.gz'))
    manifests = sorted(root.glob('*/manifest.json'))
    require(bool(manifests), 'sealed training episode manifests missing')
    batches = {name: (mode, seeds) for name, mode, seeds in frozen['batches']}
    validation = frozen['validation_seeds']
    space = train.team_space(frozen['pool'])
    cohort_proofs = {}
    sources = {}
    for path in manifests:
        manifest = train.read(path)
        name = path.parent.name
        is_rollout = name in batches
        jobs = manifest['jobs']
        modes = {job['deck_mode'] for job in jobs}
        require(jobs and len(modes) == 1 and name == manifest['name']
                and manifest['freeze_sha256'] == freeze_sha, f'manifest identity differs: {path}')
        mode, seeds = batches[name] if is_rollout else (next(iter(modes)), validation)
        require(jobs == train.make_jobs(name, mode, seeds, sample=is_rollout), f'frozen jobs differ: {path}')
        checkpoint_sha = manifest['checkpoint_sha256']
        raw_files = []
        mean_times = []
        comparison_seconds = []
        forks = []
        sampled_decisions = deck_actions = deck_credit_examples = 0
        sampled_multi_finishes = 0
        for job, receipt in zip(jobs, manifest['receipts'], strict=True):
            expected = path.parent / f"{job['seed']}.json.gz"
            require(Path(receipt['path']) == expected.relative_to(train_dir) and expected in inventory
                    and receipt['seed'] == job['seed'] and evidence.file_sha(expected) == receipt['sha256'],
                    f'training receipt unbound or changed: {expected}')
            inventory.remove(expected)
            row = train.read(expected)
            require((row['seed'], row['job'], row['freeze_sha256'], row['checkpoint_sha256'], row['pid'])
                    == (job['seed'], job, freeze_sha, checkpoint_sha, receipt['pid']), 'training opening identity differs')
            if job['mode'] != 'strict':
                require(row['opening']['seed'] == row['seed'] and row['deck'] == row['opening']['deck']
                        and row['model_sha256'] == checkpoint_sha and row['policy_seed'] == job['policy_seed']
                        and row['action_selection'] == ('sample' if is_rollout else 'argmax'),
                        'training receipt action provenance differs')
                if mode == 'open':
                    sequential_deck_proof(row, space, plan)
                sampled = [step for step in row['trace'] if step['sampled']]
                require(len(sampled) == (sum(row['decision_counts'].values()) if is_rollout else 0),
                        'training receipt did not sample the declared policy steps')
                if is_rollout:
                    rng = Random(job['policy_seed'])
                    require(all(step['draw'] == (rng.random() if len(step['options']) > 1 else None)
                                for step in sampled), 'rollout does not reproduce its recorded policy RNG sequence')
                sampled_decisions += len(sampled)
                deck_actions += sum(step['kind'] == 'deck' for step in sampled)
                deck_credit_examples += sum(step['kind'] == 'deck' and len(step['options']) > 1 for step in sampled)
            value = training_panel(row['terminal'], plan, reference)
            reward = frozen['reward_center'] - value if value is not None else frozen['failure_reward']
            require(row['terminal_reward'] == reward and row['failed'] is (value is None), 'training objective differs')
            mean_times.append(value)
            sampled_multi_finishes += is_rollout and mode == 'open' and value is not None and row['deck_swaps'] >= 2
            comparison_seconds.append(frozen['reward_center'] - reward)
            raw_files.append(receipt)
            fork = training_forks(row, job, plan, reference)
            if fork is not None:
                forks.append(fork)
        sources[f'{name}.openings'] = [entry['seed'] for entry in raw_files]
        sources[f'{name}.policy_rng'] = [job['policy_seed'] for job in jobs if job['policy_seed'] is not None]
        sources[f'{name}.fork_policy_rng'] = [seed for job in jobs for seed in job['fork_seeds']]
        cohort_proofs[name] = dict(role='sampled_ppo_rollout' if is_rollout else 'greedy_validation_or_control',
                                   deck_mode=mode, checkpoint_sha256=checkpoint_sha,
                                   manifest_sha256=evidence.file_sha(path), openings=sources[f'{name}.openings'],
                                   finished=sum(t is not None for t in mean_times),
                                   comparison_seconds=fmean(comparison_seconds), forks=forks, receipts=raw_files,
                                   sampled_decisions=sampled_decisions, sampled_deck_actions=deck_actions,
                                   sampled_deck_credit_examples=deck_credit_examples,
                                   sampled_multi_swap_finishes=sampled_multi_finishes)
        if 'strict_origin' in manifest:
            require(name == 'strict' and checkpoint_sha is None, 'only the model-independent strict control can be reused')
            cohort_proofs[name]['strict_origin'] = manifest['strict_origin']
    require(not inventory, f'unmanifested training receipts: {sorted(inventory)}')
    assert_disjoint(sources)
    return cohort_proofs, sources


def verify_update(train, train_dir, index, batch, parent, rollout, validation):
    name = batch['name']
    update = batch['update']
    checkpoint = train_dir / 'checkpoints' / f'{name}.json'
    update_path = checkpoint.with_name(f'{name}-update.json')
    child_sha = evidence.file_sha(checkpoint)
    parent_sha = evidence.file_sha(parent)
    require(update == train.read(update_path) and update['checkpoint_sha256'] == child_sha != parent_sha
            and rollout['checkpoint_sha256'] == parent_sha and validation['checkpoint_sha256'] == child_sha
            and update['binding'] == dict(parent_sha256=parent_sha, rollout_sha256=rollout['manifest_sha256'],
                                          optimizer_seed=train.INIT_SEED + index), f'{name}: broken PPO update chain')
    deltas = train.parameter_deltas(train.load_model(parent), train.load_model(checkpoint))
    for key in ('by_parameter', 'actor_heads_l2'):
        require(deltas[key].keys() == update['parameter_delta'][key].keys()
                and all(math.isclose(value, update['parameter_delta'][key][param], rel_tol=1e-12, abs_tol=1e-14)
                        for param, value in deltas[key].items()), f'{name}: parameter update differs from file bytes')
    ppo = update['ppo']
    forks = rollout['forks']
    fork_baselines = [fork['training_value_estimate'] for fork in forks]
    overrides = ppo['fork_overrides']
    deck_credits = 5 * len(rollout['openings']) if batch['deck_mode'] == 'open' else 0
    require(ppo['episodes'] == len(rollout['openings']) and ppo['steps'] == rollout['sampled_decisions'] > 0
            and ppo['failed_episodes'] == len(rollout['openings']) - rollout['finished']
            and ppo['fork_baseline_count'] == ppo['fork_override_count'] == len(forks) == len(overrides)
            and [row['fork_baseline'] for row in overrides] == fork_baselines
            and all(row['applied'] and row['kind'] == 'shop_final'
                    and row['actor_advantage'] == row['terminal_reward'] - row['fork_baseline'] for row in overrides)
            and deltas['critic_l2'] > 0 and any(delta > 0 for delta in deltas['actor_heads_l2'].values())
            and (deltas['actor_heads_l2']['deck'] > 0) == (batch['deck_mode'] == 'open')
            and ppo['deck_steps'] == rollout['sampled_deck_actions'] == deck_credits
            and ppo['deck_credit_count'] == rollout['sampled_deck_credit_examples'],
            f'{name}: PPO step, deck credit, targeted estimate or parameter evidence failed')
    return checkpoint, dict(name=name, deck_mode=batch['deck_mode'], parent_sha256=parent_sha,
                            checkpoint_sha256=child_sha, update_receipt_sha256=evidence.file_sha(update_path),
                            update_seconds=update['update_seconds'], sampled_steps=ppo['steps'],
                            objective_audit=dict(before=ppo['before'], after=ppo['after']),
                            parameter_delta=deltas, sampled_deck_actions=deck_credits,
                            deck_credits=ppo['deck_credit_count'], branch_overrides=overrides,
                            branch_estimates=forks, validation_seconds=validation['comparison_seconds'])


def verify_training(plan, reference, train_dir, expected_sha):
    import numpy
    import train_jc_ppo256 as train

    require(not hasattr(train, 'POLICY_MODE'),
            'Historical argmax evaluation requires the original frozen trainer source')
    report_path, checkpoint = train.REPORT, train.RELEASE
    require(report_path.is_file() and checkpoint.is_file(), 'complete training report and frozen selected checkpoint pending')
    training = train.read(report_path)
    report_sha = evidence.file_sha(report_path)
    release_sha = evidence.file_sha(checkpoint)
    frozen = training['freeze']
    freeze_path = train_dir / 'freeze.json'
    freeze_sha = evidence.file_sha(freeze_path)
    pool = plan['pool']
    pool_material = dict(revision=pool['revision'], preferences_sha256=pool['source_file_sha256'],
                         settings=pool['settings'], active=pool['active'])
    require(training['schema'] == 'jc-ppo256-training/v1' and training['status'] == 'complete'
            and training['holdout_used_for_training_or_selection'] is False and frozen['holdout_used'] is False
            and training['evaluation_entry'] == 'train_jc_ppo256.play_episode'
            and training['release_sha256'] == training['model_sha256'] == release_sha
            and (expected_sha is None or expected_sha == release_sha)
            and training['freeze_sha256'] == freeze_sha and train.read(freeze_path) == frozen
            and training['source_sha256'] == frozen['sources']['files']['train_jc_ppo256.py']
            and Path(training['training_work']).resolve() == train_dir
            and frozen['base'] == HEAD and frozen['hidden_size'] == 256
            and frozen['python'] == sys.version and frozen['numpy'] == numpy.__version__
            and frozen['pool'] == pool_material and frozen['race_seeds'] == plan['race_seeds']
            and frozen['gate_sha256'] == plan['gate_sha256']
            and train.wire(train.dependencies()) == train.wire(frozen['sources']),
            'checkpoint, training freeze, active pool, environment or source differs')
    require(frozen['validation_seeds'] == list(train.VALIDATION)
            and frozen['batches'] == json.loads(train.wire(train.BATCHES))
            and frozen['fork_targets'] == list(train.FORK_TARGETS), 'training cohorts changed from the executed source')
    require(frozen['schema'] == 'jc-ppo256-training-freeze/v2' and frozen['deterministic'] == 'argmax'
            and 'deck_candidates' not in frozen
            and frozen.get('deck_swap_candidates') is None,
            'shortlisted checkpoint is ineligible; need five full-prefix deck decisions')
    locked = tuple(plan['locked_card'])
    space = train.team_space(pool_material)
    original = {(slot['card_id'], slot['level']) for slot in plan['default_deck']}
    eligible_cards = [card for card in space.legal((locked,)) if space.cards[card][0] != plan['character']]
    complete_decks = Counter(str(len(set(picks) - original)) for picks in combinations(eligible_cards, 5)
                             if len({space.cards[card][0] for card in picks}) == 5)
    require(set(complete_decks) == set(map(str, range(6))) and complete_decks['0'] == 1
            and complete_decks == frozen['complete_decks_by_swap'], 'training deck domain does not cover 0–5 replacements')

    proofs, sources = check_training_episodes(train, train_dir, frozen, freeze_sha, plan, reference)
    old_128 = json.loads(previous.REPORT.read_bytes())
    historical = old_128['joint_freeze']['training_openings']
    sources.update({'declared.ppo_initialization': [frozen['init_seed']],
                    'declared.ppo_validation': frozen['validation_seeds'],
                    'declared.ppo_rollout': [seed for _, _, group in frozen['batches'] for seed in group],
                    'declared.ppo_fork_openings': frozen['fork_targets'],
                    'historical.v3_128_holdout': old_128['protocol']['opening_seeds'],
                    'historical.v3_128_teacher': historical['teacher'],
                    'historical.v3_128_validation': historical['validation'],
                    'historical.v3_128_reinforcement': [s for group in historical['reinforcement'] for s in group],
                    'historical.v3_128_reserve': [s for group in historical['eligible_reserve'] for s in group]})
    assert_disjoint(sources)

    summaries = {'strict': training['strict_baseline'], 'validation-initial-fixed': training['initial_fixed'],
                 'validation-pre-joint-open': training['pre_joint_open']}
    expected_batches = [group[0] for group in frozen['batches']]
    require([b['name'] for b in training['batches']] == expected_batches, 'missing frozen PPO stages')
    for batch in training['batches']:
        name = batch['name']
        summaries.update({name: batch['rollout'], f'validation-{name}': batch['validation']})
    require(proofs.keys() == summaries.keys(), 'training report must reference every frozen episode cohort')
    for name, summary in summaries.items():
        proof = proofs[name]
        require(summary['manifest']['manifest_sha256'] == proof['manifest_sha256']
                and summary['manifest']['receipts'] == proof['receipts']
                and summary['comparison_seconds'] == proof['comparison_seconds']
                and summary['episodes'] == len(proof['openings']), f'{name}: sealed cohort totals differ')

    parent = train_dir / 'checkpoints' / 'initial.json'
    require(evidence.file_sha(parent) == training['initial_checkpoint_sha256']
            == proofs['validation-initial-fixed']['checkpoint_sha256'] and proofs['strict']['checkpoint_sha256'] is None,
            'initial/strict checkpoint provenance changed')
    updates = []
    for i, batch in enumerate(training['batches'], 1):
        name = batch['name']
        parent, update = verify_update(train, train_dir, i, batch, parent, proofs[name], proofs[f'validation-{name}'])
        updates.append(update)
    eligible = [u for u in updates if u['deck_mode'] == 'open']
    require(bool(eligible), 'no eligible sequential deck PPO checkpoints')
    sampled_multi_finishes = sum(proofs[u['name']]['sampled_multi_swap_finishes'] for u in eligible)
    require(training['sampled_multi_deck_finishes'] == sampled_multi_finishes
            and training['fork_targets_completed'] == sum(len(u['branch_estimates']) for u in eligible),
            'training multi-swap finishes or fork target counts differ from sealed receipts')
    chosen = min(eligible, key=lambda u: (u['validation_seconds'], u['name']))
    require(chosen['name'] == training['selected_batch'] and chosen['checkpoint_sha256'] == release_sha,
            'selected checkpoint does not win frozen validation criteria')
    ancestry = updates[:updates.index(chosen) + 1]
    model = train.load_model(checkpoint)
    require(model.hidden_size == 256 and train.model_sha(model) == release_sha
            and evidence.file_sha(report_path) == report_sha and evidence.file_sha(checkpoint) == release_sha,
            'release moved during independent review')
    return dict(checkpoint_path=str(checkpoint), checkpoint_sha256=release_sha, model_sha256=release_sha,
                selected_batch=chosen['name'], training_report_sha256=report_sha, training_freeze_sha256=freeze_sha,
                checkpoint_file_mtime_utc=datetime.fromtimestamp(checkpoint.stat().st_mtime, tz=timezone.utc).isoformat(),
                training_report_file_mtime_utc=datetime.fromtimestamp(report_path.stat().st_mtime, tz=timezone.utc).isoformat(),
                training_pool=pool_material, training_work=str(train_dir), sources=frozen['sources'],
                seed_audit=dict(holdout=list(SEEDS), checked_sources=sources, overlap=[]), training_cohorts=proofs,
                core_ppo=dict(update_chain=updates, selected_ancestry=[u['name'] for u in ancestry],
                              sampled_open_multi_swap_finishes=sampled_multi_finishes),
                targeted_value_estimates=dict(method='Two same-state policy continuations at final shop; actor-only',
                    estimates_by_update={u['name']: len(u['branch_estimates']) for u in updates},
                    in_selected_ancestry=sum(len(u['branch_overrides']) for u in ancestry)),
                deck_domain=dict(method='five sequential decisions over all legal profiles', min_replacements=0,
                                 max_replacements=5, legal_deck_counts_by_replacements=dict(complete_decks)),
                deployment=dict(entry=training['evaluation_entry'],
                                 mode='open', policy='deterministic argmax', forks=0, capacity=256))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('baseline', 'verify-baseline', 'run', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--trainer-work', type=Path, default=WORK.parent / 'train')
    parser.add_argument('--release-sha256', help='optional exact pin of the sealed broadened-action release')
    args = parser.parse_args()
    previous.WORK = prior_eval.WORK = WORK
    prior_eval.REPORT = REPORT
    prior_eval.prepare_work()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    with evidence.RoomOwner(WORK):
        plan, reference = protocol()
        key, contract = previous.baseline_contract(plan, reference, running=args.stage == 'baseline')
        print(f'{evidence.now()} controller_pid={os.getpid()} stage={args.stage} baseline_key={key} '
              f'workers={args.workers}', flush=True)
        baseline = collect_baseline(key, plan, reference, args.workers, verify_only=args.stage != 'baseline')
        require(previous.baseline_contract(plan, previous.source_reference()) == (key, contract), 'baseline source drift')
        complete = dict(key=key, episode_status=dict(Counter(r['timing']['status'] for r in baseline)),
                        rows=[dict(seed=r['seed'], receipt_sha256=evidence.file_sha(
                            folder_for('baseline', key, r['seed']) / 'receipt.json')) for r in baseline],
                        raw_count=sum(len(r['timing']['samples']) for r in baseline))
        prior_eval.frozen(WORK / 'baseline-complete.json', complete)
        print(f'{evidence.now()} baseline verified {len(baseline)}/{len(SEEDS)}; '
              f'{complete["episode_status"]}; {complete["raw_count"]} raw races', flush=True)
        if args.stage in ('baseline', 'verify-baseline'):
            return

        verify_only = args.stage == 'verify'
        require(REPORT.is_file() == verify_only, 'run requires no formal report; verify requires the published report')
        pins = application_pins()
        train_dir = args.trainer_work.resolve()
        release = verify_training(plan, reference, train_dir, args.release_sha256)
        script_sha = evidence.file_sha(Path(__file__))
        treatment_key = evidence.digest(dict(release=release, baseline_key=key, app=pins,
                                             evaluator=script_sha))
        prior_eval.frozen(WORK / 'treatment-contract.json', dict(key=treatment_key, release=release, app=pins))
        print(f'{evidence.now()} controller_pid={os.getpid()} selected_batch={release["selected_batch"]} '
              f'release_sha256={release["checkpoint_sha256"]} treatment_key={treatment_key}', flush=True)
        ppo = collect_ppo(treatment_key, release, plan, reference, args.workers, verify_only=verify_only)
        require(application_pins() == pins and protocol() == (plan, reference)
                and previous.baseline_contract(plan, reference) == (key, contract)
                and evidence.file_sha(Path(__file__)) == script_sha
                and verify_training(plan, reference, train_dir, args.release_sha256) == release,
                'protected inputs, pool, trainer or checkpoint changed during the evaluation')
        pairs = [compare_pair(left, right) for left, right in zip(baseline, ppo, strict=True)]
        identities = [row['verified_episode_id'] for row in baseline + ppo]
        require(all(identities) and len(set(identities)) == 2 * len(SEEDS), 'opening episode identity reused')
        raw_count = sum(len(row['timing']['samples']) for row in baseline + ppo)
        summary = summarize(pairs)
        finish_count = sum(arm['finished'] for arm in summary['arms'].values())
        require(raw_count == 36 * finish_count and raw_count <= plan['expected_raw_count'],
                'raw count does not match completed 36-race panels')
        report = dict(schema=plan['schema'], status='complete' if finish_count == 2 * len(SEEDS)
                      else 'complete_with_unfinished_openings', formal_offline_evaluation=True,
                      scope='Local practice-room simulator with synthetic opponents; held out by opening seed',
                      sign_convention='Baseline raw seconds minus PPO raw seconds; positive favors PPO',
                      interval='Two-sided paired Student t 95% CI across opening-level means; co-finished pairs only',
                      pairing_interpretation='Same opening seed and race scenario; changed deck can change initial state',
                      protocol=plan, baseline_key=key, baseline_contract=contract,
                      baseline_receipt_sha256=evidence.file_sha(WORK / 'baseline-complete.json'),
                      treatment_key=treatment_key, release=release, protected_files_sha256=pins,
                      same_race_scenario=reference['same_race_scenario'], raw_sample_count=raw_count,
                      expected_raw_sample_count=plan['expected_raw_count'], summary=summary, pairs=pairs,
                      evaluation_script_sha256=script_sha)
        if verify_only:
            require(json.loads(REPORT.read_bytes()) == report, 'published evaluation no longer matches receipts')
        else:
            prior_eval.save_report(report)
        print(f'{evidence.now()} {args.stage} verified {len(pairs)} pairs / {raw_count} raw races; '
              f'report_sha256={evidence.file_sha(REPORT)}', flush=True)


if __name__ == '__main__':
    main()
