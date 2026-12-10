"""Offline Japan Cup PPO training and paired evaluation with sampled neural actions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from copy import deepcopy
import ast
import gzip
from itertools import combinations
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

import train_jc_joint_v3 as v3
from train_jc_joint_v3 import ROOT, digest, file_sha, measured, read, require, seal, wire
from practice_room.advisor import jc_coach_runner as runner
from practice_room.content.user_island import DEFAULT_DECK
from practice_room.japan_cup import timing


BASE = 'a087740c8401911635c924eb44162d556ea83616'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-ppo256' / 'train-network-sample-v1'
RELEASE = ROOT / 'models/island-jc-ppo256-network-sample-v1.json'
REPORT = ROOT / 'models/island-jc-ppo256-network-sample-v1-training.json'
VALIDATION = tuple(range(110500, 110508))
BATCHES = (
    ('fixed-1', 'fixed', tuple(range(110200, 110208))),
    ('fixed-2', 'fixed', tuple(range(110208, 110216))),
    ('open-1', 'open', tuple(range(110216, 110232))),
    ('open-2', 'open', tuple(range(110232, 110248))),
)
FORK_TARGETS = (110232, 110233, 110234, 110235)
FORK_COUNT = 2
INIT_SEED = 110001
REWARD_CENTER = 116.0
FAILURE_REWARD = -20.0
POLICY_MODE = 'network_sample_v1'
CONTEXT_ARCHITECTURE = 'deep4096_context'
CONTEXT256_ARCHITECTURE = 'deep4096_context256'
VISIBLE256_ARCHITECTURE = 'deep4096_visible256'
ROOM256_ARCHITECTURE = 'deep256_room256_trial'
ROOM_ARCHITECTURES = (ROOM256_ARCHITECTURE, 'deep512_room512_trial', 'deep1024_room1024_trial', 'deep4096_room4096_trial', 'deep8192_room8192_trial')
ROOM_ACTION_SCHEMA = 'jc-room-action/v1'
ROOM_EPISODE_DECISION_BUDGET = 500
WIDE_CONTEXT_ARCHITECTURES = (CONTEXT256_ARCHITECTURE, VISIBLE256_ARCHITECTURE, *ROOM_ARCHITECTURES)
CONTEXT_ARCHITECTURES = (CONTEXT_ARCHITECTURE, *WIDE_CONTEXT_ARCHITECTURES)


OPTIMIZER = dict(gamma=1.0, gae_lambda=0.995, clip=0.2, entropy_coef=0.01,
                 value_coef=0.5, learning_rate=0.0003, epochs=4, batch_size=64)
PINNED = {
    'train_jc_joint_v3.py': '7e666904f505518e1daaa9ae80d7fe5fd794abaaf786ebc63e5f97cbdf5e5019',
    'serve.py': '1bd21a1aeafcf4c97df868dafcbb42b6b847af0d97b548792a0240e6fc0b96ef',
    'practice_room/japan_cup/timing.py':
        '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
}


def core_api():
    from practice_room.advisor import jc_ppo256
    return jc_ppo256


def deck_api():
    from practice_room.advisor import jc_ppo256_deck
    return jc_ppo256_deck


def fork_api():
    from practice_room.advisor import jc_ppo256_forks
    return jc_ppo256_forks


def load_model(path):
    """Load the shared 256-wide deployment checkpoint."""
    return core_api().load_model(path)


def team_space(snapshot=None):
    """Reconstruct the active revision-5 team space from a training pool record."""
    return v3.team_space(v3.snapshot_record() if snapshot is None else snapshot)


def rng_sha(game):
    return digest(wire(game.rng.getstate()))


def _rng_state_sha256(state):
    if (type(state) is tuple and len(state) == 3 and type(state[0]) is int
            and type(state[1]) is tuple and state[2] is None
            and all(type(x) is int for x in state[1])):
        raw = f'[{state[0]},[{",".join(map(str, state[1]))}],null]'.encode('ascii')
        return digest(raw)
    return digest(wire(state))


def model_sha(model):
    return digest(wire(core_api().serialize(model)))


def policy_seed_for(seed):
    require(type(seed) is int, 'Opening seed must be an integer')
    return seed * 1009 + 256001


def visible_state_modules():
    """Resolve the production encoder before accepting a visible-state checkpoint."""
    from practice_room.advisor import jc_visible_panels, jc_visible_room, jc_visible_state

    return jc_visible_state, jc_visible_room, jc_visible_panels


def room_policy_api():
    from practice_room.advisor import jc_room_policy
    return jc_room_policy


def rollout_inference_api():
    from practice_room.advisor import jc_rollout_inference
    return jc_rollout_inference


def career_options(ep, stop, space, model, *, _for_rollout=False):
    """Use the feature contract of the model that will sample this stop."""
    architecture = getattr(model, 'architecture', None)
    if architecture in ROOM_ARCHITECTURES:
        return room_policy_api().options(ep, stop, space, _for_rollout=_for_rollout)
    if architecture == VISIBLE256_ARCHITECTURE:
        return v3.neural_options_at(ep, stop, space, decision_context=True, visible_state=True)
    if architecture in CONTEXT_ARCHITECTURES:
        return v3.neural_options_at(ep, stop, space, decision_context=True)
    return v3.neural_options_at(ep, stop, space)


def decide_neural(model, kind, options, stats, rng, *, _room_options=False):
    core = core_api()
    if _room_options:
        decide = core._decide_room
    else:
        options = [option if isinstance(option['id'], str) else dict(option, id=str(option['id']))
                   for option in options]
        decide = core.decide_neural
    step = measured(stats, 'network_inference', decide, model, kind, options, rng=rng)
    require(step['sampled'] is True and step['policy_mode'] == POLICY_MODE
            and step['reference_id'] is None and step['reference_probability'] is None
            and step['selected_id'] == options[step['selected']]['id'],
            f'{kind}: invalid sampled network decision')
    return step


def choose_deck(mode, model, space, stats, rng, *, fixed_deck=None):
    if mode == 'fixed':
        deck = DEFAULT_DECK if fixed_deck is None else tuple(tuple(pair) for pair in fixed_deck)
        # Auto-arrangement is a deck-generation rule. A hand-picked opening keeps its slots.
        v3.check_deck(v3.final_slots(deck) if fixed_deck is not None else deck, space)
        return deck, []
    require(fixed_deck is None, 'An explicit deck requires fixed deck mode')
    require(mode == 'open' and rng is not None, 'Open deck requires an explicit policy RNG')
    state = v3.interfaces()[0]
    prefix = (v3.LOCKED_CARD,)
    trace = []
    while len(prefix) < len(DEFAULT_DECK):
        options = measured(stats, 'candidate_features', deck_api().card_options, space, prefix)
        v3.checked_options(options, 'deck')
        require({option['choice'] for option in options} == {
            pair for pair in space.legal(prefix) if space.cards[pair][0] != 'chrono-genesis'},
                'Deck policy candidates differ from the full legal prefix')
        step = decide_neural(model, 'deck', options, stats, rng)
        choice = options[step['selected']]['choice']
        after = (*prefix, choice)
        trace.append(dict(step, turn=0, choice=choice, executed=choice, deck_step=len(prefix),
                          prefix=prefix, prefix_after=after, conditional_probability=math.exp(step['logp'])))
        prefix = after
    deck = state.final_slots(prefix)
    v3.check_deck(deck, space)
    trace[-1]['final_deck'] = deck
    return deck, trace


def reward(terminal):
    if terminal['status'] in ('eliminated', 'truncated'):
        return FAILURE_REWARD
    require(terminal['status'] == 'ok' and len(terminal['samples']) == 36,
            'Reward requires the complete native race panel')
    result = REWARD_CENTER - terminal['mean_raw_seconds']
    require(math.isfinite(result) and result > FAILURE_REWARD, 'Invalid terminal reward')
    return result


def finish(ep, stats):
    before = rng_sha(ep.game)
    if reason := getattr(ep, 'room_truncation_reason', None):
        return dict(status='truncated', reason=reason, turn=ep.game.turn,
                    mean_raw_seconds=None, samples=[], rng_sha256=before), None
    terminal, native = measured(stats, 'terminal_timing', v3.terminal, ep.game)
    require(rng_sha(ep.game) == before, 'Terminal timing changed Practice RNG')
    if native is not None:
        export = native['export']
        terminal.update(native_input=export['native_input'],
                        full_samples=native['samples'], engine=native['engine'],
                        preset=native['preset'], native_export=export)
    terminal['rng_sha256'] = before
    return terminal, native


def record_skill_coverage(terminal, native):
    """Attach the existing race receipt without invoking timing or changing reward."""
    if terminal['status'] != 'ok':
        return
    coverage = native.get('skill_coverage') if isinstance(native, dict) else None
    coverage = coverage if isinstance(coverage, dict) else {}
    learned = terminal['learned_skills']
    source_rows = coverage.get('rows')
    has_rows = (isinstance(source_rows, list)
                and all(isinstance(row, dict) and isinstance(row.get('status'), str)
                        and row['status'] and isinstance(row.get('reason'), str)
                        for row in source_rows)
                and [row.get('name') for row in source_rows] == learned)
    if not has_rows:
        source_rows = [dict(name=name, id=None, status='unknown_evidence',
                            reason='No identity-aligned timing coverage row') for name in learned]

    race_count = len(terminal['samples'])
    previous = terminal.get('skill_coverage')
    span = coverage.get('span_races_by_id')
    span = span if isinstance(span, dict) else {}
    catalog = coverage.get('catalog')
    catalog_keys = ('engine_revision', 'global_count', 'global_db_sha256',
                    'alpha_origin', 'alpha_origin_sha256', 'alpha_subset_sha256',
                    'alpha_ids', 'native_admitted_count', 'partial_ids')

    def count_by_id(counts, skill_id):
        races = counts.get(str(skill_id))
        return races if type(races) is int and 0 <= races <= race_count else None
    activation = coverage.get('activation_races_by_id')
    activation = activation if isinstance(activation, dict) else {}
    sent_ids = {row['id'] for row in terminal['native_skills']}
    rows, backlog = [], {}
    for index, row in enumerate(source_rows):
        skill_id, status = row.get('id'), row['status']
        submitted = has_rows and status in ('global', 'partial', 'approximate') and skill_id in sent_ids
        observation = dict(id=skill_id, name=row['name'], status=status, reason=row['reason'],
                           level=row.get('level'), kind=row.get('kind'), source=row.get('source'),
                           submitted=submitted,
                           activation_races=count_by_id(activation, skill_id) if submitted else None,
                           span_races=count_by_id(span, skill_id) if submitted else None)
        for key in ('original_id', 'superseded_by', 'candidates', 'per_draw_conditions'):
            if key in row:
                observation[key] = deepcopy(row[key])
        rows.append(observation)
        if status not in ('global', 'not_applicable', 'replaced', 'duplicate'):
            backlog.setdefault(status, []).append(index)

    receipt = dict(
        schema='jc-settlement-skill-coverage/v1',
        evidence_status='recorded' if has_rows else 'unavailable',
        race_count=race_count,
        rows=rows,
        provenance=dict(native_input_sha256=terminal.get('native_input_sha256'),
                        catalog={key: deepcopy(catalog[key]) for key in catalog_keys if key in catalog}
                        if isinstance(catalog, dict) else None),
        summary=dict(learned=len(rows), submitted=len(sent_ids),
                     statuses=dict(sorted(Counter(row['status'] for row in rows).items())),
                     missing_activation_rows=sum(row['submitted'] and row['activation_races'] is None
                                                 for row in rows),
                     missing_span_rows=sum(row['submitted'] and row['span_races'] is None
                                           for row in rows),
                     backlog_rows=sum(map(len, backlog.values()))),
        backlog=backlog,
    )
    if not has_rows:
        actual_rows = coverage.get('rows')
        receipt['diagnostics'] = dict(
            expected_learned=list(learned),
            candidate_rows=deepcopy(actual_rows) if isinstance(actual_rows, list) else None,
            candidate_activation_races_by_id=deepcopy(activation),
            candidate_span_races_by_id=deepcopy(span),
        )
        if isinstance(previous, dict):
            receipt['diagnostics']['previous_receipt'] = deepcopy(previous)
    terminal['skill_coverage'] = receipt


def record_cultivation_score(terminal, game):
    """Export the hourly evaluator's known score on this finished product."""
    if terminal['status'] != 'ok':
        return
    try:
        from types import SimpleNamespace
        from evaluate_event_advisor import terminal as career_terminal

        breakdown = game.score_breakdown()
        # This is the same evaluator input, reusing the breakdown for item detail.
        career = career_terminal(SimpleNamespace(
            score_breakdown=lambda: breakdown, failed=game.failed,
            all_goal_results_passed=game.all_goal_results_passed, turn=game.turn))
        known_total = career['known_total']
        if type(known_total) not in (int, float) or not math.isfinite(known_total):
            raise ValueError('Non-finite known cultivation score')
        evidence = dict(status='exported', **career,
                        ordinary_details=breakdown['ordinary']['details'],
                        unique=breakdown['unique'])
    except Exception as exc:
        terminal['cultivation_score_evidence'] = dict(
            status='unavailable', error_type=type(exc).__name__)
        return
    terminal.update(cultivation_score=known_total, score_unknown=career['score_unknown'],
                    cultivation_score_evidence=evidence)


def run_career(ep, model, space, stats, rng, *, include_trace=True, fork_seeds=()):
    from practice_room.advisor.jc_visible_cache import episode_cache_namespace

    require(rng is not None and rng is not ep.game.rng, 'Career requires an independent policy RNG')
    trace, counts = [], Counter()
    window = None
    last_rng_state, last_rng_sha = None, None
    room = getattr(model, 'architecture', None) in ROOM_ARCHITECTURES
    next_stop = room_policy_api().next_stop if room else runner.next_stop
    with episode_cache_namespace(object()), (room_policy_api().rollout_caches() if room else nullcontext()):
        while (stop := measured(stats, 'engine_progression', next_stop, ep)).kind != 'done':
            if room:
                if sum(counts.values()) >= ROOM_EPISODE_DECISION_BUDGET:
                    ep.room_truncation_reason = 'room_decision_budget'
                    break
            else:
                require(sum(counts.values()) < 500, 'Episode exceeded decision limit')
            counts[stop.kind] += 1
            state_before = ep.game.rng.getstate()
            options = measured(stats, 'candidate_features', career_options, ep, stop, space, model,
                               _for_rollout=room)
            step = decide_neural(model, stop.kind, options, stats, rng, _room_options=room)
            if not (ep.game.rng.getstate() == state_before and ep.pending == stop):
                raise RuntimeError('Neural decision changed the pending stop or Practice RNG')
            if fork_seeds and stop.kind == 'shop_final' and window is None:
                window_started = perf_counter()
                window = estimate_forks(ep, model, space, fork_seeds)
                stats['fork_evaluation'] += perf_counter() - window_started
                step['fork_baseline'] = REWARD_CENTER + window['mean_reward']
            if (include_trace and stop.kind == 'shop_final'
                    and not getattr(ep, '_shop_grpo_done', False)):
                grpo_k = int(os.environ.get('ROOM256_SHOP_GRPO_SAMPLES', '0') or '0')
                if grpo_k >= 2:
                    ep._shop_grpo_done = True
                    from practice_room.advisor import jc_shop_grpo as _shop_grpo
                    grpo_panels = int(os.environ.get('ROOM256_JC_PANEL_BLOCKS', '2') or '2')
                    grpo_config = _shop_grpo.resolve_shop_grpo_config()
                    grpo_started = perf_counter()
                    grpo_res = _shop_grpo.sample_shop_grpo(
                        ep, model, space, num_samples=grpo_k,
                        base_seed=(int(getattr(ep.game, 'seed', 0)) * 31 + int(stop.serial)) & 0xFFFFFF,
                        panel_blocks=grpo_panels,
                        rloo=grpo_config.rloo,
                        drop_zero_spread=grpo_config.drop_zero_spread,
                        eval_dedup=grpo_config.eval_dedup,
                    )
                    stats['fork_evaluation'] += perf_counter() - grpo_started
                    ep._shop_grpo_episodes = _shop_grpo.build_shop_grpo_ppo_episodes(grpo_res)
                    ep._shop_grpo_summary = {key: grpo_res[key] for key in (
                        'rloo', 'exact_zero_spread', 'eval_dedup_enabled', 'eval_total_branches',
                        'eval_unique_builds', 'eval_cache_hits', 'shared_prefix_len',
                        'shared_prefix_steps', 'shared_prefix_masked_steps',
                        'total_shop_steps', 'shared_prefix_ratio')}
                    ep._shop_grpo_summary['dropped'] = (
                        grpo_config.drop_zero_spread and grpo_res['exact_zero_spread'])
            if room:
                executed = v3.execute(ep, stop, step, stats, architecture=ROOM256_ARCHITECTURE)
            else:
                executed = v3.execute(ep, stop, step, stats)
            if include_trace:
                rng_before = last_rng_sha if state_before == last_rng_state else _rng_state_sha256(state_before)
                state_after = ep.game.rng.getstate()
                rng_after = rng_before if state_after == state_before else _rng_state_sha256(state_after)
                last_rng_state, last_rng_sha = state_after, rng_after
                trace.append(dict(executed, rng_before_sha256=rng_before,
                                  rng_after_sha256=rng_after))
    completed = not ep.game.failed and not getattr(ep, 'room_truncation_reason', None)
    if completed and fork_seeds:
        require(window is not None, 'Preassigned fork job finished without a target')
    if completed:
        require((room or ep.handled_mid == set(runner.MID_SHOP_TURNS)) and counts['shop_final'],
                'Successful episode skipped a shop')
    return trace, counts, window


def estimate_forks(ep, model, space, seeds):
    def continuation(branch, seed, _context):
        stats = v3.profile()
        trace, _, _ = run_career(branch, model, space, stats, Random(seed))
        terminal, native = finish(branch, stats)
        require(native is not None, 'A final-shop continuation did not produce native timing')
        record_skill_coverage(terminal, native)
        record_cultivation_score(terminal, branch.game)
        return dict(reward=-terminal['mean_raw_seconds'], terminal={
            **terminal, 'native_sha256': native['engine']['native_sha256']},
            trace=trace, profile=stats)

    return fork_api().estimate(ep, seeds=seeds, continuation=continuation)


def _play(seed, model, team_space, *, deck_mode, include_trace=True, include_game=False,
          include_opening_game=False, policy_seed, fork_seeds=(), checkpoint_sha=None, fixed_deck=None):
    require(type(seed) is int and deck_mode in ('fixed', 'open'), 'Invalid opening or deck mode')
    stats = dict(v3.profile(), fork_evaluation=0.0)
    start = perf_counter()
    require(type(policy_seed) is int, 'Episode requires an integer policy seed')
    rng = Random(policy_seed)
    if checkpoint_sha is not None:
        identity = checkpoint_sha
    elif getattr(model, 'architecture', None) in ('deep1536', 'deep4096', *CONTEXT_ARCHITECTURES):
        from practice_room.advisor import jc_ppo_deep
        identity = measured(stats, 'other_policy', jc_ppo_deep.parameter_sha, model)
    else:
        identity = measured(stats, 'other_policy', model_sha, model)
        checkpoint_sha = identity  # Canonically serialized JSON deployment checkpoint.
    rollout_mod = sys.modules.get('practice_room.advisor.jc_rollout_inference')
    scope = (rollout_mod.episode_scope(seed)
             if rollout_mod is not None and rollout_mod.active_client() is not None
             else nullcontext())
    with scope:
        deck, deck_trace = choose_deck(deck_mode, model, team_space, stats, rng, fixed_deck=fixed_deck)
        game = measured(stats, 'engine_progression', v3.new_game, seed, deck)
        opening = dict(seed=seed, deck=deck, rng_sha256=rng_sha(game), stats=game.display_stats,
                       aptitudes=dict(game.aptitudes), hp=game.hp)
        if include_opening_game:
            opening_game = runner.runner.fork_game(game)
        ep = measured(stats, 'engine_progression', runner.resume_episode, game, pool=True)
        career, counts, forks = run_career(ep, model, team_space, stats, rng,
                                          include_trace=include_trace, fork_seeds=fork_seeds)
    terminal, native = finish(ep, stats)
    record_skill_coverage(terminal, native)
    record_cultivation_score(terminal, game)
    require(runner.require_pool_coach(game) == deck, 'Played deck changed during the episode')
    trace = [*deck_trace, *career] if include_trace else []
    path_logp = math.fsum(step['logp'] for step in deck_trace)
    row = dict(seed=seed, deck=deck, deck_mode=deck_mode, opening=opening, terminal=terminal,
               terminal_reward=reward(terminal), failed=terminal['status'] != 'ok', trace=trace,
               model_sha256=identity, checkpoint_sha256=checkpoint_sha,
               policy_seed=policy_seed, action_selection='sample', policy_mode=POLICY_MODE,
               deck_swaps=len(set(deck) - set(DEFAULT_DECK)),
               decision_counts=dict(counts, **({'deck': len(deck_trace)} if deck_trace else {})),
               opening_selection=dict(ordered_picks=[step['choice'] for step in deck_trace],
                                      path_logp=path_logp if deck_trace else None,
                                      path_probability=math.exp(path_logp) if deck_trace else None),
               profile=stats, player_seconds=perf_counter() - start, forks=forks, pid=os.getpid())
    if getattr(ep, '_shop_grpo_episodes', None):
        row['shop_grpo_episodes'] = ep._shop_grpo_episodes
    if getattr(ep, '_shop_grpo_summary', None):
        row['shop_grpo_summary'] = ep._shop_grpo_summary
    if include_game:
        row['game'] = game
    if include_opening_game:
        row['opening_game'] = opening_game
    if include_game:
        row['timing'] = native
    return row


def play_episode(seed, model, team_space, *, deck_mode='open', include_trace=True,
                 include_game=False, policy_seed=None, fixed_deck=None):
    """Sample the frozen network; fixed mode can start from an externally supplied deck."""
    if policy_seed is None:
        policy_seed = policy_seed_for(seed)
    return _play(seed, model, team_space, deck_mode=deck_mode, include_trace=include_trace,
                 include_game=include_game, include_opening_game=include_game,
                 policy_seed=policy_seed, fixed_deck=fixed_deck)


def strict_baseline(seed, output):
    """Run the earlier evaluator's old-rule route on its own original opening."""
    import evaluate_jc_mixed_flow as old_eval

    start = perf_counter()
    stats = v3.profile()
    game = old_eval.new_opening(seed)
    opening_rng = rng_sha(game)
    audit = measured(stats, 'engine_progression', old_eval.play_baseline, game, seed, output)
    terminal, native = finish(runner.resume_episode(game, pool=True), stats)
    require(native is not None and runner.require_pool_coach(game) == DEFAULT_DECK,
            'Strict old-rule career did not finish on the original deck')
    return dict(seed=seed, deck=DEFAULT_DECK, opening=dict(rng_sha256=opening_rng),
                terminal=terminal, terminal_reward=reward(terminal), audit=audit,
                failed=False, deck_swaps=0, profile=stats, pid=os.getpid(),
                player_seconds=perf_counter() - start)


def dependencies():
    paths = {name: file_sha(ROOT / name) for name in PINNED}
    require(paths == PINNED, 'Old runner, serve or native timing source SHA changed')
    deps = v3.sources()
    for module in (core_api(), deck_api(), fork_api()):
        path = Path(module.__file__).resolve()
        deps['files'][path.relative_to(ROOT).as_posix()] = file_sha(path)
    for name in ('train_jc_ppo256.py', 'train_jc_joint_v3.py', 'evaluate_jc_mixed_flow.py',
                 'evaluate_jc_coach.py', 'evaluate_planning_advisor.py'):
        deps['files'][name] = file_sha(ROOT / name)
    return deps


def complete_deck_counts(space):
    owners = {pair: card[0] for pair, card in space.cards.items()}
    locked_owner = owners[v3.LOCKED_CARD]
    original = set(DEFAULT_DECK)
    eligible = sorted(pair for pair, owner in owners.items()
                      if owner not in (locked_owner, 'chrono-genesis'))
    return Counter(len(set(picks) - original) for picks in combinations(eligible, len(DEFAULT_DECK) - 1)
                   if len({owners[pair] for pair in picks}) == len(picks))


def freeze():
    import numpy

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT).returncode == 0,
            'Git checkout is outside the authorized baseline')
    snapshot = v3.snapshot_record()
    space = team_space(snapshot)
    distances = complete_deck_counts(space)
    require(set(distances) == set(range(6)) and distances[0] == 1,
            'Active pool does not permit the complete zero-through-five replacement range')
    data = dict(schema='jc-ppo256-training-freeze/v3', base=BASE, sources=dependencies(),
                python=sys.version, numpy=numpy.__version__, pool=snapshot,
                deck_policy='Five autoregressive draws using all legal v3 prefix candidates; start with Tucker Lv50',
                complete_decks_by_swap=distances,
                v3_feature_schema=v3.feature_contract()[0], v3_card_fields=v3.feature_contract()[1],
                validation_seeds=VALIDATION, batches=BATCHES, holdout_used=False,
                race_seeds=timing.SEEDS, gate_sha256=timing.GATE_SHA, hidden_size=256,
                init_seed=INIT_SEED, reward_center=REWARD_CENTER, failure_reward=FAILURE_REWARD,
                policy_mode=POLICY_MODE, optimizer=OPTIMIZER, fork_targets=FORK_TARGETS,
                fork_trials=FORK_COUNT, policy_seed_rule='seed * 1009 + 256001',
                fork_seed_rule='seed * 1013 + 256002 + trial', validation_action_selection='sample')
    path = WORK / 'freeze.json'
    return read_after_seal(path, data)


def read_after_seal(path, data):
    checksum = seal(path, wire(data))
    return read(path), checksum


def spawn_init(snapshot, checkpoint_path, checkpoint_sha, rollout_endpoint=None):
    global WORKER_STATE
    space = team_space(snapshot)
    model = None
    if checkpoint_path is not None:
        require(file_sha(checkpoint_path) == checkpoint_sha, 'Frozen rollout model bytes changed')
        model = load_model(checkpoint_path)
        require(model_sha(model) == checkpoint_sha, 'Frozen rollout model did not round-trip')
    if rollout_endpoint is not None:
        ri = rollout_inference_api()
        ri.set_worker_client(ri.RolloutInferenceClient.attach(rollout_endpoint))
    else:
        ri = sys.modules.get('practice_room.advisor.jc_rollout_inference')
        if ri is not None:
            ri.set_worker_client(None)
    WORKER_STATE = space, model, checkpoint_sha


def spawn_episode(job, directory, freeze_sha):
    space, model, checkpoint_sha = WORKER_STATE
    seed = job['seed']
    if job['mode'] == 'strict':
        folder = directory / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        row = strict_baseline(seed, folder)
    else:
        row = _play(seed, model, space, deck_mode=job['deck_mode'], policy_seed=job['policy_seed'],
                    fork_seeds=tuple(job['fork_seeds']), checkpoint_sha=checkpoint_sha)
    row.update(job=job, freeze_sha256=freeze_sha, checkpoint_sha256=checkpoint_sha)
    data = gzip.compress(wire(row), compresslevel=3, mtime=0)
    return seed, data


def make_jobs(name, mode, seeds, *, sample=False):
    """Training and validation both sample. Only the independent strict control has no policy RNG."""
    return [dict(seed=seed, mode='strict' if name == 'strict' else 'episode', deck_mode=mode,
                 policy_seed=None if name == 'strict' else policy_seed_for(seed),
                 fork_seeds=[seed * 1013 + 256002 + i for i in range(FORK_COUNT)]
                 if name == 'open-2' and seed in FORK_TARGETS else [])
            for seed in seeds]


def read_episode(path, job, freeze_sha, checkpoint_sha):
    row = read(path)
    require(row['job'] == job and row['seed'] == job['seed'] and row['freeze_sha256'] == freeze_sha
            and row['checkpoint_sha256'] == checkpoint_sha, f'Trajectory binding differs: {path}')
    if job['mode'] != 'strict':
        require(row['model_sha256'] == checkpoint_sha and row['policy_seed'] == job['policy_seed']
                and row['action_selection'] == 'sample' and row['policy_mode'] == POLICY_MODE
                and all(step['sampled'] and step['policy_mode'] == POLICY_MODE for step in row['trace'])
                and row['deck_mode'] == job['deck_mode'] and row['deck'] == row['opening']['deck']
                and (row['forks'] is not None) == (bool(job['fork_seeds']) and not row['failed']),
                f'Action provenance differs: {path}')
    return row


def collect(name, jobs, frozen, checkpoint, workers):
    freeze_data, freeze_sha = frozen
    directory = WORK / 'episodes' / name
    checkpoint_sha = file_sha(checkpoint) if checkpoint is not None else None
    paths = {job['seed']: directory / f"{job['seed']}.json.gz" for job in jobs}
    missing = []
    for job in jobs:
        path = paths[job['seed']]
        if path.exists():
            read_episode(path, job, freeze_sha, checkpoint_sha)
        else:
            missing.append(job)
    rollout_telemetry = None
    collection_device = None
    if missing:
        mp_ctx = multiprocessing.get_context('spawn')
        worker_count = min(workers, len(missing))
        rollout_config = rollout_inference_api().resolve_config() if checkpoint is not None else None
        if rollout_config is not None and rollout_config.enabled:
            require(file_sha(checkpoint) == checkpoint_sha, 'Frozen rollout model bytes changed')
            rollout_model = load_model(checkpoint)
            require(model_sha(rollout_model) == checkpoint_sha, 'Frozen rollout model did not round-trip')
            with rollout_inference_api().BatchedRolloutServer(
                    rollout_model, rollout_config, max_workers=worker_count,
                    checkpoint_sha=checkpoint_sha, mp_context=mp_ctx) as rollout_server:
                with ProcessPoolExecutor(
                        max_workers=worker_count, mp_context=mp_ctx, initializer=spawn_init,
                        initargs=(freeze_data['pool'], checkpoint, checkpoint_sha,
                                  rollout_server.worker_endpoint())) as executor:
                    futures = [executor.submit(spawn_episode, job, directory, freeze_sha) for job in missing]
                    for future in as_completed(futures):
                        seed, data = future.result()
                        seal(paths[seed], data)
                        print(f'{name} sealed opening {seed}', flush=True)
            rollout_telemetry = rollout_server.telemetry()
            collection_device = rollout_config.collection_device_label()
            require(rollout_telemetry['cpu_fallback'] is False and rollout_telemetry['clean_shutdown'] is True,
                    'Batched rollout inference did not complete cleanly on its resolved device')
        else:
            with ProcessPoolExecutor(max_workers=worker_count, mp_context=mp_ctx,
                                     initializer=spawn_init,
                                     initargs=(freeze_data['pool'], checkpoint, checkpoint_sha)) as executor:
                futures = [executor.submit(spawn_episode, job, directory, freeze_sha) for job in missing]
                for future in as_completed(futures):
                    seed, data = future.result()
                    seal(paths[seed], data)
                    print(f'{name} sealed opening {seed}', flush=True)
    rows = [read_episode(paths[job['seed']], job, freeze_sha, checkpoint_sha) for job in jobs]
    receipts = [dict(seed=row['seed'], path=str(path.relative_to(WORK)),
                     sha256=file_sha(path), pid=row['pid'])
                for row in rows for path in (paths[row['seed']],)]
    manifest = dict(name=name, jobs=jobs, checkpoint_sha256=checkpoint_sha,
                    freeze_sha256=freeze_sha, receipts=receipts)
    if rollout_telemetry is not None:
        manifest['collection_device'] = collection_device
        manifest['rollout_inference'] = rollout_telemetry
    manifest, sha = read_after_seal(directory / 'manifest.json', manifest)
    return rows, dict(manifest, manifest_sha256=sha)


def reuse_strict_baseline(frozen):
    archive = WORK / 'superseded-complete-deck-pilot'
    if not archive.exists():
        return None
    old_freeze_path = archive / 'freeze.json'
    old, current = read(old_freeze_path), frozen[0]
    old_files, current_files = (record['sources']['files'] for record in (old, current))
    excluded = {'train_jc_ppo256.py', 'practice_room/advisor/jc_ppo256.py',
                'practice_room/advisor/jc_ppo256_deck.py'}
    require({k: v for k, v in old_files.items() if k not in excluded}
            == {k: v for k, v in current_files.items() if k not in excluded}
            and all(old['sources'][k] == current['sources'][k] for k in old['sources'] if k != 'files')
            and all(old[key] == current[key] for key in ('pool', 'python', 'numpy', 'race_seeds',
                                                        'gate_sha256', 'validation_seeds')),
            'Superseded strict baseline dependencies or race contract changed')
    require(file_sha(archive / 'trainer.py') == old_files['train_jc_ppo256.py'],
            'Archived strict-runner code does not match its original freeze')
    def block(path, name):
        tree = ast.parse(path.read_bytes())
        return ast.dump(next(node for node in tree.body
                             if isinstance(node, ast.FunctionDef) and node.name == name))
    for name in ('strict_baseline', 'finish', 'reward', 'rng_sha', 'make_jobs'):
        require(block(archive / 'trainer.py', name) == block(Path(__file__), name),
                f'Strict baseline function drifted: {name}')
    directory = archive / 'episodes' / 'strict'
    path = directory / 'manifest.json'
    manifest = read(path)
    old_freeze_sha = file_sha(old_freeze_path)
    jobs = make_jobs('strict', 'fixed', VALIDATION)
    require(manifest['jobs'] == jobs and manifest['freeze_sha256'] == old_freeze_sha
            and manifest['checkpoint_sha256'] is None, 'Archived strict jobs were model-dependent or changed')
    current_directory = WORK / 'episodes' / 'strict'
    rows, receipts = [], []
    origin = dict(freeze_sha256=old_freeze_sha, manifest_sha256=file_sha(path),
                  archived_under=str(archive.relative_to(WORK)), reuse='strict old runner only')
    for job, receipt in zip(jobs, manifest['receipts'], strict=True):
        seed = job['seed']
        receipt_path = directory / f'{seed}.json.gz'
        require(receipt['seed'] == job['seed'] and file_sha(receipt_path) == receipt['sha256'],
                'Archived strict receipt changed')
        row = read_episode(receipt_path, job, old_freeze_sha, None)
        snapshot = directory / str(seed) / 'final-shop.json'
        require(file_sha(snapshot) == row['audit']['final_shop']['snapshot_sha256'],
                'Archived strict final shop snapshot changed')
        seal(current_directory / str(seed) / 'final-shop.json', snapshot.read_bytes())
        row.update(freeze_sha256=frozen[1], strict_origin=dict(origin, receipt_sha256=receipt['sha256']))
        target = current_directory / receipt_path.name
        receipt_sha = seal(target, gzip.compress(wire(row), compresslevel=3, mtime=0))
        rows.append(read_episode(target, job, frozen[1], None))
        receipts.append(dict(seed=seed, path=str(target.relative_to(WORK)), sha256=receipt_sha, pid=row['pid']))
    manifest = dict(name='strict', jobs=jobs, checkpoint_sha256=None, freeze_sha256=frozen[1],
                    receipts=receipts, strict_origin=origin)
    manifest, sha = read_after_seal(current_directory / 'manifest.json', manifest)
    return rows, dict(manifest, manifest_sha256=sha)


def summarize(rows, manifest):
    statuses = Counter(row['terminal']['status'] for row in rows)
    finished = [row for row in rows if row['terminal']['status'] == 'ok']
    profiles = {key: math.fsum(row['profile'].get(key, 0.0) for row in rows)
                for key in set().union(*(row['profile'] for row in rows))}
    wall = math.fsum(row['player_seconds'] for row in rows)
    profiles['unassigned'] = max(0.0, wall - math.fsum(profiles.values()))
    decisions = Counter()
    for row in rows:
        decisions.update(row.get('decision_counts', {}))
    swaps = Counter(row['deck_swaps'] for row in rows)
    finished_swaps = Counter(row['deck_swaps'] for row in finished)
    deck_rows = []
    for row in rows:
        choices = [dict(choice=step['choice'], policy_mode=step['policy_mode'],
                        selected_id=step['selected_id'], argmax_id=step['argmax_id'], prefix=step['prefix'],
                        conditional_probability=step['conditional_probability'], logp=step['logp'],
                        value=step['value'], candidate_count=len(step['options']))
                   for step in row.get('trace', ()) if step['kind'] == 'deck']
        deck_rows.append(dict(seed=row['seed'], deck=row['deck'], swaps=row['deck_swaps'],
                              status=row['terminal']['status'],
                              opening_selection=row.get('opening_selection'), conditional_picks=choices,
                              sampled=row.get('action_selection') == 'sample' and bool(choices),
                              mean_raw_seconds=row['terminal']['mean_raw_seconds']))
    return dict(manifest=manifest, episodes=len(rows), status_counts=statuses,
                finished_native_samples=36 * len(finished),
                raw_mean_finished=fmean(row['terminal']['mean_raw_seconds'] for row in finished)
                if finished else None,
                comparison_seconds=fmean(REWARD_CENTER - row['terminal_reward'] for row in rows),
                failures=[row['seed'] for row in rows if row['failed']],
                decisions=decisions, deck_rows=deck_rows,
                sampled_swap_counts={str(n): swaps[n] for n in range(6)}
                if any(row['sampled'] for row in deck_rows) else None,
                swap_counts={str(n): swaps[n] for n in range(6)},
                finished_swap_counts={str(n): finished_swaps[n] for n in range(6)},
                multi_samples=sum(row['sampled'] and row['swaps'] >= 2 for row in deck_rows),
                multi_finished=sum(finished_swaps[n] for n in range(2, 6)),
                seconds_by_component=profiles,
                fraction_by_component={key: value / wall for key, value in profiles.items()})


def checkpoint(name):
    return WORK / 'checkpoints' / f'{name}.json'


def validate(name, deck_mode, path, frozen, workers):
    jobs = make_jobs(name, deck_mode, VALIDATION)
    rows, manifest = collect(name, jobs, frozen, path, workers)
    return rows, summarize(rows, manifest)


def parameter_deltas(old, new):
    import numpy as np

    norms = {key: float(np.linalg.norm(new.params[key] - param))
             for key, param in old.params.items()}
    heads = new.params['heads'] - old.params['heads']
    actor = dict(zip(core_api().KINDS, np.linalg.norm(heads, axis=1).tolist(), strict=True))
    critic = math.hypot(norms['value_w'], norms['value_bias'])
    shared = math.hypot(*(value for key, value in norms.items() if key not in
                          {'heads', 'value_w', 'value_bias'}))
    return dict(by_parameter=norms, shared_l2=shared, critic_l2=critic, actor_heads_l2=actor)


def fit_batch(name, mode, rows, before_path, rollout, index):
    path = checkpoint(name)
    receipt = WORK / 'checkpoints' / f'{name}-update.json'
    binding = dict(parent_sha256=file_sha(before_path), rollout_sha256=rollout['manifest_sha256'],
                   optimizer_seed=INIT_SEED + index)
    if receipt.exists():
        result = read(receipt)
        require(result['binding'] == binding and file_sha(path) == result['checkpoint_sha256'],
                'Stored PPO update is not bound to these rollout bytes')
        return path, result
    episodes = []
    for row in rows:
        steps = [step for step in row['trace'] if step['sampled']]
        require(len(steps) == sum(row['decision_counts'].values()) and row['deck_mode'] == mode,
                'A PPO episode must use every executed policy decision')
        episodes.append(dict(steps=steps, terminal_reward=row['terminal_reward'],
                             failed=row['failed'], deck_mode=mode))
    old = load_model(before_path)
    start = perf_counter()
    trained, report = core_api().update(old, episodes, seed=binding['optimizer_seed'], **OPTIMIZER)
    update_seconds = perf_counter() - start
    deltas = parameter_deltas(old, trained)
    deck_delta = deltas['actor_heads_l2']['deck']
    forks = sum(row['forks'] is not None for row in rows)
    steps = [step for episode in episodes for step in episode['steps'] if step['kind'] == 'deck']
    require(report['steps'] == sum(len(row['steps']) for row in episodes)
            and report['failed_episodes'] == sum(row['failed'] for row in rows)
            and report['fork_override_count'] == forks
            and report['deck_steps'] == len(steps)
            and report['deck_credit_count'] == sum(len(step['options']) > 1 for step in steps)
            and (deck_delta == 0 and len(steps) == 0 if mode == 'fixed'
                 else deck_delta > 0 and len(steps) == 5 * len(rows)),
            'PPO actor, fork credit or trajectory accounting differs')
    checkpoint_sha = seal(path, wire(core_api().serialize(trained)))
    require(model_sha(load_model(path)) == checkpoint_sha, 'Trained checkpoint round-trip failed')
    result = dict(binding=binding, checkpoint_sha256=checkpoint_sha,
                  ppo=report, parameter_delta=deltas, update_seconds=update_seconds)
    result, _ = read_after_seal(receipt, result)
    print(f'{name} PPO sampled {report["steps"]} actual steps, update {update_seconds:.1f}s', flush=True)
    return path, result


def train(frozen, workers):
    frozen_data, freeze_sha = frozen
    initial_path = checkpoint('initial')
    initial = core_api().initialize(seed=INIT_SEED, value_bias=0.0)
    initial_sha = seal(initial_path, wire(core_api().serialize(initial)))
    del initial
    strict_jobs = make_jobs('strict', 'fixed', VALIDATION)
    reused = reuse_strict_baseline(frozen)
    if reused is None:
        reused = collect('strict', strict_jobs, frozen, None, min(4, workers))
    old_rows, old_manifest = reused
    initial_rows, initial_fixed = validate('validation-initial-fixed', 'fixed', initial_path, frozen, workers)
    for old_row, initial_row in zip(old_rows, initial_rows, strict=True):
        require(old_row['seed'] == initial_row['seed'] and old_row['deck'] == initial_row['deck']
                and old_row['opening']['rng_sha256'] == initial_row['opening']['rng_sha256'],
                'Initial fixed policy and strict control openings differ')
    old = summarize(old_rows, old_manifest)
    del old_rows, initial_rows

    parent_path = initial_path
    batches = []
    pre_joint_open = None
    for index, (name, mode, seeds) in enumerate(BATCHES, 1):
        if name == 'open-1':
            _, pre_joint_open = validate('validation-pre-joint-open', 'open', parent_path, frozen, workers)
        jobs = make_jobs(name, mode, seeds, sample=True)
        rows, manifest = collect(name, jobs, frozen, parent_path, workers)
        rollout = summarize(rows, manifest)
        path, fit = fit_batch(name, mode, rows, parent_path, manifest, index)
        fork_summary = []
        for row in rows:
            if row['forks'] is None:
                continue
            forks = row['forks']
            main = next(step for step in row['trace'] if 'fork_baseline' in step)
            branches = []
            for branch in forks['branches']:
                receipt = branch['receipt']
                first = receipt['trace'][0]
                require(first['options'] == main['options'] and first['logits'] == main['logits']
                        and first['policy_mode'] == main['policy_mode'] == POLICY_MODE
                        and first['log_probs'] == main['log_probs']
                        and first['rng_before_sha256'] == main['rng_before_sha256']
                        and first['sampled'], 'Fork did not start from the same full frozen distribution')
                branches.append(dict(policy_seed=branch['policy_seed'], first_id=first['selected_id'],
                                     first_probability=math.exp(first['logp']),
                                     first_draw=first['draw'], terminal_sha256=branch['terminal_sha256'],
                                     mean_raw_seconds=receipt['terminal']['mean_raw_seconds'],
                                     matches_main_action=first['selected_id'] == main['selected_id']))
            fork_summary.append(dict(seed=row['seed'], kind=main['kind'], turn=main['turn'],
                                     serial=main['serial'], main_selected_id=main['selected_id'],
                                     main_reward=row['terminal_reward'],
                                     fork_baseline=main['fork_baseline'], native_fork_samples=36 * len(branches),
                                     pre_fork_sha256=forks['pre_fork_sha256'],
                                     post_fork_sha256=forks['post_fork_sha256'],
                                     main_unchanged=forks['main_unchanged'], branches=branches))
        del rows
        _, validation = validate(f'validation-{name}', mode, path, frozen, workers)
        batches.append(dict(name=name, deck_mode=mode, rollout=rollout, update=fit,
                            fork_summary=fork_summary, validation=validation,
                            checkpoint_name=path.name))
        parent_path = path

    joint = [batch for batch in batches if batch['deck_mode'] == 'open']
    require(len(joint) == 2 and pre_joint_open is not None, 'Joint checkpoints are incomplete')
    chosen = min(joint, key=lambda batch: (batch['validation']['comparison_seconds'], batch['name']))
    total_multi = sum(batch['rollout']['multi_finished'] for batch in joint)
    forks_completed = sum(len(batch['fork_summary']) for batch in joint)
    require(wire(dependencies()) == wire(frozen_data['sources'])
            and wire(v3.snapshot_record()) == wire(frozen_data['pool']),
            'Training source or active pool drifted')
    release_sha = seal(RELEASE, checkpoint(chosen['name']).read_bytes())
    require(release_sha == chosen['update']['checkpoint_sha256']
            and model_sha(load_model(RELEASE)) == release_sha, 'Release selection or readback changed')
    comparison = dict(initial_fixed_seconds=initial_fixed['comparison_seconds'],
                      before_joint_open_seconds=pre_joint_open['comparison_seconds'],
                      selected_open_seconds=chosen['validation']['comparison_seconds'],
                      selected_minus_initial_seconds=chosen['validation']['comparison_seconds']
                      - initial_fixed['comparison_seconds'],
                      selected_minus_pre_joint_seconds=chosen['validation']['comparison_seconds']
                      - pre_joint_open['comparison_seconds'],
                      all_joint_slower_than_pre_joint=all(
                          batch['validation']['comparison_seconds'] > pre_joint_open['comparison_seconds']
                          for batch in joint))
    report = dict(schema='jc-ppo256-training/v2', policy_mode=POLICY_MODE, status='complete', freeze=frozen_data,
                  freeze_sha256=freeze_sha, source_sha256=frozen_data['sources']['files']['train_jc_ppo256.py'],
                  release_sha256=release_sha, model_sha256=release_sha, selected_batch=chosen['name'],
                  selection='Minimum 8-seed comparison seconds among both post-joint checkpoints; first on ties',
                  initial_checkpoint_sha256=initial_sha, strict_baseline=old,
                  initial_fixed=initial_fixed, pre_joint_open=pre_joint_open, batches=batches, comparison=comparison,
                  workers=workers, strict_workers=min(4, workers),
                  sampled_multi_deck_finishes=total_multi, multi_target_reached=total_multi >= 6,
                  fork_targets_completed=forks_completed, fork_target_reached=forks_completed == len(FORK_TARGETS),
                  holdout_used_for_training_or_selection=False,
                  evaluation_entry='train_jc_ppo256.play_episode', training_work=str(WORK),
                  reward='116 minus native mean of 36 raw player crossing seconds; elimination = -20',
                  deck_credit='undiscounted terminal reward minus frozen value at each deck prefix; GAE for critic',
                  fork_credit='centered mean of two same-policy final-shop continuations; actor only',
                  method_comparison='Successive PPO and PPO with fork baselines on different sampled data; '
                                    'no separate matched-budget experiment')
    read_after_seal(REPORT, report)
    print(f'Selected {chosen["name"]}: {release_sha}', flush=True)


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', default=8, type=int, choices=range(1, 9))
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    # A crashed process releases its kernel lock. Complete receipt files are reusable.
    with (WORK / 'run.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = '1'
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
        train(freeze(), args.workers)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
