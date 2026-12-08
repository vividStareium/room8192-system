"""Offline 128-wide Japan Cup joint training and shared greedy episode runner."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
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

from engine import Practice
import collect_jc_joint_teacher as legacy
from train_jc_joint_v2 import file_sha, read, seal, utc, wire, digest, sources, snapshot_record
from practice_room.advisor import jc_coach_runner as runner
from practice_room.advisor import jc_expanded_pool as pool
from practice_room.advisor.jc_joint_actions import LOCKED_CARD, final_slots
from practice_room.application.ownership import RoomOwner
from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET, user_island_content
from practice_room.japan_cup import timing
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR


ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / 'uma-jc-joint-v3' / 'train'
RELEASE = ROOT / 'models/island-jc-joint-v3-128.json'
REPORT = ROOT / 'models/island-jc-joint-v3-128-training.json'
BASE = 'a9e7efc10f86828ec114bf1ac53403261dcffc7b'
KINDS = ('deck', 'turn', 'event', 'facility', 'shop_mid', 'shop_final')
TEACHER = tuple(range(109100, 109116))
VALIDATION = tuple(range(109500, 109508))
OPENINGS = ((109200, 109201, 109202, 109203), (109216, 109217, 109218, 109219),
            (109232, 109233, 109234, 109235))
RESERVE_OPENINGS = ((109204, 109205, 109206, 109207), (109220, 109221, 109222, 109223),
                    (109236, 109237, 109238, 109239))
TEMPERATURES = (0.75, 0.60, 0.50)
PROFILE_KEYS = ('engine_progression', 'candidate_features', 'network_inference',
                'terminal_timing', 'other_policy')
SHOPS = frozenset(('shop_mid', 'shop_final'))
WARM_EPOCHS = 24
WARM_RATE = 0.16
UPDATE_RATE = 0.045
INIT_SEED = 109001


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1)
def interfaces():
    from practice_room.advisor import jc_joint_v3_shop, jc_joint_v3_state

    return jc_joint_v3_state, jc_joint_v3_shop


def model_api():
    from practice_room.advisor import jc_joint_v3_model

    return jc_joint_v3_model


@lru_cache(maxsize=1)
def feature_contract():
    state, shop = interfaces()
    index = state.CARD_INDEX
    fields = dict(candidate=index['new_card'], participant=index['candidate_member'],
                  station=tuple(index[f'position_{name}'] for name in
                                ('speed', 'stamina', 'power', 'guts', 'wisdom')))
    require(fields == dict(candidate=59, participant=72, station=(62, 63, 64, 65, 66)),
            'Unexpected v3 card field layout')
    feature_fields = {k: shop.FEATURE_FIELDS if k in SHOPS else state.FEATURE_FIELDS[k] for k in KINDS}
    schema = 'jc-v3-visible-v1:' + digest(wire(dict(
        dense=feature_fields, cards=state.CARD_FIELDS, card_fields=fields)))
    return schema, fields


def load_model(path):
    """Read a deployment checkpoint against the exact encoder and 128-wide contract."""
    schema, fields = feature_contract()
    return model_api().load_model(path, expected_feature_schema=schema,
                                  expected_card_fields=fields, expected_hidden_size=128)


def profile():
    return dict.fromkeys(PROFILE_KEYS, 0.0)


def measured(stats, key, fn, *args, **kwargs):
    start = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        stats[key] += perf_counter() - start


@lru_cache(maxsize=24)
def content_for(deck):
    return user_island_content([dict(card_id=card, level=level) for card, level in deck])


def check_deck(deck, space):
    require(len(deck) == 6 and LOCKED_CARD in deck and set(deck) <= space.cards.keys()
            and len({space.cards[pair][0] for pair in deck}) == 6
            and all(space.cards[pair][0] != 'chrono-genesis' for pair in deck)
            and final_slots(deck) == deck, f'Illegal expanded deck: {deck!r}')


def checked_options(options, kind):
    require(bool(options) and len({str(o['id']) for o in options}) == len(options),
            f'{kind}: empty or duplicate candidate IDs')
    return options


def select_index(options, choice, kind):
    matches = [i for i, option in enumerate(options) if option['choice'] == choice]
    require(len(matches) == 1, f'{kind}: expected one option for {choice!r}')
    return matches[0]


def rank_step(weights, kind, options, stats, random=None, temperature=None):
    ranked = measured(stats, 'network_inference', model_api().rank, weights, kind, options)
    scores = {option['id']: score for option, score in ranked}
    require(len(scores) == len(options), f'{kind}: rank did not cover the legal candidates')
    logits = [float(scores[option['id']]) for option in options]
    winner = ranked[0][0]['id']
    require(all(math.isfinite(logit) for logit in logits), f'{kind}: nonfinite logits')
    start = perf_counter()
    if random is None:
        selected = next(i for i, option in enumerate(options) if option['id'] == winner)
        distribution = {}
    else:
        peak = max(logits)
        mass = [math.exp((value - peak) / temperature) for value in logits]
        total = math.fsum(mass)
        probabilities = [value / total for value in mass]
        selected = random.choices(range(len(options)), weights=probabilities, k=1)[0]
        distribution = dict(probability=probabilities[selected], probabilities=probabilities,
                            temperature=temperature)
    stats['other_policy'] += perf_counter() - start
    return dict(kind=kind, options=options, selected=selected, greedy=winner,
                logits=logits, **distribution)


def deck_steps(space, stats, *, weights=None, forced=None):
    state = interfaces()[0]
    chosen = (LOCKED_CARD,)
    trace = []
    desired = tuple(card for card in forced if card != LOCKED_CARD) if forced is not None else ()
    while len(chosen) < 6:
        options = measured(stats, 'candidate_features', state.card_options, space, chosen)
        checked_options(options, 'deck')
        require({tuple(o['choice']) for o in options} == set(space.legal(chosen)),
                'Deck candidates differ from active legal pairs')
        if forced is None:
            step = rank_step(weights, 'deck', options, stats)
        else:
            index = select_index(options, desired[len(trace)], 'deck')
            step = dict(kind='deck', options=options, selected=index, source='external_deck')
        trace.append(dict(step, turn=0, prefix=chosen))
        chosen += (options[step['selected']]['choice'],)
    deck = final_slots(chosen)
    require(forced is None or deck == forced, 'Forced slots disagree with normal deck ordering')
    check_deck(deck, space)
    return deck, trace


def new_game(seed, deck):
    game = Practice(seed=seed, content=content_for(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require(game.turn == 1 and game.seed == seed and runner.require_pool_coach(game) == deck,
            'Wrong Practice opening')
    return game


def _options_at(ep, stop, space, *, neural, decision_context=False, visible_state=False):
    state, shop = interfaces()
    before = ep.game.rng.getstate()
    if stop.kind in SHOPS:
        options = shop.options(ep.game, stop.kind, team_space=space, card_tokens=state.card_tokens)
    else:
        encode = state.neural_episode_options if neural else state.episode_options
        options = encode(ep.game, stop.kind, team_space=space)
    if (decision_context or visible_state) and (stop.kind == 'event' or stop.kind in SHOPS):
        from practice_room.advisor.jc_decision_features import with_decision_features
        options = with_decision_features(ep.game, stop.kind, options)
    if visible_state:
        from practice_room.advisor.jc_visible_state import with_visible_state
        options = with_visible_state(ep.game, stop.kind, options)
    require(ep.game.rng.getstate() == before and ep.pending == stop,
            'Candidate generation consumed Practice RNG or invalidated its stop')
    return checked_options(options, stop.kind)


def options_at(ep, stop, space):
    """Original v3 candidates for the historical baseline and its replay."""
    return _options_at(ep, stop, space, neural=False)


def neural_options_at(ep, stop, space, *, decision_context=False, visible_state=False):
    """Read legal, ordered PPO inputs. The visible arm extends the decision-context wire."""
    runner._require_current(ep, stop)
    return _options_at(ep, stop, space, neural=True,
                       decision_context=decision_context, visible_state=visible_state)


def apply_step(ep, stop, choice):
    game = ep.game
    if stop.kind in SHOPS:
        before_points, before_skills = game.skill_pt, len(game.skills)
        leave = interfaces()[1].apply(ep, stop, choice)
        require(type(leave) is bool and leave == (ep.pending is None)
                and (leave or ep.pending == stop), 'Single-item shop stop lifecycle differs')
        bought = list(game.skills[before_skills:])
        require(len(bought) == (0 if leave else 1), 'Shop choice did not commit exactly as selected')
        return dict(left=leave, purchased=bought, points_before=before_points,
                    points_after=game.skill_pt)
    if stop.kind == 'facility':
        first = len(game.plan)
        if isinstance(choice, dict) and choice.get('finish') is False:
            runner._require_current(ep, stop)
            steps = choice.get('steps')
            require(isinstance(steps, list) and len(steps) == 1, 'Expected a single facility build')
            runner.planning_runner._apply_plan(game, steps, finish=False)
            # The changed prefix gets a fresh stop. A repeated build ticket is stale.
            ep.serial += 1
            ep.pending = None
        else:
            runner.apply_choice(ep, stop, choice)
        return dict(finish=not game.planning, steps=game.plan[first:])
    runner.apply_choice(ep, stop, choice)
    return choice


def terminal(game):
    if game.failed:
        return dict(status='eliminated', turn=game.turn, mean_raw_seconds=None, samples=[]), None
    require(timing.is_finished_product(game), 'Episode did not settle naturally')
    timing._run_cached.cache_clear()
    result = timing.evaluate_finished(game)
    require(result['status'] == 'ok', f'Native timing failed: {result.get("reason")}')
    rows, preset, export = result['samples'], result['preset'], result['export']
    require(timing._run_cached.cache_info().misses == 1
            and len(rows) == result['sample_count'] == 36
            and [r['seed'] for r in rows] == list(timing.SEEDS)
            and preset['gate_schedule_sha256'] == timing.GATE_SHA
            and (preset['name'], preset['weather'], preset['going'], preset['style'])
                == ('日本杯', '晴', '良', '先行')
            and result['engine']['native_sha256'] == runner.NATIVE_SHA256
            and export['character'] == 'chrono-genesis'
            and all(math.isfinite(r['raw_seconds']) and r['raw_seconds'] > 0
                    and r['player_id'] == 'chrono-genesis' and 1 <= r['rank'] <= 18 for r in rows)
            and fmean(r['raw_seconds'] for r in rows) == result['mean_raw_seconds'],
            'Unexpected native Japan Cup endpoint')
    compact = dict(status='ok', mean_raw_seconds=result['mean_raw_seconds'],
                   samples=[dict(seed=r['seed'], gate=r['gate_number'], raw_seconds=r['raw_seconds'],
                                 rank=r['rank']) for r in rows],
                   display_stats=export['display_stats'], learned_skills=export['learned_skills'],
                   aptitudes=export['aptitudes'], points_remaining=game.skill_pt,
                   native_input_sha256=export['native_input_sha256'], native_skills=export['native_input']['skills'],
                   opponents_sha256=preset['opponents_sha256'], gates_sha256=timing.GATE_SHA,
                   native_calls=1)
    return compact, result


def policy_step(ep, stop, space, weights, stats, random=None, temperature=None):
    options = measured(stats, 'candidate_features', options_at, ep, stop, space)
    return rank_step(weights, stop.kind, options, stats, random, temperature)


def execute(ep, stop, step, stats, *, architecture=None):
    if architecture == 'deep256_room256_trial':
        from practice_room.advisor import jc_room_policy
        return jc_room_policy.execute(ep, stop, step, stats)
    choice = step['options'][step['selected']]['choice']
    executed = measured(stats, 'engine_progression', apply_step, ep, stop, choice)
    return dict(step, turn=stop.turn, serial=stop.serial, choice=choice, executed=executed)


def play_episode(seed, model, team_space, *, include_trace=True, include_game=False):
    """Greedy deployment path. The caller supplies a loaded model and active TeamFeatures.

    Returns seed, deck, opening, terminal (including the exact 36 race rows),
    per-episode timing and a full candidate/action trace unless opted out.
    Each ordinary action and each single shop decision is committed in Practice.
    """
    schema, fields = feature_contract()
    require(model.hidden_size == 128 and model.feature_schema == schema and model.card_fields == fields,
            'Runner model does not match the v3 128 checkpoint contract')
    return _play(seed, model, team_space, include_trace=include_trace, include_game=include_game)


def teacher_step(ep, stop, options, shopping_plan):
    if stop.kind in SHOPS:
        wanted = interfaces()[1].teacher_id(ep.game, stop.kind, shopping_plan)
        selected = next(i for i, option in enumerate(options) if option['id'] == wanted)
    else:
        wanted = runner.baseline_choice(ep, stop)
        selected = legacy.selected_index(stop.kind, options, wanted)
    return dict(kind=stop.kind, options=options, selected=selected, source='old_rule')


def compare_shop(ep, stop, space, weights, start_step):
    """Compare two legal completion routes restricted to different first buys."""
    options = start_step['options']
    buys = [i for i, option in enumerate(options) if option['choice']['action'] == 'buy']
    if len(buys) < 2:
        return dict(status='fewer_than_two_buys', label=None, routes=[])
    clock = timing._run_cached.cache_info()
    fields = interfaces()[1].FEATURE_FIELDS
    supported = [fields.index(f'coverage_{name}') for name in ('global', 'approximate', 'partial')]
    candidates = sorted(buys, key=lambda i: (
        not any(options[i]['features'][pos] for pos in supported),
        -start_step['logits'][i], str(options[i]['id'])))[:2]
    state_sha = legacy.state_sha(ep.game)
    routes, branches = [], []
    for i, other in (candidates, candidates[::-1]):
        stats = profile()
        branch = measured(stats, 'engine_progression', runner.fork_episode, ep)
        require(legacy.state_sha(branch.game) == state_sha and branch.pending == stop,
                'Final-shop fork did not start from the same stop and RNG')
        first = dict(kind=stop.kind, options=options, selected=i)
        steps = [execute(branch, stop, first, stats)]
        blocked = options[other]['id']
        while branch.pending is not None:
            available = measured(stats, 'candidate_features', options_at, branch, stop, space)
            next_step = rank_step(weights, stop.kind,
                                  [o for o in available if o['id'] != blocked], stats)
            steps.append(execute(branch, stop, next_step, stats))
            require(len(steps) <= 100, 'Final shop comparison exceeded purchase limit')
        branches.append(branch.game)
        routes.append(dict(first=options[i]['id'], blocked=blocked,
                           actions=[row['choice'] for row in steps], profile=stats))
    require(timing._run_cached.cache_info() == clock and legacy.state_sha(ep.game) == state_sha
            and ep.pending == stop, 'Paired branches altered the main shop or clock before settlement')
    for route, branch in zip(routes, branches, strict=True):
        route['terminal'], _ = measured(route['profile'], 'terminal_timing', terminal, branch)
        require(route['terminal']['status'] == 'ok', 'Comparison route did not finish')
    require(legacy.state_sha(ep.game) == state_sha and ep.pending == stop,
            'Paired timing changed the main shop')
    ordered = sorted(range(2), key=lambda i: (routes[i]['terminal']['mean_raw_seconds'], i))
    gap = (routes[ordered[1]]['terminal']['mean_raw_seconds']
           - routes[ordered[0]]['terminal']['mean_raw_seconds'])
    distinct = routes[0]['terminal']['native_skills'] != routes[1]['terminal']['native_skills']
    status = 'informative' if distinct and gap > 0 else 'raw_tie' if distinct else 'duplicate_native_skills'
    return dict(status=status, state_sha256=state_sha,
                quote_revision=options[candidates[0]]['choice']['quote_revision'],
                routes=routes, raw_seconds_order=ordered, raw_seconds_gap=gap,
                label=dict(kind=stop.kind, options=[options[i] for i in candidates], selected=ordered[0])
                if status == 'informative' else None)


def _play(seed, weights, space, *, include_trace=True, include_game=False, forced=None,
          teacher=False, exploration_seed=None, temperature=None, compare_final=False):
    start = perf_counter()
    require(type(seed) is int, 'Practice opening seed must be an integer')
    stats = profile()
    random = None if exploration_seed is None else Random(exploration_seed)
    deck, trace = deck_steps(space, stats, weights=weights, forced=forced)
    game = measured(stats, 'engine_progression', new_game, seed, deck)
    opening_game = runner.runner.fork_game(game) if include_game else None
    opening = dict(rng_sha256=digest(wire(game.rng.getstate())), stats=game.display_stats,
                   aptitudes=dict(game.aptitudes), hp=game.hp,
                   episode_id=game._effect_event_history['episode_id'])
    ep = measured(stats, 'engine_progression', runner.resume_episode, game, pool=True)
    clock = timing._run_cached.cache_info()
    final_compared = False
    paired = None
    old_plan = None
    stops = Counter()
    while (stop := measured(stats, 'engine_progression', runner.next_stop, ep)).kind != 'done':
        require(sum(stops.values()) < 500, 'Episode exceeded decision limit')
        stops[stop.kind] += 1
        if teacher:
            if stop.kind == 'shop_final' and old_plan is None:
                advice = measured(stats, 'other_policy', runner.baseline_choice, ep, stop)
                require(advice['status'] == 'ready', 'Old rule final shop did not return a purchase plan')
                old_plan = advice['steps'][:]
            options = measured(stats, 'candidate_features', options_at, ep, stop, space)
            step = measured(stats, 'other_policy', teacher_step, ep, stop, options, old_plan)
        else:
            step = policy_step(ep, stop, space, weights, stats, random, temperature)
        if compare_final and stop.kind == 'shop_final' and not final_compared:
            final_compared = True
            require(timing._run_cached.cache_info() == clock, 'Main rollout scored an unsettled race')
            pair_started = perf_counter()
            paired = compare_shop(ep, stop, space, weights, step)
            paired['wall_seconds'] = perf_counter() - pair_started
            clock = timing._run_cached.cache_info()
        executed = execute(ep, stop, step, stats)
        if teacher and stop.kind == 'shop_final' and executed['executed']['purchased']:
            old_plan.pop(0)
        if include_trace:
            trace.append(executed)
    require(timing._run_cached.cache_info() == clock, 'Main rollout scored an unsettled race')
    if not game.failed:
        require(ep.handled_mid == set(runner.MID_SHOP_TURNS) and stops['shop_final'] > 0
                and (not teacher or old_plan == []), 'Successful career skipped a shop or legacy purchase')
    finish, raw_timing = measured(stats, 'terminal_timing', terminal, game)
    result = dict(seed=seed, deck=deck, opening=opening, trace=trace if include_trace else [],
                  terminal=finish, decision_counts=dict(stops, deck=5), profile=stats,
                  shop_pair=paired, pid=os.getpid(), player_seconds=perf_counter() - start,
                  completed_utc=utc())
    if include_game:
        result.update(game=game, opening_game=opening_game, timing=raw_timing)
    return result


def team_space(snapshot):
    active, _ = legacy.team_spaces(dict(pool_revision=snapshot['revision'],
                                          settings=snapshot['settings'], active_pairs=snapshot['active']))
    require(snapshot['revision'] == 5 and len(active.cards) == 19, 'Expected revision 5 with 19 active profiles')
    return active


def teacher_collection_provenance(pinned, snapshot):
    old_freeze = WORK / 'teacher-freeze.json'
    if not old_freeze.exists():
        return None
    old = read(old_freeze)
    archived_source = WORK / 'teacher-controller-source.py'
    current = Path(__file__).read_bytes()
    historical = archived_source.read_bytes()
    source_name = Path(__file__).name
    old_files = {k: v for k, v in old['sources']['files'].items() if k != source_name}
    new_files = {k: v for k, v in pinned['files'].items() if k != source_name}
    source_prefix = b'\ndef teacher_collection_provenance('
    require(digest(historical) == old['sources']['files'][source_name]
            and old_files == new_files
            and {k: v for k, v in old['sources'].items() if k != 'files'}
                == {k: v for k, v in pinned.items() if k != 'files'}
            and historical.split(b'\ndef freeze(', 1)[0] == current.split(source_prefix, 1)[0]
            and historical.split(b'\ndef make_jobs(', 1)[1].split(b'\ndef cohort(', 1)[0]
                == current.split(b'\ndef make_jobs(', 1)[1].split(b'\ndef cohort(', 1)[0]
            and wire(old['pool']) == wire(snapshot) and old['teacher'] == list(TEACHER)
            and old['race_seeds'] == list(timing.SEEDS) and old['gate_sha256'] == timing.GATE_SHA
            and old['base'] == BASE and old['python'] == sys.version,
            'Original teacher receipts came from different episode or collection source')
    return dict(freeze_sha256=file_sha(old_freeze), collection_source_sha256=digest(historical),
                reason='Reuse sealed teacher episodes; pair by the input Practice seed before construction')


def freeze():
    from numpy import __version__ as numpy_version

    path = WORK / 'freeze.json'
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT).returncode == 0,
            'Current HEAD is outside the authorized baseline')
    pinned = sources()
    extra = [Path(__file__).resolve(), ROOT / 'train_jc_joint_v2.py', ROOT / 'models/island-jc-joint-v2.json',
             ROOT / 'models/island-jc-joint-v2-training.json', ROOT / 'models/island-jc-joint-v2-evaluation.json']
    pinned['files'].update({p.relative_to(ROOT).as_posix(): file_sha(p) for p in extra})
    schema, fields = feature_contract()
    snapshot = snapshot_record()
    contract = dict(base=BASE, python=sys.version, numpy=numpy_version, sources=pinned,
                    pool=snapshot, feature_schema=schema, card_fields=fields,
                    teacher_collection=teacher_collection_provenance(pinned, snapshot),
                    race_seeds=timing.SEEDS, gate_sha256=timing.GATE_SHA,
                    teacher=TEACHER, validation=VALIDATION, reinforcement=OPENINGS, reserve=RESERVE_OPENINGS,
                    temperatures=TEMPERATURES, warm_epochs=WARM_EPOCHS, warm_rate=WARM_RATE,
                    update_rate=UPDATE_RATE, init_seed=INIT_SEED, hidden_size=128,
                    reward='negative mean of 36 raw seconds; same input Practice seed leave-one-out',
                    deck_rollout='externally supplied four legal decks per opening; paired winner CE',
                    holdout_used=False)
    seal(path, wire(contract))
    return read(path)


def make_jobs(mode, space, batch=0, *, reserve=False):
    replacements = legacy.replacement_decks(space)
    if mode == 'teacher':
        return [dict(seed=seed, arm=arm, mode=mode, forced=deck)
                for seed, replacement in zip(TEACHER, replacements, strict=True)
                for arm, deck in enumerate((DEFAULT_DECK, final_slots(replacement)))]
    if mode == 'greedy':
        return [dict(seed=seed, arm=0, mode=mode) for seed in VALIDATION]
    starts = (RESERVE_OPENINGS if reserve else OPENINGS)[batch]
    decks = [DEFAULT_DECK, *(final_slots(d) for d in replacements[5 * batch:5 * batch + 5])]
    require(len(set(decks)) == 6, 'Duplicate panel decks')
    return [
        dict(seed=seed, arm=arm, mode=mode, forced=decks[(2 * i + arm) % len(decks)],
             exploration_seed=9_031_090_000 + seed * 16 + arm, temperature=TEMPERATURES[batch],
             compare_final=arm < 3)
        for i, seed in enumerate(starts) for arm in range(4)
    ]


def spawn_init(checkpoint_path, checkpoint_sha, freeze_sha, snapshot):
    global WORKER
    if checkpoint_path is None:
        weights = None
    else:
        require(file_sha(checkpoint_path) == checkpoint_sha, 'Worker checkpoint hash changed')
        weights = load_model(checkpoint_path)
    WORKER = (team_space(snapshot), weights, checkpoint_sha, freeze_sha)


def spawn_episode(job):
    space, weights, checkpoint_sha, freeze_sha = WORKER
    seed, mode = job['seed'], job['mode']
    if mode == 'greedy':
        row = play_episode(seed, weights, space)
    else:
        row = _play(seed, weights, space, forced=job['forced'], teacher=mode == 'teacher',
                    exploration_seed=job.get('exploration_seed'), temperature=job.get('temperature'),
                    compare_final=job.get('compare_final', False))
    row.update(job=job, checkpoint_sha256=checkpoint_sha, freeze_sha256=freeze_sha)
    return (gzip.compress(wire(row), compresslevel=2, mtime=0), row['pid'],
            row['terminal']['mean_raw_seconds'], row['player_seconds'])


def verify_panel(panel):
    if panel['status'] == 'eliminated':
        require(panel['mean_raw_seconds'] is None and panel['samples'] == [], 'Elimination has fictitious timing')
        return
    rows = panel['samples']
    require(panel['status'] == 'ok' and panel['native_calls'] == 1 and panel['gates_sha256'] == timing.GATE_SHA
            and tuple(r['seed'] for r in rows) == timing.SEEDS
            and all(math.isfinite(r['raw_seconds']) and r['raw_seconds'] > 0 and 1 <= r['rank'] <= 18 for r in rows)
            and fmean(r['raw_seconds'] for r in rows) == panel['mean_raw_seconds'], 'Invalid terminal timing receipt')


def cohort(name, jobs, weights_path, frozen, workers, *, verify_only=False):
    directory = WORK / name
    checkpoint_sha = file_sha(weights_path) if weights_path else None
    teacher_origin = frozen['teacher_collection'] if name == 'teacher' else None
    freeze_sha = teacher_origin['freeze_sha256'] if teacher_origin else file_sha(WORK / 'freeze.json')
    paths = [directory / f'{job["seed"]}-{job["arm"]}.json.gz' for job in jobs]
    missing = [(job, path) for job, path in zip(jobs, paths, strict=True) if not path.exists()]
    require(not teacher_origin or not missing, 'Missing immutable teacher receipt from the original collection')
    started = perf_counter()
    if missing:
        require(not verify_only, f'Missing {name} episode receipts')
        print(f'{utc()} {name} start missing={len(missing)} workers={workers}', flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=spawn_init,
                                 initargs=(weights_path, checkpoint_sha, freeze_sha, frozen['pool'])) as executor:
            pending = {executor.submit(spawn_episode, job): (job, path) for job, path in missing}
            for future in as_completed(pending):
                job, path = pending[future]
                data, pid, seconds, elapsed = future.result()
                seal(path, data)
                print(f'{utc()} {name} {job["seed"]}/{job["arm"]} pid={pid} raw={seconds} '
                      f'worker_seconds={elapsed:.2f}', flush=True)
    rows, receipts = [], []
    for job, path in zip(jobs, paths, strict=True):
        row = read(path)
        require(wire(row['job']) == wire(job) and row['checkpoint_sha256'] == checkpoint_sha
                and row['freeze_sha256'] == freeze_sha, f'Wrong episode receipt: {path}')
        verify_panel(row['terminal'])
        if row['shop_pair']:
            for route in row['shop_pair']['routes']:
                verify_panel(route['terminal'])
        rows.append(row)
        receipts.append(dict(path=path.relative_to(WORK).as_posix(), sha256=file_sha(path)))
    require(len({r['opening']['episode_id'] for r in rows}) == len(rows), f'Reused episodes in {name}')
    manifest_path = directory / 'cohort.json'
    if not manifest_path.exists():
        require(not verify_only, f'Missing {name} manifest')
        seal(manifest_path, wire(dict(receipts=receipts, current_pass_wall_seconds=perf_counter() - started,
                                      started_jobs=len(missing), workers=workers, controller_pid=os.getpid())))
    manifest = read(manifest_path)
    require(manifest['receipts'] == receipts, f'Mismatched {name} receipt digest')
    return rows, manifest


def summarize(rows, manifest):
    completed = [r for r in rows if r['terminal']['status'] == 'ok']
    count = Counter()
    episodes = []
    for row in rows:
        count.update(row['decision_counts'])
        shop = row['shop_pair']
        episodes.append({k: row[k] for k in ('seed', 'job', 'deck', 'opening', 'pid', 'player_seconds',
                       'terminal', 'decision_counts', 'profile')} |
                        dict(shop_pair={k: v for k, v in shop.items() if k != 'label'} if shop else None))
    return dict(manifest=manifest, episodes=episodes, completed=len(completed), eliminated=len(rows)-len(completed),
                mean_raw_seconds=fmean(r['terminal']['mean_raw_seconds'] for r in completed) if completed else None,
                raw_samples=36 * len(completed), decisions=dict(count),
                profiles={k: sum(row['profile'][k] for row in rows) for k in PROFILE_KEYS},
                pair_route_terminal_worker_seconds=sum(
                    route['profile']['terminal_timing'] for row in rows if row['shop_pair']
                    for route in row['shop_pair']['routes']),
                worker_seconds=sum(r['player_seconds'] for r in rows),
                pids=sorted({r['pid'] for r in rows}))


def complete_by_seed(rows):
    by_seed = {}
    for row in rows:
        require(row['job']['seed'] == row['seed'], 'A finished episode has a different input seed')
        by_seed.setdefault(row['seed'], []).append(row)
    for seed, group in by_seed.items():
        require(len({wire(r['deck']) for r in group}) == len(group), f'Duplicate deck at opening {seed}')
    return {seed: [r for r in group if r['terminal']['status'] == 'ok']
            for seed, group in by_seed.items()}


def preferred_deck_examples(rows):
    examples, pairs = [], []
    for seed, group in complete_by_seed(rows).items():
        if len(group) < 2:
            continue
        order = sorted(group, key=lambda r: (r['terminal']['mean_raw_seconds'], r['job']['arm']))
        winner = order[0]
        used = winner['terminal']['mean_raw_seconds'] < order[-1]['terminal']['mean_raw_seconds']
        if used:
            examples.extend(row for row in winner['trace'] if row['kind'] == 'deck' and len(row['options']) > 1)
        pairs.append(dict(seed=seed, label_used=used,
                          same_post_opening_rng=len({r['opening']['rng_sha256'] for r in order}) == 1,
                          order=[
            dict(arm=r['job']['arm'], deck=r['deck'], opening_rng_sha256=r['opening']['rng_sha256'],
                 opening_stats=r['opening']['stats'], mean_raw_seconds=r['terminal']['mean_raw_seconds'])
            for r in order]))
    require(examples, 'No measured same-opening deck preference')
    return examples, pairs


def teacher_examples(rows):
    completed = [row for row in rows if row['terminal']['status'] == 'ok']
    require(len(completed) == len(rows) == 32, 'A re-collected legacy teacher did not finish')
    deck, preferred = preferred_deck_examples(rows)
    by_kind = {k: [] for k in KINDS}
    by_kind['deck'] = deck
    weights = []
    ordered = sorted(completed, key=lambda r: (r['terminal']['mean_raw_seconds'], r['seed'], r['job']['arm']))
    for rank, row in enumerate(ordered):
        weight = 3 if rank < 8 else 2 if rank < 16 else 1
        weights.append(dict(seed=row['seed'], arm=row['job']['arm'], weight=weight))
        for i, step in enumerate(row['trace']):
            kind = step['kind']
            # Keep mandatory race/rest choices if they are forced for the audit,
            # and subsample ordinary turns deterministically across each opening.
            if kind == 'deck' or (kind == 'turn' and (i + row['seed'] + row['job']['arm']) % 3 != 0
                                  and len(step['options']) > 1):
                continue
            by_kind[kind].extend([step] * weight)
    # Balance rare heads before fitting the single shared objective. Retain each
    # original trajectory's relative weight within its phase.
    resample = {}
    examples = []
    for kind, steps in by_kind.items():
        multi = sum(len(step['options']) > 1 for step in steps)
        require(multi > 0, f'No selectable teacher examples for {kind}')
        multiplier = min(8, max(1, 384 // multi))
        examples.extend(steps * multiplier)
        resample[kind] = dict(nonforced_weighted_rows=multi, phase_repeat=multiplier)
    return examples, dict(preferred_decks=preferred, episode_weights=weights, phase_sampling=resample,
                          turn_rule='one third of non-forced turns by stable episode/decision index')


def deltas(before, after):
    import numpy as np

    blocks = {k: after.params[k] - before.params[k] for k in before.params}
    heads = {k: float(np.linalg.norm(blocks['heads'][i])) for i, k in enumerate(KINDS)}
    result = dict(token=float(np.linalg.norm([np.linalg.norm(blocks[k]) for k in ('token_w', 'token_b')])),
                  interaction=float(np.linalg.norm([np.linalg.norm(blocks[k])
                      for k in ('self_w', 'peer_w', 'interaction_b')])),
                  trunk=float(np.linalg.norm([np.linalg.norm(blocks[k]) for k in ('trunk_w', 'trunk_b')])),
                  heads=heads)
    require(all(math.isfinite(v) and v > 0 for v in
                (result['token'], result['interaction'], result['trunk'], *heads.values())),
            'Token, interaction, shared trunk and all six heads must have changed')
    return result


def fit_checkpoint(name, before, fit, *args, verify_only=False, **kwargs):
    path = WORK / 'weights' / f'{name}.json'
    metrics = path.with_suffix('.metrics.json')
    predecessor = digest(wire(model_api().serialize(before)))
    if not metrics.exists():
        require(not verify_only, f'Missing {name} optimizer receipt')
        print(f'{utc()} optimizing {name} controller_pid={os.getpid()}', flush=True)
        start = perf_counter()
        after, fit_report = fit(before, *args, **kwargs)
        optimizer_wall = perf_counter() - start
        seal(path, wire(model_api().serialize(after)) + b'\n')
        changes = deltas(before, load_model(path))
        seal(metrics, wire(dict(parent_parameter_sha256=predecessor, checkpoint_sha256=file_sha(path),
                                optimizer_wall_seconds=optimizer_wall, controller_pid=os.getpid(),
                                measured_parameter_delta_l2=changes, optimizer=fit_report)))
    data = read(metrics)
    after = load_model(path)
    require(data['parent_parameter_sha256'] == predecessor and data['checkpoint_sha256'] == file_sha(path)
            and data['measured_parameter_delta_l2'] == deltas(before, after), f'{name}: checkpoint mismatch')
    return path, after, data


def reward_examples(rows):
    deck, deck_pairs = preferred_deck_examples(rows)
    by_seed = complete_by_seed(rows)
    kept = [r for g in by_seed.values() if len(g) >= 2 for r in g]
    require(len(kept) >= 16, 'Reinforcement cohort has fewer than 16 timed episodes with same-opening peers')
    rewards = [-r['terminal']['mean_raw_seconds'] for r in kept]
    traces = [[s for s in r['trace'] if s['kind'] != 'deck'] for r in kept]
    require(all(s.get('probability', 0) > 0 for trace in traces for s in trace),
            'An on-policy decision lacks the actual sampled probability')
    outcomes = Counter(r['shop_pair']['status'] for r in rows if r['shop_pair'])
    pairs = [r['shop_pair'] for r in rows if r['shop_pair'] and r['shop_pair']['label'] is not None]
    require(len({p['state_sha256'] for p in pairs}) == len(pairs), 'A paired final state was reused')
    shop = [p['label'] for p in pairs]
    auxiliary = [*deck, *(shop * max(1, len(deck) // max(1, len(shop))))]
    diagnostics = dict(deck=deck_pairs, shop_outcomes=dict(outcomes), learning_deck_rows=len(deck),
                       learning_shop_comparisons=len(shop), auxiliary_rows=len(auxiliary),
                       on_policy_episodes=len(traces), on_policy_decisions=sum(map(len, traces)),
                       deck_policy_gradient_decisions=0)
    return traces, rewards, [r['seed'] for r in kept], auxiliary, diagnostics


def validation(name, path, space, frozen, workers, verify_only=False):
    rows, manifest = cohort(f'validation-{name}', make_jobs('greedy', space), path, frozen, workers,
                            verify_only=verify_only)
    result = summarize(rows, manifest)
    for row in rows:
        require(all(step['greedy'] == step['options'][step['selected']]['id'] and 'probability' not in step
                    for step in row['trace']) and row['shop_pair'] is None,
                'Validation did not use the deterministic shared endpoint')
    print(f'{utc()} {name} validation mean_raw={result["mean_raw_seconds"]} '
          f'eliminated={result["eliminated"]} sha256={file_sha(path)}', flush=True)
    return result


def train(frozen, workers, verify_only=False):
    model = model_api()
    space = team_space(frozen['pool'])
    schema, fields = feature_contract()
    initial = model.initialize(seed=INIT_SEED, hidden_size=128, card_fields=fields, feature_schema=schema)
    rows, manifest = cohort('teacher', make_jobs('teacher', space), None, frozen, workers,
                            verify_only=verify_only)
    examples, labels = teacher_examples(rows)
    teacher = summarize(rows, manifest) | labels
    del rows
    warm_path, weights, cloning = fit_checkpoint('warm', initial, model.behavior_clone, examples,
                                                 epochs=WARM_EPOCHS, learning_rate=WARM_RATE,
                                                 verify_only=verify_only)
    del examples
    warm = validation('warm', warm_path, space, frozen, workers, verify_only)
    batches = []
    prior = warm_path
    for index, _ in enumerate(OPENINGS):
        name = f'batch-{index + 1}'
        rows, manifest = cohort(f'rollout-{name}', make_jobs('rollout', space, index), prior, frozen, workers,
                                verify_only=verify_only)
        reserve = None
        if sum(len(g) for g in complete_by_seed(rows).values() if len(g) >= 2) < 16:
            more, reserve = cohort(f'rollout-{name}-reserve', make_jobs('rollout', space, index, reserve=True),
                                   prior, frozen, workers, verify_only=verify_only)
            rows.extend(more)
            del more
        traces, rewards, groups, auxiliary, diagnostics = reward_examples(rows)
        path, weights, update = fit_checkpoint(name, weights, model.policy_update, traces, rewards,
                                               groups=groups, auxiliary=auxiliary, learning_rate=UPDATE_RATE,
                                               verify_only=verify_only)
        rollout = summarize(rows, manifest) | dict(reserve_manifest=reserve)
        del traces, auxiliary, rows
        batches.append(dict(batch=index + 1, parent_sha256=file_sha(prior), checkpoint_sha256=file_sha(path),
                            rollout=rollout, reward_evidence=diagnostics, update=update,
                            validation=validation(name, path, space, frozen, workers, verify_only)))
        prior = path
    pairs = [episode['shop_pair'] for b in batches for episode in b['rollout']['episodes']
             if episode['shop_pair'] and episode['shop_pair']['status'] == 'informative']
    decks = {wire(row['deck']) for b in batches for row in b['rollout']['episodes']
             if row['terminal']['status'] == 'ok'}
    require(len({p['state_sha256'] for p in pairs}) == len(pairs) >= 8 and len(decks) >= 8,
            'Insufficient informative paired final stops or experienced complete legal decks')
    eligible = [b for b in batches if b['validation']['eliminated'] == 0]
    require(eligible, 'No reinforcement checkpoint finished every fixed validation opening')
    best = min(eligible, key=lambda b: (b['validation']['mean_raw_seconds'], b['batch']))
    winner = WORK / 'weights' / f'batch-{best["batch"]}.json'
    require(freeze() == frozen and file_sha(winner) == best['checkpoint_sha256'],
            'Training inputs or winner drifted')
    report = dict(schema='jc-joint-training/v3-128', status='complete', freeze=frozen,
                  freeze_sha256=file_sha(WORK / 'freeze.json'), source_sha256=file_sha(Path(__file__)),
                  release_sha256=file_sha(winner), selected_batch=best['batch'],
                  selection='lowest fixed validation mean among reinforcement checkpoints with eight completions',
                  teacher=teacher, warm=dict(checkpoint_sha256=file_sha(warm_path), validation=warm, update=cloning),
                  reinforcement=batches, informative_shop_pairs=len(pairs), distinct_finished_decks=len(decks),
                  holdout_used_for_training_or_selection=False)
    report_bytes = wire(report) + b'\n'
    if verify_only:
        require(REPORT.read_bytes() == report_bytes and RELEASE.read_bytes() == winner.read_bytes(),
                'Published artifacts differ from reconstructed training evidence')
    else:
        seal(RELEASE, winner.read_bytes())
        seal(REPORT, report_bytes)
    load_model(RELEASE)
    print(f'{utc()} readback OK selected_batch={best["batch"]} source_sha256={report["source_sha256"]} '
          f'release_sha256={file_sha(RELEASE)} report_sha256={file_sha(REPORT)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    print(f'{utc()} {args.stage} controller_pid={os.getpid()} workers={args.workers} work={WORK}', flush=True)
    with RoomOwner(WORK):
        train(freeze(), args.workers, verify_only=args.stage == 'verify')


if __name__ == '__main__':
    main()
