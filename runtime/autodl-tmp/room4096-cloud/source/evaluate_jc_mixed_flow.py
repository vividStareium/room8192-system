"""JC-MIX-EVAL: pre-registered three-arm offline Japan Cup evaluation (Python 3.14)."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import evaluate_jc_coach as prior
from evaluate_event_advisor import full_state_digest, terminal
from practice_room.advisor import runner
from practice_room.application.ownership import RoomOwner
from practice_room.content.user_island import DEFAULT_DECK
from practice_room.japan_cup import timing
from practice_room.journal.codec import canonical_value_bytes

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / 'models/island-jc-mixed-flow-evaluation.json'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-mix-eval-104200-v1'
HEAD = '2fd45eb654c07a17dded0ca97d5216b0c826d04a'
SEEDS = tuple(range(104200, 104216))
ARMS = ('baseline', 'teach', 'shared')
LOCK = {'card_id': 'tucker-bryne-instinct', 'level': 50}
PINNED = {
    'evaluate_jc_coach.py': 'bb5451a56e19a0e30cf44587e169bfda7f5f231460ff26e58de098202cb634e2',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
    'models/island-six-jc-coach-v1.json': '8fd00360bb7d774815523a313b5302db096e03dc64286c615c35eecc6532de2d',
    'models/island-six-jc-shop-v1.json': 'e9451a6cb8395d65b8633cf0f1b6e70574d037a20050cb494e8d08d49ef771a9',
    'models/island-jc-deck-selector-v1.json': '9a0157c3a524ae6dfcb5ea5fed21e1597af0980bce9976e9f2305b1394dc16b6',
}
PLAN = dict(
    schema='jc-mixed-flow/v1', lease='JC-MIX-EVAL', git_head=HEAD,
    source_seeds=list(SEEDS), race_seeds=list(timing.SEEDS), gates=prior.cup.EXPECTED_GATES,
    gate_sha256=timing.GATE_SHA, races_per_finished_product=36, character='chrono-genesis',
    locked=[LOCK], prior_weights=PINNED,
    baseline='原六槽；evaluate_jc_coach.baseline_episode：V1回合、V2事件、Practice.recommend建设、评分预算终局购物。',
    teach='默认 selector 推理六槽；从开局至自然结算调用部署 teach 钩子；终局模型候选按36场重排。',
    shared='与教练同一推荐六槽；trial.grow 共用面板规则、首项事件、推荐建设、neutral_shop_advice 终局购物。',
    comparisons=['baseline minus teach (primary)', 'shared minus teach (secondary)'],
    inference='Positive is faster for teach. One difference per opening seed, two-sided paired Student t 95% CI (df=15). All 16 complete pairs required per contrast; no substitutions, early stopping, or significance-dependent reporting.',
    opening='Fresh Practice with the same integer seed; deterministic same-deck replicas verify start equivalence. Different decks can change initial state and RNG consumption; their contrast estimates the joint workflow.',
)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def files_sha(names):
    return {str(name): file_sha(ROOT / name) for name in sorted(set(names))}


def verify_pins():
    require(files_sha(PINNED) == PINNED, 'protected source or model SHA changed')


def baseline_contract():
    names = ['evaluate_jc_coach.py', 'evaluate_planning_advisor.py', 'evaluate_event_advisor.py',
             'evaluate_island_advisor.py', 'evaluate_six_japan_cup.py',
             'models/island-six-v1.json', 'models/island-six-events-v2.json']
    names.extend(path.name for path in ROOT.glob('*.py')
                 if not path.name.startswith(('test', 'evaluate_', 'train_', 'jc_deck_fit', 'serve')))
    for folder in ('core', 'content', 'events', 'journal', 'japan_cup', 'policies', 'scoring'):
        names.extend(path.relative_to(ROOT).as_posix()
                     for path in (ROOT / 'practice_room' / folder).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.json'))
    for folder in ('content', 'content-unified', 'content-island-rules', 'content-card-effects'):
        names.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / folder).rglob('*.json'))
    names.extend(['practice_room/unified_config.py', 'practice_room/presentation/zh_cn.json'])
    names.extend('practice_room/advisor/' + name + '.py' for name in
                 ('runner', 'event_runner', 'planning_runner', 'event_policy', 'event_features',
                  'features', 'policy', 'rules', 'skill_budget'))
    sources = (deck_rows, opening, play_baseline, run_clock, validate_clock, new_opening,
               episode_result, execute_baseline, read_record, write_record)
    return dict(files=files_sha(names), evaluator_functions=digest([inspect.getsource(f) for f in sources]))


def deck_rows(game):
    return [{k: row[k] for k in ('card_id', 'level')} for row in game.card_instances]


def state_fields(game):
    return {k: v for k, v in game.serialize_state().items() if k != 'effect_event_history'}


def opening(game):
    state = game.serialize_state()
    history = state.get('effect_event_history') or {}
    return dict(seed=game.seed, deck=deck_rows(game), full_state_sha256=full_state_digest(game),
                content_identity=game.content_identity, rng_sha256=digest(game.rng.getstate()),
                state_fields_sha256={k: sha256(canonical_value_bytes(v)).hexdigest()
                                     for k, v in state_fields(game).items()},
                visible=dict(turn=game.turn, stats=list(game.display_stats), hp=game.hp,
                             max_hp=game.max_hp, mood=game.mood, skill_pt=game.skill_pt,
                             positions=list(game.positions), bonds=list(game.bonds),
                             pending_titles=[v['title'] if isinstance(v, dict) and 'title' in v else str(v)
                                             for v in game.pending_events]),
                episode_id=history.get('episode_id'))


def new_opening(seed, deck=None):
    if deck is None:
        return runner.new_game(seed)
    from engine import Practice
    from practice_room.content.user_island import USER_PRESET, user_island_content
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

    return Practice(seed=seed, content=user_island_content(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)


def play_baseline(game, seed, folder):
    return prior.baseline_episode(game, seed, folder)


def run_clock(game):
    require(timing.is_finished_product(game), 'episode did not naturally settle as a finished product')
    before = full_state_digest(game)
    # Even a just-scored purchase portfolio gets a fresh native evaluation of the bought product.
    timing._run_cached.cache_clear()
    result = timing.evaluate_finished(game)
    require(timing._run_cached.cache_info().misses == 1, 'terminal timing did not use a fresh native call')
    require(full_state_digest(game) == before, 'timing mutated the finished product')
    validate_clock(result)
    return result


def validate_clock(result):
    require(result['status'] == 'ok', f"terminal timing failed: {result.get('reason')}")
    samples = result['samples']
    gates = [row['gate_number'] for row in samples]
    raw = [row['raw_seconds'] for row in samples]
    preset = result['preset']
    require(result['sample_count'] == len(samples) == 36
            and [row['seed'] for row in samples] == list(timing.SEEDS)
            and gates == PLAN['gates'] == [row['gate_number'] for row in preset['gate_schedule']]
            and all(sorted(gates[i:i+18]) == list(range(1, 19)) for i in (0, 18))
            and preset['gate_schedule_sha256'] == PLAN['gate_sha256']
            and len(preset['opponents']) == 17
            and all(row['player_id'] == PLAN['character'] and row['horse_number'] == gate
                    and row['player_index'] == gate - 1 for row, gate in zip(samples, gates, strict=True))
            and all(math.isfinite(x) and x > 0 for x in raw)
            and statistics.fmean(raw) == result['mean_raw_seconds']
            and result['score'] == -result['mean_raw_seconds']
            and result['engine']['native_sha256'] == prior.cup.QUARTER_RELEASE[
                'practice_room/japan_cup/native/japan_cup.exe'],
            'race panel, physical player clock, or native engine mismatch')


def episode_result(game, seed, arm, folder, start, audit):
    clock = run_clock(game)
    h = prior.planning.save_snapshot(folder / 'terminal.json', game, f'planning-{seed}')
    require(clock['export']['deck'] == deck_rows(game)
            and clock['export']['learned_skills'] == list(game.skills), 'terminal export changed deck or skills')
    return dict(seed=seed, arm=arm, worker_pid=os.getpid(), opening=start, terminal_snapshot_sha256=h,
                terminal_state_sha256=full_state_digest(game), career=terminal(game),
                skill_points=game.skill_pt, audit=audit, timing=clock)


def record_folder(key, arm, seed):
    return WORK / key / arm / str(seed)


def read_record(folder, key, arm, seed):
    record = prior.cache(folder / 'receipt.json', key)
    require((record['arm'], record['seed']) == (arm, seed)
            and file_sha(folder / 'terminal.json') == record['terminal_snapshot_sha256'],
            'checkpoint identity or terminal snapshot SHA mismatch')
    validate_clock(record['timing'])
    return record


def write_record(folder, key, record):
    prior.seal(folder / 'receipt.json', key, record)


def execute_baseline(seed, key):
    verify_pins()
    folder = record_folder(key, 'baseline', seed)
    folder.mkdir(parents=True, exist_ok=True)
    game = new_opening(seed)
    start = opening(game)
    require(start['deck'] == [{'card_id': c, 'level': lv} for c, lv in DEFAULT_DECK],
            'legacy baseline deck mismatch')
    prior.planning.save_snapshot(folder / 'opening.json', game, f'planning-{seed}')
    audit = play_baseline(game, seed, folder)
    record = episode_result(game, seed, 'baseline', folder, start, audit)
    write_record(folder, key, record)
    return record['worker_pid']


def freeze_plan():
    WORK.mkdir(exist_ok=True)
    path = WORK / 'protocol.json'
    if not path.exists():
        prior.save(path, {'plan': PLAN, 'frozen_utc': now()})
    require(json.loads(path.read_bytes())['plan'] == PLAN, 'pre-registered protocol mismatch')
    return file_sha(path)


def freeze_baseline(protocol_sha, timer):
    contract = baseline_contract()
    key = digest([protocol_sha, contract, timer])
    path = WORK / f'baseline-{key}.json'
    seal = dict(key=key, contract=contract, timer=timer, protocol_sha256=protocol_sha)
    if not path.exists():
        prior.save(path, seal)
    require(json.loads(path.read_bytes()) == seal, 'baseline checkpoint is from another freeze')
    return seal


def run_arms(jobs, workers):
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, *args): label for label, fn, args in jobs}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                arm, seed = futures[future]
                pid = future.result()
                print(f'{now()} {i}/{len(jobs)} arm={arm} seed={seed} worker_pid={pid}', flush=True)
        except BaseException:
            pool.terminate_workers()
            raise


def baseline_jobs(key):
    jobs = []
    for seed in SEEDS:
        folder = record_folder(key, 'baseline', seed)
        if (folder / 'receipt.json').exists():
            read_record(folder, key, 'baseline', seed)
        else:
            jobs.append((('baseline', seed), execute_baseline, (seed, key)))
    return jobs


# The original protocol stays in TEMP as a historical, baseline-only namespace.
# A separate protocol registers the changed treatment before the v2 prediction.
V2_MODEL = ROOT / 'models/island-jc-deck-selector-coach-v2.json'
V2_TRAINING = ROOT / 'models/island-jc-deck-selector-coach-training.json'
V2_PROTOCOL = {
    **PLAN, 'schema': 'jc-mixed-flow/coach-v2',
    'previous_treatment_status': 'superseded before old-selector treatment runs; baseline checkpoints retained',
    'selector_model': V2_MODEL.relative_to(ROOT).as_posix(),
    'teach': 'coach-v2 默认推理六槽；实际部署 teach 的回合、事件、设施及购物全程执行，终局按36场重排。',
    'shared': '同一 coach-v2 六槽，按上一轮共用面板、首项事件、推荐建设、中立终局购物。',
    'reporting': 'Primary is joint deck and policy, secondary fixes the deck and changes the workflow. No optional fourth arm.',
}
DECISION_GROUPS = {'turn': 'turn', 'event': 'event', 'facility': 'facility',
                   'shop_mid': 'shop', 'shop_final': 'shop'}


def freeze_v2_protocol(original):
    path = WORK / 'protocol-coach-v2.json'
    fixed = dict(plan=V2_PROTOCOL, predecessor_protocol_sha256=original)
    if not path.exists():
        prior.save(path, {**fixed, 'frozen_utc': now()})
    saved = json.loads(path.read_bytes())
    require({k: saved[k] for k in fixed} == fixed, 'coach-v2 protocol drift')
    return file_sha(path)


def inference_contract():
    names = ['train_jc_deck_trial.py', 'practice_room/advisor/jc_deck_trial.py']
    names.extend(f'practice_room/advisor/{name}.py' for name in
                 ('jc_coach', 'jc_coach_runner', 'jc_mixed_coach', 'jc_shop',
                  'facility_planner', 'jc_deck_policy'))
    return files_sha(names)


def validate_training_seeds(training):
    seeds = training['source_seeds']
    require(type(seeds) is list and seeds and all(type(s) is int for s in seeds)
            and len(set(seeds)) == len(seeds) and not set(seeds).intersection(SEEDS),
            'coach-v2 fit seeds missing, duplicated or overlap the held-out careers')
    require(not set(SEEDS).intersection(prior.SEEDS)
            and all(not 101000 <= s <= 103999 for s in SEEDS), 'overlap with prior JC evaluations')
    return seeds


def verify_training(training):
    seeds = validate_training_seeds(training)
    data = V2_TRAINING.read_bytes()
    report_sha = sha256(data).hexdigest()
    report = json.loads(data)
    plan = report['protocol']
    require(training['source'] == V2_TRAINING.name and training['source_sha256'] == report_sha
            and report['schema'] == 'jc-mixed-selector-fit/v1' and report['status'] == 'complete'
            and plan['git_head'] == HEAD and plan['source_seeds'] == seeds
            and plan['evaluation_opening_seeds'] == training['evaluation_opening_seeds'] == list(SEEDS)
            and plan['race_seeds'] == list(timing.SEEDS)
            and plan['gate_schedule_sha256'] == training['gate_schedule_sha256'] == timing.GATE_SHA
            and training['policy'] == plan['policy'] == 'deployed_japan_cup_coach'
            and training['inference_domain'] == 'fixed_six_extrapolation' and training['shop'] == 'official'
            and training['plan_sha256'] == report['plan_sha256']
            and plan['coach_sha256'] == training['coach_sha256'] == PINNED[
                'models/island-six-jc-coach-v1.json']
            and plan['shop_sha256'] == training['shop_sha256'] == PINNED[
                'models/island-six-jc-shop-v1.json']
            and plan['inference_sha256'] == training['inference_sha256'] ==
                files_sha(training['inference_sha256']),
            'coach-v2 training binding, deployment source or report SHA mismatch')
    records = report['records']
    counts = Counter(r['seed'] for r in records)
    expected_pairs = {(seed, deck) for seed in seeds for deck in plan['fit_decks']}
    require(training['decks'] == len(plan['fit_decks']) == 45
            and training['natural_products'] == report['natural_products'] == len(records) == 45 * len(seeds)
            and counts == dict.fromkeys(seeds, 45)
            and {(r['seed'], r['deck_id']) for r in records} == expected_pairs
            and all(r['policy'] == training['policy'] and r['race_seeds'] == list(timing.SEEDS)
                    and r['gates'] == PLAN['gates'] and len(r['raw_seconds']) == 36
                    and statistics.fmean(r['raw_seconds']) == r['mean_raw_seconds'] for r in records)
            and training['race_observations'] == report['race_observations'] == len(records) * 36,
            'coach-v2 fit source lacks its full design and all timing labels')
    return report_sha


def predict_v2(expected_sha):
    from practice_room.advisor import jc_deck_policy, jc_deck_trial

    require(file_sha(V2_MODEL) == expected_sha and expected_sha != PINNED[
        'models/island-jc-deck-selector-v1.json'], 'wrong v2 release SHA')
    model = jc_deck_policy.load_selector(V2_MODEL)
    training = model['training']
    training_report_sha256 = verify_training(training)
    prediction = jc_deck_policy.recommend(None, model, locked=[LOCK], selected=[],
                                          character=V2_PROTOCOL['character'])
    deck = tuple((row['card_id'], row['level']) for row in prediction['deck'])
    require(prediction['status'] == 'ready' and prediction['model_sha256'] == expected_sha
            and prediction['locked'] == [LOCK] and deck in jc_deck_trial.candidates()
            and len(prediction['steps']) == 5
            and all(step['candidates'] and step['selected'] ==
                    {k: step['candidates'][0][k] for k in LOCK} for step in prediction['steps'])
            and prediction['deck_identity_sha256'] == jc_deck_policy.checksum(prediction['deck'])
            and ('frozen_default_deck_sha256' not in model or
                 model['frozen_default_deck_sha256'] == prediction['deck_identity_sha256']),
            'default selector deck, lock, or sequential predictions mismatch')
    return dict(model_sha256=expected_sha, training=training, prediction=prediction,
                training_report_sha256=training_report_sha256)


def freeze_v2(protocol, baseline, expected_sha):
    from practice_room.advisor import jc_coach, jc_coach_runner, jc_shop
    from train_jc_deck_trial import check_neutral_shop

    require(all('pool' in inspect.signature(fn).parameters for fn in
                (jc_coach_runner.resume_episode, jc_coach_runner.deployed_advice)),
            'the deployed pool runner is not ready')
    before = inference_contract()
    model = jc_coach.load_coach_model(prior.COACH, prior.SHOP)
    jc_shop.load_shop_model(prior.SHOP)
    selected = predict_v2(expected_sha)
    freeze = dict(protocol_sha256=protocol, baseline=baseline, source=inference_contract(),
                  evaluator_sha256=file_sha(Path(__file__)), coach_profile=model['profile'],
                  coach_saved_contract=model['contract'], coach_current_contract=jc_coach.contract(prior.SHOP),
                  neutral_functions_sha256=check_neutral_shop(), **selected)
    require(before == freeze['source'] and file_sha(V2_MODEL) == expected_sha,
            'inference source changed during freeze')
    key = digest(freeze)
    path = WORK / f'coach-v2-{key}.json'
    if not path.exists():
        prior.save(path, dict(key=key, freeze=freeze, frozen_utc=now()))
    saved = json.loads(path.read_bytes())
    require(saved['key'] == key and saved['freeze'] == freeze, 'coach-v2 freeze mismatch')
    return key, saved


def keep_sources(freeze):
    verify_pins()
    require(inference_contract() == freeze['source']
            and file_sha(V2_MODEL) == freeze['model_sha256']
            and file_sha(V2_TRAINING) == freeze['training_report_sha256']
            and file_sha(Path(__file__)) == freeze['evaluator_sha256'],
            'frozen evaluation, inference, or v2 model bytes changed')


def load_snapshot(folder, filename, seed, deck):
    from practice_room.content.user_island import user_island_content
    from practice_room.core.restore import restore_practice
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

    material = json.loads((folder / filename).read_bytes())
    game = restore_practice(material, game_id=f'planning-{seed}', content=user_island_content(deck),
                            expected_episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require(game.seed == seed and deck_rows(game) == deck, 'snapshot seed or ordered deck drift')
    return game


def normalized_opening(game):
    fields = game.serialize_state()
    episode_id = game._effect_event_history['episode_id'].encode('ascii')
    hashes = {k: sha256(canonical_value_bytes(v).replace(episode_id, b'0' * len(episode_id))).hexdigest()
              for k, v in fields.items()}
    evidence = opening(game)['visible']
    evidence['pending_titles'] = [entry['title'] if isinstance(entry, dict) and 'title' in entry
                                  else type(entry).__name__ for entry in game.pending_events]
    return dict(seed=game.seed, fields=hashes, rng_sha256=digest(game.rng.getstate()), visible=evidence,
                card_initial_stats=[list(card['initial']) for card in game.cards],
                card_initial_bonds=[card['bond'] for card in game.cards],
                behavior=game._config().episode_behavior)


def action_value(kind, choice):
    return prior.normalized(kind, choice)


def verify_portfolios(choice, mode):
    candidates = choice['candidates']
    require(choice['status'] == 'ready' and choice['sample_count'] == 36
            and choice['gate_schedule_sha256'] == timing.GATE_SHA and candidates
            and all(r['sample_count'] == len(r['raw_seconds']) == 36
                    and statistics.fmean(r['raw_seconds']) == r['mean_raw_seconds']
                    and all(math.isfinite(v) and v > 0 for v in r['raw_seconds'])
                    for r in candidates)
            and candidates == sorted(candidates, key=lambda r: (r['mean_raw_seconds'], -r['known_total'],
                                                                -r['points_after'], r['label']))
            and choice['selected'] == candidates[0]['label']
            and choice['mean_raw_seconds'] == candidates[0]['mean_raw_seconds']
            and action_value('shop_final', choice) == action_value('shop_final', candidates[0])
            and any('rating_budget' in r['aliases'] for r in candidates)
            and any('wait' in r['aliases'] for r in candidates),
            f'{mode}: invalid measured 36-race shop candidates')
    return candidates[0]


def record_shop(game, seed, folder, choice, mode):
    verify_portfolios(choice, mode)
    return dict(snapshot_sha256=prior.planning.save_snapshot(folder / 'final-shop.json', game,
                                                            f'planning-{seed}'),
                mode=mode, recommendation=choice, points_before=game.skill_pt)


def confirm_buy(game, before_skills, before_points, action):
    require(game.skills[len(before_skills):] == [name for name, _ in action]
            and game.skills[:len(before_skills)] == before_skills
            and game.skill_pt == before_points - sum(cost for _, cost in action),
            'executed purchases or point balance differ from plan')


def play_shared(game, seed, folder):
    from practice_room.advisor import jc_deck_trial, jc_shop

    # The old trial.grow admits historical seeds only; its gameplay is reproduced here
    # using the same functions and settlement order on the fresh cohort.
    jc_deck_trial.require_trial_domain(game)
    counts = Counter()
    final = None
    while not game.done:
        game._require_no_race_pending()
        if game.pending_events:
            current = game._classified_pending()
            if current['automatic']:
                game.resolve_automatic_event()
                counts['automatic_event'] += 1
            else:
                game.choose_event(0, selected_by='first')
                counts['event' if len(current['choices']) > 1 else 'single_event'] += 1
        elif (conflict := runner._conflict(game)) is not None:
            game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
            counts['conflict'] += 1
        elif game.planning:
            game.recommend()
            counts['facility'] += 1
        elif game.final_shop:
            choice = jc_shop.neutral_shop_advice(game)
            final = record_shop(game, seed, folder, choice, 'neutral')
            before_skills = list(game.skills)
            for row in choice['steps']:
                game.buy_skill(row['name'])
            game.finish_episode()
            confirm_buy(game, before_skills, final['points_before'], action_value('shop_final', choice))
            final['points_after'] = game.skill_pt
            counts['shop_final'] += 1
        else:
            runner.apply_action(game, jc_deck_trial.turn_choice(game))
            counts['turn'] += 1
    require(final is not None, 'shared episode ended without natural final shop')
    return dict(executed_counts=dict(counts), final_shop=final)


def shared_choice(game, kind):
    from practice_room.advisor import jc_deck_trial, jc_shop, planning_runner

    if kind == 'turn':
        return jc_deck_trial.turn_choice(game)
    if kind == 'event':
        return 0
    if kind == 'facility':
        return {'steps': planning_runner._baseline_plan(game), 'finish': True}
    if kind == 'shop_mid':
        return {'steps': []}
    return jc_shop.neutral_shop_advice(game)


def play_teach(game, seed, folder):
    from practice_room.advisor import jc_coach_runner as jr

    model, shop = prior.learned_models(PINNED['models/island-six-jc-coach-v1.json'],
                                       PINNED['models/island-six-jc-shop-v1.json'])
    episode = jr.resume_episode(game, pool=True)
    trace = []
    final = None
    while (stop := jr.next_stop(episode)).kind != 'done':
        kind = stop.kind
        shadow = jr.fork_episode(episode).game
        rng = shadow.rng.getstate()
        decision = jr.deployed_advice(shadow, kind, model, shop, pool=True)
        require(decision.get('model_domain') == 'fixed_six_extrapolation', 'missing actual mixed teach domain')
        choice = decision['choice']
        action = action_value(kind, choice)
        common = shared_choice(shadow, kind)
        common_action = action_value(kind, common)
        require(shadow.rng.getstate() == rng == game.rng.getstate(), 'decision consumed career RNG')
        row = dict(kind=kind, turn=stop.turn, serial=stop.serial, shared_rule=common_action,
                   executed=action, different=common_action != action, model_evaluated=True)
        if kind in ('turn', 'event', 'facility'):
            best, ranked = decision['best'], decision['ranked']
            require(ranked and ranked[0] == best, 'deployed choice is not the first-ranked candidate')
            model_choice = best if kind == 'facility' else best['id']
            require(action_value(kind, model_choice) == action, 'ranked model choice and execution disagree')
            row.update(candidate_count=len(ranked), selected_id=best['id'],
                       prior=best['prior'], learned_residual=best['learned_residual'], score=best['score'])
            if kind == 'event':
                row['event_title'] = game._classified_pending()['title']
        else:
            before_skills, points = list(game.skills), game.skill_pt
            row.update(mode=decision['mode'], points_before=points)
            if kind == 'shop_final':
                require(decision['mode'] == 'official', 'teach final shop is not the deployed physical reranker')
                final = record_shop(game, seed, folder, choice, 'official')
                verify_portfolios(common, 'same-state neutral')
                final['same_state_neutral'] = common
                final['same_state_neutral_minus_teach_seconds'] = (
                    common['mean_raw_seconds'] - choice['mean_raw_seconds'])
                row['candidate_count'] = len(choice['candidates'])
            else:
                row['model_evaluated'] = decision['mode'] == 'early_candidate'
                row['candidate_count'] = int(row['model_evaluated'])
        if kind == 'facility':
            plan_prefix = len(game.plan)
        jr.apply_choice(episode, stop, choice)
        require(episode.pending is None and episode.serial == stop.serial + 1, 'deployed action was not committed')
        if kind == 'facility':
            require(not game.planning and action_value(kind, dict(steps=game.plan[plan_prefix:], finish=True))
                    == action, 'executed facility suffix mismatch')
        if kind.startswith('shop'):
            confirm_buy(game, before_skills, points, action)
            row['points_after'] = game.skill_pt
            row['purchases'] = len(action)
            if kind == 'shop_final':
                final['points_after'] = game.skill_pt
        trace.append(row)
    require(final is not None, 'teach episode ended without natural final shop')
    return dict(trace=trace, executed_counts=dict(Counter(r['kind'] for r in trace)),
                final_shop=final, handled_mid_turns=sorted(episode.handled_mid))


def validate_final_receipt(record):
    clock = record['timing']
    if record['arm'] == 'baseline':
        require(record['audit']['final_shop'] is not None, 'missing baseline shop receipt')
        return
    final = record['audit']['final_shop']
    selected = verify_portfolios(final['recommendation'], final['mode'])
    require(selected['native_input_sha256'] == clock['export']['native_input_sha256']
            and selected['raw_seconds'] == [row['raw_seconds'] for row in clock['samples']]
            and selected['mean_raw_seconds'] == clock['mean_raw_seconds']
            and selected['points_after'] == final['points_after'] == record['skill_points'],
            'fresh terminal 36-race rerun did not match the bought finalist')


def execute_v2(seed, arm, key, freeze):
    keep_sources(freeze)
    folder = record_folder(key, arm, seed)
    folder.mkdir(parents=True, exist_ok=True)
    deck = freeze['prediction']['deck']
    game = new_opening(seed, deck)
    start = opening(game)
    require(start['deck'] == deck, 'new game deck differs from actual selector prediction')
    prior.planning.save_snapshot(folder / 'opening.json', game, f'planning-{seed}')
    started = time.monotonic()
    play = play_teach if arm == 'teach' else play_shared
    audit = play(game, seed, folder)
    record = episode_result(game, seed, arm, folder, start, audit)
    record['elapsed_seconds'] = time.monotonic() - started
    validate_final_receipt(record)
    keep_sources(freeze)
    write_record(folder, key, record)
    return record['worker_pid']


def v2_jobs(key, freeze):
    jobs = []
    for arm in ('teach', 'shared'):
        for seed in SEEDS:
            folder = record_folder(key, arm, seed)
            if (folder / 'receipt.json').exists():
                validate_final_receipt(read_record(folder, key, arm, seed))
            else:
                jobs.append(((arm, seed), execute_v2, (seed, arm, key, freeze)))
    return jobs


def scenario(record):
    clock = record['timing']
    return dict(preset=clock['preset'], engine={k: clock['engine'][k] for k in
                ('native_sha256', 'database_sha256', 'data_sha256', 'community_patch_sha256',
                 'finish_time_coef', 'raw_clock', 'scaled_clock')})


def verify_product(seed, arm, key, require_deck):
    folder = record_folder(key, arm, seed)
    record = read_record(folder, key, arm, seed)
    validate_final_receipt(record)
    require(file_sha(folder / 'final-shop.json') == record['audit']['final_shop']['snapshot_sha256'],
            'final shopping state SHA mismatch')
    game = load_snapshot(folder, 'terminal.json', seed, require_deck)
    clock = record['timing']
    require(timing.is_finished_product(game) and full_state_digest(game) == record['terminal_state_sha256']
            and timing._request(timing._export(game), clock['skill_coverage']) == clock['export']['native_input']
            and sha256(timing._json(clock['export']['native_input'])).hexdigest() ==
            clock['export']['native_input_sha256'] and list(game.skills) == clock['export']['learned_skills'],
            'actual restored finished product or timing request mismatch')
    opening_game = load_snapshot(folder, 'opening.json', seed, require_deck)
    require(full_state_digest(opening_game) == record['opening']['full_state_sha256']
            and record['opening']['deck'] == require_deck, 'opening does not match actual captured state')
    record['opening'].update(snapshot_sha256=file_sha(folder / 'opening.json'),
                             episode_id=opening_game._effect_event_history['episode_id'])
    return record, normalized_opening(opening_game)


def opening_attribution(seed, items, deck):
    original, teach, shared = (items[arm] for arm in ARMS)
    require(original == normalized_opening(new_opening(seed)), 'default deck opening failed independent recreation')
    require(teach == shared == normalized_opening(new_opening(seed, deck)),
            'coach-v2 same-deck opening differs before policy')
    require(original['behavior'] == teach['behavior'], 'behavior mismatch before treatment')
    changed = sorted(k for k in original['fields'] if original['fields'][k] != teach['fields'][k])
    return dict(opening_seed=seed, normalized_openings=items, teach_shared_start_equal=True,
                original_v2_changed_fields=changed, same_post_opening_rng=original['rng_sha256'] ==
                teach['rng_sha256'], source='Deck is supplied to Practice initialization before any policy. '
                'The engine initializes per-card stats, skill points, bonds, positions and event pools from that deck. '
                'Equal integer seed need not give identical initialization draws across different decks. '
                'Run IDs are normalized only for comparison. The distance between the primary arm means '
                'combines deck and policy; the same-deck contrast fixes that opening and deck.')


def summarize_comparison(sources, control):
    reference = [r[control]['timing']['mean_raw_seconds'] for r in sources]
    teach = [r['teach']['timing']['mean_raw_seconds'] for r in sources]
    differences = [a - b for a, b in zip(reference, teach, strict=True)]
    require(len(differences) == len(SEEDS), 'missing pre-registered complete pairs')
    mean = statistics.mean(differences)
    half = 2.13144954556 * statistics.stdev(differences) / math.sqrt(len(SEEDS))
    ci = [mean - half, mean + half]
    return dict(control=control, pairs=len(differences), control_mean_raw_seconds=statistics.mean(reference),
                teach_mean_raw_seconds=statistics.mean(teach), mean_seconds_saved=mean, paired_95ci=ci,
                teach_faster=sum(x > 0 for x in differences), ties=differences.count(0),
                control_faster=sum(x < 0 for x in differences), paired_differences=differences,
                direction='teach_faster' if ci[0] > 0 else 'control_faster' if ci[1] < 0 else 'inconclusive')


def decision_summary(sources):
    by_stop, groups = {}, {}
    for r in sources:
        trace = r['teach']['audit']['trace']
        require([row['serial'] for row in trace] == list(range(len(trace))),
                'missing committed teach stop in trace')
        require(all(kind in {DECISION_GROUPS[row['kind']] for row in trace if row['model_evaluated']}
                    for kind in ('turn', 'event', 'facility', 'shop')),
                'a finished teach product has incomplete four-class inference evidence')
        for row in trace:
            for bucket, kind in ((by_stop, row['kind']), (groups, DECISION_GROUPS[row['kind']])):
                counts = bucket.setdefault(kind, Counter())
                counts.update(dict(committed=1, model_evaluated=int(row['model_evaluated']),
                                   multiple_ranked_candidates=int(row['candidate_count'] > 1),
                                   differs_from_shared=int(row['different']), purchases=row.get('purchases', 0)))
    return dict(by_stop=by_stop, four_classes=groups,
                comparison='Apply the shared policy to the same teach-visited state, including neutral final reranking. '
                'Single-choice/automatic events and race-conflict settlement are outside model choices.')


def collect_report(key, sealed):
    freeze = sealed['freeze']
    baseline_key = freeze['baseline']['key']
    baseline_deck = [{'card_id': c, 'level': lv} for c, lv in DEFAULT_DECK]
    selected_deck = freeze['prediction']['deck']
    sources = []
    shared_scenario = None
    for seed in SEEDS:
        records, opens = {}, {}
        for arm in ARMS:
            record, start = verify_product(seed, arm, baseline_key if arm == 'baseline' else key,
                                           baseline_deck if arm == 'baseline' else selected_deck)
            if shared_scenario is None:
                shared_scenario = scenario(record)
            require(scenario(record) == shared_scenario, 'scenario, ordered gate table or opponent field differs')
            records[arm], opens[arm] = record, start
        times = {arm: records[arm]['timing']['mean_raw_seconds'] for arm in ARMS}
        sources.append(dict(seed=seed, **records, opening_attribution=opening_attribution(seed, opens, selected_deck),
                            baseline_minus_teach=times['baseline'] - times['teach'],
                            shared_minus_teach=times['shared'] - times['teach']))
    keep_sources(freeze)
    require(baseline_contract() == freeze['baseline']['contract']
            and prior.checked_timer() == freeze['baseline']['timer'], 'final baseline/scorer dependencies drifted')
    return dict(schema=V2_PROTOCOL['schema'], status='complete', protocol=V2_PROTOCOL, freeze=sealed,
                scenario=shared_scenario, actual_decks=dict(baseline=baseline_deck, teach=selected_deck,
                                                           shared=selected_deck),
                summary=dict(primary=summarize_comparison(sources, 'baseline'),
                             same_deck=summarize_comparison(sources, 'shared'),
                             teach_decisions=decision_summary(sources), natural_products=len(sources) * len(ARMS),
                             independent_terminal_native_races=len(sources) * len(ARMS) * 36),
                sources=sources, report_utc=now(),
                limitations=['Fixed offline race panel and one synthetic opponent field.',
                             'The same 36 seeds are used for candidate reranking and terminal scoring. '
                             'The fresh terminal native call checks execution and reproducibility within that panel.',
                             'Original coach/shop weights extrapolate to the new deck; model heads were not refit.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'baseline', 'run', 'verify'))
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    parser.add_argument('--model-sha256', help='SHA256 of the published coach-v2 selector')
    args = parser.parse_args()
    if args.stage in ('run', 'verify') and not args.model_sha256:
        parser.error('run and verify require --model-sha256')
    WORK.mkdir(exist_ok=True)
    with RoomOwner(WORK):
        verify_pins()
        require(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip() == HEAD,
                'nested repository HEAD changed')
        protocol = freeze_plan()
        if args.stage != 'baseline':
            v2_protocol = freeze_v2_protocol(protocol)
            if args.stage == 'register':
                print(f'{now()} pid={os.getpid()} preregistration_sha256={v2_protocol} checkpoint={WORK}',
                      flush=True)
                return
        timer = prior.checked_timer()
        base = freeze_baseline(protocol, timer)
        jobs = baseline_jobs(base['key'])
        print(f"{now()} pid={os.getpid()} stage={args.stage} workers={args.workers} "
              f"pending_baseline={len(jobs)} baseline_key={base['key']} checkpoint={WORK}", flush=True)
        if args.stage == 'verify':
            require(not jobs, 'missing final-source baseline receipts')
        elif args.stage == 'run':
            require(not REPORT.exists(), 'final report already exists; use verify')
        if args.stage != 'baseline':
            key, sealed = freeze_v2(v2_protocol, base, args.model_sha256.lower())
        run_arms(jobs, args.workers)
        require(baseline_contract() == base['contract'], 'baseline inputs changed during computation')
        print(f'{now()} baseline complete {len(SEEDS)}/{len(SEEDS)}', flush=True)
        if args.stage == 'baseline':
            return
        jobs = v2_jobs(key, sealed['freeze'])
        print(f'{now()} pending_v2={len(jobs)} v2_key={key}', flush=True)
        if args.stage == 'verify':
            require(not jobs, 'missing frozen coach-v2 receipts')
        else:
            run_arms(jobs, args.workers)
        report = collect_report(key, sealed)
        if args.stage == 'verify':
            published = json.loads(REPORT.read_bytes())
            require({k: v for k, v in report.items() if k != 'report_utc'} ==
                    {k: v for k, v in published.items() if k != 'report_utc'}, 'saved report does not match receipts')
        else:
            require(not REPORT.exists(), 'final report target appeared during evaluation')
            prior.save(REPORT, report)
        print(json.dumps(dict(report_sha256=file_sha(REPORT), summary=report['summary']), ensure_ascii=True),
              flush=True)


if __name__ == '__main__':
    main()
