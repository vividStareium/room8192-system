"""Fit the Japan Cup deck selector from fresh episodes driven by the deployed coach."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest, sha256
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import jc_deck_fit
from engine import Practice
from practice_room.advisor import jc_coach, jc_coach_runner as jr
from practice_room.advisor import jc_deck_policy as net, jc_deck_trial as trial, jc_shop
from practice_room.content.user_island import USER_PRESET
from practice_room.japan_cup import timing
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR
from train_jc_deck_trial import deck_id


ROOT = net.ROOT
MODEL = ROOT / 'models/island-jc-deck-selector-coach-v2.json'
REPORT = ROOT / 'models/island-jc-deck-selector-coach-training.json'
WORK = Path(tempfile.gettempdir()) / 'uma-jc-mix-selector-fit-105200-v1'
HEAD = '2fd45eb654c07a17dded0ca97d5216b0c826d04a'
SCHEMA = 'jc-mixed-selector-fit/v1'
POLICY = 'deployed_japan_cup_coach'
DOMAIN = 'fixed_six_extrapolation'
FIT_SEEDS = (105200, 105201)
EVAL_SEEDS = tuple(range(104200, 104216))
DESIGN_SHA = 'dba249ad47bba0046ee6771a8139fe996e44c8708a972e5c2e62996a0ca3ab53'
POOL_SHA = '7e78f0259b546333e2ba91db07e17397ab6e4e206e26e93546bfc9fff018dfe9'
PINNED = {
    'models/island-jc-deck-selector-v1.json': '9a0157c3a524ae6dfcb5ea5fed21e1597af0980bce9976e9f2305b1394dc16b6',
    'models/island-six-jc-coach-v1.json': '8fd00360bb7d774815523a313b5302db096e03dc64286c615c35eecc6532de2d',
    'models/island-six-jc-shop-v1.json': 'e9451a6cb8395d65b8633cf0f1b6e70574d037a20050cb494e8d08d49ef771a9',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
}
INFERENCE_FILES = (
    'practice_room/advisor/jc_coach_runner.py',
    'practice_room/advisor/jc_coach.py',
    'practice_room/advisor/jc_mixed_coach.py',
    'practice_room/advisor/jc_shop.py',
    'practice_room/advisor/jc_deck_policy.py',
    'practice_room/advisor/runner.py',
    'practice_room/advisor/event_runner.py',
    'practice_room/advisor/planning_runner.py',
    'practice_room/advisor/features.py',
    'practice_room/advisor/event_features.py',
    'practice_room/advisor/policy.py',
    'practice_room/advisor/event_policy.py',
    'practice_room/advisor/facility_planner.py',
    'practice_room/advisor/skill_budget.py',
    'practice_room/japan_cup/timing.py',
    'practice_room/japan_cup/skills.py',
    'practice_room/japan_cup/native/data_manifest.json',
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode()


def freeze(path, value):
    """Permit a byte-identical retry and reject an incompatible existing checkpoint."""
    encoded = json_bytes(value)
    if path.exists():
        need(path.read_bytes() == encoded, f'existing artifact differs: {path}')
    else:
        temp = path.with_name(path.name + '.tmp')
        with temp.open('wb') as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temp.rename(path)  # Windows rename refuses an existing destination.
    return sha256(encoded).hexdigest()


def fixed_design(pool):
    # Extract the sole pre-registered design field. Never decode the historical results JSON.
    with trial.REPORT.open('rb') as stream:
        prefix = stream.read(16_384)
    match = re.search(rb'"fit_decks":(\[[^\]]*\])', prefix)
    need(match is not None, 'historical fit deck identities unavailable')
    ids = json.loads(match[1])
    legal = {deck_id(deck): deck for deck in trial.candidates()}
    need(len(ids) == len(set(ids)) == 45 and net.checksum(ids) == DESIGN_SHA
         and set(ids) <= legal.keys(), 'pre-registered 45-deck design changed')
    decks = {identity: legal[identity] for identity in ids}
    cards = Counter(f'{cid}@{level}' for deck in decks.values() for cid, level in deck)
    need(set(cards) == {f'{cid}@{level}' for cid, level in net.TeamFeatures(pool).keys},
         'the fixed design must cover every available card and level')
    return decks, dict(cards)


def binding():
    need({name: file_sha(ROOT / name) for name in PINNED} == PINNED,
         'protected selector, deployed weights or timing source changed')
    need(timing.SEEDS == tuple(range(240001, 240037)) and timing.GATE_SHA == jc_coach.GATES
         and not set(FIT_SEEDS) & set(EVAL_SEEDS), 'seed or gate schedule changed')
    return dict(
        coach_sha256=PINNED[jc_coach.COACH_PATH.relative_to(ROOT).as_posix()],
        shop_sha256=PINNED[jc_shop.MODEL_PATH.relative_to(ROOT).as_posix()],
        inference_sha256={name: file_sha(ROOT / name) for name in INFERENCE_FILES},
    )


def episode_inputs():
    """Bind the rules and deployed content actually used when replaying an opening."""
    sources = [path for path in ROOT.glob('*.py')
               if not path.name.startswith(('test', 'newtest', 'evaluate_', 'train_', 'serve'))]
    sources.extend(path for path in (ROOT / 'practice_room').rglob('*')
                   if path.is_file() and path.suffix in ('.py', '.json'))
    for name in ('content', 'content-unified', 'content-island-rules', 'content-card-effects'):
        sources.extend((ROOT / name).rglob('*.json'))
    digest = net.checksum({path.relative_to(ROOT).as_posix(): file_sha(path) for path in sources})
    native, data, patch_sha = timing._assets()
    need(timing._file_hash(native) == jc_coach.NATIVE and patch_sha == jc_coach.PATCH,
         'official clock executable or patch changed')
    return dict(episode_sources_sha256=digest, native_sha256=jc_coach.NATIVE,
                native_data_sha256={Path(path[0]).name: timing._file_hash(path) for path in data},
                community_patch_sha256=patch_sha)


def make_plan():
    current = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    need(current == HEAD, f'expected Git HEAD {HEAD}, found {current}')
    pool = net.make_pool()
    need(net.checksum(pool) == POOL_SHA, 'the fixed card feature pool changed')
    decks, coverage = fixed_design(pool)
    bind = binding()
    return dict(schema=SCHEMA, lease='JC-MIX-SELECTOR-FIT', git_head=HEAD, policy=POLICY,
                **bind, **episode_inputs(), gate_schedule_sha256=timing.GATE_SHA,
                protected_sha256=PINNED, trainer_sha256=file_sha(Path(__file__)),
                source_seeds=list(FIT_SEEDS), evaluation_opening_seeds=list(EVAL_SEEDS),
                race_seeds=list(timing.SEEDS), race_observations_per_product=len(timing.SEEDS),
                design='45 original protocol.fit_decks identities; no historical labels',
                fit_decks=list(decks), fit_deck_ids_sha256=DESIGN_SHA, card_evidence=coverage,
                card_pool_sha256=POOL_SHA, planned_products=len(decks) * len(FIT_SEEDS)), decks, pool


def rows_for(deck):
    return [dict(card_id=cid, level=level) for cid, level in deck]


def collect(seed, deck, coach, shop):
    need(type(seed) is int and seed in FIT_SEEDS, 'opening seed outside the fit partition')
    game = Practice(seed=seed, content=trial._bundle(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    need(game.turn == 1 and jr.require_pool_coach(game) == deck, 'fresh Practice or deck differs')
    episode = jr.resume_episode(game, pool=True)
    advice_log = []
    final_plan = None

    def choose(observation, kind):
        nonlocal final_plan
        advice = jr.deployed_advice(observation, kind, coach, shop, pool=True)
        need(advice['kind'] == kind and advice['model_domain'] == DOMAIN,
             'deployed pool inference did not handle this stop')
        advice_log.append(dict(kind=kind, turn=observation.turn,
                               model_domain=advice['model_domain'], mode=advice.get('mode')))
        if kind == 'shop_final':
            need(advice['mode'] == 'official' and final_plan is None, 'expected one official final shop')
            final_plan = advice['choice']
        return advice['choice']

    trace = []
    jr.advance(episode, choose=choose, trace=trace)
    receipt = jr.reward(episode)  # Calls timing.evaluate_finished on the actual settled product.
    actual = jr.require_pool_coach(game)
    need(actual == deck and episode.handled_mid == set(jr.MID_SHOP_TURNS),
         'ordered deck or midshop coverage changed during the episode')
    need(len(trace) == len(advice_log), 'a deployed choice was not executed')
    for executed, inference in zip(trace, advice_log, strict=True):
        need((executed['kind'], executed['turn']) == (inference['kind'], inference['turn']),
             'deployed decision and execution trail differ')
    samples = receipt['samples']
    raw = [sample['raw_seconds'] for sample in samples]
    best = final_plan['candidates'][0]
    best_input = best['native_input_sha256']
    need(final_plan['sample_count'] == best['sample_count'] == len(timing.SEEDS)
         and final_plan['selected'] == best['label'] and final_plan['steps'] == best['steps']
         and [row['name'] for row in best['steps']] == trace[-1]['executed']['purchased']
         and final_plan['gate_schedule_sha256'] == receipt['preset']['gate_schedule_sha256'] == timing.GATE_SHA
         and best_input == receipt['export']['native_input_sha256']
         and best['raw_seconds'] == raw, 'purchased official candidate and finished product disagree')
    return dict(seed=seed, opening_group=seed, deck_id=deck_id(deck), deck=rows_for(actual),
                policy=POLICY, native_sha256=receipt['engine']['native_sha256'],
                native_input_sha256=best_input, race_seeds=[sample['seed'] for sample in samples],
                gates=[sample['gate_number'] for sample in samples], raw_seconds=raw,
                mean_raw_seconds=receipt['mean_raw_seconds'], decision_trace=advice_log,
                shop_execution=[dict(turn=item['turn'], kind=item['kind'], **item['executed'])
                                for item in trace if item['kind'].startswith('shop_')],
                official_shop=dict(selected=best['label'], candidates=len(final_plan['candidates']),
                                   sample_count=best['sample_count'], paired_raw_sha256=net.checksum(raw)))


def label(row, seed, deck, midshop_mode):
    need((row['seed'], row['opening_group'], row['deck_id'], row['deck'], row['policy']) ==
         (seed, seed, deck_id(deck), rows_for(deck), POLICY) and seed in FIT_SEEDS,
         'label opening, ordered deck or policy mismatch')
    seconds = row['raw_seconds']
    need(row['race_seeds'] == list(timing.SEEDS) and net.checksum(row['gates']) == timing.GATE_SHA
         and row['native_sha256'] == jc_coach.NATIVE and len(seconds) == len(timing.SEEDS)
         and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in seconds),
         'label lacks the official raw clock, gates or 36 samples')
    mean = statistics.fmean(seconds)
    need(mean == row['mean_raw_seconds'], 'label mean differs from its personal crossing times')
    decisions = row['decision_trace']
    need({decision['kind'] for decision in decisions} == jr.KINDS
         and all(decision['model_domain'] == DOMAIN for decision in decisions),
         'label is missing a deployed inference category')
    shops = [decision for decision in decisions if decision['kind'].startswith('shop_')]
    need([item['turn'] for item in shops[:-1]] == list(jr.MID_SHOP_TURNS)
         and [item['kind'] for item in shops] == ['shop_mid', 'shop_mid', 'shop_final']
         and [item['mode'] for item in shops] == [midshop_mode, midshop_mode, 'official']
         and shops[-1] == decisions[-1], 'label lacks the two midshops or official final shop')
    need([(item['kind'], item['turn']) for item in row['shop_execution']] ==
         [(item['kind'], item['turn']) for item in shops], 'label lacks executed shop receipts')
    official = row['official_shop']
    need(official['sample_count'] == len(timing.SEEDS)
         and 1 <= official['candidates'] <= jc_shop.MAX_TIMED_PLANS
         and official['paired_raw_sha256'] == net.checksum(seconds)
         and re.fullmatch(r'[0-9a-f]{64}', row['native_input_sha256']) is not None,
         'official shopping and finished race signatures disagree')
    return tuple(sorted(deck)), seed, -mean


def init_worker(expected, expected_inputs):
    global COACH, SHOP
    need(binding() == expected and episode_inputs() == expected_inputs,
         'worker inference packages or exercise inputs changed')
    COACH = jc_coach.load_coach_model()
    SHOP = jc_shop.load_shop_model()
    need(binding() == expected, 'deployed inference changed during model load')


def worker(seed, deck):
    start = time.perf_counter()
    return collect(seed, deck, COACH, SHOP), os.getpid(), time.perf_counter() - start


def collect_all(plan, plan_sha, decks, jobs, midshop_mode):
    items = [(index, seed, deck) for index, deck in enumerate(decks.values())
             for seed in FIT_SEEDS]
    paths = {(index, seed): WORK / f'{index:02}-{seed}.json' for index, seed, _ in items}
    records = {}
    pending = []
    for index, seed, deck in items:
        key = index, seed
        path = paths[key]
        if path.exists():
            checkpoint = json.loads(path.read_bytes())
            need(checkpoint['plan_sha256'] == plan_sha, 'checkpoint belongs to a different plan')
            row = checkpoint['record']
            label(row, seed, deck, midshop_mode)
            records[key] = row
        else:
            pending.append((index, seed, deck))
    print(f'checkpoint {len(records)}/{len(items)} complete; {len(pending)} to run', flush=True)
    failed = []
    if pending:
        bind = {key: plan[key] for key in ('coach_sha256', 'shop_sha256', 'inference_sha256')}
        inputs = {key: plan[key] for key in ('episode_sources_sha256', 'native_sha256',
                                           'native_data_sha256', 'community_patch_sha256')}
        with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker,
                                 initargs=(bind, inputs)) as executor:
            futures = {executor.submit(worker, seed, deck): (index, seed, deck)
                       for index, seed, deck in pending}
            for future in as_completed(futures):
                index, seed, deck = futures[future]
                try:
                    row, pid, elapsed = future.result()
                    label(row, seed, deck, midshop_mode)
                except Exception as exc:
                    failed.append((index, seed))
                    print(f'failed deck={index:02} seed={seed}: {type(exc).__name__}: {exc}',
                          file=sys.stderr, flush=True)
                    continue
                key = index, seed
                freeze(paths[key], dict(plan_sha256=plan_sha, record=row))
                records[key] = row
                print(f'checkpoint {len(records)}/{len(items)} deck={index:02} seed={seed} '
                      f'pid={pid} seconds={elapsed:.2f}', flush=True)
    need(not failed, f'{len(failed)} required openings failed; rerun to retry missing checkpoints')
    return [records[index, seed] for index, seed, _ in items]


def publish(plan, plan_sha, records, decks, pool, midshop_mode):
    need(len(records) == plan['planned_products'], 'cannot fit an incomplete design')
    expected = ((seed, deck) for deck in decks.values() for seed in FIT_SEEDS)
    rows = [label(row, seed, deck, midshop_mode)
            for row, (seed, deck) in zip(records, expected, strict=True)]
    space = net.TeamFeatures(pool)
    model = jc_deck_fit.fit(rows, space)
    training = dict(
        policy=POLICY, coach_sha256=plan['coach_sha256'], shop_sha256=plan['shop_sha256'],
        inference_sha256=plan['inference_sha256'], source=REPORT.name, plan_sha256=plan_sha,
        source_seeds=plan['source_seeds'], evaluation_opening_seeds=plan['evaluation_opening_seeds'],
        decks=len(decks), natural_products=len(rows), race_observations=len(rows) * len(timing.SEEDS),
        augmented_rows=len(rows) * 31, ridge=jc_deck_fit.RIDGE,
        target=jc_coach.TARGET, native_sha256=plan['native_sha256'],
        gate_schedule_sha256=plan['gate_schedule_sha256'], card_pool_sha256=POOL_SHA,
        shop='official', inference_domain=DOMAIN)
    counts = Counter(item['kind'] for row in records for item in row['decision_trace'])
    report = dict(schema=SCHEMA, status='complete', protocol=plan, plan_sha256=plan_sha,
                  natural_products=len(rows), race_observations=training['race_observations'],
                  executed_decisions=dict(counts), records=records)
    model.update(card_evidence=plan['card_evidence'], training=training)
    decision = net.recommend(pool, model)
    model['frozen_default_deck_sha256'] = decision['deck_identity_sha256']
    training['source_sha256'] = freeze(REPORT, report)
    model_sha = freeze(MODEL, model)
    loaded = net.load_selector(MODEL)
    need(loaded['_file_sha256'] == model_sha and
         net.recommend(pool, loaded)['deck_identity_sha256'] == model['frozen_default_deck_sha256'],
         'frozen selector inference verification failed')
    return dict(model_sha256=model_sha, report_sha256=training['source_sha256'],
                deck_sha256=model['frozen_default_deck_sha256'], products=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=range(1, 9), default=3)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    WORK.mkdir(exist_ok=True)
    with (WORK / 'owner.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        plan, decks, pool = make_plan()
        plan_sha = freeze(WORK / 'plan.json', plan)
        print(f'pid={os.getpid()} jobs={args.jobs} plan_sha256={plan_sha} '
              f'trainer_sha256={plan["trainer_sha256"]}', flush=True)
        if args.plan_only:
            return
        coach = jc_coach.load_coach_model()
        records = collect_all(plan, plan_sha, decks, args.jobs, coach['profile']['midshop_mode'])
        need(make_plan()[0] == plan, 'bound inputs changed during training')
        result = publish(plan, plan_sha, records, decks, pool, coach['profile']['midshop_mode'])
        print(json.dumps(dict(**result, elapsed_seconds=round(time.perf_counter() - started, 2))), flush=True)


if __name__ == '__main__':
    main()
