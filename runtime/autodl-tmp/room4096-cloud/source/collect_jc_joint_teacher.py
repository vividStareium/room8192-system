"""Collect paired, in-memory Japan Cup imitation trajectories for JC-WARM-DATA."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile, gettempdir
from time import perf_counter

from engine import Practice
from practice_room.advisor import jc_coach_runner as jr
from practice_room.advisor import jc_expanded_pool as pool
from practice_room.advisor import jc_joint_actions as actions
from practice_room.advisor import planning_runner, skill_budget
from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET, user_island_content
from practice_room.japan_cup import timing
from practice_room.journal.codec import canonical_value_bytes
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get('TEMP') or gettempdir()) / 'uma-jc-joint-v2' / 'teacher'
SCHEMA = 'jc-warm-teacher/v1'
HEAD = 'e32d927ff355575a61e9646f92ba89c06d9743c6'
SEEDS = tuple(range(108100, 108116))
ARMS = ('original', 'replacement')
LOCKED = actions.LOCKED_CARD
PROTECTED = {
    'models/island-jc-joint-v1.json': '9948727bd5d24c0fc535f8a264608550ef8f750d46ed61341a94106267424de2',
    'practice_room/advisor/jc_joint_actions.py': 'e4fcb70126f581ad1b87196550cdec8ad99b04e508f940dab4d8f1962a5f7828',
    'practice_room/advisor/jc_joint_model.py': '1552813c98f2ae9fca13c9240f66ae092ce51233474fcef8ac52f69f9e6ae5fb',
    'serve.py': '1bd21a1aeafcf4c97df868dafcbb42b6b847af0d97b548792a0240e6fc0b96ef',
    'practice_room/japan_cup/timing.py': '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239',
    'models/island-jc-joint-training.json': '99c387a523fd9a4f7f5506b88dd113b12062278c07ded75c0d981a3f24934279',
    'models/island-jc-joint-evaluation.json': '3581ef86a59761d24eeddcf2485c3d56f313c3b2a361c7a4e8db7363107e8ff4',
}
FROZEN_INPUTS = (
    'collect_jc_joint_teacher.py', 'engine.py',
    'practice_room/content/user_island.py', 'practice_room/content/user_island_cards.json',
    'practice_room/content/user_island_expanded_cards.json',
    'practice_room/advisor/jc_expanded_pool.py', 'practice_room/advisor/jc_deck_policy.py',
    'practice_room/advisor/jc_coach_runner.py', 'practice_room/advisor/jc_coach.py',
    'practice_room/advisor/planning_runner.py', 'practice_room/advisor/facility_planner.py',
    'practice_room/advisor/skill_budget.py', 'practice_room/advisor/jc_shop.py',
    'practice_room/advisor/event_runner.py', 'practice_room/advisor/runner.py',
    'models/island-six-v1.json', 'models/island-six-events-v2.json',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(',', ':')) + '\n').encode('utf-8')


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def seal(path, value):
    """Write a complete checkpoint once, without replacing an existing work product."""
    if path.exists():
        raise FileExistsError(path)
    data = json_bytes(value)
    if path.suffix == '.gz':
        data = gzip.compress(data, mtime=0)
    with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                            suffix='.pending', delete=False) as temp:
        pending = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.rename(pending, path)  # Windows rejects an existing destination.
        finally:
            pending.unlink(missing_ok=True)
    return sha256(data).hexdigest()


def pairs(rows):
    return tuple(tuple(row) for row in rows)


def deck_rows(deck):
    return [dict(card_id=card, level=level) for card, level in deck]


def state_sha(game):
    state = game.serialize_state(), game.runtime_config_snapshot(), game.rng.getstate()
    return sha256(canonical_value_bytes(state)).hexdigest()


def team_spaces(protocol):
    """Reconstruct runtime-style active/full feature spaces from the frozen snapshot."""
    rows = protocol['settings']
    settings = {(card, level): (enabled, archived) for card, level, enabled, archived in rows}
    registered = pool.registered_team_space()
    require(len(rows) == len(settings) and set(settings) == set(registered.cards)
            and all(type(flag) is bool for flags in settings.values() for flag in flags),
            'Frozen settings do not cover the registered expanded profiles')
    snapshot = pool.PoolSnapshot(protocol['pool_revision'], settings)
    active = pool.active_team_space(snapshot)
    require(tuple(sorted(snapshot.active())) == pairs(protocol['active_pairs']) == active.keys
            and set(DEFAULT_DECK) <= set(active.cards), 'Frozen active pairs do not match settings')
    return active, registered


def validate_deck(deck, active):
    require(len(deck) == 6 and LOCKED in deck and all(pair in active.cards for pair in deck),
            'Teacher deck needs six active profiles including Tucker Lv50')
    owners = {active.cards[pair][0] for pair in deck}
    require(len(owners) == 6 and actions.ACTOR not in owners
            and len({card for card, _ in deck}) == 6,
            'Teacher deck has a self-support, duplicate character, or repeat level')


def replacement_decks(active):
    """Cover all legal incoming profiles first, interleaving incoming card types."""
    by_type = {}
    for incoming in sorted(set(active.keys) - set(DEFAULT_DECK)):
        owner, kind, *_ = active.cards[incoming]
        possible = [
            (i, outgoing) for i, outgoing in enumerate(DEFAULT_DECK)
            if outgoing != LOCKED and owner not in {
                active.cards[card][0] for card in DEFAULT_DECK if card != outgoing}
        ]
        if possible:
            # Start with same-type alternatives when available, then other positions.
            slots = sorted(possible, key=lambda item: (active.cards[item[1]][1] != kind, item[0]))
            by_type.setdefault(kind, []).append((incoming, slots))
    incoming_order = [
        profiles[i] for i in range(max(map(len, by_type.values())))
        for _, profiles in sorted(by_type.items()) if i < len(profiles)
    ]
    decks = []
    for round_index in range(5):
        for incoming, slots in incoming_order:
            if round_index < len(slots):
                i, _ = slots[round_index]
                deck = (*DEFAULT_DECK[:i], incoming, *DEFAULT_DECK[i + 1:])
                validate_deck(deck, active)
                decks.append(deck)
    require(len(decks) >= len(SEEDS), 'Active pool cannot supply the planned distinct replacements')
    return decks[:len(SEEDS)]


def source_hashes():
    protected = {name: file_sha(ROOT / name) for name in PROTECTED}
    require(protected == PROTECTED, 'Protected v1 source, reports or model SHA mismatch')
    return {**protected, **{name: file_sha(ROOT / name) for name in FROZEN_INPUTS}}


def native_identity():
    executable, data, patch_sha = timing._assets()
    binary = timing._file_hash(executable)
    require(binary == jr.NATIVE_SHA256, 'Japan Cup simulator SHA mismatch')
    return dict(native_sha256=binary,
                native_data_sha256={Path(row[0]).name: timing._file_hash(row) for row in data},
                community_patch_sha256=patch_sha, gate_schedule_sha256=timing.GATE_SHA,
                timing_seeds=list(timing.SEEDS))


def freeze_protocol():
    snapshot = pool.PoolPreferences().read()
    require(snapshot.revision == 5 and len(snapshot.active()) == 19,
            'Expected the supplied revision 5 snapshot with 19 active profiles')
    protocol = dict(schema=SCHEMA, git_head=HEAD, pool_revision=snapshot.revision,
                    active_pairs=sorted(snapshot.active()), default_deck=DEFAULT_DECK,
                    settings=[(*pair, *flags) for pair, flags in sorted(snapshot.settings.items())],
                    feature_dimensions=actions.FEATURE_DIMS, files_sha256=source_hashes(),
                    timing=native_identity(), seeds=list(SEEDS))
    active, _ = team_spaces(protocol)
    protocol['replacements'] = dict(zip(map(str, SEEDS), replacement_decks(active), strict=True))
    return protocol


def verify_protocol(protocol):
    require(protocol['schema'] == SCHEMA and protocol['git_head'] == HEAD
            and protocol['pool_revision'] == 5 and len(protocol['active_pairs']) == 19
            and protocol['seeds'] == list(SEEDS) and pairs(protocol['default_deck']) == DEFAULT_DECK
            and protocol['feature_dimensions'] == actions.FEATURE_DIMS
            and protocol['files_sha256'] == source_hashes() and protocol['timing'] == native_identity(),
            'Frozen protocol inputs drifted')
    active, _ = team_spaces(protocol)
    require({str(s): d for s, d in zip(SEEDS, replacement_decks(active), strict=True)}
            == {s: pairs(d) for s, d in protocol['replacements'].items()},
            'Frozen replacement plan drifted')


def choice_key(kind, choice):
    """Compare executed semantics, preserving the order of facility and purchase steps."""
    if kind in ('turn', 'event'):
        require(type(choice) is int, f'{kind}: expected an integer action ID')
        return choice
    if kind == 'facility':
        require(choice['finish'] is True, 'Expected a complete facility suffix')
        return tuple((step['type'], step['branch']) for step in choice['steps'])
    require(kind in actions.SHOP_KINDS and choice['status'] in ('ready', 'wait'),
            'Expected an executable purchase or wait')
    return tuple((step['name'], step['cost']) for step in choice['steps'])


def selected_index(kind, options, target):
    expected = choice_key(kind, target)
    matches = [i for i, option in enumerate(options) if choice_key(kind, option['choice']) == expected]
    require(len(matches) == 1,
            f'{kind}: teacher choice {expected!r} matched {len(matches)} official options')
    index, = matches
    actual = options[index]['choice']
    # Suffix IDs omit level/cost and shop labels omit balances. Compare fields
    # present on the teacher as well, without requiring matching display metadata.
    if kind == 'facility':
        require(all(a.get(k) == step[k] for a, step in zip(actual['steps'], target['steps'], strict=True)
                    for k in ('level', 'cost') if k in step), 'Facility quote differs from the legacy suffix')
    if kind in actions.SHOP_KINDS:
        require(all(actual.get(k) == target[k] for k in ('points_before', 'points_after') if k in target),
                'Shop balance differs from the teacher quote')
    return index


def trace_row(kind, options, selected, **metadata):
    require(type(selected) is int and 0 <= selected < len(options)
            and len({str(o['id']) for o in options}) == len(options),
            f'{kind}: duplicate or invalid candidates')
    require(all(type(o['id']) in (str, int) and len(o['features']) == actions.FEATURE_DIMS[kind]
                and all(type(v) is float and math.isfinite(v) for v in [*o['features'], o['prior']])
                for o in options), f'{kind}: candidate width or numeric fields do not match runtime')
    return dict(kind=kind, options=options, selected=selected, **metadata)


def deck_trace(active, deck):
    """Record the official five choices after Tucker is locked."""
    prefix = (LOCKED,)
    trace = []
    for card in (card for card in deck if card != LOCKED):
        options = actions.card_options(active, prefix)
        matched = [i for i, option in enumerate(options) if option['choice'] == card]
        require(len(matched) == 1, f'Deck selection {card!r} is missing or ambiguous')
        trace.append(trace_row('deck', options, matched[0], turn=0, prefix=prefix))
        prefix += (card,)
    require(actions.final_slots(prefix) == deck, 'Runtime slot order differs from the teacher opening')
    return trace


@lru_cache(maxsize=16)
def content_for(deck):
    return user_island_content(deck_rows(deck))


def fresh_game(seed, deck, active):
    require(type(seed) is int and seed in SEEDS, 'Opening seed outside the teacher-only domain')
    validate_deck(deck, active)
    game = Practice(seed=seed, content=content_for(deck), preset_id=USER_PRESET,
                    episode_behavior=CURRENT_EPISODE_BEHAVIOR)
    require(game.turn == 1 and jr.require_pool_coach(game) == deck, 'Opening is outside timing domain')
    return game


def legacy_check(game, reference, trace):
    """Replay the old six-card baseline entry points on an independent opening fork."""
    legacy = []
    require(planning_runner.advance_to_shop(reference, facility='old', trace=legacy) == 'shop',
            'Old six-card baseline failed to reach the shop')
    advice = skill_budget.skill_advice(reference)
    expected = []
    for row in legacy:
        kind = row['kind']
        if kind == 'turn':
            expected.append((kind, row['turn'], row['action']))
        elif kind == 'multi':
            expected.append(('event', row['turn'], row['index']))
        elif kind == 'facility':
            expected.append((kind, row['turn'], choice_key(kind, dict(steps=row['steps'], finish=True))))
    expected.append(('shop_final', reference.turn, choice_key('shop_final', advice)))
    observed = [(r['kind'], r['turn'], choice_key(r['kind'], r['options'][r['selected']]['choice']))
                for r in trace if r['kind'] not in ('deck', 'shop_mid')]
    require(observed == expected, 'Official six-card trace diverged from the old baseline decisions')
    planning_runner.finish_shop(reference, 'new', advice=advice)
    terminal = state_sha(game)
    require(state_sha(reference) == terminal, 'Old six-card baseline terminal state or RNG differs')
    return dict(matched_decisions=len(expected), terminal_state_sha256=terminal)


def collect(seed, arm, protocol, active, full):
    start = perf_counter()
    require(arm in ARMS, 'Unknown teacher arm')
    deck = DEFAULT_DECK if arm == 'original' else pairs(protocol['replacements'][str(seed)])
    game = fresh_game(seed, deck, active)
    original = jr.runner.fork_game(game) if arm == 'original' else None
    trace = deck_trace(active, deck)
    opening = dict(state_sha256=state_sha(game), rng_sha256=digest(game.rng.getstate()),
                   aptitudes=dict(game.aptitudes), stats=list(game.display_stats),
                   hp=game.hp, skill_pt=game.skill_pt)
    episode = jr.resume_episode(game, pool=True)
    clock_before = timing._run_cached.cache_info()
    while (stop := jr.next_stop(episode)).kind != 'done':
        require(len(trace) < 500, f'{seed}/{arm}: decision stop limit exceeded')
        kind = stop.kind
        before = state_sha(game)
        options = actions.episode_options(game, kind, team_space=full)
        target = jr.baseline_choice(episode, stop)
        require(state_sha(game) == before and episode.pending == stop,
                f'{seed}/{arm}/{stop.turn}/{kind}: candidate generation changed the decision state')
        selected = selected_index(kind, options, target)
        row = trace_row(kind, options, selected, turn=stop.turn, serial=stop.serial)
        jr.apply_choice(episode, stop, options[selected]['choice'])
        trace.append(row)
    require(episode.handled_mid == set(jr.MID_SHOP_TURNS) and trace[-1]['kind'] == 'shop_final'
            and sum(r['kind'] == 'shop_final' for r in trace) == 1
            and timing._run_cached.cache_info() == clock_before
            and timing.is_finished_product(game) and jr.require_pool_coach(game) == deck,
            f'{seed}/{arm}: incomplete terminal product or unexpected in-episode clock call')
    reference = legacy_check(game, original, trace) if original is not None else None
    terminal = state_sha(game)
    timing._run_cached.cache_clear()
    clock = jr.reward(episode)
    samples = clock['samples']
    raw = [row['raw_seconds'] for row in samples]
    gates = [row['gate_number'] for row in samples]
    require(state_sha(game) == terminal and timing._run_cached.cache_info().misses == 1
            and clock['sample_count'] == len(samples) == 36
            and [row['seed'] for row in samples] == list(timing.SEEDS)
            and all(sorted(gates[i:i + 18]) == list(range(1, 19)) for i in (0, 18))
            and clock['preset']['gate_schedule_sha256'] == timing.GATE_SHA
            and all(row['player_id'] == actions.ACTOR and row['horse_number'] == gate
                    and row['player_index'] == gate - 1 for row, gate in zip(samples, gates, strict=True))
            and fmean(raw) == clock['mean_raw_seconds'], 'Finished clock panel or player binding differs')
    export = clock['export']
    return dict(schema=SCHEMA, protocol_sha256=digest(protocol), seed=seed, arm=arm,
                pool_revision=protocol['pool_revision'], active_pairs_sha256=digest(protocol['active_pairs']),
                deck=deck, trace=trace, opening=opening, terminal_state_sha256=terminal,
                legacy_reference=reference, raw_seconds=raw, mean_raw_seconds=fmean(raw),
                timing=dict(gates=gates, seeds=list(timing.SEEDS), gate_schedule_sha256=timing.GATE_SHA,
                            native_sha256=clock['engine']['native_sha256'],
                            native_input_sha256=export['native_input_sha256'], native_calls=1,
                            aptitude=export['aptitudes'], stats=export['display_stats']),
                pid=os.getpid(), seconds=perf_counter() - start, completed_utc=utc())


def checkpoint_path(directory, seed, arm):
    return directory / f'{seed}-{arm}.json.gz'


def load_record(path, protocol, seed, arm):
    row = read_json(path)
    expected = protocol['default_deck'] if arm == 'original' else protocol['replacements'][str(seed)]
    require(row['schema'] == SCHEMA and row['protocol_sha256'] == digest(protocol)
            and (row['seed'], row['arm'], row['pool_revision']) == (seed, arm, protocol['pool_revision'])
            and pairs(row['deck']) == pairs(expected) and row['timing']['native_calls'] == 1
            and row['timing']['native_sha256'] == protocol['timing']['native_sha256']
            and row['timing']['gate_schedule_sha256'] == protocol['timing']['gate_schedule_sha256']
            and row['timing']['seeds'] == protocol['timing']['timing_seeds']
            and len(row['raw_seconds']) == 36
            and all(math.isfinite(v) and v > 0 for v in row['raw_seconds'])
            and fmean(row['raw_seconds']) == row['mean_raw_seconds'], f'Invalid checkpoint: {path}')
    trace = row['trace']
    require(len(trace) > 5 and [r['kind'] for r in trace[:5]] == ['deck'] * 5
            and [r['serial'] for r in trace[5:]] == list(range(len(trace) - 5))
            and [r['turn'] for r in trace if r['kind'] == 'shop_mid'] == list(jr.MID_SHOP_TURNS)
            and sum(r['kind'] == 'shop_final' for r in trace) == 1
            and trace[-1]['kind'] == 'shop_final', f'Incomplete trace: {path}')
    for decision in trace:
        trace_row(decision['kind'], decision['options'], decision['selected'])
    if arm == 'original':
        require(row['legacy_reference']['terminal_state_sha256'] == row['terminal_state_sha256'],
                f'No old baseline match: {path}')
    return row


def preferred_deck(original, replacement):
    """Return the faster paired record. A tie provides no evidence for a substitution."""
    require(type(original['seed']) is int and original['seed'] == replacement['seed']
            and (original['arm'], replacement['arm']) == ARMS
            and original['protocol_sha256'] == replacement['protocol_sha256'],
            'Deck supervision requires a paired opening seed and protocol')
    if replacement['mean_raw_seconds'] < original['mean_raw_seconds']:
        return replacement
    return original


def load_pairs(directory=OUTPUT):
    """Yield (original, replacement) records in seed order from a complete sealed dataset."""
    directory = Path(directory)
    protocol = read_json(directory / 'protocol.json')
    manifest = read_json(directory / 'manifest.json')
    require(protocol['schema'] == SCHEMA and protocol['seeds'] == list(SEEDS)
            and manifest['schema'] == SCHEMA and manifest['protocol_sha256'] == digest(protocol)
            and len(manifest['checkpoints']) == 2 * len(SEEDS), 'Missing or mismatched dataset seal')
    for seed in SEEDS:
        records = []
        for arm in ARMS:
            path = checkpoint_path(directory, seed, arm)
            require(file_sha(path) == manifest['checkpoints'][path.name],
                    f'Checkpoint SHA mismatch: {path}')
            records.append(load_record(path, protocol, seed, arm))
        yield tuple(records)


def worker_init(protocol_path):
    global _worker_protocol, _worker_spaces
    _worker_protocol = read_json(protocol_path)
    verify_protocol(_worker_protocol)
    _worker_spaces = team_spaces(_worker_protocol)


def worker(directory, seed, arm):
    try:
        row = collect(seed, arm, _worker_protocol, *_worker_spaces)
    except Exception as exc:
        raise RuntimeError(f'{seed}/{arm} PID {os.getpid()}: {exc}') from exc
    path = checkpoint_path(directory, seed, arm)
    sha = seal(path, row)
    return dict(seed=seed, arm=arm, pid=row['pid'], seconds=round(row['seconds'], 3),
                decisions=len(row['trace']), mean_raw_seconds=row['mean_raw_seconds'],
                checkpoint=path.name, checkpoint_sha256=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(6, 7, 8), default=8)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUTPUT / 'protocol.json'
    if not protocol_path.exists():
        seal(protocol_path, freeze_protocol())
    protocol = read_json(protocol_path)
    verify_protocol(protocol)
    print(json.dumps(dict(started_utc=utc(), pid=os.getpid(), workers=args.workers,
                          protocol_sha256=digest(protocol), output=str(OUTPUT))), flush=True)
    jobs = []
    for seed in SEEDS:
        for arm in ARMS:
            path = checkpoint_path(OUTPUT, seed, arm)
            if path.exists():
                load_record(path, protocol, seed, arm)
            else:
                jobs.append((seed, arm))
    if jobs:
        failures = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init,
                                 initargs=(protocol_path,)) as executor:
            futures = {executor.submit(worker, OUTPUT, *job): job for job in jobs}
            for result in as_completed(futures):
                try:
                    print(json.dumps(result.result()), flush=True)
                except Exception as exc:
                    failures.append(f'{futures[result]}: {exc}')
                    print(failures[-1], flush=True)
        require(not failures, '\n'.join(failures))
    verify_protocol(protocol)
    checkpoints, paired = {}, []
    for seed in SEEDS:
        records = []
        for arm in ARMS:
            path = checkpoint_path(OUTPUT, seed, arm)
            records.append(load_record(path, protocol, seed, arm))
            checkpoints[path.name] = file_sha(path)
        original, replacement = records
        paired.append(dict(seed=seed, original_mean=original['mean_raw_seconds'],
                           replacement_mean=replacement['mean_raw_seconds'],
                           preferred_arm=preferred_deck(original, replacement)['arm']))
    manifest = dict(schema=SCHEMA, protocol_sha256=digest(protocol), checkpoints=checkpoints,
                    pairs=paired)
    path = OUTPUT / 'manifest.json'
    if path.exists():
        require(read_json(path) == manifest, 'Existing manifest differs from the collected dataset')
    else:
        seal(path, manifest)
    print(json.dumps(dict(completed_utc=utc(), checkpoint_count=len(checkpoints),
                          manifest_sha256=file_sha(path))), flush=True)


if __name__ == '__main__':
    main()
