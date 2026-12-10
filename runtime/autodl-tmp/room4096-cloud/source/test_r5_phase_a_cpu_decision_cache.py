"""Phase 5A read isolation, exact panel/packing behavior and CPU timing."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
from statistics import median
from struct import pack
from threading import Barrier
from time import perf_counter
from uuid import UUID

import numpy as np
import pytest

from practice_room.advisor import jc_decision_cache as cache
from practice_room.advisor import jc_coach_runner, jc_ppo256
from practice_room.advisor.jc_expanded_pool import PoolSnapshot, active_team_space
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_room_policy as policy
from practice_room.advisor import jc_visible_room as room
from practice_room.advisor import jc_visible_panels as panels
from practice_room.advisor import runner
from practice_room.advisor.jc_visible_cache import split_fact_rows
from practice_room.content.user_island import DEFAULT_DECK
from practice_room.races import native_career


DECISION_ENV = 'UMA_DECISION_READ_CACHE'
PANEL_ENV = 'UMA_INCREMENTAL_PANEL_PROJ'
LIMIT_ENV = 'UMA_PANEL_PROJ_CACHE_MAX_BYTES'


class Game:
    def __init__(self, seed=8):
        self.rng = Random(seed)
        self.seed = seed
        self.calls = Counter()
        self.turn = 1
        self.skill_pt = 0
        self.stats = [100] * 5
        self.event_outcomes = []
        self.race_results = []
        self.goal_results = []
        self.ending_records = []
        self.log = []
        self.ura_stage = self.race_conflict_source = self.ending_rule = None

    def previews(self, *, cache=False):
        self.calls['previews', cache] += 1
        return [{'gains': self.stats[:], 'nested': {'sign': [-0.0]}, 'cache': cache,
                 'turn': self.turn, 'seed': self.seed}]

    def skill_shop(self):
        self.calls['shop'] += 1
        return [{'pt': self.skill_pt, 'alternatives': [{'price': 100}]}]

    def legal_actions(self):
        self.calls['legal'] += 1
        return [self.seed, 5]


def _exact(value):
    """Compare container types, ordering and IEEE-754 representations."""
    if type(value) is float:
        return float, pack('=d', value)
    if isinstance(value, np.ndarray):
        return np.ndarray, value.dtype, value.shape, value.tobytes()
    if isinstance(value, dict):
        return dict, tuple((_exact(k), _exact(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_exact, value))
    return type(value), value


def _assert_packed(left, right):
    for lhs, rhs in zip(left, right, strict=True):
        assert lhs.shape == rhs.shape and lhs.dtype == rhs.dtype
        assert lhs.tobytes() == rhs.tobytes()
        if lhs.dtype == np.float64:
            assert lhs.astype(np.float32).tobytes() == rhs.astype(np.float32).tobytes()
            assert np.max(np.abs(lhs - rhs), initial=0) == 0.0


def test_default_off_and_config(monkeypatch):
    for name in (DECISION_ENV, PANEL_ENV, LIMIT_ENV):
        monkeypatch.delenv(name, raising=False)
    assert cache.decision_read_cache_enabled() is False
    assert cache.incremental_panel_proj_enabled() is False
    assert cache.panel_projection_cache_max_bytes() == 8 * 1024 * 1024
    for value in ('1', 'true', ' On ', 'TRUE'):
        assert cache.decision_read_cache_enabled({DECISION_ENV: value}) is True
        assert cache.incremental_panel_proj_enabled({PANEL_ENV: value}) is True
    for value in ('0', 'false', 'off', '', 'invalid'):
        assert cache.decision_read_cache_enabled({DECISION_ENV: value}) is False
        assert cache.incremental_panel_proj_enabled({PANEL_ENV: value}) is False
    assert cache.panel_projection_cache_max_bytes({LIMIT_ENV: str(100 << 20)}) == 16 << 20
    assert cache.panel_projection_cache_max_bytes({LIMIT_ENV: '65536'}) == 65536
    assert cache.panel_projection_cache_max_bytes({LIMIT_ENV: 'invalid'}) == 8 << 20
    assert cache.panel_projection_cache_max_bytes({LIMIT_ENV: '-1'}) == 0
    game = Game()
    with cache.decision_read_scope(game) as decision, policy.rollout_caches():
        assert decision is cache._PANEL_PROJ_CACHE.get() is None
        cache.cached_legal_actions(game)
        cache.cached_legal_actions(game)
    assert game.calls['legal'] == 2


def test_decision_reads_call_once_with_fresh_results_and_no_rng_drift():
    game, reference = Game(), Game()
    initial_rng = game.rng.getstate()
    expected = tuple(map(_exact, (reference.previews(), reference.skill_shop(), reference.legal_actions())))
    with cache.decision_read_scope(game, enabled=True):
        for i in range(3):
            previews = cache.cached_previews(game, cache=False)
            shop = cache.cached_skill_shop(game)
            assert (_exact(previews), _exact(shop)) == expected[:2]
            previews[0]['gains'][0] = 999
            previews[0]['nested']['sign'][0] = +0.0
            previews.append({})
            shop[0]['alternatives'][0]['price'] = -1
            shop.clear()
            if i < 2:
                legal = cache.cached_legal_actions(game)
                assert _exact(legal) == expected[2]
                legal.clear()
        assert game.calls == {('previews', False): 1, 'shop': 1, 'legal': 1}
        assert cache.decision_cache_stats() == {'hits': 5, 'misses': 3}
        for _ in range(2):
            assert cache.cached_previews(game, cache=True)[0]['cache'] is True
        assert game.calls['previews', True] == 1
    assert game.rng.getstate() == initial_rng
    assert cache.decision_cache_stats() == {'hits': 0, 'misses': 0}
    cache.cached_skill_shop(game)
    with cache.decision_read_scope(game, enabled=True):
        cache.cached_skill_shop(game)
    assert game.calls['shop'] == 3


def test_guard_invalidates_and_game_identity_is_pinned():
    game, other = Game(4), Game(5)
    with cache.decision_read_scope(game, enabled=True):
        assert cache.cached_skill_shop(game)[0]['pt'] == 0
        game.skill_pt = 120
        assert cache.cached_skill_shop(game)[0]['pt'] == 120
        assert game.calls['shop'] == 2
        assert cache.cached_previews(game)[0]['turn'] == 1
        game.turn += 1
        assert cache.cached_previews(game)[0]['turn'] == 2
        game.stats[0] += 5
        assert cache.cached_previews(game)[0]['gains'][0] == 105
        assert game.calls['previews', False] == 3
        assert cache.cached_legal_actions(game)[0] == 4
        assert cache.cached_legal_actions(other)[0] == 5
        assert cache.cached_legal_actions(other)[0] == 5
        assert other.calls['legal'] == 2


def test_nested_scopes_and_exceptions_are_transparent(monkeypatch):
    game = Game()
    raised = ValueError('unavailable preview')

    def fail(*, cache):
        game.calls['fail'] += 1
        raise raised

    monkeypatch.setattr(game, 'previews', fail)
    with cache.decision_read_scope(game, enabled=True) as outer:
        cache.cached_legal_actions(game)
        with cache.decision_read_scope(game, enabled=False):
            cache.cached_legal_actions(game)
        with pytest.raises(RuntimeError, match='scope exit'):
            with cache.decision_read_scope(game, enabled=True):
                cache.cached_legal_actions(game)
                for _ in range(2):
                    with pytest.raises(ValueError) as exc:
                        cache.cached_previews(game)
                    assert exc.value is raised
                raise RuntimeError('scope exit')
        assert cache._DECISION_CACHE.get() is outer
        cache.cached_legal_actions(game)
    assert cache._DECISION_CACHE.get() is None
    assert game.calls == {'legal': 3, 'fail': 2}


def test_four_concurrent_decision_and_panel_scopes():
    barrier = Barrier(4, timeout=15)

    def read(seed):
        game = Game(seed)
        game.event_outcomes.append(_event(seed))
        with cache.decision_read_scope(game, enabled=True):
            with cache.panel_projection_scope(enabled=True) as projection:
                barrier.wait()
                for _ in range(4):
                    assert cache.cached_legal_actions(game)[0] == seed
                    assert room._history(game)['events'][0]['turn'] == seed
                assert projection.hits == 3 and projection.misses == 1
                barrier.wait()
        assert cache._DECISION_CACHE.get() is cache._PANEL_PROJ_CACHE.get() is None
        assert game.calls['legal'] == 1

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(read, range(4)))


def _event(i):
    return {'event': f'event {i}', 'turn': i, 'status': 'applied',
            'applied_effect': {'stats': [i, 1, 2, 3, 4], 'hp': -0.0,
                               'hints': [['skill', 1]]}}


def _race(i):
    return {'turn': i, 'name': f'race {i}', 'rank': 1,
            'reward': {'stat_each': 4, 'skill_points': 18,
                       'source_candidates': {'game8': {'skill_points': 12},
                                             'gamewith': {'skill_points': 18}}},
            'fans': {'sample_estimate': i * 10, 'missing': ['rank_bonus']}}


def _goal(i):
    return {'turn': i, 'name': f'goal {i}', 'participated': True, 'missing': ['fans']}


def _ending(i):
    return {'event': f'ending {i}', 'status': 'settled', 'applied': {'hp': 5},
            'sources': ['record'], 'boundary_40': None}


def _check_projections(game):
    def read():
        return room._history(game), room._history(game, room=True), room._races(game, ())

    actual = read()
    with cache.panel_projection_scope(enabled=False):
        expected = read()
    assert _exact(actual) == _exact(expected)
    for section, lhs, rhs in zip(('history', 'history', 'races'), actual, expected, strict=True):
        lrows = np.asarray(split_fact_rows(game, section, lhs), dtype=np.float64)
        rrows = np.asarray(room.fact_rows(section, rhs), dtype=np.float64)
        _assert_packed((lrows,), (rrows,))
    return actual


def test_projection_mutations_and_detached_snapshots():
    game = Game()
    game.event_outcomes = [_event(i) for i in range(4)] + [{'private': 'excluded'}]
    game.race_results = [_race(i) for i in range(4)]
    game.goal_results = [_goal(i) for i in range(4)]
    game.ending_records = [_ending(i) for i in range(4)]
    game.log = [str(i) for i in range(100)]
    with cache.panel_projection_scope(enabled=True) as projection:
        public, room_view, races = _check_projections(game)
        assert len(room_view['events']) == 4
        assert public['log'] == game.log[-80:]
        assert 'hints' not in public['events'][0]['applied_effect']
        assert room_view['events'][0]['applied_effect']['hints'] == [['skill', 1]]
        room_view['events'][0]['applied_effect']['stats'][0] = 999
        room_view['events'].clear()
        races['results'][0]['fans']['missing'].append('external')
        races['endings'][0]['applied']['hp'] = 0
        assert game.event_outcomes[0]['applied_effect']['stats'][0] == 0
        assert game.race_results[0]['fans']['missing'] == ['rank_bonus']
        _check_projections(game)
        assert projection.hits > 0

        game.event_outcomes.append(_event(10))
        game.race_results.append(_race(10))
        _check_projections(game)

        game.event_outcomes[2]['applied_effect']['stats'][0] += 5
        game.event_outcomes[2]['applied_effect']['hp'] = +0.0
        game.race_results[1]['reward']['skill_points'] += 10
        game.race_results[1]['fans']['missing'].append('nested')
        game.goal_results[0]['participated'] = 1
        game.ending_records[0]['applied']['hp'] += 3
        _check_projections(game)

        del game.event_outcomes[1]
        del game.race_results[1]
        _check_projections(game)
        game.event_outcomes.reverse()
        game.race_results.reverse()
        game.goal_results.reverse()
        game.ending_records.reverse()
        _check_projections(game)
        game.event_outcomes.pop()
        game.race_results.pop()
        _check_projections(game)
        game.event_outcomes.append(_event(11))
        game.race_results.append(_race(11))
        _check_projections(game)


def test_all_race_windows_and_lru_memory_bound():
    game = Game()
    for i in range(500):
        game.race_results.append(_race(i))
        game.goal_results.append(_goal(i))
        game.ending_records.append(_ending(i))
    with cache.panel_projection_scope(enabled=True, max_bytes=64 << 10) as proj:
        for i in (500, 501, 502):
            game.race_results.append(_race(i))
            game.goal_results.append(_goal(i))
            game.ending_records.append(_ending(i))
            _, _, races = _check_projections(game)
            assert len(races['results']) == len(races['goals']) == len(races['endings']) == 500
            assert races['results'][0]['turn'] == races['goals'][0]['turn'] == i - 499
            assert races['endings'][0]['event'] == f'ending {i - 499}'
            assert 0 < proj.bytes <= proj.max_bytes
            assert len(proj.entries) < 1500
        assert proj.misses > 1500

        last = _ending(502)
        hits = proj.hits
        proj.project(('race_end',), last, lambda r: r)
        assert proj.hits == hits + 1
        newest = next(reversed(proj.entries))
        oldest = next(iter(proj.entries))
        for i in range(100):
            proj.project(('fixture',), {'value': str(i) + 'x' * 900}, lambda r: r)
            proj.project(('race_end',), last, lambda r: r)
            assert proj.bytes <= proj.max_bytes
        assert newest in proj.entries and oldest not in proj.entries
        proj.project(('huge',), {'blob': 'x' * (128 << 10)}, lambda r: r)
        assert all(key[0] != 'huge' for key in proj.entries)


def test_rollout_panel_scope_config_and_restoration(monkeypatch):
    monkeypatch.setenv(PANEL_ENV, 'on')
    monkeypatch.setenv(LIMIT_ENV, str(64 << 10))
    with policy.rollout_caches():
        outer = cache._PANEL_PROJ_CACHE.get()
        assert outer.max_bytes == 64 << 10
        with pytest.raises(RuntimeError, match='rollout exit'):
            with policy.rollout_caches():
                assert cache._PANEL_PROJ_CACHE.get() is outer
                raise RuntimeError('rollout exit')
        assert cache._PANEL_PROJ_CACHE.get() is outer
        with cache.panel_projection_scope(enabled=False):
            assert cache._PANEL_PROJ_CACHE.get() is None
    assert cache._PANEL_PROJ_CACHE.get() is None


def _pack(items, global_row=None):
    state = {'global': [0.] * deep._GLOBAL_DIM if global_row is None else global_row, 'items': items}
    return deep._pack_visible([{'visible_state': state}], deep.v3._phase('turn'), generated=True)


def _pack_reference(monkeypatch, items):
    with monkeypatch.context() as patch:
        patch.setattr(deep, '_pack_generated_items', lambda rows: np.asarray(rows, dtype=np.float64))
        return _pack(items)


@pytest.mark.parametrize('items', [[], [[-0.0, +0.0, *([1.] * 22)]],
                                  ((-0.0, +0.0, *([1.] * 22)),),
                                  [[-0.0, 0, '1', *([1.] * 21)]]])
def test_generated_pack_exact_owned_and_mutable(monkeypatch, items):
    with cache.panel_projection_scope(enabled=False):
        expected = _pack_reference(monkeypatch, items)
        first = _pack(items)
        second = _pack(items)
        _assert_packed(first, expected)
        for actual, other in zip(first, second, strict=True):
            assert actual.flags.owndata and actual.flags.c_contiguous and actual.flags.writeable
            assert not np.shares_memory(actual, other)
            actual.fill(-10.)
        _assert_packed(_pack(items), expected)


@pytest.mark.parametrize('items', [
    [[float('nan')] * 24], [[float('inf')] * 24], [[-float('inf')] * 24],
    [[0.] * 23], [[0.] * 24, [0.] * 23], [[2**4096] * 24],
])
def test_generated_pack_exception_type_and_message(monkeypatch, items):
    with cache.panel_projection_scope(enabled=False):
        with pytest.raises(ValueError) as expected:
            _pack_reference(monkeypatch, items)
        with pytest.raises(ValueError) as actual:
            _pack(items)
    assert (type(actual.value), actual.value.args) == (type(expected.value), expected.value.args)


def test_generated_pack_mutated_source_and_custom_conversion(monkeypatch):
    row = [-0.0, *([0.] * 23)]
    with cache.panel_projection_scope(enabled=False):
        first = _pack([row])
        _assert_packed(first, _pack_reference(monkeypatch, [row]))
        row[0] = +0.0
        second = _pack([row])
        _assert_packed(second, _pack_reference(monkeypatch, [row]))
        assert np.signbit(first[1][0, 0]) and not np.signbit(second[1][0, 0])

    class ArrayRow:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            return np.asarray(row, dtype=dtype)

    class Number:
        calls = 0

        def __float__(self):
            self.calls += 1
            raise TypeError('conversion failed')

    with cache.panel_projection_scope(enabled=False):
        reference_row, actual_row = ArrayRow(), ArrayRow()
        _assert_packed(_pack([actual_row]), _pack_reference(monkeypatch, [reference_row]))
        assert reference_row.calls == actual_row.calls == 1

        reference_number, actual_number = Number(), Number()
        with pytest.raises(TypeError) as expected:
            _pack_reference(monkeypatch, [[reference_number, *([0.] * 23)]])
        with pytest.raises(TypeError) as actual:
            _pack([[actual_number, *([0.] * 23)]])
        assert (type(actual.value), actual.value.args) == (type(expected.value), expected.value.args)
        assert reference_number.calls == actual_number.calls == 1


@pytest.fixture
def practice(monkeypatch):
    # The rollout readings need the real card, training and shop logic, but
    # this fixture neither starts the native race process nor simulates races.
    monkeypatch.setattr(native_career, 'prepare', lambda: None)
    game = runner.new_game(62)
    game.pending_events.clear()
    return game


def test_room_options_and_sampled_actions_match_in_real_engine(practice, monkeypatch):
    space = active_team_space(PoolSnapshot(5, dict.fromkeys(DEFAULT_DECK, (True, False))))
    layout = dict(architecture=deep.ROOM_ARCHITECTURE)
    rng = np.random.default_rng(24)
    params = {name: rng.normal(0, 0.03, shape) for name, shape in deep._shapes(**layout).items()}
    model = deep._model(params, **layout)
    wide_encoder = deep.RoomInputEncoder('deep8192_room8192_trial')

    def run(enabled):
        monkeypatch.setenv(DECISION_ENV, str(int(enabled)))
        monkeypatch.setenv(PANEL_ENV, str(int(enabled)))
        tickets = Random(37)
        monkeypatch.setattr(jc_coach_runner, 'uuid4', lambda: UUID(int=tickets.getrandbits(128)))
        game = runner.fork_game(practice)
        episode = jc_coach_runner.resume_episode(game, pool=True)
        sample, trace = Random(27), []
        with policy.rollout_caches():
            for _ in range(6):
                stop = policy.next_stop(episode)
                before = game.rng.getstate()
                rows = policy.options(episode, stop, space, _for_rollout=True)
                assert game.rng.getstate() == before
                marker = next(row['visible_state'] for row in rows if 'visible_state' in row)
                room256 = deep._pack_visible(rows, deep.v3._phase(stop.kind), generated=True)
                wide, _ = wide_encoder._pack_room(rows, stop.kind, generated=True)
                step = jc_ppo256._decide_room(model, stop.kind, rows, rng=sample)
                applied = policy.execute(episode, stop, step, {})
                trace.append((_exact(rows), room256, wide[-3:], len(marker['items']),
                              _exact(applied['executed']), step['selected_id'], before,
                              game.rng.getstate(), sample.getstate()))
        return trace

    off, on = run(False), run(True)
    for left, right in zip(off, on, strict=True):
        assert left[0] == right[0]
        _assert_packed(left[1], right[1])
        _assert_packed(left[2], right[2])
        assert left[3:] == right[3:]


def _simulation(game, enabled, *, verify=False):
    rng_state = game.rng.getstate()
    sample = Random(12)
    game.event_outcomes.clear()
    game.race_results.clear()
    game.goal_results.clear()
    game.ending_records.clear()
    game.log.clear()
    from practice_room.advisor.jc_visible_cache import clear_owner_cache

    clear_owner_cache(game)
    decisions = []
    start = perf_counter()
    with cache.panel_projection_scope(enabled=enabled):
        for turn in range(1, 81):
            game.turn = turn
            game.hp = 95 - turn % 20
            game.skill_pt = 80 + turn * 3
            if turn % 3 == 0:
                game.event_outcomes.append(_event(turn))
            if turn % 8 == 0:
                game.race_results.append(_race(turn))
            if turn % 18 == 0:
                game.goal_results.append(_goal(turn))
            if turn == 78:
                game.ending_records.append(_ending(turn))
            game.log.append(f'turn {turn}')
            with cache.decision_read_scope(game, enabled=enabled):
                preview = room._previews(game, True)
                cache.cached_previews(game, cache=False)
                training = panels._training(game)
                shop = room._shop(game, False)
                cache.cached_skill_shop(game)
                legal = cache.cached_legal_actions(game)
                fields = {'history': room._history(game, room=True, _borrow=True),
                          'races': room._races(game, legal, _borrow=True), 'previews': preview,
                          'training': training, 'shop': shop}
                rows = [row for section, value in fields.items()
                        for row in split_fact_rows(game, section, value)]
                packed = _pack(rows)
            selected = legal[int(sample.random() * len(legal))] if legal else None
            if verify:
                decisions.append((selected, packed))
    elapsed = perf_counter() - start
    assert game.rng.getstate() == rng_state
    return elapsed, decisions, sample.getstate()


def test_cpu_rollout_microbenchmark(practice, capsys):
    _, off, rng_off = _simulation(practice, False, verify=True)
    _, on, rng_on = _simulation(practice, True, verify=True)
    assert rng_off == rng_on
    for (selected_off, packed_off), (selected_on, packed_on) in zip(off, on, strict=True):
        assert selected_off == selected_on
        _assert_packed(packed_off, packed_on)
    samples = {False: [], True: []}
    for order in ((False, True), (True, False), (False, True), (True, False), (False, True)):
        for enabled in order:
            elapsed, _, _ = _simulation(practice, enabled)
            samples[enabled].append(elapsed)
    off_ms = median(samples[False]) * 1000
    on_ms = median(samples[True]) * 1000
    reduction = (off_ms - on_ms) / off_ms * 100
    with capsys.disabled():
        print('\nPhase 5A CPU feature extraction, 80 simulated decisions (median of 5)')
        print(f'{"Mode":<10} {"Time (ms)":>12} {"Reduction":>12}')
        print(f'{"OFF":<10} {off_ms:12.3f}')
        print(f'{"ON":<10} {on_ms:12.3f} {reduction:11.2f}%')
    assert reduction >= 20
