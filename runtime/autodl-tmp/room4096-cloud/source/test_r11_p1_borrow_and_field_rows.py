"""CPU acceptance for R11.1 decision borrowing and field-level fact rows."""

from collections import Counter
from struct import pack

import pytest

from practice_room.advisor import features, runner
from practice_room.advisor import jc_decision_cache as decision
from practice_room.advisor import jc_visible_cache as visible
from practice_room.advisor import jc_visible_panels as panels
from practice_room.advisor import jc_visible_room as room
from practice_room.races import native_career


_SECTION = 'r11'
_NAMESPACE = 'decision'


class _Game:
    def __init__(self):
        self.calls = []
        self.previews_data = [{'gains': [1, -0.0]}]
        self.skill_shop_data = [{'aliases': ['original'], 'sources': ['engine']}]
        self.legal_actions_data = [0, 5, 7]
        self.race_results = []
        self.conditions = set()
        self.turn = 1
        self.goal = self.ura_stage = None

    def previews(self, *, cache):
        self.calls.append(('previews', cache))
        return self.previews_data

    def skill_shop(self):
        self.calls.append(('skill_shop',))
        return self.skill_shop_data

    def legal_actions(self):
        self.calls.append(('legal_actions',))
        return self.legal_actions_data


def _exact(value):
    if type(value) is float:
        return float, pack('>d', value)
    if type(value) is dict:
        return dict, tuple((_exact(key), _exact(child)) for key, child in value.items())
    if type(value) in (list, tuple):
        return type(value), tuple(map(_exact, value))
    return type(value), value


def _row_bytes(rows):
    return tuple(pack('>24d', *row) for row in rows)


@pytest.fixture
def copies(monkeypatch):
    calls = []
    copy_value = decision._copy_value

    def counted(value):
        calls.append(value)
        return copy_value(value)

    monkeypatch.setattr(decision, '_copy_value', counted)
    return calls


@pytest.mark.parametrize('method', ['previews', 'skill_shop', 'legal_actions'])
@pytest.mark.parametrize('borrow', [False, True], ids=['default', 'borrow'])
def test_snapshot_identity_copy_counts_and_isolation(method, borrow, copies):
    game = _Game()
    raw = getattr(game, f'{method}_data')
    expected = _exact(raw)
    read = getattr(decision, f'cached_{method}')
    options = {'_borrow': True} if borrow else {}

    with decision.decision_read_scope(game, enabled=True) as scope:
        first = read(game, **options)
        snapshot, = scope.values.values()

        def root_copies():
            # _copy_value recurses for nested containers. Count root copies separately.
            return sum(value is raw or value is snapshot for value in copies)

        assert root_copies() == (1 if borrow else 2)
        assert snapshot is not raw
        assert (first is snapshot) is borrow
        assert _exact(first) == expected

        copies.clear()
        second = read(game, **options)
        assert root_copies() == (0 if borrow else 1)
        assert (second is first) is borrow
        assert _exact(second) == expected
        assert (scope.hits, scope.misses) == (1, 1)

        external = read(game)
        assert external is not snapshot
        if method == 'previews':
            raw[0]['gains'][0] = -1
            external[0]['gains'].clear()
        elif method == 'skill_shop':
            raw[0]['aliases'].append('changed on engine')
            external[0]['sources'].clear()
        raw.clear()
        external.clear()
        assert read(game, _borrow=True) is snapshot
        assert _exact(snapshot) == expected

    assert game.calls == ([('previews', False)] if method == 'previews' else [(method,)])


@pytest.mark.parametrize('borrow', [False, True])
def test_wrapper_fallback_arguments_call_counts_and_nested_scopes(borrow):
    game, other = _Game(), _Game()

    def read_all(target):
        return (decision.cached_previews(target, cache=True, _borrow=borrow),
                decision.cached_skill_shop(target, _borrow=borrow),
                decision.cached_legal_actions(target, _borrow=borrow))

    def assert_fallback(target):
        results = read_all(target)
        assert all(result is raw for result, raw in zip(
            results, (target.previews_data, target.skill_shop_data, target.legal_actions_data),
            strict=True))

    for _ in range(2):
        assert_fallback(game)
    with decision.decision_read_scope(game, enabled=True) as outer:
        initial = read_all(game)
        for _ in range(2):
            assert_fallback(other)
            assert decision.cached_previews(game, cache=1, _borrow=borrow) is game.previews_data
            assert type(game.calls[-1][1]) is int
        with decision.decision_read_scope(other, enabled=True) as inner:
            assert_fallback(game)
            read_all(other)
            read_all(other)
            assert (inner.hits, inner.misses) == (3, 3)
        with decision.decision_read_scope(game, enabled=True) as inner:
            nested = read_all(game)
            assert all(first is not second for first, second in zip(initial, nested, strict=True))
            read_all(game)
            assert (inner.hits, inner.misses) == (3, 3)
        with decision.decision_read_scope(game, enabled=False):
            assert_fallback(game)
        restored = read_all(game)
        assert all((first is second) is borrow for first, second in zip(initial, restored, strict=True))
        assert (outer.hits, outer.misses) == (3, 3)

    calls = [('previews', True), ('skill_shop',), ('legal_actions',)]
    assert game.calls == calls * 3 + [('previews', 1)] * 2 + calls * 3
    assert other.calls == calls * 3
    assert all(type(value) is bool for name, *args in other.calls for value in args)


def test_preview_errors_propagate_without_caching(monkeypatch):
    game = _Game()
    error = RuntimeError('preview failed')
    args = []

    def fail(*, cache):
        args.append(cache)
        raise error

    monkeypatch.setattr(game, 'previews', fail)
    with decision.decision_read_scope(game, enabled=True) as scope:
        for flag in (True, 1, True):
            with pytest.raises(RuntimeError) as caught:
                decision.cached_previews(game, cache=flag, _borrow=True)
            assert caught.value is error
        assert not scope.values
        assert (scope.hits, scope.misses) == (0, 2)
    assert list(map(type, args)) == [bool, int, bool]


def test_runner_keeps_defensive_copy(monkeypatch):
    game = _Game()
    monkeypatch.setattr(runner.optional_races, 'races_at', lambda turn, *, game: [])
    with decision.decision_read_scope(game, enabled=True):
        snapshot = decision.cached_legal_actions(game, _borrow=True)

        def read(target, *, _borrow=False):
            assert _borrow is False
            return decision.cached_legal_actions(target)

        monkeypatch.setattr(runner, 'cached_legal_actions', read)
        actions = runner.legal_actions(game)
        assert actions == [0, 5]
        actions.clear()
        assert runner.legal_actions(game) == [0, 5]
        assert snapshot == game.legal_actions_data == [0, 5, 7]
    assert game.calls == [('legal_actions',)]


def test_real_turn_outputs_are_bit_exact_with_fewer_copies(monkeypatch, copies):
    monkeypatch.setattr(native_career, 'prepare', lambda: None)
    game = runner.new_game(62)
    game.pending_events.clear()
    game.conditions.add('\u306a\u307e\u3051\u7656')
    audited = {
        (features, 'cached_previews'): 1,
        (room, 'cached_previews'): 1,
        (panels, 'cached_previews'): 2,
        (room, 'cached_legal_actions'): 1,
        (room, 'cached_skill_shop'): 1,
    }

    def evaluate(borrow):
        reads = Counter()

        def observe(binding, original):
            def read(target, *, _borrow=False, **kwargs):
                assert _borrow is True
                reads[binding] += 1
                return original(target, _borrow=borrow, **kwargs)
            return read

        copies.clear()
        visible.clear_owner_cache(game)
        with monkeypatch.context() as patch:
            for module, name in audited:
                patch.setattr(module, name, observe((module, name), getattr(module, name)))
            with decision.decision_read_scope(game, enabled=True) as scope:
                obs = features.encode(game)
                items = room.room_items(game, 'turn', room=True)
                supplemental = panels.supplemental_panels(game, 'turn')
                assert (scope.hits, scope.misses) == (4, 3)
                assert obs['actions'] and items and supplemental['training']['normal_laziness']
                assert all(type(value) is float for row in items for value in row)
        assert reads == audited
        return (_exact(obs), _row_bytes(items), _exact(supplemental)), len(copies)

    expected, default_copies = evaluate(False)
    actual, borrowed_copies = evaluate(True)
    assert actual == expected
    assert 0 < 2 * borrowed_copies < default_copies


class _Text(str):
    pass


@pytest.mark.parametrize('value', [
    None, False, 3, -3, -(2**200), 1.25, 'text', {}, [], (),
    {'empty_map': {}, 'empty_list': [], 'empty_tuple': (), 'null': None, 'flag': True},
    {12: 9, -3: {'z': 'end', 1: [1.0, -2, 3]}, '3': 2**160},
    {'small': [-(2**18 - 1), 2**18 - 1, 0.1, 2, 3, 4, 5, 6],
     'tuple': (1, 2), 'large': [2**18, -2**100, 2], 'strings': ['a', 'b']},
    {'nested': [[[[{'depth': (True, 12)}]]]], 'mixed': ('str', {'map': {}})},
    [{1: 'integer path'}, {'number': [-0.0, +0.0]}, None],
])
def test_split_rows_match_independent_oracle_cold_and_warm(value):
    owner = _Game()
    expected = _row_bytes(room.fact_rows(_SECTION, value))
    for _ in range(2):
        assert _row_bytes(visible.split_fact_rows(owner, _SECTION, value)) == expected


@pytest.mark.parametrize('compact', [False, True], ids=['scalar', 'numeric-list'])
def test_signed_zero_fp64_fingerprints_do_not_alias(compact):
    owner = _Game()
    expected = []
    for zero in (+0.0, -0.0, +0.0):
        value = {'numbers': [zero] if compact else zero}
        rows = _row_bytes(room.fact_rows(_SECTION, value))
        assert _row_bytes(visible.split_fact_rows(owner, _SECTION, value)) == rows
        expected.append(rows)
    assert expected[0] == expected[2] != expected[1]


@pytest.mark.parametrize('value, error', [
    ({'number': float('nan')}, ValueError),
    ({'number': float('inf')}, ValueError),
    ({'numbers': [1., float('-inf')]}, ValueError),
    ({'nested': {'number': float('nan')}}, ValueError),
    ({'unsupported': object()}, ValueError),
    ({True: 'invalid', 2: 'valid'}, TypeError),
    ({'nested': {False: 'invalid'}}, TypeError),
    ({'valid': 1, ('illegal',): 2}, TypeError),
])
def test_split_rows_preserve_oracle_exception_type_and_args(value, error):
    owner = _Game()
    with pytest.raises(error) as oracle:
        room.fact_rows(_SECTION, value)
    for _ in range(2):
        with pytest.raises(error) as split:
            visible.split_fact_rows(owner, _SECTION, value)
        assert (type(split.value), split.value.args) == (type(oracle.value), oracle.value.args)


def test_illegal_outer_key_falls_back_with_full_input(monkeypatch):
    owner = _Game()
    value = {'valid': 1, ('illegal',): 2}
    expected = [[17.0]]
    calls = []

    def whole(section, public_value):
        calls.append((section, public_value))
        return expected

    monkeypatch.setattr(visible, 'fact_rows', whole)
    assert visible.split_fact_rows(owner, _SECTION, value) is expected
    assert calls == [(_SECTION, value)]
    assert calls[0][1] is value


def test_unsupported_field_fingerprint_encodes_directly(monkeypatch):
    owner = _Game()
    text = _Text('encodable text')
    with pytest.raises(visible._UnsupportedFingerprint):
        visible._fingerprint(text)
    calls = []

    def at(*args):
        calls.append(args)
        return room.fact_rows_at(*args)

    monkeypatch.setattr(visible, 'fact_rows_at', at)
    value = {'text': text}
    for _ in range(2):
        assert _row_bytes(visible.split_fact_rows(owner, _SECTION, value)) == _row_bytes(
            room.fact_rows(_SECTION, value))
    assert calls == [(_SECTION, text, ('text',), ())] * 2
    assert visible.cache_stats(owner)['entries'] == 0


def test_field_keys_are_isolated_from_fact_elem_and_list(monkeypatch):
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_ENTRIES', '8')
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_BYTES', '100000')
    owner = _Game()
    child = {'nested': [-0.0]}
    token = visible._fingerprint(child)
    value = {1: child}
    with visible.episode_cache_namespace(_NAMESPACE):
        assert visible.fact_rows_cached(owner, _SECTION, value) == room.fact_rows(_SECTION, value)
        sequence = {1: [child]}
        assert visible.split_fact_rows(owner, _SECTION, sequence) == room.fact_rows(_SECTION, sequence)
        assert visible.list_cached(owner, _SECTION, child, lambda: ['payload']) == ['payload']
        assert visible.split_fact_rows(owner, _SECTION, value) == room.fact_rows(_SECTION, value)
        cache = visible._cache(owner)
        field_key = (_NAMESPACE, 'field', _SECTION, 1, token)
        assert list(cache.entries) == [
            (_NAMESPACE, 'fact', _SECTION, visible._fingerprint(value)),
            (_NAMESPACE, 'elem', _SECTION, (1, None), 0, token),
            (_NAMESPACE, 'list', _SECTION, token),
            field_key,
        ]
        stored_rows, stored_size = cache.entries[field_key]
        assert type(stored_rows) is tuple
        assert stored_size == visible._entry_size(field_key, stored_rows)
        assert visible.split_fact_rows(owner, _SECTION, value)[0] is stored_rows[0]


@pytest.mark.parametrize('limit', ['entries', 'bytes'])
def test_field_entries_account_for_bytes_and_obey_lru_limits(monkeypatch, limit):
    owner = _Game()
    keys = [(None, 'field', _SECTION, key, 9) for key in ('a', 'b', 'c')]
    sizes = [visible._entry_size(key, tuple(room.fact_rows(_SECTION, {key[3]: 9})))
             for key in keys]
    assert sizes[0] == sizes[1] == sizes[2]
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_ENTRIES', '2' if limit == 'entries' else '8')
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_BYTES', str(2 * sizes[0] if limit == 'bytes' else 100000))
    cache = visible._cache(owner)

    def read(key, child=9):
        value = {key: child}
        assert _row_bytes(visible.split_fact_rows(owner, _SECTION, value)) == _row_bytes(
            room.fact_rows(_SECTION, value))

    for symbol in ('a', 'b', 'a'):
        read(symbol)
    assert list(cache.entries) == [keys[1], keys[0]]
    assert cache.bytes == sizes[0] + sizes[1]
    read('c')
    assert list(cache.entries) == [keys[0], keys[2]]
    assert [entry[1] for entry in cache.entries.values()] == [sizes[0], sizes[2]]
    assert cache.bytes == sizes[0] + sizes[2] <= cache.max_bytes
    assert len(cache.entries) <= cache.max_entries
    if limit == 'bytes':
        read('oversized', 'x' * cache.max_bytes)
        assert list(cache.entries) == [keys[0], keys[2]]
        assert cache.bytes == sizes[0] + sizes[2]
