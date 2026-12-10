"""CPU parity for generated packing and planning-runner rollback."""

from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from engine import Practice
from practice_room import tw_island
from practice_room.advisor import jc_joint_v3_model as v3
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import planning_runner as planning
from practice_room.advisor.jc_decision_cache import panel_projection_scope
from practice_room.journal.codec import canonical_value_bytes
from practice_room.races import native_career


_MIN_SUBNORMAL = float.fromhex('0x0.0000000000001p-1022')
_FEATURE_ERROR = 'option features must contain finite numbers'
_NAN_FEATURES = [float('nan')] + [0.0] * (v3.FEATURE_DIM - 1)
_MODEL = SimpleNamespace(card_fields=v3.DEFAULT_CARD_FIELDS)


@pytest.fixture(params=[False, True], ids=['dense', 'compact'])
def compact(request):
    return request.param


def _option(features=(), cards=()):
    return dict(features=features, cards=cards)


def _card(*values):
    return list(values) + [0.0] * (v3.CARD_DIM - len(values))


def _pack(options, compact, *, generated):
    result = v3._pack(_MODEL, options, compact_cards=compact, generated=generated)
    return result if compact else (result, None)


def _assert_bytes(actual, expected):
    for left, right in zip(actual, expected, strict=True):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()


def _assert_pack(actual, expected):
    _assert_bytes(actual[0], expected[0])
    if expected[1] is None:
        assert actual[1] is None
    else:
        _assert_bytes((actual[1],), (expected[1],))


def test_generated_pack_exact_bytes_padding_and_fallback(compact):
    values = [-0.0, +0.0, _MIN_SUBNORMAL, -_MIN_SUBNORMAL, 1.5]
    feature = values + [0.0] * (v3.FEATURE_DIM - len(values))
    mixed_cards = [tuple(_card(6.0)), _card(5.0), tuple(_card(4.0)),
                   _card(3.0), tuple(_card(2.0)), _card(1.0)]
    options = (
        _option(feature),
        _option(tuple(feature), [_card(1.0, *values)]),
        _option([False, 2, True], [[1, False, True] + [0] * (v3.CARD_DIM - 3)]),
        _option([], mixed_cards),
    )
    expected = _pack(options, compact, generated=False)
    actual = _pack(options, compact, generated=True)
    _assert_pack(actual, expected)
    (features, cards, *_), indices = actual
    assert indices is None
    assert features[0, :4].tobytes() == np.asarray(values[:4]).tobytes()
    assert cards[1, 0, 1:5].tobytes() == np.asarray(values[:4]).tobytes()
    assert cards[1, 0, 0] > 0 and not cards[1, 1:].any()
    np.testing.assert_array_equal(features[2, :3], np.arcsinh([0., 2., 1.]))
    assert not features[2, 3:].any() and not features[3].any()
    np.testing.assert_array_equal(cards[3, :, 0], np.arcsinh(np.arange(1., 7.)))


def test_generated_pack_list_identity_and_sorted_bytes_dedup(compact):
    def options():
        shared_list = [_card(1.0)]
        shared_tuple = (_card(3.0), _card(2.0))

        class MutateCards:
            def __array__(self, dtype=None, copy=None):
                shared_list[0][0] = 7.0
                shared_tuple[0][0] = 8.0
                return np.empty(0, dtype=dtype)

        return [
            _option(cards=shared_list),
            _option(cards=shared_tuple),
            _option(MutateCards(), shared_list),
            _option(cards=shared_tuple),
            _option(cards=(tuple(_card(2.0)), _card(8.0))),
            _option(cards=[_card(-0.0)]),
            _option(cards=[_card(+0.0)]),
            _option(cards=[]),
            _option(cards=()),
        ]

    actual = _pack(options(), compact, generated=True)
    _assert_pack(actual, _pack(options(), compact, generated=False))
    (_, cards, *_), indices = actual
    if compact:
        np.testing.assert_array_equal(indices, np.array([0, 1, 0, 2, 2, 3, 4, 5, 5], dtype=np.intp))
        cards = cards[indices]
    assert cards[2].tobytes() == cards[0].tobytes()
    assert cards[1, 1, 0] == np.arcsinh(3.0) and cards[3, 1, 0] == np.arcsinh(8.0)
    assert cards[3].tobytes() == cards[4].tobytes()
    assert np.signbit(cards[5, 0, 0]) and not np.signbit(cards[6, 0, 0])


def test_generated_pack_preserves_signed_zero_tie_order(compact, monkeypatch):
    negative = _card(1.0, -0.0)
    positive = tuple(_card(1.0, +0.0))
    first = _card(0.0)
    features = [0.0] * v3.FEATURE_DIM
    options = [
        _option(features, [negative, positive, first]),
        _option(features, [positive, negative, first]),
        _option(features, (first, negative, positive)),
    ]
    expected = _pack(options, compact, generated=False)

    def unexpected_array(*args):
        pytest.fail('mixed built-in card rows should use the generated fast path')

    monkeypatch.setattr(v3, '_array', unexpected_array)
    actual = _pack(options, compact, generated=True)
    _assert_pack(actual, expected)
    (_, cards, *_), indices = actual
    if compact:
        np.testing.assert_array_equal(indices, [0, 1, 0])
        cards = cards[indices]
    np.testing.assert_array_equal(np.signbit(cards[:, 1:3, 1]),
                                  [[True, False], [False, True], [True, False]])


def test_generated_room_input_encoder_forwards_generated(monkeypatch):
    encoder = deep.RoomInputEncoder('deep8192_room8192_trial')
    options = [_option([0.0] * v3.FEATURE_DIM, [_card(1.0)])]
    expected, _ = _pack(options, True, generated=False)

    def unexpected_array(*args):
        pytest.fail('generated float rows should use the Struct converters')

    monkeypatch.setattr(v3, '_array', unexpected_array)
    actual, indices = encoder._pack_room(options, 'deck', generated=True)
    _assert_bytes(actual[:len(expected)], expected)
    assert indices is None


def _assert_pack_error(options, compact, error, *, generated, args=None):
    with pytest.raises(error) as exc:
        _pack(options, compact, generated=generated)
    assert type(exc.value) is error
    if args is not None:
        assert exc.value.args == args
    return exc.value.args


@pytest.mark.parametrize('cards', [[_card(float('nan'))], [_card(0.0)] * (v3.MAX_CARDS + 1)])
def test_invalid_features_precede_invalid_cards(compact, cards):
    for generated in (False, True):
        _assert_pack_error([_option(_NAN_FEATURES, cards)], compact, ValueError,
                           generated=generated, args=(_FEATURE_ERROR,))


@pytest.mark.parametrize(('options', 'args'), [
    ([_option(_NAN_FEATURES)], (_FEATURE_ERROR,)),
    ([_option(_NAN_FEATURES), _option()], (_FEATURE_ERROR,)),
    ([dict(features=_NAN_FEATURES)], (_FEATURE_ERROR,)),
    ([_option(_NAN_FEATURES), dict(cards=[])], (_FEATURE_ERROR,)),
    ([_option(cards=[_card(float('nan'))])], ('card tokens must contain finite numbers',)),
    ([_option(cards=[_card(0.0)] * (v3.MAX_CARDS + 1))],
     (f'expected up to {v3.MAX_CARDS} card tokens of width {v3.CARD_DIM}',)),
])
def test_generated_pack_validation_order(compact, options, args):
    for generated in (False, True):
        _assert_pack_error(options, compact, ValueError, generated=generated, args=args)


def test_invalid_features_precede_custom_cards_getter(compact):
    class Option(dict):
        cards_calls = 0

        def __getitem__(self, key):
            if key == 'cards':
                self.cards_calls += 1
                raise TypeError('custom cards getter failed')
            return super().__getitem__(key)

    for generated in (False, True):
        option = Option(features=_NAN_FEATURES)
        _assert_pack_error([option], compact, ValueError, generated=generated, args=(_FEATURE_ERROR,))
        assert option.cards_calls == 0


def test_invalid_features_precede_custom_dict_key_comparison(compact):
    comparisons = []

    class Key(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            comparisons.append(other)
            return super().__eq__(other)

    for generated in (False, True):
        option = {'features': _NAN_FEATURES, Key('cards'): []}
        _assert_pack_error([option], compact, ValueError, generated=generated, args=(_FEATURE_ERROR,))
        assert comparisons == []


def test_generated_pack_rechecks_keys_after_feature_conversion(compact):
    def run(generated):
        comparisons = []

        class Key(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                comparisons.append(other)
                return super().__eq__(other)

        class Features:
            def __array__(self, dtype=None, copy=None):
                cards = option.pop('cards')
                option[Key('cards')] = cards
                return np.empty(0, dtype=dtype)

        option = _option(Features(), [_card(0.0)])
        return _pack([option], compact, generated=generated), comparisons

    expected, expected_comparisons = run(False)
    actual, actual_comparisons = run(True)
    _assert_pack(actual, expected)
    assert actual_comparisons == expected_comparisons == ['cards']


@pytest.mark.parametrize('field', ['features', 'cards'])
def test_generated_type_checks_do_not_call_metaclass_equality(compact, field):
    class Meta(type):
        def __eq__(self, other):
            pytest.fail('packing should not invoke custom type equality')

    class Number(metaclass=Meta):
        pass

    if field == 'features':
        features = [0.0] * (v3.FEATURE_DIM - 1) + [Number()]
        options = [_option(_NAN_FEATURES), _option(features)]
    else:
        options = [_option(_NAN_FEATURES, [_card(0.0, Number())])]
    for generated in (False, True):
        _assert_pack_error(options, compact, ValueError, generated=generated,
                           args=(_FEATURE_ERROR,))


def test_non_builtin_options_preserve_iterator_access_order(compact):
    class Options(list):
        len_calls = iter_calls = steps = 0

        def __len__(self):
            self.len_calls += 1
            return super().__len__()

        def __iter__(self):
            self.iter_calls += 1
            for option in super().__iter__():
                self.steps += 1
                yield option

    for generated in (False, True):
        options = Options([_option(_NAN_FEATURES), _option()])
        _assert_pack_error(options, compact, ValueError, generated=generated, args=(_FEATURE_ERROR,))
        assert (options.len_calls, options.iter_calls, options.steps) == (3 + compact, 1, 1)


@pytest.mark.parametrize('earlier_row', [False, True])
def test_invalid_features_precede_custom_cards_conversion(compact, earlier_row):
    class CustomCards:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            raise TypeError('custom cards converter failed')

    for generated in (False, True):
        cards = CustomCards()
        options = ([_option(_NAN_FEATURES), _option(cards=cards)] if earlier_row
                   else [_option(_NAN_FEATURES, cards)])
        _assert_pack_error(options, compact, ValueError, generated=generated, args=(_FEATURE_ERROR,))
        assert cards.calls == 0


def test_pack_checks_rows_added_by_fallback_at_access_time(compact):
    def options():
        rows = []

        class AppendOption:
            def __array__(self, dtype=None, copy=None):
                rows.append(_option([0.0] * v3.FEATURE_DIM))
                return np.empty(0, dtype=dtype)

        rows.append(_option(AppendOption()))
        return rows

    args = _assert_pack_error(options(), compact, IndexError, generated=False)
    _assert_pack_error(options(), compact, IndexError, generated=True, args=args)


def _visible(rows):
    state = {'global': [0.0] * deep._GLOBAL_DIM, 'items': rows}
    return deep._pack_visible([{'visible_state': state}], v3._phase('turn'), generated=True)


def _visible_reference(monkeypatch, rows):
    with monkeypatch.context() as patch:
        patch.setattr(deep, '_pack_generated_items', lambda rows: np.asarray(rows, dtype=np.float64))
        return _visible(rows)


def test_visible_generated_fast_path_with_panel_cache_disabled(monkeypatch):
    row = [-0.0, +0.0, _MIN_SUBNORMAL] + [1.0] * (deep._ITEM_DIM - 3)
    rows = [row]
    original = deep._pack_generated_items
    calls = []

    def traced(items):
        calls.append(items)
        return original(items)

    monkeypatch.setattr(deep, '_pack_generated_items', traced)
    with panel_projection_scope(enabled=False):
        first = _visible(rows)
        expected_first = _visible_reference(monkeypatch, rows)
        row[0], row[1] = +0.0, -0.0
        second = _visible(rows)
        expected_second = _visible_reference(monkeypatch, rows)
        _assert_bytes(_visible([]), _visible_reference(monkeypatch, []))
    assert len(calls) == 2 and all(items is rows for items in calls)
    for actual, expected in ((first, expected_first), (second, expected_second)):
        _assert_bytes(actual, expected)
        _assert_bytes((actual[1].astype(np.float32),), (expected[1].astype(np.float32),))
        assert actual[1].flags.owndata and actual[1].flags.c_contiguous and actual[1].flags.writeable
    assert not np.shares_memory(first[1], second[1])
    assert np.signbit(first[1][0, 0]) and np.signbit(second[1][0, 1])


@pytest.mark.parametrize('row', [[float('nan')] * deep._ITEM_DIM, [0.0], [2**4096] * deep._ITEM_DIM])
def test_visible_generated_invalid_inputs_match_reference(monkeypatch, row):
    with panel_projection_scope(enabled=False):
        with pytest.raises(ValueError) as expected:
            _visible_reference(monkeypatch, [row])
        with pytest.raises(ValueError) as actual:
            _visible([row])
    assert (type(actual.value), actual.value.args) == (type(expected.value), expected.value.args)


def test_visible_generated_custom_converter_counts(monkeypatch):
    class ArrayRow:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            return np.full(deep._ITEM_DIM, -0.0, dtype=dtype)

    class Number:
        calls = 0

        def __float__(self):
            self.calls += 1
            raise TypeError('custom number conversion failed')

    with panel_projection_scope(enabled=False):
        left, right = ArrayRow(), ArrayRow()
        _assert_bytes(_visible([left]), _visible_reference(monkeypatch, [right]))
        assert left.calls == right.calls == 1

        left, right = Number(), Number()
        tail = [0.0] * (deep._ITEM_DIM - 1)
        with pytest.raises(TypeError) as expected:
            _visible_reference(monkeypatch, [[right, *tail]])
        with pytest.raises(TypeError) as actual:
            _visible([[left, *tail]])
        assert (type(actual.value), actual.value.args) == (type(expected.value), expected.value.args)
        assert left.calls == right.calls == 1


@pytest.fixture
def game(monkeypatch):
    monkeypatch.setattr(native_career, 'prepare', lambda: None)
    game = planning.new_game(62)
    game.pending_events.clear()
    game.log.append('pre-existing log entry')
    return game


def _game_state(game):
    return canonical_value_bytes({key: value for key, value in vars(game).items() if key != 'rng'})


def _snapshot(game):
    return list(vars(game)), _game_state(game), game.log, game.rng, game.rng.getstate()


def _assert_rollback(game, snapshot):
    keys, state, log, rng, rng_state = snapshot
    assert list(vars(game)) == keys and _game_state(game) == state
    assert game.log is log and game._test_aliases['log'] is log
    assert game.rng is rng and game.rng.getstate() == rng_state


@pytest.mark.parametrize('apply', [planning.apply_plan, planning.apply_facility])
def test_planning_rollback_after_finish_plan_appends(monkeypatch, game, apply):
    game.turn = tw_island._calendar()[0]['first_plan_turn']
    tw_island.open_turn(game)
    prefix, step = game.facility_choices()[:2]
    game.choose_facility(prefix['type'], prefix['branch'])
    game._test_aliases = dict(log=game.log, plan=game.plan, prefix=game.plan[0])
    before = _snapshot(game)
    log_size = len(game.log)
    finish = Practice.finish_plan
    failure = RuntimeError('after completing construction')

    def finish_then_fail(game):
        finish(game)
        assert len(game.log) == log_size + 1 and not game.planning and len(game.plan) > 1
        game.rng.random()
        game.rng = Random(1)
        game.log = ['rebound after append']
        game._test_new_field = True
        del game.mood
        raise failure

    monkeypatch.setattr(Practice, 'finish_plan', finish_then_fail)
    with pytest.raises(RuntimeError) as exc:
        if apply is planning.apply_plan:
            apply(game, [step])
        else:
            apply(game)
    assert exc.value is failure
    _assert_rollback(game, before)
    assert len(game.log) == log_size and game.plan == [prefix]
    assert game._test_aliases['plan'] is game.plan and game._test_aliases['prefix'] is game.plan[0]


def test_final_shop_rollback_after_second_price_validation_fails(monkeypatch, game):
    game.final_shop, game.skill_pt = True, 999
    game._test_aliases = dict(log=game.log, skills=game.skills)
    first, second = [row for row in game.skill_shop() if row['prerequisite_met'] and not row['learned']][:2]
    cost1, cost2 = first['cost'], second['cost']
    first_id, second_id = int(first['skill_id']), int(second['skill_id'])
    advice = dict(status='ready', phase='final_shop', points_before=game.skill_pt,
                  points_after=game.skill_pt - cost1 - cost2,
                  steps=[dict(name=first_id, cost=cost1), dict(name=second_id, cost=cost2 + 1)])
    before = _snapshot(game)
    log_size = len(game.log)
    buy = Practice.buy_skill

    def buy_and_draw(game, name):
        buy(game, name)
        game.rng.random()
        bought = 1 if name == first_id else 2
        assert len(game.log) == log_size + bought and game.skills[-1] == str(name)
        assert game.skill_pt == advice['points_before'] - cost1 - (cost2 if bought == 2 else 0)

    monkeypatch.setattr(Practice, 'buy_skill', buy_and_draw)
    with pytest.raises(ValueError) as exc:
        planning.finish_shop(game, 'new', advice=advice)
    assert type(exc.value) is ValueError and exc.value.args == ('技能实际价格与建议不符',)
    _assert_rollback(game, before)
    assert len(game.log) == log_size and game._test_aliases['skills'] is game.skills
