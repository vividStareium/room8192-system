"""CPU-only rollout and rollback checks with deterministic policies and native receipts."""

import copy
from contextlib import contextmanager
from random import Random
from types import SimpleNamespace
from uuid import UUID

import pytest

import finetune_jc_ppo256 as finetune
import train_jc_ppo256 as train
from engine import Practice
from evaluate_event_advisor import full_state_digest, terminal as career_terminal
from practice_room.advisor import jc_auto_reference, jc_joint_v3_shop as shop
from practice_room.advisor.jc_expanded_pool import PoolSnapshot, active_team_space
from practice_room.content.user_island import DEFAULT_DECK
from practice_room.events import dispatch
from practice_room.journal.codec import canonical_value_bytes
from practice_room.races import native_career, tw_career


@pytest.fixture
def opening(monkeypatch):
    monkeypatch.setattr(native_career, 'prepare', lambda: None)
    # Opening history IDs are independent of the Practice RNG.
    monkeypatch.setattr(dispatch, 'uuid4', lambda: UUID(int=1))
    return lambda seed: train.v3.new_game(seed, DEFAULT_DECK)


@pytest.fixture
def lightweight_rollout(monkeypatch, opening):
    monkeypatch.delenv('ROOM256_SHOP_GRPO_SAMPLES', raising=False)
    space = active_team_space(PoolSnapshot(5, dict.fromkeys(DEFAULT_DECK, (True, False))))
    model = SimpleNamespace(architecture='ppo256')
    monkeypatch.setattr(train, 'model_sha', lambda _: 'cpu-test')

    def request(_game, program_id, *, seed):
        program = tw_career.calendar().programs[program_id]
        return dict(program_id=program_id, seed=seed, course_set_id=program.course_id,
                    race_instance_id=program.instance_id, player_index=0, horses=[{}, {}])

    def race_receipt(request):
        return dict(request, rank=1, ranks=[1, 2], times=[116., 117.], skill_scaling_diagnostics=[])

    monkeypatch.setattr(native_career, 'build_request', request)
    monkeypatch.setattr(native_career, 'simulate_race', race_receipt)

    release = dict.fromkeys(('descriptor_sha256', 'native_sha256', 'candidate_manifest_sha256',
                             'native_profile', 'data_sha256'), 'cpu-test')
    binding = dict(release, descriptor_path='fixture.json',
                   native_catalog_sha256='cpu-test', engine_revision='cpu-test')

    def terminal_receipt(game):
        assert game.done and not game.failed and game.turn == 78, game.race_results[-1:]
        seconds = 120. - sum(game.display_stats) / 4096
        samples = [dict(seed=seed, raw_seconds=seconds) for seed in train.timing.SEEDS]
        native_input = dict(stats=game.display_stats, skills=[])
        pin = train.digest(train.timing._json(native_input))
        terminal = dict(status='ok', release=release, samples=samples, mean_raw_seconds=seconds,
                        native_input_sha256=pin, learned_skills=list(game.skills), native_skills=[])
        native = dict(status='ok', engine=release, samples=samples, preset={},
                      export=dict(native_input=native_input, native_input_sha256=pin))
        return terminal, native

    monkeypatch.setattr(train.v3, 'terminal', terminal_receipt)

    def options(ep, stop, _space, _model, **_kwargs):
        game, runner = ep.game, train.runner
        if stop.kind == 'turn':
            legal = runner.runner.legal_actions(game)
            if 7 in legal and (game.goal or game.ura_stage or game.fans_estimate < 30_000):
                choices = [7]
            elif 10 in legal:
                choices = [10]
            elif 5 in legal and game.hp < 45:
                choices = [5]
            else:
                choices = [action for action in legal if action < 5] or legal
        elif stop.kind in shop.SHOP_KINDS:
            rows = sorted(game.skill_shop(), key=lambda row: row['name'])
            choices = [shop._choice(game, shop._EXIT[stop.kind], shop._revision(game, stop.kind, rows))]
        elif stop.kind == 'event':
            choices = list(runner.event_runner.event_indices(game))
        else:
            choices = [runner.baseline_choice(ep, stop)]
        observation = dict(stats=game.display_stats, hp=game.hp, mood=game.mood,
                           points=game.skill_pt, conditions=sorted(game.conditions, key=str))
        return [dict(id=str(i), choice=choice, observation=observation)
                for i, choice in enumerate(choices)]

    def decide(_model, kind, options, _stats, rng, **_kwargs):
        return dict(kind=kind, options=options, selected=rng.randrange(len(options)))

    monkeypatch.setattr(train, 'career_options', options)
    monkeypatch.setattr(train, 'decide_neural', decide)
    return model, space, binding


def test_opening_game_and_score_no_deepcopy(monkeypatch, opening, lightweight_rollout):
    model, space, binding = lightweight_rollout
    seed, policy_seed, epoch = 6200, 7300, 'cpu-test-epoch'
    fork_game = train.runner.runner.fork_game
    forks = []

    def spy_fork(game):
        forks.append(full_state_digest(game))
        return fork_game(game)

    compare = finetune._head_to_head

    def check_worker_input(row, release, verification_epoch):
        assert 'opening_game' not in row and row['game'].done
        assert row['timing']['status'] == 'ok'
        compare(row, release, verification_epoch)

    def h2h_receipt(*, player_input, player_input_sha256, descriptor_path,
                    descriptor_sha256, verification_epoch):
        assert train.digest(train.timing._json(player_input)) == player_input_sha256
        assert (descriptor_path, descriptor_sha256, verification_epoch) == (
            binding['descriptor_path'], binding['descriptor_sha256'], epoch)
        return dict(binding, status='ok', player_input_sha256=player_input_sha256)

    monkeypatch.setattr(train.runner.runner, 'fork_game', spy_fork)
    monkeypatch.setattr(finetune, '_head_to_head', check_worker_input)
    monkeypatch.setattr(finetune, 'WORKER', (space, space, model, 'cpu-test'), raising=False)
    monkeypatch.setattr(finetune, 'WORKER_HEAD_TO_HEAD_RELEASE', binding)
    monkeypatch.setattr(jc_auto_reference, 'measure_head_to_head', h2h_receipt)
    job = dict(group='FIXED', seed=seed, policy_seed=policy_seed, deck=DEFAULT_DECK)
    worker_row = finetune.worker_play(job, verification_epoch=epoch)
    assert not forks
    assert not {'game', 'opening_game', 'timing'} & worker_row.keys()
    assert worker_row['head_to_head']['status'] == 'ok'

    public_row = train.play_episode(seed, model, space, deck_mode='fixed',
                                    include_game=True, policy_seed=policy_seed)
    assert list(public_row)[-3:] == ['game', 'opening_game', 'timing']
    expected_opening = full_state_digest(opening(seed))
    assert forks == [expected_opening]
    assert full_state_digest(public_row['opening_game']) == expected_opening
    assert public_row['opening_game'] is not public_row['game']
    assert public_row['opening_game'].rng is not public_row['game'].rng
    assert canonical_value_bytes(public_row['terminal']) == canonical_value_bytes(worker_row['terminal'])

    game = public_row['game']
    snapshot = copy.deepcopy(game)
    career = career_terminal(snapshot)
    breakdown = snapshot.score_breakdown()
    expected = dict(status='ok', cultivation_score=career['known_total'],
                    score_unknown=career['score_unknown'], cultivation_score_evidence=dict(
                        status='exported', **career, ordinary_details=breakdown['ordinary']['details'],
                        unique=breakdown['unique']))
    before, rng, rng_state = game.__dict__.copy(), game.rng, game.rng.getstate()
    state_bytes = _state_bytes(game)

    def reject_copy(*_args, **_kwargs):
        pytest.fail('record_cultivation_score called deepcopy')

    with monkeypatch.context() as patch:
        patch.setattr(copy, 'deepcopy', reject_copy)
        patch.setattr(train, 'deepcopy', reject_copy)
        exported = {'status': 'ok'}
        train.record_cultivation_score(exported, game)
        assert canonical_value_bytes(exported) == canonical_value_bytes(expected)
        assert list(game.__dict__) == list(before)
        assert all(game.__dict__[key] is value for key, value in before.items())
        assert _state_bytes(game) == state_bytes
        assert game.rng is rng and rng.getstate() == rng_state

        def cannot_score(_game):
            raise LookupError('missing score evidence')

        patch.setattr(Practice, 'score_breakdown', cannot_score)
        unavailable = {'status': 'ok'}
        train.record_cultivation_score(unavailable, game)
        assert unavailable == dict(status='ok', cultivation_score_evidence=dict(
            status='unavailable', error_type='LookupError'))
        # The sentinel has no scoring interface and must never be inspected.
        eliminated = {'status': 'eliminated'}
        train.record_cultivation_score(eliminated, object())
        assert eliminated == {'status': 'eliminated'}


@contextmanager
def _legacy_transaction(game):
    rng = game.rng
    state = copy.deepcopy(game.__dict__, {id(rng): rng})
    rng_state = rng.getstate()
    try:
        yield
    except Exception:
        game.__dict__.clear()
        game.__dict__.update(state)
        rng.setstate(rng_state)
        raise


@pytest.mark.parametrize('seed', range(6200, 6210))
def test_tx_guard_10_seeds_bit_exact_lightweight(monkeypatch, lightweight_rollout, seed):
    model, space, _ = lightweight_rollout

    def run():
        row = train._play(seed, model, space, deck_mode='fixed', include_game=True,
                          policy_seed=seed + 1100, checkpoint_sha='cpu-test')
        game = row['game']
        assert game.done and not game.failed and game.turn == 78
        assert game.race_results[-1]['key'] == 'ura_final'
        assert row['terminal']['status'] == 'ok'
        assert row['terminal']['cultivation_score_evidence']['status'] == 'exported'
        return (canonical_value_bytes(row['trace']),
                canonical_value_bytes((row['terminal_reward'], game.score_breakdown(),
                                       game.log, game.evolution_history)),
                full_state_digest(game))

    with monkeypatch.context() as patch:
        patch.setattr(Practice, '_transaction_guard', _legacy_transaction)
        expected = run()
    assert run() == expected


def _state_bytes(game):
    return canonical_value_bytes({key: value for key, value in vars(game).items() if key != 'rng'})


def _assert_rollback(game, keys, state, rng, rng_state, log):
    assert list(vars(game)) == keys
    assert _state_bytes(game) == state
    assert game.rng is rng and rng.getstate() == rng_state
    assert game.log is log and game._test_alias['ref'] is log
    assert game._test_alias['goal'] is game.goal_results[0]


def _rollback_snapshot(game):
    return list(vars(game)), _state_bytes(game), game.rng, game.rng.getstate(), game.log


@pytest.mark.parametrize('entry', ['event', 'clinic', 'step', 'nested'])
def test_tx_guard_rollback_full_fidelity_and_log_alias(monkeypatch, opening, entry):
    game = opening(62)
    game.pending_events.clear()
    game.conditions.add('懒散')
    game.race_results.append({'rank': 1})
    game.ending_records.append({'event': 'example'})
    game.evolution_history['example'] = {'steps': [{'score': -0.0}]}
    game._test_alias = {'ref': game.log, 'goal': game.goal_results[0]}
    before = _rollback_snapshot(game)
    raised = RuntimeError('outer failure')

    def mutate(game):
        game.goal_results[0].update(status='changed')
        game.race_results[0].update(rank=18)
        game.ending_records[0].update(event='changed')
        game.evolution_history['example']['steps'][0]['score'] = +0.0
        game.clinic_practice['history'].append({'turn': -1})
        game._reporter_provenance['changes'].append({'invalid': True})
        game.conditions.add('temporary')
        game._new_test_key = True
        del game.mood
        game.log.append('appended')
        game.log = ['rebound']
        game.rng.random()
        game.rng = Random(100)

    def fail(game, *_args, **_kwargs):
        mutate(game)
        raise raised

    with pytest.raises(RuntimeError) as exc:
        if entry == 'event':
            monkeypatch.setattr(Practice, '_resolve_event_impl', fail)
            game._resolve_event(0, 'test')
        elif entry == 'clinic':
            monkeypatch.setattr(Practice, '_post_action', fail)
            game.clinic_visit('懒散')
        elif entry == 'step':
            monkeypatch.setattr(Practice, '_step_impl', fail)
            game.step(5)
        else:
            inner_error = RuntimeError('inner failure')

            def nested(game, *_args, **_kwargs):
                game.log.append('outer append')
                inner_before = _rollback_snapshot(game)
                with pytest.raises(RuntimeError) as inner_exc:
                    with game._transaction_guard():
                        mutate(game)
                        raise inner_error
                assert inner_exc.value is inner_error
                _assert_rollback(game, *inner_before)
                with game._transaction_guard():
                    mutate(game)
                assert game.log == ['rebound']
                raise raised

            monkeypatch.setattr(Practice, '_step_impl', nested)
            game.step(5)

    assert exc.value is raised
    _assert_rollback(game, *before)


@pytest.mark.parametrize('log_present', [False, True])
def test_tx_guard_missing_or_non_list_log_uses_full_snapshot(log_present):
    game = Practice.__new__(Practice)
    value = {'history': [-0.0]}
    if log_present:
        game.log = value
    game.rng = Random(62)
    game.extra = value
    keys, state = list(vars(game)), _state_bytes(game)
    rng, rng_state = game.rng, game.rng.getstate()
    with pytest.raises(RuntimeError, match='rollback'):
        with game._transaction_guard():
            game.extra['history'][0] = +0.0
            game.log = ['rebound']
            game.rng.random()
            raise RuntimeError('rollback')
    assert list(vars(game)) == keys and _state_bytes(game) == state
    assert game.rng is rng and rng.getstate() == rng_state
    if log_present:
        assert game.log is game.extra
