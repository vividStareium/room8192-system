"""CPU regressions for the resident trainer's model, Adam and RL-state boundary."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import wraps
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import finetune_jc_ppo256 as fine
import train_jc_room_auto as auto
from practice_room.advisor import jc_opt_profiles, jc_ppo_deep as deep, jc_rollout_inference as rollout
from practice_room.advisor.jc_popart import (
    RL_STATE_DATA_KEYS, RL_STATE_KEYS, PopArtState, build_rl_state, popart_state_sha256,
    rl_state_digest, validate_rl_state,
)
from practice_room.japan_cup import jc_training_release
from test_r3_phase_a_io_transfer import checkpoint_inputs


ROUND = 1157
SEED = 1001
STEPS = 2
SHA = 'a' * 64
OTHER_SHA = 'b' * 64


def redigest(state, **changes):
    updated = dict(state, **changes)
    updated['state_sha256'] = rl_state_digest(updated)
    return updated


@pytest.fixture
def room(tmp_path, monkeypatch):
    """Run real collection manifests, NPZ I/O, trainer receipts and coordinator commits."""
    for key in (jc_opt_profiles.PRESET_ENV, 'UMA_PPO_BIMODAL_SCHEDULE', 'UMA_PPO_BIMODAL_BLEND_ALPHA',
                'UMA_ASYNC_CHECKPOINT', 'UMA_ROLLOUT_ASYNC_ARCHIVE', 'UMA_PERSISTENT_WORKERS'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('UMA_PPO_POPART', '0')
    for name in ('temp', 'work', 'checkpoints'):
        (tmp_path / name).mkdir()
    for name in ('acl', 'verify_freeze', 'verify_continuation', 'show_round'):
        monkeypatch.setattr(auto, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(auto, 'IS_LINUX', True)
    monkeypatch.setattr(auto, 'archive_boundary', lambda *_: {})
    monkeypatch.setattr(auto, 'check_disk_space', lambda *_: (dict(work=100 * auto.GIB, checkpoint=100 * auto.GIB),
                                                              dict(work=2 * auto.GIB)))
    monkeypatch.setattr(fine, 'ppo_episodes', lambda *_: [])
    monkeypatch.setattr(fine, 'summary', lambda *_: {})
    monkeypatch.setattr(fine, 'OPTIMIZER', dict(fine.OPTIMIZER, **auto.OPTIMIZER_OVERRIDES))
    model, adam = checkpoint_inputs()
    path = tmp_path / 'checkpoints' / f'round-{ROUND:06d}-checkpoint.npz'
    current = dict(path=str(path), sha256=deep.save_model(model, path, adam_state=adam))
    release = dict(descriptor_path=str(tmp_path / 'release.json'), descriptor_sha256=SHA)
    release_binding = dict(release, no_rival=True, native_sha256=SHA, candidate_manifest_sha256=SHA, data_sha256={})
    monkeypatch.setattr(jc_training_release, 'prepare', lambda: release_binding)
    monkeypatch.setattr(jc_training_release, 'validate_expected', lambda *_: None)
    monkeypatch.setattr(jc_training_release, 'worker_binding',
                        lambda *_: SimpleNamespace(assets=SimpleNamespace(release_id='test')))
    monkeypatch.setattr(auto, 'release_assets', lambda *_: SimpleNamespace(
        descriptor_sha256=SHA, exe_sha256=SHA, manifest_sha256=SHA, data_sha256={}))
    config = dict(runtime=sys.executable, update_device='cuda:0', gpu_rollout=True, skip_luna=True,
                  train_preferred_score=True, episodes_per_batch=1, workers=1, gpu_option_batch=None,
                  train_seed_start=SEED, train_seed_end=SEED + 100, holdout_seeds=[1, 2],
                  optimizer_overrides=auto.OPTIMIZER_OVERRIDES, min_free_bytes=2 * auto.GIB,
                  checkpoint_root=str(tmp_path / 'checkpoints'))
    previous_report = tmp_path / 'previous-report.json'
    auto.atomic_json_fsync(previous_report, {})
    state = dict(config=config, release=release, current=current, rounds_completed=ROUND, next_seed=SEED,
                 pending=None, status='ready', report=auto.artifact(previous_report), storage={}, resident_curve=[])
    initial = build_rl_state(round_id=ROUND, objective_version=fine.LEGACY_RACE_OBJECTIVE,
                             popart_state=PopArtState(mu=1.5, sigma=2.0, nu=6.25, beta=0.25, updates=1),
                             bimodal_schedule=None, aux_weight_schedule=None,
                             source_parameter_sha256=deep.parameter_sha(model),
                             source_checkpoint_file_sha256=current['sha256'],
                             source_adam_iteration=adam['adam_iteration'].item())
    auto.save_state(tmp_path, state)

    update_inputs, server_rounds = [], []

    def update(policy, episodes, *, persist_adam, adam_state, popart_state=None, **kwargs):
        assert persist_adam
        update_inputs.append((adam_state['adam_iteration'].item(), popart_state_sha256(popart_state)))
        params = {**policy.params, 'value_w': policy.params['value_w'].copy(),
                  'value_bias': policy.params['value_bias'].copy()}
        stats = dict(steps=STEPS)
        if popart_state is not None:
            next_popart = PopArtState.from_dict(popart_state.to_dict())
            next_popart.update_and_rescale([7, 11], params['value_w'], params['value_bias'])
            stats['popart'] = dict(state=next_popart.to_dict())
        params['value_bias'] += 0.25
        return policy.with_params(params), stats, dict(
            adam_state, adam_iteration=np.asarray(adam_state['adam_iteration'] + STEPS))

    device = dict(backend='cuda', dtype='float32', cpu_fallback=False)
    backend = SimpleNamespace(__file__=fine.core.__file__, device_info=lambda _: device, update=Mock(side_effect=update))
    update_info = dict(device, requested='cuda:0', implementation='torch', source_sha256=SHA)
    monkeypatch.setattr(fine, 'resolve_update', lambda *_: (backend, 'cuda:0', update_info))
    rollout_config = replace(rollout.resolve_config({'ROOM256_GPU_ROLLOUT': '0'}),
                             enabled=True, mode='cuda', backend='cuda', device='cuda:0')
    monkeypatch.setattr(fine, 'resolve_rollout_inference', lambda _: (rollout_config, rollout_config.info()))

    class Server:
        def __init__(self, model, config, *, checkpoint_sha, round_id=None, **kwargs):
            self.activate_round(model, config, checkpoint_sha=checkpoint_sha, round_id=round_id)

        def activate_round(self, model, config, *, checkpoint_sha, round_id):
            assert checkpoint_sha == deep.parameter_sha(model)
            server_rounds.append((round_id, popart_state_sha256(config.popart_state)))

        def worker_endpoint(self):
            return None

        def telemetry(self):
            return dict(clean_shutdown=True, round_drained=True, engine_released=True, cpu_fallback=False, errors=0,
                        device='cuda:0', dtype='float32', total_requests=1, total_batches=1, mean_batch_decisions=1,
                        max_batch_decisions=1, max_batch_options=1, multi_episode_batches=0,
                        server_forward_seconds=0, server_pack_seconds=0, server_queue_wait_seconds=0)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def start(self):
            pass

        def release_engine(self):
            pass

        def close(self):
            pass

    def play(job, **kwargs):
        return dict(job=job, trace=[], terminal=dict(status='failed'), player_seconds=0)

    def group(_executor, jobs, **_):
        return [(index, play(job)) for index, job, _ in jobs]

    monkeypatch.setattr(rollout, 'BatchedRolloutServer', Server)
    monkeypatch.setattr(fine, 'ProcessPoolExecutor', lambda **_: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(fine, 'worker_play', play)
    monkeypatch.setattr(fine, '_grouped_rollout_results', group)
    monkeypatch.setattr(auto, 'preferred_training_score', lambda _, report: dict(
        manifest_sha256=report['batches'][0]['rollout']['manifest_sha256'], mean_raw_seconds=90.0,
        reference_mean_raw_seconds=91.0, selected_count=1, eligible_count=1))

    def train(name, *, checkpoint=path, incoming=None, resident=(None, None, None), number=ROUND + 1, flags=()):
        output = tmp_path / name
        args = fine.arguments(['--checkpoint', str(checkpoint), '--output-dir', str(output),
                               '--architecture', model.architecture,
                               '--update-device', 'cuda:0', '--workers', '1', '--seed', str(SEED),
                               '--episodes-per-batch', '1', '--validation-seeds', '0',
                               '--training-head-to-head', *flags])
        return fine.run(args, resident=resident, incoming_rl_state=incoming, training_round_id=number,
                        score_resident_rollout=auto.preferred_training_score)

    return SimpleNamespace(root=tmp_path, state=state, initial=initial, train=train, model=model, adam=adam,
                           backend=backend, update_inputs=update_inputs, server_rounds=server_rounds)


def assert_committed(root, number):
    state = auto.read_json(root / 'state.json')
    checkpoint = Path(state['current']['path'])
    round_report = auto.read_json(state['report']['path'])
    success = auto.read_json(round_report['trainer_success']['path'])
    report_path = Path(success['report']['path'])
    model, adam = deep.load_model(checkpoint, with_adam=True)
    iteration = adam['adam_iteration'].item()
    sealed = validate_rl_state(state['rl_state'], expected_round_id=number, expected_adam_iteration=iteration,
                               expected_parameter_sha256=deep.parameter_sha(model),
                               expected_file_sha256=fine.checkpoint_sha(checkpoint))
    assert state['rounds_completed'] == round_report['training_round_id'] == number
    assert state['source_adam_iteration'] == iteration
    assert auto.read_json(report_path.with_name('rl_state.json')) == sealed
    for record in (round_report, success, auto.read_json(report_path),
                   auto.read_json(report_path.with_name('freeze.json')),
                   auto.read_json(report_path.parent / 'batch-0001/update.json')):
        assert record['rl_state'] == sealed
        assert record['rl_state_sha256'] == sealed['state_sha256']
        assert record['source_adam_iteration'] == iteration
        assert record['checkpoint_sha256'] == state['current']['sha256'] == sealed['source_checkpoint_file_sha256']
        assert record['checkpoint_parameter_sha256'] == sealed['source_parameter_sha256']
    return state


def test_rl_state_schema_digest_and_round_id_alignment(room, monkeypatch):
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    state = room.initial
    assert len(RL_STATE_KEYS) == len(state) == 10
    assert set(state) == set(RL_STATE_KEYS)
    wire = json.dumps({key: state[key] for key in RL_STATE_DATA_KEYS},
                      sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    assert state['state_sha256'] == hashlib.sha256(wire).hexdigest()
    mutations = dict(schema='other', round_id=ROUND + 2, objective_version='other', popart_state=None,
                     bimodal_schedule={}, aux_weight_schedule={}, source_parameter_sha256=SHA,
                     source_checkpoint_file_sha256=OTHER_SHA, source_adam_iteration=8)
    assert set(mutations) == set(RL_STATE_DATA_KEYS)
    for key, changed in mutations.items():
        with pytest.raises(ValueError):
            validate_rl_state(dict(state, **{key: changed}))
        with pytest.raises(ValueError):
            validate_rl_state({k: v for k, v in state.items() if k != key})
    with pytest.raises(ValueError):
        validate_rl_state(dict(state, extra=True))
    assert popart_state_sha256(PopArtState.from_dict(state['popart_state'])) == popart_state_sha256(state['popart_state'])
    candidate = room.train('aligned', incoming=state)
    manifest = candidate.report['batches'][0]['rollout']
    assert state['round_id'] + 1 == manifest['training_round_id'] == candidate.report['training_round_id']
    assert candidate.report['training_round_id'] == candidate.rl_state['round_id'] == ROUND + 1
    assert manifest['checkpoint_sha256'] == manifest['checkpoint_parameter_sha256'] == state['source_parameter_sha256']
    assert manifest['checkpoint_file_sha256'] == state['source_checkpoint_file_sha256']
    assert manifest['rollout_inference']['popart_state_sha256'] == popart_state_sha256(state['popart_state'])
    assert room.update_inputs == [(state['source_adam_iteration'], popart_state_sha256(state['popart_state']))]


@pytest.mark.parametrize('field', ['training_round_id', 'popart_state_sha256', 'checkpoint_parameter_sha256',
                                   'checkpoint_file_sha256'])
def test_rollout_update_popart_sha_mismatch_fails_closed(room, monkeypatch, field):
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    collect = fine.collect

    @wraps(collect)
    def tamper(*args, **kwargs):
        rows, manifest = collect(*args, **kwargs)
        if field == 'popart_state_sha256':
            manifest['rollout_inference'][field] = OTHER_SHA
        else:
            manifest[field] = ROUND if field == 'training_round_id' else OTHER_SHA
        return rows, manifest

    monkeypatch.setattr(fine, 'collect', tamper)
    with pytest.raises(ValueError, match=field):
        room.train('tampered', incoming=room.initial)
    room.backend.update.assert_not_called()


def test_seal_rejects_tampered_source_checkpoint_file_sha256(room):
    candidate = room.train('bad-parent', incoming=room.initial)
    candidate.frozen['rl_state']['incoming'] = redigest(room.initial, source_checkpoint_file_sha256=OTHER_SHA)
    with pytest.raises(ValueError, match='source_checkpoint_file_sha256'):
        candidate.seal()
    assert not (candidate.output / 'rl_state.json').exists()

    candidate = room.train('bad-child', incoming=room.initial)
    candidate.rl_state = redigest(candidate.rl_state, source_checkpoint_file_sha256=OTHER_SHA)
    with pytest.raises(ValueError, match='source_checkpoint_file_sha256'):
        candidate.seal()


def test_legacy_state_compat_vs_popart_fail_closed_and_init_flag(room, monkeypatch):
    legacy = room.train('legacy')
    committed = validate_rl_state(legacy.frozen['rl_state']['incoming'])
    assert committed['round_id'] == ROUND
    assert committed['source_parameter_sha256'] == room.initial['source_parameter_sha256']
    assert committed['source_checkpoint_file_sha256'] == room.state['current']['sha256']
    assert committed['source_adam_iteration'] == room.initial['source_adam_iteration']
    assert all(committed[field] is None for field in ('popart_state', 'bimodal_schedule', 'aux_weight_schedule'))
    for field in ('round_id', 'source_parameter_sha256', 'source_checkpoint_file_sha256', 'source_adam_iteration'):
        with pytest.raises(ValueError):
            validate_rl_state(redigest(committed, **{field: None}))
        with pytest.raises(ValueError):
            validate_rl_state({key: value for key, value in committed.items() if key != field})
    weights_only = room.root / 'weights-only.npz'
    deep.save_model(room.model, weights_only)
    with pytest.raises(ValueError, match='source_adam_iteration'):
        room.train('no-adam', checkpoint=weights_only)
    with monkeypatch.context() as bad_parameters:
        bad_parameters.setattr(fine, 'parameter_sha', lambda *_: None)
        with pytest.raises(ValueError, match='source_parameter_sha256'):
            room.train('no-parameter-sha')
    with pytest.raises(RuntimeError, match='parent round_id'):
        auto.run_resident_rounds(room.root, dict(room.state, rounds_completed=None), 1, 60)
    for key in ('UMA_PPO_POPART', 'UMA_PPO_BIMODAL_SCHEDULE'):
        with monkeypatch.context() as mode:
            mode.setenv(key, '1')
            with pytest.raises(RuntimeError, match=r'Legacy state lacks rl_state.*--init-rl-state'):
                room.train('requires-init')
    with monkeypatch.context() as schedule:
        schedule.setenv('UMA_PPO_BIMODAL_SCHEDULE', '1')
        candidate = room.train('schedule-init', flags=('--init-rl-state',))
        candidate.seal()
        migrated = candidate.report['rl_state_migration']['parent_rl_state']
        assert migrated['popart_state'] == PopArtState().to_dict()
        assert migrated['bimodal_schedule']['rounds_observed'] == 0
        assert candidate.rl_state['bimodal_schedule'] == migrated['bimodal_schedule']
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    state = auto.run_resident_rounds(room.root, room.state, 2, 60, init_rl_state=True)
    assert state == assert_committed(room.root, ROUND + 2)
    result = auto.read_json(state['report']['path'])
    receipt = result['rl_state_migration']
    assert receipt['parent_rl_state'] == redigest(committed, popart_state=PopArtState().to_dict())
    trainer = auto.read_json(auto.read_json(result['trainer_success']['path'])['report']['path'])
    assert trainer['rl_state_migration'] == receipt

    speed = jc_opt_profiles.resolve_opt_profile('ada24g_speed', environ={}).env
    balanced = jc_opt_profiles.resolve_opt_profile('ada24g_balanced', environ={}).env
    assert balanced == dict(speed, UMA_OPT_PRESET='ada24g_balanced', UMA_PPO_RL_STABILITY='1',
                            UMA_PPO_FAIL_HEAD_COEF='0.25', UMA_PPO_COND_VALUE_COEF='0.5')
    assert balanced['UMA_PPO_POPART'] == '0'


def test_two_round_in_memory_transient_resident_and_process_restart(room, monkeypatch):
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    monkeypatch.setenv('UMA_PERSISTENT_WORKERS', '1')
    monkeypatch.setenv('UMA_ASYNC_CHECKPOINT', '1')
    state = dict(room.state, rl_state=room.initial)
    auto.save_state(room.root, state)
    candidates = []
    trainer = auto.trainer_child

    def observe(*args, **kwargs):
        assert auto.read_json(room.root / 'state.json')['rl_state'] == state['rl_state']
        if candidates:
            assert kwargs['resident'][3] is candidates[-1].rl_state
            assert kwargs['resident'][0] is candidates[-1].child
        candidate = trainer(*args, **kwargs)
        assert candidate.rl_state['source_checkpoint_file_sha256'] is None
        candidates.append(candidate)
        return candidate

    with monkeypatch.context() as patch:
        patch.setattr(auto, 'trainer_child', observe)
        auto.run_resident_rounds(room.root, state, 2, 60)
    first, second = candidates
    start_clock = room.initial['source_adam_iteration']
    assert [candidate.rl_state['source_adam_iteration'] for candidate in candidates] == [
        start_clock + STEPS, start_clock + 2 * STEPS]
    assert room.server_rounds == [(1, popart_state_sha256(room.initial['popart_state'])),
                                  (2, popart_state_sha256(first.rl_state['popart_state']))]
    assert second.report['batches'][0]['rollout']['checkpoint_file_sha256'] is None
    assert second.report['batches'][0]['rollout']['checkpoint_parameter_sha256'] == first.rl_state['source_parameter_sha256']
    restored = assert_committed(room.root, ROUND + 2)
    assert restored['rl_state']['state_sha256'] != second.rl_state['state_sha256']
    assert restored['rl_state']['popart_state'] == second.rl_state['popart_state']
    with pytest.raises(ValueError, match='source_checkpoint_file_sha256'):
        auto.save_state(room.root, dict(restored, rl_state=second.rl_state))
    assert auto.read_json(room.root / 'state.json') == restored
    with pytest.raises(ValueError, match='source_checkpoint_file_sha256'):
        room.train('fileless-restart', checkpoint=Path(restored['current']['path']), incoming=second.rl_state)

    auto.run_resident_rounds(room.root, restored, 1, 60)
    assert room.update_inputs[-1] == (start_clock + 2 * STEPS, popart_state_sha256(restored['rl_state']['popart_state']))
    assert assert_committed(room.root, ROUND + 3)['source_adam_iteration'] == start_clock + 3 * STEPS


class SimulatedCrash(BaseException):
    pass


@pytest.mark.parametrize('boundary', [1, 2, 3, 4, 5])
def test_crash_injection_five_boundaries(room, monkeypatch, boundary):
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    old = dict(room.state, rl_state=room.initial)
    auto.save_state(room.root, old)
    candidate = room.train('crash', incoming=room.initial)
    writes = []
    publish = fine.publish_large_checkpoint
    atomic_write = auto.atomic_json_fsync

    def checkpoint_written(*args, **kwargs):
        publish(*args, **kwargs)
        writes.append('checkpoint.npz')
        if boundary == 1:
            raise SimulatedCrash

    def write(path, payload):
        if path.name == 'state.json' and boundary == 4:
            raise SimulatedCrash
        atomic_write(path, payload)
        writes.append(path.name)
        if (path.name, boundary) in {('rl_state.json', 2), ('report.json', 3), ('state.json', 5)}:
            raise SimulatedCrash

    monkeypatch.setattr(fine, 'publish_large_checkpoint', checkpoint_written)
    monkeypatch.setattr(fine, 'atomic_json_fsync', write)
    monkeypatch.setattr(auto, 'atomic_json_fsync', write)
    with pytest.raises(SimulatedCrash):
        auto.commit_resident_round(room.root, old, candidate, ROUND + 1, SEED, dict(wall_seconds=0),
                                   {}, [], 'ready')
    sequence = ['checkpoint.npz', 'rl_state.json', 'freeze.json', 'update.json', 'report.json',
                'trainer-success.json', 'round-report.json', 'state.json']
    assert writes == sequence[:{1: 1, 2: 2, 3: 5, 4: 7, 5: 8}[boundary]]
    if boundary < 5:
        assert auto.read_json(room.root / 'state.json') == old
        auto.verify_artifact(old['current'])
        assert auto.inspect_room_npz(old['current']['path'])['adam_iteration'] == old['rl_state']['source_adam_iteration']
    else:
        assert assert_committed(room.root, ROUND + 1)['source_adam_iteration'] == room.initial['source_adam_iteration'] + STEPS
