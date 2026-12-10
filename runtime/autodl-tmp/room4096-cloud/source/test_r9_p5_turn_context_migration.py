"""CPU acceptance tests for the explicit same-round turn-context migration."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import train_jc_room_auto as auto
from practice_room.advisor import jc_ppo_deep as deep, jc_rollout_inference as rollout
from train_jc_room_auto import archive_boundary
from test_r7_p4_resident_rl_state import ROUND, STEPS, assert_committed, room


@pytest.fixture
def migration_room(room):
    state = room.state
    parent = dict(state['current'])
    output = room.root / 'work' / 'historical'
    output.mkdir()
    report = output / 'report.json'
    freeze = output / 'freeze.json'
    success = output / 'trainer-success.json'
    round_report = output / 'round-report.json'
    for path in (report, freeze):
        auto.atomic_json_fsync(path, {})
    # The pre-split trainer path is historical. The current flat checkpoint
    # has the same bytes and was already verified by the standard coordinator.
    original = dict(parent, path=str(output / 'train' / 'checkpoint.npz'))
    auto.atomic_json_fsync(success, dict(checkpoint=original, exit_code=0, report=auto.artifact(report),
                                       freeze=auto.artifact(freeze), rl_state_sha256=room.initial['state_sha256']))
    auto.atomic_json_fsync(round_report, dict(round=ROUND, trainer_success=auto.artifact(success)))
    state.update(schema=auto.SCHEMA, baseline=None, best=None, previous=None,
                 current=dict(parent, evaluation=auto.artifact(report)), report=auto.artifact(round_report),
                 rl_state=room.initial, source_adam_iteration=room.initial['source_adam_iteration'])
    state['config']['trial_root'] = str(room.root)
    auto.save_state(room.root, state)
    room.parent = Path(parent['path'])
    room.success = success
    room.base = room.parent.parent
    room.state_path = room.root / 'state.json'
    return room


@pytest.fixture
def system(migration_room, monkeypatch):
    path = auto.REPO.parents[2] / 'system-room' / 'system_room.py'
    spec = importlib.util.spec_from_file_location('r9_p5_system_room', path)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    wrapper.SYSTEM = migration_room.root
    wrapper.ROOM = migration_room.root
    wrapper.STATE = migration_room.state_path
    coordinator = SimpleNamespace(**vars(auto))

    def inspect_tiny_checkpoint(path):
        info = auto.inspect_room_npz(path)
        assert info['metadata']['architecture'] == deep.ROOM_ARCHITECTURE
        return dict(info, metadata=dict(info['metadata'], architecture=deep.ROOM8192_ARCHITECTURE))

    # Only the wrapper's production architecture allowlist sees the stand-in.
    # The shared verifier still decodes and hashes the real tiny Room256 NPZ.
    coordinator.inspect_room_npz = inspect_tiny_checkpoint
    wrapper.import_coordinator = lambda: coordinator
    return SimpleNamespace(wrapper=wrapper, coordinator=coordinator,
                           verify=wrapper.install_system_only_checks(coordinator))


def load_migrated(room):
    state = auto.read_json(room.state_path)
    return state, auto.read_json(state['migration']['path'])


def test_standard_coordinator_migration_and_verify(migration_room):
    room = migration_room
    for role in ('baseline', 'best', 'previous'):
        room.state[role] = dict(room.state['current'])
    auto.save_state(room.root, room.state)
    historical = {path: path.read_bytes() for path in (room.parent, room.success, Path(room.state['report']['path']))}
    assert auto.main(['--root', str(room.root), '--migrate-turn-context', '--migration-seed', '17']) == 0
    state, receipt = load_migrated(room)
    auto.verify_committed_artifacts(state)
    assert receipt['seed'] == 17
    assert receipt['trainer_receipt'] == auto.artifact(room.success)
    assert receipt['parent_rl_state_sha256'] == room.initial['state_sha256']
    assert state['current']['evaluation'] is None and state['current']['measurement_status'] == 'unmeasured'
    assert {key: value for key, value in state.items() if key not in ('current', 'rl_state', 'migration')} == {
        key: value for key, value in room.state.items() if key not in ('current', 'rl_state')}
    changed = {key for key in room.initial if room.initial[key] != state['rl_state'][key]}
    assert changed == {'source_parameter_sha256', 'source_checkpoint_file_sha256', 'state_sha256'}
    assert all(path.read_bytes() == raw for path, raw in historical.items())
    model, adam = deep.load_model(state['current']['path'], with_adam=True)
    assert model.turn_context
    assert adam['adam_iteration'].item() == room.adam['adam_iteration'].item()
    np.testing.assert_array_equal(adam['adam_branch_times'], [*room.adam['adam_branch_times'], 0])


def test_system_room_wrapper_executes_shared_verifier(migration_room, system, monkeypatch):
    room = migration_room
    # Exercise the deployed entry's legacy case, including fail-closed PopArt
    # and schedules before any migration generation is allocated.
    legacy = dict(room.state)
    legacy.pop('rl_state')
    auto.save_state(room.root, legacy)
    argv = ['system_room.py', 'migrate-turn-context', '--seed', '19']
    monkeypatch.setattr(sys, 'argv', argv)
    with monkeypatch.context() as patch:
        patch.setenv('UMA_PPO_POPART', '1')
        with pytest.raises(RuntimeError, match='Legacy.*PopArt'):
            system.wrapper.main()
    with monkeypatch.context() as patch:
        patch.setenv('UMA_PPO_BIMODAL_SCHEDULE', '1')
        with pytest.raises(RuntimeError, match='Legacy.*schedules'):
            system.wrapper.main()
    assert list(room.base.iterdir()) == [room.parent]
    assert auto.read_json(room.state_path) == legacy
    assert system.wrapper.main() == 0
    state, receipt = load_migrated(room)
    assert receipt['trainer_receipt'] == auto.artifact(room.parent)
    assert receipt['seed'] == 19
    assert all(state['rl_state'][name] is None for name in ('popart_state', 'bimodal_schedule', 'aux_weight_schedule'))
    assert receipt['parent_rl_state_sha256'] == auto._rebind_rl_state(state['rl_state'], receipt['parent'])['state_sha256']
    spy = Mock(wraps=auto.verify_migration_binding)
    monkeypatch.setattr(system.coordinator, 'verify_migration_binding', spy)
    assert system.verify(state) == (None, None)
    spy.assert_called_once_with(state, checkpoint_root=room.base)
    with pytest.raises(RuntimeError, match='next_seed'):
        system.verify(dict(state, next_seed=state['next_seed'] + 1))


@pytest.mark.parametrize('field', ['receipt', 'child_file', 'parent_file', 'child_sha', 'parent_sha',
                                   'child_parameter', 'parent_parameter', 'rl_state', 'parent_rl_state',
                                   'round', 'next_seed', 'trainer_receipt', 'iteration'])
def test_tampering_rejected_by_both_entrypoints(migration_room, system, field):
    room = migration_room
    auto.publish_turn_context_migration(room.root)
    state, receipt = load_migrated(room)
    for verify in (auto.verify_committed_artifacts, system.verify):
        verify(state)
    receipt_path = Path(state['migration']['path'])
    if field == 'receipt':
        receipt_path.write_bytes(receipt_path.read_bytes() + b' ')
    elif field in ('child_file', 'parent_file'):
        path = Path(receipt[field.split('_')[0]]['path'])
        with path.open('ab') as file:
            file.write(b'changed')
    elif field == 'rl_state':
        state['rl_state']['state_sha256'] = 'b' * 64
    else:
        if field in ('child_sha', 'parent_sha', 'child_parameter', 'parent_parameter'):
            role, kind = field.split('_')
            receipt[role]['file_sha256' if kind == 'sha' else 'parameter_sha256'] = 'b' * 64
        elif field == 'parent_rl_state':
            receipt['parent_rl_state_sha256'] = 'b' * 64
        elif field == 'trainer_receipt':
            receipt['trainer_receipt']['sha256'] = 'b' * 64
        else:
            key = 'source_adam_iteration' if field == 'iteration' else field
            receipt[key] += 1
        auto.atomic_json_fsync(receipt_path, receipt)
        state['migration'] = auto.artifact(receipt_path)
    for verify in (auto.verify_committed_artifacts, system.verify):
        with pytest.raises((RuntimeError, ValueError)):
            verify(state)


def test_concurrent_writer_lock_and_pending_round_rejected(migration_room):
    room = migration_room
    before = room.state_path.read_bytes()
    with auto.writer_lock(room.root):
        with pytest.raises(RuntimeError, match='writer is active'):
            auto.publish_turn_context_migration(room.root)
    assert room.state_path.read_bytes() == before
    pending = dict(room.state, pending={'round': ROUND + 1})
    auto.save_state(room.root, pending)
    before = room.state_path.read_bytes()
    with pytest.raises(RuntimeError, match='round is pending'):
        auto.publish_turn_context_migration(room.root)
    assert room.state_path.read_bytes() == before
    assert list(room.base.iterdir()) == [room.parent]


@pytest.mark.parametrize('fault', ['checkpoint', 'receipt', 'before_replace', 'after_replace'])
def test_crash_injection_before_and_after_checkpoint_receipt_state_replace(migration_room, system, monkeypatch, fault):
    room = migration_room
    old = room.state_path.read_bytes()
    parent = room.parent.read_bytes()
    save_model, write, replace, sync = deep.save_model, auto.atomic_json_fsync, auto.os.replace, auto._sync_checkpoint_dir
    events = []

    def checkpoint(*args, **kwargs):
        result = save_model(*args, **kwargs)
        events.append('checkpoint')
        if fault == 'checkpoint':
            raise OSError(fault)
        return result

    def receipt(path, payload):
        write(path, payload)
        if path.name == 'migration.json':
            events.append('receipt')
            if fault == 'receipt':
                raise OSError(fault)

    def state_replace(source, destination):
        if destination == room.state_path:
            events.append('before_replace')
            if fault == 'before_replace':
                raise OSError(fault)
        replace(source, destination)

    def sync_dir(path):
        events.append(path.name)
        if path == room.root and fault == 'after_replace':
            raise OSError(fault)
        sync(path)

    with monkeypatch.context() as patch:
        patch.setattr(deep, 'save_model', checkpoint)
        patch.setattr(auto, 'atomic_json_fsync', receipt)
        patch.setattr(auto.os, 'replace', state_replace)
        patch.setattr(auto, '_sync_checkpoint_dir', sync_dir)
        with pytest.raises(OSError, match=fault):
            auto.publish_turn_context_migration(room.root)
    orphan, = room.base.glob('*-migrate-turn-context-*')
    assert room.parent.read_bytes() == parent
    loaded = auto.read_json(room.state_path)
    auto.verify_committed_artifacts(loaded)
    system.verify(loaded)
    if fault == 'after_replace':
        assert events == ['checkpoint', 'receipt', orphan.name, room.base.name, 'before_replace', room.root.name]
        assert Path(loaded['current']['path']).parent == orphan
        assert 'migration' in loaded and old != room.state_path.read_bytes()
    else:
        assert old == room.state_path.read_bytes()
        assert loaded == room.state
        retry = auto.publish_turn_context_migration(room.root)
        assert Path(retry['current']['path']).parent != orphan
        assert (orphan / 'checkpoint.npz').is_file()


@pytest.mark.parametrize('mode', ['resident', 'nonresident'])
def test_post_migration_two_normal_rounds_and_restart(migration_room, system, monkeypatch, mode):
    room = migration_room
    state = auto.publish_turn_context_migration(room.root)
    writes = []
    save = auto.save_state

    def observe(root, next_state):
        writes.append(deepcopy(next_state))
        save(root, next_state)

    monkeypatch.setattr(auto, 'save_state', observe)
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    if mode == 'nonresident':
        monkeypatch.setattr(auto, '_enable_linux_pdeathsig', lambda *_: None)
        server = rollout.BatchedRolloutServer

        class FileBackedServer(server):
            def activate_round(self, model, config, *, checkpoint_sha, round_id):
                # Non-resident collection identifies the weights-only start file by file SHA.
                super().activate_round(model, config, checkpoint_sha=deep.parameter_sha(model), round_id=round_id)

        monkeypatch.setattr(rollout, 'BatchedRolloutServer', FileBackedServer)
        update = room.backend.update.side_effect

        def update_with_diagnostics(*args, **kwargs):
            model, stats, adam = update(*args, **kwargs)
            return model, dict(stats, actor_head_delta={}), adam

        room.backend.update.side_effect = update_with_diagnostics

        def subprocess(command, *, env, **_):
            with auto.hook_environment(env):
                auto.trainer_child(command[command.index('--_trainer-child') + 1:])
            return 0

        monkeypatch.setattr(auto, 'run_trainer_subprocess', subprocess)
        run = lambda state: auto.run_rounds(room.root, state, 1)
    else:
        run = lambda state: auto.run_resident_rounds(room.root, state, 1, 60)
    for number in (ROUND + 1, ROUND + 2):
        expected_input = state['rl_state']['source_parameter_sha256']
        run(state)
        state = auto.read_json(room.state_path)
        report = auto.read_json(state['report']['path'])
        trainer = auto.read_json(auto.read_json(report['trainer_success']['path'])['report']['path'])
        assert state['rounds_completed'] == number and 'migration' not in state
        assert trainer['migration']['applied'] is False
        assert trainer['input_parameter_sha256'] == trainer['start_parameter_sha256'] == expected_input
        assert state['source_adam_iteration'] == room.initial['source_adam_iteration'] + (number - ROUND) * STEPS
        if mode == 'resident':
            assert state == assert_committed(room.root, number)
    assert all((entry.get('migration') is not None) == (entry['rounds_completed'] == ROUND) for entry in writes)
    assert [entry['rounds_completed'] for entry in writes if entry['pending'] is None and
            entry['rounds_completed'] > ROUND and entry['status'] == 'ready'] == [ROUND + 1, ROUND + 2]
    # Reload from disk and use a fresh wrapper, without its previous pin cache.
    restarted = auto.read_json(room.state_path)
    auto.verify_committed_artifacts(restarted)
    fresh = SimpleNamespace(**vars(auto))
    fresh.inspect_room_npz = system.coordinator.inspect_room_npz
    system.wrapper.install_system_only_checks(fresh)(restarted)


def test_archive_and_retire_protect_active_migration_chain(migration_room, monkeypatch):
    room = migration_room
    state = auto.publish_turn_context_migration(room.root)
    receipt = Path(state['migration']['path'])
    migrated = Path(state['current']['path'])
    assets = (receipt, receipt.parent, migrated, room.parent, room.success)
    registry_file = room.root / 'registry.json'
    registry = dict(manifest=[dict(path=str(path)) for path in assets if path.is_file()], terminal_rounds=[])
    auto.atomic_json_fsync(registry_file, registry)
    state['config']['storage_registry'] = dict(registry, artifact=auto.artifact(registry_file))
    state['config']['runtime'] = sys.executable
    state['config']['archive_root'] = str(room.root / 'archive')
    pins_seen = []

    def archive(_, __, manifest, *, protected_paths, **___):
        pins = set(map(Path, protected_paths))
        pins_seen.append(pins)
        for row in manifest:
            path = Path(row['path'])
            if not any(pin == path or pin in path.parents for pin in pins):
                path.unlink(missing_ok=True)
        return dict(entries=[], counts={}, reclaimed_bytes_by_drive={})

    storage = auto.importlib.import_module(auto.STORAGE_MODULE)
    monkeypatch.setattr(storage, 'auto_archive_owned', archive)
    archive_boundary(room.root, state)
    assert set(assets) <= pins_seen[-1]
    assert all(path.exists() for path in assets)
    auto.save_state(room.root, state)
    candidate = room.train('round-after-migration', checkpoint=migrated, incoming=state['rl_state'])
    auto.commit_resident_round(room.root, state, candidate, ROUND + 1, state['next_seed'],
                               dict(wall_seconds=0), {}, [], 'ready')
    committed = auto.read_json(room.state_path)
    assert 'migration' not in committed
    assert not any(path.exists() for path in (receipt, migrated, room.parent))
    assert room.success.is_file()
    archive_boundary(room.root, committed)
    assert all(path not in pins_seen[-1] for path in (receipt, receipt.parent, migrated, room.parent, room.success))
    auto.verify_committed_artifacts(committed)


def test_repeat_migration_is_noop_or_fails_cleanly_without_mutation(migration_room):
    room = migration_room
    state = auto.publish_turn_context_migration(room.root)
    before = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in room.root.rglob('*') if path.is_file()}
    with pytest.raises(RuntimeError, match='already has turn context'):
        auto.publish_turn_context_migration(room.root, seed=129)
    after = {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in room.root.rglob('*') if path.is_file()}
    assert after == before
    assert auto.read_json(room.state_path) == state
    auto.verify_committed_artifacts(state)
