"""CPU acceptance tests for the dual-entry atomic migration registry."""

from itertools import permutations
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pytest

import train_jc_room_auto as auto
from practice_room.advisor import jc_ppo_deep as deep, jc_rollout_inference as rollout
from test_r7_p4_resident_rl_state import ROUND, STEPS, room
from test_r9_p5_turn_context_migration import archive_boundary, load_migrated, migration_room, system


TARGETS = ('turn_context', 'item_gate', 'critic_card_max')
ENTRIES = ('standard', 'system')


def invoke(entry, room, system, monkeypatch, target, *extra):
    command = 'migrate-' + target.replace('_', '-')
    if entry == 'standard':
        return auto.main(['--root', str(room.root), '--' + command, *extra])
    monkeypatch.setattr(sys, 'argv', ['system_room.py', command, *extra])
    return system.wrapper.main()


def snapshot(root):
    return {path: (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in (root, *root.rglob('*'))}


def forbidden(*args, **kwargs):
    pytest.fail('Read-only rejection reached full checkpoint or source-state verification')


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('target', TARGETS)
def test_cli_publishes_exact_receipt(migration_room, system, monkeypatch, entry, target):
    room = migration_room
    seed_flag = '--migration-seed' if entry == 'standard' else '--seed'
    seed_args = (seed_flag, '42') if target == 'turn_context' else ()
    assert invoke(entry, room, system, monkeypatch, target, *seed_args) == 0
    state, receipt = load_migrated(room)
    (auto.verify_committed_artifacts if entry == 'standard' else system.verify)(state)
    label = target.replace('_', '-')
    assert receipt['schema'] == f'jc-{label}-migration/v1'
    common = {'schema', 'round', 'next_seed', 'source_adam_iteration', 'parent', 'child',
              'parent_rl_state_sha256', 'child_rl_state_sha256', 'trainer_receipt'}
    if target == 'turn_context':
        assert receipt.keys() == common | {'migration', 'seed'}
        assert receipt['migration'] == 'add_turn_context/v1' and receipt['seed'] == 42
    else:
        assert receipt.keys() == common | {'operation'}
        assert receipt['operation'] == f'add_{target}/v1'
    assert receipt['trainer_receipt'] == auto.artifact(room.success if entry == 'standard' else room.parent)
    child = Path(state['current']['path'])
    assert child.parent.name.startswith(f'round-{ROUND:06d}-migrate-{label}-')
    assert auto.checkpoint_generation(child, room.base, ROUND) == 'migration'
    model, adam = deep.load_model(child, with_adam=True)
    assert {flag for flag in TARGETS if getattr(model, flag)} == {target}
    assert adam['adam_iteration'].item() == room.adam['adam_iteration'].item()


def test_generation_patterns_are_exact(tmp_path):
    suffix = '20261210T123456123456Z-0123456789ab'
    for label in ('turn-context', 'item-gate', 'critic-card-max'):
        checkpoint = tmp_path / f'round-000001-migrate-{label}-{suffix}' / 'checkpoint.npz'
        assert auto.checkpoint_generation(checkpoint, tmp_path, 1) == 'migration'
        assert auto.checkpoint_generation(checkpoint, tmp_path, 2) is None
    for label in ('unknown', 'item_gate', 'critic-card-max-extra'):
        checkpoint = tmp_path / f'round-000001-migrate-{label}-{suffix}' / 'checkpoint.npz'
        assert auto.checkpoint_generation(checkpoint, tmp_path, 1) is None
    for broken in (suffix[:-1], suffix.upper(), suffix + '-extra'):
        checkpoint = tmp_path / f'round-000001-migrate-item-gate-{broken}' / 'checkpoint.npz'
        assert auto.checkpoint_generation(checkpoint, tmp_path, 1) is None


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('target', TARGETS[1:])
def test_deterministic_clis_reject_seed_and_multiple_targets(migration_room, system, monkeypatch, entry, target):
    before = snapshot(migration_room.root)
    seed_flag = '--migration-seed' if entry == 'standard' else '--seed'
    other_flag = ('--' if entry == 'standard' else '') + 'migrate-turn-context'
    for args in ([seed_flag, '42'], [other_flag]):
        with pytest.raises(SystemExit) as error:
            invoke(entry, migration_room, system, monkeypatch, target, *args)
        assert error.value.code == 2
    assert snapshot(migration_room.root) == before


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('first,second', [*zip(TARGETS, TARGETS), *permutations(TARGETS, 2)])
@pytest.mark.parametrize('lock_present', (False, True))
def test_reentry_is_read_only_before_source_verification(
        migration_room, system, monkeypatch, entry, first, second, lock_present):
    room = migration_room
    lock = room.root / '.writer.lock'
    if lock_present:
        lock.write_bytes(b'previous writer owner\n')
    assert invoke(entry, room, system, monkeypatch, first) == 0
    assert lock.exists() is lock_present
    before = snapshot(room.root)
    monkeypatch.setattr(auto, 'verify_continuation', forbidden)
    monkeypatch.setattr(auto, 'verify_committed_artifacts', forbidden)
    monkeypatch.setattr(system.coordinator, 'release_assets', forbidden)
    monkeypatch.setattr(deep, 'load_model', forbidden)
    monkeypatch.setattr(deep, 'checkpoint_parameter_sha', forbidden)
    read_member = zipfile.ZipFile.open
    members = []

    def read_header(archive, member, *args, **kwargs):
        name = member.filename if isinstance(member, zipfile.ZipInfo) else member
        assert name in {'metadata.npy', 'adam_iteration.npy'}
        members.append(name)
        return read_member(archive, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, 'open', read_header)
    message = (f'Current checkpoint already has {second.replace("_", " ")}' if first == second else
               'An active migration must be consumed by the next training round')
    with pytest.raises(RuntimeError, match=f'^{message}$'):
        invoke(entry, room, system, monkeypatch, second)
    assert 'metadata.npy' in members
    assert snapshot(room.root) == before


def test_lock_without_owner_blocks_normal_writer_without_creating_file(migration_room):
    root = migration_room.root
    before = snapshot(root)
    with auto.writer_lock(root, record_owner=False):
        with pytest.raises(RuntimeError, match='writer is active'):
            with auto.writer_lock(root):
                pytest.fail('A normal writer acquired the active migration lock')
    assert snapshot(root) == before


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('target', TARGETS[1:])
@pytest.mark.parametrize('fault', ('checkpoint', 'release', 'continuation'))
def test_inactive_binding_still_verifies_full_source(migration_room, system, monkeypatch, entry, target, fault):
    room = migration_room
    assert room.state.get('migration') is None
    if fault == 'checkpoint':
        # Leave the ZIP metadata readable while invalidating the committed hash.
        with room.parent.open('ab') as stream:
            stream.write(b'changed parent')
        auto.inspect_room_npz(room.parent)
        message = 'SHA-256'
    elif fault == 'release':
        def bad_release(_):
            raise RuntimeError('bad committed release')

        monkeypatch.setattr(auto, 'release_assets', bad_release)
        monkeypatch.setattr(system.coordinator, 'release_assets', bad_release)
        message = 'bad committed release'
    else:
        # The shared publisher invokes this check before either entry's artifact verifier.
        def bad_continuation(root, state):
            assert root == room.root and state.get('migration') is None
            raise RuntimeError('bad committed continuation')

        monkeypatch.setattr(auto, 'verify_continuation', bad_continuation)
        message = 'bad committed continuation'
    before = snapshot(room.root)
    monkeypatch.setattr(deep, 'load_model', forbidden)
    with pytest.raises(RuntimeError, match=message):
        invoke(entry, room, system, monkeypatch, target)
    assert snapshot(room.root) == before


@pytest.mark.parametrize('target,field', [
    ('item_gate', 'schema'), ('critic_card_max', 'operation'), ('item_gate', 'operation'),
    ('item_gate', 'seed'), ('critic_card_max', 'seed'), ('turn_context', 'seed'),
    ('critic_card_max', 'parent'), ('item_gate', 'child'),
])
def test_tampered_receipt_rejected_by_both_verifiers(migration_room, system, target, field):
    room = migration_room
    auto.publish_migration(room.root, target)
    state, receipt = load_migrated(room)
    if field in ('parent', 'child'):
        receipt[field]['file_sha256'] = 'f' * 64
    elif field == 'seed':
        if target == 'turn_context':
            del receipt['seed']
        else:
            receipt['seed'] = 0
    else:
        receipt[field] = 'unrecognized/v1'
    path = Path(state['migration']['path'])
    auto.atomic_json_fsync(path, receipt)
    state['migration'] = auto.artifact(path)
    for verify in (auto.verify_committed_artifacts, system.verify):
        with pytest.raises(RuntimeError):
            verify(state)


@pytest.mark.parametrize('enable_prior', (deep.add_item_gate, deep.add_aux_heads, deep.add_bimodal_critic_heads))
def test_rebound_child_cannot_drop_a_prior_capability(migration_room, system, enable_prior):
    room = migration_room
    parent_model, parent_adam = enable_prior(room.model, room.adam)
    replacement = room.base / 'replacement.npz'
    parent_sha = deep.save_model(parent_model, replacement, adam_state=parent_adam)
    replacement.replace(room.parent)
    parent = dict(path=str(room.parent), file_sha256=parent_sha, parameter_sha256=deep.parameter_sha(parent_model))
    parent_rl_state = auto._rebind_rl_state(room.initial, parent)
    trainer = auto.read_json(room.success)
    trainer['checkpoint']['sha256'] = parent_sha
    trainer['rl_state_sha256'] = parent_rl_state['state_sha256']
    auto.atomic_json_fsync(room.success, trainer)
    report_path = Path(room.state['report']['path'])
    report = auto.read_json(report_path)
    auto.atomic_json_fsync(report_path, dict(report, trainer_success=auto.artifact(room.success)))
    auto.save_state(room.root, dict(room.state, current=auto.artifact(room.parent),
                                   report=auto.artifact(report_path), rl_state=parent_rl_state))
    auto.publish_migration(room.root, 'critic_card_max')
    state, receipt = load_migrated(room)
    child_model, child_adam = deep.add_critic_card_max(room.model, room.adam)
    child = receipt['child']
    child_sha = deep.save_model(child_model, replacement, adam_state=child_adam)
    replacement.replace(child['path'])
    child.update(file_sha256=child_sha, parameter_sha256=deep.parameter_sha(child_model))
    state['current']['sha256'] = child['file_sha256']
    state['rl_state'] = auto._rebind_rl_state(state['rl_state'], child)
    receipt['child_rl_state_sha256'] = state['rl_state']['state_sha256']
    path = Path(state['migration']['path'])
    auto.atomic_json_fsync(path, receipt)
    state['migration'] = auto.artifact(path)
    for verify in (auto.verify_committed_artifacts, system.verify):
        with pytest.raises(RuntimeError, match='architecture or another capability'):
            verify(state)


def enable_file_backed_training(room, monkeypatch):
    monkeypatch.setattr(auto, '_enable_linux_pdeathsig', lambda *_: None)
    server = rollout.BatchedRolloutServer

    class FileBackedServer(server):
        def activate_round(self, model, config, *, checkpoint_sha, round_id):
            super().activate_round(model, config, checkpoint_sha=deep.parameter_sha(model), round_id=round_id)

    monkeypatch.setattr(rollout, 'BatchedRolloutServer', FileBackedServer)
    update = room.backend.update.side_effect

    def update_with_diagnostics(*args, **kwargs):
        model, stats, adam = update(*args, **kwargs)
        return model, dict(stats, actor_head_delta={}), adam

    room.backend.update.side_effect = update_with_diagnostics

    def trainer_subprocess(command, *, env, **_):
        with auto.hook_environment(env):
            auto.trainer_child(command[command.index('--_trainer-child') + 1:])
        return 0

    monkeypatch.setattr(auto, 'run_trainer_subprocess', trainer_subprocess)


@pytest.mark.parametrize('mode', ('resident', 'nonresident'))
def test_migrations_compose_across_atomic_normal_commits(migration_room, system, monkeypatch, mode):
    room = migration_room
    monkeypatch.setenv('UMA_PPO_POPART', '1')
    if mode == 'nonresident':
        enable_file_backed_training(room, monkeypatch)

    def archive(_, __, ___, *, protected_paths, **____):
        assert set(assets) <= set(map(Path, protected_paths))
        assert all(path.exists() for path in assets)
        return dict(entries=[], counts={}, reclaimed_bytes_by_drive={})

    storage = auto.importlib.import_module(auto.STORAGE_MODULE)
    monkeypatch.setattr(storage, 'auto_archive_owned', archive)
    save, sync = auto.save_state, auto._sync_checkpoint_dir
    state = room.state
    for index, target in enumerate((*TARGETS, None), start=1):
        assets = ()
        if target:
            assert invoke('standard', room, system, monkeypatch, target) == 0
            state, receipt = load_migrated(room)
            receipt_path = Path(state['migration']['path'])
            assets = (receipt_path, receipt_path.parent, Path(receipt['parent']['path']),
                      Path(receipt['child']['path']), Path(receipt['trainer_receipt']['path']))
            registry = dict(manifest=[dict(path=str(path)) for path in assets if path.is_file()], terminal_rounds=[])
            registry_path = room.root / 'registry.json'
            auto.atomic_json_fsync(registry_path, registry)
            config = dict(state['config'], archive_root=str(room.root / 'archive'),
                          storage_registry=dict(registry, artifact=auto.artifact(registry_path)))
            archive_boundary(room.root, dict(state, config=config))

        number = ROUND + index
        committed = []
        commit_sync = []

        def observe_save(root, candidate):
            if candidate['rounds_completed'] == number:
                assert 'migration' not in candidate and candidate['pending'] is None
                before = auto.read_json(room.state_path)
                if before['rounds_completed'] == number - 1:
                    assert before.get('migration') == state.get('migration')
                    assert all(path.exists() for path in assets)
                    committed.append(candidate['current'])
            save(root, candidate)

        def observe_sync(path):
            if path == room.root and auto.read_json(room.state_path)['rounds_completed'] == number:
                assert committed and all(asset.exists() for asset in assets)
                commit_sync.append(path)
            sync(path)

        with monkeypatch.context() as patch:
            patch.setattr(auto, 'save_state', observe_save)
            patch.setattr(auto, '_sync_checkpoint_dir', observe_sync)
            if mode == 'resident':
                auto.run_resident_rounds(room.root, state, 1, 60)
            else:
                auto.run_rounds(room.root, state, 1)

        state = auto.read_json(room.state_path)
        assert committed == [state['current']] and commit_sync == [room.root]
        assert state['rounds_completed'] == number and 'migration' not in state
        assert state['source_adam_iteration'] == room.initial['source_adam_iteration'] + index * STEPS
        info = auto.inspect_room_npz(state['current']['path'])
        assert {flag for flag in TARGETS if info['metadata'].get(flag)} == set(TARGETS[:index])
        if assets:
            assert all(not path.exists() for path in assets[:4])
            assert assets[4].is_file()

    restarted = auto.read_json(room.state_path)
    auto.verify_committed_artifacts(restarted)
    fresh = SimpleNamespace(**vars(auto))
    fresh.inspect_room_npz = system.coordinator.inspect_room_npz
    system.wrapper.install_system_only_checks(fresh)(restarted)
    model, adam = deep.load_model(restarted['current']['path'], with_adam=True)
    assert all(getattr(model, flag) for flag in TARGETS)
    assert adam['adam_iteration'].item() == restarted['source_adam_iteration']


@pytest.mark.parametrize('target', TARGETS[1:])
@pytest.mark.parametrize('fault', ('checkpoint', 'receipt', 'generation_sync', 'base_sync',
                                   'candidate_verify', 'save_state', 'root_sync'))
def test_publication_order_and_crash_recovery(migration_room, system, monkeypatch, target, fault):
    room = migration_room
    old_state = room.state_path.read_bytes()
    old_parent = room.parent.read_bytes()
    events = []
    boundaries = ['checkpoint', 'receipt', 'generation_sync', 'base_sync',
                  'candidate_verify', 'save_state', 'root_sync']

    def at(boundary):
        events.append(boundary)
        assert room.parent.read_bytes() == old_parent
        if boundary != 'root_sync':
            assert room.state_path.read_bytes() == old_state
        if fault == boundary:
            raise OSError(boundary)

    save_model, write_receipt = deep.save_model, auto.atomic_json_fsync
    sync, verify, save = auto._sync_checkpoint_dir, auto.verify_migration_binding, auto.save_state

    def checkpoint(*args, **kwargs):
        result = save_model(*args, **kwargs)
        at('checkpoint')
        return result

    def receipt(path, payload):
        write_receipt(path, payload)
        if path.name == 'migration.json':
            at('receipt')

    def sync_dir(path):
        kind = {room.root: 'root_sync', room.base: 'base_sync'}.get(path, 'generation_sync')
        if kind == 'root_sync':
            binding = auto.read_json(room.state_path)['migration']
            assert Path(binding['path']).is_file()
        at(kind)
        sync(path)

    def candidate(state, **kwargs):
        at('candidate_verify')
        return verify(state, **kwargs)

    def state_write(root, state):
        at('save_state')
        save(root, state)

    with monkeypatch.context() as patch:
        patch.setattr(deep, 'save_model', checkpoint)
        patch.setattr(auto, 'atomic_json_fsync', receipt)
        patch.setattr(auto, '_sync_checkpoint_dir', sync_dir)
        patch.setattr(auto, 'verify_migration_binding', candidate)
        patch.setattr(auto, 'save_state', state_write)
        with pytest.raises(OSError, match=fault):
            auto.publish_migration(room.root, target)

    assert events == boundaries[:boundaries.index(fault) + 1]
    assert room.parent.read_bytes() == old_parent
    generation, = room.base.glob('*-migrate-*')
    recovered = auto.read_json(room.state_path)
    auto.verify_committed_artifacts(recovered)
    system.verify(recovered)
    if fault == 'root_sync':
        assert Path(recovered['current']['path']).parent == generation
        before = snapshot(room.root)
        with pytest.raises(RuntimeError, match='active migration'):
            auto.publish_migration(room.root, 'turn_context')
        assert snapshot(room.root) == before
    else:
        assert room.state_path.read_bytes() == old_state
        retried = auto.publish_migration(room.root, target)
        assert Path(retried['current']['path']).parent != generation
        auto.verify_committed_artifacts(retried)
