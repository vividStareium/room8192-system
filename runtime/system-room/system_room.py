#!/usr/bin/env python3
"""System-disk Room8192 continuation entry. Preflight never starts training."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import shutil
import time

SYSTEM = Path("/root/room8192-system")
ROOM = SYSTEM / "runtime/system-room"
SOURCE = SYSTEM / "runtime/autodl-tmp/room4096-cloud/source"
INPUTS = SYSTEM / "runtime/training-inputs"
CHECKPOINT = SYSTEM / "checkpoints/resident-round-000634-1800066273-17744-1796387223892613394/checkpoint.npz"
CHECKPOINT_SHA256 = "02f06d4f8ea3cfa06d104cdaa71b37a1dc7053b95a8ab404ceb7388ca3d5b85c"
SOURCE_STATE = ROOM / "state-r634-source.json"
STATE = ROOM / "state.json"
RELEASE_SOURCE = ROOM / "release-descriptor-source.json"
RELEASE = ROOM / "release-descriptor.json"
RECORDS = Path("/root/autodl-tmp/room8192-system-records/system-room")
POOL_SOURCE = INPUTS / "jc-expanded-pool-v1.json"
PREFERENCES = ROOM / "profile/chrono-genesis-island-preferences/jc-expanded-pool-v1.json"
PROFILE = INPUTS / "origin-assets/fixed-rival-profile.json"
PROVENANCE = INPUTS / "origin-assets/seed-provenance.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def prepare_state():
    require(not STATE.exists(), 'Refusing to replace an existing system state')
    checkpoint_root = SYSTEM / 'checkpoints'
    higher_commits = []
    for candidate in checkpoint_root.glob('resident-round-*'):
        try:
            number = int(candidate.name.split('-')[2])
        except (IndexError, ValueError):
            continue
        if number > 634 and (candidate / 'checkpoint.npz').is_file():
            higher_commits.append(str(candidate))
    require(not higher_commits,
            f'System state is missing while later committed checkpoints exist. Recover the latest receipt first: {higher_commits}')
    require(ROOM.is_dir() and SOURCE.is_dir() and INPUTS.is_dir(), 'System runtime/input directories are missing')
    require(SOURCE_STATE.is_file() and RELEASE_SOURCE.is_file(), 'Copied r634 state/release descriptor is missing')
    require(CHECKPOINT.is_file(), 'System-disk r634 checkpoint is missing')
    require(POOL_SOURCE.is_file() and PROFILE.is_file() and PROVENANCE.is_file(),
            'A required system-disk training input is missing')

    source_state = json.loads(SOURCE_STATE.read_text(encoding='utf-8'))
    require(source_state.get('rounds_completed') == 634 and source_state.get('next_seed') == 1800066453
            and source_state.get('pending') is None and source_state.get('status') == 'paused',
            'Copied source state is not the expected committed r634 pause')
    require(source_state['current'].get('path') == str(CHECKPOINT)
            and source_state['current'].get('sha256') == CHECKPOINT_SHA256,
            'Copied state does not point at the committed system-disk checkpoint')
    require(sha256(CHECKPOINT) == CHECKPOINT_SHA256,
            'r634 checkpoint differs from the source state SHA-256')

    descriptor = json.loads(RELEASE_SOURCE.read_text(encoding='utf-8'))
    descriptor.update(
        exe_path=str(INPUTS / 'native/japan_cup_passive_202652'),
        manifest_path=str(INPUTS / 'native/rival_data_manifest.final.json'),
        data_dir=str(INPUTS / 'native/data-rival-final'),
    )
    atomic_json(RELEASE, descriptor)

    state = source_state
    config = state['config']
    config['trial_root'] = str(ROOM)
    config['checkpoint_root'] = str(SYSTEM / 'checkpoints')
    config['runtime'] = sys.executable
    config['runtime_sha256'] = sha256(Path(sys.executable).resolve())
    config['sources'] = {}
    PREFERENCES.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(POOL_SOURCE, PREFERENCES)
    config['preferences_path'] = str(PREFERENCES)
    config['preferences_sha256'] = None
    config['reference_profile'] = {
        'path': str(PROFILE),
        'sha256': sha256(PROFILE),
        'identity': source_state['config']['reference_profile'].get('identity', {}),
    }
    config['trial_seed_identity'] = {'path': str(PROVENANCE), 'sha256': sha256(PROVENANCE)}
    config['skill_inputs'] = {}
    config['skill_inputs_pin'] = None
    config['archive_root'] = str(RECORDS / 'archive')
    state['release'] = {'descriptor_path': str(RELEASE), 'descriptor_sha256': sha256(RELEASE)}
    state.pop('continuation', None)
    state.pop('crash_recovery_import', None)

    for name in ('work', 'temp', 'profile'):
        (ROOM / name).mkdir(exist_ok=True)
    atomic_json(STATE, state)
    return state
def load_state():
    if not STATE.exists():
        return prepare_state()
    return json.loads(STATE.read_text(encoding="utf-8"))


def import_coordinator(cpu_only=False):
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ROOM256_GPU_ROLLOUT"] = "0"
    sys.path.insert(0, str(SOURCE))
    return importlib.import_module("train_jc_room_auto")


def install_system_only_checks(coordinator):
    original_local_path = coordinator.local_path
    original_verify_artifact = coordinator.verify_artifact
    original_commit_resident_round = coordinator.commit_resident_round
    verified_records = set()
    path_links = {
        ROOM / 'work': RECORDS / 'work',
        ROOM / 'temp': RECORDS / 'temp',
        ROOM / '.sparse-retention': RECORDS / '.sparse-retention',
    }

    def mapped_local_path(value):
        raw = Path(os.path.abspath(value))
        for link, target in path_links.items():
            if raw == link or link in raw.parents:
                require(link.is_symlink(), f'{link.name} is not redirected to the records filesystem')
                resolved_target = link.resolve(strict=True)
                require(resolved_target == target.resolve(strict=True),
                        f'{link.name} link points outside the dedicated records directory')
                relative = raw.relative_to(link)
                mapped = resolved_target / relative
                require(mapped == resolved_target or mapped.is_relative_to(resolved_target),
                        'Records path escapes its dedicated directory')
                return mapped
        return original_local_path(raw)

    def verify_artifact(record):
        key = (str(record.get('path')), record.get('sha256'))
        if key in verified_records:
            return True
        result = original_verify_artifact(record)
        verified_records.add(key)
        return result

    def check_disk_space(root, config):
        work_free = shutil.disk_usage(RECORDS / 'work').free
        checkpoint_free = shutil.disk_usage(SYSTEM / 'checkpoints').free
        return {'work': work_free, 'checkpoint': checkpoint_free}, {'work': config['min_free_bytes']}

    def resident_history(state):
        points = state.get('resident_curve')
        require(isinstance(points, list), 'System state has no committed resident_curve')
        return list(points)

    def commit_resident_round(root, state, batch, number, seed, timing, disks, points, status, selections=None,
                              *, _async_checkpoint=None):
        committed = original_commit_resident_round(
            root, state, batch, number, seed, timing, disks, points, status, selections=selections,
            _async_checkpoint=_async_checkpoint)
        require(isinstance(committed, dict), 'Resident round commit returned no state')
        if 'rl_state' in committed:
            require(committed.get('resident_curve') == list(points), 'Resident curve differs from the committed state')
        else:
            committed['resident_curve'] = list(points)
            coordinator.save_state(root, committed)
        return committed

    coordinator.local_path = mapped_local_path
    coordinator.verify_artifact = verify_artifact
    coordinator.check_disk_space = check_disk_space
    coordinator.resident_history = resident_history
    coordinator.commit_resident_round = commit_resident_round

    def verify_current(state):
        coordinator.release_assets(state['release'])
        current = state['current']
        checkpoint_root = (SYSTEM / 'checkpoints').resolve(strict=True)
        coordinator.verify_migration_binding(state, checkpoint_root=checkpoint_root)
        checkpoint = Path(current['path']).resolve(strict=True)
        coordinator.require(checkpoint.is_relative_to(checkpoint_root),
                            'Current checkpoint is outside the system-disk checkpoint root')
        coordinator.verify_artifact(current)
        info = coordinator.inspect_room_npz(checkpoint)
        coordinator.require(info['metadata']['architecture'] == 'deep8192_room8192_trial',
                            'Current checkpoint architecture differs')
        coordinator.require(info['adam_present'] and info['adam_iteration'] is not None,
                            'Current checkpoint lacks a readable Adam state')
        return None, None

    def verify_runtime_and_inputs(config):
        runtime = coordinator.runtime_binary(config['runtime'])
        coordinator.pin(runtime, config['runtime_sha256'])
        profile = config.get('reference_profile')
        if profile:
            coordinator.verify_artifact(profile)

    coordinator.verify_continuation = lambda root, state: None
    coordinator.verify_committed_artifacts = verify_current
    coordinator.verify_freeze = verify_runtime_and_inputs
    return verify_current

def ensure_records_dirs():
    RECORDS.mkdir(parents=True, exist_ok=True)
    for name in ('temp', 'work', '.sparse-retention'):
        link = ROOM / name
        target = RECORDS / name
        target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            require(link.resolve(strict=True) == target.resolve(strict=True),
                    f'Existing {name} link does not target the dedicated records directory')
        elif link.exists():
            require(link.is_dir() and not any(link.iterdir()),
                    f'System-room {name} directory contains files and cannot be redirected safely')
            link.rmdir()
            link.symlink_to(target, target_is_directory=True)
        else:
            link.symlink_to(target, target_is_directory=True)
    require((RECORDS / 'temp').stat().st_dev == (RECORDS / 'work').stat().st_dev,
            'Records temp and work are on different filesystems')
def command_preflight(coordinator, state):
    ensure_records_dirs()
    report = coordinator.preflight_work_root(ROOM, state, check_native_exec=True, check_device=True)
    report.pop('source_sha256', None)
    report.pop('source_count', None)
    report['code_root'] = str(SOURCE)
    report['pool_preferences'] = str(PREFERENCES)
    report['native_inputs_root'] = str(INPUTS / 'native')
    report['records_temp_root'] = str(RECORDS / 'temp')
    report['records_work_root'] = str(RECORDS / 'work')
    report['records_free_bytes'] = shutil.disk_usage(RECORDS / 'work').free
    coordinator.require(report['records_free_bytes'] >= state['config']['min_free_bytes'],
                        'Data-disk records reserve is below the configured floor')
    coordinator.require(report['update_device'].get('checked') is True,
                        'GPU device preflight did not run')
    coordinator.require(report.get('native_release', {}).get('native_catalog_sha256'),
                        'Native release validation did not produce a catalog receipt')

    coordinator.verify_artifact(state['baseline'])
    if state.get('baseline', {}).get('evaluation'):
        coordinator.verify_artifact(state['baseline']['evaluation'])
    best_preferred = coordinator._stored_preferred(state.get('best'))
    previous_preferred = coordinator._stored_preferred(state.get('previous'))
    coordinator.require(best_preferred is not None, 'Best stored preferred evaluation failed provenance validation')
    coordinator.require(previous_preferred is not None,
                        'Previous stored preferred evaluation failed provenance validation')
    coordinator.verify_artifact(state['report'])
    round_report = json.loads(Path(state['report']['path']).read_text(encoding='utf-8'))

    score_validation = {
        'status': 'skipped',
        'reason': 'r633 measured-parent checkpoint is absent. The r634 saved-score function requires that checkpoint bytes, so no hash check was bypassed.',
    }
    score_output = None
    if Path(state['previous']['path']).is_file():
        evaluation = json.loads(Path(state['previous']['evaluation']['path']).read_text(encoding='utf-8'))
        success_record = evaluation['measurement']['trainer_success']
        trained = json.loads(Path(success_record['path']).read_text(encoding='utf-8'))
        trainer_report = json.loads(Path(trained['report']['path']).read_text(encoding='utf-8'))
        frozen = json.loads(Path(trained['freeze']['path']).read_text(encoding='utf-8'))
        pending = {
            'round': state['rounds_completed'],
            'parent': {key: state['previous'][key] for key in ('path', 'sha256')},
            'release': state['release'],
            'seed_start': round_report['train_seed_range']['start'],
            'seed_end': round_report['train_seed_range']['end_exclusive'],
            'trained': success_record,
        }
        score_state = dict(state, pending=pending)
        score_output = RECORDS / 'preflight' / f'score-round-{state["rounds_completed"]}-{os.getpid()}-{time.time_ns()}'
        original_new_attempt = coordinator.new_attempt

        def preflight_attempt(root, label):
            coordinator.require(Path(root) == ROOM and label == f'round-{state["rounds_completed"]:06d}-evaluate',
                               'Unexpected output request during scoring preflight')
            score_output.mkdir(parents=True, exist_ok=False)
            return score_output

        coordinator.new_attempt = preflight_attempt
        try:
            output, scored, _, _ = coordinator.score_from_training_preferred(
                ROOM, score_state, trained, trainer_report, frozen, [],
                resident_score=round_report['train_preferred'])
        finally:
            coordinator.new_attempt = original_new_attempt
        coordinator.require(scored['round'] == state['rounds_completed'] and
                            scored['measurement']['measured_checkpoint']['sha256'] == state['previous']['sha256'],
                            'Saved training-preferred score is not bound to the committed parent')
        coordinator.require(Path(output).is_relative_to(RECORDS / 'preflight'),
                            'Scoring preflight output escaped the independent records directory')
        score_validation = {'status': 'passed', 'output': str(output)}

    report['status'] = 'ok'
    report['preflight_scope'] = 'system-room entry, current checkpoint metadata, GPU/native validation, and available history'
    report['source_freeze'] = 'disabled by user request; no source or pool SHA gate'
    report['continuation_status'] = 'not-present-in-r634-state'
    report['system_history_validation'] = {
        'baseline_checkpoint_and_evaluation': 'verified',
        'best_preferred_evaluation': {'verified': True, 'mean_raw_seconds': best_preferred[1]},
        'previous_preferred_evaluation': {'verified': True, 'mean_raw_seconds': previous_preferred[1],
                                          'checkpoint_available': Path(state['previous']['path']).is_file()},
        'r634_score_from_training_preferred': score_validation,
    }
    report['next_round_score_parent'] = state['current']
    report['records_same_filesystem'] = True
    report['model_deserialized'] = False
    report['training_invoked'] = False
    report['score_validation_output'] = str(score_output) if score_output else None
    print(json.dumps(report, ensure_ascii=False, indent=2))
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    subparsers.add_parser('status')
    subparsers.add_parser('preflight')
    for target in ('turn_context', 'item_gate', 'critic_card_max', 'critic_features'):
        migrate = subparsers.add_parser('migrate-' + target.replace('_', '-'))
        migrate.set_defaults(migration=target, seed=None)
        if target == 'turn_context':
            migrate.add_argument('--seed', type=int, default=0)
    resume = subparsers.add_parser('resume')
    resume.add_argument('--init-rl-state', action='store_true', help='explicitly initialize legacy resident RL state')
    limit = resume.add_mutually_exclusive_group()
    limit.add_argument('--rounds', type=int)
    limit.add_argument('--continuous', action='store_true')
    args = parser.parse_args()

    if getattr(args, 'migration', None):
        coordinator = import_coordinator()
        verify_current = install_system_only_checks(coordinator)
        migrated = coordinator.publish_migration(
            ROOM, args.migration, seed=args.seed, checkpoint_base=SYSTEM / 'checkpoints', verify_fn=verify_current)
        print(json.dumps(migrated['migration'], indent=2))
        return 0

    state = load_state()
    if args.command in ('preflight', 'resume'):
        ensure_records_dirs()
    coordinator = import_coordinator(cpu_only=False)
    install_system_only_checks(coordinator)

    if args.command == 'preflight':
        command_preflight(coordinator, state)
        return 0
    if args.command == 'status':
        print(json.dumps({
            'status': state['status'],
            'rounds_completed': state['rounds_completed'],
            'next_seed': state['next_seed'],
            'pending': state['pending'],
            'current': state['current'],
        }, ensure_ascii=False, indent=2))
        return 0

    native_args = ['--root', str(ROOM), '--run', '--resume']
    if args.init_rl_state:
        native_args.append('--init-rl-state')
    if args.continuous or args.rounds is None:
        native_args.append('--continuous')
    else:
        require(args.rounds > 0, '--rounds must be positive')
        native_args.extend(['--rounds', str(args.rounds)])
    return coordinator.main(native_args)

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError, KeyError, ImportError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)

