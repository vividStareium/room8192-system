from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat
from threading import Barrier
from types import SimpleNamespace

import pytest

from practice_room.advisor import jc_auto_reference as reference
from practice_room.japan_cup import jc_candidate_bridge as bridge, jc_release_assets as assets, timing


GATES = [6, 17, 15, 12, 7, 14, 1, 5, 4, 11, 16, 3, 9, 8, 18, 2, 13, 10,
         2, 10, 16, 11, 14, 3, 12, 17, 1, 18, 15, 6, 8, 9, 4, 5, 7, 13]


def write_json(path, value):
    data = timing._json(value)
    path.write_bytes(data)
    return sha256(data).hexdigest()


def native_receipt(request, manifest, manifest_pin):
    rival = request['rival']
    target = reference._native_rival_id(rival)
    slot = dict(replaced_reference_id='ref-09')
    opponents = [dict(reference_id=f'ref-{number:02d}', synthetic=True) for number in range(1, 18)]
    opponents[8] = dict(reference_id=target, style=2, stats=rival['stats'], skills=rival['skills'],
                        motivation=3, turf=rival['turf'], middle=rival['middle'], style_aptitude=rival['senko'],
                        popularity=10, chara_id=1133, card_id=113301, fixed_rival=True, synthetic=False, **slot)
    rival_gates = [(gate - 1 + 9) % 18 + 1 for gate in GATES]

    def runner(target_id, gate, rank, seconds):
        return dict(target_id=target_id, gate_number=gate, rank=rank, raw_finish_seconds=seconds,
                    horse_index=gate - 1, horse_number=gate, frame_number=timing.FRAMES[gate - 1])

    runs = [dict(seed=seed, horse_count=18, gate_number=gate, finish_order=1, raw_seconds=120.,
                 player=runner('chrono-genesis', gate, 1, 120.),
                 rival=runner(target, rival_gate, 2, 121.), **slot)
            for seed, gate, rival_gate in zip(timing.SEEDS, GATES, rival_gates, strict=True)]
    return dict(schema='japan-cup-native-v2', native_profile=bridge.PROFILE, engine_revision=timing.REVISION,
                candidate_manifest_sha256=manifest_pin, data_sha256=manifest['files'],
                community_patch_sha256=manifest['community_patch']['sha256'], partial_ids=[], alpha_ids=[],
                preset='japan-cup-balanced-gates-v2', player_id='chrono-genesis', course_id=10606,
                race_instance_id=101901, race_id=1019, race_number=11, race_type=9,
                ground=1, turn=2, ground_condition=1, weather=1, season=3, time=2, running_style=2, motivation=3,
                submitted_skill_ids=[skill['id'] for skill in request['skills']], rival_target_id=target,
                rival=dict(target_id=target, request=rival, running_style=2, motivation=3, popularity=10,
                           chara_id=1133, card_id=113301, intended_scope='final_evaluation_only', **slot),
                opponents=opponents, opponents_sha256=reference._digest(opponents), gate_schedule=GATES,
                gate_schedule_sha256=timing.GATE_SHA, gate_domain_seeds=list(timing.GATE_DOMAIN_SEEDS),
                rival_gate_schedule=rival_gates, runs=runs, mean_raw_seconds=120., mean_rival_raw_finish_seconds=121.)


@pytest.fixture
def release(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    data_dir.mkdir()
    db = data_dir / 'master_sim.db'
    with sqlite3.connect(db) as connection:
        connection.execute('CREATE TABLE skill_data (id INTEGER PRIMARY KEY)')
        connection.executemany('INSERT INTO skill_data VALUES (?)', ((i,) for i in range(1, 753)))
    connection.close()
    alpha = data_dir / 'alpha_selected.json'
    alpha.write_bytes(b'{}')
    nested = data_dir / 'nested'
    nested.mkdir()
    data_file = nested / 'payload.bin'
    data_file.write_bytes(b'original')
    files = {p.relative_to(data_dir).as_posix(): sha256(p.read_bytes()).hexdigest() for p in (db, alpha, data_file)}
    manifest = dict(engine_revision=timing.REVISION, files=files, alpha_ids=[],
                    community_patch=dict(sha256='a' * 64))
    manifest_path = tmp_path / 'manifest.json'
    manifest_pin = write_json(manifest_path, manifest)
    exe = tmp_path / 'test-native.exe'
    exe.write_bytes(b'native subprocess fixture')
    descriptor_path = tmp_path / 'release.json'
    descriptor_pin = write_json(descriptor_path, dict(
        schema=assets.SCHEMA, release_id='r7.2-test', engine_revision=timing.REVISION,
        exe_path=str(exe), exe_sha256=sha256(exe.read_bytes()).hexdigest(),
        manifest_path=str(manifest_path), manifest_sha256=manifest_pin, data_dir=str(data_dir)))
    rival = dict(stats=reference._STATS, turf=7, middle=8, senko=7, rarity=5, fan_count=0,
                 skills=[dict(id=i, level=1) for i in range(1, 30)])
    profile_path = tmp_path / 'rival.json'
    profile_pin = write_json(profile_path, dict(
        schema='jc-fixed-rival-profile-candidate-v1', native_rival=rival,
        source_user_json=dict(character='時代創世', costume='璀璨的編纂者', rank='UC9', score=47299,
                              stats=dict(zip(timing.STATS, reference._STATS, strict=True))),
        assumptions={key: dict(value=value) for key, value in dict(rarity=5, fan_count=0, motivation=3).items()}))
    monkeypatch.setattr(reference, 'REFERENCE_PROFILE_SHA256', profile_pin)
    monkeypatch.setenv(reference.REFERENCE_PROFILE_ENV, str(profile_path))
    monkeypatch.delenv(bridge.jp_tables.PATH_ENV, raising=False)
    monkeypatch.delenv(bridge.jp_tables.SHA_ENV, raising=False)
    # The public function's default argument is bound at import time.
    monkeypatch.setitem(reference.measure_head_to_head.__kwdefaults__, 'profile_sha256', profile_pin)
    options = dict(player_input=rival, player_input_sha256=reference._digest(rival),
                   descriptor_path=descriptor_path, descriptor_sha256=descriptor_pin, profile_sha256=profile_pin)
    stamped_paths = (descriptor_path, exe, manifest_path, db, alpha, data_file)
    fixture = SimpleNamespace(measure=lambda epoch, **overrides: reference.measure_head_to_head(
                                  verification_epoch=epoch, **(options | overrides)),
                              options=options, data_dir=data_dir, exe=exe, data_file=data_file,
                              descriptor=descriptor_path, manifest=manifest_path, profile=profile_path,
                              file_count=len(stamped_paths), byte_count=sum(p.stat().st_size for p in stamped_paths),
                              race_calls=[], during_race=None, catalog_calls=[])
    catalog = dict(schema='japan-cup-catalog-v1', native_profile=bridge.PROFILE, engine_revision=timing.REVISION,
                   candidate_manifest_sha256=manifest_pin, global_db_sha256=files['master_sim.db'],
                   community_patch_sha256=manifest['community_patch']['sha256'], alpha_ids=[],
                   supported_ids=list(range(1, 753)), partial_ids=[], excluded=[])

    original_run = reference.subprocess.run

    def run(argv, *args, **kwargs):
        if argv[0] != str(exe):
            return original_run(argv, *args, **kwargs)
        assert argv[:3] == [str(exe), '--profile', bridge.PROFILE]
        assert kwargs['env'][bridge.DATA_ENV] == str(data_dir)
        if argv[3:] == ['--skill-catalog']:
            fixture.catalog_calls.append(argv)
            value = catalog
        else:
            fixture.race_calls.append(argv)
            if fixture.during_race is not None:
                fixture.during_race()
            value = native_receipt(json.loads(kwargs['input']), manifest, manifest_pin)
        return SimpleNamespace(returncode=0, stdout=timing._json(value), stderr=b'')

    monkeypatch.setattr(reference.subprocess, 'run', run)
    with reference._RELEASE_CONTEXT_LOCK:
        reference._RELEASE_CONTEXT.clear()
    yield fixture
    with reference._RELEASE_CONTEXT_LOCK:
        reference._RELEASE_CONTEXT.clear()


def test_persistent_worker_epoch_transitions(release):
    for epoch in ('epoch-1', 'epoch-2'):
        first = release.measure(epoch)['release_verify_telemetry']
        assert first['release_verify_full_calls'] == 1
        assert first['release_verify_sha256_bytes'] == release.byte_count > 0
        assert first['release_verify_cached_calls'] >= 2
        hit = release.measure(epoch)['release_verify_telemetry']
        assert hit['release_verify_full_calls'] == hit['release_verify_sha256_bytes'] == 0
        assert hit['release_verify_cached_calls'] == 3
    assert len(release.catalog_calls) == 1
    with reference._RELEASE_CONTEXT_LOCK:
        reference._RELEASE_CONTEXT.clear()
    restarted = release.measure('epoch-2')['release_verify_telemetry']
    assert restarted['release_verify_full_calls'] == 1
    assert restarted['release_verify_sha256_bytes'] == release.byte_count
    for _ in range(2):
        standalone = release.measure(None)['release_verify_telemetry']
        assert standalone['release_verify_full_calls'] == 3
        assert standalone['release_verify_sha256_bytes'] == 3 * release.byte_count
        assert standalone['release_verify_cached_calls'] == 0
        assert standalone['release_verify_epoch'] is None
    assert release.measure('epoch-2')['release_verify_telemetry']['release_verify_full_calls'] == 1


def rewrite_same_size(path):
    before = path.stat()
    path.write_bytes(b'x' * before.st_size)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    assert path.stat().st_size == before.st_size


@pytest.mark.parametrize('mutation', ['rewrite', 'delete', 'extra', 'descriptor', 'manifest', 'before', 'during'])
def test_stamp_mutations_fail_closed(release, monkeypatch, mutation):
    release.measure('epoch')
    if mutation == 'rewrite':
        rewrite_same_size(release.data_file)
    elif mutation == 'delete':
        release.data_file.unlink()
    elif mutation == 'extra':
        (release.data_dir / 'untracked').write_text('extra', encoding='utf-8')
    elif mutation == 'descriptor':
        rewrite_same_size(release.descriptor)
    elif mutation == 'manifest':
        rewrite_same_size(release.manifest)
    elif mutation == 'before':
        prepare = reference._prepared_release

        def mutate_after_prepare(*args, **kwargs):
            result = prepare(*args, **kwargs)
            rewrite_same_size(release.data_file)
            return result

        monkeypatch.setattr(reference, '_prepared_release', mutate_after_prepare)
    else:
        release.during_race = lambda: rewrite_same_size(release.data_file)
    with pytest.raises(bridge.BridgeError, match='cached release verification failed'):
        release.measure('epoch')
    assert len(release.race_calls) == (2 if mutation == 'during' else 1)
    with reference._RELEASE_CONTEXT_LOCK:
        assert not reference._RELEASE_CONTEXT


@pytest.mark.parametrize('mode', ['file-symlink', 'data-reparse', 'parent-reparse', 'nonregular'])
def test_symlink_and_reparse_rejected_on_cached_path(release, monkeypatch, mode):
    release.measure('epoch')
    if mode == 'nonregular':
        release.exe.unlink()
        release.exe.mkdir()
    else:
        target = {'file-symlink': release.data_file, 'data-reparse': release.data_dir,
                  'parent-reparse': release.data_file.parent}[mode]
        lstat = Path.lstat

        def redirected(path):
            info = lstat(path)
            if path == target:
                # Exercise the real path gate without requiring Windows symlink privileges.
                return SimpleNamespace(st_mode=stat.S_IFLNK if mode == 'file-symlink' else info.st_mode,
                                       st_file_attributes=0 if mode == 'file-symlink' else assets._REPARSE)
            return info

        monkeypatch.setattr(Path, 'lstat', redirected)
    with pytest.raises(bridge.BridgeError, match='cached release verification failed'):
        release.measure('epoch')
    assert len(release.race_calls) == 1
    with reference._RELEASE_CONTEXT_LOCK:
        assert not reference._RELEASE_CONTEXT


def test_concurrent_prepared_release_thread_safety(release):
    barrier = Barrier(8, timeout=10)

    def career(_):
        barrier.wait()
        receipt = release.measure('epoch')
        assert receipt['status'] == 'ok' and receipt['sample_count'] == 36
        return receipt['release_verify_telemetry']

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(career, range(8)))
    assert len(release.catalog_calls) == 1 and len(release.race_calls) == 8
    assert sum(t['release_verify_full_calls'] for t in results) == 1
    assert sum(t['release_verify_sha256_bytes'] for t in results) == release.byte_count
    assert all(t['release_verify_cached_calls'] == 3 for t in results)


def test_release_verify_telemetry_fields(release, monkeypatch):
    hashed = []
    hash_file = assets._hash_file

    def observe(path, *args, **kwargs):
        hashed.append(path)
        return hash_file(path, *args, **kwargs)

    monkeypatch.setattr(assets, '_hash_file', observe)
    first = release.measure('epoch')['release_verify_telemetry']
    assert len(set(hashed)) == release.file_count and len(hashed) == release.file_count + 2
    hashed.clear()
    monkeypatch.chdir(release.profile.parent)
    cached = release.measure('epoch', profile_path=Path(release.profile.name))['release_verify_telemetry']
    assert not hashed
    for row, full_calls in [(first, 1), (cached, 0)]:
        expected = dict(release_verify_full_calls=full_calls, release_verify_cached_calls=3,
                        release_verify_epoch='epoch', release_verify_sha256_bytes=full_calls * release.byte_count,
                        release_verify_files_checked=(full_calls + 3) * release.file_count)
        assert row.keys() == expected.keys() | {'release_verify_full_seconds', 'release_verify_cached_seconds'}
        for field, value in expected.items():
            assert type(row[field]) is type(value) and row[field] == value
        assert type(row['release_verify_cached_seconds']) is float and row['release_verify_cached_seconds'] > 0
        assert type(row['release_verify_full_seconds']) is float
        assert (row['release_verify_full_seconds'] > 0) is bool(full_calls)
    for invalid_epoch in ('', 0, False, [], {}):
        with pytest.raises(bridge.BridgeError, match='verification_epoch'):
            release.measure(invalid_epoch)


@pytest.mark.parametrize('persistent', [False, True])
def test_collect_release_verify_across_rounds(release, tmp_path, monkeypatch, persistent):
    import finetune_jc_ppo256 as fine
    from practice_room.advisor import jc_rollout_inference as rollout
    from practice_room.japan_cup import jc_training_release

    monkeypatch.setenv(jc_training_release.PATH_ENV, str(release.descriptor))
    monkeypatch.setenv(jc_training_release.SHA_ENV, release.options['descriptor_sha256'])
    binding = jc_training_release.prepare()
    release_keys = ('descriptor_sha256', 'native_sha256', 'candidate_manifest_sha256', 'native_profile', 'data_sha256')
    terminal_release = {key: binding[key] for key in release_keys}
    arch = fine.train.ROOM_ARCHITECTURES[0]
    encoder = fine.deep_api().RoomInputEncoder(arch)
    checkpoint = tmp_path / 'checkpoint.npz'
    checkpoint.write_bytes(b'checkpoint')

    # Run real collection and worker dispatch in-process with a synthetic career
    # and a pipe client that only implements round rebinding.
    def init_worker(*args):
        monkeypatch.setattr(fine, 'WORKER', (None, None, encoder, args[4]), raising=False)
        monkeypatch.setattr(fine, 'WORKER_HEAD_TO_HEAD_RELEASE', args[5])
        monkeypatch.setattr(rollout, '_WORKER_CLIENT', args[10] if persistent else None)

    class InlineExecutor:
        def __init__(self, *, initializer, initargs, **_kwargs):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.shutdown()

        def shutdown(self, **_kwargs):
            pass

        def submit(self, call, *args, **kwargs):
            future = Future()
            try:
                future.set_result(call(*args, **kwargs))
            except Exception as exc:
                future.set_exception(exc)
            return future

    class RoundClient:
        def rebind(self, round_id, checkpoint_sha):
            self.round_id = round_id
            self.checkpoint_sha = checkpoint_sha

    class InProcessServer:
        def __init__(self, *_args, checkpoint_sha, round_id, **_kwargs):
            self.client = RoundClient()
            self.client.rebind(round_id, checkpoint_sha)

        def start(self):
            pass

        def worker_endpoint(self):
            return self.client

        def activate_round(self, *_args, **_kwargs):
            pass

        def release_engine(self):
            pass

        def close(self):
            pass

        def telemetry(self):
            return dict(round_drained=True, engine_released=True, errors=0, cpu_fallback=False, device='cpu',
                        dtype='float64', total_requests=0, total_batches=0, mean_batch_decisions=0.,
                        max_batch_decisions=0, max_batch_options=0, multi_episode_batches=0,
                        server_forward_seconds=0., server_pack_seconds=0., server_queue_wait_seconds=0.)

    def play(seed, *_args, policy_seed, checkpoint_sha, **_kwargs):
        pin = release.options['player_input_sha256']
        return dict(seed=seed, opening=dict(seed=seed, deck=[]), deck=[], policy_seed=policy_seed,
                    checkpoint_sha256=checkpoint_sha, terminal=dict(status='ok', native_input_sha256=pin,
                                                                    release=terminal_release),
                    timing=dict(status='ok', engine=terminal_release,
                                export=dict(native_input=release.options['player_input'], native_input_sha256=pin)),
                    player_seconds=120., trace=[], profile=dict.fromkeys(fine._ROOM256_WORKER_PROFILE.values(), 0.))

    monkeypatch.setattr(fine, 'ProcessPoolExecutor', InlineExecutor)
    monkeypatch.setattr(fine, 'worker_init', init_worker)
    monkeypatch.setattr(fine.train, '_play', play)
    monkeypatch.setattr(rollout, 'BatchedRolloutServer', InProcessServer)
    frozen = dict(training_release=binding, sources={}, snapshot={}, new_card=None, spaces_sha256='test',
                  architecture=arch)
    jobs = [dict(group='OPEN', seed=i, policy_seed=i) for i in (1, 2)]
    config = SimpleNamespace(enabled=persistent, record_blend_alpha=False, blend_alpha=0., audit_episode_id=None,
                             collection_device_label=lambda: 'cpu')
    pool = fine.PersistentRolloutPool() if persistent else None
    rounds = []
    with pool if persistent else nullcontext():
        for number in (1, 2):
            output = tmp_path / f'round-{number}'
            output.mkdir()
            phase_timing = {}
            rows, manifest = fine.collect(
                jobs, checkpoint, frozen, 1, output, head_to_head=True, phase_timing=phase_timing,
                _persistent_pool=pool, _rollout_config=config, _rollout_model=encoder,
                _worker_concurrency=1, _async_archive=False)
            combined = manifest['release_verify']
            epoch = combined['release_verify_epoch']
            round_id, release_id, descriptor_pin = epoch.split(':')
            rounds.append(int(round_id))
            assert release_id == 'r7.2-test' and descriptor_pin == release.options['descriptor_sha256']
            if persistent:
                assert int(round_id) == number == pool.server.client.round_id
            assert combined['release_verify_full_calls'] == 1
            assert combined['release_verify_sha256_bytes'] == release.byte_count
            assert combined['release_verify_cached_calls'] == (6 if number == 1 else 5)
            for row in rows:
                assert row['head_to_head']['release_verify_telemetry']['release_verify_epoch'] == epoch
            for field in combined.keys() - {'release_verify_epoch'}:
                assert combined[field] == sum(row['head_to_head']['release_verify_telemetry'][field] for row in rows)
            for field in ('release_verify_full_seconds', 'release_verify_cached_seconds'):
                assert phase_timing[field] == combined[field]
            assert json.loads((output / 'manifest.json').read_bytes())['release_verify'] == combined
    assert rounds[1] == rounds[0] + 1
