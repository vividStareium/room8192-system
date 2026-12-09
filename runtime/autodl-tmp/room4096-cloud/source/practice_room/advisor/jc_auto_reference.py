"""Run a finished player and the archived user horse in the same offline final-test heats."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import threading
import time

from practice_room.japan_cup import jc_candidate_bridge as bridge, jc_release_assets as assets_module, timing


REFERENCE_PROFILE_ENV = 'UMA_JC_REFERENCE_PROFILE_PATH'
REFERENCE_PROFILE_PATH = Path('E:/Uma-Training-Ops/jc-rival-candidate/fixed-rival-profile.json')
REFERENCE_PROFILE_SHA256 = '172efb36e6ac54238d69c0f6681f6ab93cf252ebd39a1b62cd6d25d80b29da82'
_REPO = Path(__file__).resolve().parents[2]
_STATS = [1857, 1306, 1653, 1519, 1267]
_INPUT_KEYS = ('stats', 'turf', 'middle', 'senko', 'rarity', 'skills', 'fan_count')
_PLAYER_OPTIONAL_KEYS = frozenset({'scenario_data_array'})
_REPLACED_SLOT = 'ref-09'


def default_reference_profile_path():
    """Resolve the pinned fixed rival profile without requiring Windows drive letters."""
    configured = os.environ.get(REFERENCE_PROFILE_ENV)
    if configured:
        path = Path(configured)
        if not path.is_absolute():
            raise bridge.BridgeError(f'{REFERENCE_PROFILE_ENV} must be an absolute path')
        return path
    for candidate in (
        _REPO / 'assets' / 'fixed-rival-profile.json',
        _REPO / 'fixed-rival-profile.json',
        _REPO.parent / 'assets' / 'fixed-rival-profile.json',
        _REPO.parent / 'fixed-rival-profile.json',
    ):
        if candidate.is_file():
            return candidate
    if os.name == 'nt':
        return REFERENCE_PROFILE_PATH
    raise bridge.BridgeError(
        f'reference horse archive not found; set {REFERENCE_PROFILE_ENV} or place fixed-rival-profile.json in assets/'
    )


def _digest(value):
    return sha256(timing._json(value)).hexdigest()


def _archived_player(path, expected_sha256):
    if expected_sha256 != REFERENCE_PROFILE_SHA256:
        raise bridge.BridgeError('reference horse requires the pinned user archive SHA256')
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise bridge.BridgeError('reference horse archive is unreadable') from exc
    if sha256(data).hexdigest() != expected_sha256:
        raise bridge.BridgeError('reference horse archive SHA256 mismatch')
    archive = bridge._checked_json(data)
    source = archive['source_user_json']
    player = archive['native_rival']
    assumptions = archive['assumptions']
    if (archive['schema'] != 'jc-fixed-rival-profile-candidate-v1'
            or (source['character'], source['costume'], source['rank'], source['score'])
            != ('時代創世', '璀璨的編纂者', 'UC9', 47299)
            or [source['stats'][stat] for stat in ('speed', 'stamina', 'power', 'guts', 'wisdom')] != _STATS
            or player['stats'] != _STATS):
        raise bridge.BridgeError('reference horse archive identity mismatch')
    if (set(player) != set(_INPUT_KEYS)
            or [player[key] for key in ('turf', 'middle', 'senko')] != [7, 8, 7]
            or (player['rarity'], player['fan_count']) != (5, 0)
            or [assumptions[key]['value'] for key in ('rarity', 'fan_count', 'motivation')] != [5, 0, 3]):
        raise bridge.BridgeError('reference horse native profile or assumptions mismatch')
    skill_ids = bridge._id_list([skill['id'] for skill in player['skills']], 'reference skill IDs')
    if len(skill_ids) != 29:
        raise bridge.BridgeError('reference horse archive must contain all 29 skills')
    return source, assumptions, player, skill_ids


def _invoke_head_to_head(assets, payload):
    environment = dict(os.environ, **{bridge.DATA_ENV: assets.data_dir})
    kwargs = {}
    if os.name == 'nt':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        process = subprocess.run([assets.exe_path, '--profile', bridge.PROFILE], input=payload,
                                 capture_output=True, cwd=str(Path(assets.exe_path).parent),
                                 env=environment, timeout=120, check=False, **kwargs)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise bridge.BridgeError('head-to-head native invocation failed') from exc
    if process.returncode:
        raise bridge.BridgeError('head-to-head native rejected request: '
                                 + process.stderr.decode('utf-8', 'replace')[:300])
    return bridge._checked_json(process.stdout)


def _native_rival_id(rival):
    # Match the native Rival struct's serde field order and preserve the skill order.
    ordered = {key: rival[key] for key in _INPUT_KEYS}
    ordered['skills'] = [dict(id=skill['id'], level=skill['level']) for skill in rival['skills']]
    return 'fixed-rival:' + sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()


def _participant(row, target_id, gate):
    if (row['target_id'] != target_id or timing._integer(row['gate_number'], 1, 18, 'gate') != gate
            or timing._integer(row['horse_index'], 0, 17, 'index') != gate - 1
            or timing._integer(row['horse_number'], 1, 18, 'horse number') != gate
            or timing._integer(row['frame_number'], 1, 8, 'frame') != timing.FRAMES[gate - 1]):
        raise bridge.BridgeError('head-to-head participant identity or gate mismatch')
    return dict(gate=gate, rank=timing._integer(row['rank'], 1, 18, 'rank'),
                raw_seconds=timing._number(row['raw_finish_seconds'], 'physical finish time'))


def _paired_samples(raw, assets, manifest, catalog, player, rival):
    preset = 'japan-cup-balanced-gates-v2'
    target = _native_rival_id(rival)
    conditions = dict(course_id=10606, race_instance_id=101901, race_id=1019, race_number=11, race_type=9,
                      ground=1, turn=2, ground_condition=1, weather=1, season=3, time=2,
                      running_style=2, motivation=3)
    if (raw['schema'] != 'japan-cup-native-v2' or raw['native_profile'] != bridge.PROFILE
            or raw['engine_revision'] != timing.REVISION or raw['candidate_manifest_sha256'] != assets.manifest_sha256
            or raw['data_sha256'] != manifest['files'] or raw['community_patch_sha256'] != manifest['community_patch']['sha256']
            or bridge._id_list(raw['partial_ids'], 'receipt partial IDs') != catalog.partial
            or bridge._id_list(raw['alpha_ids'], 'receipt Alpha IDs') != frozenset(catalog.alpha_rows)
            or raw['preset'] != preset or raw['player_id'] != 'chrono-genesis'
            or any(raw[key] != value for key, value in conditions.items())):
        raise bridge.BridgeError('head-to-head release or race conditions mismatch')
    expected_player_ids = [skill['id'] for skill in player['skills']]
    submitted = raw['submitted_skill_ids']
    bridge._id_list(submitted, 'receipt player skill IDs')
    if submitted != expected_player_ids:
        raise bridge.BridgeError('head-to-head player skill submissions differ')
    expected_rival = dict(target_id=target, request=rival, running_style=2, motivation=3, popularity=10,
                          chara_id=1133, card_id=113301, replaced_reference_id=_REPLACED_SLOT,
                          intended_scope='final_evaluation_only')
    if raw['rival_target_id'] != target or _digest(raw['rival']) != _digest(expected_rival):
        raise bridge.BridgeError('head-to-head reference identity or echoed request differs')
    opponents = raw['opponents']
    expected_refs = [f'ref-{number:02d}' for number in range(1, 18)]
    expected_refs[8] = target
    expected_slot = dict(reference_id=target, replaced_reference_id=_REPLACED_SLOT, style=2,
                         stats=rival['stats'], skills=rival['skills'], motivation=3, turf=rival['turf'],
                         middle=rival['middle'], style_aptitude=rival['senko'], popularity=10,
                         chara_id=1133, card_id=113301, fixed_rival=True, synthetic=False)
    opponents_sha256 = _digest(opponents)
    if (type(opponents) is not list or [row['reference_id'] for row in opponents] != expected_refs
            or any(row['synthetic'] is not (index != 8) for index, row in enumerate(opponents))
            or _digest(opponents[8]) != _digest(expected_slot) or raw['opponents_sha256'] != opponents_sha256):
        raise bridge.BridgeError('head-to-head opponent field or ref-09 replacement differs')

    gates = raw['gate_schedule']
    rival_gates = [(gate - 1 + 9) % 18 + 1 for gate in gates]
    if (type(gates) is not list or raw['gate_schedule_sha256'] != timing.GATE_SHA or _digest(gates) != timing.GATE_SHA
            or raw['gate_domain_seeds'] != list(timing.GATE_DOMAIN_SEEDS)
            or _digest(raw['rival_gate_schedule']) != _digest(rival_gates)):
        raise bridge.BridgeError('head-to-head canonical gate schedule mismatch')
    samples = []
    for run, seed, gate, rival_gate in zip(raw['runs'], timing.SEEDS, gates, rival_gates, strict=True):
        if (run['seed'] != seed or type(run['seed']) is not int or run['horse_count'] != 18
                or run['gate_number'] != gate or run['replaced_reference_id'] != _REPLACED_SLOT):
            raise bridge.BridgeError('head-to-head race seed, field size or slot mismatch')
        p = _participant(run['player'], 'chrono-genesis', gate)
        r = _participant(run['rival'], target, rival_gate)
        gap = p['raw_seconds'] - r['raw_seconds']
        if (p['rank'] != run['finish_order'] or p['raw_seconds'] != run['raw_seconds'] or p['rank'] == r['rank']
                or abs(gap) > 1e-4 and (p['rank'] < r['rank']) != (gap < 0)):
            raise bridge.BridgeError('head-to-head physical clock and rank disagree')
        outcome = 'tie' if gap == 0 else 'win' if gap < 0 else 'loss'
        samples.append(dict(seed=seed, player=p, rival=r, gap_seconds=gap, outcome=outcome))
    player_mean = fmean(row['player']['raw_seconds'] for row in samples)
    rival_mean = fmean(row['rival']['raw_seconds'] for row in samples)
    if (abs(player_mean - timing._number(raw['mean_raw_seconds'], 'native player mean')) > 1e-4
            or abs(rival_mean - timing._number(raw['mean_rival_raw_finish_seconds'], 'native rival mean')) > 1e-4):
        raise bridge.BridgeError('head-to-head means differ from paired native times')
    group = dict(preset=preset, course_id=conditions['course_id'], track_id=10006, distance_m=2400,
                 horse_count=18, synthetic_opponent_count=16, opponents_sha256=opponents_sha256,
                 rival_target_id=target, replaced_reference_id=_REPLACED_SLOT, race_seeds=list(timing.SEEDS),
                 gates_sha256=timing.GATE_SHA, rival_gates_sha256=_digest(rival_gates))
    return samples, player_mean, rival_mean, group


_RELEASE_CONTEXT = {}
_RELEASE_CONTEXT_LOCK = threading.RLock()


def _release_verify_telemetry(verification_epoch):
    return dict(release_verify_full_calls=0, release_verify_cached_calls=0,
                release_verify_full_seconds=0.0, release_verify_cached_seconds=0.0,
                release_verify_epoch=verification_epoch, release_verify_files_checked=0,
                release_verify_sha256_bytes=0)


def _full_asset_check(descriptor_path, descriptor_sha256, telemetry, previous=None):
    started = time.perf_counter()
    stamps = {}
    assets = bridge._asset_check(descriptor_path, descriptor_sha256, previous, stamps=stamps)
    telemetry['release_verify_full_seconds'] += time.perf_counter() - started
    telemetry['release_verify_full_calls'] += 1
    telemetry['release_verify_files_checked'] += len(stamps)
    # Count each verified file once per full check (file_stamp index 2 is st_size).
    telemetry['release_verify_sha256_bytes'] += sum(stamp[2] for stamp in stamps.values())
    return assets, stamps


def _check_cached_stamps(cached, descriptor_path, descriptor_sha256):
    try:
        assets = cached['assets']
        data_dir = assets_module._path(assets.data_dir)
        if not data_dir.is_dir() or assets_module.file_stamp(data_dir.stat()) != cached['data_dir_stamp']:
            raise bridge.BridgeError('cached data directory changed')
        data_root = data_dir.resolve(strict=True)
        descriptor = assets_module._regular(descriptor_path)
        if (str(descriptor.resolve(strict=True)) != cached['key'][2]
                or descriptor_sha256 != assets.descriptor_sha256
                or frozenset(name for name, _ in assets.data_sha256) != cached['manifest_files']
                or len(cached['stamps']) != 3 + len(cached['manifest_files'])):
            raise bridge.BridgeError('cached release identity or stamp table changed')
        for path_str, expected_stamp in cached['stamps']:
            path = assets_module._regular(path_str)
            if (path.is_relative_to(data_dir)
                    and not path.resolve(strict=True).is_relative_to(data_root)):
                raise bridge.BridgeError('cached data path escapes root')
            if assets_module.file_stamp(path.stat()) != expected_stamp:
                raise bridge.BridgeError(f'cached release file changed: {path}')
    except Exception as exc:
        with _RELEASE_CONTEXT_LOCK:
            _RELEASE_CONTEXT.pop(cached['key'], None)
        raise bridge.BridgeError(f'cached release verification failed: {exc}') from exc


def _check_release(cached, descriptor_path, descriptor_sha256, telemetry):
    if telemetry['release_verify_epoch'] is None:
        try:
            _full_asset_check(descriptor_path, descriptor_sha256, telemetry, cached['assets'])
        except bridge.BridgeError:
            with _RELEASE_CONTEXT_LOCK:
                _RELEASE_CONTEXT.pop(cached['key'], None)
            raise
    else:
        started = time.perf_counter()
        _check_cached_stamps(cached, descriptor_path, descriptor_sha256)
        telemetry['release_verify_cached_seconds'] += time.perf_counter() - started
        telemetry['release_verify_cached_calls'] += 1
        telemetry['release_verify_files_checked'] += len(cached['stamps'])


def _prepared_release(descriptor_path, descriptor_sha256, profile_path, profile_sha256,
                      verification_epoch=None, *, telemetry=None):
    """Reuse the release catalog and verify assets once by SHA-256 per explicit epoch."""
    if verification_epoch is not None and (not isinstance(verification_epoch, str) or not verification_epoch):
        raise bridge.BridgeError('verification_epoch must be a non-empty string or None')
    if telemetry is None:
        telemetry = _release_verify_telemetry(verification_epoch)
    with _RELEASE_CONTEXT_LOCK:
        try:
            # Check the supplied descriptor before resolve can erase a link or reparse point.
            descriptor = assets_module._regular(descriptor_path)
            profile_path = Path(profile_path).resolve(strict=True)
            key = (str(profile_path), profile_sha256, str(descriptor.resolve(strict=True)), descriptor_sha256)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            # A missing or redirected path may no longer resolve to its former key.
            for stale in tuple(_RELEASE_CONTEXT):
                if (stale[1], stale[3]) == (profile_sha256, descriptor_sha256):
                    del _RELEASE_CONTEXT[stale]
            raise bridge.BridgeError('release or reference profile path verification failed') from exc
        cached = _RELEASE_CONTEXT.get(key)
        if verification_epoch is not None and cached is not None and cached['full_verified_epoch'] == verification_epoch:
            _check_release(cached, descriptor_path, descriptor_sha256, telemetry)
            return cached
        try:
            assets, stamps = _full_asset_check(descriptor_path, descriptor_sha256, telemetry,
                                               cached['assets'] if cached is not None else None)
            data_dir = assets_module._path(assets.data_dir)
            manifest_files = frozenset(name for name, _ in assets.data_sha256)
            if not data_dir.is_dir() or len(stamps) != 3 + len(manifest_files):
                raise bridge.BridgeError('incomplete verified release stamp table or invalid data directory')
            verified = dict(key=key, assets=assets, stamps=tuple(stamps.items()),
                            data_dir_stamp=assets_module.file_stamp(data_dir.stat()),
                            manifest_files=manifest_files, full_verified_epoch=verification_epoch)
            if cached is None:
                source, assumptions, rival, rival_skill_ids = _archived_player(profile_path, profile_sha256)
                manifest = bridge._manifest(assets)
                try:
                    info = bridge._invoke(assets)
                finally:
                    _check_release(verified, descriptor_path, descriptor_sha256, telemetry)
                catalog = bridge._catalog(assets, manifest, info)
                cached = dict(source=source, assumptions=assumptions, rival=rival, rival_skill_ids=rival_skill_ids,
                              manifest=manifest, catalog=catalog, profile_path=profile_path)
            cached = dict(cached, **verified)
            _RELEASE_CONTEXT[key] = cached
        except (OSError, assets_module.ReleaseError) as exc:
            _RELEASE_CONTEXT.pop(key, None)
            raise bridge.BridgeError('release context verification failed') from exc
        except Exception:
            _RELEASE_CONTEXT.pop(key, None)
            raise
        return cached


def measure_head_to_head(*, player_input, player_input_sha256, descriptor_path, descriptor_sha256,
                         profile_path=None, profile_sha256=REFERENCE_PROFILE_SHA256, verification_epoch=None):
    """Measure one pinned finished-player input and the reference in each of 36 heats."""
    if profile_path is None:
        profile_path = default_reference_profile_path()
    try:
        if (type(player_input) is not dict
                or player_input.keys() - _PLAYER_OPTIONAL_KEYS != set(_INPUT_KEYS)):
            raise bridge.BridgeError('expected exact finished-player native input fields')
        player = bridge._checked_json(timing._json(player_input))
        if _digest(player) != player_input_sha256:
            raise bridge.BridgeError('finished-player native input SHA256 mismatch')
        player_skill_ids = bridge._id_list([skill['id'] for skill in player['skills']], 'player skill IDs')
    except bridge.BridgeError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise bridge.BridgeError('malformed finished-player native input') from exc
    telemetry = _release_verify_telemetry(verification_epoch)
    prepared = _prepared_release(descriptor_path, descriptor_sha256, profile_path, profile_sha256,
                                 verification_epoch, telemetry=telemetry)
    source, assumptions, rival = prepared['source'], prepared['assumptions'], prepared['rival']
    rival_skill_ids, assets = prepared['rival_skill_ids'], prepared['assets']
    manifest, catalog, profile_path = prepared['manifest'], prepared['catalog'], prepared['profile_path']
    for label, ids in (('reference horse', rival_skill_ids), ('finished player', player_skill_ids)):
        missing = sorted(ids - catalog.admitted)
        partial = sorted(ids & catalog.partial)
        if missing or partial:
            raise bridge.BridgeError(f'{label} skill coverage mismatch: missing {missing}, partial {partial}')
    payload = timing._json(dict(player, rival=rival))
    _check_release(prepared, descriptor_path, descriptor_sha256, telemetry)
    try:
        raw = _invoke_head_to_head(assets, payload)
    finally:
        _check_release(prepared, descriptor_path, descriptor_sha256, telemetry)
    try:
        samples, player_mean, rival_mean, group = _paired_samples(raw, assets, manifest, catalog, player, rival)
    except bridge.BridgeError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise bridge.BridgeError('invalid native head-to-head receipt') from exc
    return dict(
        schema='jc-auto-reference-head-to-head/v1', status='ok',
        horse_label=f"{source['character']}（{source['costume']}）{source['rank']} {source['score']}",
        character=source['character'], costume=source['costume'], rank=source['rank'], score=source['score'],
        profile_path=str(profile_path), profile_sha256=profile_sha256, assumptions=assumptions,
        descriptor_path=str(Path(descriptor_path)), descriptor_sha256=assets.descriptor_sha256,
        release_id=assets.release_id, native_profile=bridge.PROFILE, engine_revision=assets.engine_revision,
        native_sha256=assets.exe_sha256, candidate_manifest_sha256=assets.manifest_sha256,
        data_sha256=dict(assets.data_sha256), native_catalog_sha256=catalog.metadata['native_catalog_sha256'],
        player_input_sha256=player_input_sha256, rival_input_sha256=_digest(rival),
        native_request_sha256=sha256(payload).hexdigest(), admitted_rival_skill_ids=sorted(rival_skill_ids),
        group=group, group_sha256=_digest(group), replaced_reference_id=group['replaced_reference_id'],
        rival_target_id=group['rival_target_id'], opponents_sha256=group['opponents_sha256'],
        gates_sha256=group['gates_sha256'], rival_gates_sha256=group['rival_gates_sha256'],
        samples=samples, sample_count=len(samples), player_mean_raw_seconds=player_mean,
        rival_mean_raw_seconds=rival_mean, mean_gap_seconds=fmean(row['gap_seconds'] for row in samples),
        wins=sum(row['outcome'] == 'win' for row in samples), losses=sum(row['outcome'] == 'loss' for row in samples),
        ties=sum(row['outcome'] == 'tie' for row in samples), outcome_basis='raw_finish_seconds',
        release_verify_telemetry=telemetry,
    )
