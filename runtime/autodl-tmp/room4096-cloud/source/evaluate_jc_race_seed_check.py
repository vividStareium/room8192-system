"""Read-only post-purchase Japan Cup robustness audit (Python 3.14 stdlib).

prepare --source PATH [--control-exe PATH]  Build the isolated bridge offline.
audit                                       Score the published 32 pairs once frozen.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from practice_room.japan_cup import timing


ROOT = Path(__file__).resolve().parent
NATIVE = timing.NATIVE.parent
WORK = Path(tempfile.gettempdir()) / 'jc-independent-race-seeds-340001-v1'
HOLDOUT = Path(tempfile.gettempdir()) / 'chrono-jc-coach-holdout-96000-v1'
MAIN = ROOT / 'models/island-six-jc-coach-evaluation.json'
OUT = ROOT / 'models/island-six-jc-race-seed-check.json'
BENCHMARK = ROOT / 'models/island-six-japan-cup-benchmark.json'
PROD = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'
BENCH = 'ece737c88b82883ff36c3f9d7c8f034d5a9ebe4c23d3dcece346d7f48681d737'
VALIDATOR = '7ac4c04f92a2ab1e07ebeff5328b8f5d3186c612039074fa74e7f4943560f239'
PANEL = tuple(range(340001, 340037))
CAREERS = list(range(96000, 96032))
ARMS = ('baseline', 'coach')
FROZEN_WEIGHTS = {
    'coach_sha256': '8fd00360bb7d774815523a313b5302db096e03dc64286c615c35eecc6532de2d',
    'shop_sha256': 'e9451a6cb8395d65b8633cf0f1b6e70574d037a20050cb494e8d08d49ef771a9',
}
OLD = b'for (gate,seed) in gates.iter().copied().zip(240001..=240036) {'
NEW = OLD.replace(b'240001..=240036', b'340001..=340036')
SOURCE_HASHES = {
    'src/main.rs': 'c59823fc1e79d6024e878d89f9b5fd4a05f51c3cc3038f5572d79436a795cdf9',
    'src/catalog.rs': '95b79d6d9be0e180b3151a3656a9ea83e887ba9735d3063ad2d5d4e331e5797d',
    'src/quarter_tests.rs': '2857a24aea61ed4d866033aec33c75017e12647ea2c2291662868b37c1821bc9',
    'Cargo.toml': '8b67be4546526156d267adebccf3f3c1373e50e5faff1d1a656b273d9c124894',
    'Cargo.lock': 'ef1a66a3d57f9fc75ac23f8b46c46995589755b6adf4f2e5061cbafe09f50dc6',
    'first-quarter.patch': 'e4c1dd30f5cdb21633e521a9a68c5607578d49bb3f5e9746fd98fbe55860312f',
    'data_manifest.json': '45596e29dce3ddd1773dd2f052ab059accdbc1819cdc05e9671f3f1d98fb38ad',
    'rebuild.py': '720820d83ff424f9dc89eb31c64e7f9fcc598a77031cf2a39240de66d4800d4b',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f'File fingerprint mismatch: {path}')
    return raw


def write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        stream.write(timing._json(value))
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def assets():
    checked(BENCHMARK, BENCH)
    checked(timing.NATIVE, PROD)
    checked(Path(timing.__file__), VALIDATOR)
    manifest = json.loads(checked(NATIVE / 'data_manifest.json', SOURCE_HASHES['data_manifest.json']))
    data = Path(os.environ['LOCALAPPDATA']) / 'UmaLegendAgent/JapanCup' / timing.REVISION / 'data'
    for name, expected in manifest['files'].items():
        checked(data / name, expected)
    return manifest['files']


def run_native(exe, request):
    return subprocess.run([str(exe)], input=timing._json(request), capture_output=True,
                          check=True, cwd=exe.parent, timeout=120).stdout


def prepare(source, control_exe):
    data = assets()
    WORK.mkdir(exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix='bridge-', dir=WORK))
    (build / 'src').mkdir()
    for name, expected in SOURCE_HASHES.items():
        raw = checked(NATIVE / name, expected)
        if name == 'src/main.rs':
            require(raw.count(OLD) == 1 and NEW not in raw, 'Expected unique race-seed loop')
            raw = raw.replace(OLD, NEW)
        (build / name).write_bytes(raw)
    control = build / 'control.exe'
    control.write_bytes(checked(control_exe, PROD))
    # Use a real, settled baseline purchase. Multiple caches may exist after a new freeze.
    receipts = sorted(HOLDOUT.glob('*/96000/race-*.json'))
    for path in receipts:
        envelope = json.loads(path.read_bytes())
        timed = envelope['result']
        episode = json.loads((path.parent / 'episode.json').read_bytes())['result']
        if episode['arm'] == 'baseline' and timed['status'] == 'ok':
            require(digest(timing._json(timed)) == envelope['sha256'], 'Control cache fingerprint mismatch')
            checked(path.parent / 'terminal.json', timed['terminal_snapshot_sha256'])
            break
    else:
        source_row, = [row for row in json.loads(MAIN.read_bytes())['sources'] if row['seed'] == 96000]
        timed = source_row['baseline']['timing']
        require(timed['status'] == 'ok', 'A settled baseline 96000 is required for the control')
    request = timed['export']['native_input']
    first = run_native(timing.NATIVE, request)
    second = run_native(control, request)
    require(first == second, 'Unshifted TEMP bridge differs from production')
    original = json.loads(first, object_pairs_hook=timing._unique)
    verified = timing._interpret(original, request)
    require(verified['samples'] == timed['samples'] and original['data_sha256'] == data,
            'Unshifted TEMP control differs from the archived real product')
    (build / 'control-96000.json').write_bytes(second)
    print('Unshifted production/TEMP stdout and 36 archived samples matched:', digest(first), flush=True)

    # The shipped rebuilder archives immutable Git objects, verifies the first-quarter patch,
    # and uses --release --locked --offline -C target-feature=+crt-static in a fresh workspace.
    exe = build / 'audit.exe'
    cmd = [sys.executable, '-B', str(build / 'rebuild.py'), '--source', str(source.resolve()),
           '--offline', '--output', str(exe)]
    env = dict(os.environ, TEMP=str(build), TMP=str(build))
    subprocess.run(cmd, env=env, cwd=build, check=True)
    record = dict(directory=build.name, upstream_revision=timing.REVISION,
                  source_sha256=SOURCE_HASHES, experiment_main_sha256=digest((build/'src/main.rs').read_bytes()),
                  diff=dict(before=OLD.decode(), after=NEW.decode()), production_sha256=PROD,
                  experiment_sha256=digest(exe.read_bytes()), installed_data_sha256=data,
                  rustc=subprocess.check_output(['rustc', '-vV'], text=True).strip(),
                  cargo=subprocess.check_output(['cargo', '-V'], text=True).strip(),
                  flags='cargo build --release --locked --bin japan_cup --offline; RUSTFLAGS=-C target-feature=+crt-static',
                  control=dict(source_seed=96000, arm='baseline', terminal_sha256=timed['terminal_snapshot_sha256'],
                               native_input=request, native_input_sha256=digest(timing._json(request)),
                               production_stdout_sha256=digest(first), temporary_stdout_sha256=digest(second),
                               samples_sha256=digest(timing._json(verified['samples'])), count=36))
    require(assets() == data, 'Assets drifted during preparation')
    write_json(WORK / 'build.json', record)
    print('Audit bridge ready:', record['experiment_sha256'], flush=True)


def gate_table():
    mask = 2**64 - 1
    gates = []
    for domain in timing.GATE_DOMAIN_SEEDS:
        state = int(domain, 16)
        block = list(range(1, 19))
        for i in range(17, 0, -1):
            bound = i + 1
            while True:
                state = (state + 0x9E3779B97F4A7C15) & mask
                z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
                z ^= z >> 31
                if z >= (2**64 % bound):
                    break
            j = z % bound
            block[i], block[j] = block[j], block[i]
        gates.extend(block)
    require(digest(timing._json(gates)) == timing.GATE_SHA, 'Gate domain drift')
    return gates


def experimental_parser():
    # A private module instance has its own globals. The production parser retains its range.
    checked(Path(timing.__file__), VALIDATOR)
    spec = importlib.util.spec_from_file_location('_jc_audit_receipt', timing.__file__)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    require(parser.SEEDS == tuple(range(240001, 240037)), 'Unexpected production panel')
    parser.SEEDS = PANEL
    return parser._interpret


def load_build():
    record = json.loads((WORK / 'build.json').read_bytes())
    build = (WORK / record['directory']).resolve()
    require(build.parent == WORK.resolve(), 'Unexpected build directory')
    require(record['source_sha256'] == SOURCE_HASHES and record['production_sha256'] == PROD,
            'Unexpected build record')
    for name, expected in SOURCE_HASHES.items():
        source = checked(NATIVE / name, expected)
        copy = source.replace(OLD, NEW) if name == 'src/main.rs' else source
        require((build/name).read_bytes() == copy, f'Unexpected experiment source: {name}')
    checked(build / 'audit.exe', record['experiment_sha256'])
    checked(build / 'control.exe', PROD)
    proof = record['control']
    original = checked(build/'control-96000.json', proof['production_stdout_sha256'])
    require(proof['temporary_stdout_sha256'] == digest(original), 'Invalid control experiment')
    require(assets() == record['installed_data_sha256'], 'Data drift')
    return record, build


def inspect_holdout(main, gates):
    from evaluate_event_advisor import full_state_digest
    from evaluate_planning_advisor import load_game
    from practice_room.content.user_island import DEFAULT_DECK

    protocol = main['protocol']
    for key, expected in FROZEN_WEIGHTS.items():
        require(main['weights'][key] == expected, f'Holdout weight mismatch: {key}')
    require(protocol['source_seeds'] == CAREERS and protocol['race_seeds'] == list(timing.SEEDS)
            and protocol['gate_schedule'] == gates and protocol['timing_benchmark_sha256'] == BENCH,
            'Unexpected holdout protocol')
    require([row['seed'] for row in main['sources']] == CAREERS, 'Expected all 32 registered career pairs')
    require(main['scenario']['engine']['native_sha256'] == PROD, 'Unknown official scorer')
    require(main['scenario']['preset']['gate_schedule_sha256'] == timing.GATE_SHA, 'Official gate mismatch')
    failures = []
    for row in main['sources']:
        seed = row['seed']
        opening = row['baseline']['episode']['opening']
        require(opening['source_seed'] == seed and opening == row['coach']['episode']['opening'],
                f'Unpaired starting states: {seed}')
        for arm in ARMS:
            episode, timed = row[arm]['episode'], row[arm]['timing']
            require((episode['seed'], episode['arm']) == (seed, arm)
                    and timed['terminal_snapshot_sha256'] == episode['terminal_snapshot_sha256'],
                    f'Product identity mismatch: {seed}/{arm}')
            if timed['status'] != 'ok':
                failures.append((seed, arm, timed['status']))
                continue
            export = timed['export']
            request = export['native_input']
            # JSON object key order is not part of the archived stat vector contract.
            named_export = dict(export, display_stats={k:export['display_stats'][k] for k in timing.STATS})
            require(digest(timing._json(request)) == export['native_input_sha256']
                    and export['character'] == 'chrono-genesis'
                    and [(c['card_id'], c['level']) for c in export['deck']] == list(DEFAULT_DECK)
                    and episode['skills'] == export['learned_skills'] and episode['stats'] == request['stats']
                    and request == timing._request(named_export, timed['coverage']),
                    f'Final bought product export mismatch: {seed}/{arm}')
            key = main['cache_keys'][arm]
            require(len(key) == 64 and all(c in '0123456789abcdef' for c in key), 'Invalid arm cache key')
            folder = HOLDOUT / key / str(seed)
            game, terminal_sha = load_game(folder/'terminal.json', seed)
            require(terminal_sha == episode['terminal_snapshot_sha256']
                    and full_state_digest(game) == episode['terminal_state_sha256']
                    and timing.is_finished_product(game), f'Unverified terminal snapshot: {seed}/{arm}')
            restored = timing._request(timing._export(game), timing._map_skills(game))
            require(restored == request, f'Actual purchased skills or stats differ: {seed}/{arm}')
            samples = timed['samples']
            require([s['seed'] for s in samples] == list(timing.SEEDS)
                    and [s['gate_number'] for s in samples] == gates
                    and all(s['player_id'] == 'chrono-genesis' and s['player_index'] == g-1
                            and s['horse_number'] == g for s, g in zip(samples, gates, strict=True))
                    and statistics.fmean(s['raw_seconds'] for s in samples) == timed['mean_raw_seconds'],
                    f'Official personal clock mismatch: {seed}/{arm}')
    require(not failures, f'32 complete pairs unavailable: {failures}')


def paired(differences):
    require(len(differences) == 32, 'Expected one paired observation per career')
    mean = statistics.mean(differences)
    # Same precision as the published holdout, t(0.975, df=31).
    half = 2.0395134464 * statistics.stdev(differences) / (32 ** 0.5)
    return dict(pairs=32, mean_seconds_saved=mean, paired_95ci=[mean-half, mean+half],
                faster=sum(x > 0 for x in differences), ties=differences.count(0),
                slower=sum(x < 0 for x in differences))


def audit():
    record, build = load_build()
    main_bytes = MAIN.read_bytes()
    main = json.loads(main_bytes)
    gates = gate_table()
    inspect_holdout(main, gates)  # Freeze all 64 bought products before first out-of-panel race.
    parse = experimental_parser()
    scenario = main['scenario']
    catalogs = [subprocess.check_output([str(exe), '--skill-catalog'], cwd=exe.parent, timeout=60)
                for exe in (build / 'audit.exe', timing.NATIVE)]
    require(catalogs[0] == catalogs[1], 'Skill catalog probe changed')
    catalog_sha = json.loads(checked(BENCHMARK, BENCH))['deployment_files_sha256']['native_skill_catalog_stdout_sha256']
    require(digest(catalogs[0]) == catalog_sha, 'Unexpected catalog probe receipt')
    rows = []
    for source in main['sources']:
        row = {'seed': source['seed'], 'opening_sha256': source['baseline']['episode']['opening']['snapshot_sha256']}
        for arm in ARMS:
            official = source[arm]['timing']
            export = official['export']
            request = export['native_input']
            raw = run_native(build / 'audit.exe', request)
            receipt = json.loads(raw, object_pairs_hook=timing._unique)
            result = parse(receipt, request)
            require(receipt['data_sha256'] == record['installed_data_sha256']
                    and receipt['community_patch_sha256'] == SOURCE_HASHES['first-quarter.patch']
                    and receipt['gate_schedule'] == gates
                    and receipt['opponents'] == scenario['preset']['opponents']
                    and receipt['opponents_sha256'] == scenario['preset']['opponents_sha256'],
                    'Race conditions, field or data drift')
            samples = result['samples']
            columns = ('seed','player_id','gate_number','horse_number','player_index','frame_number','rank','raw_seconds')
            row[arm] = dict(terminal_snapshot_sha256=official['terminal_snapshot_sha256'],
                            native_input=request, native_input_sha256=export['native_input_sha256'],
                            official_mean=official['mean_raw_seconds'],
                            official_raw_seconds=[s['raw_seconds'] for s in official['samples']],
                            independent_mean=statistics.fmean(s['raw_seconds'] for s in samples),
                            independent_samples=[{k:s[k] for k in columns} for s in samples],
                            independent_stdout_sha256=digest(raw))
        for panel in ('official', 'independent'):
            row[panel+'_seconds_saved'] = row['baseline'][panel+'_mean'] - row['coach'][panel+'_mean']
        require(row['official_seconds_saved'] == source['seconds_saved'], 'Official pair delta mismatch')
        rows.append(row)

    summary = {}
    for panel in ('official', 'independent'):
        summary[panel] = paired([r[panel+'_seconds_saved'] for r in rows])
        summary[panel]['arm_mean_raw_seconds'] = {
            arm: statistics.mean(r[arm][panel+'_mean'] for r in rows) for arm in ARMS}
    for key, value in main['summary']['primary'].items():
        require(summary['official'][key] == value, 'Official published summary mismatch')
    summary['independent_minus_official_gain'] = paired([
        r['independent_seconds_saved'] - r['official_seconds_saved'] for r in rows])
    require(MAIN.read_bytes() == main_bytes and load_build()[0] == record, 'Inputs changed during audit')
    report = dict(schema='jc-independent-race-seeds/v1', purpose='Post-freeze robustness only',
                  career_seeds=CAREERS, official_seeds=list(timing.SEEDS), independent_seeds=list(PANEL),
                  gate_domain_seeds=list(timing.GATE_DOMAIN_SEEDS), gate_table=gates, gate_sha256=timing.GATE_SHA,
                  scenario=scenario, build=record, weights=main['weights'], main_report_sha256=digest(main_bytes),
                  accepted_benchmark_sha256=BENCH, script_sha256=digest(Path(__file__).read_bytes()),
                  parser_sha256=VALIDATOR, native_skill_catalog_stdout_sha256=catalog_sha,
                  decision_source='Every terminal snapshot restored read-only; exported stats and native skill levels matched the frozen official request before any independent race.',
                  inference='Baseline minus coach personal raw seconds. Two-sided paired Student t interval across 32 career means (31 df). Gain contrast is independent minus official on each same career.',
                  limitation='One additional predetermined panel and one fixed field/course. No new training, shopping, weight selection or estimate across all possible race panels.',
                  summary=summary, sources=rows)
    write_json(OUT, report)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='stage', required=True)
    build = subs.add_parser('prepare')
    build.add_argument('--source', type=Path, required=True)
    build.add_argument('--control-exe', type=Path, default=timing.NATIVE)
    subs.add_parser('audit')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.source, args.control_exe)
    else:
        audit()


if __name__ == '__main__':
    main()
