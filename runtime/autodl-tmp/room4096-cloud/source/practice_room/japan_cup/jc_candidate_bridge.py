"""Explicit, no-rival JC candidate bridge. Not installed in production.

Only callable with an externally pinned release descriptor. Final candidate
release/freeze approval and integration into a training worker are separate.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from practice_room.japan_cup import jp_scaling as jp_tables, skills, timing
if __package__:
    from .jc_release_assets import ReleaseError, verify_candidate
else:
    from release_assets import ReleaseError, verify_candidate

PROFILE = 'jc-rival-candidate-v2'
DATA_ENV = 'UMA_JC_CANDIDATE_DATA_DIR'
DEBT = frozenset({'unknown_id', 'identity_conflict', 'missing_engine_data',
                  'unsupported_effect', 'unsupported_condition', 'partial'})
KNOWN_STATUSES = frozenset(skills.STATUSES)

class BridgeError(ValueError):
    pass

def _checked_json(data):
    try:
        return json.loads(data, object_pairs_hook=timing._unique)
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        raise BridgeError('invalid native JSON') from exc

def _asset_check(descriptor, expected, previous=None, *, stamps=None):
    try:
        assets = (verify_candidate(descriptor, expected) if stamps is None else
                  verify_candidate(descriptor, expected, stamps=stamps))
    except (ReleaseError, OSError) as exc:
        raise BridgeError('release verification failed') from exc
    if assets.engine_revision != timing.REVISION:
        raise BridgeError('incompatible engine revision')
    if previous is not None and assets != previous:
        raise BridgeError('release changed during operation')
    return assets

def _manifest(assets):
    value = _checked_json(Path(assets.manifest_path).read_bytes())
    if type(value) is not dict or value.get('engine_revision') != timing.REVISION:
        raise BridgeError('invalid release manifest')
    files = value.get('files')
    if type(files) is not dict or files != dict(assets.data_sha256):
        raise BridgeError('manifest data table mismatch')
    patch = value.get('community_patch', {}).get('sha256')
    if not isinstance(patch, str) or len(patch) != 64 or any(c not in '0123456789abcdef' for c in patch):
        raise BridgeError('invalid patch identity')
    return value

def _invoke(assets, request=None, *, table_selection=...):
    args = [assets.exe_path, '--profile', PROFILE]
    if request is None:
        args.append('--skill-catalog')
    elif type(request) is not dict or 'rival' in request:
        raise BridgeError('training bridge requires a no-rival request')
    environment = os.environ.copy()
    environment[DATA_ENV] = assets.data_dir
    selected = jp_tables.selection() if table_selection is ... else table_selection
    for key in (jp_tables.PATH_ENV, jp_tables.SHA_ENV):
        environment.pop(key, None)
    if selected is not None:
        environment[jp_tables.PATH_ENV], environment[jp_tables.SHA_ENV] = selected
    payload = None if request is None else timing._json(request)
    try:
        process = subprocess.run(args, input=payload, capture_output=True, cwd=str(Path(assets.exe_path).parent),
                                 env=environment, timeout=120, check=False,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BridgeError('candidate native invocation failed') from exc
    if process.returncode:
        raise BridgeError('candidate native rejected request: ' + process.stderr.decode('utf-8', 'replace')[:300])
    result = _checked_json(process.stdout)
    if type(result) is not dict or result.get('native_profile') != PROFILE:
        raise BridgeError('wrong candidate native profile')
    if result.get('candidate_manifest_sha256') != assets.manifest_sha256:
        raise BridgeError('native embedded manifest differs from selected release')
    return result

def _id_list(value, name):
    if type(value) is not list or any(type(i) is not int or i <= 0 for i in value) or len(value) != len(set(value)):
        raise BridgeError('invalid or duplicate catalog ' + name)
    return frozenset(value)

def _catalog(assets, manifest, info, *, table_selection=...):
    if (info.get('schema') != 'japan-cup-catalog-v1' or info.get('engine_revision') != timing.REVISION
            or info.get('global_db_sha256') != manifest['files'].get('master_sim.db')
            or info.get('community_patch_sha256') != manifest['community_patch']['sha256']):
        raise BridgeError('candidate catalog does not match manifest')
    alpha_path = Path(assets.data_dir) / 'alpha_selected.json'
    raw = _checked_json(alpha_path.read_bytes())
    if type(raw) is not dict:
        raise BridgeError('invalid alpha data')
    try:
        alpha = {int(k): v for k, v in raw.items() if isinstance(k, str) and k.isascii() and k.isdecimal()}
    except ValueError as exc:
        raise BridgeError('invalid alpha keys') from exc
    if len(alpha) != len(raw):
        raise BridgeError('invalid alpha keys')
    alpha_ids = _id_list(info.get('alpha_ids'), 'alpha_ids')
    declared = _id_list(manifest.get('alpha_ids'), 'manifest alpha_ids')
    if alpha_ids != frozenset(alpha) or alpha_ids != declared:
        raise BridgeError('catalog alpha identities mismatch')
    data_path = Path(assets.data_dir) / 'master_sim.db'
    try:
        connection = sqlite3.connect(data_path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            connection.row_factory = sqlite3.Row
            global_rows = {row['id']: dict(row) for row in connection.execute('SELECT * FROM skill_data')}
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise BridgeError('candidate reference DB invalid') from exc
    if len(global_rows) != 752:
        raise BridgeError('unexpected reference DB size')
    admitted = _id_list(info.get('supported_ids'), 'supported_ids')
    partial = _id_list(info.get('partial_ids'), 'partial_ids')
    raw_excluded = info.get('excluded')
    if type(raw_excluded) is not list:
        raise BridgeError('invalid excluded catalog')
    excluded = {}
    for row in raw_excluded:
        if (type(row) is not dict or type(row.get('id')) is not int or row['id'] <= 0
                or not isinstance(row.get('reason'), str) or row['id'] in excluded):
            raise BridgeError('invalid excluded row')
        excluded[row['id']] = row['reason']
    tw_rows = {}
    jp_scaling = {}
    wiki_rules = {}
    partial_reasons = {}
    if 'tw_skill_schema' in manifest:
        if (manifest.get('jp_scaling_revision') != '7bb6298a43ac9a8247c1602dacccf99c45921200'
                or manifest.get('ability_value_source_sha256') != 'f69035a0bd25c3aeb98ec2036f9e1cdf69234f96840bf04564563c571858e430'):
            raise BridgeError('TW release has no verified pinned JP scaling contract')
        if (manifest['tw_skill_schema'] != 1
                or not {'tw/catalog.json', 'tw/master_sim.db'} <= manifest['files'].keys()):
            raise BridgeError('incomplete TW release')
        tw = _checked_json((Path(assets.data_dir) / 'tw/catalog.json').read_bytes())
        if tw.get('schema_version') != 1 or tw.get('race_master_sha256') != manifest['files']['tw/master_sim.db']:
            raise BridgeError('wrong TW race master')
        definitions = manifest.get('jp_scaling_diagnostics')
        if not isinstance(definitions, dict):
            raise BridgeError('missing pinned JP diagnostic definitions')
        jp_scaling = {int(k): v for k, v in definitions.items()}
        if (set(jp_scaling) != {210291, 101071, 210301, 210321, 210341, 101321, 210361}
                or any(r['skill_id'] != sid or r['jp_revision'] != manifest['jp_scaling_revision']
                       or r['tw_dynamic_verified'] is not False or r['applied_usage_multiplier'] != 1.0
                       for sid, r in jp_scaling.items())):
            raise BridgeError('unexpected pinned JP diagnostic definitions')
        rows = tw['skills']
        ids = _id_list([row['id'] for row in rows], 'TW file ids')
        if not ids or ids != _id_list(info.get('tw_ids'), 'TW native ids') or not ids <= admitted:
            raise BridgeError('TW installation and admission differ')
        tw_rows = {row['id']: row['race_fields'] for row in rows}
        if info.get('wiki_scaling_source_sha256') != manifest.get('wiki_scaling_source_sha256'):
            raise BridgeError('native wiki table differs from the selected manifest')
        for rule in manifest['wiki_scaling']['rules']:
            sid = rule['skill_id']
            base = jp_scaling.get(sid, {})
            if (sid in wiki_rules or sid not in tw_rows or
                    any(rule[k] != base.get(k) for k in ('detail', 'slot', 'usage', 'scenario_data_kind'))):
                raise BridgeError('wiki scaling rule does not identify a pinned TW slot')
            ability = tw_rows[sid]['details'][rule['detail'] - 1]['abilities'][rule['slot'] - 1]
            if (ability['ability_type'] != rule['ability_type'] or ability['ability_value_usage'] != rule['usage']
                    or ability['float_ability_value'] != base['tw_raw_value']):
                raise BridgeError('wiki scaling rule does not match TW effect')
            wiki_rules[sid] = rule
        reasons = info.get('partial_reasons')
        if (type(reasons) is not dict or reasons.keys() != {str(i) for i in partial}
                or any(not isinstance(v, str) or not v for v in reasons.values())):
            raise BridgeError('invalid partial TW skill reasons')
        partial_reasons = {int(i): reason for i, reason in reasons.items()}
    elif 'tw_ids' in info or 'tw/catalog.json' in manifest['files']:
        raise BridgeError('undeclared TW release')
    universe = global_rows.keys() | alpha.keys() | tw_rows.keys()
    if (not admitted <= universe or not set(excluded) <= universe or admitted & excluded.keys()
            or not partial <= admitted or admitted | excluded.keys() != universe):
        raise BridgeError('inconsistent catalog classifications')
    meta = dict(engine_revision=timing.REVISION, global_count=len(global_rows),
                global_db_sha256=manifest['files']['master_sim.db'], alpha_ids=sorted(alpha),
                alpha_subset_sha256=manifest['files']['alpha_selected.json'],
                native_admitted_count=len(admitted), partial_ids=sorted(partial),
                native_profile=PROFILE, candidate_manifest_sha256=assets.manifest_sha256,
                descriptor_sha256=assets.descriptor_sha256, native_sha256=assets.exe_sha256,
                native_catalog_sha256=sha256(timing._json(info)).hexdigest())
    selected = jp_tables.selection() if table_selection is ... else table_selection
    artifact = jp_tables.load(selected)
    hashes = jp_tables.identity(selected, artifact)
    if info.get('jp_scaling_tables') != hashes:
        raise BridgeError('native catalog and JP table selection differ')
    if tw_rows:
        meta['jp_scaling_tables'] = hashes
        meta.update(tw_count=len(tw_rows), tw_catalog_sha256=manifest['files']['tw/catalog.json'],
                    tw_master_sha256=manifest['files']['tw/master_sim.db'])
    return skills.SkillCatalog(global_rows, alpha, admitted, excluded, partial, meta, tw_rows, partial_reasons, jp_scaling, artifact, wiki_rules)

def _coverage(game, catalog):
    # Preserve original per-row identity, replacement, and domain validation.
    result = skills.map_finished_skills(deepcopy(game), catalog=catalog)
    if len(result['rows']) != len(game.skills):
        raise BridgeError('incomplete learned skill coverage')
    for row in result['rows']:
        if type(row) is not dict or row.get('status') not in KNOWN_STATUSES:
            raise BridgeError('invalid skill ledger status')
        if row.get('source') != 'tw_master' and row.get('status') == 'not_applicable' and row.get('id') in (202542, 203093, 203042):
            # Evidence-only: this never changes catalog admission or status.
            proof = {
                202542: dict(fixed_exclusion='赛模固定先行 running_style=2；原始技能分支要求 running_style=3',
                             identity_source='skill_prices.BWIKI_ROWS:202542',
                             alpha_origin='https://raw.githubusercontent.com/alpha123/uma-skill-tools/8b3f5e27e939e77431679876403d3fb2f0709e2a/data/skill_data.json',
                             alpha_origin_sha256='a6ff8655cf64558334a0f1293da4212094f47519cb34dc93fa875d7ffe24b046',
                             deferred_rows_sha256='86e334a61b034d7dd751f4f835efad932bd941f3038b3198333b3437cd3ac0a0',
                             source_condition='running_style==3&order_rate>=40&is_finalcorner_random==1'),
                203093: dict(fixed_exclusion='身份标签沙地；本赛固定草地', identity_source='skill_prices.BWIKI_ROWS:203093'),
                203042: dict(fixed_exclusion='身份标签短距离、一哩；本赛固定中距离', identity_source='skill_prices.BWIKI_ROWS:203042'),
            }
            row['not_applicable_proof'] = proof[row['id']]
        # Old prose may misdescribe updated candidate mechanics.
        if row.get('source') == 'alpha' and row.get('status') in ('approximate', 'partial'):
            row['reason'] = ('候选版本 Alpha 目录标记为部分支持，需以发布证据核对。'
                             if row['status'] == 'partial' else
                             '候选版本 Alpha 数据；已收录，近似及版本语义以发布证据为准。')
    debt = [dict(name=r.get('name'), id=r.get('id'), status=r['status'], reason=r.get('reason'))
            for r in result['rows'] if r['status'] in DEBT]
    approximations = [dict(name=r.get('name'), id=r.get('id'), status=r['status'], reason=r.get('reason'))
                      for r in result['rows'] if r['status'] == 'approximate']
    result['coverage_debt'] = debt
    result['coverage_complete'] = not debt
    result['approximations'] = approximations
    result['timing_is_estimate'] = bool(debt or approximations)
    result['version_note'] = ('赛模只提交已识别可执行的技能；缺失/部分技能和近似在逐项债务中明确标记，'
                              '结果属于近似估计。' if result['timing_is_estimate'] else
                              '赛模技能覆盖完整；收录不等于台服真值或技能必定发动。')
    return result


def require_full_oracle(coverage, expected_ids):
    """Strict final oracle only: all specified identities must be executable and nonpartial."""
    if (type(coverage) is not dict or type(expected_ids) not in (list, tuple, set, frozenset)
            or not expected_ids or any(type(i) is not int or i <= 0 for i in expected_ids)
            or len(expected_ids) != len(set(expected_ids))):
        raise BridgeError('invalid oracle identity list')
    if coverage.get('coverage_debt') != []:
        raise BridgeError('oracle has unresolved or partial skill coverage')
    rows = coverage.get('rows')
    if (type(rows) is not list or any(type(row) is not dict or row.get('status') not in KNOWN_STATUSES for row in rows)
            or any(row['status'] in DEBT for row in rows)):
        raise BridgeError('oracle ledger contains unresolved or partial status')
    present = {row.get('id') for row in rows if row['status'] in ('global', 'approximate')}
    if not set(expected_ids) <= present:
        raise BridgeError('oracle identities lack supported ledger rows')
    submitted = coverage.get('skills')
    if type(submitted) is not list:
        raise BridgeError('oracle missing submitted skills')
    try:
        available = [row['id'] for row in submitted]
    except (KeyError, TypeError) as exc:
        raise BridgeError('invalid oracle submitted skills') from exc
    if (any(type(i) is not int or i <= 0 for i in available)
            or len(set(available)) != len(available) or not set(expected_ids) <= set(available)):
        raise BridgeError('oracle expected identities are not all executable')
    return True


def _scaling_slots(catalog, horse):
    slots = {}
    for skill in horse['skills']:
        sid = skill['id']
        row = catalog.jp_scaling.get(sid)
        if row is not None:
            slots[sid, row['detail'], row['slot']] = jp_tables.expected(
                row, horse, catalog.jp_tables, catalog.metadata.get('jp_scaling_tables'), catalog.wiki_rules.get(sid))
    return slots


def _scaling_receipts(checked, raw, request, catalog):
    """Keep native per-run evidence bound to the equipped horse after each gate shuffle."""
    field = [_scaling_slots(catalog, horse) for horse in checked['opponents']]
    player = _scaling_slots(catalog, request)
    runs = {r['seed']: r for r in raw['runs']}
    has_evidence = any('skill_scaling_diagnostics' in r for r in raw['runs'])
    if not (catalog.tw_rows or has_evidence):
        return
    for sample in checked['samples']:
        rows = runs[sample['seed']].get('skill_scaling_diagnostics')
        if type(rows) is not list:
            raise BridgeError('native scaling diagnostics missing for race')
        horses = field.copy()
        horses.insert(sample['player_index'], player)
        expected = {(horse, *key): pair for horse, slots in enumerate(horses) for key, pair in slots.items()}
        for row in rows:
            if type(row) is not dict:
                raise BridgeError('invalid native scaling diagnostic')
            key = tuple(row.get(k) for k in ('horse_index', 'skill_id', 'detail', 'slot'))
            if (any(type(v) is not int for v in key) or key not in expected
                    or timing._json(row) != timing._json(dict(expected.pop(key), horse_index=key[0]))):
                raise BridgeError('native scaling diagnostic does not match equipped TW slot')
        if expected:
            raise BridgeError('incomplete native scaling diagnostics')
        sample['skill_scaling_diagnostics'] = rows


def _receipt(assets, manifest, request, catalog, raw):
    if any(k in raw for k in ('rival', 'rival_target_id', 'rival_gate_schedule', 'mean_rival_raw_finish_seconds')):
        raise BridgeError('unexpected rival fields in no-rival training receipt')
    if raw.get('native_profile') != PROFILE or raw.get('candidate_manifest_sha256') != assets.manifest_sha256:
        raise BridgeError('candidate receipt release mismatch')
    if raw.get('data_sha256') != manifest['files'] or raw.get('community_patch_sha256') != manifest['community_patch']['sha256']:
        raise BridgeError('candidate receipt data mismatch')
    if raw.get('jp_scaling_tables') != catalog.metadata.get('jp_scaling_tables'):
        raise BridgeError('native race used different JP scaling tables')
    if _id_list(raw.get('partial_ids'), 'receipt partial_ids') != catalog.partial:
        raise BridgeError('candidate receipt partial status mismatch')
    if _id_list(raw.get('alpha_ids'), 'receipt alpha_ids') != frozenset(catalog.alpha_rows):
        raise BridgeError('candidate receipt alpha mismatch')
    try:
        quarter_ids = {203441, 203442, 113301211}
        for skill in request['skills']:
            sid = skill['id']
            if sid in catalog.tw_rows and any(
                    'phase_firstquarter_random==2' in expr.replace('@', '&').split('&')
                    for branch in skills._branches(sid, catalog) for expr in branch):
                quarter_ids.add(sid)
        checked = timing._interpret(raw, request, quarter_ids=quarter_ids)
        _scaling_receipts(checked, raw, request, catalog)
        return checked
    except BridgeError:
        raise
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise BridgeError('invalid 36-race v2 receipt') from exc

def _finished_request(game, product, catalog):
    coverage = _coverage(game, catalog)
    request = timing._request(product, coverage)
    if catalog.tw_rows:
        from practice_room.races.native_career import pioneer_scenario_data
        entries = pioneer_scenario_data(game)
        if entries:
            request['scenario_data_array'] = entries
    return coverage, request


def evaluate_finished(game, *, descriptor_path, descriptor_sha256, _bound_release=None):
    """Explicitly pinned no-rival candidate path; no modification to old timing.

    Preserves all learned-skill coverage and submits the supported subset. Debt
    or approximation marks the result estimated; malformed assets/domain/native
    output fail closed. The trainer can supply its frozen release context.
    """
    if _bound_release is None:
        assets = _asset_check(descriptor_path, descriptor_sha256)
        manifest = _manifest(assets)
        catalog = None
    else:
        _bound_release.check_files(descriptor_path, descriptor_sha256)
        assets, manifest, catalog = _bound_release.assets, _bound_release.manifest, _bound_release.catalog
    timing.require_timing_domain(game)
    if not timing._settled(game):
        raise BridgeError('episode is not a settled legal product')
    product = timing._export(game)
    if catalog is None:
        info = _invoke(assets)
        _asset_check(descriptor_path, descriptor_sha256, assets)
        catalog = _catalog(assets, manifest, info)
    coverage, request = _finished_request(game, product, catalog)
    if _bound_release is None:
        _asset_check(descriptor_path, descriptor_sha256, assets)
    raw = _invoke(assets, request)
    if _bound_release is None:
        _asset_check(descriptor_path, descriptor_sha256, assets)
    else:
        _bound_release.check_files(descriptor_path, descriptor_sha256)
    checked = _receipt(assets, manifest, request, catalog, raw)
    samples = checked['samples']
    for diag in samples[0].get('skill_scaling_diagnostics', ()):
        if diag['horse_index'] != samples[0]['player_index']:
            continue
        sid = diag['skill_id']
        learned = next(r for r in coverage['rows'] if r['id'] == sid
                       and r['status'] in ('partial', 'not_applicable', 'global', 'approximate'))
        learned['skill_scaling_diagnostic'] = {k: v for k, v in diag.items() if k != 'horse_index'}
        if diag['status'] in ('wiki_table_applied', 'jp_table_applied') and diag['scenario_data_present']:
            if diag['status'] == 'wiki_table_applied':
                coverage['approximations'].append(dict(name=learned['name'], id=sid, status='approximate',
                                                       reason=diag['wiki_source']))
                coverage['timing_is_estimate'] = True
            continue
        if not any(r['id'] == sid for r in coverage['coverage_debt']):
            coverage['coverage_debt'].append(dict(name=learned['name'], id=sid, status='partial',
                                                  reason=diag['status']))
        coverage['coverage_complete'] = False
        coverage['timing_is_estimate'] = True
    coverage['activation_races_by_id'] = {str(s['id']): sum(s['id'] in x['activation_ids'] for x in samples)
                                          for s in request['skills']}
    coverage['span_races_by_id'] = {str(s['id']): sum(any(v['id'] == s['id'] for v in x['skill_spans']) for x in samples)
                                    for s in request['skills']}
    coverage['draw_condition_audit'] = [
        dict(id=row['id'], conditions=row['per_draw_conditions'], status=row['status'],
             activation_seeds=[x['seed'] for x in samples if row['id'] in x['activation_ids']],
             span_seeds=[x['seed'] for x in samples if any(v['id'] == row['id'] for v in x['skill_spans'])])
        for row in coverage['rows'] if row.get('per_draw_conditions')]
    coverage['evidence_note'] = '收录、可执行、触发记录和作用区间分别统计；逐场闸号及枠号见 samples。'
    product['native_input'] = request
    product['native_input_sha256'] = sha256(timing._json(request)).hexdigest()
    result = timing._empty()
    result['export'] = product
    result['skill_coverage'] = coverage
    result['timing_coverage_complete'] = coverage['coverage_complete']
    result['timing_is_estimate'] = coverage['timing_is_estimate']
    metadata = checked['native_metadata']
    schedule = [{k: x[k] for k in ('seed','player_id','player_index','horse_number','frame_number',
                                     'gate_number','opponent_horse_numbers')} for x in samples]
    result['preset'].update(opponents=checked['opponents'], opponents_sha256=metadata['opponents_sha256'],
                            gate_schedule=schedule, gate_schedule_sha256=metadata['gate_schedule_sha256'])
    result['engine'].update(native_sha256=assets.exe_sha256, database_sha256=manifest['files']['master_sim.db'],
                            data_sha256=manifest['files'], community_patch_sha256=manifest['community_patch']['sha256'],
                            finish_time_coef=checked['coef'], native_metadata=metadata,
                            raw_clock='终点插值后的玩家个人模拟物理秒',
                            scaled_clock='乘系数后的个人结算表秒；冠军超窗时全场共同平移',
                            native_profile=PROFILE, descriptor_sha256=assets.descriptor_sha256,
                            candidate_manifest_sha256=assets.manifest_sha256)
    for kind, key in (('raw','raw_seconds'), ('scaled','scaled_seconds')):
        summary = timing._clock_summary([x[key] for x in samples])
        result['physical_summary' if kind == 'raw' else 'scaled_summary'] = dict(summary)
        for stat, value in summary.items():
            result[f'{stat}_{kind}_seconds'] = value
            if kind == 'scaled': result[f'{stat}_finish_seconds'] = value
    result.update(status='ok', samples=samples, sample_count=len(samples), score=-result['mean_raw_seconds'])
    return result


def terminal(game, *, descriptor_path, descriptor_sha256, _bound_release=None):
    """Candidate terminal adapter; caller must bind descriptor in its own freeze.

    This is not wired into the old trainer and never changes the old freeze or
    its reward. The returned compact record retains every coverage row and debt.
    """
    if game.failed:
        return dict(status='eliminated', turn=game.turn, mean_raw_seconds=None, samples=[]), None
    if not timing.is_finished_product(game):
        raise BridgeError('episode did not settle naturally')
    release_arg = {} if _bound_release is None else {'_bound_release': _bound_release}
    result = evaluate_finished(game, descriptor_path=descriptor_path, descriptor_sha256=descriptor_sha256,
                               **release_arg)
    rows, preset, export = result['samples'], result['preset'], result['export']
    if (result['status'] != 'ok' or len(rows) != 36 or result['sample_count'] != 36
            or [r['seed'] for r in rows] != list(timing.SEEDS)
            or preset['gate_schedule_sha256'] != timing.GATE_SHA
            or result['engine']['descriptor_sha256'] != descriptor_sha256
            or export['character'] != 'chrono-genesis'):
        raise BridgeError('candidate terminal receipt mismatch')
    compact = dict(status='ok', mean_raw_seconds=result['mean_raw_seconds'],
                   samples=[dict(seed=r['seed'], gate=r['gate_number'], raw_seconds=r['raw_seconds'], rank=r['rank'])
                            for r in rows],
                   display_stats=export['display_stats'], learned_skills=export['learned_skills'],
                   aptitudes=export['aptitudes'], points_remaining=game.skill_pt,
                   native_input_sha256=export['native_input_sha256'], native_skills=export['native_input']['skills'],
                   opponents_sha256=preset['opponents_sha256'], gates_sha256=timing.GATE_SHA, native_calls=1,
                   timing_coverage_complete=result['timing_coverage_complete'],
                   timing_is_estimate=result['timing_is_estimate'],
                   skill_coverage=deepcopy(result['skill_coverage']),
                   coverage_debt=deepcopy(result['skill_coverage']['coverage_debt']),
                   coverage_approximations=deepcopy(result['skill_coverage']['approximations']),
                   not_applicable_proofs=[dict(id=row['id'], name=row['name'], proof=deepcopy(row['not_applicable_proof']))
                                          for row in result['skill_coverage']['rows'] if row.get('not_applicable_proof')],
                   release=dict(descriptor_sha256=result['engine']['descriptor_sha256'],
                                native_sha256=result['engine']['native_sha256'],
                                candidate_manifest_sha256=result['engine']['candidate_manifest_sha256'],
                                native_profile=result['engine']['native_profile'],
                                data_sha256=deepcopy(result['engine']['data_sha256'])))
    if 'jp_scaling_tables' in result['skill_coverage']['catalog']:
        compact['jp_scaling_tables'] = result['skill_coverage']['catalog']['jp_scaling_tables']
    if 'skill_scaling_diagnostics' in rows[0]:
        compact['scenario_data_array'] = export['native_input'].get('scenario_data_array', [])
        compact['skill_scaling_diagnostics'] = [
            dict(seed=r['seed'], player_index=r['player_index'], rows=r['skill_scaling_diagnostics'])
            for r in rows]
    return compact, result
