"""Offline skill ownership evidence for support rules that count speed skills."""
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3

from practice_room.japan_cup import skills as native
from skill_prices import canonical_skill_name


# kachi-dev/uma-race-simulator, native.REVISION, src/sim/skill/ability.rs.
# 21/22 change current speed and 27 changes target speed. 1 changes the
# underlying Speed stat, 28 changes lane movement, and 31 changes acceleration.
_SPEED_TYPES = {21, 22, 27}
_OTHER_TYPES = {*range(1, 15), 28, 29, 30, 31, 32, 35, 36, 37, 38, 42}
_SLOTS = tuple(f'{branch}_{slot}' for branch in (1, 2) for slot in (1, 2, 3))


def _classify(effects):
    if any(kind in _SPEED_TYPES and target == 1 and value > 0
           for kind, target, value in effects):
        return 'speed'
    if effects and all(kind in _SPEED_TYPES or kind in _OTHER_TYPES
                       for kind, _, _ in effects):
        return 'non_speed'
    return 'unknown'


@lru_cache(maxsize=4)
def _read_database(stamp):
    path = Path(stamp[0])
    native._checked(path, native.DB_SHA)
    columns = ', '.join(f'ability_type_{slot}, target_type_{slot}, float_ability_value_{slot}'
                        for slot in _SLOTS)
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        return {sid: _classify(tuple(effect for effect in zip(values[::3], values[1::3], values[2::3])
                                    if effect[0]))
                for sid, *values in db.execute(f'SELECT id, {columns} FROM skill_data')}


@lru_cache(maxsize=4)
def _read_overlay(stamp, manifest_stamp):
    path = Path(stamp[0])
    spec = json.loads(Path(manifest_stamp[0]).read_bytes())
    if spec['engine_revision'] != native.REVISION or spec['alpha_sha256'] != native.ALPHA_SHA:
        raise ValueError('补充技能清单版本不符')
    rows = json.loads(native._checked(path, spec['files'][path.name]))
    if {int(sid) for sid in rows} != set(spec['alpha_ids']):
        raise ValueError('补充技能 ID 与清单不符')
    return {int(sid): _classify(tuple((effect['type'], effect['target'], effect['modifier'])
                                     for branch in row['alternatives'] for effect in branch['effects']))
            for sid, row in rows.items()}


def _installed_types():
    local = os.environ.get('LOCALAPPDATA')
    if not local:
        return {}, {'LOCALAPPDATA': '未找到离线日本杯技能数据目录'}
    data = Path(local) / 'UmaLegendAgent' / 'JapanCup' / native.REVISION / 'data'
    effects, errors = {}, {}
    # The base database takes precedence, as it does in the native catalog.
    for name in ('alpha_selected.json', 'master_sim.db'):
        try:
            stamp = native._stamp(data / name)
            if name == 'master_sim.db':
                effects.update(_read_database(stamp))
            else:
                manifest = native._stamp(native.NATIVE_DIR / 'data_manifest.json')
                effects.update(_read_overlay(stamp, manifest))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            errors[name] = str(error)
    return effects, errors


def owned_speed_skills(game):
    """Report verified speed/non-speed IDs and unresolved holdings from Practice.skills.

    Only the effective learned tier counts. Identity comes from explicit native
    IDs or the local ID/alias catalog, and effects come from the pinned offline
    data. Hints, race eligibility and race-clock support are irrelevant here.
    """
    if not game.skills:
        return dict(speed_ids=(), non_speed_ids=(), unknown={}, data_errors={})
    effects, errors = _installed_types()
    by_id = native._identities()[0]
    inherited = {canonical_skill_name(name) for name in getattr(game, 'inherited_learned', ())}
    conflicts = {canonical_skill_name(name) for name in getattr(game, 'inherited_hint_conflicts', ())}
    unique = canonical_skill_name(game._unique_name())
    owned, unknown = {}, {}
    for name in game.skills:
        if type(name) is int or (isinstance(name, str) and name.isascii() and name.isdecimal()):
            candidates = {int(name)}
        elif isinstance(name, str):
            key = canonical_skill_name(name)
            candidates = native._ids(name)
            if key in conflicts:
                candidates = set()
            elif key in inherited:
                candidates = {sid for sid in candidates if by_id[sid][4] == '普通·继承'}
            elif key == unique:
                candidates = {sid for sid in candidates if by_id[sid][4] == '独特'}
            else:
                candidates = {sid for sid in candidates if by_id[sid][4] not in ('独特', '普通·继承')}
        else:
            candidates = set()
        if len(candidates) == 1:
            owned.setdefault(next(iter(candidates)), name)
        else:
            unknown[str(name)] = 'missing_or_ambiguous_skill_id'

    evolved = native._valid_evolutions(game)
    replaced = set(evolved.values())
    for sid in owned:
        replaced.update(native._ancestors(evolved.get(sid, sid)))
    speed, non_speed = [], []
    for sid, name in owned.items():
        if sid in replaced:
            continue
        match effects.get(sid):
            case 'speed':
                speed.append(sid)
            case 'non_speed':
                non_speed.append(sid)
            case classification:
                reason = 'missing_effect_data' if classification is None else 'unsupported_effect_type'
                unknown[str(name)] = reason
    return dict(speed_ids=tuple(speed), non_speed_ids=tuple(non_speed), unknown=unknown, data_errors=errors)
