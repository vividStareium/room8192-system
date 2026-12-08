"""Resolve actual learned identities for the one fixed, offline Japan Cup.

Shop prerequisites, ordinary aliases and evolution records belong to the practice
engine. Race definitions and executable IDs belong to the pinned native build.
No names, definitions, binaries or account data are fetched at runtime.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import json
import operator
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from engine import INHERITED_FIXED
from evolution_rules import RULES
from skill_prices import BWIKI_ROWS, BWIKI_JP_ROWS, BWIKI_VERIFIED_PREDECESSORS, canonical_skill_name
from skill_scores import unique_skill_score


REVISION = '83b3ae13f54fceecbc69e45347176986e3cf074a'
DB_SHA = '091045a8861278eaac76eeab05fb5f2aaf32c0c563232558860c86d25bb73835'
ALPHA_SHA = 'a6ff8655cf64558334a0f1293da4212094f47519cb34dc93fa875d7ffe24b046'
NATIVE_DIR = Path(__file__).resolve().parent/'native'
CHRONO_UNIQUE = 101331
FIXED = dict(running_style=2, distance_type=3, ground_type=1, ground_condition=1,
             course_distance=2400, rotation=2, track_id=10006, season=3, weather=1,
             time=2, motivation=3, is_basis_distance=1, race_id=1019, grade=100,
             is_dirtgrade=0)
OPERATORS = {'==':operator.eq, '!=':operator.ne, '>=':operator.ge, '<=':operator.le,
             '>':operator.gt, '<':operator.lt}
TERM = re.compile(r'([a-z_0-9]+)(==|!=|>=|<=|>|<)(-?\d+)')
STATUSES = ('global','approximate','partial','not_applicable','replaced','duplicate',
            'unknown_id','identity_conflict','missing_engine_data','unsupported_effect','unsupported_condition')


@lru_cache(maxsize=1)
def _identities():
    by_id={int(row[1]):row for row in BWIKI_ROWS}
    by_name=defaultdict(set)
    for sid,row in by_id.items():
        for name in row[2:4]:
            if name:
                by_name[canonical_skill_name(name)].add(sid)
    for sid,jp,tw in BWIKI_JP_ROWS:
        for name in (jp,tw):
            if name:
                by_name[canonical_skill_name(name)].add(int(sid))
    by_page={row[0]:sid for sid,row in by_id.items()}
    parents={}
    unlocks=defaultdict(set)
    for sid,row in by_id.items():
        if row[4] not in ('普通','传说'):
            continue
        child=by_page.get('繁/'+str(row[8]))
        if child is not None and child!=sid and by_id[child][4] in ('普通','传说'):
            unlocks[child].add(sid)
        explicit=BWIKI_VERIFIED_PREDECESSORS.get(row[0])
        page=explicit[0] if explicit else '繁/'+str(row[7])
        parent=by_page.get(page)
        if parent is not None and parent!=sid and by_id[parent][4] in ('普通','传说'):
            parents[sid]=parent
    for child,lower in unlocks.items():
        if child not in parents and len(lower)==1:
            parents[child]=next(iter(lower))
    from practice_room.tw_data import get_tw_data
    tw = get_tw_data()
    for sid, record in tw.skill_by_id.items():
        if sid not in by_id:
            raw = record['source']['skill_data']
            if sid == CHRONO_UNIQUE or raw['rarity'] in (3, 4, 5):
                kind = '独特'
            elif raw['rarity'] == 6:
                kind = '进化'
            elif raw['unique_skill_id_1'] or raw['unique_skill_id_2']:
                kind = '普通·继承'
            else:
                kind = '普通'
            by_id[sid] = (None, sid, record['name_zh_tw'], None, kind, '')
    for name, ids in tw.aliases.items():
        by_name[name].update(ids)
    for sid in tw.positive_costs:
        parents.pop(sid, None)
    parents.update(tw.predecessors)
    return by_id,by_name,parents


def _ids(name):
    by_id,by_name,_=_identities()
    if not isinstance(name,str) or not name:
        return set()
    if name.isascii() and name.isdecimal():
        sid=int(name)
        return {sid} if sid in by_id else set()
    return by_name.get(canonical_skill_name(name),set())


def _ancestors(sid):
    parents=_identities()[2]
    seen={sid}
    while sid in parents:
        sid=parents[sid]
        if sid in seen:
            raise ValueError('技能前置图存在循环')
        seen.add(sid)
        yield sid


@dataclass
class SkillCatalog:
    global_rows: dict
    alpha_rows: dict
    admitted: frozenset
    excluded: dict
    partial: frozenset
    metadata: dict
    tw_rows: dict = field(default_factory=dict)
    partial_reasons: dict = field(default_factory=dict)
    jp_scaling: dict = field(default_factory=dict)
    jp_tables: dict | None = None
    wiki_rules: dict = field(default_factory=dict)


def _checked(path,expected):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError(f'日本杯技能资料哈希不符：{path.name}')
    return raw


def _stamp(path):
    st=path.stat()
    return str(path),st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_ino


def load_skill_catalog():
    local=os.environ.get('LOCALAPPDATA')
    if not local:
        raise FileNotFoundError('未找到用户本地日本杯技能资料目录')
    data=Path(local)/'UmaLegendAgent'/'JapanCup'/REVISION/'data'
    exe=NATIVE_DIR/'japan_cup.exe'
    manifest=NATIVE_DIR/'data_manifest.json'
    spec=json.loads(manifest.read_bytes())
    if spec['engine_revision']!=REVISION or spec['files']['master_sim.db']!=DB_SHA:
        raise ValueError('日本杯技能清单版本不符')
    overlays=[p for p in spec['files'] if Path(p).name.startswith('alpha') and p.endswith('.json')]
    if len(overlays)!=1 or Path(overlays[0]).name!=overlays[0] or spec['alpha_sha256']!=ALPHA_SHA:
        raise ValueError('缺少匹配的日本杯补充技能清单')
    overlay=data/overlays[0]
    return _load(_stamp(exe),_stamp(manifest),_stamp(data/'master_sim.db'),_stamp(overlay))


@lru_cache(maxsize=3)
def _load(exe_stamp,manifest_stamp,db_stamp,alpha_stamp):
    exe,manifest,db,alpha=(Path(stamp[0]) for stamp in (exe_stamp,manifest_stamp,db_stamp,alpha_stamp))
    spec=json.loads(manifest.read_bytes())
    _checked(db,DB_SHA)
    alpha_raw=_checked(alpha,spec['files'][alpha.name])
    alpha_rows={int(k):v for k,v in json.loads(alpha_raw).items()}
    if set(alpha_rows)!=set(spec['alpha_ids']):
        raise ValueError('安装的补充技能 ID 不符')
    db_uri=db.resolve().as_uri()+'?mode=ro&immutable=1'
    conn=sqlite3.connect(db_uri,uri=True)
    try:
        conn.row_factory=sqlite3.Row
        global_rows={s['id']:dict(s) for s in conn.execute('SELECT * FROM skill_data')}
    finally:
        conn.close()
    if len(global_rows)!=752:
        raise ValueError('Global 技能数量不符')
    try:
        proc=subprocess.run([str(exe),'--skill-catalog'],cwd=exe.parent,capture_output=True,
                            timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError('读取日本杯原生技能清单超时') from exc
    if proc.returncode:
        raise ValueError('原生技能清单读取失败：'+proc.stderr.decode('utf8','replace')[:250])
    info=json.loads(proc.stdout)
    if (info.get('schema')!='japan-cup-catalog-v1' or info.get('engine_revision')!=REVISION
            or info.get('global_db_sha256')!=DB_SHA):
        raise ValueError('原生技能清单与安装版本不匹配')
    admitted=frozenset(info['supported_ids'])
    if (any(type(i) is not int for i in admitted) or not admitted<=(global_rows.keys()|alpha_rows.keys())
            or set(info['alpha_ids'])!=set(alpha_rows)):
        raise ValueError('原生技能清单引用未安装的 ID')
    excluded={r['id']:r['reason'] for r in info['excluded']}
    partial=frozenset(info.get('partial_ids',()))
    if not partial<=admitted or admitted & excluded.keys():
        raise ValueError('原生技能的收录状态冲突')
    meta=dict(engine_revision=REVISION,global_count=len(global_rows),global_db_sha256=DB_SHA,
              alpha_origin=spec['alpha_origin'],alpha_origin_sha256=ALPHA_SHA,
              alpha_subset_sha256=spec['files'][alpha.name],alpha_ids=sorted(alpha_rows),
              native_admitted_count=len(admitted),partial_ids=sorted(partial))
    return SkillCatalog(global_rows,alpha_rows,admitted,excluded,partial,meta)


def _impossible(expr):
    """An OR of AND groups is impossible only when every group has a fixed false term."""
    if not expr:
        return False
    for group in expr.split('@'):
        for term in group.split('&'):
            match=TERM.fullmatch(term.strip())
            if match:
                field,op,text=match.groups()
                if field in FIXED and not OPERATORS[op](FIXED[field],int(text)):
                    break
        else:
            return False
    return True


def _branches(sid,catalog):
    if sid in catalog.tw_rows:
        return [(d['precondition'], d['condition']) for d in catalog.tw_rows[sid]['details']
                if any(a['ability_type'] for a in d['abilities'])]
    if sid in catalog.global_rows:
        r=catalog.global_rows[sid]
        return [(r[f'precondition_{i}'],r[f'condition_{i}']) for i in (1,2)
                if any(r[f'ability_type_{i}_{j}'] for j in (1,2,3))]
    return [(b.get('precondition',''),b['condition']) for b in
            catalog.alpha_rows.get(sid,{}).get('alternatives',[]) if b.get('effects')]


def _course_tag_excludes(sid):
    tag=_identities()[0][sid][5] or ''
    terms={t.strip() for t in tag.split(',') if t.strip()}
    # Compare only an unambiguous set of alternatives on a single axis.
    for names,current in (({'短距離','一哩','中距離','長距離'},'中距離'),
                          ({'領頭','前列','居中','後追'},'前列'),({'草地','沙地'},'草地')):
        if terms and terms<=names and current not in terms:
            return tag
    return None


def _admission(row,catalog):
    sid=row['id']
    branches=_branches(sid,catalog)
    draw_terms={}
    for pre,cond in branches:
        for part in re.split(r'[@&]',(pre or '')+'@'+(cond or '')):
            match=TERM.fullmatch(part)
            if match and match[1] in ('gate_number','gate_number_rate','post_number','post_number_rate'):
                draw_terms[part]=match[1]
    if draw_terms:
        row['per_draw_conditions']=sorted(set(draw_terms.values()))
        row['draw_terms']=sorted(draw_terms)
    origin=('global' if sid in catalog.global_rows else 'alpha' if sid in catalog.alpha_rows else 'local_identity')
    row['source']='tw_master' if sid in catalog.tw_rows else origin
    if branches and all(_impossible(pre) or _impossible(cond) for pre,cond in branches):
        return 'not_applicable','至少一个固定杯赛条件排除了每条发动分支'
    if not branches and (tag:=_course_tag_excludes(sid)):
        return 'not_applicable','本地身份表限制：'+tag
    if sid in catalog.admitted:
        if sid in catalog.tw_rows:
            if sid in catalog.partial:
                return 'partial', catalog.partial_reasons[sid]
            # Keep the existing coverage feature layout used by frozen networks.
            return 'global', '台服 master 定义已提交到原生赛模，实际发动按逐场回执统计'
        if sid in catalog.partial:
            if sid==CHRONO_UNIQUE:
                return 'partial','本人固有按本赛道分支的基准8秒计自身速度；未实现42型对两项角色进化技的倍时'
            return 'partial','仅提交原生程序明确开放的部分效果'
        if sid in catalog.alpha_rows:
            text='补充表按单次发动、常规优先级、无额外标签建模'
            if sid in (210361,210362):
                text+='；本赛道以剩余距离不超过525米近似最后直线'
            if sid in (203441,203442,113301211):
                text+='；东京2400米按公开社区阶段窗近似终盘初段的前四分之一，逐场判定实际发动'
            if sid in (113301111,113301211):
                text+='；按角色进化技基准持续时间，未叠加本人固有42型倍时'
            return 'approximate',text
        return 'global','固定 Global 定义，原生程序收录；实际发动由本场状态决定'
    if sid in catalog.excluded:
        reason=str(catalog.excluded[sid])
        status='unsupported_condition' if any(t in reason.lower() for t in ('trigger','condition','keyword')) else 'unsupported_effect'
        return status,reason
    if sid==CHRONO_UNIQUE:
        return 'unsupported_effect','本人固有含 42 型时间效果；当前引擎未开放该 ID'
    if sid in (203441,203442,113301211):
        return 'unsupported_condition','已知身份；定义含 phase_firstquarter 或 phase_firstquarter_random，桥接器未开放'
    return 'missing_engine_data','本地身份已识别，固定赛模没有可提交的完整定义'


def _valid_evolutions(game):
    history=getattr(game,'evolution_history',None)
    if not isinstance(history,dict) or history.get('version')!=2 or not isinstance(history.get('records'),list):
        return {}
    available=game._skill_binding().evolution_ids
    result={}
    originals=set()
    owned=Counter(next(iter(ids)) for name in game.skills if len(ids:=_ids(name))==1)
    for rec in history['records']:
        if not isinstance(rec,dict):
            return {}
        tid=rec.get('target_id')
        rule=RULES.get(tid) if isinstance(tid,str) else None
        if (rule is None or tid not in available or rec.get('original_id')!=rule.original_id
                or rec.get('kind')!=rule.kind or rule.original_id in originals
                or owned[int(tid)]!=1 or owned[int(rule.original_id)]!=0
                or _ids(rec.get('original_name'))!={int(rule.original_id)}
                or _ids(rec.get('target_name'))!={int(tid)}):
            return {}
        originals.add(rule.original_id)
        result[int(tid)]=int(rule.original_id)
    return result


def map_finished_skills(game,catalog=None):
    """JSON-ready learned ledger and exact native submissions, in learned order."""
    from .timing import require_timing_domain
    require_timing_domain(game)
    if not game.done or game.failed or game.final_shop or not game._skill_binding().chrono:
        raise ValueError('技能计时映射需要已结算的时代创世六卡成品')
    if catalog is None:
        catalog=load_skill_catalog()
    by_id=_identities()[0]
    inherited={canonical_skill_name(n) for n in game.inherited_learned}
    conflicts={canonical_skill_name(n) for n in game.inherited_hint_conflicts}
    inherited_groups={canonical_skill_name(n) for n in INHERITED_FIXED}
    evos=_valid_evolutions(game)
    owned_name=canonical_skill_name(game._unique_name())
    rows=[]
    for name in game.skills:
        ids=_ids(name)
        row=dict(name=name,id=None,level=1,kind='ordinary',status=None,reason='',source='local_identity')
        rows.append(row)
        if not ids:
            row.update(status='unknown_id',reason='本地姓名与精确 ID 无绑定')
            continue
        key=canonical_skill_name(name)
        if ((key==owned_name or name==str(CHRONO_UNIQUE)) and key not in inherited
                and game._config().identity['character_id']=='chrono-genesis'):
            ids=ids & {CHRONO_UNIQUE}
            row['kind']='unique'
        elif (key not in conflicts and name.isascii() and name.isdecimal() and len(ids) == 1
              and by_id[next(iter(ids))][4] == '普通·继承'):
            row['kind'] = 'inherited'
        elif key in inherited and key in inherited_groups and key not in conflicts:
            ids={i for i in ids if by_id[i][4]=='普通·继承'}
            row['kind']='inherited'
        elif key in inherited or key in conflicts:
            ids=set()
        else:
            ids={i for i in ids if by_id[i][4] not in ('独特','普通·继承')}
        if len(ids)!=1:
            row.update(status='identity_conflict',reason='同名、本体/继承或技能身份未能唯一绑定',
                       candidates=sorted(_ids(name)))
            continue
        sid=row['id']=next(iter(ids))
        if row['kind']=='unique':
            a,b=game.unique_initial_level,game.unique_level_delta
            level=a+b if type(a) is int and type(b) is int else None
            if unique_skill_score(game.unique_stars,level) is None:
                row.update(level=None,status='identity_conflict',reason='固有等级超出可辨识的星数/等级范围')
                continue
            row['level']=level
        if by_id[sid][4]=='进化':
            row['kind']='evolved'
            if sid not in evos:
                row.update(status='identity_conflict',reason='没有与角色或剧本绑定一致的进化结算记录')
            else:
                row['original_id']=evos[sid]
    # A learned upgrade takes the place of its prerequisites even when the
    # newer effect is missing from the race engine. Do not race the lower tier.
    replaced={}
    for row in rows:
        sid=row['id']
        if sid is None or row['status'] is not None:
            continue
        origin=row.get('original_id',sid)
        for old in _ancestors(origin):
            replaced[old]=sid
        if origin!=sid:
            replaced[origin]=sid
    seen=set()
    skills=[]
    for row in rows:
        sid=row['id']
        if row['status'] is not None:
            continue
        if sid in replaced:
            top=replaced[sid]
            while top in replaced:
                top=replaced[top]
            row.update(status='replaced',superseded_by=top,reason='较高已学阶级或已结算进化取代此前置')
        elif sid in seen:
            row.update(status='duplicate',reason='同一个已学 ID 已计入一次')
        else:
            row['status'],row['reason']=_admission(row,catalog)
            if (row['status'] in ('global','approximate','partial')
                    or row['status'] == 'not_applicable' and sid in catalog.tw_rows and sid in catalog.admitted):
                # Presence can affect another skill even if this one's own condition is false.
                skills.append(dict(id=sid,level=row['level']))
        seen.add(sid)
    total=Counter(r['status'] for r in rows)
    counts={k:total[k] for k in STATUSES}
    counts.update(learned=len(rows),submitted=len(skills))
    return dict(skills=skills,rows=rows,counts=counts,catalog=deepcopy(catalog.metadata))
