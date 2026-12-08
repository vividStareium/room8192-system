"""Fixed Japan Cup horse timing for completed local six-card products (stdlib only)."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import sqlite3
import subprocess


REVISION = '83b3ae13f54fceecbc69e45347176986e3cf074a'
MASTER_SHA = '091045a8861278eaac76eeab05fb5f2aaf32c0c563232558860c86d25bb73835'
NATIVE = Path(__file__).resolve().parent / 'native' / 'japan_cup.exe'
SEEDS = tuple(range(240001, 240037))
GATE_DOMAIN_SEEDS = ('4a435f6761746531','4a435f6761746532')
GATE_SHA = 'c10cf5c04d45742ca71c44ad84d07b74d00ba150023e4d5a8377438a5305b081'
FRAMES = (1,1,2,2,3,3,4,4,5,5,6,6,7,7,7,8,8,8)
STATS = ('speed', 'stamina', 'power', 'guts', 'wisdom')
FINISHED_LOG = '练习房结算完成；比赛和粉丝为练习假设或估计，未知项保留。'
SCOPE = ('固定17匹合成参考对手及36个种子。分位数描述该固定样本的离散程度。',
         '采用社区模拟器与固定 Global 参考库；技能适用范围详见逐项覆盖。台服计时精度未经实测。',
         '玩家跑法固定先行、干劲固定普通。输入使用成品显示五维，超1200折算由原生引擎负责。',
         '位置调整、保持持久力、耐力胜负、确保领先等后期机制与台服的逐项一致性未验证。',
         'P10、P90按排序位置 (n−1)q 线性插值；它们不是精度或置信区间。')
SOURCE = 'https://github.com/kachi-dev/uma-race-simulator/tree/' + REVISION


class TimingError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@lru_cache(maxsize=16)
def _canonical_config(deck):
    from practice_room.content.user_island import USER_PRESET, user_island_content
    from practice_room.core.runtime import resolve_runtime
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

    selection = [dict(card_id=key, level=level) for key, level in deck]
    return resolve_runtime(user_island_content(selection), USER_PRESET,
                           episode_behavior=CURRENT_EPISODE_BEHAVIOR)


def require_timing_domain(game):
    """Validate a local user-room episode against the ordered, level-specific profiles."""
    from engine import Practice
    from practice_room.content.user_island import USER_PRESET
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR, require_rules

    try:
        if type(game) is not Practice:
            raise ValueError('缺少本地练习局')
        config = game._config()
        if (config is None or config.episode_behavior != CURRENT_EPISODE_BEHAVIOR
                or config.identity['preset_id'] != USER_PRESET
                or config.identity['character_id'] != 'chrono-genesis'
                or config.identity != game.content_identity):
            raise ValueError('角色、用户房或回合规则不符')
        # card_instances checks the live slots and every effective card field.
        deck = tuple((row['card_id'], row['level']) for row in game.card_instances)
        if config != _canonical_config(deck):
            raise ValueError('卡位或内容与本地目录不符')
        require_rules(game)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise TimingError('wrong_domain', '日本杯计时需要当前时代创世用户房及卡池内合法六卡。') from exc


def _settled(game):
    try:
        return (game.done is True and not game.failed and not game.final_shop and not game.planning
                and not game.pending_events and not game.turn_in_progress and not game._race_pending()
                and FINISHED_LOG in game.log)
    except (AttributeError, TypeError, KeyError):
        return False


def is_finished_product(game):
    """Shared UI gate. The engine also uses done for early exits without a finished product."""
    try:
        require_timing_domain(game)
        if not _settled(game):
            return False
        _export(game)
        return True
    except (ValueError, KeyError, AttributeError, TypeError):
        return False


def _preset():
    return dict(name='日本杯', race_instance_id=101901, race_id=1019, race_number=11,
                course_id=10606, race_type=9, race_type_label='练习赛',
                track='东京', surface='草', distance_m=2400, direction='左',
                season='秋', time_of_day='白天', weather='晴', going='良',
                style='先行', style_id=2, motivation='普通', motivation_id=3,
                field_size=18, player_id='chrono-genesis', preset_id='japan-cup-balanced-gates-v2',
                gate_policy='每18场独立洗牌，36场各闸出现两次；马号等于闸号，枠号按18人规则分配。',
                gate_domain_seeds=list(GATE_DOMAIN_SEEDS), gate_algorithm='domain-separated SplitMix64 / Fisher-Yates',
                gates_per_block=18, appearances_per_gate=2, gate_schedule=[],gate_schedule_sha256=None, opponents=[], opponent_kind='固定合成参考对手', seeds=list(SEEDS))


def _empty():
    r = dict(status='unavailable', error_code=None, reason=None, schema='six-card-japan-cup-timing/v2',
             objective='-mean_raw_seconds', lower_is_better=True, score_higher_is_better=True,
             score=None, export=None, preset=_preset(), samples=[], sample_count=0,
             metric_definitions=dict(primary='raw_seconds',score='-mean_raw_seconds',
                                     display_clock='scaled_seconds', finish_seconds_alias='scaled_seconds',
                                     quantile='linear interpolation at (n-1)*q'),
             engine=dict(name='kachi-dev/uma-race-simulator', revision=REVISION, source=SOURCE,
                         expected_database_sha256=MASTER_SHA,
                         physics_profile='tokyo-2400-senko-phase2-first-quarter/1'), skill_coverage=None,
             physical_summary=None, scaled_summary=None, limitations=list(SCOPE))
    for clock in ('raw','scaled','finish'):
        for stat in ('mean','median','p10','p90'):
            r[f'{stat}_{clock}_seconds'] = None
    return r


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('非法整数：' + label)
    return value


def _number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError('非法正数：' + label)
    return float(value)


def _export(game):
    stats = game.display_stats
    if len(stats) != len(STATS):
        raise ValueError('成品缺少显示五维。')
    stats = [_integer(v,1,4000,'显示五维') for v in stats]
    aptitudes = dict(game.aptitudes)
    for key in ('草地','中距离','前列'):
        if aptitudes.get(key) not in tuple('GFEDCBAS'):
            raise ValueError('成品适性未知：' + key)
    records = [dict((k,row[k]) for k in ('kind','original_id','target_id','original_name','target_name') if k in row)
               for row in game.evolution_history['records']]
    return dict(character='chrono-genesis', character_id=1133, card_id=113301,
                display_stats=dict(zip(STATS,stats)), aptitudes=aptitudes,
                rarity=_integer(game.unique_stars,1,5,'角色星数'),
                learned_skills=list(game.skills), inherited_learned=sorted(game.inherited_learned),
                unique_level=_integer(game.unique_initial_level+game.unique_level_delta,1,6,'固有等级'),
                evolution_records=records, fan_count=_integer(game.fans_estimate,0,2**31-1,'练习粉丝数'),
                fan_estimate_complete=bool(game.fans_complete),
                deck=[dict(card_id=c['card_id'], level=c['level']) for c in game.card_instances])


def _map_skills(game):
    from .skills import map_finished_skills
    return map_finished_skills(game)


def _request(product, coverage):
    skills = []
    ids = set()
    if not isinstance(coverage,dict) or not isinstance(coverage.get('skills'),list) or not isinstance(coverage.get('rows'),list):
        raise ValueError('技能映射未提供逐项覆盖。')
    for row in coverage['skills']:
        ident = _integer(row['id'],1,2**31-1,'技能ID')
        level = _integer(row['level'],1,6,'技能等级')
        if ident in ids:
            raise ValueError('同一原生技能重复提交。')
        ids.add(ident)
        skills.append(dict(id=ident,level=level))
    ranks = 'GFEDCBAS'
    a = product['aptitudes']
    return dict(stats=list(product['display_stats'].values()),turf=1+ranks.index(a['草地']),
                middle=1+ranks.index(a['中距离']),senko=1+ranks.index(a['前列']),
                rarity=product['rarity'],skills=sorted(skills,key=lambda s:s['id']),fan_count=product['fan_count'])


def _json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('原生回执包含重复键。')
    return result


def _stat(path):
    s = path.stat()
    return (str(path),s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino)


@lru_cache(maxsize=16)
def _file_hash(stamp):
    with Path(stamp[0]).open('rb') as src:
        return sha256(src.read()).hexdigest()


def _assets():
    if not NATIVE.is_file():
        raise TimingError('backend_missing','本机尚未安装固定版日本杯原生程序。')
    base = os.environ.get('LOCALAPPDATA')
    if not base:
        raise TimingError('data_missing','未找到日本杯本地数据目录。')
    data = Path(base)/'UmaLegendAgent'/'JapanCup'/REVISION/'data'
    db = data/'master_sim.db'
    if not db.is_file():
        raise TimingError('data_missing','固定 Global 参考库尚未安装。')
    manifest_path = NATIVE.parent/'data_manifest.json'
    if not manifest_path.is_file():
        raise TimingError('data_missing','本地缺少固定数据清单。')
    try:
        manifest = json.loads(manifest_path.read_bytes(),object_pairs_hook=_unique)
        files = manifest['files']
        patch_sha = manifest['community_patch']['sha256']
        if type(patch_sha) is not str or len(patch_sha)!=64 or any(c not in '0123456789abcdef' for c in patch_sha):
            raise ValueError('固定季度窗口补丁指纹无效')
        if manifest['engine_revision'] != REVISION or files['master_sim.db'] != MASTER_SHA:
            raise ValueError('版本不符')
        stamps = []
        for name, expected in sorted(files.items()):
            path = (data / name).resolve()
            if not path.is_relative_to(data.resolve()):
                raise ValueError('数据清单路径越界')
            if not path.is_file():
                raise TimingError('data_missing',f'缺少独立模拟器数据：{name}')
            stamp = _stat(path)
            if _file_hash(stamp) != expected:
                raise TimingError('data_mismatch',f'固定数据哈希不符：{name}')
            stamps.append(stamp)
    except TimingError:
        raise
    except (KeyError,TypeError,ValueError) as exc:
        raise TimingError('data_mismatch','本地模拟器数据清单无效。') from exc
    return _stat(NATIVE),tuple(stamps),patch_sha


def _clock_summary(values):
    ordered = sorted(values)
    def quantile(q):
        pos = (len(ordered)-1)*q
        low = int(pos)
        return ordered[low]+(ordered[min(low+1,len(ordered)-1)]-ordered[low])*(pos-low)
    return dict(mean=statistics.fmean(ordered),median=statistics.median(ordered),
                p10=quantile(.10),p90=quantile(.90))


def _interpret(receipt, request, *, quarter_ids=(203441, 203442, 113301211)):
    if (not isinstance(receipt,dict) or receipt.get('schema') != 'japan-cup-native-v2'
            or receipt.get('engine_revision') != REVISION or receipt.get('course_id') != 10606):
        raise ValueError('日本杯原生回执版本或赛道不符。')
    if 203441 not in receipt.get('alpha_ids',[]):
        raise ValueError('原生程序不含本场203441季度窗口支持；预览回执已停用。')
    coef = _number(receipt['finish_time_coef'],'计时系数')
    if abs(coef-1.18)>1e-5:
        raise ValueError('固定数据的计时系数不符。')
    expected = [s['id'] for s in request['skills']]
    accepted = receipt['submitted_skill_ids']
    if type(accepted) is not list or any(type(i) is not int for i in accepted) or sorted(accepted)!=sorted(expected):
        raise ValueError('原生回执技能与成品提交不一致。')
    conditions = dict(race_instance_id=101901,race_id=1019,race_number=11,race_type=9,
                      ground=1,turn=2,ground_condition=1,weather=1,season=3,time=2,
                      running_style=2,motivation=3)
    if (any(receipt.get(k)!=v for k,v in conditions.items())
            or receipt.get('preset')!='japan-cup-balanced-gates-v2'
            or receipt.get('player_id')!='chrono-genesis'): 
        raise ValueError('固定日本杯赛况不符。')
    opponents = receipt['opponents']
    refs = [r['reference_id'] for r in opponents]
    if (type(opponents) is not list or len(opponents)!=17
            or refs!=[f'ref-{n:02d}' for n in range(1,18)] or any(r.get('synthetic') is not True for r in opponents)
            or receipt['opponents_sha256']!=sha256(_json(opponents)).hexdigest()):
        raise ValueError('合成对手身份不完整。')
    runs = receipt['runs']
    if type(runs) is not list or len(runs)!=len(SEEDS):
        raise ValueError('个人计时必须包含36场。')
    samples = []
    for run in runs:
        gate = _integer(run['gate_number'],1,18,'玩家闸号')
        index = _integer(run['player_index'],0,17,'玩家数组下标')
        number = _integer(run['horse_number'],1,18,'玩家马号')
        frame = _integer(run['frame_number'],1,8,'玩家枠号')
        if (run.get('player_id') != 'chrono-genesis' or index != gate-1 or number!=gate
                or frame!=FRAMES[gate-1]):
            raise ValueError('每场玩家身份、数组下标、马号、枠号或闸号不符。')
        opponent_numbers = run['opponent_horse_numbers']
        if (type(opponent_numbers) is not list or any(type(n) is not int for n in opponent_numbers)
                or opponent_numbers != [n for n in range(1,19) if n!=gate]):
            raise ValueError('合成对手相对顺序或起跑号不符。')
        raw = _number(run['raw_seconds'],'本人冲线秒')
        scaled = _number(run['finish_seconds'],'本人结算秒')
        winner_raw = _number(run['winner_raw_seconds'],'冠军冲线秒')
        winner_scaled = _number(run['winner_finish_seconds'],'冠军结算秒')
        rank = _integer(run['finish_order'],1,18,'终点名次')
        seed = _integer(run['seed'],SEEDS[0],SEEDS[-1],'种子')
        winner_number = _integer(run['winner_number'],1,18,'冠军马号')
        if ((rank==1)!=(winner_number==number) or abs(scaled-_number(run['finish_time_scaled'],'个人结算秒'))>.0001
                or raw + .0001 < winner_raw or
                abs((scaled-winner_scaled)-(raw-winner_raw)*coef) > .002 or
                rank==1 and (abs(raw-winner_raw)>.0001 or abs(scaled-winner_scaled)>.0001)):
            raise ValueError('个人与冠军两个时钟不一致。')
        activations = run['activation_ids']
        if type(activations) is not list or any(type(i) is not int for i in activations):
            raise ValueError('无效技能触发记录。')
        acts, spans = run['activations'],run['skill_spans']
        if (type(acts) is not list or type(spans) is not list
                or any(type(x) is not dict or type(x.get('id')) is not int for x in (*acts,*spans))
                or set(activations)!={a['id'] for a in acts}):
            raise ValueError('逐场玩家技能证据无效。')
        windows = run['quarter_windows']
        if type(windows) is not list:
            raise ValueError('缺少逐场季度抽窗回执。')
        for window in windows:
            start = _number(window['random_start_m'],'抽窗起点')
            end = _number(window['random_end_m'],'抽窗终点')
            if (window['id'] not in quarter_ids or window['id'] not in expected
                    or start<1599.999 or end>1700.001 or abs((end-start)-10)>0.002):
                raise ValueError('固定2400米季度窗口身份或范围不符。')
        samples.append(dict(seed=seed,player_id='chrono-genesis',player_index=index,horse_number=number,
                            frame_number=frame,gate_number=gate,opponent_horse_numbers=opponent_numbers,
                            winner_number=winner_number,
                            rank=rank,raw_seconds=raw,physical_seconds=raw,
                            scaled_seconds=scaled,finish_time_scaled=scaled,finish_seconds=scaled,
                            winner_physical_seconds=winner_raw,winner_raw_seconds=winner_raw,
                            winner_finish_seconds=winner_scaled,
                            field_clock_shift_seconds=winner_scaled-winner_raw*coef,
                            activation_ids=activations,activations=acts,skill_spans=spans,quarter_windows=windows))
    samples.sort(key=lambda s:s['seed'])
    if [s['seed'] for s in samples] != list(SEEDS):
        raise ValueError('个人计时种子缺失或重复。')
    gates = [s['gate_number'] for s in samples]
    for block in (gates[:18],gates[18:]):
        if sorted(block) != list(range(1,19)):
            raise ValueError('每18场必须完整覆盖一次所有闸号。')
    if (receipt.get('gate_schedule')!=gates or receipt.get('gate_schedule_sha256')!=GATE_SHA
            or sha256(_json(gates)).hexdigest()!=GATE_SHA or receipt.get('gate_domain_seeds')!=list(GATE_DOMAIN_SEEDS)):
        raise ValueError('独立闸位域、固定洗牌表或哈希不符。')
    raw_mean = statistics.fmean(s['raw_seconds'] for s in samples)
    scaled_mean = statistics.fmean(s['scaled_seconds'] for s in samples)
    if (abs(raw_mean-_number(receipt['mean_raw_seconds'],'过线均值'))>1e-4
            or abs(scaled_mean-_number(receipt['mean_scaled_seconds'],'结算均值'))>1e-4
            or abs(raw_mean-_number(-receipt['score'],'原生目标符号'))>1e-4):
        raise ValueError('原生个人均值或目标与逐场结果不符。')
    return dict(samples=samples,opponents=opponents,engine_revision=REVISION,coef=coef,
                native_metadata={k:v for k,v in receipt.items() if k not in ('runs','opponents')})


@lru_cache(maxsize=32)
def _run_cached(request_bytes, exe_stamp, data_stamps, patch_sha):
    # Only successful, validated byte strings are cached. Caller-owned JSON is rebuilt each time.
    try:
        completed = subprocess.run([str(NATIVE)],input=request_bytes,capture_output=True,
                                   cwd=NATIVE.parent,timeout=120,check=False,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired as exc:
        raise TimingError('backend_timeout','日本杯原生程序未在时限内完成36场。') from exc
    if completed.returncode:
        detail = completed.stderr.decode('utf8',errors='replace').strip()[:300]
        raise TimingError('backend_failed',f'日本杯原生程序退出 {completed.returncode}。{detail}')
    try:
        raw = json.loads(completed.stdout,object_pairs_hook=_unique)
        if type(raw) is not dict or raw.get('community_patch_sha256') != patch_sha:
            raise ValueError('季度窗口补丁哈希与清单不符')
        checked = _interpret(raw,json.loads(request_bytes))
        return _json(checked)
    except (TypeError,ValueError,KeyError,OverflowError,RecursionError) as exc:
        raise TimingError('invalid_receipt',f'日本杯原生回执核验失败。{exc}') from exc


def _simulate(request):
    exe,assets,patch_sha = _assets()
    evaluated = json.loads(_run_cached(_json(request),exe,assets,patch_sha))
    if (exe,assets,patch_sha) != _assets():
        raise TimingError('backend_changed','日本杯原生程序或数据在计时期间发生变化。')
    evaluated['data_sha256'] = {str(Path(s[0]).relative_to(Path(os.environ['LOCALAPPDATA'])/
                                'UmaLegendAgent'/'JapanCup'/REVISION/'data')).replace('\\','/'):_file_hash(s)
                                for s in assets}
    metadata = evaluated['native_metadata']
    if metadata.get('data_sha256') != evaluated['data_sha256']:
        raise TimingError('data_mismatch','原生程序实际使用的数据指纹与本地核验清单不符。')
    return evaluated,_file_hash(exe)


def evaluate_finished(game):
    """Run fixed 18-horse races. Score is negative mean *player raw* crossing seconds."""
    result = _empty()
    try:
        require_timing_domain(game)
        if not _settled(game):
            raise TimingError('not_finished','需完成终局商店结算；早退、失败和待确认状态不能计时。')
        try:
            product = result['export'] = _export(game)
        except (ValueError,KeyError,TypeError,AttributeError) as exc:
            raise TimingError('invalid_product',f'成品能力无效。{exc}') from exc
        try:
            coverage = _map_skills(deepcopy(game))
            result['skill_coverage'] = coverage
            request = _request(product,coverage)
            product['native_input'] = request
            product['native_input_sha256'] = sha256(_json(request)).hexdigest()
        except (ImportError,FileNotFoundError) as exc:
            raise TimingError('backend_missing' if not NATIVE.is_file() else 'data_missing',
                              f'技能映射、原生程序或参考数据尚未就绪。{exc}') from exc
        except subprocess.TimeoutExpired as exc:
            raise TimingError('skill_catalog_timeout','原生技能目录查询超时。') from exc
        except (AttributeError,KeyError,ValueError,TypeError,sqlite3.Error) as exc:
            raise TimingError('skill_mapping_failed',f'技能映射无效。{exc}') from exc
        evaluated,binary = _simulate(request)
        samples = evaluated['samples']
        by_id = Counter(i for s in samples for i in set(s['activation_ids']))
        coverage['activation_races_by_id'] = {str(s['id']):by_id[s['id']] for s in request['skills']}
        spans = Counter(i for sample in samples for i in {span['id'] for span in sample['skill_spans']})
        coverage['span_races_by_id'] = {str(s['id']):spans[s['id']] for s in request['skills']}
        coverage['draw_condition_audit'] = [
            dict(id=row['id'],conditions=row['per_draw_conditions'],status=row['status'],
                 activation_seeds=[s['seed'] for s in samples if row['id'] in s['activation_ids']],
                 span_seeds=[s['seed'] for s in samples if any(x['id']==row['id'] for x in s['skill_spans'])])
            for row in coverage['rows'] if row.get('per_draw_conditions')]
        coverage['evidence_note'] = '收录、可执行、触发记录和作用区间分别统计；逐场闸号及枠号见 samples。'
        schedule = [{k:s[k] for k in ('seed','player_id','player_index','horse_number','frame_number',
                                        'gate_number','opponent_horse_numbers')} for s in samples]
        metadata = evaluated['native_metadata']
        result['preset'].update(opponents=evaluated['opponents'],opponents_sha256=metadata['opponents_sha256'],
                                gate_schedule=schedule,gate_schedule_sha256=metadata['gate_schedule_sha256'])
        result['engine'].update(native_sha256=binary,database_sha256=MASTER_SHA,data_sha256=evaluated['data_sha256'],
                                community_patch_sha256=metadata['community_patch_sha256'],finish_time_coef=evaluated['coef'],
                                raw_clock='终点插值后的玩家个人模拟物理秒', scaled_clock='乘系数后的个人结算表秒；冠军超窗时全场共同平移',
                                native_metadata=evaluated['native_metadata'])
        for kind,key in (('raw','raw_seconds'),('scaled','scaled_seconds')):
            summary = _clock_summary([s[key] for s in samples])
            result['physical_summary' if kind=='raw' else 'scaled_summary'] = dict(summary)
            for stat,val in summary.items():
                result[f'{stat}_{kind}_seconds'] = val
                if kind=='scaled':
                    result[f'{stat}_finish_seconds'] = val
        result.update(status='ok',samples=samples,sample_count=len(samples),score=-result['mean_raw_seconds'])
    except TimingError as exc:
        result.update(error_code=exc.code,reason=str(exc))
    except OSError as exc:
        result.update(error_code='backend_io_error',reason=f'本地计时文件或程序不可用。{exc}')
    return result
