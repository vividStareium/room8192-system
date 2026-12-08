"""Freeze the Chrono Genesis selector's normal prediction before fresh paired Japan Cup episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import tempfile

from practice_room.advisor import jc_deck_trial as trial
from practice_room.application.ownership import RoomOwner
from practice_room.content.user_island import DEFAULT_DECK, user_deck_pool
import train_jc_deck_trial as clocks


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models/island-jc-deck-selector-v1.json'
REPORT = ROOT / 'models/island-jc-deck-selector-evaluation.json'
SCHEMA = 'chrono-jc-selector-fresh-pairs/v1'
SEEDS = tuple(range(103720, 103736))
ARMS = ('reference', 'selector')
POLICY = '两组共用面板回合规则、事件首项、Practice.recommend 建设；终局由 neutral_shop_advice 按36场日本杯用时选购'
OLD_COMPARISON = '987874d5349cda6bcbd1feb9b46f535db31bc1ba524e814f9cf12fdb49566715'


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def slots(deck):
    return [dict(card_id=c, level=lv) for c, lv in deck]


def deck_tuple(rows):
    if not isinstance(rows,list) or any(type(r) is not dict or
            set(r)!={'card_id','level'} or type(r['card_id']) is not str or type(r['level']) is not int
            for r in rows):
        raise ValueError('需要带实际卡号和收录等级的六槽')
    deck=tuple((r['card_id'],r['level']) for r in rows)
    if deck not in trial.candidates():
        raise ValueError('预测牌组不满足塔克 Lv50、合法目录及冻结槽位约定')
    return deck


def make_freeze(expected_model_sha):
    from practice_room.advisor import jc_deck_policy as selector
    clocks.check_scorer()
    neutral_sha=clocks.check_neutral_shop()
    if file_sha(trial.REPORT)!=OLD_COMPARISON:
        raise ValueError('旧配卡比较指纹变更，请核对来源')
    if file_sha(MODEL)!=expected_model_sha:
        raise ValueError('文件与选卡模型负责人发布的 SHA 不同')
    lock=slots([trial.LOCKED_CARD])
    source_sha=file_sha(Path(selector.__file__))
    model=selector.load_selector(MODEL)
    training=model['training']
    if (training['source_seeds']!=[101000,101001] or training['source_sha256']!=OLD_COMPARISON
            or training['decks']!=45 or training['natural_products']!=90):
        raise ValueError('发布权重的训练来源与预登记的独立确认协议不符')
    prediction=selector.recommend(None,model,character='chrono-genesis',locked=lock,selected=[])
    deck=deck_tuple(prediction['deck'])
    if (prediction['status']!='ready' or prediction['model_sha256']!=expected_model_sha or
            prediction['deck_identity_sha256']!=clocks.digest(slots(deck)) or
            model['frozen_default_deck_sha256']!=prediction['deck_identity_sha256'] or
            file_sha(MODEL)!=expected_model_sha or file_sha(Path(selector.__file__))!=source_sha):
        raise ValueError('选卡返回、槽位或模型文件的指纹不符')
    available={(r['card_id'],r['levels'][0]) for r in user_deck_pool()['cards']}
    chosen={trial.LOCKED_CARD}
    for step in prediction['steps']:
        ranked=step['candidates']
        options=[(r['card_id'],r['level']) for r in ranked]
        pick=(step['selected']['card_id'],step['selected']['level'])
        if (not options or pick!=options[0] or len(options)!=len(set(options))
                or set(options)!=available-chosen or any(not math.isfinite(r['score']) for r in ranked)
                or ranked!=sorted(ranked,key=lambda r:(-r['score'],r['card_id'],r['level']))):
            raise ValueError('逐槽选择与当前可选卡的模型排名不一致')
        chosen.add(pick)
    if len(prediction['steps'])!=5 or chosen!=set(deck):
        raise ValueError('推理步骤没有从锁定槽位补齐其余五张卡')
    return dict(actor='chrono-genesis',character_name='时代创世',locked=lock,model_path=MODEL.name,
                model_sha256=expected_model_sha,selector_source_sha256=source_sha,
                selected_deck=slots(deck),reference_deck=slots(DEFAULT_DECK),
                deck_identity_sha256=prediction['deck_identity_sha256'],prediction=prediction,
                old_comparison_sha256=OLD_COMPARISON,source_seeds=list(SEEDS),arms=list(ARMS),
                selection_training_seeds=[101000,101001],policy=POLICY,
                growing_source_sha256=file_sha(Path(trial.__file__)),
                neutral_sha256=neutral_sha,scorer_files=clocks.SCORER_HASHES,
                native_sha256=trial.NATIVE_SHA,gate_schedule_sha256=trial.timing.GATE_SHA,
                metric='mean_raw_seconds',lower_is_better=True,races_per_horse=36,
                conditions='日本杯，东京草2400左，秋昼晴良，前列，干劲普通，17匹固定合成对手',
                seal_utc=utc_now(),confirmation_horses_at_freeze=0)


def validate_row(row, arm, seed, freeze):
    deck=freeze['selected_deck' if arm=='selector' else 'reference_deck']
    clocks.validate_receipt(row,deck_tuple(deck),seed,True)
    runs=row['raw_seconds']
    gates=row['gates']
    if (row['mean_raw_seconds']!=min(p['mean_raw_seconds'] for p in row['shop_candidates'])
            or row['arm']!=arm or row['freeze_sha256']!=clocks.digest(freeze) or
            row['native_sha256']!=trial.NATIVE_SHA or row['gate_sha256']!=trial.timing.GATE_SHA or
            row['race_seeds']!=list(trial.timing.SEEDS) or len(runs)!=36 or
            len(gates)!=36 or any(sorted(block)!=list(range(1,19)) for block in (gates[:18],gates[18:])) or
            sha256(trial.timing._json(gates)).hexdigest()!=trial.timing.GATE_SHA):
        raise ValueError('育成臂、封存身份或正式36场不符')


def evaluate_one(freeze,arm,seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError('超出本次确认臂或源局范围')
    if (file_sha(Path(trial.__file__))!=freeze['growing_source_sha256'] or
            clocks.check_neutral_shop()!=freeze['neutral_sha256']):
        raise ValueError('养法或终局购技指纹与封存不符')
    clocks.check_scorer()
    deck=deck_tuple(freeze['selected_deck' if arm=='selector' else 'reference_deck'])
    game=trial.grow(deck,seed,timed_shop=True)
    receipt=trial.evaluate_pool_finished(game)
    if receipt['status']!='ok' or receipt['sample_count']!=36:
        raise ValueError(f'正式计时失败：{receipt.get("reason")}')
    preset=receipt['preset']
    if len(preset['opponents'])!=17 or receipt['engine']['native_sha256']!=trial.NATIVE_SHA:
        raise ValueError('计时器或对手不符')
    samples=receipt['samples']
    row=dict(arm=arm,seed=seed,deck_id=clocks.deck_id(deck),deck=receipt['export']['deck'],
             freeze_sha256=clocks.digest(freeze),native_sha256=receipt['engine']['native_sha256'],
             selected_sha256=game.content_identity['selected_sha256'],
             native_input_sha256=receipt['export']['native_input_sha256'],
             opponents_sha256=preset['opponents_sha256'],gate_sha256=preset['gate_schedule_sha256'],
             race_seeds=[r['seed'] for r in samples],gates=[r['gate_number'] for r in samples],
             raw_seconds=[r['raw_seconds'] for r in samples],mean_raw_seconds=receipt['mean_raw_seconds'],
             stats=receipt['export']['display_stats'],skill_coverage=receipt['skill_coverage']['counts'],
             shop='pool_time',neutral_functions_sha256=freeze['neutral_sha256'],
             shop_candidates=game.deck_trial_portfolios)
    validate_row(row,arm,seed,freeze)
    return row


def summarize(records):
    rows={arm:[records[f'{s}/{arm}'] for s in SEEDS] for arm in ARMS}
    if len({r['opponents_sha256'] for group in rows.values() for r in group})!=1:
        raise ValueError('两臂的合成对手身份不一致')
    original=[r['mean_raw_seconds'] for r in rows['reference']]
    selected=[r['mean_raw_seconds'] for r in rows['selector']]
    diffs=[b-a for a,b in zip(original,selected,strict=True)]
    delta=statistics.fmean(diffs)
    half=2.13144954556*statistics.stdev(diffs)/math.sqrt(len(diffs))
    return dict(pairs=len(diffs),fresh_horses=len(original)+len(selected),
                reference_mean_seconds=statistics.fmean(original),selector_mean_seconds=statistics.fmean(selected),
                paired_delta_seconds=delta,ci95_seconds=[delta-half,delta+half],
                selector_faster_pairs=sum(v<0 for v in diffs),paired_differences_seconds=diffs,
                conclusion='selector_faster' if delta+half<0 else 'reference_faster' if delta-half>0
                           else 'inconclusive',unit='育成源局配对，挑战组减原组，95% t 区间')


def evaluation_summary():
    try:
        report=json.loads(REPORT.read_bytes())
        frozen=report['frozen']
        if report['schema']!=SCHEMA or clocks.digest(frozen)!=report['freeze_sha256']:
            raise ValueError('封存指纹不符')
        for field in ('selected_deck','reference_deck'):
            deck_tuple(frozen[field])
        result={k:frozen[k] for k in ('actor','locked','policy','selected_deck','reference_deck',
                                      'model_sha256','deck_identity_sha256','metric','races_per_horse')}
        result.update(status=report['status'],freeze_sha256=report['freeze_sha256'])
        if result['status']=='complete':
            result.update(report['summary'])
        return result
    except (OSError,ValueError,KeyError,TypeError) as exc:
        return dict(status='unavailable',reason=str(exc))


def run(expected_sha,workers,freeze_only=False):
    lock_dir=Path(tempfile.gettempdir())/('uma-jc-selector-'+sha256(str(REPORT.resolve()).encode()).hexdigest()[:20])
    lock_dir.mkdir(exist_ok=True)
    with RoomOwner(lock_dir):
        if REPORT.exists():
            report=json.loads(REPORT.read_bytes())
            freeze=report['frozen']
            if (report['schema']!=SCHEMA or freeze['model_sha256']!=expected_sha or
                    clocks.digest(freeze)!=report['freeze_sha256'] or freeze['source_seeds']!=list(SEEDS)):
                raise ValueError('既有确认属于不同封存，保留文件')
        else:
            freeze=make_freeze(expected_sha)
            report=dict(schema=SCHEMA,status='frozen',freeze_sha256=clocks.digest(freeze),frozen=freeze,records={})
            clocks.save(REPORT,report)
        records=report['records']
        tasks=[]
        for seed in SEEDS:
            for arm in ARMS:
                k=f'{seed}/{arm}'
                if k in records:
                    validate_row(records[k],arm,seed,freeze)
                else:
                    tasks.append((seed,arm))
        if len(records)+len(tasks)!=2*len(SEEDS):
            raise ValueError('报告含未登记的确认局')
        if freeze_only:
            return
        if not tasks and report['status']=='complete':
            if report['summary']!=summarize(records):
                raise ValueError('旧摘要与逐局回执不符')
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(evaluate_one,freeze,arm,seed):(seed,arm) for seed,arm in tasks}
            for future in as_completed(futures):
                seed,arm=futures[future]
                records[f'{seed}/{arm}']=future.result()
                clocks.save(REPORT,report)
                print(f'已保存 {len(records)}/{len(SEEDS)*2} 匹',flush=True)
        report.update(status='complete',summary=summarize(records),finished_utc=utc_now())
        clocks.save(REPORT,report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-sha256',required=True)
    parser.add_argument('--workers',type=int,choices=range(1,6),default=4)
    parser.add_argument('--freeze-only',action='store_true')
    args=parser.parse_args()
    run(args.model_sha256,args.workers,args.freeze_only)

