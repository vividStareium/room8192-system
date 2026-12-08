"""Read-only shopping policy for Chrono's fixed, local Japan Cup time trial."""
from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path

from engine import skill_id
from practice_room.japan_cup import skills as mapping, timing
from . import skill_budget
from .event_runner import _require_six_card_episode

SCHEMA = 'six-card-jc-shop/paired-ridge-v1'
MODEL_PATH = Path(__file__).resolve().parents[2] / 'models/island-six-jc-shop-v1.json'
MID_TURNS = (48, 60)
MAX_TIMED_PLANS = 6
NATIVE_SHA = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'
ADMITTED = frozenset(('global', 'approximate', 'partial'))


def covariates(stats, aptitudes):
    """Current displayed attributes and relevant aptitude covariates, without future data."""
    return [1., *(max(-2., min(2., (x-1200)/500)) for x in stats),
            *(('GFEDCBAS'.index(aptitudes[k])-6)/3 for k in ('中距离','草地','前列'))]


def pair_bin(a, b):
    a,b=sorted((a,b))
    return ((a*73856093) ^ (b*19349663)) % 32


def load_shop_model(path=None):
    data=json.loads(Path(path or MODEL_PATH).read_text('utf8'))
    if (data['schema'] != SCHEMA or data['native_sha256'] != NATIVE_SHA
            or data['gate_sha256'] != timing.GATE_SHA or data['objective'] != 'paired_mean_raw_seconds_saved'
            or not data['weights'] or len(data['pair_weights']) != 32):
        raise ValueError('日本杯购物模型与计时协议不一致')
    for key, w in data['weights'].items():
        if not key.isdecimal() or len(w)!=9 or data['counts'].get(key,0)<1:
            raise ValueError('日本杯技能权重或实测样本数无效')
    if any(type(v) not in (float,int) or not math.isfinite(v)
           for w in [*data['weights'].values(),data['pair_weights']] for v in w):
        raise ValueError('日本杯技能权重非有限数')
    return data


def _resolve(game, name, inherited, catalog):
    ids=mapping._ids(name)
    table=mapping._identities()[0]
    if skill_id(name) in game.inherited_hint_conflicts:
        return None,'identity_conflict'
    if name==game._unique_name():
        ids=ids & {mapping.CHRONO_UNIQUE}
    elif inherited:
        ids={i for i in ids if table[i][4]=='普通·继承'}
    else:
        ids={i for i in ids if table[i][4] not in ('普通·继承','独特')}
    if len(ids)!=1:
        return None, 'identity_conflict' if ids else 'unknown_id'
    ident,=ids
    if table[ident][4]=='进化' and ident not in mapping._valid_evolutions(game):
        return ident,'identity_conflict'
    status,_=mapping._admission({'id':ident},catalog)
    return ident,status


def _proposal(game, model, rows, early):
    catalog=mapping.load_skill_catalog()
    weights={int(k):v for k,v in model['weights'].items()}
    cov=covariates(game.display_stats,game.aptitudes)
    effects={i:sum(a*b for a,b in zip(w,cov,strict=True)) for i,w in weights.items()}
    owned=set()
    hidden=set()
    for name in game.skills:
        i,status=_resolve(game,name,skill_id(name) in game.inherited_learned,catalog)
        if i is not None and status not in ('unknown_id','identity_conflict'):
            hidden.update(mapping._ancestors(i))
            if status in ADMITTED:
                owned.add(i)
    owned=frozenset((owned-hidden) & effects.keys())
    packages={}
    unknown=[]
    specialized=set()
    unlabelled_draw=[]
    for n,r in rows.items():
        if r['learned']:
            continue
        i,status=_resolve(game,n,n in game.inherited_hints,catalog)
        if r['cost'] is None or status not in ADMITTED or i not in effects:
            reason=('price_unknown' if r['cost'] is None else status if status not in ADMITTED
                    else 'no_paired_time_label')
            unknown.append(dict(name=n,display_name=skill_budget._display(n),native_id=i,status=reason))
            if reason=='no_paired_time_label':
                admission={'id':i}
                mapping._admission(admission,catalog)
                if admission.get('per_draw_conditions'):
                    unlabelled_draw.append(n)
            continue
        if status in ('partial','approximate'):
            unknown.append(dict(name=n,display_name=skill_budget._display(n),native_id=i,status=status))
        packages[n]=i
        tag=mapping._identities()[0][i][5] or ''
        if '先行' in tag or '前列' in tag or '中距' in tag:
            specialized.add(n)

    def prereqs(n):
        path=[]
        while n is not None and n not in path:
            row=rows.get(n)
            if row is None or row['cost'] is None:
                return ()
            path.append(n)
            if row['prerequisite_met']:
                return tuple(reversed(path))
            n=row['prerequisite']
        return ()

    # Prerequisite packages can contain a mapped lower tier with no direct
    # time label. It is a mandatory paid intermediate, not a zero-second label.
    paths={n:prereqs(n) for n in packages}
    order=sorted((n for n,p in paths.items() if p),key=lambda n:(len(paths[n]),n))
    pair_weights=model['pair_weights']

    @lru_cache(maxsize=8192)
    def valuation(ids):
        ordered=sorted(ids)
        return (sum(effects[i] for i in ordered)
                +sum(pair_weights[pair_bin(i,j)] for p,i in enumerate(ordered) for j in ordered[:p]))

    if early:
        choices=[]
        for n in order:
            if len(paths[n])==1 and rows[n]['cost']<=game.skill_pt:
                i=packages[n]
                active=(owned - set(mapping._ancestors(i))) | {i}
                gain=valuation(active)-valuation(owned)
                if gain>0:
                    choices.append((gain/max(1,rows[n]['cost']),gain,n))
        path=(max(choices)[2],) if choices else ()
        return [('early_candidate',path)],unknown

    # Width per spending band bounds large catalogs while retaining cheap
    # alternatives. Native active IDs model replacements and saturation.
    initial=(0,(),owned)
    beam=[initial]
    for n in order:
        i=packages[n]
        removes=set(mapping._ancestors(i))
        pool={}
        for cost,plan,active in beam:
            pool[(active,cost)]=(cost,plan,active)
            suffix=tuple(k for k in paths[n] if k not in plan)
            total=cost+sum(rows[k]['cost'] for k in suffix)
            if total<=game.skill_pt and suffix:
                next_ids=(active-removes)|{i}
                pool.setdefault((next_ids,total),(total,plan+suffix,next_ids))
        bands={}
        for state in pool.values():
            band=state[0]*16//max(game.skill_pt,1)
            bands.setdefault(band,[]).append(state)
        beam=[]
        for choices in bands.values():
            choices.sort(key=lambda s:(-valuation(s[2]),s[0],s[1]))
            beam.extend(choices[:4])
    beam.sort(key=lambda s:(-valuation(s[2]),s[0],s[1]))
    best=beam[0][1]
    style=max(beam,key=lambda s:(len(specialized.intersection(s[1])),valuation(s[2]),-s[0]))[1]
    # Include a materially different legal portfolio, not just a permutation.
    target=set(best)
    alternative=next((p for _,p,_ in beam if len(target.symmetric_difference(p))>=3),())
    lean=next((p for c,p,_ in beam if c<=game.skill_pt*.72),())
    fourth=('reserve',lean)
    # Give a genuinely offered gate-specific skill missing from training one
    # paired physical trial without inventing a learned coefficient for it.
    for n in sorted(unlabelled_draw,key=lambda k:(rows[k]['cost'],k)):
        prefix=prereqs(n)
        cost=sum(rows[k]['cost'] for k in prefix)
        if not prefix or cost>game.skill_pt:
            continue
        path=list(prefix)
        for k in best:
            if k in path or (not rows[k]['prerequisite_met'] and rows[k]['prerequisite'] not in path):
                continue
            if cost+rows[k]['cost']<=game.skill_pt:
                path.append(k)
                cost+=rows[k]['cost']
        fourth=('draw_condition_trial',tuple(path))
        break
    return [('learned',best),('senko_middle',style),('alternative',alternative),fourth],unknown


def _purchase(game, names, rows):
    sim=deepcopy(game)
    sim.skill_shop=skill_budget._shop_reader(sim,rows)
    steps=[]
    for n in names:
        before=sim.skill_pt
        sim.buy_skill(n)
        r=rows[n]
        if before-sim.skill_pt!=r['cost']:
            raise ValueError('日本杯商店报价已发生变化')
        steps.append(dict(name=n,display_name=skill_budget._display(n),cost=r['cost'],
                          points_before=before,points_after=sim.skill_pt,prerequisite=r['prerequisite']))
    del sim.skill_shop
    return sim,steps


def shop_advice(game,model,*,mode='official',pool=False):
    """Official final choices are reranked by paired physical seconds on finished copies."""
    if pool is True:
        from .jc_coach_runner import require_pool_coach
        require_pool_coach(game)
    elif pool is False:
        _require_six_card_episode(game)
    else:
        raise ValueError('卡池推理必须明确指定布尔值')
    if mode not in ('official','proxy','early_candidate'):
        raise ValueError('未知日本杯购物模式')
    final=bool(game.final_shop)
    result=dict(status='wait',phase='final_shop' if final else 'midgame',steps=[],points_before=game.skill_pt,
                points_after=game.skill_pt,mean_raw_seconds=None,candidates=[],unknown=[],mode=mode,
                sample_count=0,selected='wait',delta_vs_budget_seconds=None,
                limits=['仅比较已列候选；未提交或未覆盖的技能效果保留未知。已结算进化按引擎身份处理，本策略不会主动执行新进化。'])
    if pool:
        result['limits'].append('沿用原六卡购技权重外推，未按混合组重新训练。')
    if game.done or game.failed or game.pending_events or game.planning or game.turn_in_progress or game._race_pending():
        result['status']='blocked'
        return result
    if not final and (mode!='early_candidate' or game.turn not in MID_TURNS or not game.legal_actions()):
        return result
    rows={r['name']:r for r in game.skill_shop()}
    proposals,result['unknown']=_proposal(game,model,rows,not final)
    if not final or mode=='proxy':
        label,names=proposals[0]
        sim,steps=_purchase(game,names,rows)
        result.update(status='ready' if final or steps else 'wait',steps=steps,points_after=sim.skill_pt,selected=label)
        result['limits'].append('当前合法报价上的学习代理；没有计成品用时。')
        return result

    return _compare(game, rows, proposals, result)


def _compare(game, rows, proposals, result):
    """One physical clock and one native coverage contract for both domains."""
    budget=skill_budget.skill_advice(game)
    if budget['status']!='ready':
        raise ValueError('无法取得同一终局评分预算基线')
    plans=[('rating_budget',tuple(s['name'] for s in budget['steps'])),('wait',()),*proposals]
    if len(plans)>MAX_TIMED_PLANS or len({label for label,_ in plans})!=len(plans):
        raise ValueError('日本杯候选数或标签重复')
    compared={}
    for label,names in plans:
        key=frozenset(names)
        if key in compared:
            compared[key]['aliases'].append(label)
            continue
        sim,steps=_purchase(game,names,rows)
        sim.finish_episode()
        receipt=timing.evaluate_finished(sim)
        if (receipt.get('status')!='ok' or receipt['engine']['native_sha256']!=NATIVE_SHA
                or receipt['preset']['gate_schedule_sha256']!=timing.GATE_SHA or len(receipt['samples'])!=36):
            raise ValueError('日本杯真实计时未完成：'+str(receipt.get('reason')))
        compared[key]=dict(label=label,aliases=[label],steps=steps,points_after=sim.skill_pt,
                           mean_raw_seconds=receipt['mean_raw_seconds'],sample_count=36,
                           raw_seconds=[s['raw_seconds'] for s in receipt['samples']],
                           draw_conditions=receipt['skill_coverage']['draw_condition_audit'],
                           known_total=sim.score(),native_input_sha256=receipt['export']['native_input_sha256'],
                           coverage=receipt['skill_coverage']['counts'])
    candidates=sorted(compared.values(),key=lambda r:(r['mean_raw_seconds'],-r['known_total'],-r['points_after'],r['label']))
    best=candidates[0]
    base=next(r for r in candidates if 'rating_budget' in r['aliases'])
    for row in candidates:
        row['delta_vs_budget_seconds']=base['mean_raw_seconds']-row['mean_raw_seconds']
    result.update(status='ready',steps=best['steps'],points_after=best['points_after'],selected=best['label'],
                  mean_raw_seconds=best['mean_raw_seconds'],candidates=candidates,sample_count=36,
                  gate_schedule_sha256=timing.GATE_SHA,
                  delta_vs_budget_seconds=best['delta_vs_budget_seconds'])
    return result


def neutral_shop_advice(game, *, extra_plans=()):
    """Untrained shortlist comparator. Extra plans are (label, ordered purchase names).

    Fixed-deck coach weights are neither required nor consulted. Only the public
    timing domain and real shop determine eligibility. No skill evolution is initiated.
    """
    timing.require_timing_domain(game)
    if (not game.final_shop or game.done or game.failed or game.pending_events or game.planning
            or game.turn_in_progress or game._race_pending()):
        raise ValueError('中立购物比较需要稳定的真实终局商店')
    rows={r['name']:r for r in game.skill_shop()}
    catalog=mapping.load_skill_catalog()
    alternatives=[]
    unknown=[]
    for n,row in rows.items():
        if row['learned']:
            continue
        ident,status=_resolve(game,n,n in game.inherited_hints,catalog)
        if ident is None or status not in ADMITTED or row['cost'] is None:
            unknown.append(dict(name=n,native_id=ident,status='price_unknown' if row['cost'] is None else status))
            continue
        if status in ('approximate','partial'):
            unknown.append(dict(name=n,native_id=ident,status=status))
        path=[n]
        while not rows[path[-1]]['prerequisite_met']:
            pre=rows[path[-1]]['prerequisite']
            if pre not in rows or pre in path or rows[pre]['cost'] is None:
                path=[]
                break
            path.append(pre)
        if not path:
            continue
        tag=mapping._identities()[0][ident][5] or ''
        targeted=any(t in tag for t in ('前列','先行','中距'))
        alternatives.append((not targeted,sum(rows[k]['cost'] for k in path),n,tuple(reversed(path))))
    remaining=game.skill_pt
    names=[]
    for _,_,_,path in sorted(alternatives):
        suffix=[n for n in path if n not in names]
        cost=sum(rows[n]['cost'] for n in suffix)
        if cost<=remaining:
            names.extend(suffix)
            remaining-=cost
    proposals=[('neutral_senko_middle',tuple(names))]
    for label,steps in extra_plans:
        if not isinstance(label,str) or not label or not isinstance(steps,(list,tuple)):
            raise ValueError('额外套餐需要标签和按购买顺序排列的技能名')
        if len(set(steps))!=len(steps) or any(n not in rows for n in steps):
            raise ValueError('额外套餐技能名称或顺序无效')
        _purchase(game,steps,rows)  # Also check order if this set duplicates another candidate.
        proposals.append((label,tuple(steps)))
    result=dict(phase='final_shop',mode='neutral',points_before=game.skill_pt,unknown=unknown,
                limits=['中立套餐按赛况标签、原生覆盖和当前价筛选；不加载专用六卡权重。仅以完成后的36场用时比较所列清单，不执行新进化。'])
    return _compare(game,rows,proposals,result)
