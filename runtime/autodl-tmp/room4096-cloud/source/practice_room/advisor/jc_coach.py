"""Pure-Python Japan Cup coach ranking. Runtime reads the current visible choice only."""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

from . import event_features, event_policy, event_runner, facility_planner, features, policy

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models'
COACH_PATH = MODELS / 'island-six-jc-coach-v1.json'
SHOP_PATH = MODELS / 'island-six-jc-shop-v1.json'
SCHEMA = 'jc-coach-visible/v1'
FORMAT = 'six-card-jp2400-coach/v1'
KINDS = ('turn','event','facility')
HIDDEN = 8
STATS = ('speed','stamina','power','guts','wisdom')
CONTEXT_FIELDS = ('progress','hp','mood','skill_pt','phase','ticket','pioneer','friend',
                  'outing','learned','hint_levels','unique',
                  *(f'{key}_{s}' for key in ('display','room') for s in STATS),
                  *(f'facility_{i}' for i in range(6)),*(f'route_{i}' for i in range(6)),
                  *(f'apt_{s}' for s in ('turf','middle','senko')))
FIELDS = {
    'turn': (*features.ACTION_FIELDS,*(f'member_{i}' for i in range(6)),
             *(f'member_bond_{i}' for i in range(6))),
    'event': (*event_policy.ACTION_FIELDS,*(f'current_option_token_{i}' for i in range(event_policy.EMBED))),
    'facility': facility_planner.PLAN_FIELDS,
}
V1 = facility_planner.TURN_SHA
V2 = facility_planner.EVENT_SHA
TARGET = 'negative_mean_player_raw_seconds'
NATIVE = '4e96ded55654dbaf3dc35c6f7e2978b98388ce859fe1a46822729e0cfc65af70'
PATCH = 'e4c1dd30f5cdb21633e521a9a68c5607578d49bb3f5e9746fd98fbe55860312f'
GATES = 'c10cf5c04d45742ca71c44ad84d07b74d00ba150023e4d5a8377438a5305b081'


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _prior_models():
    paths = [MODELS/'island-six-v1.json',MODELS/'island-six-events-v2.json']
    if [file_sha(p) for p in paths] != [V1,V2]:
        raise ValueError('时间教练需要指定的 V1 回合及 V2 事件权重')
    return policy.load_model(paths[0]),event_policy.load_event_model(paths[1])


def _context(game):
    caps = game._config().values['CAPS']
    stats = game.display_stats
    return [game.turn/78,game.hp/game.max_hp,game.mood/5,game.skill_pt/2500,
            (game.plan_phase+1)/5,game.ticket/3,game.pioneer/1000,float(game.friend_unlocked),
            game.outing_stage/5,len(game.skills)/40,sum(game.hints.values())/100,
            (game.unique_initial_level+game.unique_level_delta)/6,*(v/2000 for v in stats),
            *((c-s)/c for c,s in zip(caps,stats,strict=True)),
            *(v/5 for v in game.facilities),*map(float,game.branches),
            *(('GFEDCBAS'.index(game.aptitudes[k])+1)/8 for k in ('草地','中距离','前列'))]


def _margins(ranked):
    if not ranked:
        return {}
    top = ranked[0]['score']
    return {r['id']: (r['score']-top)/(1+abs(r['score']-top)) for r in ranked}


def _turn(game, deck=None):
    obs = features.encode(game)
    model = _prior_models()[0]
    rankings = (policy.predict(model, obs) if deck is None
                else policy._predict_for_deck(model, obs, deck))
    margins = _margins(rankings)
    out = []
    for a in obs['actions']:
        count,bonds = [0.]*6,[0.]*6
        for slot in a['members']:
            t = game.cards[slot]['type']
            count[t] += 1/3
            bonds[t] += game.bonds[slot]/300
        x = a['features']
        gains = [100*x[features.ACTION_FIELDS.index('gain_'+s)] for s in STATS]
        out.append(dict(id=a['id'],features=x+count+bonds,prior=margins[a['id']],
                        baseline=a['id']==rankings[0]['id'],display_gains=gains))
    return out


def _event(game, deck=None):
    obs = event_features.encode_event(game)
    old = _prior_models()[1]
    if deck is None:
        ranked = event_policy.rank_event(old, obs)
        rows = event_policy.encode_rows(obs)
    else:
        rows = event_policy._encode_rows(obs, deck)
        ranked = event_policy._rank_rows(old, rows)
    margins = _margins(ranked)
    out = []
    for i, dense, _, _, tokens, _ in rows:
        act = dense[len(event_policy.GLOBAL_FIELDS):]
        vector = act+event_policy._embed(old['embedding'],tokens)
        # Physics auxiliary uses visible applicable payouts only. Reference-only
        # alternatives never receive a sampled realization in the observation.
        gains = [20*act[event_policy.ACTION_FIELDS.index('center_stat_gain_'+s)] for s in STATS]
        out.append(dict(id=i,features=vector,prior=margins[i],baseline=i==ranked[0]['id'],
                        display_gains=gains,label=obs['actions'][i]['label']))
    return out


def _facility(game, deck=None):
    candidates = facility_planner.candidate_plans if deck is None else facility_planner._candidate_plans
    plans = candidates(game)
    old = next((p for p in plans if p['baseline']),None)
    old_order = [] if old is None else [(s['type'],s['branch']) for s in old['steps']]
    out = []
    for p in plans:
        order = [(s['type'],s['branch']) for s in p['steps']]
        overlap = sum(x==y for x,y in zip(old_order,order))
        # Prefer continuing the actual legacy suffix. The learned head may
        # overrule it. V3 evaluation-score model weights are never loaded here.
        prior = 0. if p['baseline'] or old is None else -.25-.5*(1-overlap/max(1,len(order),len(old_order)))
        out.append({**p,'prior':prior,'display_gains':[0.]*5})
    return out


def encode_decision(game, kind, *, pool=False):
    if pool is False:
        event_runner._require_six_card_episode(game)
        deck = None
    else:
        from .jc_coach_runner import _require_domain, _require_pool_stop
        deck = _require_domain(game, pool)
        _require_pool_stop(game, kind)
    extract = {'turn':_turn,'event':_event,'facility':_facility}
    if kind not in extract:
        raise ValueError('请选择回合、事件或建设决策')
    return dict(schema=SCHEMA,kind=kind,context=_context(game),candidates=extract[kind](game, deck))


def _shapes(kind):
    n, g = len(FIELDS[kind]),len(CONTEXT_FIELDS)
    return dict(action=(HIDDEN,n),context=(HIDDEN,g),bias=(HIDDEN,),head=(HIDDEN,),
                direct=(n,),center=(n,),inv_scale=(n,))


def _validate_vector(v,n):
    if type(v) is not list or len(v)!=n or not all(policy._number(x) for x in v):
        raise ValueError('教练向量形状或数值非法')


def check_obs(obs):
    kind = obs['kind']
    if obs.get('schema')!=SCHEMA or kind not in KINDS:
        raise ValueError('不兼容的日本杯决策观测')
    _validate_vector(obs['context'],len(CONTEXT_FIELDS))
    rows = obs['candidates']
    if type(rows) is not list or len(rows)>64:
        raise ValueError('非法候选集合')
    ids = set()
    for r in rows:
        i = r['id']
        if ((type(i) is not str if kind=='facility' else type(i) is not int)
                or i in ids or not policy._number(r['prior']) or type(r['baseline']) is not bool):
            raise ValueError('重复或非法候选')
        ids.add(i)
        _validate_vector(r['features'],len(FIELDS[kind]))
        _validate_vector(r['display_gains'],5)


def _physics(phys, context, gains):
    # Fit terminal-grade conditional marginals on paired physical simulations.
    # Early observations interpolate toward the training cohort center.
    progress = min(1.,max(0.,context[0]))
    ratings = [progress*2*context[12+i]+(1-progress)*m for i,m in enumerate(phys['mean_stats'])]
    basis = [1.,*(s-m for s,m in zip(ratings,phys['mean_stats']))]
    return sum(g*max(-.05,min(.05,math.sumprod(row,basis))) for g,row in zip(gains,phys['coef']))


def rank_decision(model, obs):
    check_obs(obs)
    kind = obs['kind']
    w = model['heads'][kind]
    ctx = obs['context']
    context = [math.sumprod(row,ctx)+b for row,b in zip(w['context'],w['bias'])]
    strength = model['profile']['residual_strength']
    output = []
    for r in obs['candidates']:
        x = [max(-5.,min(5.,(v-m)*s)) for v,m,s in zip(r['features'],w['center'],w['inv_scale'])]
        h = [math.tanh(math.sumprod(row,x)+c) for row,c in zip(w['action'],context)]
        physical = _physics(model['physics'],ctx,r['display_gains']) / w['target_scale']
        residual = math.sumprod(w['direct'],x)+math.sumprod(w['head'],h)+physical
        output.append({**r,'score':r['prior']+strength*residual,'learned_residual':residual,
                       'physical_term':physical})
    return sorted(output,key=lambda r:(-r['score'],not r['baseline'],r['id']))


def coach_advice(game, model, kind, *, pool=False):
    ranked = rank_decision(model,encode_decision(game,kind,pool=pool))
    return dict(kind=kind,ranked=ranked,best=ranked[0] if ranked else None,profile=dict(model['profile']))


def contract(shop_path):
    from practice_room.japan_cup import timing
    engine = timing.NATIVE
    manifest = json.loads((engine.parent/'data_manifest.json').read_bytes())
    if file_sha(engine)!=NATIVE or manifest['community_patch']['sha256']!=PATCH or timing.GATE_SHA!=GATES:
        raise ValueError('日本杯模拟器、赛道数据或闸位表不符')
    paths = [ROOT/'practice_room/advisor'/name for name in (
        'features.py','policy.py','event_features.py','event_policy.py','facility_planner.py','jc_coach.py')]
    paths += [ROOT/'practice_room/japan_cup'/name for name in ('timing.py','skills.py')]
    _prior_models()
    return dict(format=FORMAT,observation=SCHEMA,target=TARGET,prior_hashes=[V1,V2],
                shop_sha256=file_sha(shop_path),native_sha256=NATIVE,gate_sha256=GATES,
                data_manifest_sha256=file_sha(engine.parent/'data_manifest.json'),community_patch_sha256=PATCH,
                deck=policy.contract()['deck'],fields={k:list(v) for k,v in FIELDS.items()},
                context_fields=list(CONTEXT_FIELDS),source_sha256={p.name:file_sha(p) for p in paths})


def load_coach_model(path=None,shop_path=None):
    from .jc_mixed_coach import matches_coach_contract

    path = COACH_PATH if path is None else Path(path)
    with path.open('rb') as stream:
        raw = stream.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:
        raise ValueError('教练权重文件超大')
    model = json.loads(raw,object_pairs_hook=policy._unique_dict,parse_constant=policy._reject_number)
    if (not matches_coach_contract(raw, model['contract'], contract(SHOP_PATH if shop_path is None else shop_path))
            or set(model['heads'])!=set(KINDS)):
        raise ValueError('本地教练、购物与计时契约不一致')
    profile = model['profile']
    if (profile['midshop_mode'] not in ('wait','early_candidate')
            or not policy._number(profile['residual_strength']) or not 0<profile['residual_strength']<=3):
        raise ValueError('非法部署配置')
    for kind,w in model['heads'].items():
        if not policy._number(w['target_scale']) or w['target_scale']<=0:
            raise ValueError('无效时间监督尺度')
        for k,shape in _shapes(kind).items():
            if len(shape)==1:
                _validate_vector(w[k],shape[0])
            else:
                if type(w[k]) is not list or len(w[k])!=shape[0]:
                    raise ValueError('非法教练矩阵')
                for row in w[k]:
                    _validate_vector(row,shape[1])
    _validate_vector(model['physics']['mean_stats'],5)
    if len(model['physics']['coef'])!=5:
        raise ValueError('物理敏感度维数不符')
    for v in model['physics']['coef']:
        _validate_vector(v,6)
    return model
