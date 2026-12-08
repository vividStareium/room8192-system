"""Shared, sequential support-card values for Chrono's fixed Tokyo 2400m Japan Cup."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path

from practice_room.content.user_island import DEFAULT_DECK, user_deck_pool, user_island_content
from skill_prices import canonical_skill_name


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / 'models/island-jc-deck-selector-v1.json'
SCHEMA = 'jc-sequential-card-value/v1'
POOL_SCHEMA = 'jc-selector-card-profiles/v1'
TUCKER = ('tucker-bryne-instinct', 50)
DOMAIN = '时代创世，日本杯东京草2400米左回，秋昼晴良、先行、普通干劲、36场均衡闸位'
POLICY = '共享面板回合规则、首项事件、原建设推荐'
TYPES = ('speed', 'stamina', 'power', 'guts', 'wisdom', 'friend')
SCALES = {'friendship':50, 'training':25, 'motivation':100, 'specialty':100,
          'bond':100, 'hint_lv':5, 'hint_rate':100, 'race':20, 'fans':50,
          'event_heal':100, 'event_effect':100, 'fail_drop':50, 'cost_drop':50}
CARD_FIELDS = (*('type_'+t for t in TYPES), 'level', 'ssr', *SCALES,
               *(f'bonus_{i}' for i in range(6)), *(f'initial_{i}' for i in range(5)),
               'initial_skill_pt', 'includes_unique', 'conditional_bond', 'conditional_friendship',
               'conditional_training', 'conditional_motivation', *(f'conditional_bonus_{i}' for i in range(6)),
               'hint_count', 'hint_senko', 'hint_middle', 'hint_any', 'event_known',
               'chain_events','ordinary_events','event_hp','event_stats','event_pt','event_hints')
TYPE_PAIRS = tuple((a,b) for i,a in enumerate(TYPES) for b in TYPES[i:])
PAIR_FIELDS = (*(f'{a}+{b}' for a,b in TYPE_PAIRS),'shared_hints','same_specialty','friend_heal_bond')
FIELDS = (*CARD_FIELDS, *PAIR_FIELDS)


def checksum(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode()).hexdigest()


def _event_profile(card,bundle):
    from practice_room.events.legacy_cards import _TEMPLATE_INDEX
    import events
    import extra_events
    chain, ordinary = [], []
    for eid in card['event_ids']:
        pack = bundle.events[eid].get('support_event_pack')
        if pack:
            chain.extend(record['choices'] for record in pack['chain'])
            ordinary.extend(record['choices'] for record in pack['random'])
    index = _TEMPLATE_INDEX.get(card['card_id'])
    if not chain and not ordinary and index is not None:
        chain.extend(options for _,options in events.CARD_CHAINS[index][2])
        ordinary.extend(record['choices'] for record in extra_events.CARD_NORMAL
                        if record.get('card_index')==index)
    first = [options[0].get('effect',{}) for options in chain+ordinary if options]
    n=max(1,len(first))
    return [float(bool(first)),len(chain)/4,len(ordinary)/4,
            sum(e.get('hp',0) for e in first)/(20*n),
            sum(sum(e.get('stats',())) for e in first)/(30*n),
            sum(e.get('pt',0) for e in first)/(30*n),
            sum(int('hint' in e)+len(e.get('hints',())) for e in first)/n]


def _profile(card,profile,hints,tags,event):
    effects=profile['effects']
    rules=profile.get('conditional_effects',())
    conditional=[r['add'] for r in rules]
    return [*(float(card['type']==t) for t in TYPES),profile['level']/50,float(card['rarity']=='SSR'),
            *(effects.get(key,0)/scale for key,scale in SCALES.items()),
            *(x/5 for x in effects['bonus']),*(x/50 for x in effects['initial']),
            profile.get('initial_skill_pt',0)/50,float(profile.get('includes_unique',True)),
            float(any('bond_at_least' in r['when'] for r in rules)),
            float(any('participates_in_friendship_training' in r['when'] for r in rules)),
            sum(r.get('training',0) for r in conditional)/25,
            sum(r.get('motivation',0) for r in conditional)/100,
            *(sum(r.get('bonus',(0,)*6)[i] for r in conditional)/5 for i in range(6)),
            len(hints)/10,*(sum(t in tag for tag in tags)/10 for t in ('前列','中距離','通用')),*event]


def make_pool():
    from practice_room.japan_cup.skills import _ids, _identities
    bundle=user_island_content()
    public=user_deck_pool()
    by_id=_identities()[0]
    output=[]
    for item in public['cards']:
        card=bundle.cards[item['card_id']]
        hints=sorted({canonical_skill_name(bundle.skills[h]['legacy_name']) for h in card['hint_skill_ids']})
        tags=[]
        for h in hints:
            ids=_ids(h)
            if len(ids)==1:
                tags.append(by_id[next(iter(ids))][5] or '')
        event=_event_profile(card,bundle)
        profiles={str(p['level']):_profile(card,p,hints,tags,event) for p in card['profiles']}
        output.append({**item,'features_by_level':profiles,'hint_names':hints})
    return {'schema':POOL_SCHEMA,'cards':output,'default_deck':public['default_deck']}


def _available(pool):
    if pool is None:
        pool=make_pool()
    if pool.get('schema')!=POOL_SCHEMA:
        # Resolve public picker IDs and levels against the local authored profiles.
        actual={r['card_id']:r for r in make_pool()['cards']}
        rows=[]
        for r in pool['cards']:
            if r['card_id'] not in actual:
                raise ValueError('卡片尚未登记在本地卡池')
            current=actual[r['card_id']]
            if not set(r['levels'])<=set(current['levels']):
                raise ValueError('卡片等级未收录')
            rows.append({**current,'levels':r['levels']})
    else:
        rows=pool['cards']
    options={}
    ids=set()
    for r in rows:
        cid=r['card_id']
        if cid in ids or not r['levels'] or r['type'] not in TYPES or not r['character_id']:
            raise ValueError('卡池身份、类型或等级无效')
        ids.add(cid)
        for level in r['levels']:
            key=(cid,level)
            if type(level) is not int or not 1<=level<=50 or key in options:
                raise ValueError('重复或无效等级')
            x=tuple(r['features_by_level'][str(level)])
            if len(x)!=len(CARD_FIELDS) or not all(type(v) in (int,float) and math.isfinite(v) for v in x):
                raise ValueError('卡片面板与特征契约不符')
            options[key]=(r['character_id'],r['type'],x,frozenset(r['hint_names']))
    if TUCKER not in options or len({v[0] for v in options.values()})<6:
        raise ValueError('缺少塔克Lv50或可用的六名不同角色')
    return options


class TeamFeatures:
    """Conditional expected descriptors after adding a card and filling the remaining seats.

    Remaining characters are sampled uniformly without replacement in this feature
    calculation. Alternate cards/levels of one character have equal conditional weight.
    Only individual profiles and pairs are evaluated, never full deck completions.
    """
    def __init__(self,pool=None):
        self.cards=_available(pool)
        self.keys=tuple(sorted(self.cards))
        self.by_owner=defaultdict(list)
        for k in self.keys:
            self.by_owner[self.cards[k][0]].append(k)
        self.pairs={}
        for a,b in combinations(self.keys,2):
            oa,ta,xa,ha=self.cards[a]
            ob,tb,xb,hb=self.cards[b]
            if oa==ob:
                continue
            types=tuple(sorted((ta,tb),key=TYPES.index))
            self.pairs[a,b]=tuple([*(float(types==p) for p in TYPE_PAIRS),
                len(ha&hb)/max(1,len(ha|hb)),
                (ta==tb)*xa[CARD_FIELDS.index('specialty')]*xb[CARD_FIELDS.index('specialty')],
                (ta=='friend')*xa[CARD_FIELDS.index('event_heal')]*xb[CARD_FIELDS.index('bond')]
                +(tb=='friend')*xb[CARD_FIELDS.index('event_heal')]*xa[CARD_FIELDS.index('bond')]])
        self._features={}

    def legal(self,chosen):
        used={self.cards[k][0] for k in chosen}
        return [k for k in self.keys if self.cards[k][0] not in used]

    def after(self,chosen):
        key=tuple(sorted(chosen))
        if key in self._features:
            return self._features[key]
        owners={self.cards[k][0] for k in key}
        if len(owners)!=len(key) or not 1<=len(key)<=6:
            raise ValueError('同一角色重复或已选数量无效')
        free={o:ks for o,ks in self.by_owner.items() if o not in owners}
        need=6-len(key)
        n=len(free)
        if need>n:
            raise ValueError('剩余候选不足')
        p=need/n if n else 0.
        pp=need*(need-1)/(n*(n-1)) if n>1 else 0.
        w={k:1. for k in key}
        if need:
            w.update({k:p/len(ks) for ks in free.values() for k in ks})
        x=[sum(weight*self.cards[k][2][i] for k,weight in w.items())/6 for i in range(len(CARD_FIELDS))]
        pair=[0.]*len(PAIR_FIELDS)
        for a,b in combinations(sorted(w),2):
            oa,ob=self.cards[a][0],self.cards[b][0]
            if oa==ob:
                continue
            weight=pp/(len(free[oa])*len(free[ob])) if oa in free and ob in free else w[a]*w[b]
            for j,v in enumerate(self.pairs[a,b]):
                pair[j]+=weight*v/15
        result=tuple(x+pair)
        self._features[key]=result
        return result


def _validate(model):
    if model.get('schema')!=SCHEMA or model.get('fields')!=list(FIELDS) or model.get('domain')!=DOMAIN:
        raise ValueError('配卡模型特征或赛况不匹配')
    for name in ('center','scale','weights'):
        v=model[name]
        if len(v)!=len(FIELDS) or not all(type(x) in (int,float) and math.isfinite(x) for x in v):
            raise ValueError('无效配卡权重')
    if min(model['scale'])<=0 or not math.isfinite(model['intercept']):
        raise ValueError('无效归一化参数')


def load_selector(path=None):
    p=Path(path or MODEL_PATH)
    raw=p.read_bytes()
    model=json.loads(raw)
    _validate(model)
    model['_file_sha256']=sha256(raw).hexdigest()
    return model


def _value(model,x):
    z=[(v-c)/s for v,c,s in zip(x,model['center'],model['scale'],strict=True)]
    return model['intercept']+math.sumprod(z,model['weights'])


def _item(k):
    return {'card_id':k[0],'level':k[1]}


def _keys(rows,space):
    result=[]
    for r in rows or []:
        if not isinstance(r,dict) or type(r.get('level')) is not int:
            raise ValueError('锁卡需提供实际卡号和等级')
        k=(r.get('card_id'),r['level'])
        if k not in space.cards or k in result or (k[0]==TUCKER[0] and k!=TUCKER):
            raise ValueError('卡号或等级未收录，或锁卡重复')
        result.append(k)
    return result


def recommend(pool,model,locked=None,*,selected=None,character='chrono-genesis'):
    if character!='chrono-genesis':
        raise ValueError('当前配卡模型仅支持时代创世')
    _validate(model)
    space=TeamFeatures(pool)
    locks=list(dict.fromkeys([TUCKER,*_keys(locked,space)]))
    chosen=list(dict.fromkeys([*locks,*_keys(selected,space)]))
    if len(chosen)>6 or len({space.cards[k][0] for k in chosen})!=len(chosen):
        raise ValueError('锁卡超过六张或同一角色重复')
    trace=[]
    while len(chosen)<6:
        ranked=[]
        for k in space.legal(chosen):
            score=_value(model,space.after([*chosen,k]))
            measured=model['card_evidence'].get(f'{k[0]}@{k[1]}',0)
            ranked.append({**_item(k),'score':score,'measured_decks':measured})
        ranked.sort(key=lambda r:(-r['score'],r['card_id'],r['level']))
        best=ranked[0]
        k=(best['card_id'],best['level'])
        trace.append(dict(selected=_item(k),candidates=ranked))
        chosen.append(k)
    # Match the physical slot convention used in training; the scoring model is symmetric.
    additions=iter(sorted(k for k in chosen if k not in DEFAULT_DECK))
    deck=[_item(k if k in chosen else next(additions)) for k in DEFAULT_DECK]
    return dict(schema=SCHEMA,status='ready',domain=DOMAIN,scope='原生36场玩家平均物理秒，值越小越好',
                deck=deck,steps=trace,locked=[_item(k) for k in locks],deck_identity_sha256=checksum(deck),
                model_sha256=model.get('_file_sha256'),policy=POLICY,
                training_policy=POLICY+'，终局技能预算',
                evaluation_policy=POLICY+'，终局用中立36场计时挑合法购技方案')
