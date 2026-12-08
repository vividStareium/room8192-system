"""Visible Japan Cup options shared by offline rollouts and runtime advice."""
from copy import copy
from functools import lru_cache
from hashlib import blake2b

from practice_room.content.user_island import DEFAULT_DECK
from practice_room.skills.catalog import purchase_quote

from . import jc_coach, jc_coach_runner as jr, jc_deck_policy, jc_shop, skill_budget
from .jc_deck_trial import LOCKED_CARD

ACTOR = 'chrono-genesis'
SHOP_KINDS = ('shop_mid', 'shop_final')
KINDS = ('deck', *jc_coach.KINDS, *SHOP_KINDS)
_SHOP_BINS = 16
_SHOP_FIELDS = (
    'offer_count', 'affordable_now_count', 'offer_hint_sum', 'step_count',
    'spent_points', 'remaining_points', 'hint_sum', 'discount_sum',
    'prerequisite_steps', 'prerequisite_in_plan_steps', 'senko_middle_steps',
    'native_global_steps', 'native_approximate_steps', 'native_partial_steps',
    'other_steps',
    *(f'{part}_skill_{i}' for part in ('offered', 'learned', 'purchase') for i in range(_SHOP_BINS)),
)
_DECK_FIELDS = tuple(f'team_{field}' for field in jc_deck_policy.FIELDS)
_CONTEXT_FIELDS = (*jc_coach.CONTEXT_FIELDS, *_DECK_FIELDS)
FEATURE_FIELDS = {
    'deck': ('selected_fraction', *_DECK_FIELDS, *(
        f'added_{field}' for field in jc_deck_policy.CARD_FIELDS)),
    **{kind: (*_CONTEXT_FIELDS, *fields) for kind, fields in jc_coach.FIELDS.items()},
    **{kind: (*_CONTEXT_FIELDS, *_SHOP_FIELDS) for kind in SHOP_KINDS},
}
FEATURE_DIMS = {kind: len(fields) for kind, fields in FEATURE_FIELDS.items()}


def card_options(space, chosen):
    """Encode cards and expected completed teams in stable card ID/level order.

    Callers can start from an empty selection or preselect Tucker Lv50.
    The input space supplies authored profiles and is never modified here.
    """
    chosen = tuple(chosen)
    if (LOCKED_CARD not in space.cards or len(chosen) > len(DEFAULT_DECK)
            or any(card not in space.cards for card in chosen)):
        raise ValueError('卡池需含塔克 Lv50，且已选卡须在该卡池内')
    owners = {space.cards[card][0] for card in chosen}
    if (ACTOR in owners or len(owners) != len(chosen)
            or (space.cards[LOCKED_CARD][0] in owners and LOCKED_CARD not in chosen)):
        raise ValueError('同一角色只能选一张卡，时代创世不可自带，塔克锁定 Lv50')

    # Exclude the trainee from the hypothetical fills as well as the visible shortlist.
    if ACTOR in space.by_owner:
        space = copy(space)
        space.by_owner = {owner: cards for owner, cards in space.by_owner.items() if owner != ACTOR}
        space.keys = tuple(card for card in space.keys if space.cards[card][0] != ACTOR)
        space._features = {}
    if len(space.by_owner) < len(DEFAULT_DECK):
        raise ValueError('排除时代创世后没有足够的支援卡角色')
    if len(chosen) == len(DEFAULT_DECK):
        if LOCKED_CARD not in chosen:
            raise ValueError('完整牌组须含塔克 Lv50')
        return []

    options = sorted(space.legal(chosen)) if LOCKED_CARD in chosen else (LOCKED_CARD,)
    return [
        dict(id=f'{card[0]}@{card[1]}', choice=card, prior=0.,
             features=[(len(chosen)+1)/len(DEFAULT_DECK),
                       *space.after((*chosen, card)), *map(float, space.cards[card][2])])
        for card in options
    ]


def final_slots(chosen):
    """Retain exact default entries in place and fill holes in ID/level order."""
    chosen = tuple(chosen)
    if (len(chosen) != len(DEFAULT_DECK) or LOCKED_CARD not in chosen
            or len({card_id for card_id, _ in chosen}) != len(chosen)):
        raise ValueError('排槽需要六张不同卡号并锁定塔克 Lv50')
    additions = iter(sorted(set(chosen) - set(DEFAULT_DECK)))
    return tuple(card if card in chosen else next(additions) for card in DEFAULT_DECK)


@lru_cache(maxsize=1)
def _team_space():
    return jc_deck_policy.TeamFeatures()


@lru_cache(maxsize=2048)
def _skill_bin(name):
    digest = blake2b(name.encode('utf-8'), digest_size=2).digest()
    return int.from_bytes(digest, 'big') % _SHOP_BINS


def _skill_counts(names):
    result = [0.] * _SHOP_BINS
    for name in names:
        result[_skill_bin(name)] += 1.
    return result


def _shop_options(game, kind, context):
    final = kind == 'shop_final'
    rows = {row['name']: row for row in game.skill_shop()}
    offers = {name: row for name, row in rows.items() if not row['learned'] and row['cost'] is not None}
    affordable = [name for name, row in sorted(offers.items())
                  if row['prerequisite_met'] and row['cost'] <= game.skill_pt]
    catalog = jc_shop.mapping.load_skill_catalog()
    identities = jc_shop.mapping._identities()[0]

    @lru_cache(maxsize=None)
    def native(name):
        return jc_shop._resolve(game, name, name in game.inherited_hints, catalog)

    if final:
        proposals, _ = jc_shop._proposal(game, _shop_model(), rows, early=False)
        budget = skill_budget.skill_advice(game)
        if budget['status'] != 'ready':
            raise ValueError('终局商店缺少可用的评分预算方案')
        plans = [
            ('rating_budget', tuple(step['name'] for step in budget['steps'])),
            *proposals,
            ('wait', ()),
        ]
        plans = [(label, names) for label, names in plans if names or label == 'wait']
    else:
        plans = [('wait', ()), *(
            (f'buy:{name}', (name,)) for name in affordable if native(name)[1] in jc_shop.ADMITTED)]

    shared = [len(offers)/32, len(affordable)/32, sum(r['hint'] for r in offers.values())/100]
    offered = _skill_counts(offers)
    learned = _skill_counts(game.skills)
    options = []
    seen = set()
    for label, names in plans:
        key = frozenset(names)
        if key in seen:
            continue
        try:
            if final and names:
                simulated, steps = jc_shop._purchase(game, names, rows)
                points_after = simulated.skill_pt
            elif names:
                name, = names
                quote = purchase_quote(offers.values(), name, points=game.skill_pt, done=game.done,
                                       pending_events=bool(game.pending_events),
                                       turn_in_progress=game.turn_in_progress)
                points_after = game.skill_pt - quote['cost']
                steps = [dict(name=name, display_name=skill_budget._display(name), cost=quote['cost'],
                              points_before=game.skill_pt, points_after=points_after,
                              prerequisite=quote['prerequisite'])]
            else:
                steps, points_after = [], game.skill_pt
        except ValueError:
            # The beam proposes paths; the engine determines whether they can be quoted and bought.
            continue
        seen.add(key)
        statuses = dict.fromkeys((*sorted(jc_shop.ADMITTED), 'other'), 0)
        targeted = 0
        for name in names:
            ident, status = native(name)
            statuses[status if status in jc_shop.ADMITTED else 'other'] += 1
            tag = identities[ident][5] if ident is not None else None
            targeted += any(token in (tag or '') for token in ('先行', '前列', '中距'))

        gained = [rows[name] for name in names]
        features = [
            *context, *shared, len(steps)/20, (game.skill_pt-points_after)/2500,
            points_after/2500, sum(r['hint'] for r in gained)/50,
            sum(r['base']-r['cost'] for r in gained)/1000,
            sum(r['prerequisite'] is not None for r in gained)/20,
            sum(not r['prerequisite_met'] for r in gained)/20,
            targeted/20, statuses['global']/20, statuses['approximate']/20,
            statuses['partial']/20, statuses['other']/20,
            *offered, *learned, *_skill_counts(names),
        ]
        choice = dict(status='ready' if steps else 'wait', steps=steps,
                      points_before=game.skill_pt, points_after=points_after)
        default = 'rating_budget' if final else 'wait'
        options.append(dict(id=label, choice=choice, features=features,
                            prior=0. if label == default else -.05))
    return options


@lru_cache(maxsize=1)
def _shop_model():
    return jc_shop.load_shop_model()


def episode_options(game, kind, *, team_space=None):
    """Encode a stop using the default catalog or the caller's trusted full catalog."""
    if kind in jc_coach.KINDS:
        observation = jc_coach.encode_decision(game, kind, pool=True)
        deck = tuple((row['card_id'], row['level']) for row in game.card_instances)
        visible = observation['context']
    elif kind in SHOP_KINDS:
        deck = jr.require_pool_coach(game)
        jr._require_pool_stop(game, kind)
        visible = jc_coach._context(game)
    else:
        raise ValueError('未知的日本杯局内决策类别')

    space = _team_space() if team_space is None else team_space
    if any(card not in space.cards for card in deck):
        raise ValueError('队伍特征目录缺少当前牌组的卡号或等级')
    context = [*map(float, visible), *space.after(deck)]
    if kind in SHOP_KINDS:
        return _shop_options(game, kind, context)
    return [
        dict(id=row['id'], prior=float(row['prior']),
             choice=dict(steps=row['steps'], finish=row['finish']) if kind == 'facility' else row['id'],
             features=[*context, *map(float, row['features'])])
        for row in observation['candidates']
    ]
