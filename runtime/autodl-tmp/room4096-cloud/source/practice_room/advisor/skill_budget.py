"""Budget the current shop's verified known-score gains for offline practice."""
from copy import deepcopy
from functools import cache, lru_cache, partial
from types import FunctionType

import engine
import skill_scores
from engine import inherited_fixed_score, score_skills, skill_id
from practice_room.presentation.cli_skills import load_cli_skill_lexicon, project_cli_skill_shop
from .runner import _buy_final_skills


# Only dependency-connected components are enumerated. A large future component
# still contributes its legal single-target paths before the budget DP.
_MAX_LOCAL_STATES = 128
_NATIVE_SHOP = engine.Practice.skill_shop


@lru_cache(maxsize=1024)
def _display(name):
    row, = project_cli_skill_shop([{'name': name}], load_cli_skill_lexicon())['rows']
    return row['display'] if row['status'] == 'known' else name


def _groups(game, rows, base, unknown):
    """Connect prerequisites and equal cumulative-score chains before optimization."""
    chains, values, parents = {}, {}, {}
    for name, row in rows.items():
        if row['learned']:
            continue
        if name in game.inherited_hint_conflicts:
            unknown[name] = '继承与普通提示身份冲突'
            continue
        if type(row['cost']) is not int or row['cost'] < 0:
            unknown[name] = '当前价格未核定'
            continue
        if name in game.inherited_hints:
            value, _ = inherited_fixed_score(name)
            chain = 'inherited:' + name
        else:
            detail, = score_skills([name], game.aptitudes)['details'].values()
            value, chain = detail['value'], detail['chain']
        if value is None or chain is None:
            unknown[name] = '当前适性下的累计评价或技能链未核定'
            continue
        if any(d['chain'] == chain and d['value'] is None for d in base['details'].values()):
            unknown[name] = '已有同链技能评价未核定'
            continue
        chains[name], values[name] = chain, value
        parents[name] = None if row['prerequisite_met'] else row['prerequisite']

    # A missing/consumed/unknown parent cannot be bought as a zero-cost node.
    while True:
        missing = [n for n in chains if parents[n] and parents[n] not in chains]
        if not missing:
            break
        for n in missing:
            unknown[n] = '未满足的前置技能无法核价或核分'
            del chains[n]

    links = {n: set() for n in chains}
    first = {}
    for name, chain in chains.items():
        for other in (first.setdefault(chain, name), parents[name]):
            if other is not None:
                links[name].add(other)
                links[other].add(name)
    groups = []
    while links:
        stack = [next(iter(links))]
        component = set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(links.pop(node) - component)
        groups.append(component)
    return groups, chains, values, parents


def _options(group, rows, chains, values, parents, base, game):
    """Enumerate affordable prerequisite-closed subsets in prerequisite order."""
    def path(name):
        result = [name]
        while parents[result[-1]] is not None:
            result.append(parents[result[-1]])
        return tuple(reversed(result))

    paths = {n: path(n) for n in group}
    order = sorted(group, key=lambda n: (len(paths[n]), n))
    states = [((), 0)]
    bounded = False
    for name in order:
        price = rows[name]['cost']
        states += [(chosen + (name,), cost + price) for chosen, cost in states
                   if cost + price <= game.skill_pt and
                   (parents[name] is None or parents[name] in chosen)]
        if len(states) > _MAX_LOCAL_STATES:
            bounded = True
            states = [(p, sum(rows[n]['cost'] for n in p)) for p in paths.values()]
            states = [(p, cost) for p, cost in states if cost <= game.skill_pt]
            break

    local_chains = {chains[n] for n in group}
    owned = [d for d in base['details'].values() if d['chain'] in local_chains]
    prior = sum(d['value'] for d in owned)
    owned_names = [name for d in owned for name in d['raw_members']]
    best = {0: (0, ())}
    for chosen, cost in states:
        if not chosen:
            continue
        if len(chosen) == 1 and not owned:
            gain = values[chosen[0]]
        else:
            # Same-chain branches are scored together, not added individually.
            # Inherited skills have unique independent chains and no successors
            # in the current catalog.
            inherited = [n for n in chosen if n in game.inherited_hints]
            ordinary = [n for n in chosen if n not in inherited]
            score = score_skills(owned_names + ordinary, game.aptitudes)
            if score['unknown_skills'] or not score['raw_members_complete']:
                continue
            gain = score['known_subtotal'] + sum(values[n] for n in inherited) - prior
        if gain > best.get(cost, (-1, ()))[0]:
            best[cost] = (gain, chosen)
    return _frontier(best), bounded


def _frontier(states):
    # Among equal/lower costs only strict score improvements can be useful.
    result = {}
    highest = -1
    for cost in sorted(states):
        gain, path = states[cost]
        if gain > highest:
            result[cost] = gain, path
            highest = gain
    return result


def _budget_plan(game, rows, base, unknown):
    groups, chains, values, parents = _groups(game, rows, base, unknown)
    frontier = {0: (0, ())}
    any_bounded = False
    for group in groups:
        options, bounded = _options(group, rows, chains, values, parents, base, game)
        any_bounded |= bounded
        merged = {}
        for before, (gain, bought) in frontier.items():
            for price, (increment, package) in options.items():
                cost = before + price
                if cost > game.skill_pt:
                    break
                if gain + increment > merged.get(cost, (-1, ()))[0]:
                    merged[cost] = (gain + increment, bought + package)
        frontier = _frontier(merged)
    gain, path = next(reversed(frontier.values()))
    return path, gain, any_bounded


def _shop_reader(game, rows):
    """Bind constant inputs to the same quote_shop used by Practice.skill_shop.

    Hints, evolution and aptitudes cannot change during this private buy-only
    simulation. Learned skills and inherited ownership are read at every quote.
    Custom shops retain their own implementation. A native mismatch falls back.
    """
    native = game.skill_shop
    if getattr(native, '__func__', None) is not _NATIVE_SHOP:
        return native
    quote = partial(engine.skill_catalog.quote_shop, hints=game.hints, conditions=game.conditions,
                    unlocked=game.awakening_practice_view()['unlocked'], history=game.evolution_history,
                    inherited_hints=game.inherited_hints, conflicts=game.inherited_hint_conflicts,
                    registry=engine.SKILL_REGISTRY, inherited_fixed=engine.INHERITED_FIXED,
                    inherited_prices=engine.INHERITED_SKILL_PRICES, skill_id=skill_id,
                    skill_ancestors=engine.skill_ancestors, evolution_index=engine.evolution_facts._index(),
                    evolution_rules=engine.RULES)

    def current():
        return quote(skills=game.skills, inherited_learned=game.inherited_learned)

    return current if current() == list(rows.values()) else native


def _bind(function, **dependencies):
    """Run the original Python function with these dependencies in a private namespace."""
    local = FunctionType(function.__code__, function.__globals__ | dependencies,
                         function.__name__, function.__defaults__, function.__closure__)
    local.__kwdefaults__ = function.__kwdefaults__
    return local


def _ratio_purchases(sim):
    # The legacy scorer has no dependency parameter for its individual-skill
    # lookup. Running its original functions in private namespaces keeps the
    # cache inside this one immutable catalog/aptitude snapshot. Whole-portfolio
    # identity conflicts, hierarchy and tie breaks still run on every purchase.
    if (type(sim) is not engine.Practice or score_skills is not skill_scores.score_skills
            or _buy_final_skills.__globals__.get('score_skills') is not score_skills):
        return _buy_final_skills(sim)

    @cache
    def leaf(name, skill):
        return skill_scores._score(name, skill, sim.aptitudes)

    def score_one(name, skill, aptitudes):
        if aptitudes is sim.aptitudes:
            return leaf(name, skill)
        return skill_scores._score(name, skill, aptitudes)

    base = _bind(skill_scores._g15_base_score_skills, _score=score_one)
    groups = _bind(skill_scores._evolution_base_score, _g15_base_score_skills=base,
                   _g15_valid=cache(skill_scores._g15_valid))
    portfolio = _bind(score_skills, _evolution_base_score=groups)
    increment = _bind(engine.Practice._skill_plan_increment, score_skills=portfolio)
    sim._skill_plan_increment = partial(increment, sim)
    try:
        _bind(_buy_final_skills, score_skills=portfolio)(sim)
    finally:
        del sim._skill_plan_increment


def _trial(game, rows, initial, path=None):
    """Run one real purchase strategy on one detached game and retain its receipts."""
    sim = deepcopy(game)
    buy = sim.buy_skill
    shop = _shop_reader(sim, rows)
    current_quote = None
    steps = []
    prior_by_chain = {d['chain']: d for d in initial['ordinary']['details'].values()
                      if d['chain'] is not None}

    def quoted_shop():
        # The old strategy quotes for selection, then buy_skill requotes the same
        # state. Only this private simulator can change, exclusively through buy.
        nonlocal current_quote
        if current_quote is None:
            current_quote = shop()
        return current_quote

    def purchase(name):
        nonlocal current_quote
        before = sim.skill_pt
        buy(name)
        current_quote = None
        row = rows[name]
        cost = before - sim.skill_pt
        if cost != row['cost']:
            raise ValueError('技能报价在固定副本中发生变化')
        if name in sim.inherited_learned:
            increment, _ = inherited_fixed_score(name)
        else:
            detail, = score_skills([name], sim.aptitudes)['details'].values()
            prior = prior_by_chain.get(detail['chain'])
            if prior:
                together = score_skills(prior['raw_members'] + [name], sim.aptitudes)
                if not together['raw_members_complete'] or len(together['details']) != 1:
                    raise ValueError('合并购入后的技能链身份未知：' + name)
                detail, = together['details'].values()
            if detail['value'] is None or prior and prior['value'] is None:
                raise ValueError('购入后的技能评价未知：' + name)
            increment = detail['value'] - (prior['value'] if prior else 0)
            prior_by_chain[detail['chain']] = detail
        if increment is None:
            raise ValueError('购入后的继承技能评价未知：' + name)
        steps.append(dict(name=name, display_name=_display(name), cost=cost, hint=row['hint'],
                          prerequisite=row['prerequisite'], points_before=before,
                          points_after=sim.skill_pt, known_gain=increment))

    # Both strategies still invoke the production buy_skill and its current quote.
    # No class, caller-owned game, scorer or process-wide cache is patched.
    sim.skill_shop = quoted_shop
    try:
        if path is None:
            sim.buy_skill = purchase
            _ratio_purchases(sim)
        else:
            for name in path:
                purchase(name)
    finally:
        del sim.skill_shop
        if path is None:
            del sim.buy_skill
    final = sim.score_breakdown()
    delta = final['known_total'] - initial['known_total']
    details = final['ordinary']['details'].values()
    verified = {skill_id(n) for d in details if d['value'] is not None for n in d['raw_members']}
    if (any(s['name'] not in verified for s in steps)
            or set(final['ordinary']['unknown_skills']) - set(initial['ordinary']['unknown_skills'])
            or delta != sum(s['known_gain'] for s in steps)):
        raise ValueError('实购后的累计评价、技能身份或逐链增量与结算不符')
    return steps, sim.skill_pt, delta


def skill_advice(game):
    """Return a read-only, executable shopping list at current prices and aptitudes."""
    final = bool(game.final_shop)
    limits = ['目标为练习房已知评价。已执行的进化按当前记录核分，后续可选进化单独操作。',
              '每步使用当前提示、适性及商店报价。未知价格、身份或链分单列。']
    if not final:
        limits.append('中盘列现在可买的方案；主策略保留当前全部技能点到终局，未来提示和折扣未知。')
    result = dict(status='ready', phase='final_shop' if final else 'midgame',
                  steps=[], points_before=game.skill_pt, points_after=game.skill_pt,
                  known_gain=0, ratio_gain=None, unknown=[], limits=limits,
                  reserve_if_wait=0 if final else game.skill_pt, method='none',
                  optimality='未搜索')
    if game.done or game._race_pending() or game.pending_events or game.turn_in_progress:
        result['status'] = 'blocked'
        limits.append('当前有待处理事项或育成已结束，暂不能买技。')
        return result

    initial = game.score_breakdown()
    base = initial['ordinary']
    unknown = {name: '已学技能评价尚未核定' for name in base['unknown_skills']}
    rows = {row['name']: row for row in game.skill_shop()}
    path, predicted, bounded = _budget_plan(game, rows, base, unknown)

    # Compare against the V1/V2 runner itself, including its actual tie breaks.
    best = ([], game.skill_pt, 0)
    dp_verified = False
    for method, names in (('budget_dp', path), ('v1_ratio', None)):
        try:
            plan = _trial(game, rows, initial, names)
        except ValueError as exc:
            limits.append(f'候选 {method} 未通过引擎验算：{exc}')
            continue
        if method == 'budget_dp':
            dp_verified = plan[2] == predicted
        else:
            result['ratio_gain'] = plan[2]
        if (plan[2], plan[1]) > (best[2], best[1]):
            best = plan
            result['method'] = method
    result['steps'], result['points_after'], result['known_gain'] = best
    result['unknown'] = [dict(name=n, reason=reason) for n, reason in sorted(unknown.items())]
    if bounded:
        result['optimality'] = '大依赖组仅检查逐目标前置路径，已比较旧策略；无最优保证'
    elif dp_verified and best[2] == predicted:
        result['optimality'] = '在已核价核分、组间得分可加且当前报价固定的购买模型内，穷尽各组合法组合并按预算取最优'
    else:
        result['optimality'] = '按引擎实得择优；组合估分未能证明最优'
    return result
