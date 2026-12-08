"""Bounded, order-sensitive facility search and stdlib inference for six-card practice."""
from copy import copy
from hashlib import sha256
import json
import math
from pathlib import Path

from practice_room import island
from . import policy
from .event_runner import _require_six_card_episode

ROOT = Path(__file__).resolve().parents[2]
FEATURE_VERSION = 'six-card-facility-visible-v3'
FORMAT = 'six-card-facility-plan-ranker/v3'
TURN_SHA = 'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5'
EVENT_SHA = 'a5db35d282abe3da2145cf3ce808f96eb710da675d2fb4c332c5e582c255671e'
LIMIT, BEAM, HIDDEN = 32, 18, 16
TERMINAL_WEIGHT = .70

CONTEXT_FIELDS = ('phase', 'turn', 'remaining', 'until_evaluation', 'capacity', 'used', 'free',
                  'pioneer', 'ticket', 'hp_fraction', 'mood', 'friend_unlocked', 'outing_stage',
                  'guest_count', 'built_half', 'built_full',
                  *(f'{field}_{i}' for field in ('stat', 'cap', 'room') for i in range(5)),
                  *(f'facility_{i}_{field}' for i in range(6) for field in
                    ('level', 'route', 'prefix_order', 'prefix_level', 'prefix_route', 'prefix_cost',
                     'card_count', 'card_level', 'card_bond')),
                  *(f'card_{i}_{field}' for i in range(6) for field in
                    ('type', 'level', 'bond', 'friend')))
PLAN_FIELDS = ('used_fraction', 'unused', 'new_count', 'half_count', 'full_count',
               'half_cost', 'full_cost', 'crossing_cost', 'finish_now', 'house_half', 'house_full',
               *(f'facility_{i}_{field}' for i in range(6) for field in
                 ('queued', 'new', 'level', 'route', 'cost', 'order', 'half', 'full',
                  'room', 'card_count', 'card_level', 'card_bond', 'horizon', 'newly_open')))
CONTEXT_DIM, PLAN_DIM = len(CONTEXT_FIELDS), len(PLAN_FIELDS)


def _check(game):
    _require_six_card_episode(game)
    _check_plan(game)


def _check_plan(game):
    if (not game.planning or game.done or game.final_shop or game.pending_events or game._race_pending()):
        raise ValueError('当前没有可操作的建设计划')
    types = [c['type'] for c in game.plan]
    if (set(types) != game.selected or len(set(types)) != len(types)
            or sum(c['cost'] for c in game.plan) != game.plan_used
            or not 0 <= game.plan_used <= game.plan_space or not game.plan_space):
        raise ValueError('建设前缀与当前空间不符')


def _card_totals(game):
    totals = [[0., 0., 0.] for _ in range(6)]
    for c, bond in zip(game.cards, game.bonds, strict=True):
        t = c['type']
        totals[t][0] += 1
        totals[t][1] += c['level'] / 50
        totals[t][2] += bond / 100
    return totals


def facility_context(game):
    _check(game)
    cfg = game._config().values
    caps, stats = cfg['CAPS'], game.display_stats
    prefix = {s['type']:(i + 1, s) for i,s in enumerate(game.plan)}
    totals = _card_totals(game)
    v = [game.plan_phase / 4, game.turn / 78, (78 - game.turn) / 78,
         (cfg['EVAL_TURNS'][game.plan_phase] - game.turn) / 24,
         game.plan_space / 8, game.plan_used / 8, (game.plan_space-game.plan_used) / 8,
         game.pioneer / 800, game.ticket / 3, game.hp / game.max_hp, game.mood / 5,
         float(game.friend_unlocked), game.outing_stage / 5, len(game.guest_types) / 12,
         float(game.built_half), float(game.built_full), *(s / 2000 for s in stats),
         *(c / 2000 for c in caps), *((c - s) / c for c,s in zip(caps,stats))]
    for i in range(6):
        pos, step = prefix.get(i, (0, {}))
        v.extend([game.facilities[i] / 5, float(game.branches[i]), pos / 6,
                  step.get('level', 0) / 5, float(step.get('branch', False)), step.get('cost', 0) / 3,
                  *(x / 3 for x in totals[i])])
    for _, c, b in sorted((c['card_id'], c, b) for c,b in zip(game.cards, game.bonds)):
        v.extend([c['type'] / 5, c['level'] / 50, b / 100, float(c['type'] == 5)])
    return v


def _legacy(game):
    # recommend only appends to these containers and changes its own planning flag.
    probe = copy(game)
    probe.plan, probe.selected, probe.log = list(game.plan), set(game.selected), []
    if not probe.plan and not any(not c['branch'] for c in probe.facility_choices()):
        return None  # Original recommend cannot finish an empty queue in this state.
    probe.recommend()
    return probe.plan[len(game.plan):]


def _signature(steps):
    return tuple((c['type'], c['branch']) for c in steps)


def _item_values(game, choices, totals):
    """Search proposal heuristic in arbitrary units. Final scores come from weights."""
    stats, caps = game.display_stats, game._config().values['CAPS']
    result = []
    for s in choices:
        t, lv = s['type'], s['level']
        if t == 5:
            # House Lv1 opens guests, Lv3 adds a race-related construction bonus.
            value = (1.90, 1.12, 2.08)[lv-1] + .16 * len(game.guest_types) / 6
        else:
            count, levels, bonds = totals[t]
            room = max(0., 1 - stats[t] / caps[t])
            value = .72 + .43 * room + .23 * count + .15 * levels + .08 * bonds
            value += .28 * (lv == 1) + .09 * lv
            value += (.13 if s['branch'] else .21) * (lv >= 3)
        result.append(value)
    return result


def _features(game, steps, half, full, totals):
    prefix = {s['type'] for s in game.plan}
    queue = half + full
    lookup = {s['type']:(i+1,s) for i,s in enumerate(queue)}
    early = {s['type'] for s in half}
    space = game.plan_space
    hc = sum(s['cost'] for s in half)
    fc = sum(s['cost'] for s in full)
    caps, stats = game._config().values['CAPS'], game.display_stats
    v = [(hc+fc) / space, (space-hc-fc)/8, len(steps)/6, len(half)/6, len(full)/6,
         hc/8, fc/8, max(0,hc-space//2)/3, float(not steps),
         float(5 in early), float(5 in lookup and 5 not in early)]
    for t in range(6):
        if t not in lookup:
            v.extend([0.] * 14)
            continue
        pos, s = lookup[t]
        room = max(0.,1-stats[t]/caps[t]) if t < 5 else 0.
        v.extend([1., float(t not in prefix), s['level']/5, float(s['branch']), s['cost']/3,
                  pos/6, float(t in early), float(t not in early), room,
                  *(x / 3 for x in totals[t]), (78-game.turn)/78, float(game.facilities[t] == 0)])
    return v


def candidate_plans(game):
    """At most 32 feasible completions. IDs describe only the ordered new steps."""
    _require_six_card_episode(game)
    return _candidate_plans(game)


def _candidate_plans(game):
    _check_plan(game)
    choices = game.facility_choices()
    totals = _card_totals(game)
    values = _item_values(game, choices, totals)
    half_limit = game.plan_space // 2
    room = game.plan_space - game.plan_used
    # Entries are (proposal utility, ordered option indices, extra cost, facility mask).
    frontier = [(0., (), 0, 0)]
    pool = {}
    if game.plan:
        pool[()] = 0.
    for depth in range(min(6 - len(game.plan), room)):
        expanded = []
        for score, path, cost, mask in frontier:
            for j, (s, value) in enumerate(zip(choices, values)):
                bit = 1 << s['type']
                new_cost = cost + s['cost']
                if mask & bit or new_cost > room:
                    continue
                early = game.plan_used + cost < half_limit
                new_score = score + value * (1.25 if early else 1.) * (1 - .025 * depth)
                new_path = path + (j,)
                pool[new_path] = new_score
                expanded.append((new_score, new_path, new_cost, mask | bit))
        if not expanded:
            break
        expanded.sort(key=lambda x: (-x[0], x[1]))
        # Keep at least one frontier for every available opening upgrade/route.
        leaders = {}
        for node in expanded:
            leaders.setdefault(node[1][0], node)
        kept = set(n[1] for n in leaders.values())
        frontier = list(leaders.values())
        frontier += [n for n in expanded if n[1] not in kept][:BEAM-len(frontier)]
    keys = {(s['type'], s['branch']):i for i,s in enumerate(choices)}
    legacy = _legacy(game)
    legacy_key = None if legacy is None else tuple(keys[p] for p in _signature(legacy))
    def proposal(path):
        score = 0.
        used = game.plan_used
        for i,j in enumerate(path):
            score += values[j] * (1.25 if used < half_limit else 1.) * (1 - .025*i)
            used += choices[j]['cost']
        return score
    if legacy_key is not None:
        pool.setdefault(legacy_key, proposal(legacy_key))
    ranked = sorted(pool, key=lambda p:(-pool[p],p))
    if not ranked:
        return []
    selected = {}
    def keep(path):
        if path is not None and len(selected) < LIMIT:
            selected[path] = None
    keep(legacy_key)
    if game.plan:
        keep(())
    first, lengths = set(), set()
    for p in ranked:
        if p and p[0] not in first:
            first.add(p[0])
            keep(p)
        if len(p) not in lengths:
            lengths.add(len(p))
            keep(p)
    # Explicit ordered alternatives of the strongest completion.
    best = ranked[0]
    if len(best) > 1:
        for perm in (best[::-1], best[1:] + best[:1]):
            pool.setdefault(perm, proposal(perm))
            keep(perm)
    for p in ranked:
        keep(p)
        if len(selected) == LIMIT:
            break
    out = []
    for p in selected:
        steps = [dict(choices[j]) for j in p]
        queue = [dict(s) for s in game.plan] + steps
        half = list(island.build_choices(queue, game.plan_space, full=False))
        full = queue[len(half):]
        ident = '/'.join(f"{s['type']}{int(s['branch'])}" for s in steps) or 'finish'
        out.append(dict(id=ident, steps=steps, finish=True, baseline=p == legacy_key,
                        cost=sum(s['cost'] for s in steps), prior=pool[p],
                        half_steps=half, full_steps=full,
                        half_threshold=island.construction_threshold(game.plan_space,full=False),
                        full_threshold=island.construction_threshold(game.plan_space,full=True),
                        features=_features(game,steps,half,full,totals)))
    return out


def contract():
    upstream = {}
    for filename, expected in (('island-six-v1.json',TURN_SHA),('island-six-events-v2.json',EVENT_SHA)):
        if sha256((ROOT/'models'/filename).read_bytes()).hexdigest() != expected:
            raise ValueError('建设模型与回合或事件权重不匹配')
        upstream[filename] = expected
    domain = policy.contract()
    return dict(format=FORMAT, feature_version=FEATURE_VERSION, context_fields=list(CONTEXT_FIELDS),
                plan_fields=list(PLAN_FIELDS), upstream=upstream, deck=domain['deck'], preset=domain['preset'],
                episode_behavior=domain['episode_behavior'], canonical_content_sha256=domain['canonical_content_sha256'],
                candidate_limit=LIMIT, beam=BEAM, terminal_weight=TERMINAL_WEIGHT,
                score_type='relative_preference', planner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def shapes():
    return dict(context=(HIDDEN,CONTEXT_DIM), plan=(HIDDEN,PLAN_DIM), bias=(HIDDEN,),
                policy=(HIDDEN,), direct=(PLAN_DIM,), terminal=(HIDDEN+PLAN_DIM,))


def load_facility_model(path):
    with Path(path).open('rb') as f:
        raw = f.read(policy.LIMIT_BYTES + 1)
    if len(raw) > policy.LIMIT_BYTES:
        raise ValueError('建设权重文件过大')
    try:
        obj = json.loads(raw,object_pairs_hook=policy._unique_dict,parse_constant=policy._reject_number)
    except RecursionError as e:
        raise ValueError('建设权重嵌套非法') from e
    from .jc_mixed_coach import matches_facility_contract
    if (type(obj) is not dict or set(obj) != {'contract','weights','training'}
            or not matches_facility_contract(raw, obj['contract'], contract())
            or type(obj['training']) is not dict):
        raise ValueError('建设权重契约不匹配')
    w = obj['weights']
    if type(w) is not dict or set(w) != set(shapes()):
        raise ValueError('建设权重结构非法')
    for k, shape in shapes().items():
        if len(shape) == 1:
            policy._vector(w[k],shape[0])
        else:
            if type(w[k]) is not list or len(w[k]) != shape[0]:
                raise ValueError('建设权重矩阵非法')
            for row in w[k]:
                policy._vector(row,shape[1])
    return w


def rank_plans(model, context, plans):
    policy._vector(context,CONTEXT_DIM)
    g = [math.sumprod(r,context) + b for r,b in zip(model['context'],model['bias'])]
    scores = []
    for plan in plans:
        a = plan['features']
        policy._vector(a,PLAN_DIM)
        h = [math.tanh(x + math.sumprod(row,a)) for x,row in zip(g,model['plan'])]
        score = math.sumprod(model['policy'],h) + math.sumprod(model['direct'],a)
        score += TERMINAL_WEIGHT * math.sumprod(model['terminal'],h+a)
        scores.append((score,plan))
    return sorted(scores,key=lambda x:(-x[0],x[1]['id']))


def facility_advice(game, model):
    plans = candidate_plans(game)
    if not plans:
        raise ValueError('当前没有合法可确认的建设队列')
    score, best = rank_plans(model,facility_context(game),plans)[0]
    before = game.plan_space - game.plan_used
    labels = ' → '.join(s['label'] for s in best['half_steps']) or '无'
    later = ' → '.join(s['label'] for s in best['full_steps']) or '无'
    return dict(id=best['id'], steps=best['steps'], finish=True, score=score, baseline=best['baseline'],
                prefix=[dict(s) for s in game.plan], phase=game.plan_phase, capacity=game.plan_space,
                used=game.plan_used, remaining=before, cost=best['cost'], remaining_after=before-best['cost'],
                half_steps=best['half_steps'], full_steps=best['full_steps'], half_threshold=best['half_threshold'],
                full_threshold=best['full_threshold'], records_considered=len(plans),
                reason=f"按模型相对偏好排序。半程（{best['half_threshold']}开拓点）依序建成：{labels}。"
                       f"完工（{best['full_threshold']}开拓点）再建成：{later}。")
