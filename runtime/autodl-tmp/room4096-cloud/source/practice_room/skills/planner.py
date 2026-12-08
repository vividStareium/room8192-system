"""Pure score estimates and bounded planning on an isolated purchase simulator."""

import copy
from fractions import Fraction
import hashlib
import json


def strict_plan_equal(actual, expected):
    """Compare the JSON-shaped plan without bool/int/float coercion."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        if (not all(type(k) is str for k in actual) or
                not all(type(k) is str for k in expected) or actual.keys() != expected.keys()):
            return False
        return all(strict_plan_equal(actual[k], expected[k]) for k in expected)
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            strict_plan_equal(a, b) for a, b in zip(actual, expected))
    return type(expected) in (str, int, float, bool, type(None)) and actual == expected


def score_increment(name, *, skills, aptitudes, unique_name, inherited_hints, inherited_learned, score_skills):
    """Known chain estimate only; unknown identities may hide relationships."""
    if name in inherited_hints:
        return dict(value=None, status='inherited_identity_unknown', sources=[])
    one = score_skills([name], aptitudes)
    detail = next(iter(one['details'].values()))
    if detail['value'] is None or detail['chain'] is None:
        return dict(value=None, status=detail['status'], sources=detail['sources'])
    names = [n for n in skills if n != unique_name and
             n not in inherited_learned]
    before = score_skills(names, aptitudes)
    old = next((v for v in before['details'].values()
                if v['chain'] == detail['chain']), None)
    after = score_skills(names + [name], aptitudes)
    new = next((v for v in after['details'].values()
                if v['chain'] == detail['chain']), None)
    if new is None or new['value'] is None or (old is not None and old['value'] is None):
        return dict(value=None, status='chain_increment_unknown', sources=detail['sources'])
    return dict(value=new['value'] - (old['value'] if old else 0),
                status=detail['status'], sources=detail['sources'])

def score_loss_risks(name, *, skills, aptitudes, unique_name, inherited_learned, score_skills, skill_ancestors):
    """Known scored chains that this purchase would or might conceal."""
    names = [n for n in skills if n != unique_name and
             n not in inherited_learned]
    before = score_skills(names, aptitudes)
    after = score_skills(names + [name], aptitudes)
    after_chains = {d['chain']: d for d in after['details'].values() if d['chain'] is not None}
    risks = []
    for detail in before['details'].values():
        chain = detail['chain']
        if chain is None or detail['value'] is None:
            continue
        new = after_chains.get(chain)
        if new is None or new['value'] is None:
            risks.append(dict(chain=chain, known_value=detail['value'],
                              reason='known_chain_becomes_unknown'))
    # When score metadata cannot identify the candidate, its price
    # prerequisite still establishes a possible relationship to an owned
    # scored ancestor. Do not assume the unrecognized upper is unrelated.
    candidate = next(iter(score_skills([name], aptitudes)['details'].values()))
    # An already-owned unresolved upper can hide a newly acquired known
    # lower even though the current subtotal does not decrease. Detect the
    # final chain result, independently of purchase order.
    if candidate['chain'] is not None and candidate['value'] is not None:
        new = after_chains.get(candidate['chain'])
        if new is None or new['value'] is None:
            risks.append(dict(chain=candidate['chain'], known_value=candidate['value'],
                              reason='known_candidate_hidden_by_unknown_upper'))
    if candidate['chain'] is None:
        ancestors = set(skill_ancestors(name))
        for detail in before['details'].values():
            if detail['chain'] is None or detail['value'] is None:
                continue
            for ancestor in ancestors:
                ad = next(iter(score_skills([ancestor], aptitudes)['details'].values()))
                if ad['chain'] == detail['chain'] and not any(r['chain'] == detail['chain'] for r in risks):
                    risks.append(dict(chain=detail['chain'], known_value=detail['value'],
                                      reason='unknown_upper_of_known_prerequisite'))
                    break
    return risks

def plan_skill_spend(sim, mode, *, race_pending, score_skills, skill_ancestors):
    """Search against a caller-owned, detached purchase simulator.

    'conservative' protects known chains; 'spend_max' searches spending
    first and reports score risks. The simulator may be mutated; it must
    never be the authoritative game. Search is bounded, with no global
    optimum or complete-score guarantee.
    """
    if type(mode) is not str or mode not in ('conservative', 'spend_max'):
        raise ValueError('技能规划模式无效。')
    initial_shop = sim.skill_shop()
    snapshot = dict(points=sim.skill_pt, skills=sim.skills, hints=sim.hints,
                    inherited_hints=getattr(sim, 'inherited_hints', {}),
                    inherited_learned=sorted(getattr(sim, 'inherited_learned', set())),
                    conflicts=sorted(getattr(sim, 'inherited_hint_conflicts', set())),
                    conditions=sorted(sim.conditions), aptitudes=sim.aptitudes,
                    done=sim.done, pending=bool(sim.pending_events),
                    turn_in_progress=sim.turn_in_progress, race_pending=race_pending,
                    shop=initial_shop)
    points_before = sim.skill_pt
    token = hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()
    steps = []
    blocked = sim.done or bool(sim.pending_events) or sim.turn_in_progress or race_pending

    def add_step(game, name, phase):
        row = next(row for row in game.skill_shop() if row['name'] == name)
        estimate = game._skill_plan_increment(name)
        risks = game._skill_score_loss_risks(name)
        game.buy_skill(name)
        return dict(name=name, cost=row['cost'], phase=phase,
                    score_increment=estimate['value'], score_status=estimate['status'],
                    score_sources=estimate['sources'], score_risks=risks)

    if not blocked:
        # Build each feasible prerequisite package against the current state.
        # Re-estimate after every chosen package; score/cost is a heuristic.
        while mode == 'conservative':
            rows = {r['name']: r for r in sim.skill_shop()}
            packages = []
            for target in sorted(rows):
                path, seen, node = [], set(), target
                while node and node in rows and not rows[node]['learned']:
                    if (node in seen or type(rows[node]['cost']) is not int or
                            rows[node]['cost'] < 0):
                        path = []
                        break
                    seen.add(node)
                    path.append(node)
                    node = rows[node]['prerequisite']
                if not path or (node and (node not in rows or not rows[node]['learned'])):
                    continue
                path.reverse()
                cost = sum(rows[n]['cost'] for n in path)
                if cost > sim.skill_pt:
                    continue
                trial = copy.deepcopy(sim)
                trial_steps = []
                for n in path:
                    if trial._skill_score_loss_risks(n):
                        break
                    trial_steps.append(add_step(trial, n, 'known_score'))
                if len(trial_steps) != len(path):
                    continue
                gains = [item['score_increment'] for item in trial_steps]
                if any(g is None or g < 0 for g in gains) or sum(gains) <= 0:
                    continue
                # Zero-cost known packages precede paid ones, deterministically.
                ratio = Fraction(sum(gains), cost) if cost else Fraction(10**12 + sum(gains))
                packages.append((ratio, sum(gains), -cost, target, path))
            if not packages:
                break
            path = max(packages)[-1]
            for name in path:
                steps.append(add_step(sim, name, 'known_score'))

        # Enumerate reachable subsets, not purchase permutations; a finite cap
        # keeps large/new catalogs responsive. Even exhaustive completion is
        # only optimal for spend after the preceding greedy decisions.
        rows = {r['name']: r for r in sim.skill_shop()}
        names = sorted(n for n, r in rows.items() if not r['learned'] and
                       type(r['cost']) is int and r['cost'] >= 0)
        initial_owned = {n for n, r in rows.items() if r['learned']}
        # Precompute conservative dependencies for risks created by other
        # selected skills; avoids simulating a whole game per search state.
        initial_risks = {n for n in names if sim._skill_score_loss_risks(n)} if mode == 'conservative' else set()
        details = {n: next(iter(score_skills([n], sim.aptitudes)['details'].values())) for n in names}
        risk_after = {n: set() for n in names}
        for n in names if mode == 'conservative' else ():
            if details[n]['value'] is not None:
                continue
            ancestors = set(skill_ancestors(n))
            for other in names:
                if (other == n or details[other]['value'] is None or
                        not (other in ancestors or
                             (details[n]['chain'] is not None and
                              details[n]['chain'] == details[other]['chain']))):
                    continue
                trial = copy.copy(sim)
                trial.skills = sim.skills + [other]
                if trial._skill_score_loss_risks(n):
                    risk_after[n].add(other)
                    # The selected subset must be safe in either order.
                    risk_after[other].add(n)
        todo = [(frozenset(), 0, ())]
        seen = {frozenset()}
        best_cost, best_score, best_path = 0, None, ()
        ordinary = [n for n in sim.skills if n != sim._unique_name() and
                    n not in getattr(sim, 'inherited_learned', set())]
        def score_tiebreak(selected):
            ordinary_selected = [n for n in sorted(selected) if not (
                n in getattr(sim, 'inherited_hints', {}) and
                n not in getattr(sim, 'inherited_hint_conflicts', set()))]
            return score_skills(ordinary + ordinary_selected, sim.aptitudes)['known_subtotal']
        limit, truncated, cursor = 12000, False, 0
        while cursor < len(todo):
            selected, spent, path = todo[cursor]
            cursor += 1
            score = score_tiebreak(selected) if spent >= best_cost else None
            if spent > best_cost or (spent == best_cost and (best_score is None or score > best_score)):
                best_cost, best_score, best_path = spent, score, path
            for name in names:
                if name in selected or name in initial_risks or risk_after[name] & selected:
                    continue
                row = rows[name]
                pre = row['prerequisite']
                if pre and pre not in initial_owned and pre not in selected:
                    continue
                new_cost = spent + row['cost']
                if new_cost > sim.skill_pt:
                    continue
                new_set = selected | {name}
                if new_set in seen:
                    continue
                if len(seen) >= limit:
                    truncated = True
                    break
                seen.add(new_set)
                todo.append((new_set, new_cost, path + (name,)))
            if truncated:
                break
        # Include discovered states even when the cap stopped the traversal.
        for selected, spent, path in todo[cursor:]:
            score = score_tiebreak(selected) if spent >= best_cost else None
            if spent > best_cost or (spent == best_cost and (best_score is None or score > best_score)):
                best_cost, best_score, best_path = spent, score, path
        for name in best_path:
            steps.append(add_step(sim, name, 'remaining_points'))
        # Search truncation can leave many directly affordable skills, and
        # an exact-spend solution can still leave legal zero-cost skills.
        # Recheck the real shop and score risk after each greedy addition.
        def zero_cost_keeps_known_score(game, name):
            ordinary = [n for n in game.skills if n != sim._unique_name() and
                        n not in getattr(game, 'inherited_learned', set())]
            before = score_skills(ordinary, game.aptitudes)['known_subtotal']
            inherited = (name in getattr(game, 'inherited_hints', {}) and
                         name not in getattr(game, 'inherited_hint_conflicts', set()))
            after = score_skills(ordinary if inherited else ordinary + [name],
                                 game.aptitudes)['known_subtotal']
            return after >= before
        while True:
            choices = [r for r in sim.skill_shop() if not r['learned'] and
                       type(r['cost']) is int and 0 <= r['cost'] <= sim.skill_pt and
                       r['prerequisite_met'] and (mode == 'spend_max' or
                                                 not sim._skill_score_loss_risks(r['name'])) and
                       (mode != 'spend_max' or truncated or r['cost'] != 0 or
                        zero_cost_keeps_known_score(sim, r['name']))]
            if not choices:
                break
            row = max(choices, key=lambda r: (r['cost'], r['name']))
            steps.append(add_step(sim, row['name'], 'remaining_points_greedy'))
    else:
        truncated = False

    unavailable = []
    for row in sim.skill_shop():
        if row['learned']:
            continue
        risks = sim._skill_score_loss_risks(row['name'])
        if row['price_status'] == 'invalid':
            reason = 'invalid_price'
        elif row['cost'] is None:
            reason = 'identity_conflict' if row['source_note'].startswith('同名') else 'price_unknown'
        elif type(row['cost']) is not int or row['cost'] < 0:
            reason = 'invalid_price'
        elif blocked:
            reason = 'purchase_blocked'
        elif risks and mode == 'conservative':
            reason = 'known_score_chain_at_risk'
        elif not row['prerequisite_met']:
            reason = 'prerequisite_not_met'
        elif row['cost'] > sim.skill_pt:
            reason = 'insufficient_points'
        else:
            reason = 'not_selected'
        unavailable.append(dict(name=row['name'], cost=row['cost'], reason=reason,
                                prerequisite=row['prerequisite'], source_note=row['source_note'],
                                score_risks=risks))
    warnings = [dict(name=step['name'], **risk) for step in steps for risk in step['score_risks']]
    notice = '评分为社区估计；未知评分及可能隐藏的技能链不视为0，方案不保证总体最优。'
    if truncated:
        notice += '搜索已截断；同额评分比较仅覆盖已评估的方案。'
    if warnings:
        notice += '警告：所选购买会或可能使已知评分链不可计算，具体风险见购买项。'
    return dict(version=1, mode=mode, state_token=token, points_before=points_before,
                points_after=sim.skill_pt, steps=steps, unavailable=unavailable,
                blocked=bool(blocked), spend_search_truncated=truncated,
                policy=('known_score_greedy_then_bounded_spend' if mode == 'conservative'
                        else 'bounded_spend_then_known_score_tiebreak'),
                score_warnings=warnings, notice=notice)
