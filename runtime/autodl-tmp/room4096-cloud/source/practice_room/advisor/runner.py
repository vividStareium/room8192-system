"""In-memory six-card practice episodes. No server, journal, or model dependency."""
from copy import deepcopy

import optional_races
from engine import Practice, inherited_fixed_score, score_skills
from practice_room.content.user_island import USER_PRESET
from practice_room.events import legacy_dispatch
from practice_room.policies.unified import medical_target
from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

from .jc_decision_cache import cached_legal_actions
from .rules import rule_action


def new_game(seed):
    return Practice(seed=seed, preset_id=USER_PRESET, episode_behavior=CURRENT_EPISODE_BEHAVIOR)


def fork_game(game, future_seed=None):
    """Copy the complete in-memory episode, optionally reseeding only future draws."""
    if future_seed is not None and type(future_seed) is not int:
        raise ValueError('future_seed must be an integer or None')
    branch = deepcopy(game)
    if future_seed is not None:
        branch.rng.seed(future_seed)
    return branch


def optional_race(game):
    """The concrete optional race for action 7, or None outside that domain."""
    if 7 not in cached_legal_actions(game) or game.goal or game.ura_stage or _conflict(game) is not None:
        return None
    eligible = optional_races.races_at(game.turn, game=game)
    return min(eligible, key=lambda r: r.race_id, default=None)


def _conflict(game):
    return next((r for r in game.race_results if r.get('reward_status') == 'conflict'), None)


def legal_actions(game):
    """Only executable turn choices; race 7 always maps to a specific race if optional."""
    legal = list(cached_legal_actions(game))
    if not legal or _conflict(game) is not None:
        return []
    if 7 in legal and not game.goal and not game.ura_stage and optional_race(game) is None:
        legal.remove(7)
    if (6 in legal and not game.camp_training and game.friend_unlocked and game.outing_stage < 5
            and game._tucker_actions_enabled() and legacy_dispatch.tucker_outing_stage_known(game)):
        legal.append(9)
    if game.conditions and 5 in legal and medical_target(game) is not None:
        legal.append(10)
    return legal


def apply_action(game, action):
    if type(action) is not int or action not in legal_actions(game):
        raise ValueError(f'回合 {game.turn} 不能执行动作 {action!r}')
    if action == 10:
        game.clinic_visit(medical_target(game))
    elif action == 9:
        game.friend_outing()
    elif action == 7 and not game.goal and not game.ura_stage:
        game.step(7, race_id=optional_race(game).race_id)
    else:
        game.step(action)


def _buy_final_skills(game):
    # Single-skill quotes depend on fixed final-shop aptitudes. Only the owned
    # chain totals and the affordable/prerequisite masks change after a buy.
    quotes = {}
    for row in game.skill_shop():
        name = row['name']
        if row['learned'] or row['cost'] is None or row['cost'] > game.skill_pt:
            continue
        if name in game.inherited_hints:
            if name in game.inherited_hint_conflicts:
                continue
            value, _ = inherited_fixed_score(name)
            chain = None
        else:
            detail = next(iter(score_skills([name], game.aptitudes)['details'].values()))
            value, chain = detail['value'], detail['chain']
            if chain is None:
                continue
        if value is not None and value > 0:
            quotes[name] = value, chain
    while True:
        owned = [n for n in game.skills if n != game._unique_name() and n not in game.inherited_learned]
        owned_chains = {d['chain']: d['value'] for d in score_skills(owned, game.aptitudes)['details'].values()}
        candidates = []
        for row in game.skill_shop():
            name = row['name']
            cost = row['cost']
            if name not in quotes or row['learned'] or not row['prerequisite_met'] or cost > game.skill_pt:
                continue
            value, chain = quotes[name]
            prior = owned_chains.get(chain, 0) if chain is not None else 0
            if prior is not None and value > prior:
                increment = value - prior
                candidates.append((increment / max(1, cost), increment, name))
        for _, _, name in sorted(candidates, reverse=True):
            # Retain the engine's cross-skill identity check on a proposed buy.
            if quotes[name][1] is None or (game._skill_plan_increment(name)['value'] or 0) > 0:
                game.buy_skill(name)
                break
        else:
            return


def advance(game):
    """Settle non-policy work up to the next turn choice. False means terminal."""
    while not game.done:
        game._require_no_race_pending()
        if game.pending_events:
            current = game._classified_pending()
            if current.get('automatic'):
                game.resolve_automatic_event()
            else:
                game.choose_event(0, selected_by='first')
        elif (conflict := _conflict(game)) is not None:
            game.resolve_race_conflict(conflict['turn'], 'gamewith', selected_by='automatic_policy')
        elif game.planning:
            game.recommend()
        elif game.final_shop:
            _buy_final_skills(game)
            game.finish_episode()
        else:
            if not game.legal_actions():
                raise ValueError('当前练习局面没有可推进的回合选择')
            return True
    return False


def play(game, policy=rule_action):
    """Play from the current state and return the engine's known_total practice score."""
    while advance(game):
        apply_action(game, policy(game))
    return game.score()
