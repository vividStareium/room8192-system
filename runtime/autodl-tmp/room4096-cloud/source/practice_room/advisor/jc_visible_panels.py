"""Additional public facts from the offline practice room's panels."""

import evolution_facts
from evolution_rules import RULES, eligible
from skill_prices import BWIKI_ROWS

from practice_room.skills import evolution
from practice_room.training import CLINIC_LAZY_IDENTITIES

from .jc_decision_cache import cached_previews


_EVOLUTION_FIELDS = ('original_id', 'target_id', 'kind', 'original_name', 'target_name',
                     'eligibility', 'identity_resolved', 'selectable', 'reasons')


def _evolution(game):
    if not game.final_shop:
        return None
    state = vars(game)
    binding = game._skill_binding()
    index = evolution_facts._index()
    # The UI's transaction revision fingerprints the full state and RNG.
    # Supply a constant so the view evaluates only gameplay eligibility.
    view = evolution.view(
        state, evolution_facts.capture_bound(state, binding), 'public-panel',
        race_pending=game._race_pending(), binding=binding, rules=RULES,
        eligible=eligible, index=index, bwiki_rows=BWIKI_ROWS,
        distance_counts=evolution_facts.distance_practice_counts(state.get('skills'), index),
    )
    return dict(scenario_used=view['scenario_used'], history_status=view['history_status'],
                gaps=view['gaps'], candidates=[{key: row[key] for key in _EVOLUTION_FIELDS}
                                              for row in view['candidates']])


def _clinic(game):
    targets = {}
    for target in sorted(CLINIC_LAZY_IDENTITIES):
        preview = game.clinic_preview(target)
        targets[target] = dict(available=preview.available, reason=preview.reason,
                               success_probability=preview.success_probability,
                               source='simulated_assumption')
    return targets


def _training(game):
    if game.pending_events or game.done:
        return None
    panel = {}
    if game.ura_stage and not game.final_shop:
        panel['ura_expired_tickets'] = getattr(game, 'ura_expired_tickets', None)
    if not getattr(game, 'laziness_training_enabled', False):
        return panel

    normal = []
    for action, preview in enumerate(cached_previews(game, cache=False, _borrow=True)):
        rule = preview.get('laziness')
        if rule is not None:
            normal.append(dict(action=action, status=rule['status'],
                               refusal_probability=rule['refusal_probability']))
    if normal:
        panel['normal_laziness'] = normal
        # Both engine previews apply the same condition rule. Reuse it here
        # without drawing the island forecast's hidden house-member ordering.
        if (not game.final_shop and len(game.cards) == 6 and game.ticket
                and not (game.camp or game.ura_stage or game.goal)):
            panel['island_laziness'] = dict(status=normal[0]['status'],
                                            refusal_probability=normal[0]['refusal_probability'])
    return panel


def _goal(game):
    if game.done or game.final_shop or game.pending_events or game.ura_stage:
        return None
    row = game.next_goal
    if row is None:
        return None
    detail = dict(name=row[1], distance_type=row[4])
    requirement = game.next_goal_requirement
    if requirement is not None:
        detail.update(goal_id=requirement['goal_id'], rule_key=requirement['rule_key'],
                      max_rank=requirement['max_rank'])
    return detail


def supplemental_panels(game, kind) -> dict:
    """Project facts absent from room_items' base panels and scalar features."""
    if game is None or kind == 'deck':
        return {}
    return dict(awakening=game.awakening_practice_view(), evolution=_evolution(game),
                clinic=_clinic(game), training=_training(game), next_goal=_goal(game))
