"""Visible-state baseline for the ordinary six-card practice room."""
from practice_room.core import apply_stat_gain, is_summer_camp
from practice_room.island import construction_threshold


def _ticket_value(game, previews):
    # Estimation from visible participants and facilities only. The island
    # preview itself can sample the beach house using the future episode RNG.
    participants = [i for i, pos in enumerate(game.positions)
                    if pos in range(5) and game.facilities[pos] > 0]
    shiny = sum(game.shiny(i) for i in participants)
    remaining = sum(not is_summer_camp(t) and game._scheduled_goal(t) is None
                    for t in range(game.turn, 73))
    expires = remaining <= game.ticket
    overwrite = (not game.built_full and game.plan_phase >= 0 and
                 game.pioneer + max(p['mj_trainPioneerPt'] for p in previews) >=
                 construction_threshold(game.plan_space, full=game.built_half))
    return (23 + 5 * sum(game.facilities[:5]) + 6 * len(participants) + 14 * shiny
            + 0.32 * (game.max_hp - game.hp) + 16 * overwrite + 75 * expires)


def rule_action(game):
    """Return an executable action for a settled turn without reading hidden RNG."""
    from .runner import legal_actions
    legal = legal_actions(game)
    if not legal:
        raise ValueError('规则基线只接受明确的回合选择')
    if len(legal) == 1:
        return legal[0]
    previews = game.previews(cache=False)
    caps = game._config().values['CAPS']
    scores = {}
    hp_value = 0.85 if game.hp < 55 else 0.58
    if game.turn > 74:
        hp_value *= 0.4
    for action, preview in enumerate(previews):
        values = preview['trainValue']
        gain = sum((apply_stat_gain(old, delta, cap) - old) * (1 + min(old, 1600) / 2000)
                   for old, delta, cap in zip(game.stats, values[:5], caps, strict=True))
        members = [i for i, pos in enumerate(game.positions) if pos == action]
        future_bond = max(0, 1 - game.turn / 65)
        bond = sum(8 * (game.bonds[i] < 80) + 5 * (game.cards[i]['type'] == 5 and not game.friend_unlocked)
                   for i in members) * future_bond
        hints = 4 * sum(game.hint_marks[i] for i in members)
        hp = min(game.max_hp - game.hp, preview['trainVitalChange'])
        failure = preview['failRate'] / 100
        refusal = preview.get('laziness', {}).get('refusal_probability', 0)
        pioneer = preview['mj_trainPioneerPt'] * (0.12 if not game.built_full else 0.02)
        reward = gain + 0.75 * values[5] + hp_value * hp + bond + hints + pioneer
        scores[action] = (1 - refusal) * ((1 - failure) * reward - failure * (5 if action == 4 else 30))
    missing = game.max_hp - game.hp
    mood_value = (5 - game.mood) * 6
    scores[5] = hp_value * min(missing, 51) - 8
    scores[6] = hp_value * min(missing, 40 if game.camp_training else 10) + mood_value - 6
    scores[7] = 10
    if 8 in legal:
        scores[8] = _ticket_value(game, previews) * (1 - refusal)
    scores[9] = 22 + hp_value * min(40, missing) + mood_value
    scores[10] = hp_value * min(20, missing) + min(32, 3 * (78 - game.turn))
    return max(legal, key=scores.__getitem__)
