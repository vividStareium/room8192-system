"""Player-visible turn observations for the offline six-card advisor.

Rows follow the actual deck. Only members refer to slot numbers; slot numbers
are never numeric features. All vectors are fresh lists in the named order.
A zero preview mask means that the numeric forecast is unavailable.
"""

from practice_room.core import displayed, internal

from .jc_decision_cache import cached_previews

FEATURE_VERSION = 'island-six-visible-v1'

_STATS = ('speed', 'stamina', 'power', 'guts', 'wisdom')
_FACILITIES = (*_STATS, 'house')
_CARD_IDS = ('support-30186', 'support-30259', 'support-30256', 'support-30217',
             'support-30019', 'tucker-bryne-instinct')
_APTITUDES = ('草地', '沙地', '短距离', '一哩', '中距离', '长距离', '领头', '前列', '居中', '后追')
_CONDITIONS = ('なまけ癖', '太り気味', '练习上手', '练习上手◎', '练习下手', '夜ふかし気味', '幸运体质')
_CARD_PANEL = ('friendship', 'training', 'motivation', 'specialty', 'bond', 'race', 'fans',
               'hint_lv', 'hint_rate', 'wisdom_heal', 'fail_drop', 'cost_drop',
               'event_heal', 'event_effect')
_PANEL_UNITS = (100, 100, 100, 100, 100, 100, 100, 5, 100, 10, 100, 100, 100, 100)
_BONUSES = (*_STATS, 'skill_pt')


def _names(prefix, fields):
    return tuple(f'{prefix}_{field}' for field in fields)


GLOBAL_FIELDS = (
    'turn', 'remaining', 'year', 'camp', 'ura', 'mandatory_race', 'next_goal_known',
    'to_goal', 'goal_distance', 'goal_rank', 'to_plan', 'to_evaluation',
    'hp', 'max_hp', 'hp_fraction', 'mood', 'skill_pt', 'fans', 'fans_known',
    'passed_goals', 'learned_count', 'hint_count', 'hint_levels', 'unique_level',
    *_names('stat', _STATS), *_names('cap', _STATS), *_names('growth', _STATS),
    *_names('apt', _APTITUDES), *_names('condition', _CONDITIONS), 'other_condition',
    'ticket', 'pioneer', 'phase', 'space', 'used_space', 'evaluations', 'great_evaluations',
    'bonus_training', 'bonus_pioneer', 'bonus_hint', 'guest_count', 'friend_unlocked',
    'outing_stage', *_names('facility', _FACILITIES), *_names('branch', _FACILITIES),
    *_names('planned_level', _FACILITIES), *_names('planned_branch', _FACILITIES),
)
CARD_FIELDS = (
    *_names('identity', _CARD_IDS), *_names('type', (*_STATS, 'friend')), 'level',
    'panel_visible', 'bond_now', *_names('position', ('absent', *_STATS)), 'shiny', 'hint',
    *_CARD_PANEL, *_names('base_bonus', _BONUSES), *_names('initial', _STATS),
    'initial_skill_pt', 'bond_unique', 'friendship_unique', 'unique_active',
    'unique_training', 'unique_motivation', *_names('unique_bonus', _BONUSES),
)
ACTION_FIELDS = (
    *_names('action', range(11)), 'preview_visible', *_names('gain', _STATS),
    'skill_pt_gain', 'hp_change', 'fail_rate', 'pioneer_gain', 'hint_count',
    'shiny_count', 'support_count', 'guest_count',
)
GLOBAL_DIM, CARD_DIM, ACTION_DIM = map(len, (GLOBAL_FIELDS, CARD_FIELDS, ACTION_FIELDS))


def _until(turn, schedule):
    # -1 distinguishes a finished calendar from a milestone due this turn.
    return next(((target - turn) / 78 for target in schedule if target >= turn), -1.0)


def _global(game, config, caps):
    turn = game.turn
    goal = game.next_goal_requirement
    conditions = {game._condition_identity(condition) for condition in game.conditions}
    planned = {item['type']: item for item in game.plan}
    return [
        turn / 78, (78 - turn) / 78, min(2, (turn - 1) // 24) / 2,
        float(game.camp), float(game.ura_stage is not None),
        float(bool(game.goal) or turn in (74, 76, 78)), float(goal is not None),
        (goal['turn'] - turn) / 78 if goal else -1.0,
        goal['distance_m'] / 3600 if goal else 0.0,
        (goal['max_rank'] or 0) / 10 if goal else 0.0,
        _until(turn, config['PLAN_TURNS']), _until(turn, config['EVAL_TURNS']),
        game.hp / 100, game.max_hp / 100, game.hp / game.max_hp, (game.mood - 3) / 2,
        game.skill_pt / 1000, game.fans_estimate / 200000, float(game.fans_complete),
        game.passed / 10, len(game.skills) / 30, len(game.hints) / 50,
        sum(game.hints.values()) / 100, (game.unique_initial_level + game.unique_level_delta) / 6,
        *(s / 2000 for s in game.display_stats), *(c / 2000 for c in caps),
        *(g / 100 for g in config['GROWTH']),
        *(('GFEDCBAS'.index(game.aptitudes[k]) + 1) / 8 for k in _APTITUDES),
        *(float(c in conditions) for c in _CONDITIONS),
        float(any(c not in _CONDITIONS for c in conditions)),
        game.ticket / 3, game.pioneer / 1000, (game.plan_phase + 1) / 5,
        game.plan_space / 8, game.plan_used / 8, len(game.evaluations) / 5,
        sum(game.evaluation_great) / 5, game.bonus_training / 100,
        game.bonus_pioneer / 100, game.bonus_hint / 100, len(game.guest_types) / 11,
        float(game.friend_unlocked), game.outing_stage / 5,
        *(level / 5 for level in game.facilities), *map(float, game.branches),
        *(planned[i]['level'] / 5 if i in planned else 0.0 for i in range(6)),
        *(float(i in planned and planned[i]['branch']) for i in range(6)),
    ]


def _card(game, slot, profile, panel, friendship_locations):
    card = game.cards[slot]
    pos = game.positions[slot] if panel else None
    bond = game.bonds[slot] if panel else 0
    # Permanent uniques are already included in the base profile. For conditional
    # uniques, expose both the printed increment and its ordinary-training trigger.
    rules = profile.get('conditional_effects', ())
    bond_rule = friendship_rule = active = False
    training = motivation = 0
    bonus = [0] * 6
    for rule in rules:
        when = rule['when']
        if 'bond_at_least' in when:
            bond_rule = True
            active |= panel and bond >= when['bond_at_least']
        elif when.get('participates_in_friendship_training'):
            friendship_rule = True
            active |= pos in friendship_locations
        add = rule['add']
        training += add.get('training', 0)
        motivation += add.get('motivation', 0)
        if 'bonus' in add:
            bonus = [a + b for a, b in zip(bonus, add['bonus'], strict=True)]
    return [
        *(float(card['card_id'] == card_id) for card_id in _CARD_IDS),
        *(float(card['type'] == t) for t in range(6)), card['level'] / 50,
        float(panel), bond / 100, *(float(pos == p) for p in range(-1, 5)),
        float(panel and game.shiny(slot)), float(panel and game.hint_marks[slot]),
        *(card.get(key, 0) / unit for key, unit in zip(_CARD_PANEL, _PANEL_UNITS, strict=True)),
        *(v / 5 for v in card['bonus']), *(v / 50 for v in card['initial']),
        profile.get('initial_skill_pt', 0) / 50, float(bond_rule), float(friendship_rule),
        float(active), training / 100, motivation / 100, *(v / 5 for v in bonus),
    ]


def encode(game):
    """Read one Practice decision. The caller owns a stable snapshot or the room lock."""
    from .runner import legal_actions

    legal = legal_actions(game)
    config = game._config().values
    caps = config['CAPS']
    panel = not game.pending_events
    friendship_locations = {pos for i, pos in enumerate(game.positions)
                            if panel and pos in range(5) and game.cards[i]['type'] == pos
                            and game.bonds[i] >= 80}
    cards = [_card(game, i, profile, panel, friendship_locations)
             for i, profile in enumerate(config['card_instances'][:len(game.cards)])]
    obs = {'global': _global(game, config, caps), 'cards': cards, 'actions': []}
    if not legal:
        return obs

    previews = cached_previews(game, cache=False, _borrow=True) if any(a < 5 for a in legal) else ()
    for action in legal:
        features = [float(action == a) for a in range(11)]
        guests = 0
        if action < 5:
            members = [i for i, pos in enumerate(game.positions) if pos == action]
            guests = game.guest_positions.count(action)
            preview = previews[action]
            gains = preview['trainValue']
            features += [
                1.0, *((displayed(min(internal(cap), stat + gain)) - displayed(stat)) / 100
                       for cap, stat, gain in zip(caps, game.stats, gains[:5], strict=True)),
                gains[5] / 100, preview['trainVitalChange'] / 100, preview['failRate'] / 100,
                preview['mj_trainPioneerPt'] / 100,
            ]
        else:
            # Island training links only to visible positions at open facilities.
            # Sampling house occupants, even with a cloned RNG, leaks future information.
            if action == 8:
                members = [i for i, pos in enumerate(game.positions)
                           if pos in range(5) and game.facilities[pos] > 0]
                guests = sum(pos in range(5) and game.facilities[pos] > 0
                             for pos in game.guest_positions)
            elif action == 9:
                members = [i for i, card in enumerate(game.cards)
                           if card['card_id'] == 'tucker-bryne-instinct']
            else:
                members = []
            features += [0.0] * 10
        training_members = members if action < 5 or action == 8 else ()
        features += [sum(game.hint_marks[i] for i in training_members) / 6,
                     sum(game.shiny(i) for i in training_members) / 6,
                     len(members) / 6, guests / 11]
        obs['actions'].append({'id': action, 'features': features, 'members': members})
    return obs
