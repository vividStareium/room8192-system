"""Offline S11 state transitions. Taiwan master values come from the process loader.

Engine contract: open_turn after increment, close_turn after action events (including
evaluation, free tickets and expiry), plus facility_choices/finish_plan/build/
add_pioneer/camp_build. Register STATE_FIELDS as optional engine record fields.
This module applies ticket_hint and evaluation_hint. The engine owns queue_link.

Reference semantics: umamusume_ps 7bb6298, scenarios/pioneer/{impl,producers,master,
formula}. AGPL-3.0. JP event rewards and team composition are reference rules.
"""
from functools import cache
from itertools import groupby
from types import SimpleNamespace

from practice_room import tw_events
from practice_room.tw_data import get_tw_data
from practice_room.tw_kernel import rules


STATE_FIELDS = ('island_deck_type', 'island_team', 'island_guest_ids', 'island_point_totals',
                'island_camp_tickets')


@cache
def _calendar():
    config = rules().config
    calendar = config['calendar']
    events = config['scenario_events']
    rewards = {(r['check_point'], r['result_state']): r for r in events['evaluations']}
    beats = {r['kind']: r['turn'] for r in events['calendar']
             if r['kind'] in ('camp_ticket', 'free_tickets', 'live_open')}
    return calendar, events, rewards, beats


def _deck(game):
    master = get_tw_data().support_by_id
    return [(master[int(slot['support_card_id'])], slot['level'])
            for slot in game._require_card_instances()]


def _chara(card):
    return card['source']['support_card_data']['chara_id']


def deck_type(game):
    for card, level in _deck(game):
        if _chara(card) == 9049:
            return 1 if card['rarity'] < 3 else 2 + int(level >= 41)
    return 0


def outing_reward(game, choice=1):
    """Points on the JP 211075 outing choice (one-based). SP belongs to events."""
    if choice not in (1, 2):
        raise ValueError('unknown Tucker outing choice')
    if not _active(game):
        return 0
    for card, level in _deck(game):
        if _chara(card) == 9049:
            rows = rules().config['facilities']['tables']['outing_effect']
            eligible = [r for r in rows if r['chara_id'] == 9049 and r['min_lv'] <= level]
            band = max(r['min_lv'] for r in eligible)
            choices = sorted((r for r in eligible if r['min_lv'] == band), key=lambda r: r['id'])
            return choices[choice - 1]['value']
    return 0


def _active(game):
    cal = _calendar()[0]
    return (cal['first_plan_turn'] <= game.turn <= cal['last_point_turn']
            and game.plan_phase >= 0 and game.turn not in game.evaluation_settled_turns)


def race_points(game, goal):
    if not _active(game):
        return 0
    p = rules().training['points']
    base = p['race_base']
    race_bonus = sum(value for effect, period, value, target in rules().board(game)[5]
                     if effect == 206 and period == 9 and target == 1)
    return base * (100 + game.bonus_pioneer) // 100 + (
        p['goal_extra'] if goal else base * race_bonus // 100)


def _team(game, *, form):
    cards = [card for card, _ in _deck(game)]
    deck_charas = {_chara(c) for c in cards}
    # This integration targets the pinned Chrono Genesis career.
    if game.content_identity['character_id'] != 'chrono-genesis':
        raise ValueError('unmapped island trainee')
    trainee = get_tw_data().character_by_id[113301]['chara_id']
    occupied = deck_charas | {trainee}
    if form:
        team = list(dict.fromkeys(_chara(c) for c in cards if c['support_card_type'] == 1
                                  and _chara(c) != trainee))
        links = _calendar()[1]['link_choices']
        team.extend(r['chara_id'] for r in links if r['chara_id'] != 9049
                    and r['chara_id'] not in occupied)
        count = 11 - len(team)
    else:
        team = list(game.island_team)
        count = 3
    # The only scenario NPC in the drawable 1000..1999 range is 1139.
    pool = sorted({r['chara_id'] for r in get_tw_data().character_by_id.values()
                   if 1000 <= r['chara_id'] < 2000} - occupied - set(team) - {1139})
    team.extend(game.rng.sample(pool, count))
    game.island_team = team
    game.island_guest_ids = [chara for chara in team if chara not in deck_charas]
    # The reference gives non-card islanders an identity but no training specialty.
    game.guest_types = [None] * len(game.island_guest_ids)


def open_turn(game):
    cal, _, _, beats = _calendar()
    if game.turn == beats['camp_ticket'] and getattr(game, 'island_camp_tickets', 0):
        tw_events.calendar(game, 'arrival', camp_ticket_pending=True)
        game.island_camp_tickets = 0
        game._preview_cache = None
    if game.turn == cal['first_plan_turn']:
        if game.plan_phase >= 0:
            return
        game.island_deck_type = deck_type(game)
        game.island_camp_tickets = 0
        game.island_point_totals = []
        _team(game, form=True)
    elif game.turn - 1 not in game.evaluation_settled_turns:
        return
    phase = len(game.evaluation_settled_turns) + 1
    row = rules().plans.get((game.island_deck_type, phase))
    if not row or game.plan_phase == phase - 1:
        return
    # The master marks planning at the preceding checkpoint close, except tutorial.
    if game.turn != row['planning_turn'] + int(phase > 1):
        raise ValueError('unexpected plan turn')
    game.plan_space, remainder = divmod(row['target_pt'], 100)
    if remainder:
        raise ValueError('fractional planning slot')
    game.plan_phase, game.planning = phase - 1, True
    game.plan, game.selected, game.plan_used = [], set(), 0
    game.pioneer = 0
    game.built_half = game.built_full = False


def _available(game, labels):
    # Quote all remaining master transitions, including ones outside the budget.
    board = SimpleNamespace(facilities=game.facilities, branches=game.branches,
                            selected=game.selected, plan_used=0, plan_space=float('inf'))
    return rules().choices(board, labels)


def _completion(rows, remaining):
    """First legal completion in master order, or None for a dead end."""
    groups = [list(group) for _, group in groupby(rows, lambda row: row['type'])]
    @cache
    def exact(index, left):
        if left == 0:
            return ()
        if index == len(groups):
            return None
        for row in groups[index]:
            if row['cost'] <= left:
                tail = exact(index + 1, left - row['cost'])
                if tail is not None:
                    return (row,) + tail
        return exact(index + 1, left)
    suffix = exact(0, remaining)
    if suffix is None:
        cheapest = tuple(min(group, key=lambda row: row['cost']) for group in groups)
        if sum(row['cost'] for row in cheapest) <= remaining:
            return cheapest
    return suffix


def facility_choices(game, labels):
    if not game.planning:
        return []
    rows = _available(game, labels)
    left = game.plan_space - game.plan_used
    return [r for r in rows if r['cost'] <= left and _completion(
        [other for other in rows if other['type'] != r['type']], left - r['cost']) is not None]


def finish_plan(game):
    """Keep one policy selection as the priority, then fill its legal master budget."""
    from data import FACILITIES
    game._require_no_race_pending()
    if game.pending_events or not game.planning or not game.plan:
        raise ValueError('没有可确认的建设计划')
    suffix = _completion(_available(game, FACILITIES), game.plan_space - game.plan_used)
    if suffix is None:
        raise ValueError('所选设施无法组成合法建设计划')
    game.plan.extend(suffix)
    game.selected.update(r['type'] for r in suffix)
    game.plan_used += sum(r['cost'] for r in suffix)
    game.planning = False
    game.log.append(f'第{game.turn}回合建设计划：' + '、'.join(r['label'] for r in game.plan))


def _bounds(game):
    row = rules().plans[game.island_deck_type, game.plan_phase + 1]
    return sorted(rules().thresholds[game.island_deck_type, row['check_point_turn']])


def build(game, full):
    game._require_no_race_pending()
    if game.plan_phase < 0 or (game.built_full if full else game.built_half):
        return
    limit = _bounds(game)[int(full)]
    if game.pioneer < limit:
        return
    running = 0
    built = []
    for row in game.plan:
        running += row['cost'] * 100
        if not full and running > limit:
            break
        game.facilities[row['type']] = row['level']
        game.branches[row['type']] = row['branch']
        built.append(row['label'])
    del game.plan[:len(built)]
    game.built_half = True
    if full:
        game.built_full = True
    if built:
        game.log.append('设施建成：' + '、'.join(built))
    game._preview_cache = None


def _cross(game, before):
    half, full = _bounds(game)
    for threshold, second in ((half, False), (full, True)):
        already = game.built_full if second else game.built_half
        if not already and before < threshold <= game.pioneer:
            build(game, second)
            if game.turn in _calendar()[0]['summer_turns']:
                game.island_camp_tickets += 1
            else:
                game.ticket = min(1, game.ticket + 1)
                tw_events.ticket_hint(game)


def add_pioneer(game, n):
    game._require_no_race_pending()
    if type(n) is not int:
        raise ValueError('noninteger development points')
    if n > 0 and _active(game):
        before = game.pioneer
        game.pioneer += n
        _cross(game, before)


def camp_build(game):
    if _active(game):
        _cross(game, 0)


def _evaluate(game, phase):
    from practice_room.island import evaluate
    result = evaluate(phase, game.pioneer, game.plan_space)
    great = result.great
    if great:
        build(game, True)
    if not tw_events.settle_evaluation(game, phase, great):
        raise RuntimeError('checkpoint reward already recorded')
    if great:
        game.hp_add(result.hp_gain)
        game.npc_bond['yayoi'] = min(100, game.npc_bond['yayoi'] + 5)
    if result.raise_training_counts:
        game.counts = [min(16, n + 4) for n in game.counts]
        _team(game, form=False)
    game.bonus_training, game.bonus_hint, game.bonus_pioneer = result.bonuses
    game.evaluation_settled_turns.add(game.turn)
    game.evaluation_great.append(great)
    text = f'第{game.turn}回合评价会：' + ('大好评' if great else '好评')
    game.evaluations.append(text)
    game.log.append(text)
    game.island_point_totals.append(game.pioneer)
    game.pioneer, game.plan = 0, []
    game.final_evaluation_delta_settled = phase == 5
    game._preview_cache = None


def close_turn(game):
    cal, _, _, beats = _calendar()
    if game.turn in cal['checkpoint_turns']:
        if game.turn in game.evaluation_settled_turns:
            raise RuntimeError('评价已结算')
        phase = cal['checkpoint_turns'].index(game.turn) + 1
        if game.plan_phase != phase - 1:
            raise ValueError('评价与当前计划不一致')
        _evaluate(game, phase)
    elif game.turn == beats['free_tickets']:
        tw_events.calendar(game, 'close')
    elif game.turn == beats['live_open'] and game.ura_expired_tickets is None:
        game.ura_expired_tickets, game.ticket = game.ticket, 0
