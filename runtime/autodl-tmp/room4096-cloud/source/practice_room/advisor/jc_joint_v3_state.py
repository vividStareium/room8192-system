"""Visible candidate and support-card features for the offline joint v3 policy.

Card rows form a set. Deck candidates sort by card key, and episode rows follow
the bound deck for diagnostics. A model can pool rows symmetrically and compare
their position/training-group one-hots. Neither row order nor the absent flag
defines a training group. Counts include the card itself and exclude guests.

The profile prefix keeps the existing level-specific effect, conditional-rule,
hint, and event summaries. It omits individual skill/event IDs and separate
per-action effective modifiers to leave room for the board and group masks.
"""

from collections import Counter
from copy import copy
from functools import lru_cache
from hashlib import blake2b
from math import isfinite
from struct import unpack

from engine import ISLAND
from practice_room import adapters, island, training

from . import event_features, event_policy, facility_planner, features, jc_coach
from . import jc_coach_runner as jr, jc_deck_policy as decks, jc_joint_actions as v2
from . import jc_feature_expansion as _v2_exp
from .jc_joint_actions import KINDS, SHOP_KINDS, final_slots

MAX_FEATURES = 284
MAX_CARDS = 6
CARD_DIM = 92
FEATURE_FIELDS = v2.FEATURE_FIELDS
FEATURE_DIMS = v2.FEATURE_DIMS
_TRAINING_TYPES = decks.TYPES[:5]
CARD_FIELDS = (
    *decks.CARD_FIELDS,                                                     # 0–54
    *(f'card_id_{i}' for i in range(4)),                                     # 55–58
    'new_card', 'position_visible',                                         # 59–60
    *(f'position_{name}' for name in ('absent', *_TRAINING_TYPES)),          # 61–66
    'bond_now', 'shiny', 'hint_mark', 'position_support_count',             # 67–70
    'candidate_membership_known', 'candidate_member',                      # 71–72
    *(f'training_group_{name}' for name in (*_TRAINING_TYPES, 'house')),      # 73–78
    'training_group_support_count',                                        # 79
)
CARD_INDEX = {field: index for index, field in enumerate(CARD_FIELDS)}


@lru_cache(maxsize=512)
def _identity(card_id):
    # Four exact binary fractions preserve a stable 64-bit ID in float32.
    digest = blake2b(card_id.encode('utf-8'), digest_size=8, person=b'jc-v3-card').digest()
    return tuple(word / 65536 for word in unpack('>4H', digest))


def _prefix(space, key):
    _, card_type, profile, _ = space.cards[key]
    return _card_prefix(key, card_type, tuple(profile))


@lru_cache(maxsize=1024)
def _card_prefix(key, card_type, profile):
    return (*(float(card_type == kind) for kind in decks.TYPES), key[1] / 50,
            *map(float, profile[7:]), *_identity(key[0]))


def _check_tokens(rows):
    if len(rows) > MAX_CARDS or any(len(row) != CARD_DIM or not all(map(isfinite, row)) for row in rows):
        raise ValueError('支援卡特征超出 v3 合同')
    return rows


def _option(legacy, cards):
    features = list(map(float, legacy['features']))
    if len(features) > MAX_FEATURES or not all(map(isfinite, features)):
        raise ValueError('候选特征超出 v3 合同')
    return dict(id=legacy['id'], choice=legacy['choice'], features=features, cards=_check_tokens(cards))


def card_options(space, chosen):
    """Encode each legal pick and the resulting partial deck, with no board state."""
    chosen = tuple(chosen)
    return [
        _option(row, [
            [*_prefix(space, key), float(key == row['choice']), *([0.] * (80 - 60)), *_v2_exp.card_extra_features(key[0])]
            for key in sorted((*chosen, row['choice']))
        ])
        for row in v2.card_options(space, chosen)
    ]


class _HouseGroups:
    """Record the engine's shuffle cohorts and leave their ordering unchanged."""

    def __init__(self):
        self.groups = []

    def shuffle(self, group):
        self.groups.append(frozenset(group))


def _island_groups(game):
    ordering = _HouseGroups()
    request = adapters.island_request(
        game.request()['state'], turn=game.turn, racing=game.goal, camp=game.camp,
        ticket=game.ticket, bonus_hint=game.bonus_hint, guest_types=game.guest_types,
        cards=game.cards, positions=game.positions, bonds=game.bonds, facilities=game.facilities,
        guest_positions=game.guest_positions, shiny=game.shiny,
        effect=lambda slot: game.effect(slot, island=True), preview_rng=ordering,
    )
    model = training.island_preview_model(request, ISLAND.island_training_preview, for_action=True)
    selected = set(training.island_card_participants(model, len(game.cards)))
    groups = {row['person_id']: row['position'] for row in model['members'] if row['person_id'] in selected}
    # A truncated priority cohort occupies a fixed number of seats, but which
    # cards take them depends on future RNG. Never expose the canonical ordering.
    house = {slot for slot, position in groups.items() if position == 5}
    uncertain = set()
    for cohort in ordering.groups:
        if 0 < len(house & cohort) < len(cohort):
            uncertain.update(cohort)
    counts = Counter(groups.values())
    return {slot: group for slot, group in groups.items() if slot not in uncertain}, counts, uncertain


def _board_rows(game, space, deck):
    if any(key not in space.cards for key in deck):
        raise ValueError('队伍特征目录缺少当前牌组的卡号或等级')

    bonds_visible = not game.pending_events
    positions_visible = bonds_visible and not game.final_shop and not game.turn_in_progress
    if bonds_visible and (len(game.bonds) != len(deck)
                          or any(type(bond) is not int or not 0 <= bond <= 100 for bond in game.bonds)):
        raise ValueError('当前羁绊数据无效')
    if positions_visible and (
        len(game.positions) != len(deck) or len(game.hint_marks) != len(deck)
        or any(type(pos) is not int or not -1 <= pos < 5 for pos in game.positions)
        or any(type(mark) is not bool or (mark and (pos == -1 or card['type'] == 5))
               for mark, pos, card in zip(game.hint_marks, game.positions, game.cards))
    ):
        raise ValueError('当前支援卡站位或提示数据无效')

    positions = game.positions if positions_visible else [None] * len(deck)
    position_counts = Counter(pos for pos in positions if pos is not None and pos >= 0)
    if any(count + game.guest_positions.count(pos) > 5 for pos, count in position_counts.items()):
        raise ValueError('当前训练站位人数超出引擎容量')

    return [
        [
            *_prefix(space, key), 0., float(positions_visible),
            *(float(pos == value) for value in range(-1, 5)),
            game.bonds[slot] / 100 if bonds_visible else 0.,
            float(positions_visible and game.shiny(slot)),
            float(positions_visible and game.hint_marks[slot]),
            position_counts[pos] / MAX_CARDS,
        ]
        for slot, (key, pos) in enumerate(zip(deck, positions, strict=True))
    ]


def _with_action(game, deck, board, action_id):
    # Participation describes the chosen action's eligible group before any
    # failure/refusal or effect roll. Tucker outing has no training group.
    groups, group_counts, uncertain = {}, {}, set()
    if action_id in range(5):
        # Practice.step settles ordinary training using this exact slot filter.
        groups = {slot: pos for slot, pos in enumerate(game.positions) if pos == action_id}
        group_counts = {action_id: len(groups)}
    elif action_id == 8:
        groups, group_counts, uncertain = _island_groups(game)

    rows = []
    for slot, (key, base) in enumerate(zip(deck, board, strict=True)):
        group = groups.get(slot)
        outing = action_id == 9 and key == v2.LOCKED_CARD
        rows.append([
            *base,
            float(action_id is not None and slot not in uncertain), float(group is not None or outing),
            *(float(group == value) for value in range(6)),
            group_counts.get(group, 0) / MAX_CARDS,
            *_v2_exp.card_extra_features(key[0]),
        ])
    return rows


def card_tokens(game, team_space, *, action_id=None):
    """Read current support cards at a legal stop. Pass a turn ID only for a turn.

    The action mask is zero for shops, events, and facilities. During a pending
    event the card panel is hidden. Final shops retain settled bonds, with the
    stale board masked. An ambiguous island seat has no member or group flags.
    """
    deck = jr.require_pool_coach(game)
    if action_id is None:
        kind = ('event' if game.pending_events else 'facility' if game.planning else
                'shop_final' if game.final_shop else 'turn')
        jr._require_pool_stop(game, kind)
    else:
        jr._require_pool_stop(game, 'turn')
        if type(action_id) is not int or action_id not in jr.runner.legal_actions(game):
            raise ValueError('当前回合没有该候选动作')
    space = v2._team_space() if team_space is None else team_space
    board = _board_rows(game, space, deck)
    return _check_tokens(_with_action(game, deck, board, action_id))


def episode_options(game, kind, *, team_space):
    """Preserve existing executable choices and dense features, adding card rows."""
    if kind not in KINDS or kind == 'deck':
        raise ValueError('未知的日本杯局内决策类别')
    deck = jr.require_pool_coach(game)
    space = v2._team_space() if team_space is None else team_space
    board = _board_rows(game, space, deck)
    options = v2.episode_options(game, kind, team_space=space)
    return [
        _option(row, _with_action(game, deck, board, row['id'] if kind == 'turn' else None))
        for row in options
    ]


def _turn_rows(game):
    for action in features.encode(game)['actions']:
        counts, bonds = [0.] * 6, [0.] * 6
        for slot in action['members']:
            card_type = game.cards[slot]['type']
            counts[card_type] += 1 / 3
            bonds[card_type] += game.bonds[slot] / 300
        yield action['id'], action['id'], [*action['features'], *counts, *bonds]


@lru_cache(maxsize=1024)
def _event_token(token):
    """Fixed identity coordinates for an observed skill/condition vocabulary index."""
    digest = blake2b(token.to_bytes(4, 'big'), digest_size=12, person=b'jc-ppo-event').digest()
    return tuple((word - 32768) / 32768 for word in unpack('>6H', digest))


def _event_rows(game, deck):
    # The frozen encoder also asks Practice's skill-budget planner for a
    # projected rating delta for each hint. Its input slots stay zero for PPO.
    # Only override the quote on this detached view, including projected hints.
    view = copy(game)
    view._skill_plan_increment = lambda name: dict(value=None, status='unquoted')
    observation = event_features.encode_event(view)
    for index, dense, _, _, tokens, _ in event_policy._encode_rows(observation, deck):
        # Keep the visible payout vector and the weighted identities in its six
        # token slots. The old event model's fitted embedding is never loaded.
        identity = [0.] * event_policy.EMBED
        for token, mass in sorted(tokens.items()):
            for slot, value in enumerate(_event_token(token)):
                identity[slot] += mass * value
        yield index, index, [*dense[len(event_policy.GLOBAL_FIELDS):], *identity]


def _facility_rows(game):
    facility_planner._check_plan(game)
    totals = facility_planner._card_totals(game)
    moves = [[step] for step in game.facility_choices()]
    if game.plan:
        moves.append([])  # Practice.finish_plan requires an existing prefix.
    for steps in moves:
        queue = game.plan + steps
        half = list(island.build_choices(queue, game.plan_space, full=False))
        values = facility_planner._features(game, steps, half, queue[len(half):], totals)
        ident = f"build:{steps[0]['type']}:{int(steps[0]['branch'])}" if steps else 'finish'
        yield ident, dict(steps=steps, finish=not steps), values


def neural_episode_options(game, kind, *, team_space, allow_single_event=False):
    """Encode one non-shop decision directly from engine observations."""
    deck = jr.require_pool_coach(game)
    if allow_single_event and kind == 'event':
        event = game._event_view() if not (game.done or game.failed or game._race_pending()) else None
        if not event or event['automatic'] or len(event['choices']) != 1:
            raise ValueError('当前不是可执行的单选事件停点')
    else:
        jr._require_pool_stop(game, kind)
    space = v2._team_space() if team_space is None else team_space
    board = _board_rows(game, space, deck)
    context = [*jc_coach._context(game), *space.after(deck)]
    if kind == 'turn':
        rows = _turn_rows(game)
    elif kind == 'event':
        rows = _event_rows(game, deck)
    elif kind == 'facility':
        rows = _facility_rows(game)
    else:
        raise ValueError('Expected a turn, event or facility stop')
    return [
        _option(dict(id=ident, choice=choice, features=[*context, *values]),
                _with_action(game, deck, board, ident if kind == 'turn' else None))
        for ident, choice, values in rows
    ]
