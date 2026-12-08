"""Player skill actions layered onto the current offline room stop.

The selection wire is JSON-native. Purchases carry the canonical shop name
and quote; evolutions carry ``target_id`` and the engine's ``revision``.
Web review can pass the selected choice through unchanged. The manual
mutation fields are ``name`` for buy-skill and ``target_id`` plus
``evolution_revision=choice['revision']`` for evolve. The room still owns
its game/state revision and operation receipt.
"""

from hashlib import sha256

from . import jc_coach_runner as runner, jc_joint_v3_shop as shop, planning_runner
from .jc_joint_v3_state import card_tokens


_BUY_STOPS = frozenset(('turn', 'facility', 'shop_mid', 'shop_final'))


def _require_current(ep, stop):
    runner._require_current(ep, stop)
    if not ep.pool:
        runner.require_pool_coach(ep.game)
        runner._require_pool_stop(ep.game, stop.kind)


def _stop_quote(stop, revision):
    return sha256(f'{stop.serial}:{revision}'.encode('ascii')).hexdigest()


def _evolution_rows(game, finish):
    view = game.evolution_view()
    for row in view['candidates']:
        if row['selectable'] is not True:
            continue
        target = row['target_id']
        option = dict(
            id=f'evolve:{target}',
            choice=dict(room_action='evolve_skill', target_id=target, revision=view['revision']),
            features=[*finish['features'], 1., *(float((int(target) >> i) & 1) for i in range(32))],
            cards=finish['cards'],
        )
        if 'decision_features' in finish:
            from .jc_decision_features import _identity

            option['decision_features'] = [*_identity(target), *finish['decision_features'][4:]]
        yield option


def expand(ep, stop, space, base_rows, *, complete_shop=False):
    """Keep the base actions and append current player skill choices without settling the stop.

    Call on the current stop after building the base policy rows. Existing
    final/mid shop purchases retain their IDs and encodings and get a room
    action tag. Exit choices keep their original wire and lifecycle.
    """
    _require_current(ep, stop)
    result = list(base_rows)
    kind, game = stop.kind, ep.game
    if kind not in _BUY_STOPS:
        return result

    is_shop = kind in shop.SHOP_KINDS
    encode = shop.options if is_shop else shop.purchase_options
    # The room caller already generated the complete final-shop catalogue and
    # attached decision features at this very stop.
    encoded = base_rows if complete_shop and is_shop else encode(game, kind, team_space=space, card_tokens=card_tokens)
    indices = {row['id']: i for i, row in enumerate(result)}
    if (is_shop and any('decision_features' in row for row in result)
            and any(row['id'] not in indices for row in encoded)):
        from .jc_decision_features import with_decision_features

        encoded = with_decision_features(game, kind, encoded)
    for row in encoded:
        choice = row['choice']
        index = indices.get(row['id'])
        if choice['action'] == 'buy':
            if index is not None:
                row = dict(row, **result[index])
            room_quote = _stop_quote(stop, choice['quote_revision'])
            row = dict(row, choice=dict(choice, room_action='buy_skill', quote_revision=room_quote))
        elif index is not None:
            continue
        if index is None:
            indices[row['id']] = len(result)
            result.append(row)
        else:
            result[index] = row

    if kind == 'shop_final':
        result.extend(_evolution_rows(game, result[indices['finish']]))
    return result


def apply(ep, choice):
    """Commit one choice and retire its Stop. The caller obtains the next Stop."""
    stop = ep.pending
    _require_current(ep, stop)
    if type(choice) is not dict:
        raise ValueError('技能选择无效')
    kind, game = stop.kind, ep.game
    action = choice.get('room_action')
    before = game.skill_pt
    if action == 'buy_skill' and kind in _BUY_STOPS:
        if (type(choice.get('name')) is not str or type(choice.get('cost')) is not int
                or type(choice.get('points_before')) is not int):
            raise ValueError('技能购买选择无效')
        rows = sorted(game.skill_shop(), key=lambda row: row['name'])
        revision = shop._revision(game, kind, rows)
        room_quote = _stop_quote(stop, revision)
        if choice.get('quote_revision') != room_quote:
            raise ValueError('购物报价已变化，请重新列出选项')
        quote = shop._quote(game, rows, choice['name'])
        if choice != dict(shop._choice(game, 'buy', room_quote, quote), room_action=action):
            raise ValueError('购物选择与引擎报价不符')
        expected_skills = [*game.skills, quote['name']]
        with planning_runner._transaction(game):
            game.buy_skill(quote['name'])
            if game.skill_pt != before - quote['cost'] or game.skills != expected_skills:
                raise ValueError('成交结果与购物报价不符')
        receipt = dict(purchased=[quote['name']])
    elif action == 'evolve_skill' and kind == 'shop_final':
        if choice.keys() != {'room_action', 'target_id', 'revision'}:
            raise ValueError('技能进化选择无效')
        receipt = game.evolve_skill(choice['target_id'], choice['revision'])
        receipt['purchased'] = []
    else:
        raise ValueError('技能选择与当前停点不符')

    ep.serial += 1
    ep.pending = None
    return dict(receipt, room_action=action, left=True,
                points_before=before, points_after=game.skill_pt)
