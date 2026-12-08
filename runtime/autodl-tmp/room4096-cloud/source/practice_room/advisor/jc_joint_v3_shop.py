"""Sequential Japan Cup shop decisions for the v3 runner and trainer."""
from hashlib import sha256
import json
from math import isfinite

from engine import INHERITED_FIXED, SKILL_REGISTRY, skill_ancestors, skill_id
from practice_room.japan_cup import jc_training_release, skills as mapping
from practice_room.skills.catalog import purchase_quote

from . import jc_coach, jc_coach_runner as jr, planning_runner
from .jc_decision_cache import cached_skill_shop
from .jc_joint_actions import _SHOP_BINS, _skill_counts


SHOP_KINDS = ('shop_mid', 'shop_final')
_EXIT = dict(shop_mid='wait', shop_final='finish')
_SKILL_CODES = {name: i for i, name in enumerate(sorted(SKILL_REGISTRY.keys() | INHERITED_FIXED), 1)}
_CODE_BITS = len(_SKILL_CODES).bit_length()
_STATUSES = (*mapping.STATUSES, 'catalog_unavailable')
_AXES = (
    ('weather', ('weather',)),
    ('distance', ('distance_type', 'course_distance', 'is_basis_distance')),
    ('style', ('running_style',)),
)
FEATURE_FIELDS = (
    *jc_coach.CONTEXT_FIELDS, 'final_shop', 'sharp', 'quoted_count', 'affordable_count',
    'weather', 'distance_type', 'course_distance', 'running_style',
    *(f'learned_bin_{i}' for i in range(_SHOP_BINS)),
    *(f'offered_bin_{i}' for i in range(_SHOP_BINS)),
    'buy', 'points_after', 'cost', 'base_price', 'hint_level', 'discount',
    'inherited', 'awakening', 'implied_offer', 'has_prerequisite', 'prerequisite_met',
    'ancestor_count', 'learned_ancestor_count', 'direct_unlocks', 'timing_id',
    *(f'skill_bit_{i}' for i in range(_CODE_BITS)),
    *(f'prerequisite_bit_{i}' for i in range(_CODE_BITS)),
    *(f'coverage_{status}' for status in _STATUSES),
    *(f'{axis}_{field}' for axis, _ in _AXES for field in ('referenced', 'excluded')),
)
FEATURE_DIM = len(FEATURE_FIELDS)


def _require_shop(game, kind):
    if kind not in SHOP_KINDS:
        raise ValueError('不是 v3 购物决策')
    jr._require_pool_stop(game, kind)


def _quote(game, rows, name):
    return purchase_quote(rows, name, points=game.skill_pt, done=game.done,
                          pending_events=bool(game.pending_events),
                          turn_in_progress=game.turn_in_progress)


def _revision(game, kind, rows):
    # Quote state is deterministic across forks, including branches with new future seeds.
    state = [kind, game.turn, game.skill_pt, game.skills, sorted(game.inherited_learned),
             '切れ者' in game.conditions, rows]
    return sha256(json.dumps(state, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def _choice(game, action, revision, row=None):
    return dict(action=action, name=None if row is None else row['name'],
                cost=0 if row is None else row['cost'], points_before=game.skill_pt,
                quote_revision=revision)


def _bits(name):
    code = _SKILL_CODES.get(name, 0)
    return [float((code >> i) & 1) for i in range(_CODE_BITS)]


def _course_axis(branches, fields):
    """Project each OR group onto one fixed course axis before testing exclusion."""
    def project(expr):
        groups = []
        for group in (expr or '').split('@'):
            terms = []
            for part in group.split('&'):
                term = part.strip()
                match = mapping.TERM.fullmatch(term)
                if match and match[1] in fields:
                    terms.append(term)
            groups.append('&'.join(terms))
        return '@'.join(groups)

    projected = [(project(pre), project(cond)) for pre, cond in branches]
    axis_excludes = bool(projected) and all(mapping._impossible(pre) or mapping._impossible(cond)
                                           for pre, cond in projected)
    return [float(any(pre.strip('@') or cond.strip('@') for pre, cond in projected)),
            float(axis_excludes)]


def _coverage(name, inherited, catalog):
    """Report the candidate definition's coverage in the fixed local cup."""
    ids = mapping._ids(name)
    identities = mapping._identities()[0]
    if not ids:
        return None, 'unknown_id', []
    if inherited:
        ids = {sid for sid in ids if identities[sid][4] == '普通·继承'}
    else:
        ids = {sid for sid in ids if identities[sid][4] not in ('独特', '普通·继承')}
    if len(ids) != 1:
        return None, 'identity_conflict', []
    sid, = ids
    if catalog is None:
        return sid, 'catalog_unavailable', []
    # Shop purchases never authorize an evolution, which needs its own history.
    if identities[sid][4] == '进化':
        return sid, 'identity_conflict', []
    status, _ = mapping._admission({'id': sid}, catalog)
    return sid, status, mapping._branches(sid, catalog)


def options(game, kind, *, team_space, card_tokens):
    """Enumerate the exit and every currently executable engine quote, sorted by name."""
    _require_shop(game, kind)
    jr.require_pool_coach(game)
    return _encode_options(game, kind, team_space, card_tokens, exit_action=_EXIT[kind])


def purchase_options(game, kind, *, team_space, card_tokens):
    """Encode purchases at an already verified player stop, without a shop exit."""
    game._require_no_race_pending()
    return _encode_options(game, kind, team_space, card_tokens)


def _encode_options(game, kind, team_space, card_tokens, *, exit_action=None):
    catalog = jc_training_release.shop_catalog()
    rows = sorted(cached_skill_shop(game), key=lambda row: row['name'])
    affordable = []
    for row in rows:
        try:
            affordable.append(_quote(game, (row,), row['name']))
        except ValueError:
            continue
    if not affordable and exit_action is None:
        return []
    revision = _revision(game, kind, rows)
    fixed = mapping.FIXED
    shared = [*jc_coach._context(game), kind == 'shop_final', '切れ者' in game.conditions,
              len(rows) / 64, len(affordable) / 64, fixed['weather'] / 4,
              fixed['distance_type'] / 4, fixed['course_distance'] / 4000,
              fixed['running_style'] / 4, *_skill_counts(skill_id(name) for name in game.skills),
              *_skill_counts(row['name'] for row in rows if not row['learned'])]
    cards = card_tokens(game, team_space)

    def option(action, row=None, features=()):
        values = [float(value) for value in (*shared, *features)]
        if len(values) != FEATURE_DIM or FEATURE_DIM > 256 or not all(map(isfinite, values)):
            raise ValueError('v3 购物特征无效')
        return dict(id=action if row is None else f"buy:{row['name']}",
                    choice=_choice(game, action, revision, row), features=values, cards=cards)

    result = []
    if exit_action is not None:
        exit_features = [0., game.skill_pt / 2500, *([0.] * (FEATURE_DIM - len(shared) - 2))]
        result.append(option(exit_action, features=exit_features))
    if not affordable:
        return result
    if catalog is None:
        try:
            catalog = mapping.load_skill_catalog()
        except FileNotFoundError:
            pass  # Legacy callers may run without an installed local catalog.
    owned = {skill_id(name) for name in game.skills}
    for name in tuple(owned):
        owned.update(skill_ancestors(name))
    for row in affordable:
        name, cost, base = row['name'], row['cost'], row['base']
        pre = row['prerequisite']
        ancestors = set(skill_ancestors(name))
        if pre is not None:
            ancestors.add(pre)
            ancestors.update(skill_ancestors(pre))
        inherited = name in INHERITED_FIXED and name in game.inherited_hints
        sid, status, branches = _coverage(name, inherited, catalog)
        features = [
            1., (game.skill_pt - cost) / 2500, cost / 500, base / 500, row['hint'] / 5,
            (base - cost) / base, inherited, row['awakening_assumption'],
            row['implied_by'] is not None, pre is not None, pre is not None and row['prerequisite_met'],
            len(ancestors) / 8, len(ancestors & owned) / 8,
            sum(r['prerequisite'] == name and not r['learned'] for r in rows) / 8,
            (sid or 0) / 1000000, *_bits(name), *_bits(pre),
            *(status == candidate for candidate in _STATUSES),
            *(value for _, fields in _AXES for value in _course_axis(branches, fields)),
        ]
        result.append(option('buy', row, features))
    return result


def apply(ep, stop, choice):
    """Apply an option on this stop. Return True only when the stop is closed."""
    jr._require_current(ep, stop)
    game = ep.game
    kind = stop.kind
    _require_shop(game, kind)
    if kind == 'shop_mid' and stop.turn in ep.handled_mid:
        raise ValueError('中期购物停点已结束')
    if type(choice) is not dict or type(choice.get('cost')) is not int or type(choice.get('points_before')) is not int:
        raise ValueError('购物选择无效')
    action = choice.get('action')
    rows = sorted(game.skill_shop(), key=lambda row: row['name'])
    revision = _revision(game, kind, rows)
    if choice.get('quote_revision') != revision:
        raise ValueError('购物报价已变化，请重新列出选项')

    if action == _EXIT[kind] and choice == _choice(game, action, revision):
        jr.apply_choice(ep, stop, dict(status='wait', steps=[], points_before=game.skill_pt))
        return True
    if action != 'buy' or type(choice.get('name')) is not str:
        raise ValueError('购物选择与停点不符')
    row = _quote(game, rows, choice['name'])
    if choice != _choice(game, action, revision, row):
        raise ValueError('购物选择与引擎报价不符')
    expected_skills = [*game.skills, row['name']]
    with planning_runner._transaction(game):
        game.buy_skill(row['name'])
        if game.skill_pt != choice['points_before'] - row['cost'] or game.skills != expected_skills:
            raise ValueError('成交结果与购物报价不符')
    return False


def teacher_id(game, kind, remaining_plan=None):
    """Map the next frozen legacy step to a current option ID.

    Mid-shop defaults to wait. For the final shop, callers should copy the old
    skill_advice steps once and pass the remaining ordered suffix after each buy.
    Omitting the plan at the final shop reads the legacy teacher for the initial step.
    """
    _require_shop(game, kind)
    if remaining_plan is None:
        if kind == 'shop_mid':
            return _EXIT[kind]
        plan = jr.skill_advice(game)
        if plan['status'] != 'ready':
            raise ValueError('旧老师的终局购物计划不可执行')
        remaining_plan = plan['steps']
    if type(remaining_plan) not in (list, tuple):
        raise ValueError('旧老师的购物计划须为有序步骤')
    if not remaining_plan:
        return _EXIT[kind]
    step = remaining_plan[0]
    if type(step) is not dict or type(step.get('name')) is not str or type(step.get('cost')) is not int:
        raise ValueError('旧老师的购物步骤无效')
    row = _quote(game, game.skill_shop(), step['name'])
    if (step['cost'] != row['cost'] or step.get('points_before', game.skill_pt) != game.skill_pt
            or step.get('points_after', game.skill_pt - row['cost']) != game.skill_pt - row['cost']):
        raise ValueError('旧老师的购物步骤与当前报价不符')
    return f"buy:{row['name']}"
