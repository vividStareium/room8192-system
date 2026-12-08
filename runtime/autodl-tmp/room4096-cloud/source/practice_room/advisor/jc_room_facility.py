"""Construction quotes for the neural single choice and legacy manual drafts."""

from hashlib import sha256
from json import dumps
from threading import Lock

from data import FACILITIES
from practice_room.island import build_choices, facility_choices

from . import jc_coach_runner as coach, jc_joint_v3_state as state, planning_runner


ROOM_ACTIONS = ('plan_add', 'plan_replace', 'plan_move', 'plan_remove', 'plan_finish')
ONE_SHOT_SCHEMA = 'jc-room-facility-one-shot/v1'
ONE_SHOT_ACTIONS = ('plan_select', 'plan_finish')
_APPLY_LOCK = Lock()
_CHOICE_FIELDS = ('type', 'branch', 'level', 'cost')


def _key(row):
    return tuple(row[field] for field in _CHOICE_FIELDS)


def _read(ep, stop, incoming):
    if not isinstance(stop, coach.Stop) or stop.kind != 'facility':
        raise ValueError('当前不是设施草稿停点')
    coach._require_current(ep, stop)
    game = ep.game
    deck = coach.require_pool_coach(game)
    if not ep.pool:
        coach._require_pool_stop(game, 'facility')
    if incoming is None:
        incoming = ()
    # The browser sends lists. Existing in-memory callers also use tuples.
    if type(incoming) not in (list, tuple) or len(incoming) > 6:
        raise ValueError('设施草稿必须是有序列表')

    visible = {(row['type'], row['branch']): row for row in game.facility_choices()}
    draft, used_types = [], set()
    for item in incoming:
        if (type(item) is not dict or type(item.get('type')) is not int
                or type(item.get('branch')) is not bool):
            raise ValueError('设施草稿项目须包含整数 type 和布尔 branch')
        typ, branch = item['type'], item['branch']
        row = visible.get((typ, branch))
        if row is None or typ in used_types:
            raise ValueError('设施草稿包含不可选或重复的项目')
        draft.append(row)
        used_types.add(typ)

    remaining = game.plan_space - game.plan_used
    if sum(row['cost'] for row in draft) > remaining:
        raise ValueError('设施草稿超过可用格数')
    binding = (
        game.seed, game.turn, game.plan_phase, stop.serial, ep.serial, deck,
        game.plan_space, game.plan_used, tuple(game.facilities), tuple(game.branches),
        tuple(map(_key, game.plan)), tuple(map(_key, visible.values())),
        tuple(map(_key, draft)),
    )
    ticket = sha256(dumps(binding, separators=(',', ':')).encode()).hexdigest()
    return visible, tuple(draft), remaining, ticket


def _actions(visible, draft, remaining):
    positions = {row['type']: index for index, row in enumerate(draft)}
    cost = sum(row['cost'] for row in draft)
    for (typ, branch), row in visible.items():
        index = positions.get(typ)
        before = draft[index] if index is not None else None
        if before is not None and before['branch'] is branch:
            continue
        if cost + row['cost'] - (before['cost'] if before else 0) > remaining:
            continue
        action = 'plan_add' if before is None else 'plan_replace'
        index = len(draft) if before is None else index
        after = (*draft[:index], row, *draft[index + 1:])
        yield dict(room_action=action, type=typ, branch=branch, index=index), after, index, row

    for index, row in enumerate(draft):
        for delta in (-1, 1):
            target = index + delta
            if 0 <= target < len(draft):
                after = list(draft)
                after[index], after[target] = after[target], after[index]
                yield dict(room_action='plan_move', index=index, delta=delta), tuple(after), target, row
        yield dict(room_action='plan_remove', index=index), draft[:index] + draft[index + 1:], None, row


def _id(action):
    name = action['room_action']
    if name in ('plan_add', 'plan_replace', 'plan_select'):
        return f"{name}:{action['type']}:{int(action['branch'])}"
    if name == 'plan_move':
        return f"{name}:{action['index']}:{action['delta']}"
    if name == 'plan_remove':
        return f"{name}:{action['index']}"
    return name


def _queue_features(game, draft):
    queue = [*game.plan, *draft]
    early = {row['type'] for row in build_choices(queue, game.plan_space, full=False)}
    items = {row['type']: (i, row) for i, row in enumerate(queue, 1)}
    values = [len(queue) / 6, sum(row['cost'] for row in queue) / max(game.plan_space, 1)]
    for typ in range(6):
        if typ in items:
            index, row = items[typ]
            values.extend((index / 6, row['level'] / 5, row['cost'] / 3, row['branch'], typ in early))
        else:
            values.extend((0, 0, 0, 0, 0))
    return values


FEATURE_DIM = len(ROOM_ACTIONS) + 9 + 2 * (2 + 6 * 5)


def options(ep, stop, space):
    """Return JSON-compatible candidates, bound to the observed stop and draft.

    Set ep.room_draft from the browser's ordered [{type, branch}, ...] payload.
    Full facility_choices rows are accepted as well; the engine supplies all quotes.
    """
    visible, draft, remaining, ticket = _read(ep, stop, getattr(ep, 'room_draft', None))
    return _options(ep.game, space, draft, remaining, ticket,
                    _candidates(ep.game, visible, draft, remaining))


def _options(game, space, draft, remaining, ticket, candidates):
    cards = state.card_tokens(game, space)
    before = _queue_features(game, draft)
    result = []
    for action, after, target, row in candidates:
        # Keep the existing append feature coordinate for a selecting commit.
        name = 'plan_add' if action['room_action'] == 'plan_select' else action['room_action']
        index = 0 if action['room_action'] == 'plan_select' else action.get('index', -1)
        cost = sum(item['cost'] for item in after)
        fields = [
            *(name == candidate for candidate in ROOM_ACTIONS),
            remaining / max(game.plan_space, 1),
            (remaining - cost) / max(game.plan_space, 1),
            (index + 1) / 6,
            0 if target is None else (target + 1) / 6,
            action.get('delta', 0),
            0 if row is None else (row['type'] + 1) / 6,
            0 if row is None else row['level'] / 5,
            0 if row is None else row['cost'] / 3,
            0 if row is None else row['branch'],
            *before, *_queue_features(game, after),
        ]
        result.append(dict(id=_id(action), choice={**action, 'ticket': ticket},
                           features=list(map(float, fields)), cards=cards))
    return result


def _candidates(game, visible, draft, remaining):
    yield from _actions(visible, draft, remaining)
    if game.plan or draft:
        yield dict(room_action='plan_finish'), draft, None, None


def _read_one_shot(ep, stop):
    incoming = getattr(ep, 'room_draft', None)
    if incoming is not None and (type(incoming) not in (list, tuple) or incoming):
        raise ValueError('设施单次选择不接受编辑草稿，请清空草稿后重新读取')

    game = ep.game
    # Re-quote the existing engine queue from its empty prefix with native rules.
    used, selected = 0, set()
    for item in game.plan:
        quotes = facility_choices(game.facilities, game.branches, selected, used,
                                  game.plan_space, FACILITIES)
        if (type(item) is not dict or type(item.get('type')) is not int
                or type(item.get('branch')) is not bool or type(item.get('level')) is not int
                or type(item.get('cost')) is not int or item not in quotes):
            raise ValueError('现有设施队列不合法')
        used += item['cost']
        selected.add(item['type'])
    if game.plan_used != used or game.selected != selected or used > game.plan_space:
        raise ValueError('现有设施队列与引擎建设格数或已选设施不一致')

    visible, _, remaining, legacy_ticket = _read(ep, stop, ())
    ticket = sha256(f'{ONE_SHOT_SCHEMA}:{stop._ticket}:{legacy_ticket}'.encode()).hexdigest()
    if not (visible or game.plan):
        raise ValueError('设施阶段没有可负担的合法设施，也没有可提交的现有队列')
    return visible, remaining, ticket


def _one_shot_candidates(game, visible):
    if game.plan:
        yield dict(room_action='plan_finish'), (), None, None
        return
    for (typ, branch), row in visible.items():
        yield dict(room_action='plan_select', type=typ, branch=branch), (row,), 0, row


def one_shot_options(ep, stop, space):
    """Quote each native legal choice with its atomic commit to the current phase."""
    visible, remaining, ticket = _read_one_shot(ep, stop)
    return _options(ep.game, space, (), remaining, ticket, _one_shot_candidates(ep.game, visible))


def _commit(game, draft):
    # The engine appends in place. Stage its containers so a failed commit
    # cannot leak a partial append through an existing reference to the plan.
    plan, selected, log = game.plan, game.selected, game.log
    game.plan, game.selected, game.log = plan.copy(), selected.copy(), log.copy()
    try:
        planning_runner._apply_plan(game, draft)
        plan[:], log[:] = game.plan, game.log
        selected.update(game.selected)
    finally:
        game.plan, game.selected, game.log = plan, selected, log


def _match(choice, ticket, candidates):
    if type(choice) is not dict or choice.get('ticket') != ticket:
        raise ValueError('设施票据已失效')
    action = {key: value for key, value in choice.items() if key != 'ticket'}
    for candidate, after, _, _ in candidates:
        if (action == candidate
                and all(type(action[key]) is type(value) for key, value in candidate.items())):
            return action, after
    raise ValueError('设施动作与当前候选不符')


def apply_one_shot(ep, stop, choice):
    """Revalidate the quote and retire the stop only after native commit succeeds."""
    with _APPLY_LOCK:
        visible, _, ticket = _read_one_shot(ep, stop)
        game = ep.game
        action, after = _match(choice, ticket, _one_shot_candidates(game, visible))
        stage = dict(schema=ONE_SHOT_SCHEMA, turn=stop.turn, phase=game.plan_phase,
                     sampled_decisions=1, queued_before=len(game.plan),
                     added=[row.copy() for row in after])
        _commit(game, after)
        ep.serial = stop.serial + 1
        ep.pending = None
        return dict(action, committed=True, facility_stage=stage)


def apply(ep, choice):
    """Execute a quoted edit or commit and return its executed action and draft."""
    with _APPLY_LOCK:
        visible, draft, remaining, ticket = _read(ep, ep.pending, getattr(ep, 'room_draft', None))
        action, after = _match(choice, ticket, _candidates(ep.game, visible, draft, remaining))

        committed = action['room_action'] == 'plan_finish'
        executed = {**action, 'committed': committed, 'draft': [row.copy() for row in after]}
        if committed:
            _commit(ep.game, after)
            ep.pending = None
        next_draft = [] if committed else [row.copy() for row in after]
        if type(getattr(ep, 'room_draft', None)) is list:
            ep.room_draft[:] = next_draft
        else:
            ep.room_draft = next_draft
        # Advance on edits too, so move-away/move-back does not revive an old ticket.
        ep.serial += 1
        return executed
