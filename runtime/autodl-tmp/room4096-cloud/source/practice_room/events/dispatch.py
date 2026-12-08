"""Fixed-content event bridge for the offline coordinator's action boundaries."""
from dataclasses import asdict
import json
from types import SimpleNamespace
from uuid import uuid4

from . import (
    CardInstance, EFFECT_BINDING_ID, EFFECT_CONDITION_LIMITS, EFFECT_MAX_TURN,
    EffectCandidate, TriggerFacts, TriggerProbability, match_effect_trigger, materialize_effect_event,
    select_effect_events,
)


_KIND = 'content_effect_v1'
_ATTEMPT_KIND = 'content_effect_attempt_v1'
_PREFIX = EFFECT_BINDING_ID + ':'


def pin_effect_events(bundle, variant_id, instances):
    """Return only authored events referenced by the active variant/deck."""
    def refs(owner):
        return [key for key in owner['event_ids'] if bundle.events[key]['binding_id'] == EFFECT_BINDING_ID]

    characters = {variant_id: {'event_ids': refs(bundle.characters[variant_id])}}
    cards = {row['card_id']: {'event_ids': refs(bundle.cards[row['card_id']])} for row in instances}
    selected = {key: bundle.events[key] for owner in (*characters.values(), *cards.values())
                for key in owner['event_ids']}
    if not selected:
        return None
    sources = {}
    skills = {}
    for row in selected.values():
        rate = row['trigger'].get('probability')
        for key in (*row['source_ids'], *(rate['source_ids'] if rate else ())):
            sources[key] = {'reference': bundle.sources[key]['reference']}
        for choice in row['choices']:
            hint = choice['effect'].get('hint')
            if hint is not None:
                key = hint['skill_id']
                skills[key] = {'legacy_name': bundle.skills[key]['legacy_name']}
    return dict(characters=characters, cards=cards, events=selected, sources=sources, skills=skills)


def new_history():
    return dict(schema=1, episode_id=uuid4().hex, pre_action=0, post_action=0, attempts={})


def _is_key(value):
    return type(value) is str and value.startswith(_PREFIX)


def is_effect_item(item):
    return type(item) is dict and (
        item.get('kind') == _KIND or _is_key(item.get('random_event_id'))
        or any(key in item for key in ('event_content_version', 'event_choice_ids', 'event_trigger'))
        or str(item.get('title', '')).startswith('【资料事件】')
    )


def _candidate_from(record):
    data = record['candidate'].copy()
    probability = data['probability']
    if probability is not None:
        data['probability'] = TriggerProbability(probability['value'], tuple(probability['source_ids']),
                                                 probability['practice_assumption'])
    data['condition_values'] = tuple(tuple(pair) for pair in data['condition_values'])
    return EffectCandidate(**data)


def _same_data(actual, expected):
    """Compare receipt payloads strictly (True is not 1, lists are not tuples)."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (actual.keys() == expected.keys()
                and all(_same_data(actual[key], value) for key, value in expected.items()))
    if type(expected) is list:
        return (len(actual) == len(expected)
                and all(_same_data(x, y) for x, y in zip(actual, expected)))
    return actual == expected


def _receipts(outcomes):
    attempts, settlements = {}, {}
    for position, receipt in enumerate(outcomes):
        if type(receipt) is not dict:
            raise ValueError('malformed event outcome')
        kind = receipt.get('kind')
        if kind == _ATTEMPT_KIND:
            key, target = receipt.get('attempt_key'), attempts
        elif kind == _KIND:
            key, target = receipt.get('random_event_id'), settlements
        elif any(_is_key(receipt.get(field)) for field in ('attempt_key', 'occurrence_key', 'random_event_id')):
            raise ValueError('authored receipt has an invalid kind')
        else:
            continue
        if not _is_key(key) or key in target:
            raise ValueError('malformed or duplicate authored receipt')
        target[key] = (position, receipt)
    return attempts, settlements


def _was_queued(candidate, draw):
    rate = 1 if candidate.probability is None else candidate.probability.value
    if type(rate) not in (int, float) or not 0 <= rate <= 1:
        raise ValueError('invalid content event probability')
    if rate in (0, 1):
        if draw is not None:
            raise ValueError('deterministic content event must not carry a draw')
        return rate == 1
    if type(draw) not in (int, float) or not 0 <= draw < 1:
        raise ValueError('invalid content event RNG draw')
    return draw < rate


def _attempt_receipt(candidate, draw, queued, order, event):
    return dict(kind=_ATTEMPT_KIND, status='queued' if queued else 'missed', selected=queued,
                event_id=candidate.event_id, occurrence_key=candidate.occurrence_key,
                attempt_key=candidate.attempt_key, draw=draw, order=order,
                source_ids=list(event['source_ids']), candidate=_candidate_data(candidate))


def _matches_trigger(candidate, row, data):
    trigger = row['trigger']
    rate = trigger.get('probability')
    probability = None if rate is None else dict(rate, source_ids=list(rate['source_ids']))
    if not _same_data(data['probability'], probability):
        return False
    values = dict(candidate.condition_values)
    if (tuple(name for name, _ in candidate.condition_values) != tuple(trigger.get('conditions', ()))
            or values.get('turn', candidate.turn) != candidate.turn):
        return False
    facts = TriggerFacts(hp=values.get('hp'), mood=values.get('mood'), skill_pt=values.get('skill_pt'),
                         card_bonds={candidate.instance_id: values['owner_bond']}
                         if 'owner_bond' in values else {})
    return match_effect_trigger(trigger, turn=candidate.turn, phase=candidate.phase,
                                facts=facts, instance_id=candidate.instance_id) is True


def _matches_settlement(receipt, item):
    index = item['event_choice_ids'].index(receipt['choice_id'])
    choice = item['choices'][index]
    applied, selected_by = receipt['applied_effect'], receipt['selected_by']
    requested = choice['effect']
    if (type(selected_by) is not str or not selected_by or type(applied) is not dict
            or applied.keys() != requested.keys()):
        return False
    # Clipped deltas depend on the state at settlement. Check the shape here;
    # the fixed definition can corroborate the requested effect, not those deltas.
    for key, value in applied.items():
        if key == 'hint':
            if (type(value) is not list or len(value) != 2 or type(value[0]) is not str
                    or not value[0] or type(value[1]) is not int):
                return False
        elif key == 'stats':
            if type(value) is not list or len(value) != 5 or any(type(n) is not int for n in value):
                return False
        elif type(value) is not int or (key == 'pt' and value != requested[key]):
            return False
    expected = dict(event=item['title'], kind=_KIND, status='settled',
                    event_id=item['event_id'], event_content_version=item['event_content_version'],
                    event_owner_kind=item['event_owner_kind'], event_owner_id=item['event_owner_id'],
                    event_instance_id=item['event_instance_id'], card_slot=item.get('card_index'),
                    random_event_id=item['random_event_id'], choice_id=item['event_choice_ids'][index],
                    choice=choice['label'], selected_by=selected_by, source=item['source'],
                    source_ids=item['source_ids'], event_trigger=item['event_trigger'],
                    requested_effect=requested, applied_effect=applied)
    return _same_data(receipt, expected)


def _history(game, bundle):
    """Cross-check indexes and receipts; a missing side is unknown history.

    This is local consistency, not protection against coordinated rewrites of
    the indexes, pending queue, and receipts.
    """
    history = getattr(game, '_effect_event_history', None)
    if (type(history) is not dict or type(history.get('schema')) is not int or history['schema'] != 1
            or type(history.get('episode_id')) is not str or not history['episode_id']
            or any(type(history.get(phase)) is not int for phase in ('pre_action', 'post_action'))
            or not 0 <= history['post_action'] <= history['pre_action'] <= EFFECT_MAX_TURN
            or history['pre_action'] - history['post_action'] not in (0, 1)
            or type(history.get('attempts')) is not dict
            or type(getattr(game, 'seen_random_events', None)) is not set
            or type(getattr(game, 'pending_events', None)) is not list
            or any(type(item) is not dict for item in game.pending_events)
            or type(getattr(game, 'event_outcomes', None)) is not list):
        return None

    queued, settled, occupied = [], [], set()
    try:
        attempts, settlements = _receipts(game.event_outcomes)
        attempt_index = history['attempts']
        # Canonical JSON sorts the index keys. The receipt list supplies order.
        if attempts.keys() != attempt_index.keys():
            return None
        context = _context(game, history, 'pre_action') if attempts else None
        active_cards = {row.instance_id: row.card_id for row in context['card_instances']} if context else {}
        previous_point, order = (0, False), 0
        current_point = (history['pre_action'], history['post_action'] == history['pre_action'])
        first_settlement_at_point, last_settlement = None, -1
        for key, (position, receipt) in attempts.items():
            record = attempt_index[key]
            candidate = _candidate_from(record)
            status = record['status']
            occurrence = candidate.occurrence_key
            if (type(record) is not dict or record.keys() != {'candidate', 'draw', 'status'}
                    or key != candidate.attempt_key or candidate.episode_id != history['episode_id']
                    or candidate.content_version != bundle.content_version
                    or candidate.phase not in ('pre_action', 'post_action')
                    or type(candidate.turn) is not int
                    or not 1 <= candidate.turn <= history[candidate.phase]
                    or status not in ('queued', 'missed', 'settled') or occurrence in occupied):
                return None
            row = bundle.events[candidate.event_id]
            if (row['binding_id'] != EFFECT_BINDING_ID
                    or (row['owner_kind'], row['owner_id']) != (candidate.owner_kind, candidate.owner_id)):
                return None
            if candidate.owner_kind == 'character':
                if candidate.owner_id != context['variant_id'] or candidate.instance_id is not None:
                    return None
            elif active_cards.get(candidate.instance_id) != candidate.owner_id:
                return None
            if (not _same_data(record['candidate'], _candidate_data(candidate))
                    or not _matches_trigger(candidate, row, record['candidate'])):
                return None

            point = (candidate.turn, candidate.phase == 'post_action')
            if point < previous_point:
                return None
            if point == previous_point:
                if first_settlement_at_point is not None and position >= first_settlement_at_point:
                    return None
                order += 1
            else:
                if queued or position <= last_settlement:
                    return None
                order, first_settlement_at_point = 0, None
            previous_point = point
            draw = record['draw']
            was_queued = _was_queued(candidate, draw)
            if (was_queued != (status != 'missed')
                    or not _same_data(receipt, _attempt_receipt(candidate, draw, was_queued, order, row))):
                return None
            if not was_queued:
                continue  # another attempt is allowed at a later eligible point
            occupied.add(occurrence)
            if status == 'queued':
                if point != current_point:
                    return None
                queued.append(occurrence)
            else:
                settlement_position, settlement = settlements[occurrence]
                if settlement_position <= max(position, last_settlement):
                    return None
                if first_settlement_at_point is None:
                    first_settlement_at_point = settlement_position
                last_settlement = settlement_position
                item = materialize_effect_event(
                    bundle, candidate, **dict(context, turn=candidate.turn, phase=candidate.phase), draw=draw)
                if not _matches_settlement(settlement, item):
                    return None
                settled.append(occurrence)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return None
    if (list(settlements) != settled
            or [item.get('random_event_id') for item in game.pending_events if is_effect_item(item)] != queued
            or {key for key in game.seen_random_events if _is_key(key)} != set(settled)):
        return None
    return history


def _selection(game):
    config = game._config()
    if config is None or 'effect_events' not in config.values:
        return None
    return SimpleNamespace(content_version=config.identity['content_version'],
                           **config.values['effect_events'])


def _context(game, history, phase):
    config = game._config()
    rows = game.card_instances  # validates the current strict card slot records
    return dict(variant_id=config.identity['variant_id'],
                card_instances=tuple(CardInstance(row['instance_id'], row['card_id']) for row in rows),
                turn=game.turn, phase=phase, episode_id=history['episode_id'])


def _fact(value, name):
    lower, upper = EFFECT_CONDITION_LIMITS[name]
    return value if type(value) is int and value >= lower and (upper is None or value <= upper) else None


def _facts(game, instances):
    bonds = {}
    if instances and game._binding_valid():
        bonds = {row.instance_id: _fact(bond, 'owner_bond') for row, bond in zip(instances, game.bonds)}
    return TriggerFacts(**{name: _fact(getattr(game, name, None), name)
                          for name in ('hp', 'mood', 'skill_pt')}, card_bonds=bonds)


def _candidate_data(candidate):
    data = asdict(candidate)
    data['condition_values'] = [list(pair) for pair in candidate.condition_values]
    if candidate.probability is not None:
        data['probability']['source_ids'] = list(candidate.probability.source_ids)
    return data


def queue_phase(game, phase):
    """Stage decisions at an actual boundary, once per turn, in owner/ref order."""
    bundle = _selection(game)
    if bundle is None or game.done or game.final_shop:
        return
    history = _history(game, bundle)
    turn = game.turn
    if (history is None or type(turn) is not int or not 1 <= turn <= EFFECT_MAX_TURN
            or history[phase] != turn - 1
            or history['post_action' if phase == 'pre_action' else 'pre_action'] !=
            (turn - 1 if phase == 'pre_action' else turn)
            or game.turn_in_progress is not (phase == 'post_action')):
        return  # missing/stale points are never reconstructed or redrawn
    context = _context(game, history, phase)
    blocked = set(game.seen_random_events) | history['attempts'].keys()
    blocked.update(item['random_event_id'] for item in game.pending_events
                   if type(item.get('random_event_id')) in (int, str))
    candidates = select_effect_events(
        bundle, **context, blocked_occurrence_keys=blocked,
        facts=_facts(game, context['card_instances']),
    )
    rng_before = game.rng.getstate()
    updates, entries, evidence = {}, [], []
    try:
        for order, candidate in enumerate(candidates):
            if candidate.occurrence_key in blocked or candidate.attempt_key in blocked:
                continue
            rate = 1 if candidate.probability is None else candidate.probability.value
            draw = game.rng.random() if 0 < rate < 1 else None
            queued = _was_queued(candidate, draw)
            data = _candidate_data(candidate)
            status = 'queued' if queued else 'missed'
            updates[candidate.attempt_key] = dict(candidate=data, draw=draw, status=status)
            blocked.add(candidate.attempt_key)
            if queued:
                entries.append(materialize_effect_event(bundle, candidate, **context, draw=draw))
                blocked.add(candidate.occurrence_key)
            event = bundle.events[candidate.event_id]
            evidence.append(_attempt_receipt(candidate, draw, queued, order, event))
    except BaseException:
        game.rng.setstate(rng_before)
        raise
    # The outer step/choice transaction also covers subsequent turn work.
    history['attempts'].update(updates)
    history[phase] = turn
    game.pending_events.extend(entries)
    game.event_outcomes.extend(evidence)


def verified_head(game):
    """Recreate the immutable selection; never apply effects from queue bytes."""
    if not game.pending_events:
        return None
    item = game.pending_events[0]
    bundle = _selection(game)
    if bundle is None:
        if is_effect_item(item):
            raise ValueError('资料事件缺少固定内容，保持待处理。')
        return None
    history = _history(game, bundle)
    if history is None:
        raise ValueError('资料事件历史未知或队列不一致，保持待处理。')
    if not is_effect_item(item):
        return None
    try:
        attempt = history['attempts'][item['event_trigger']['attempt_key']]
        candidate = _candidate_from(attempt)
        phase = candidate.phase
        if attempt['status'] != 'queued' or game.turn_in_progress is not (phase == 'post_action'):
            raise ValueError('资料事件不在已提交的待处理阶段。')
        context = _context(game, history, phase)
        expected = materialize_effect_event(bundle, candidate, **context, draw=attempt['draw'])
        if json.dumps(item, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False):
            raise ValueError('资料事件队列与固定效果、选项或当前实例不一致。')
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError('资料事件无法复核，保持待处理。') from exc
    return expected


def mark_settled(game, item):
    attempt = game._effect_event_history['attempts'][item['event_trigger']['attempt_key']]
    attempt['status'] = 'settled'
    game.seen_random_events.add(item['random_event_id'])
