"""Queue bridge for legacy support events in verified explicit practice decks."""

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict
import json

import events
import extra_events
from . import CardInstance, legacy_cards


PRE_ACTION_NOTE = (' 行动前发生为日服社区参考；40%和池内等权为练习假设，'
                   '固定事件及合宿例外不完整，无人岛台服适用未知。')
_KEY_PREFIX = 'legacy-card.v1:'
_REFERENCE = 'legacy_card_candidate'
_TUCKER_PREFIX = 'tucker.v1:'
_SETTLEMENT_KIND = 'legacy_card_settlement_v1'
_EFFECT_BEHAVIOR = 'legacy-card-base-effects/v1'
_rollout_explanations = ContextVar('room256_rollout_explanations', default=None)


def _standard_template_identity():
    templates = [events.card_event(index, stage) for index, chain in enumerate(events.CARD_CHAINS)
                 for stage in range(len(chain[2]))] + extra_events.CARD_NORMAL
    return (frozenset(item['title'] for item in templates),
            frozenset(item['source'] for item in templates))


_STANDARD_TITLES, _STANDARD_SOURCES = _standard_template_identity()


def _unissued_standard_item(item):
    # Deny even a stripped copy whose category would evade classification.
    # These signatures identify old templates for rejection only; owner and
    # slot are never inferred from a title or source.
    title, source = item.get('title'), item.get('source')
    if (item.get('card_index') is not None
            or type(title) is str and title in _STANDARD_TITLES
            or type(source) is str and source in _STANDARD_SOURCES
            or item.get('category') == '支援卡普通事件' and item.get('random_event_id') != 28):
        return True
    choices = item.get('choices')
    if type(choices) not in (list, tuple):
        return True
    for choice in choices:
        if type(choice) is not dict or type(choice.get('outcomes', ())) not in (list, tuple):
            return True
        for row in (choice, *choice.get('outcomes', ())):
            if type(row) is not dict or isinstance(row.get('effect'), dict) and 'card_bond' in row['effect']:
                return True
    return False


def new_history():
    return dict(version=1, pending=[], settled=[])


def uses_instances(game):
    config = game._config()
    return config is not None and not config.legacy_injections


def _is_key(value):
    return type(value) is str and value.startswith(_KEY_PREFIX)


def is_item(item):
    return type(item) is dict and (_REFERENCE in item or _is_key(item.get('random_event_id')))


def is_pack_item(item):
    return item.get(_REFERENCE, {}).get('kind') in ('pack_chain', 'pack_random')


def _explanation_wire(config, key, *, old_new_year=False):
    cache = _rollout_explanations.get()
    if cache is None:
        return _comparison_wire(_explanation_for_key(config, key, old_new_year=old_new_year))
    # Keep the immutable config alive for the scope so its ID cannot be recycled.
    entry = cache.get(id(config))
    if entry is None:
        entry = (config, {})
        cache[id(config)] = entry
    receipts = entry[1]
    index = (key, old_new_year)
    if index not in receipts:
        receipts[index] = _comparison_wire(_explanation_for_key(config, key, old_new_year=old_new_year))
    return receipts[index]


def _settlement_keys(game, prefix):
    """Read independent settlement evidence in commit order; never repair indexes."""
    outcomes = getattr(game, 'event_outcomes', None)
    turn = getattr(game, 'turn', None)
    if type(outcomes) is not list or type(turn) is not int:
        return None
    keys = []
    config = None
    for row in outcomes:
        if type(row) is not dict:
            return None
        key = row.get('occurrence_key')
        marked = row.get('kind') == _SETTLEMENT_KIND
        if marked and (type(key) is not str or not key.startswith((_KEY_PREFIX, _TUCKER_PREFIX))):
            return None
        if type(key) is str and key.startswith(prefix):
            if (not marked or set(row) not in ({'kind', 'status', 'occurrence_key', 'turn'},
                                             {'kind', 'status', 'occurrence_key', 'turn', 'effect_explanation'},
                                             {'kind', 'status', 'occurrence_key', 'turn', 'support_result'})
                    or row['status'] != 'settled' or type(row['turn']) is not int
                    or not 1 <= row['turn'] <= min(turn, 78)):
                return None
            if (key.startswith(_TUCKER_PREFIX) and ':new_year:' in key
                    and (not key.endswith(':new_year:25') or row['turn'] != 25)):
                return None
            pack_key = key.split(':')[-2] in ('pack_chain', 'pack_random')
            if pack_key != ('support_result' in row):
                return None
            if pack_key and not _valid_pack_result(game, key, row['support_result']):
                return None
            if 'effect_explanation' in row:
                try:
                    if config is None:
                        if not _effect_behavior_enabled(game):
                            return None
                        config = game._config()
                    expected = _explanation_wire(config, key)
                    actual = _comparison_wire(row['effect_explanation'])
                    old_new_year = (key == 'tucker.v1:deck-tucker-bryne-instinct:new_year:25'
                                    and actual == _explanation_wire(config, key, old_new_year=True))
                    if actual != expected and not old_new_year:
                        return None
                except (KeyError, TypeError, ValueError, IndexError, RecursionError):
                    return None
            keys.append(key)
    return keys


def _valid_pack_result(game, key, result):
    try:
        _, card_id, instance_id, event_id, kind, ordinal = key.split(':')
        if (type(result) is not dict or set(result) != {'event', 'level', 'choice_index', 'outcome_index', 'end_chain'}
                or type(result['level']) is not int or kind not in ('pack_chain', 'pack_random')
                or int(ordinal) < 0 or str(int(ordinal)) != ordinal):
            return False
        row = next(r for r in game._config().values['card_instances'] if r['instance_id'] == instance_id)
        if (row['card_id'] != card_id or (event_id, 'user.card.' + card_id) not in
                zip(row['event_ids'], row['event_bindings']) or result['level'] != row['level']):
            return False
        group = 'chain' if kind == 'pack_chain' else 'random'
        entry = row['support_event_pack'][group][int(ordinal)]
        index = result['choice_index']
        if type(index) is not int or not 0 <= index < len(entry['choices']) or result['event'] != entry['title']:
            return False
        choice = entry['choices'][index]
        outcome = result['outcome_index']
        end = choice['effect'].get('end_chain', False)
        if 'outcomes' in choice:
            if type(outcome) is not int or not 0 <= outcome < len(choice['outcomes']):
                return False
            end = choice['outcomes'][outcome]['effect'].get('end_chain', end)
        elif outcome is not None:
            return False
        return result['end_chain'] is end
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, StopIteration):
        return False


def _record_settlement(game, key, item=None, support_result=None):
    receipt = dict(kind=_SETTLEMENT_KIND, status='settled', occurrence_key=key, turn=game.turn)
    if support_result is not None:
        if not _valid_pack_result(game, key, support_result):
            raise ValueError('支援卡结果与所选分支不符。')
        receipt['support_result'] = support_result
    elif item is not None and _effect_behavior_enabled(game):
        expected = _explanation_for_key(game._config(), key)
        if not _equal(item.get('card_effect_explanation'), expected):
            raise ValueError('card effect explanation changed')
        receipt['effect_explanation'] = expected
    game.event_outcomes.append(receipt)


def _matches_chain_projection(game, settled):
    stages = getattr(game, 'card_event_stages', None)
    if type(stages) is not list or any(type(stage) is not int for stage in stages):
        return False
    expected = [0] * len(events.CARD_CHAINS)
    for key in settled:
        parts = key.split(':')
        if len(parts) != 6 or parts[4] not in ('chain', 'normal', 'pack_chain', 'pack_random'):
            return False
        if parts[4] == 'chain':
            template = legacy_cards._TEMPLATE_INDEX.get(parts[1])
            if (template is None or expected[template] >= len(events.CARD_CHAINS[template][2])
                    or parts[5] != str(expected[template])):
                return False
            expected[template] += 1
    return stages == expected


def _standard_pending_keys(game, history):
    """Match the live five-card queue without consulting settlement evidence."""
    queue = getattr(game, 'pending_events', None)
    if type(queue) is not list or any(type(item) is not dict for item in queue):
        return None
    entries = [item for item in queue if is_item(item)]
    if history is None:
        return [] if not entries else None
    if type(history) is not dict or type(history.get('pending')) is not list:
        return None
    pending = history['pending']
    if len(entries) != len(pending):
        return None
    queued = []
    try:
        for entry, receipt in zip(entries, pending):
            if (type(receipt) is not dict or set(receipt) != {'candidate', 'turn', 'pre_action'}
                    or type(receipt['turn']) is not int or receipt['turn'] != game.turn
                    or type(receipt['pre_action']) is not bool or type(receipt['candidate']) is not dict):
                return None
            candidate = legacy_cards.LegacyCardCandidate(**receipt['candidate'])
            key = candidate.occurrence_key
            if entry.get('random_event_id') != key or entry.get(_REFERENCE) != receipt['candidate']:
                return None
            queued.append(key)
    except (TypeError, ValueError):
        return None
    return queued if len(queued) == len(set(queued)) else None


def _history(game):
    history = getattr(game, '_legacy_card_event_history', None)
    if (type(history) is not dict or set(history) != {'version', 'pending', 'settled'}
            or type(history['version']) is not int or history['version'] != 1
            or type(history['settled']) is not list or type(getattr(game, 'seen_random_events', None)) is not set):
        return None
    settled = history['settled']
    if (not all(_is_key(key) for key in settled) or len(set(settled)) != len(settled)
            or _settlement_keys(game, _KEY_PREFIX) != settled
            or not _matches_chain_projection(game, settled)
            or set(settled) != {key for key in game.seen_random_events if _is_key(key)}
            or any(type(key) is int and 0 <= key < len(extra_events.CARD_NORMAL)
                   for key in game.seen_random_events)):
        return None
    queued = _standard_pending_keys(game, history)
    if queued is None or set(queued).intersection(settled):
        return None
    return history, queued


def _context(game):
    state = _history(game)
    if state is None or not game._binding_valid():
        return None
    history, queued = state
    rows = game._require_card_instances()
    if rows is None:
        return None
    context = dict(card_instances=tuple(CardInstance(row['instance_id'], row['card_id']) for row in rows),
                   settled_occurrence_keys=history['settled'], pending_occurrence_keys=queued,
                   ended_occurrence_keys={r['occurrence_key'] for r in game.event_outcomes
                                          if r.get('kind') == _SETTLEMENT_KIND
                                          and r.get('support_result', {}).get('end_chain')})
    return history, context


def _payload(template, candidate, pre_action_turn=None):
    item = dict(template, random_event_id=candidate.occurrence_key, legacy_card_candidate=asdict(candidate))
    if pre_action_turn is not None:
        item['pre_action_turn'] = pre_action_turn
        item['note'] += PRE_ACTION_NOTE
    return item


def _comparison_wire(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _equal(left, right):
    # bool is not an integer here, and malformed wire values fail closed.
    return _comparison_wire(left) == _comparison_wire(right)


def _effect_behavior_enabled(game):
    # Only the explicitly versioned content domain emits this opt-in.
    # The marker must be part of the selected-content digest, not a mutable
    # per-frame switch that could change the rules of an existing episode.
    config = game._config()
    identity = config.identity
    if identity.get('card_effect_behavior') != _EFFECT_BEHAVIOR:
        return False
    if (config.legacy_injections or identity.get('selection') != 'custom'
            or identity.get('selected_sha256') != config.selected_content_digest()
            or not _equal(game.content_identity, dict(identity))):
        raise ValueError('card effect behavior identity is not pinned')
    return True


def _candidates(game):
    state = _context(game)
    if state is None:
        return ()  # No backfill for absent old history or unverified bond mapping.
    return legacy_cards.select_legacy_card_events(game._config(), **state[1])


def pool(game):
    return [_payload(legacy_cards._raw_template(candidate, game._config()), candidate) for candidate in _candidates(game)]


def _queue(game, candidate, *, pre_action, front, selected=None):
    state = _context(game)
    if state is None:
        raise ValueError('支援卡事件历史或当前实例未知，无法入队。')
    history, context = state
    resolved = legacy_cards.resolve_legacy_card_event(game._config(), candidate, **context)
    if selected is not None and not _equal(selected, _payload(resolved.raw_template, resolved.candidate)):
        raise ValueError('支援卡事件抽选记录与固定模板不一致。')
    turn = game.turn
    item = _payload(resolved.raw_template, resolved.candidate, turn if pre_action else None)
    receipt = dict(candidate=asdict(resolved.candidate), turn=turn, pre_action=pre_action)
    if front:
        game.pending_events.insert(0, item)
        history['pending'].insert(0, receipt)
    else:
        game.pending_events.append(item)
        history['pending'].append(receipt)
    return item


def queue_selected(game, item):
    candidate = legacy_cards.LegacyCardCandidate(**item[_REFERENCE])
    return _queue(game, candidate, pre_action=True, front=False, selected=item)


def queue_followup(game, kind, index):
    # The old payload encodes a chain template index or global ordinary ID.
    if type(index) is not int or index < 0:
        raise ValueError('支援卡后续事件模板索引无效。')
    candidate = next((candidate for candidate in _candidates(game) if candidate.kind == kind
                      and (candidate.template_index if kind == 'chain' else candidate.ordinal) == index), None)
    if candidate is None:
        raise ValueError('支援卡后续事件没有绑定、已处理或进度未知。')
    return _queue(game, candidate, pre_action=False, front=True)


def verified_head(game):
    """Reject unissued templates in explicit decks; return a detached classified head."""
    item = game.pending_events[0]
    routed = is_item(item)
    if not uses_instances(game):
        if routed:
            raise ValueError('支援卡事件缺少固定实例，保持待处理。')
        return None
    if not routed:
        # A stripped head cannot impersonate a different event while its
        # pending receipt has no matching entry. Settled evidence is local
        # to the five-card pool and its own queue heads.
        history = getattr(game, '_legacy_card_event_history', None)
        if _unissued_standard_item(item) or _standard_pending_keys(game, history) is None:
            raise ValueError('支援卡事件没有有效实例入队记录，保持待处理。')
        return None
    try:
        state = _context(game)
        if state is None:
            raise ValueError('unknown legacy card history or bond binding')
        history, context = state
        receipt = history['pending'][0]
        candidate = legacy_cards.LegacyCardCandidate(**receipt['candidate'])
        if (item.get('random_event_id') != candidate.occurrence_key
                or receipt['pre_action'] and game.turn_in_progress):
            raise ValueError('legacy card queue identity or phase changed')
        resolved = legacy_cards.resolve_legacy_card_event(game._config(), candidate, **context, from_pending=True)
        turn = receipt['turn'] if receipt['pre_action'] else None
        if not _equal(item, _payload(resolved.raw_template, candidate, turn)):
            raise ValueError('legacy card template changed')
        classified = resolved.classified_template
        if _effect_behavior_enabled(game) and resolved.effect_semantics is not None:
            # Keep queue bytes unchanged. Replace complete raw effects before
            # classification so outcome order and the existing settler survive.
            adjusted = deepcopy(resolved.raw_template)
            for choice, semantics in zip(adjusted['choices'], resolved.effect_semantics, strict=True):
                choice['effect'] = semantics.final_effect()
            classified = events.classify_event(adjusted)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError('支援卡事件无法复核，保持待处理。') from exc
    current = _payload(classified, candidate, turn)
    current['legacy_card_slot'] = resolved.card_slot  # Never stored on the raw queue.
    if not is_pack_item(current) and _effect_behavior_enabled(game):
        current['card_effect_explanation'] = _explanation_for_key(game._config(), candidate.occurrence_key)
    return current


def mark_settled(game, item, *, support_result=None):
    """After popping the verified head, within the same rollback transaction."""
    history = game._legacy_card_event_history
    history['pending'].pop(0)
    key = item['random_event_id']
    history['settled'].append(key)
    game.seen_random_events.add(key)
    _record_settlement(game, key, item, support_result)
    candidate = item[_REFERENCE]
    if candidate['kind'] == 'chain':
        # Legacy display projection; only the occurrence history admits stages.
        game.card_event_stages[candidate['template_index']] = candidate['ordinal'] + 1


_TUCKER_REFERENCE = 'legacy_tucker_candidate'
_TUCKER_TITLES = frozenset([
    '道を指し、導く者', '燃やせ！エクササイズ！', '塔可训练后事件：心情是否提升？',
    'タッカーブラインとの絆・大秘境を往け', '塔可外出后的赠礼',
    *(f'塔可外出第{stage}次' for stage in range(1, 6)),
])
_TUCKER_SOURCES = frozenset(item['source'] for item in (
    events.friend_unlock(), events.friend_training_followup(), events.tucker_classic_new_year_reference(),
    events.outing_bonus(), events.outing(1),
    (extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS)[legacy_cards.TUCKER_GUIDANCE_LEGACY_ID],
))


def _tucker_pending_keys(game, history):
    """Match the live Tucker queue without consulting settlement evidence."""
    queue = getattr(game, 'pending_events', None)
    if type(queue) is not list or any(type(item) is not dict for item in queue):
        return None
    entries = [item[_TUCKER_REFERENCE] for item in queue if _TUCKER_REFERENCE in item]
    if history is None:
        return [] if not entries else None
    if type(history) is not dict or type(history.get('pending')) is not list or entries != history['pending']:
        return None
    if any(type(ref) is not dict or type(ref.get('occurrence_key')) is not str for ref in entries):
        return None
    keys = [ref['occurrence_key'] for ref in entries]
    return keys if len(set(keys)) == len(keys) else None


def _tucker_history(game):
    history = getattr(game, '_tucker_event_history', None)
    if (type(history) is not dict or set(history) != {'version', 'pending', 'settled'}
            or type(history['version']) is not int or history['version'] != 1
            or type(history['settled']) is not list or type(getattr(game, 'seen_random_events', None)) is not set):
        return None
    settled = history['settled']
    if (any(type(key) is not str or not key.startswith(_TUCKER_PREFIX) for key in settled)
            or len(set(settled)) != len(settled)
            or _settlement_keys(game, _TUCKER_PREFIX) != settled
            or (legacy_cards.TUCKER_GUIDANCE_LEGACY_ID in game.seen_random_events)
               != any(key.endswith(':guidance:0') for key in settled)):
        return None
    # Older explicit guidance emitted this outcome without a typed receipt.
    # Its presence still forbids treating two erased indexes as a fresh start.
    if (sum(row.get('kind') == 'tucker_normal' for row in game.event_outcomes)
            != sum(key.endswith(':guidance:0') for key in settled)):
        return None
    keys = _tucker_pending_keys(game, history)
    if keys is None or set(keys).intersection(settled):
        return None
    return history


def tucker_binding(game):
    """Return an explicit fixed-level owner's slot/reference, or known/unknown status."""
    rows = game._require_card_instances()
    if rows is None:
        return None, None, None
    match = [(slot, row) for slot, row in enumerate(rows) if row['card_id'] == legacy_cards.TUCKER_CARD_ID]
    if not match:
        return False, None, None
    if len(match) != 1:
        return None, None, None
    (slot, row), = match
    refs = [key for key, binding in zip(row['event_ids'], row['event_bindings'], strict=True)
            if binding == legacy_cards.TUCKER_BINDING_ID]
    if not refs:
        return False, None, None
    card = game.cards[slot]
    history = _tucker_history(game)
    if (len(refs) != 1 or row['level'] != 50
            or (card['type'], card['rarity'], card.get('event_heal'), card.get('event_effect')) != (5, 'SSR', 60, 30)
            or not game._binding_valid() or history is None):
        return None, None, None
    prefix = _TUCKER_PREFIX + row['instance_id'] + ':'
    if (any(not key.startswith(prefix) for key in history['settled'])
            or getattr(game, 'friend_event', None) is not (prefix + 'first_training:0' in history['settled'])
            or getattr(game, 'friend_unlocked', None) is not (prefix + 'unlock:0' in history['settled'])):
        return None, None, None
    return True, slot, dict(card_id=row['card_id'], instance_id=row['instance_id'], event_id=refs[0],
                            binding_id=legacy_cards.TUCKER_BINDING_ID,
                            selection_sha256=game._config().identity['selected_sha256'])


def mark_tucker_first_training(game):
    status, _, identity = tucker_binding(game)
    if status is not True or game.friend_event is not False:
        raise ValueError('塔可初次训练状态无法核验。')
    key = f"{_TUCKER_PREFIX}{identity['instance_id']}:first_training:0"
    game._tucker_event_history['settled'].append(key)
    _record_settlement(game, key)
    game.friend_event = True


def tucker_outing_stage_known(game):
    status, _, identity = tucker_binding(game)
    stage = getattr(game, 'outing_stage', None)
    if status is not True or type(stage) is not int or not 0 <= stage <= 5:
        return False
    prefix = f"{_TUCKER_PREFIX}{identity['instance_id']}:outing:"
    return ({key for key in game._tucker_event_history['settled'] if key.startswith(prefix)}
            == {prefix + str(i) for i in range(1, stage + 1)})


def tucker_template(kind, *, stage=None, slot=None):
    if kind == 'guidance':
        pool = extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS
        item = deepcopy(pool[legacy_cards.TUCKER_GUIDANCE_LEGACY_ID])
        item['random_event_id'] = legacy_cards.TUCKER_GUIDANCE_LEGACY_ID
        return item
    if kind == 'training':
        return events.friend_training_followup()
    if kind == 'unlock':
        return events.friend_unlock()
    if kind == 'outing':
        return events.outing(stage)
    if kind == 'gift':
        return events.outing_bonus()
    if kind == 'new_year':
        return dict(events.tucker_classic_new_year_reference(), kind='tucker_classic_new_year', tucker_slot=slot)
    raise ValueError('unknown Tucker event template')


def _tucker_issue(game, kind, stage, pre_action):
    status, slot, identity = tucker_binding(game)
    turn = game.turn
    if (status is not True or type(turn) is not int or not 1 <= turn <= 78
            or type(pre_action) is not bool or pre_action and kind != 'guidance'):
        raise ValueError('塔可事件缺少满凸实例、回合或触发证据。')
    if kind in ('outing', 'gift'):
        if (type(stage) is not int or not 1 <= stage <= 5 or stage != game.outing_stage
                or game.friend_unlocked is not True or kind == 'gift' and turn >= 61):
            raise ValueError('塔可外出阶段无法核验。')
        point = stage
    else:
        if stage is not None:
            raise ValueError('塔可事件带有无关外出阶段。')
        if (kind in ('training', 'unlock') and game.friend_event is not True
                or kind == 'unlock' and game.friend_unlocked is not False
                or kind == 'new_year' and (turn != 25 or game.friend_unlocked is not True)):
            raise ValueError('塔可事件前置状态无法核验。')
        point = turn if kind == 'training' else 25 if kind == 'new_year' else 0
    key = f"{_TUCKER_PREFIX}{identity['instance_id']}:{kind}:{point}"
    ref = dict(identity, kind=kind, turn=turn, stage=stage, pre_action=pre_action, occurrence_key=key)
    item = tucker_template(kind, stage=stage, slot=slot)
    if pre_action:
        item['pre_action_turn'] = turn
        item['note'] += PRE_ACTION_NOTE
    item[_TUCKER_REFERENCE] = ref.copy()
    return item, ref, slot


def queue_tucker(game, kind, *, stage=None, front=False, selected=None):
    item, ref, _ = _tucker_issue(game, kind, stage, selected is not None)
    history = game._tucker_event_history
    key = ref['occurrence_key']
    if (key in history['settled'] or any(key == prior['occurrence_key'] for prior in history['pending'])
            or selected is not None and not _equal(selected, tucker_template('guidance'))):
        raise ValueError('塔可事件已处理、待处理或抽选模板不一致。')
    if front:
        game.pending_events.insert(0, item)
        history['pending'].insert(0, ref)
    else:
        game.pending_events.append(item)
        history['pending'].append(ref)
    return item


def verified_tucker_head(game):
    item = game.pending_events[0]
    marked = _TUCKER_REFERENCE in item
    if not uses_instances(game):
        if marked:
            raise ValueError('塔可事件缺少固定实例，保持待处理。')
        return None
    if not marked:
        title, source = item.get('title'), item.get('source')
        history = getattr(game, '_tucker_event_history', None)
        if (type(title) is str and title in _TUCKER_TITLES
                or type(source) is str and source in _TUCKER_SOURCES
                or item.get('kind') == 'tucker_classic_new_year'
                or item.get('random_event_id') == legacy_cards.TUCKER_GUIDANCE_LEGACY_ID
                or _tucker_pending_keys(game, history) is None):
            raise ValueError('塔可事件缺少有效实例入队记录，保持待处理。')
        return None
    try:
        history = _tucker_history(game)
        if history is None:
            raise ValueError('unknown Tucker history')
        ref = history['pending'][0]
        expected, canonical, slot = _tucker_issue(game, ref['kind'], ref['stage'], ref['pre_action'])
        if (not _equal(ref, canonical) or not _equal(item, expected)
                or ref['pre_action'] and game.turn_in_progress):
            raise ValueError('Tucker event or owner changed')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError('塔可事件无法复核，保持待处理。') from exc
    current = events.classify_event(expected)
    current['legacy_tucker_slot'] = slot
    if _effect_behavior_enabled(game):
        current['card_effect_explanation'] = _explanation_for_key(game._config(), ref['occurrence_key'])
    return current


def mark_tucker_settled(game, item):
    history = game._tucker_event_history
    history['pending'].pop(0)
    key = item[_TUCKER_REFERENCE]['occurrence_key']
    history['settled'].append(key)
    _record_settlement(game, key, item)


def _explanation_for_key(config, key, *, old_new_year=False):
    """Rebuild a receipt's static source facts from its pinned owner and template.

    Old receipts without this optional field remain old evidence. No history is
    created by this function, and post-cap rewards are never inferred here.
    """
    for row in config.values['card_instances']:
        cid, iid = row['card_id'], row['instance_id']
        if cid in legacy_cards._TEMPLATE_INDEX:
            for event_id, binding in zip(row['event_ids'], row['event_bindings'], strict=True):
                prefix = f'{_KEY_PREFIX}{cid}:{iid}:{event_id}:'
                if binding != 'legacy.card.' + cid or not key.startswith(prefix):
                    continue
                kind, ordinal = key[len(prefix):].split(':')
                ordinal = int(ordinal)
                if kind not in ('chain', 'normal') or ordinal < 0:
                    raise ValueError('invalid explanation template')
                candidate = legacy_cards.LegacyCardCandidate(config.identity['selected_sha256'], cid, iid,
                    event_id, binding, legacy_cards._TEMPLATE_INDEX[cid], kind, ordinal)
                template = legacy_cards._raw_template(candidate)
                semantics = None
                if (cid, kind, ordinal) in legacy_cards._BASE_EFFECT_SAMPLES:
                    semantics = tuple(legacy_cards.parse_card_effect(c['effect'], value_basis='base',
                        effective_card=row['effective']) for c in template['choices'])
                return legacy_cards.explain_card_effects(template, semantics, card_id=cid, instance_id=iid, level=row['level'])
        if cid == legacy_cards.TUCKER_CARD_ID and key.startswith(f'{_TUCKER_PREFIX}{iid}:'):
            kind, point = key[len(f'{_TUCKER_PREFIX}{iid}:'):].split(':')
            template = tucker_template(kind, stage=int(point) if kind in ('outing', 'gift') else None)
            semantics = None
            # Game8 JP (updated 2026-11-10), Lv50 Island: HP24, speed13;
            # GameWith JP (updated 2026-11-09) reports 15–24 and 10–13.
            # https://game8.jp/umamusume/700422
            # https://gamewith.jp/uma-musume/article/show/504764
            # Community references; Taiwan unverified, timing and probability unknown.
            new_year_known = (kind == 'new_year' and point == '25' and not old_new_year
                and iid == 'deck-tucker-bryne-instinct' and row['level'] == 50
                and row['effective'].get('event_heal') == 60
                and row['effective'].get('event_effect') == 30
                and config.identity.get('selected_sha256') ==
                    '23a44c6d769204e3a4883ecf4146537f515cac21cbd256b79b4364e0f2bd7532'
                and config.identity.get('preset_id') == 'island-unified-all-enabled-v1'
                and config.identity.get('card_effect_behavior') == _EFFECT_BEHAVIOR)
            if kind in ('guidance', 'unlock', 'training', 'gift') or new_year_known:
                semantics = tuple(legacy_cards.parse_card_effect(c['effect'], value_basis='effective',
                    effective_card=row['effective']) for c in template['choices'])
            return legacy_cards.explain_card_effects(template, semantics, card_id=cid, instance_id=iid, level=row['level'])
    raise ValueError('unknown explanation owner')
