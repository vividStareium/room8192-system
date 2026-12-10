"""Read-only facts for the offline room's public panels.

Shared entry points: room_items(game, kind) and
item_row(kind, identity, related='', values=()) -> 24 Python floats.

Sources: Practice._view_snapshot and ui/training.js (cards, guests, previews,
outing); ui/page.js (displayed seed, conditions, inheritance, known score);
ui/facilities.js (completed facilities, pending plan and construction choices);
ui/events.js and event_display (current head and displayed candidate effects);
ui/races.js and application/session.py (goals, results, available races);
ui/skills.js (shop and score details); ui/records.js (settled event facts).
Card-chain stage is public in Practice.view. Supplemental panel projections
come from jc_visible_panels. The room owner supplies the current draft and
receipts produced from committed Practice steps.
"""
from collections.abc import Mapping
from contextvars import ContextVar
from functools import lru_cache
from hashlib import blake2s
import json
from math import asinh, isfinite
import re
from struct import unpack

from data import CAPS, LEGACIES
from optional_races import races_at
from practice_room.core import displayed, internal
from practice_room.journal.codec import canonical_value_bytes, decode_value
from practice_room.presentation.event_display import event_display

from .jc_decision_cache import (
    _PANEL_PROJ_CACHE, _ProjectedRows, cached_legal_actions, cached_previews, cached_skill_shop,
)

def require_room_deck(game):
    from .jc_deck_trial import LOCKED_CARD

    deck = tuple((row['card_id'], row['level']) for row in game.card_instances)
    if LOCKED_CARD not in deck:
        raise ValueError('练习房策略需要塔克 Lv50')


@lru_cache(maxsize=65536)
def _identity(parts):
    # Four exactly representable 16-bit components, independent of Python's hash seed.
    raw = json.dumps(parts, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return tuple(n / 32768.0 - 1.0 for n in unpack('>4H', blake2s(raw, digest_size=8).digest()))


def _integer_parts(value):
    magnitude = abs(value)
    words = []
    while magnitude:
        words.append(magnitude & 65535)
        magnitude >>= 16
    return [-1 if value < 0 else 1, *(words or [0])]


def _row(kind, identity, related, values):
    values = tuple(map(float, values))
    if len(values) > 12 or not all(map(isfinite, values)):
        raise ValueError('a visible item requires at most 12 finite numeric values')
    return [*kind, *identity, *related, *values, *([0.] * (12 - len(values)))]


def _scaled(value):
    # sinh(4*x) recovers the amount to floating-point precision. Small amounts
    # keep their sign and resolution, while scores and prices cannot dominate.
    return asinh(value) / 4


def item_row(kind, identity, related='', values=()):
    """Four coordinates per categorical ID, followed by 12 numeric coordinates."""
    return _row(_identity((kind,)), _identity((identity,)), _identity((related,)), map(_scaled, values))


@lru_cache(maxsize=65536)
def _fact_prefix(section, path, positions):
    field = path if len(positions) <= 3 else (*path, ('indices', *positions[3:]))
    coords = tuple(_scaled(n + 1) for n in positions[:3])
    return (*_identity((section,)), *_identity(field)), (*coords, *(0. for _ in range(3 - len(coords)))), _identity((section, path, positions))[0] < 0


def _small_numeric_list(value):
    return all(type(n) in (int, float) and abs(n) < 2**18 and isfinite(n) for n in value)


def _emit_string_fact_row(section, path, positions, text):
    prefix, coords, negative = _fact_prefix(section, path, positions)
    row = [*prefix, *_identity((text,)), 1., *coords, *([0.] * 8)]
    return [-x if x else 0. for x in row] if negative else row


def fact_rows(section, public_value):
    """Encode an explicitly projected public value, never an engine object.

    Columns 0:4 identify the panel, 4:8 the field path, 8:12 a text value,
    12 the value type / 8, 13:16 the first three sequence coordinates
    (one-based and scaled), 16 the number of values / 7, and 17:24 the
    scaled numeric values. The type's sign decodes the common row polarity.
    A stable sign per field and position centers the many repeated panel IDs
    and coordinates before the model's sum / sqrt(n) aggregation.
    Further sequence coordinates are bound to the field path. A dictionary
    key and a list index are distinct. Null, false, zero and empty containers
    are distinct, including after conversion to float32.
    """
    return fact_rows_at(section, public_value)


def fact_rows_at(section, public_value, path=(), positions=()):
    """Encode a value at its original field path and sequence coordinates."""
    rows = []

    def emit(path, positions, tag, numbers=(), text=None):
        prefix, coords, negative = _fact_prefix(section, path, positions)
        category = (0.,) * 4 if text is None else _identity((text,))
        row = [*prefix, *category, tag / 8, *coords, len(numbers) / 7,
               *map(_scaled, numbers), *([0.] * (7 - len(numbers)))]
        rows.append([-x if x else 0. for x in row] if negative else row)

    def visit(value, path, positions):
        if isinstance(value, Mapping):
            if not value:
                emit(path, positions, 1)
            for key in sorted(value, key=lambda k: (type(k).__name__, k)):
                if type(key) not in (int, str):
                    raise TypeError('public fact maps require integer or string keys')
                visit(value[key], (*path, key), positions)
        elif isinstance(value, (list, tuple)):
            if not value:
                emit(path, positions, 2)
            elif _small_numeric_list(value):
                for i in range(0, len(value), 7):
                    emit((*path, None), (*positions, i), 3, value[i:i + 7])
            else:
                for i, child in enumerate(value):
                    visit(child, (*path, None), (*positions, i))
        elif value is None:
            emit(path, positions, 4)
        elif type(value) is bool:
            emit(path, positions, 5, (int(value),))
        elif type(value) is int and abs(value) >= 2**18:
            words = _integer_parts(value)
            for i in range(0, len(words), 7):
                emit((*path, ('integer', i)), positions, 6, words[i:i + 7])
        elif type(value) in (int, float) and isfinite(value):
            emit(path, positions, 7, (value,))
        elif isinstance(value, str):
            emit(path, positions, 8, text=value)
        else:
            raise ValueError('unsupported public fact value')

    visit(public_value, path, positions)
    return rows


def _fields(record, names):
    return {name: record[name] for name in names if name in record}


_CARD = ('card_id', 'name', 'title', 'rarity', 'level', 'type', 'friendship', 'training',
         'motivation', 'bond', 'specialty', 'bonus', 'race', 'fans', 'hint_lv', 'hint_rate',
         'initial', 'wisdom_heal')
_FRIEND = ('event_heal', 'event_effect', 'fail_drop', 'cost_drop')


def _board(game, visible):
    if not visible:
        return dict(positions_available=False, guest_count=len(game.guest_types))
    cards = []
    for i, card in enumerate(game.cards):
        row = _fields(card, _CARD)
        if card.get('type') == 5:
            row.update(_fields(card, _FRIEND))
        row.update(position=game.positions[i], bond_now=game.bonds[i], shiny=game.shiny(i),
                   hint_mark=game.hint_marks[i])
        cards.append(row)
    # The board shows guest types per occupied station. Off-board guests only
    # contribute to the total; a guest's private array index is not an identity.
    guests = [[t for t, station in zip(game.guest_types, game.guest_positions) if station == i]
              for i in range(5)]
    return dict(positions_available=True, cards=cards, guest_count=len(game.guest_types), guests=guests)


def _previews(game, visible):
    if not visible or game.done:
        return None
    caps = game._runtime_value('CAPS', CAPS)

    def gains(values):
        return [displayed(min(internal(cap), old + gain)) - displayed(old)
                for cap, old, gain in zip(caps, game.stats, values)]

    normal = []
    for i, p in enumerate(cached_previews(game, cache=False, _borrow=True)):
        values = p['trainValue']
        normal.append(dict(action=i, gains=gains(values), skill=values[5], hp=p['trainVitalChange'],
                           fail=p['failRate'], pioneer=p['mj_trainPioneerPt'],
                           hint_names=[c['name'] for j, c in enumerate(game.cards)
                                       if game.positions[j] == i and game.hint_marks[j]]))
    # The page uses this forecast, which draws only on an RNG clone. Keep
    # exactly the displayed aggregate, including when house seats are tied.
    island = None if game.final_shop or game.ura_stage else game.island_preview()
    if island:
        values = island['mj_islandValue']
        island = dict(gains=gains(values), skill=values[5], pioneer=island['mj_islandPioneerPt'])
    return dict(normal=normal, island=island)


_EFFECT = ('stats', 'hp', 'max_hp', 'mood', 'pt', 'bond', 'card_bond', 'hint', 'condition',
           'pioneer', 'boost', 'unique_gain', 'clear_known_bad', 'unlock', 'unlock_occurs',
           'ending_rule', 'christmas_turn', 'guests')


def _effects(effect, *, room=False):
    if not isinstance(effect, Mapping):
        return None
    result = _fields(effect, _EFFECT)
    if room and 'hints' in effect:
        result['hints'] = effect['hints']
    for name, keys in (('random_stats', ('count', 'value')),
                       ('random_condition', ('name', 'probability', 'probability_basis'))):
        if name in effect:
            v = effect[name]
            result[name] = _fields(v, keys) if isinstance(v, Mapping) else v
    # The UI announces a follow-up without disclosing its internal queue index.
    for name in ('card_event', 'extra_event'):
        if name in effect:
            result[name] = True
    return result


_REFERENCE_VALUES = ('speed', 'stamina', 'power', 'guts', 'wisdom', 'hint', 'upper_bond', 'stats', 'stats_and_hint')
_CARD_AMOUNTS = ('field', 'component', 'unit', 'source_value', 'resolved_value',
                 'rounding', 'bonus_field', 'bonus_percent')
_CARD_UNITS = dict(hp='hp_point', pt='skill_point', max_hp='hp_cap_point', mood='mood_step',
                   bond='bond_point', card_bond='bond_point', boost='specialty_percentage_point',
                   pioneer='pioneer_point', stats='stat_gain_before_add_stats')
_CARD_ROUNDING = ('already_effective_no_rescale', 'identity_not_bonus_target',
                  'floor_each_positive_component', 'unknown_bonus')
_UNSAFE_EVENT_TEXT = re.compile(r'[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]')


def _event_text(value):
    return isinstance(value, str) and 0 < len(value) <= 2000 and not _UNSAFE_EVENT_TEXT.search(value)


def _safe_int(value):
    return type(value) is int and abs(value) < 2**53


def _event_references(event):
    ref = event.get('reference_selection')
    disagreements = event.get('source_disagreements')
    if not isinstance(ref, Mapping) or not isinstance(disagreements, list):
        return {}

    def value(field, raw):
        if isinstance(raw, Mapping):
            return {key: value(key, raw[key]) for key in _REFERENCE_VALUES if key in raw}
        if (field == 'hint' and isinstance(raw, (list, tuple)) and len(raw) == 2
                and isinstance(raw[0], str) and (_safe_int(raw[1]) or type(raw[1]) is float and isfinite(raw[1]))):
            return list(raw)
        if isinstance(raw, str) or _safe_int(raw) or type(raw) is float and isfinite(raw):
            return raw
        return None

    rows = []
    for item in disagreements:
        if not isinstance(item, Mapping):
            rows.append(None)
            continue
        field = item.get('field')
        source = item.get('source')
        rows.append(dict(field=field if isinstance(field, str) else None,
                         source=source if _event_text(source) and source.strip() else None,
                         selected=value(field, item.get('selected')), reported=value(field, item.get('reported'))))
    reference = {key: ref[key] for key in ('status', 'rationale') if isinstance(ref.get(key), str)}
    sources = ref.get('sources')
    if isinstance(sources, list) and sources and all(_event_text(s) and s.strip() for s in sources):
        reference['sources'] = sources
    return dict(reference_selection=reference, source_disagreements=rows)


def _public_card_amount(amount):
    if not isinstance(amount, Mapping):
        return False
    field, component = amount.get('field'), amount.get('component')
    if not isinstance(field, str) or field not in _CARD_UNITS or amount.get('unit') != _CARD_UNITS[field]:
        return False
    resolved, bonus = amount.get('resolved_value'), amount.get('bonus_percent')
    return (all(key in amount for key in _CARD_AMOUNTS)
            and _safe_int(amount.get('source_value')) and (resolved is None or _safe_int(resolved))
            and amount.get('rounding') in _CARD_ROUNDING
            and amount.get('bonus_field') in (None, 'event_heal', 'event_effect')
            and (bonus is None or type(bonus) in (int, float) and 0 <= bonus < float('inf'))
            and (_safe_int(component) and 0 <= component < 5 if field == 'stats' else component is None))


def _card_explanation(event):
    if 'card_effect_explanation' not in event:
        return None
    explanation = event.get('card_effect_explanation')
    if (not isinstance(explanation, Mapping) or explanation.get('schema') != 'card-effect-explanation/v1'
            or explanation.get('status') != 'known' or explanation.get('actual_delta') != 'journal_before_after_only'
            or not all(_event_text(explanation.get(key)) for key in ('card_id', 'instance_id', 'source'))
            or not explanation['source'].strip() or not _safe_int(explanation.get('level'))
            or not 1 <= explanation['level'] <= 50):
        return dict(status='unknown')
    samples = explanation.get('samples')
    if not isinstance(samples, list) or not 0 < len(samples) <= 32:
        return dict(status='unknown')
    rows = []
    for sample in samples:
        if not isinstance(sample, Mapping):
            return dict(status='unknown')
        amounts, outcome = sample.get('amounts'), sample.get('outcome_index')
        if (not all(_safe_int(sample.get(key)) and sample[key] >= 0 for key in ('choice_index', 'raw_index'))
                or 'outcome_index' not in sample or (outcome is not None and not (_safe_int(outcome) and outcome >= 0))
                or not _event_text(sample.get('label')) or sample.get('value_basis') not in ('base', 'effective')
                or not isinstance(amounts, list) or not 0 < len(amounts) <= 32
                or not all(map(_public_card_amount, amounts))):
            return dict(status='unknown')
        rows.append(dict(_fields(sample, ('choice_index', 'outcome_index', 'label', 'value_basis')),
                         amounts=[_fields(amount, _CARD_AMOUNTS) for amount in amounts]))
    # The card-effect panel prints all three identity fields on one line.
    return dict(_fields(explanation, ('status', 'card_id', 'instance_id', 'level', 'source')), samples=rows)


def _event(game, *, room=False):
    event = game._event_view()
    if event is None:
        return None
    view = event_display(game, event)
    result = _fields(event, ('title', 'kind', 'category', 'automatic', 'event_id', 'random_event_id',
                             'probability', 'note', 'source', 'automatic_effect_note',
                             'occurrence_turn', 'event_phase', 'event_content_version'))
    result.update(_event_references(event))
    if (explanation := _card_explanation(event)) is not None:
        result['card_effect_explanation'] = explanation
    if 'automatic_effect' in event:
        result['automatic_effect'] = _effects(event['automatic_effect'], room=room)
    options = []
    for choice in (view or event).get('choices', ()):
        row = _fields(choice, ('label', 'index', 'resolution', 'outcome_kind', 'outcome_mode',
                               'rate_model', 'probability', 'probability_kind', 'note'))
        if choice.get('resolution') != 'conditional':
            row['effect'] = _effects(choice.get('effect'), room=room)
            outcomes = []
            for i, branch in enumerate(choice.get('outcomes') or ()):
                item = _fields(branch, ('label', 'probability', 'probability_basis', 'probability_kind'))
                item['effect'] = _effects(branch.get('effect'), room=room)
                shown = choice.get('outcome_display') or ()
                if i < len(shown):
                    item.update(_fields(shown[i], ('label', 'probability', 'probability_kind', 'probability_basis')))
                outcomes.append(item)
            row['outcomes'] = outcomes
        options.append(row)
    result['choices'] = options
    if view:
        result.update(_fields(view, ('title', 'specialization', 'schedule_simulated_probability',
                                     'trigger_probability', 'positive_condition_practice')))
    return result


_GOAL = ('turn', 'name', 'key', 'status', 'rank', 'rank_source', 'participated', 'missing')
_RACE = ('turn', 'stage', 'key', 'race_id', 'name', 'rank', 'rank_source', 'participated',
         'reward_status', 'fan_qualification', 'other_eligibility', 'ura_qualification',
         'ura_prior_qualification', 'fans_estimate_after', 'fans_complete_after')
_REWARD = ('status', 'stat_each', 'stat_count', 'skill_points', 'selected_by',
           'source_conflict_status', 'reference_selection_note')
_FANS = ('base', 'sample_estimate', 'status', 'exact_for_tw_evolution', 'missing', 'bonus_percent')
_ENDING = ('event', 'status', 'rule', 'note', 'applied', 'sources', 'boundary_40')


def _race_result(record):
    row = _fields(record, _RACE)
    reward = record.get('reward') or {}
    public_reward = _fields(reward, _REWARD)
    for name in ('unresolved_sources', 'source_candidates'):
        if name in reward:
            public_reward[name] = {source: _fields(v, ('skill_points',)) if isinstance(v, Mapping) else v
                                   for source, v in reward[name].items() if source in ('gamewith', 'game8')}
    if isinstance(reward.get('calculation_inputs'), Mapping):
        public_reward['calculation_inputs'] = _fields(reward['calculation_inputs'], (
            'scope', 'base_stat_each', 'base_skill_points', 'card_race_bonus_percent',
            'other_race_bonus_percent', 'rounding'))
    row.update(reward=public_reward, fans=_fields(record.get('fans') or {}, _FANS))
    if isinstance(record.get('unmodelled_rank_candidate'), Mapping):
        row['unmodelled_rank_candidate'] = _fields(record['unmodelled_rank_candidate'], ('rank', 'source'))
    return row


def _project_records(cache, prefix, records, build, borrow):
    rows = (cache.project(prefix, record, build, borrow=borrow) for record in records)
    return _ProjectedRows(rows) if borrow else [row for row in rows if row is not None]


def _races(game, legal, *, _borrow=False):
    cache = _PANEL_PROJ_CACHE.get()
    if cache is None or not cache.max_bytes:
        rows = [_race_result(record) for record in game.race_results[-500:]]
    else:
        rows = _project_records(cache, ('race_res',), game.race_results[-500:], _race_result, _borrow)
    optional = []
    if 7 in legal and not game.goal and not game.ura_stage and not game.final_shop and not game.done:
        for race in races_at(game.turn, game=game):
            optional.append(dict(race_id=race.race_id, name=race.name, distance_m=race.distance_m,
                                 required_fans=race.required_fans, estimated_fan_gate=(
                                     game.fans_estimate >= race.required_fans
                                     if game.fans_complete and race.required_fans is not None else None)))
    if cache is None or not cache.max_bytes:
        goals = [_fields(record, _GOAL) for record in game.goal_results[-500:]]
        endings = [_fields(record, _ENDING) for record in game.ending_records[-500:]]
    else:
        goals = _project_records(cache, ('race_goal',), game.goal_results[-500:],
                                 lambda record: _fields(record, _GOAL), _borrow)
        endings = _project_records(cache, ('race_end',), game.ending_records[-500:],
                                   lambda record: _fields(record, _ENDING), _borrow)
    return dict(goals=goals, results=rows, endings=endings, optional=optional, ura_stage=game.ura_stage,
                race_conflict_source=game.race_conflict_source, ending_rule=game.ending_rule)


_rollout_score = ContextVar('room256_rollout_score', default=None)


def _score(game):
    # Attribute scores change each turn, while the skill inputs often stay fixed.
    cache = _rollout_score.get()
    if cache is None:
        return _project_score(game.score_breakdown())
    key = canonical_value_bytes((
        tuple(game.skills), game.aptitudes, getattr(game, 'evolution_history', None),
        getattr(game, 'inherited_learned', set()), getattr(game, 'inherited_hints', None),
        getattr(game, 'inherited_hint_conflicts', None), game._unique_name(),
        game.unique_stars, game.unique_initial_level, game.unique_level_delta,
    ))
    if cache.get('game') is game and cache['key'] == key:
        projected = cache['projected']
        attribute = game.attribute_score()
        return dict(projected, attribute=attribute, known_total=attribute + projected['known_skill'])
    projected = _project_score(game.score_breakdown())
    cache.update(game=game, key=key, projected=projected)
    return projected


def _project_score(score):
    # Only the current, already-earned score. Never run the spending planner.
    ordinary = score['ordinary']
    details = {key: _fields(row, ('status', 'chain', 'members', 'value'))
               for key, row in ordinary.get('details', {}).items() if isinstance(row, Mapping)}
    return dict(_fields(score, ('attribute', 'known_skill', 'known_total')), unique=_fields(
        score['unique'], ('name', 'learned', 'level', 'value', 'level_delta')),
        ordinary=dict(_fields(ordinary, ('counted', 'unknown_skills', 'missing_aptitudes', 'chain_conflicts')),
                      details=details))


def _shop(game, pending):
    rows = []
    for item in cached_skill_shop(game, _borrow=True):
        row = _fields(item, ('name', 'hint', 'cost', 'prerequisite', 'prerequisite_met', 'learned',
                             'awakening_assumption', 'implied_by', 'source_note'))
        row['enabled'] = bool(not (game.done or pending or game.turn_in_progress or item['learned'])
                              and item['cost'] is not None and item['prerequisite_met']
                              and item['cost'] <= game.skill_pt)
        rows.append(row)
    return rows


def _history_event(item, *, room):
    row = _fields(item, ('event', 'title', 'kind', 'turn', 'status', 'choice', 'choice_id',
                         'outcome', 'label', 'card_slot'))
    for name in ('applied_effect', 'applied', 'actual_effect'):
        if isinstance(item.get(name), Mapping):
            row[name] = _effects(item[name], room=room)
    return row or None


def _history(game, *, room=False, _borrow=False):
    cache = _PANEL_PROJ_CACHE.get()
    if cache is None or not cache.max_bytes:
        rows = (_history_event(item, room=room) for item in game.event_outcomes)
        settled = [row for row in rows if row is not None]
    else:
        def project(item):
            return _history_event(item, room=room)

        settled = _project_records(cache, ('hist_ev', room), game.event_outcomes, project, _borrow)
    # _view_snapshot sends this exact window. renderCurrentLogs exposes every
    # entry, including the raw text when its translation is unavailable.
    return dict(events=settled, log=game.log[-80:])


ROOM_POLICY_SCHEMA = 'jc-room-policy/v1'
RECENT_LIMIT = 8
_DELTA_NUMBERS = ('hp', 'max_hp', 'mood', 'skill_pt', 'fans_estimate', 'pioneer', 'tickets')
_DELTA_ARRAYS = ('stats', 'facilities', 'bonds')
_STEP_COUNTS = ('events', 'races', 'log')
_JOURNAL_STEP_KIND = {
    '/api/action': 'turn', '/api/friend-outing': 'turn', '/api/clinic': 'clinic',
    '/api/event': 'event', '/api/resolve-event': 'automatic_settlement',
    '/api/race-conflict': 'race_conflict', '/api/race-accept': 'race',
    '/api/buy-skill': 'buy_skill', '/api/evolve': 'evolve_skill',
    '/api/finish-episode': 'shop_final', '/api/plan-submit': 'plan_finish',
    '/api/finish-plan': 'plan_finish', '/api/recommend': 'plan_finish',
    '/api/auto-step': 'automatic_settlement',
}


def public_step_before(game):
    """Capture only facts from the current Practice display for a step receipt."""
    return dict(turn=game.turn, stats=list(game.display_stats), hp=game.hp, max_hp=game.max_hp,
                mood=game.mood, skill_pt=game.skill_pt, fans_estimate=game.fans_estimate,
                fans_complete=game.fans_complete, pioneer=game.pioneer, tickets=game.ticket,
                facilities=list(game.facilities), bonds=None if game.pending_events else list(game.bonds),
                hints=dict(game.hints), conditions=sorted(game.conditions), skills=sorted(game.skills),
                events=len(game.event_outcomes), races=len(game.race_results), log=len(game.log))


def _public_step_row(before, after, kind):
    if after == before:
        return None
    delta = {name: after[name] - before[name] for name in _DELTA_NUMBERS}
    for name in _DELTA_ARRAYS:
        start, end = before[name], after[name]
        delta[name] = ([b - a for a, b in zip(start, end, strict=True)]
                       if start is not None and end is not None else None)
    hints = {name: after['hints'].get(name, 0) - before['hints'].get(name, 0)
             for name in sorted(before['hints'].keys() | after['hints'].keys())}
    delta['hints'] = {name: level for name, level in hints.items() if level}
    for name in ('conditions', 'skills'):
        start, end = set(before[name]), set(after[name])
        delta[name] = dict(added=sorted(end - start), removed=sorted(start - end))
    delta['fans_complete'] = after['fans_complete']
    return dict(kind=kind, turn=before['turn'], through_turn=after['turn'], delta=delta,
                event_count=after['events'] - before['events'],
                race_count=after['races'] - before['races'], log_count=after['log'] - before['log'])


def record_public_step(game, before, kind, *, room_policy=None):
    """Extend the trusted episode DTO with facts from a committed Practice action."""
    recent = [] if room_policy is None else _recent(room_policy, game.turn)
    if (row := _public_step_row(before, public_step_before(game), kind)) is not None:
        recent = [*recent, row][-RECENT_LIMIT:]
    return dict(schema=ROOM_POLICY_SCHEMA, recent=recent)


def _journal_public_step(fields):
    numeric_keys = ('turn', *_DELTA_NUMBERS[:-1], 'ticket')
    numbers = {key: fields[key] for key in numeric_keys}
    if (not all(map(_safe_int, numbers.values())) or type(fields['fans_complete']) is not bool
            or type(fields['pending_events']) is not list):
        raise ValueError('Incomplete public journal step')
    numbers['tickets'] = numbers.pop('ticket')
    row = dict(numbers, fans_complete=fields['fans_complete'])
    for key, size in (('stats', 5), ('facilities', 6), ('bonds', 6)):
        if key == 'bonds' and fields['pending_events']:
            row[key] = None
            continue
        value = fields[key]
        if (type(value) is not list or not all(map(_safe_int, value))
                or (len(value) != size and (key != 'bonds' or len(value) > size))):
            raise ValueError('Invalid public journal vector')
        row[key] = [displayed(n) for n in value] if key == 'stats' else value
    for key in ('hints', 'conditions', 'skills'):
        value = decode_value(fields[key])
        if key == 'hints':
            if type(value) is not dict or any(type(k) is not str or not _safe_int(v) for k, v in value.items()):
                raise ValueError('Invalid public journal hints')
            row[key] = value
        else:
            if type(value) not in (list, tuple, set) or not all(type(v) is str for v in value):
                raise ValueError('Invalid public journal names')
            row[key] = sorted(value)
    for key, source in zip(_STEP_COUNTS, ('event_outcomes', 'race_results', 'log'), strict=True):
        if type(fields[source]) is not list:
            raise ValueError('Invalid public journal count')
        row[key] = len(fields[source])
    return row


def room_policy_from_journal(raw_records, current_game, *, game_id=None):
    """Read public deltas from records supplied by the current Room under its lock.

    Pass the current Room's game_id to enforce its exact frame identity.
    """
    recent = []
    for raw in reversed(raw_records):
        if len(recent) >= RECENT_LIMIT:
            break
        try:
            record = json.loads(raw) if type(raw) is bytes else None
            if type(record) is not dict or record.get('status') != 'succeeded' or record.get('error') is not None:
                continue
            start, end = record['before'], record['after']
            identity = end['game_id']
            before, after = start['fields'], end['fields']
            if (type(identity) is not str or not identity or start['game_id'] != identity
                    or game_id is not None and identity != game_id
                    or before['seed'] != current_game.seed or after['seed'] != current_game.seed):
                continue
            action = record['action']
            route = action['route']
            kind = _JOURNAL_STEP_KIND.get(route)
            if kind is None:
                continue
            if route == '/api/action':
                selection = action.get('selection', {})
                races = after.get('race_results')
                if (isinstance(selection, dict) and selection.get('action') == 7
                        and isinstance(races, list) and races and isinstance(races[-1], dict)
                        and 'key' in races[-1] and races[-1]['key'] is None
                        and races[-1].get('turn') == before['turn']):
                    kind = 'race'
            before, after = _journal_public_step(before), _journal_public_step(after)
            if not 1 <= before['turn'] <= after['turn'] <= current_game.turn:
                continue
            if (row := _public_step_row(before, after, kind)) is not None:
                game_id = identity
                recent.append(row)
        except (KeyError, TypeError, ValueError, UnicodeError, RecursionError):
            # Old or incomplete frames cannot supply deltas for this step.
            continue
    return dict(schema=ROOM_POLICY_SCHEMA, recent=list(reversed(recent)))


def _recent(room_policy, turn):
    if (not isinstance(room_policy, Mapping) or room_policy.get('schema') != ROOM_POLICY_SCHEMA
            or not isinstance(room_policy.get('recent'), list) or len(room_policy['recent']) > RECENT_LIMIT):
        raise ValueError('Invalid episode room policy DTO')
    rows = []
    for row in room_policy['recent']:
        if (not isinstance(row, Mapping) or not _safe_int(row.get('turn'))
                or not _safe_int(row.get('through_turn')) or not 1 <= row['turn'] <= row['through_turn'] <= turn
                or not isinstance(row.get('delta'), Mapping)):
            raise ValueError('Invalid settled room step')
        approved = _fields(row, ('kind', 'turn', 'through_turn', 'event_count', 'race_count', 'log_count'))
        approved['delta'] = _fields(row['delta'], (*_DELTA_NUMBERS, *_DELTA_ARRAYS,
                                                   'fans_complete', 'hints', 'conditions', 'skills'))
        rows.append(approved)
    return rows


def _draft(game, room_draft):
    if room_draft is None:
        return None
    if not isinstance(room_draft, (list, tuple)) or len(room_draft) > 6:
        raise ValueError('Invalid facility draft')
    if not game.planning or game.pending_events or game._race_pending():
        return None
    available = {(row['type'], row['branch']): row for row in game.facility_choices()}
    selected = []
    used = set()
    for row in room_draft:
        if (not isinstance(row, Mapping) or type(row.get('type')) is not int
                or type(row.get('branch')) is not bool or row['type'] in used
                or (row['type'], row['branch']) not in available):
            raise ValueError('Stale or illegal facility draft')
        used.add(row['type'])
        selected.append(_fields(available[row['type'], row['branch']],
                                ('type', 'branch', 'label', 'level', 'cost')))
    if sum(row['cost'] for row in selected) > game.plan_space - game.plan_used:
        raise ValueError('Facility draft exceeds remaining space')
    return selected


def room_items(game, kind, *, room=False, room_draft=None, room_policy=None):
    """Build this decision's visible room tokens without mutating the room."""
    if game is None or kind == 'deck':
        return []
    from .jc_visible_panels import supplemental_panels

    visible = not game.pending_events
    legal = cached_legal_actions(game, _borrow=True)
    legacies = [dict(name=parent['name'], factors=[_fields(f, ('kind', 'name', 'stars'))
                    for f in parent['factors']]) for parent in game._runtime_value('LEGACIES', LEGACIES)]
    facility = dict(levels=game.facilities,
                    branches=[b if i < 5 and game.facilities[i] >= 3 else None
                              for i, b in enumerate(game.branches)],
                    planning=game.planning, queue=[_fields(c, ('label',)) for c in game.plan],
                    evaluations=game.evaluations)
    if game.planning and visible:
        facility.update(space=game.plan_space, used=game.plan_used,
                        choices=[_fields(c, ('type', 'branch', 'label', 'level', 'cost'))
                                 for c in game.facility_choices()])
    fields = dict(
        opening_number=game.seed,
        score=_score(game), board=_board(game, visible), previews=_previews(game, visible),
        chain_stages=game.card_event_stages, conditions=sorted(game.conditions),
        outing=dict(unlocked=game.friend_unlocked, stage=game.outing_stage),
        parents=legacies, inheritance=[_fields(row, ('title', 'activated')) for row in game.inheritance_log],
        facility=facility, event=_event(game, room=room) if not visible else None,
        races=_races(game, legal, _borrow=True), shop=_shop(game, not visible),
        history=_history(game, room=room, _borrow=True), supplemental=supplemental_panels(game, kind))
    if room:
        fields['facility']['draft'] = _draft(game, room_draft)
        fields['recent_steps'] = None if room_policy is None else _recent(room_policy, game.turn)
    from .jc_visible_cache import split_fact_rows
    return [row for section, value in fields.items() for row in split_fact_rows(game, section, value)]
