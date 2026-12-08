"""Visible, pre-choice observations for the six-card offline event advisor.

All stat deltas are displayed gains. Raw event stats retain the source's units.
A branch probability is a practice reference, None means unresolved. Reference
alternatives of unknown/unknown_common events are never sampled by this adapter.
"""
from copy import copy
from itertools import combinations

import events
from engine import skill_id
from practice_room.core import apply_stat_gain, displayed
from practice_room.events import positive_conditions

FEATURE_VERSION = 'island-six-event-visible-v2'
EVENT_FEATURE_VERSION = FEATURE_VERSION
_STATS = ('速', '耐', '力', '意志', '智')
_ISLAND_OPTIONS = {choice['label']: i for i, choice in enumerate(events.island_choice()['choices'])}
_SUPPORTED = frozenset(('hp', 'max_hp', 'mood', 'stats', 'pt', 'bond', 'card_bond',
                        'hint', 'hints', 'condition', 'random_condition', 'random_stats',
                        'end_chain', 'unlock', 'unlock_occurs', 'card_event', 'pioneer',
                        'boost', 'guests', 'extra_event', 'christmas_turn', 'unique_gain',
                        'clear_known_bad'))


def _state(game):
    hints = {}
    for name, level in game.hints.items():
        key = skill_id(name)
        hints[key] = max(hints.get(key, 0), level)
    caps = list(game._config().values['CAPS'])
    stats = game.display_stats
    return dict(turn=game.turn, remaining=max(0, 78 - game.turn), hp=game.hp,
                max_hp=game.max_hp, hp_room=game.max_hp - game.hp, stats=stats, caps=caps,
                stat_room=[c - s for c, s in zip(caps, stats, strict=True)], mood=game.mood,
                skill_pt=game.skill_pt, learned=sorted({skill_id(n) for n in game.skills}),
                hints=hints, inherited_hints=dict(game.inherited_hints),
                inherited_learned=sorted(game.inherited_learned),
                ambiguous_skills=sorted(game.inherited_hint_conflicts),
                conditions=sorted({game._condition_identity(c) for c in game.conditions}),
                aptitudes=dict(game.aptitudes), friend_unlocked=game.friend_unlocked,
                outing_stage=game.outing_stage, pioneer=game.pioneer, ticket=game.ticket,
                facilities=list(game.facilities),
                cards=[dict(card_id=c['card_id'], level=c['level'], bond=b)
                       for c, b in zip(game.cards, game.bonds, strict=True)])


class _HintQuotes:
    """Cache only within one encode. Ask the normal shop for projected hint prices."""
    def __init__(self, game, state):
        self.game, self.state = game, state
        self.current = None
        self.cache = {}

    def row(self, name, level):
        name = skill_id(name)
        key = (name, level)
        if key not in self.cache:
            if self.current is None:
                self.current = {r['name']: r for r in self.game.skill_shop()}
            # add_hint writes only these three containers. Other fields remain
            # read-only inputs to the normal skill shop and score quotation.
            projected = copy(self.game)
            projected.hints = self.game.hints.copy()
            projected.inherited_hints = self.game.inherited_hints.copy()
            projected.inherited_hint_conflicts = self.game.inherited_hint_conflicts.copy()
            projected.add_hint(name, level)
            after = next((r for r in projected.skill_shop() if r['name'] == name), {})
            before = self.current.get(name, {})
            learned = name in self.state['learned']
            owned = learned or bool(after.get('learned'))
            current = self.state['hints'].get(name, 0)
            score = self.game._skill_plan_increment(name) if not owned else {'value': 0, 'status': 'owned'}
            self.cache[key] = dict(name=name, level=level, current_level=current,
                                   next_level=projected.hints[name], learned=learned,
                                   effective_owned=owned, cost_before=before.get('cost'),
                                   cost_after=after.get('cost'), base_cost=after.get('base'),
                                   prerequisite=after.get('prerequisite'),
                                   prerequisite_met=after.get('prerequisite_met'),
                                   price_status=after.get('price_status', 'unknown'),
                                   score_increment=score['value'], score_status=score['status'])
        return self.cache[key].copy()


def _owner(game, event):
    for field in ('legacy_card_slot', 'legacy_tucker_slot', 'tucker_slot', 'card_index'):
        slot = event.get(field)
        if type(slot) is int and 0 <= slot < len(game.cards):
            return slot
    return None


def _identity(game, event, slot):
    card_id = game.cards[slot]['card_id'] if slot is not None else None
    ref = event.get('legacy_card_candidate') or event.get('legacy_tucker_candidate') or {}
    kind = event.get('kind') or ref.get('kind') or event.get('category') or 'calendar_or_story'
    category = event.get('category') or kind
    title = event['title']
    return dict(id='|'.join((kind, card_id or '', str(event.get('event_id', '')), title)),
                title=title, category=category, kind=kind, card_id=card_id,
                classification=event['classification'], automatic=event['automatic'])


def _stat_delta(game, state, gains):
    return [displayed(apply_stat_gain(s, n, cap)) - old for s, n, cap, old in
            zip(game.stats, gains, state['caps'], state['stats'], strict=True)]


def _effect(game, state, raw, slot, quotes):
    requested = raw.get('stats', [0] * 5)
    delta = _stat_delta(game, state, requested)
    maximum = min(120, game.max_hp + raw.get('max_hp', 0))
    hp = raw.get('hp', 0)
    hp_delta = max(0, min(maximum, game.hp + hp)) - game.hp
    mood = raw.get('mood', 0)
    pairs = ([raw['hint']] if 'hint' in raw else []) + list(raw.get('hints', ()))
    # A support pack can award two different hints in the same outcome. If two
    # aliases name one skill, the engine adds both increments, capped at Lv5.
    levels = {}
    for name, level in pairs:
        key = skill_id(name)
        levels[key] = levels.get(key, 0) + level
    bonds = []
    for field in ('bond', 'card_bond'):
        if field in raw:
            current = game.bonds[slot] if slot is not None else None
            amount = raw[field]
            bonds.append(dict(card_id=game.cards[slot]['card_id'] if slot is not None else None,
                              slot=slot, current=current, requested=amount,
                              delta=None if current is None else max(0, min(100, current + amount)) - current))
    specials = {k: raw[k] for k in ('end_chain', 'unlock', 'unlock_occurs', 'card_event', 'pioneer',
                                    'boost', 'guests', 'extra_event', 'christmas_turn', 'unique_gain',
                                    'clear_known_bad') if k in raw}
    return dict(hp=hp, hp_delta=hp_delta, hp_overflow=max(0, hp - hp_delta),
                max_hp=raw.get('max_hp', 0), max_hp_delta=maximum - game.max_hp, mood=mood,
                mood_delta=max(1, min(5, game.mood + mood)) - game.mood,
                stats=list(requested), stat_delta=delta, stat_room=state['stat_room'].copy(),
                pt=raw.get('pt', 0), bonds=bonds, hints=[quotes.row(k, v) for k, v in levels.items()],
                condition=raw.get('condition'), specials=specials,
                unknown_fields=sorted(raw.keys() - _SUPPORTED))


def _island_sources(game, event, index):
    label = event['choices'][index]['label']
    row = _ISLAND_OPTIONS.get(label)
    if row is None:
        return [('条件未核对', None, {})], ['未能核对岛民身份']
    _, _, gold, white = events.ISLAND_CHOICE_ROWS[row]
    presence = game._island_choice_presence(row)
    if presence is None:
        return [('在编', None, {'hint': [gold, 1]}), ('未编', None, {'hint': [white, 1]})], [
            '在编身份未知；仅列来源候选，练习不会授予未确认提示']
    return [('在编' if presence else '未编', 1.0, {'hint': [gold if presence else white, 1]})], []


def _sources(game, event, index, choice, risks):
    if event.get('kind') == 'island_choice':
        rows, warnings = _island_sources(game, event, index)
        risks.extend(warnings)
        return 'conditional', rows
    base = choice.get('effect', {})
    outcomes = choice.get('outcomes', [])
    if not outcomes:
        return 'direct', [('', 1.0, base)]
    kind = choice.get('outcome_kind', 'unknown')
    probabilities = [row.get('probability') for row in outcomes]
    if kind != 'random':
        probabilities = [None] * len(outcomes)
        risks.append('来源分歧；候选差异不结算')
    elif all(p is None for p in probabilities) and choice.get('rate_model') == 'support_stat':
        rate, _ = events.support_event_success_rate(game.display_stats[choice['stat_index']])
        probabilities = [rate if i == choice['better_index'] else 1 - rate for i in range(len(outcomes))]
    elif any(p is None for p in probabilities):
        risks.append('各候选概率未知')
    return kind, [(r['label'], p, {**base, **r.get('effect', {})})
                  for r, p in zip(outcomes, probabilities, strict=True)]


def _possibilities(raw, preweighted, probability, label, risks, *, positive_practice):
    """Expand public condition/stat alternatives, never choose a realized result."""
    raw = dict(raw)
    spec = raw.pop('random_condition', None)
    positive = positive_conditions.identity(raw.get('condition'))
    if positive_practice and positive and positive not in preweighted:
        raw.pop('condition')
        spec = dict(name=positive, probability=positive_conditions.PROBABILITY)
    rows = [(label, probability, raw)]
    if spec is not None:
        name = positive_conditions.candidate(spec)
        rate = spec.get('probability') if isinstance(spec, dict) else None
        if rate is None:
            risks.append(f'{name}发生概率未知')
        rows = []
        for granted in (False, True):
            effect = dict(raw)
            if granted:
                effect['condition'] = name
            p = None if probability is None or rate is None else probability * (rate if granted else 1 - rate)
            rows.append((' '.join(filter(None, (label, ('候选' if granted else '未获') + name))), p, effect))
    results = []
    for title, p, effects in rows:
        effects = dict(effects)
        random_stats = effects.pop('random_stats', None)
        if random_stats is None:
            results.append((title, p, effects))
            continue
        count, amount = random_stats['count'], random_stats['value']
        options = list(combinations(range(5), count))
        risks.append(f'随机{count}项属性；均匀抽取为练习假设')
        for selected in options:
            gains = list(effects.get('stats', [0] * 5))
            for i in selected:
                gains[i] += amount
            results.append((' '.join(filter(None, (title, '、'.join(_STATS[i] for i in selected)))),
                            None if p is None else p / len(options), dict(effects, stats=gains)))
    return results


def _describe(effect):
    terms = []
    if effect['max_hp']:
        terms.append(f"体力上限{effect['max_hp_delta']:+}")
    if effect['hp']:
        text = f"体力{effect['hp_delta']:+}"
        if effect['hp_overflow']:
            text += f"（溢出{effect['hp_overflow']}）"
        terms.append(text)
    terms.extend(f'{s}{v:+}' for s, v, raw in zip(_STATS, effect['stat_delta'], effect['stats']) if raw)
    if effect['mood']:
        terms.append(f"心情{effect['mood_delta']:+}")
    if effect['pt']:
        terms.append(f"技能点{effect['pt']:+}")
    for hint in effect['hints']:
        owned = '，已学' if hint['learned'] else ''
        tier = {'gold': '金', 'white': '白'}.get(hint.get('tier'), '')
        terms.append(f"{hint['name']} {tier}提示Lv{hint['current_level']}→{hint['next_level']}{owned}")
    for bond in effect['bonds']:
        terms.append('羁绊未知' if bond['delta'] is None else f"羁绊{bond['delta']:+}")
    if effect['condition']:
        terms.append('候选状态 ' + effect['condition'])
    labels = {'end_chain': '终止连续事件', 'unlock': '开放外出', 'unlock_occurs': '后续解锁事件',
              'card_event': '支援卡后续事件', 'pioneer': '开拓点', 'boost': '得意率',
              'guests': '嘉宾', 'extra_event': '后续事件', 'christmas_turn': '圣诞回合',
              'unique_gain': '固有等级', 'clear_known_bad': '清除已知负面状态'}
    for key, value in effect['specials'].items():
        if isinstance(value, bool):
            if value:
                terms.append(labels[key])
        else:
            terms.append(f'{labels[key]} {value}')
    return '、'.join(terms) or ('效果未知' if effect['unknown_fields'] else '无已列数值变化')


def encode_event(game):
    """Return detached JSON data for the current visible head of a stable Practice."""
    state = _state(game)
    event = game._event_view()
    obs = dict(version=FEATURE_VERSION, state=state, event=None, actions=[])
    if event is None:
        return obs
    slot = _owner(game, event)
    obs['event'] = _identity(game, event, slot)
    if event['automatic']:
        return obs
    quotes = _HintQuotes(game, state)
    guidance = event.get('legacy_tucker_candidate', {}).get('kind') == 'guidance' or game._is_tucker_normal(event)
    if guidance:
        present, slot = game._tucker_card_status()
        if present is not True or not game._binding_valid():
            slot = None
    for index, choice in enumerate(event['choices']):
        risks = []
        kind, sources = _sources(game, event, index, choice, risks)
        branches = []
        preweighted = positive_conditions.preweighted(choice)
        for label, probability, raw in sources:
            if guidance and slot is not None:
                raw = dict(raw, bond=5)
            for title, p, effects in _possibilities(raw, preweighted, probability, label, risks,
                                                    positive_practice=game._positive_condition_practice_enabled()):
                effect = _effect(game, state, effects, slot, quotes)
                if event.get('kind') == 'island_choice' and effect['hints']:
                    effect['hints'][0]['tier'] = 'gold' if label == '在编' else 'white'
                reference_only = (kind in ('unknown', 'unknown_common') or
                                  kind == 'conditional' and probability is None)
                branches.append(dict(label=title, probability=p, real_probability=None,
                                     reference_only=reference_only, effect=effect))
        if kind == 'direct' and len(branches) > 1:
            kind = 'random'
        if guidance and slot is None:
            risks.append('塔可绑定未知；仅列基础效果')
        if event.get('kind') == 'chrono_optional_g1_choice':
            risks.append('赛后提示及其技能池未知')
        if index == 0 and any(row.get('field') == 'upper_bond' for row in event.get('source_disagreements', ())):
            risks.append('羁绊存在来源分歧；按练习房所选资料计算')
        unknown = sorted({k for b in branches for k in b['effect']['unknown_fields']})
        if unknown:
            risks.append('未支持效果字段：' + '、'.join(unknown))
        if any(bond['slot'] is None for b in branches for bond in b['effect']['bonds']):
            risks.append('羁绊归属未知')
        # Source disagreements in the legacy engine apply at most the shared
        # fields. Keep the projected payout distinct from the reference rows.
        common = None
        if kind in ('unknown', 'unknown_common'):
            raw = dict(choice['effect'])
            alternatives = [row['effect'] for row in choice.get('outcomes', ())]
            if kind == 'unknown_common' and alternatives:
                raw.update({k: v for k, v in alternatives[0].items()
                            if all(k in r and r[k] == v for r in alternatives[1:])})
            common = _effect(game, state, raw, slot, quotes)
        summaries = []
        for branch in branches:
            text = _describe(branch['effect'])
            if len(branches) > 1 and branch['probability'] is not None:
                text = f"练习{branch['probability']:.0%} " + text
            if text not in summaries:
                summaries.append(text)
        obs['actions'].append(dict(id=index, label=choice['label'], kind=kind,
                                   selectable=not unknown, effect_known=not risks, branches=branches,
                                   common_effect=common,
                                   risks=list(dict.fromkeys(risks)), summary=' / '.join(summaries)))
    return obs
