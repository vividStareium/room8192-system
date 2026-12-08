"""JP support and Pioneer rewards for the offline Practice environment.

Static mechanics belong to the process loader. Only queue identities, choices and
settlements belong to a career. No static tables or RNGs enter its transaction.
JP model and calendar: umamusume_ps 7bb6298 (AGPL-3.0), event_engine,
handlers/single_mode_team and scenarios/pioneer. GameTora rows and original
probabilities are preserved in the portable mechanics artifact.
"""
from collections import defaultdict
from math import isclose, isfinite


STATS = ('speed', 'stamina', 'power', 'guts', 'wisdom')
JP_SUPPORT = 'jp_support'
JP_TRAINEE = 'jp_trainee'
JP_LINK = 'jp_pioneer_link'

# Chrono Genesis category-181 story IDs (TW master) joined to the pinned
# chara_113301 GameTora rows. Seven rows have no GameTora ID; a missing ID
# is not a shared key. A story ID identifies the reward across producers.
_TRAINEE_BASE = 501133000
_TRAINEE_SUFFIX = {
    1947: 113, 1948: 114, 1949: 115, 1950: 116, 1951: 117,
    1952: 510, 1953: 511, 1954: 524, 1955: 702, 1956: 703,
    1957: 704, 1958: 705, 1959: 706, 1960: 513, 1961: 514, 1962: 515,
    '最強ティアラ世代': 111, '名指導': 500, '歴史を食せ！': 516,
    'あの鉛筆が……': 517, '踏んだり蹴ったり？': 518,
    '七つの塚を経て、繋がる': 523, '逃せない歴史のひと欠片': 719,
}
# story_branches.json, 1133 chapters with GameTora payloads; none has
# a parent/choice gate. 119/120 have separate race-watch owners.
_CHAPTERS = {113: 9, 114: 22, 115: 36, 116: 48, 117: 72}
_RANDOM = (500, 510, 511, 513, 514, 515, 516, 517, 518, 523, 524)
_CONDITIONS = {2: 'なまけ癖', 4: '太り気味', 7: '切れ者', 10: '练习上手', 26: '幸运体质'}

JP_GIFT = 'jp_pioneer_tucker_reward'
TUCKER = 30257
SOURCE = 'JP reference / GameTora'
_index = None


def _tables():
    from practice_room.tw_data import get_tw_data
    return get_tw_data()


def _skill_key(skill_id):
    from skill_prices import tw_skill_key
    return tw_skill_key(int(skill_id))


def _weights(raw, n):
    if n < 1:
        raise ValueError('empty outcome list')
    values = list(raw) if raw is not None else [None] * n
    if len(values) != n or any(x is not None and (
            isinstance(x, bool) or not isinstance(x, (float, int)) or
            not isfinite(x) or not 0 <= x <= 1) for x in values):
        raise ValueError('invalid branch probabilities')
    total = sum(x for x in values if x is not None)
    missing = values.count(None)
    if total > 1 + 1e-10 or (not missing and not isclose(total, 1, abs_tol=1e-10)):
        raise ValueError('inconsistent branch probabilities')
    share = max(0, 1 - total) / missing if missing else 0
    return tuple(share if x is None else x for x in values)


def _draw(rng, weights):
    if len(weights) == 1:
        return 0
    draw = rng.random()
    total = 0
    for i, p in enumerate(weights):
        total += p
        if draw < total:
            return i
    return max(i for i, p in enumerate(weights) if p)


class _Index:
    def __init__(self, tables):
        self.tables = tables
        self.rules = tables.config['game_mechanics']
        self.scenario = self.rules['scenario_events']
        self.rates = self.rules['event_trigger']
        self.trainee = {}
        for event in self.rules['trainee_events']['113301']:
            suffix = _TRAINEE_SUFFIX[event['id'] or event['name']]
            if suffix in self.trainee:
                raise ValueError(f'duplicate trainee story {suffix}')
            self.trainee[suffix] = event
        if set(self.trainee) != set(_TRAINEE_SUFFIX.values()):
            raise ValueError('incomplete Chrono Genesis event pack')
        self.events = {}
        self.chain = {}
        self.random = {}
        self.hint_groups = {}
        self.calendar = defaultdict(list)
        for row in self.scenario['calendar']:
            phase = 'close' if row['phase'] == 'close_if_due' else row['phase']
            self.calendar[row['turn'], phase].append(row)
        self.evaluations = {(r['check_point'], r['result_state']): r
                            for r in self.scenario['evaluations']}
        self.chara = {}
        for card in self.rules['approved_support_ids']:
            pack = self.rules['support_events'][str(card)]
            self.chara[card] = pack['chara_id']
            chain, random = [], []
            for event in pack['events']:
                event_id = int(event['id'])
                if (card, event_id) in self.events:
                    raise ValueError(f'duplicate GameTora event {card}/{event_id}')
                self.events[card, event_id] = event
                if event['section'] == 'arrows':
                    chain.append(event_id)
                elif event['section'] == 'random' and (card, event_id) != (TUCKER, 1441):
                    random.append(event_id)
            self.chain[card] = tuple(chain)
            self.random[card] = tuple(random)
            groups = defaultdict(list)
            for row in tables.support_by_id[card]['hint_gain_rows_raw']:
                if any(row[k] for k in ('condition_set_id', 'group_id', 'priority')):
                    raise ValueError(f'unsupported conditional TW hint row {row["id"]}')
                groups[row['hint_group']].append((row['hint_gain_type'], row['hint_value_1'],
                                                  row['hint_value_2']))
            self.hint_groups[card] = tuple(tuple(group) for _, group in sorted(groups.items()))


def _data():
    global _index
    tables = _tables()
    if _index is None or _index.tables is not tables:
        _index = _Index(tables)
    return _index


def _deck(game):
    return tuple(int(row['support_card_id']) for row in game._require_card_instances())


def _receipt_key(card, event):
    sid = event.get('story_id')
    if sid:
        return ('story', sid)
    # GameTora repeats a character's same random event across card variants.
    if event['section'] == 'random':
        return ('gametora_random', event['id'])
    return ('support', card, event['id'])


def _pending(game, card, event_id, front=False):
    item = dict(kind=JP_SUPPORT, card=card, event_id=event_id, turn=game.turn)
    if any(row.get('kind') == JP_SUPPORT and row['card'] == card and
           row['event_id'] == event_id for row in game.pending_events):
        return False
    if front:
        game.pending_events.insert(0, item)
    else:
        game.pending_events.append(item)
    return True


def queue_support(game):
    if getattr(game, '_jp_support_turn', 0) >= game.turn:
        return False
    game._jp_support_turn = game.turn
    return _support_roll(game)


def _support_roll(game):
    d = _data()
    if game.done or game.failed or game.final_shop or game.camp or game.turn > d.rates['stop_turn']:
        return False
    deck = _deck(game)
    if any(c not in d.chain for c in deck):
        raise ValueError('support deck outside approved TW event pool')
    seen = getattr(game, '_jp_fired', set())
    ended = getattr(game, '_jp_ended', set())
    winners = []
    for card in deck:
        if card in ended:
            continue
        for event_id in d.chain[card]:
            if _receipt_key(card, d.events[card, event_id]) not in seen:
                if game.rng.random() < d.rates['chain_step_probability']:
                    winners.append((card, event_id))
                break
    if winners:
        return _pending(game, *game.rng.choice(winners))
    if game.rng.random() >= d.rates['random_probability']:
        return False
    pools = [tuple(d.random)]
    if game.rng.random() < d.rates['from_deck_probability']:
        pools.insert(0, deck)
    for pool in pools:
        cards = list(pool)
        game.rng.shuffle(cards)
        for card in cards:
            available = [i for i in d.random[card] if _receipt_key(card, d.events[card, i]) not in seen]
            if available:
                return _pending(game, card, game.rng.choice(available))
    return False


def _available_trainee(game, suffix):
    story = _TRAINEE_BASE + suffix
    return not (('story', story) in getattr(game, '_jp_fired', ())
                or any(p.get('story_id') == story for p in game.pending_events))


def _queue_trainee(game, suffix):
    if not _available_trainee(game, suffix):
        return False
    game.pending_events.append(dict(kind=JP_TRAINEE, story_id=_TRAINEE_BASE + suffix, turn=game.turn))
    return True


def _post_race_support(game):
    d = _data()
    if game.camp or game.turn > d.rates['stop_turn'] or game.rng.random() >= d.rates['post_race_probability']:
        return False
    pools = [tuple(d.chain)]
    if game.rng.random() < d.rates['from_deck_probability']:
        pools.insert(0, _deck(game))
    prefer_chain = game.rng.random() < .80  # Team._SUPPORT_CHAIN_VS_RANDOM, force path only
    seen = getattr(game, '_jp_fired', ())
    for pool in pools:
        for chain in (prefer_chain, not prefer_chain):
            cards = list(pool)
            game.rng.shuffle(cards)
            for card in cards:
                if chain and card in getattr(game, '_jp_ended', ()):
                    continue
                ids = (d.chain if chain else d.random)[card]
                eligible = [i for i in ids if _receipt_key(card, d.events[card, i]) not in seen]
                if eligible:
                    return _pending(game, card, eligible[0] if chain else game.rng.choice(eligible))
    return False


def schedule_trainee(game, phase, *, action=None, occupied=False, partner_outing=False, story_id=None):
    """Pinned Team command coincidence, chapter arrival and winning ending.
    occupied is the caller's completed higher-priority producer (secret, crane,
    extra training or pal); unrelated queued story beats may coexist.
    """
    if game.done or game.failed:
        return False
    if phase == 'condition':
        # Only accept an explicitly reported 719 trigger. The pin supplies its
        # effects and excludes it from recreation; it defines no roll for it.
        if story_id != _TRAINEE_BASE + 719:
            raise ValueError('unknown trainee condition story')
        return _queue_trainee(game, 719)
    if phase == 'arrival':
        for suffix, due in _CHAPTERS.items():
            if due <= game.turn <= due + 2:
                return _queue_trainee(game, suffix)
        return False
    if phase == 'ending':
        won = game.turn == 78 and any(r.get('turn') == 78 and r.get('rank') == 1
                                      for r in game.race_results)
        return won and _queue_trainee(game, 111)
    if phase == 'command' and action is None:
        # The clinic has no training/recreation command_id on this path.
        return False
    if phase != 'command' or type(action) is not int or action not in range(9):
        raise ValueError('invalid JP command event context')
    if getattr(game, '_jp_support_turn', 0) >= game.turn:
        return False
    # Consume the slot on a miss or suppression as well as on a hit.
    game._jp_support_turn = game.turn
    if occupied or game.final_shop:
        return False
    if action == 7:
        return _post_race_support(game)
    if action == 6 and partner_outing:
        return _support_roll(game)
    if action == 6:
        # 3606 merged camp rest/recreation is command_type 3. Camp excludes
        # the crane and ordinary support rolls, not this outing producer.
        if game.rng.random() < .70:
            for suffix in range(702, 707):
                if _queue_trainee(game, suffix):
                    return True
    elif game.rng.random() < .07:
        pool = [s for s in _RANDOM if _available_trainee(game, s)]
        if pool:
            return _queue_trainee(game, game.rng.choice(pool))
    return _support_roll(game)


def _trainee_choices(event, suffix, turn):
    if suffix == 524 and (turn - 1) % 24 >= 12:
        # Preserved second-half rule in extra_events.chrono_random_references.
        return [dict(label=event['choices'][0]['label'], effects=(
            dict(type='stamina', value=5), dict(type='skill_hint', skill_id=203422, value=1)))]
    if suffix == 111:
        # Team._ending_chain serves the winning trainee story under event 6,
        # with its fixed +20 SP even though this GameTora row says +5.
        return [dict(label='', effects=(dict(type='all_stats', value=5),
                                        dict(type='skill_points', value=20)))]
    return event['choices']


def _hint(game, skill_id, level):
    game.add_hint(int(skill_id), int(level))


def _card_hint(game, slot):
    card = _deck(game)[slot]
    groups = _data().hint_groups[card]
    eligible = []
    for group in groups:
        if all(kind == 0 for kind, _, _ in group):
            if len(group) != 1:
                raise ValueError(f'ambiguous skill hint group for {card}')
            name = _skill_key(group[0][1])
            if name in game.skills or game.hints.get(name, 0) >= 5:
                continue
        elif any(kind != 1 or target not in (1, 2, 3, 4, 5, 30) for kind, target, _ in group):
            raise ValueError(f'unsupported hint effect for {card}')
        eligible.append(group)
    if not eligible:
        return
    group = game.rng.choice(eligible)
    stats = [0] * 5
    for kind, target, value in group:
        if kind == 0:
            _hint(game, target, value + game.cards[slot]['hint_lv'])
        elif target == 30:
            game.skill_pt += value
        else:
            stats[target - 1] += value
    if any(stats):
        game.add_stats(stats)


def training_hint(game, participants):
    marked = [i for i in participants if game.hint_marks[i]]
    if marked:
        _card_hint(game, game.rng.choice(marked))
    return True


def ticket_hint(game):
    slots = [i for i, c in enumerate(game.cards) if c['type'] < 5]
    if slots:
        _card_hint(game, game.rng.choice(slots))


def evaluation_hint(game, phase, great):
    row = _evaluation_row(phase, great)
    if row['hint_pool'] == 'deck':
        ticket_hint(game)
    else:
        _hint(game, row['skill_id'], row['hint_level'])


def _evaluation_row(phase, great):
    if type(phase) is not int or not 1 <= phase <= 5 or type(great) is not bool:
        raise ValueError('invalid JP checkpoint result')
    return _data().evaluations[phase, 2 if great else 1]


def settle_evaluation(game, phase, great):
    """Pay the event reward once. The caller owns overflow HP and facility progression."""
    row = _evaluation_row(phase, great)
    if any(r.get('kind') == 'jp_checkpoint_result' and r.get('phase') == phase
           for r in game.event_outcomes):
        return False
    game.add_stats([row['all_stats']] * 5)
    game.skill_pt += row['skill_points']
    evaluation_hint(game, phase, great)
    game.event_outcomes.append(dict(kind='jp_checkpoint_result', event='evaluation', phase=phase,
                                    event_id=row['event_id'], story_id=row['story_id'],
                                    turn=game.turn, great=great, status='settled', source=SOURCE))
    return True


def calendar(game, phase, *, checkpoint_due=False, live_pending=False, camp_ticket_pending=False):
    """Process the S11 calendar at the played/arrived turn supplied by the engine.
    Screen transitions belong to the career state machine. Acknowledgement-only
    stories are recorded without creating a policy decision or drawing randomness.
    """
    if phase not in ('opening', 'arrival', 'close', 'complete'):
        raise ValueError('unknown JP calendar phase')
    emitted = []
    if phase == 'arrival':
        schedule_trainee(game, phase)
    for row in _data().calendar.get((game.turn, phase), ()):
        kind = row['kind']
        if ((kind == 'check_point_open' and not checkpoint_due)
                or (kind == 'live_open' and not live_pending)
                or (kind == 'camp_ticket' and not camp_ticket_pending)
                or (kind == 'trainee_link' and row['chara_id'] != 1133)):
            continue
        if kind == 'link_beat':
            if queue_link(game):
                emitted.append(row['event_id'])
            continue
        if any(r.get('kind') == 'jp_calendar' and r['event_id'] == row['event_id']
               for r in game.event_outcomes):
            continue
        if kind == 'free_tickets':
            effect = _data().scenario['effects'][kind]
            game.ticket = min(effect['cap'], game.ticket + effect['tickets'])
        elif kind == 'camp_ticket':
            # Prior to the late free tickets the island holds one ticket.
            game.ticket = min(1, game.ticket + 1)
            ticket_hint(game)
        game.event_outcomes.append(dict(event=kind, kind='jp_calendar', turn=game.turn,
                                        phase=phase, event_id=row['event_id'],
                                        story_id=row['story_id'], status='settled', source=SOURCE))
        emitted.append(row['event_id'])
    return tuple(emitted)


def queue_link(game):
    if game.turn != 65 or game.island_choice_state != 'unseen':
        return False
    game.pending_events.append(dict(kind=JP_LINK, turn=game.turn))
    game.island_choice_state = 'queued'
    return True


def _link_skill(game, row):
    # Current approved trainee is Chrono Genesis (1133).
    linked = {1133}
    linked.update(_data().chara[card] for card in _deck(game))
    return row['gold_skill_id'] if row['chara_id'] in linked else row['white_skill_id']


def queue_tucker(game, kind, *, stage=None, front=False):
    if TUCKER not in _deck(game):
        return False
    if kind == 'gift':
        if type(stage) is not int or stage < 1:
            raise ValueError('invalid Tucker outing step')
        if not 3 <= game.turn <= 60 or len(game.evaluation_great) >= 5:
            return False
        item = dict(kind=JP_GIFT, turn=game.turn, stage=stage)
        if (any(r.get('kind') == JP_GIFT and r.get('stage') == stage for r in game.event_outcomes)
                or any(r.get('kind') == JP_GIFT and r['stage'] == stage for r in game.pending_events)):
            return False
        game.pending_events.append(item)
        return True
    if kind == 'outing':
        if type(stage) is not int or not 1 <= stage <= 5:
            raise ValueError('unknown Tucker outing')
        event_id = 1444 + stage
    else:
        event_id = {'training': 1440, 'unlock': 1441, 'guidance': 1444,
                    'new_year': 1443, 'first_meeting': 1439, 'ending': 1442}[kind]
    if event_id != 1440 and _receipt_key(TUCKER, _data().events[TUCKER, event_id]) in getattr(game, '_jp_fired', ()):
        return False
    return _pending(game, TUCKER, event_id, front)


def _gift_points(game):
    level = game._require_card_instances()[_deck(game).index(TUCKER)]['level']
    rows = _data().rules['facilities']['tables']['outing_effect']
    return max((r['min_lv'], r['value']) for r in rows
               if r['chara_id'] == _data().chara[TUCKER] and r['min_lv'] <= level)[1]


def _scaled(game, card, rows):
    if card is None:
        yield from rows
        return
    # JP event_engine.boost_effects: the owner's level, positive gains only.
    tables = _data().tables
    level = next((r['level'] for r in game._require_card_instances() if r['support_card_id'] == card),
                 tables.support_by_id[card]['max_level_limit_break_4'])
    panel = tables.panel(card, level)
    for row in rows:
        kind = row['type']
        pct = (panel.get(25, 0) if kind in ('energy', 'max_energy') else
               panel.get(26, 0) if kind in (*STATS, 'all_stats', 'skill_points') else 0)
        if pct and '/' not in str(row.get('value', '')) and int(row.get('value', 0)) > 0:
            row = dict(row, value=int(row['value']) * (100 + pct) // 100)
        yield row


def _public(title, source, choices, kind, event_id):
    automatic = len(choices) == 1
    return dict(title=title, source=source, kind=kind, event_id=event_id, choices=choices,
                automatic=automatic, classification='automatic' if automatic else 'player_choice',
                note='', category={JP_SUPPORT: '支援卡事件', JP_TRAINEE: '角色事件'}.get(kind, '剧本事件'))


def head(game):
    if not game.pending_events:
        return None
    item = game.pending_events[0]
    kind = item.get('kind')
    if kind == JP_LINK:
        rows = _data().scenario['link_choices']
        return _public('トレセン島のススメ', SOURCE, [
            dict(label=str(r['chara_id']), effect=dict(hint=[_skill_key(_link_skill(game, r)), r['level']]))
            for r in rows], kind, 211036)
    if kind == JP_GIFT:
        return _public('タッカーの開拓支援', SOURCE, [
            dict(label='领取开拓点', effect=dict(pt=3, pioneer=_gift_points(game))),
            dict(label='只领技能点', effect=dict(pt=3))], kind, 211075)
    card = item.get('card')
    featured = bond_slot = None
    if kind == JP_SUPPORT:
        data = _data()
        ev = data.events[card, item['event_id']]
        source_choices = ev['choices']
        identity = ev['id']
        featured = data.chara[card]
        bond_slot = next((i for i, c in enumerate(_deck(game)) if data.chara[c] == featured), None)
    elif kind == JP_TRAINEE:
        identity = item['story_id']
        suffix = identity - _TRAINEE_BASE
        ev = _data().trainee[suffix]
        source_choices = _trainee_choices(ev, suffix, item['turn'])
    else:
        return None
    choices = []
    for c in source_choices:
        # Random results stay private through the policy decision.
        fixed = c.get('effects', ()) if not c.get('outcomes') and not c.get('segments') else ()
        direct = {}
        for e in _scaled(game, card, fixed):
            if '/' in str(e.get('value', '')) or e['type'] == 'skill_hint_or':
                continue
            t = e['type']
            if t in STATS or t == 'all_stats':
                gains = direct.setdefault('stats', [0] * 5)
                for i, name in enumerate(STATS):
                    if t in (name, 'all_stats'):
                        gains[i] += int(e['value'])
            elif t == 'skill_hint':
                direct.setdefault('hints', []).append([_skill_key(e['skill_id']), int(e['value'])])
            elif t in ('mood', 'energy', 'max_energy', 'skill_points', 'ntsr'):
                field = {'energy': 'hp', 'max_energy': 'max_hp', 'skill_points': 'pt',
                         'mood': 'mood', 'ntsr': 'boost'}[t]
                direct[field] = int(e['value'])
            elif t == 'condition':
                if e['condition_id'] != 7:
                    direct['condition'] = _CONDITIONS[e['condition_id']]
            elif t == 'bond' and bond_slot is not None and e.get('char_id', featured) == featured:
                direct['bond'] = int(e['value'])
        if len(direct.get('hints', ())) == 1:
            direct['hint'] = direct.pop('hints')[0]
        choices.append(dict(label=c.get('label') or ev['name'], effect=direct))
    result = _public(ev['name'], SOURCE, choices, kind, identity)
    if bond_slot is not None:
        result['card_index'] = bond_slot
    return result


def _effects(choice, rng):
    if choice.get('segments'):
        raise ValueError('unsupported conditional event segment')
    branch = None
    basis = None
    rows = choice.get('effects', ())
    if choice.get('outcomes'):
        outcomes = choice['outcomes']
        raw = choice.get('raw_probs', choice.get('probs'))
        weights = _weights(raw, len(outcomes))
        branch = _draw(rng, weights)
        basis = 'fallback_uniform' if raw is None or None in raw else 'source_weights'
        rows = outcomes[branch]
    result = []
    subdraws = []
    for row in rows:
        if row['type'] == 'skill_hint_or':
            options = row['options']
            index = _draw(rng, _weights(None, len(options)))
            subdraws.append(('hint_option_uniform', index))
            row = dict(options[index], type='skill_hint')
        result.append(row)
    if any('/' in str(e.get('value', '')) for e in result):
        # Slash ranges in one choice share the same branch (e.g. 548).
        which = _draw(rng, (.5, .5))
        subdraws.append(('range_uniform', which))
        result = [dict(e, value=e['value'].split('/')[which]) if '/' in str(e.get('value', ''))
                  else e for e in result]
    return result, branch, basis, subdraws


def _apply(game, card, rows):
    deck = _deck(game)
    charas = _data().chara
    for row in _scaled(game, card, rows):
        t = row['type']
        n = int(row.get('value', 0))
        if t in STATS or t == 'all_stats':
            game.add_stats([n if t == k or t == 'all_stats' else 0 for k in STATS])
        elif t == 'energy':
            game.hp_add(n)
        elif t == 'max_energy':
            game.max_hp = min(120, game.max_hp + n)
        elif t == 'skill_points':
            game.skill_pt = max(0, game.skill_pt + n)
        elif t == 'mood':
            game.mood = max(1, min(5, game.mood + n))
        elif t == 'bond':
            target = row.get('char_id') or charas[card]
            slot = next((i for i, member in enumerate(deck) if charas[member] == target), None)
            if slot is not None:
                game._set_bond(slot, max(0, min(100, game.bonds[slot] + n)))
        elif t == 'condition':
            if row['condition_id'] != 7 or game.rng.random() < .10:
                game._grant_condition(_CONDITIONS[row['condition_id']])
        elif t == 'skill_hint':
            _hint(game, row['skill_id'], n)
        elif t == 'chain_end':
            game.__dict__.setdefault('_jp_ended', set()).add(card)
        elif t == 'ntsr':
            game.boost = [b + n for b in game.boost]
        else:
            raise ValueError(f'unsupported support event effect {t}')


def resolve(game, index, selected_by, *, automatic=False):
    view = head(game)
    if view is None:
        return False
    if automatic != view['automatic'] or type(index) is not int or not 0 <= index < len(view['choices']):
        raise ValueError('invalid JP event decision')
    item = game.pending_events[0]
    if item['turn'] != game.turn:
        raise ValueError('stale JP event')
    record = dict(event=view['title'], kind=item['kind'], turn=game.turn, choice_index=index,
                  selected_by=selected_by, status='settled', source=SOURCE)
    if item['kind'] in (JP_SUPPORT, JP_TRAINEE):
        card = item.get('card')
        if item['kind'] == JP_TRAINEE:
            story = item['story_id']
            suffix = story - _TRAINEE_BASE
            event = _data().trainee[suffix]
            choice = _trainee_choices(event, suffix, item['turn'])[index]
            key = ('story', story)
            event_id = event['id']
        else:
            event_id = item['event_id']
            event = _data().events[card, event_id]
            choice = event['choices'][index]
            story = event.get('story_id')
            key = _receipt_key(card, event)
        seen = game.__dict__.setdefault('_jp_fired', set())
        if key in seen and (card, event_id) != (TUCKER, 1440):
            raise ValueError('JP event already settled')
        rows, branch, basis, subdraws = _effects(choice, game.rng)
        _apply(game, card, rows)
        if (card, event_id) == (TUCKER, 1439):
            game.friend_event = True
        if (card, event_id) == (TUCKER, 1441):
            game.friend_unlocked = True
        seen.add(key)
        record.update(card_id=113301 if card is None else card,
                      event_id=story if card is None else event_id, story_id=story,
                      outcome_index=branch, probability_source=basis, subdraws=subdraws)
        if card is None:
            record['gametora_id'] = event_id
            if suffix == 111:
                record['source'] = 'JP Team._ending_payout_events (won_final)'
            elif suffix == 524 and (item['turn'] - 1) % 24 >= 12:
                from extra_events import CHRONO_RANDOM_REFERENCE_SOURCE
                record['source'] = CHRONO_RANDOM_REFERENCE_SOURCE
        if branch is not None:
            raw = choice.get('raw_probs', choice.get('probs'))
            record['raw_probs'] = list(raw) if raw is not None else [None] * len(choice['outcomes'])
            record['outcome_probability'] = _weights(raw, len(choice['outcomes']))[branch]
    elif item['kind'] == JP_LINK:
        row = _data().scenario['link_choices'][index]
        sid = _link_skill(game, row)
        _hint(game, sid, row['level'])
        game.island_choice_state = 'settled'
        record.update(event_id=211036, story_id=400011023, skill_id=sid)
    else:
        if index == 0:
            game.add_pioneer(_gift_points(game))
        game.skill_pt += _data().scenario['tucker_reward_sp']
        event_id, story_id = _data().scenario['tucker_reward']
        record.update(event_id=event_id, story_id=story_id, stage=item['stage'])
    game.event_outcomes.append(record)
    game.pending_events.pop(0)
    game.log.append(f"事件 {view['title']}：{view['choices'][index]['label']}")
    if not game.pending_events and not game.done and not game.final_shop:
        if game.turn_in_progress:
            game._complete_turn()
        else:
            game.roll_positions()
    return True


def settle_ending(game):
    if game.ending_processed or any(r.get('event') == 'scenario_ending' for r in game.ending_records):
        return False
    if len(game.evaluation_great) != 5 or any(type(x) is not bool for x in game.evaluation_great):
        raise ValueError('ending requires five confirmed evaluation results')
    tier = 'great' if all(game.evaluation_great) else 'good'
    row = _data().scenario['ending_rewards'][tier]
    game.add_stats([row['all_stats']] * 5)
    game.skill_pt += row['skill_points']
    _hint(game, row['skill_id'], row['hint_level'])
    game.ending_records.append(dict(event='scenario_ending', status='settled', applied=True,
                                    rule=tier, source=SOURCE, skill_id=row['skill_id'],
                                    event_id=row['event_id'], story_id=row['story_id']))
    game.ending_processed = True
    return True

