"""S11 cultivation rules. Master rows are indexed once per process, outside Practice.

JP empirical coefficients and TW master provenance are recorded in game_mechanics.
Reference: refs/umamusume_ps (AGPL-3.0), scenarios/pioneer/{formula,impl,master}.
"""
from collections import defaultdict
from functools import cache, lru_cache
from math import ceil, floor, prod

from practice_room.core import displayed, internal

COMMANDS = (101, 105, 102, 103, 106)
TARGETS = (1, 2, 3, 4, 5, 30)
FACILITY_TARGETS = ((1, 3, 30), (2, 4, 30), (2, 3, 30), (1, 3, 4, 30), (1, 5, 30))


@cache
def rules():
    from practice_room.tw_data import get_tw_data
    return Rules(get_tw_data().config['game_mechanics'])


class Rules:
    def __init__(self, config):
        self.config = config
        self.training = config['training']
        self.speed_ids = frozenset(config['unique']['speed_skill_ids'])
        self.failure = config['failure']
        tables = config['facilities']['tables']
        self.state = {}
        self.transitions = defaultdict(list)
        self.effects = defaultdict(list)
        self.shima = defaultdict(dict)
        self.plans = {}
        self.thresholds = defaultdict(list)
        self.evaluations = {}
        self.overflow = {}
        for row in tables['facility_state']:
            state = row['state_id']
            branch = row['facility_lv'] >= 3 and state % 10 == 2
            self.state[row['facility_id'] - 101, row['facility_lv'], branch] = state
        for row in tables['facility_lv_up']:
            self.transitions[row['current_state_id']].append((row['target_state_id'], row['cost']))
        for row in tables['facility_effect']:
            self.effects[row['state_id']].append(tuple(row[k] for k in (
                'effect_type', 'effect_value_1', 'effect_value_2', 'effect_value_3')))
        for row in tables['shima_effect']:
            if row['result_state'] == 2:
                self.shima[row['command_id'], row['required_facility_id']][row['target_type']] = row['effect_value']
        for row in tables['planning']:
            self.plans[row['deck_id'], row['check_point_type']] = row
        for row in tables['gain_training_pt']:
            self.thresholds[row['deck_id'], row['turn_max']].append(row['gain_shima_training_pt'])
        for row in tables['check_point_eff']:
            if row['effect_value_1'] in (0, 9):
                self.evaluations[row['check_point_type'], row['result_state'], row['effect_type']] = row['effect_value_2']
        for row in tables['pioneer_pt_bonus']:
            self.overflow[row['check_point_type']] = row['pt_rate'], row['add_value_max']
        self._board = lru_cache(maxsize=256)(self._board)
        self.home = {}
        for ix, cmd in enumerate(COMMANDS):
            for lv in range(1, 6):
                stats = self.training['base'][str(cmd)][str(lv)]
                energy = (self.training['wit_energy'] if ix == 4 else
                          self.training['speed_lv5_energy'] if ix == 0 and lv == 5 else
                          self.training['energy'][str(lv)])
                self.home[ix, lv] = (tuple(stats.get(str(k), 0) for k in TARGETS[:5]) +
                                     (self.training['base_sp'],), energy)
        self.weights = tuple(tuple(self.training['weights'][str(i)].get(str(k), 0)
                                   for k in TARGETS) for i in range(101, 107))

    def board(self, game):
        return self._board(tuple(game.facilities), tuple(game.branches))

    def _board(self, levels, branches):
        return tuple(tuple(self.effects.get(self.state[i, lv, branches[i]], ()))
                     for i, lv in enumerate(levels))

    def choices(self, game, labels):
        choices = []
        for i, level in enumerate(game.facilities):
            if i in game.selected:
                continue
            state = self.state[i, level, game.branches[i]]
            for target, points in self.transitions.get(state, ()):
                if points % 100:
                    raise ValueError('Facility cost cannot be represented in planning slots')
                cost = points // 100
                if cost + game.plan_used > game.plan_space:
                    continue
                branch = i < 5 and target % 10 == 2
                route = '（熟练）' if branch else '（本能）' if i < 5 else ''
                choices.append(dict(type=i, branch=branch, level=level+1, cost=cost,
                                    label=f'{labels[i]} Lv{level+1}{route} · {cost}格'))
        return choices

    def bounds(self, game):
        phase = game.plan_phase + 1
        row = self.plans[game.tw_deck_type, phase]
        return sorted(self.thresholds[game.tw_deck_type, row['check_point_turn']])


def training_gain(current, limit, base, extra):
    """Return an internal delta matching separate displayed home and bonus lines."""
    cap = displayed(limit)
    start = displayed(current)
    def line(at, amount):
        below = min(amount, max(0, 1200 - at))
        above = amount - below
        return below + (max(1, above // 2) if above else 0)
    below = min(base, max(0, 1200 - start))
    home = max(1, below + (base - below) // 2) if base else 0
    after = min(cap, start + home)
    after = min(cap, after + line(after, extra))
    return internal(after) - current


def sum_effect(rows, kind, periods, target=None):
    return sum(value for typ, period, value, tgt in rows
               if typ == kind and period in periods and (target is None or target == tgt))


def flat_bonus(board, target):
    return sum(sum_effect(rows, 1, (9,), target) for rows in board)


def fail_rate(game, action, level, members, bias):
    cfg = rules().failure
    x = cfg['base_rates'][str(COMMANDS[action])][str(level)] * 0.1
    raw = (100 - game.hp) * (x - game.hp) / 40 if game.hp < x else 0
    reduction = sum(max(0, member['effect']['failRateDrop']) for member in members)
    reduced = min(99, max(0, raw)) * max(0, 1 - reduction / 100)
    return min(99, max(0, ceil(round(reduced, 9)) + bias))


def finalize(state, raw, pct):
    base = [min(100, floor(x + 1e-9)) for x in raw]
    extra = [min(100, floor(b * p / 100 + 1e-9)) for b, p in zip(base, pct)]
    gains = [training_gain(current, limit, b, e) for current, limit, b, e in zip(
        state['fiveStatus'], state['fiveStatusLimit'], base[:5], extra[:5], strict=True)]
    return base, gains + [base[5] + extra[5]]


def ordinary(game):
    r = rules()
    s = game.request()['state']
    board = r.board(game)
    out = []
    for i, members in enumerate(s['members']):
        lv = 5 if game.camp_training else game.counts[i] // 4 + 1
        base, energy = r.home[i, lv]
        pct = game.bonus_training
        if game.camp_training:
            command = 3601+i
            amounts = r.shima[command, 101+i if game.facilities[i] else 0]
            base = [amounts[k] + flat_bonus(board, k) if k in amounts else 0 for k in TARGETS]
            energy = amounts.get(10, r.training['missing_island_energy'])
            pct = sum(sum_effect(rows, 2, (3 if game.ura_stage else 2,), command) for rows in board)
        cards = [m for m in members if 'effect' in m]
        rainbow = [m for m in cards if m['kind']=='support_card' and m['card_type']==i and m['friendship']>=80]
        effects = [m['effect'] for m in cards]
        friendship = prod(1+m['effect']['youQing']/100 for m in rainbow)
        mood = 1 + (game.mood-3)/10 * (1+sum(e['ganJing'] for e in effects)/100)
        multiplier = friendship*mood*(1+sum(e['xunLian'] for e in effects)/100)*(1+0.05*len(members))
        if game.camp_training and game.facilities[5]:
            multiplier *= 1+0.05*len(rainbow)
        raw = [(v+sum(e['bonus'][j] for e in effects))*multiplier*
               (1+s['fiveStatusBonus'][j]/100 if j<5 else 1) if v else 0 for j,v in enumerate(base)]
        lower, values = finalize(s, raw, [pct]*6)
        if energy < 0:
            energy = -floor(-energy*prod(1-e['vitalCostDrop']/100 for e in effects)+1e-9)
        elif i == 4:
            energy += sum(m['effect']['vitalBonus'] for m in rainbow)
        points = development(s, len(members), bool(rainbow), island=False)
        out.append(dict(training_type=i, training_level=lv-1, camp=game.camp_training,
                        trainValueLower=lower, trainValue=values, trainVitalChange=min(game.max_hp-game.hp,max(-game.hp,energy)),
                        failRate=fail_rate(game,i,lv,cards,s['failureRateBias']), trainHeadNum=len(members),
                        trainShiningNum=len(rainbow), mj_trainPioneerPt=points))
    return out


def development(state, count, rainbow, *, island):
    p = rules().training['points']
    if not 2 <= state['turn'] < 60:
        return 0
    n = p['per_island' if island else 'per_training']
    return (p['base']+n*count)*(100+state['mj_bonusPioneerPt']+p['rainbow']*int(rainbow))//100


def ticket_preview(request):
    s = request['state']
    r = rules()
    levels = s['mj_facilityLevel']
    board = r._board(tuple(levels), tuple(s['mj_facilityJukuren']))
    sites = [[p for p in row if p >= 0] for row in s['personDistribution']] + [s['mj_islandHouse']]
    persons = s['persons']
    effects = [[] for _ in sites]
    friends = [[] for _ in sites]
    members = []
    for i, site in enumerate(sites):
        for p in site:
            members.append(dict(person_id=p, position=i))
            if p >= len(persons):
                continue
            e = persons[p]['effect']
            effects[i].append(e)
            if i < 5 and persons[p]['cardType'] == i and persons[p]['friendship'] >= 80:
                friends[i].append(e)
    facilities = sum(map(len, effects[:5]))
    guests = sum(map(len,sites[:5])) - facilities
    house = len(effects[5])
    rainbow = sum(map(len,friends))
    places = sum(bool(x) for x in friends)
    multi = max((v for typ,p,v,n in board[5] if typ==104 and p==0 and n<=places), default=0)
    body = 1+.05*facilities+.02*guests+.01*house
    if levels[5]:
        body *= 1+.05*rainbow
    mood = (s['motivation']-3)/10
    raw, pct = [], []
    for j,k in enumerate(TARGETS):
        base = r.shima[3101,0][k]+flat_bonus(board,k)+sum(e['bonus'][j] for group in effects for e in group)
        train = sum(r.weights[i][j]*sum(e['xunLian'] for e in group) for i,group in enumerate(effects))
        motivation = sum(r.weights[i][j]*sum(e['ganJing'] for e in group) for i,group in enumerate(effects))
        friendship = prod(1+r.weights[i][j]*(prod(1+e['youQing']/100 for e in group)-1)
                          for i,group in enumerate(friends))
        growth = 1+s['fiveStatusBonus'][j]/100 if j<5 else 1
        raw.append(base*body*growth*(1+train/100)*(1+mood*(1+motivation/100))*friendship)
        pct.append(multi+sum_effect(board[5],2,(0,))+sum(sum_effect(board[i],2,(0,))
                   for i,targets in enumerate(FACILITY_TARGETS) if k in targets))
    lower, gains = finalize(s, raw, pct)
    return dict(mj_islandValueLower=lower, mj_islandValue=gains,
                mj_islandPioneerPt=development(s, len(members), bool(rainbow), island=True),
                mj_islandFriendCount=rainbow,mj_islandFriendPositions=places,members=members,
                excluded_nonparticipants=[],supportAtFacility=facilities,guestAtFacility=guests,
                supportAtHouse=house,friendPositionBonus=multi)



def island_training_preview(request):
    """Adapter for the room encoder's fixed-participant request and status protocol."""
    s = request['state']
    available = bool(s['stage'] == 2 and s['mj_ticket'] and not s['isRacing'] and
                     s['turn'] + 1 not in rules().config['calendar']['summer_turns'] and s['turn'] < 72)
    if not available:
        return dict(status='unavailable', available=False, model=None)
    return dict(status='source_equivalent_TW_unverified', available=True,
                model=ticket_preview(request), source='jp_pioneer_tw_master')


def unique_slots(instance):
    if instance:
        raw = rules().config['unique']['cards'][str(instance['support_card_id'])]
        if raw and instance['level'] >= raw['lv']:
            for slot in range(2):
                kind = raw[f'type_{slot}']
                if kind:
                    key = f'value_{slot}'
                    yield kind, (raw[key], *(raw[f'{key}_{j}'] for j in range(1, 5)))


def card_effect(game, instances, i, island):
    from practice_room.adapters import card_effect as from_panel
    effect = from_panel(game.cards[i])
    if not instances:
        return effect
    adds = []
    for kind, (a,b,c,d,e) in unique_slots(instances[i]):
        if kind == 101 and game.bonds[i] >= a:
            adds.extend(((b,c),(d,e)))
        # Pinned S11 training does not apply type 113's conditional motivation.
        elif kind == 113 and a != 2:
            pos = game.positions[i]
            if (pos >= 0 and (not island or game.facilities[pos]) and
                    any(at==pos and game.shiny(j) for j,at in enumerate(game.positions))):
                adds.append((a,b))
        elif kind == 116:
            from skill_prices import tw_skill_id
            if a != 1:
                raise ValueError(f'Unknown owned-skill category {a}')
            learned = {tw_skill_id(name) for name in game.skills}
            adds.append((b,c*min(d,len(learned.intersection(rules().speed_ids)))))
        elif kind == 120 and game.bonds[i] >= b:
            counts = [0]*6
            for card in game.cards:
                counts[card['type']] += 1
            for j,count in enumerate(counts):
                effect['bonus'][j] += min(d,c*count)
    for typ,n in adds:
        if typ in (3,4,5,6,7,30):
            effect['bonus'][typ-3 if typ!=30 else 5] += n
        elif typ in (1,2,8,27,28,31):
            field = {1:'youQing',2:'ganJing',8:'xunLian',27:'failRateDrop',28:'vitalCostDrop',31:'vitalBonus'}[typ]
            effect[field] += n
        elif typ:
            raise ValueError(f'Unsupported conditional training effect {typ}')
    return effect


def shared_specialty(game, slot):
    instance = game._require_card_instances()[slot]
    return sum(v[1] for kind,v in unique_slots(instance) if kind==122 and v[0]==19)


def zero_chances(game, participants):
    instances = game._require_card_instances()
    if not instances:
        return ()
    zero_type = rules().failure['zero_proc_type']
    return [v[0] for i in participants for kind,v in unique_slots(instances[i]) if kind==zero_type]


def hint_marks(game):
    board = rules().board(game)
    period = 3 if game.ura_stage else 2 if game.camp else 0
    marks = []
    for card,pos in zip(game.cards,game.positions):
        if pos < 0 or card['type'] == 5:
            marks.append(False)
            continue
        force = period and any(t==101 and p==period and k==3601+pos for t,p,v,k in board[pos])
        bonus = game.bonus_hint + sum_effect(board[5],204,(9,))
        if period:
            bonus += sum_effect(board[pos],204,(period,),3601+pos)
        # JP measured per-placed-card 7% (Team._skill_hint_chance).
        probability = min(1, .07*(1+card['hint_rate']/100)*(1+bonus/100))
        marks.append(bool(force) or game.rng.random()<probability)
    return marks


def ticket_request(game, rng):
    # Deck slots precede homeless islanders. The sixth slot is the rental.
    sites = [[] for _ in range(5)]
    cards, guests, away = [], [], []
    instances = game._require_card_instances()
    persons = []
    for i, pos in enumerate(game.positions):
        persons.append(dict(personType=2 if game.cards[i]['type']<5 else 1,
                            cardType=game.cards[i]['type'], friendship=game.bonds[i],
                            effect=card_effect(game,instances,i,True)))
        if pos>=0 and game.facilities[pos]:
            sites[pos].append(i)
        else:
            cards.append(i)
    for j,pos in enumerate(game.guest_positions):
        if pos>=0 and game.facilities[pos]:
            sites[pos].append(10+j)
        else:
            (away if pos<0 else guests).append(10+j)
    house = []
    if game.facilities[5]:
        cap = rules().config['placement']['beach_cap']
        if len(cards)>cap:
            keep = [i for i in cards if i==5 or game.cards[i]['type']==5]
            rest = [i for i in cards if i not in keep]
            rng.shuffle(rest)
            cards = (keep+rest)[:cap]
        house.extend(cards)
        for pool in (guests,away):
            rng.shuffle(pool)
            house.extend(pool[:cap-len(house)])
    state = game.request()['state']
    for key in ('trainLevelCount','failureRateBias','members'):
        del state[key]
    state.update(stage=2,isRacing=bool(game.goal),mj_ticket=game.ticket,mj_bonusHint=game.bonus_hint,
                 mj_guestNum=len(game.guest_types),mj_guestType=game.guest_types.copy(),persons=persons,
                 personDistribution=[row+[-1]*(5-len(row)) for row in sites],mj_islandHouse=sorted(house))
    return dict(schema_version=1,scenario_id='design_your_island',source_kind='synthetic',mode='available_preview',
                expected_state_revision=game.turn, expected_available=bool(game.ticket and not game.camp_training and not game.goal),
                state=state)


def rest(rng):
    roll = rng.randrange(1000)
    total = 0
    for row in rules().config['rest']['outcomes']:
        total += round(1000*row['probability'])
        if roll<total:
            return row['energy'], row['night_owl'], f"{row['probability']:.1%}"
    raise ValueError('Invalid rest probability mass')


def injury(action, worst):
    """Unresolved JP failure choices, including public odds and possible stat losses."""
    from itertools import combinations
    if type(action) is not int or action not in range(5) or type(worst) is not bool:
        raise ValueError('invalid injury identity')
    outcomes = rules().failure['outcomes']
    severity = 'worst' if worst else 'normal'
    choices = []
    for side, label in (('top', '上选项'), ('bottom', '下选项')):
        rule = outcomes[f'{severity}_{side}']
        perfect = rule.get('perfect_probability', 0)
        branches = []
        if perfect:
            # The enclosing branch already accounts for the full JP probability.
            # Supplying a deterministic conditional effect prevents the legacy
            # positive-condition feature encoder from applying another 10% roll.
            branches.append(dict(label='练习上手', probability=perfect,
                effect=dict(hp=rule.get('perfect_energy', 0),
                            random_condition=dict(name='练习上手', probability=1.0))))
        loss = rule.get('otherwise', rule)
        others = tuple(i for i in range(5) if i != action)
        patterns = tuple(combinations(others, loss.get('other_count', 0)))
        for pattern in patterns:
            stats = [0] * 5
            stats[action] = loss['trained']
            for i in pattern:
                stats[i] = loss['other_delta']
            poor = loss['poor_probability']
            for condition, chance in ((False, 1 - poor), (True, poor)):
                if chance == 0:
                    continue
                effect = dict(stats=stats.copy(), mood=loss['mood'], hp=loss['energy'])
                if condition:
                    effect['condition'] = '练习下手'
                branches.append(dict(label='练习下手' if condition else '受伤',
                                     probability=(1 - perfect) * chance / len(patterns), effect=effect))
        choices.append(dict(label=label, effect={}, outcome_kind='random', outcomes=branches))
    return dict(title='不要勉强' if worst else '要保重', kind='training_injury',
                event_id=7015 if worst else 7014, story_id=501133714 if worst else 501133713,
                classification='player_choice', automatic=False, category='训练失败',
                source='JP single_mode_events.resolve_failure', trained=action, worst=worst, choices=choices)


def resolve_injury(game, index, selected_by, automatic):
    if automatic or type(index) is not int or index not in (0,1):
        raise ValueError('Training injury requires one of two choices')
    item = game.pending_events[0]
    key = ('worst' if item['worst'] else 'normal') + ('_bottom' if index else '_top')
    rule = rules().failure['outcomes'][key]
    if index and game.rng.random() < rule['perfect_probability']:
        game.hp_add(rule.get('perfect_energy',0))
        game._grant_condition('练习上手')
        result = 'practice_perfect'
    else:
        effect = rule['otherwise'] if index else rule
        game.hp_add(effect['energy'])
        game.mood = max(1,game.mood+effect['mood'])
        losses = [0]*5
        trained = item['trained']
        losses[trained] = effect['trained']
        if effect.get('other_count'):
            for j in game.rng.sample([i for i in range(5) if i!=trained],effect['other_count']):
                losses[j] = effect['other_delta']
        game.add_stats(losses)
        chance = effect['poor_probability']
        if chance==1 or game.rng.random()<chance:
            game._grant_condition('练习下手')
        result = key
    game.event_outcomes.append(dict(event=item['title'],turn=game.turn,kind='training_injury',
                                    result=result,choice_index=index,selected_by=selected_by))
    game.pending_events.pop(0)
    if not game.pending_events and game.turn_in_progress:
        game._complete_turn()


def queue_extra_training(game, action):
    """Team._EXTRA_TRAINING_CHANCE and event_engine.seasonal_event (S11)."""
    if game.rng.random() >= 0.06:
        return False
    gains = [0] * 5
    gains[action] = 5
    game.pending_events.append(dict(kind='jp_extra_training', turn=game.turn, training_action=action,
        story_id=501133715, title='追加の自主トレ', category='训练后事件',
        source='JP event_engine.seasonal_event', classification='player_choice', automatic=False,
        choices=[dict(label='追加训练', effect=dict(hp=-5, stats=gains)),
                 dict(label='休息', effect=dict(hp=5))]))
    return True


def resolve_extra_training(game, index, selected_by, automatic):
    item = game.pending_events[0]
    if automatic or type(index) is not int or index not in (0, 1) or item['turn'] != game.turn:
        raise ValueError('invalid extra training choice')
    cured = None
    if index == 0:
        action = item['training_action']
        game.add_stats([5 if i == action else 0 for i in range(5)])
        game.hp_add(-5)
        # JP cure_one_negative removes the lowest condition ID on the cure branch.
        if game.rng.random() < 0.20:
            cured = cure_one_negative(game)
    else:
        game.hp_add(5)
    game.event_outcomes.append(dict(kind=item['kind'], event=item['title'], story_id=item['story_id'],
                                    turn=game.turn, choice_index=index, selected_by=selected_by,
                                    status='settled', cured=cured))
    game.pending_events.pop(0)
    if not game.pending_events and game.turn_in_progress:
        game._complete_turn()


def cure_one_negative(game):
    # JP handlers.conditions.cure_one_negative uses the lowest eligible ID.
    names = ('夜ふかし気味', 'なまけ癖', '肌あれ', '太り気味', '片頭痛', '练习下手', '不調')
    for name in names:
        matches = {c for c in game.conditions if game._condition_identity(c) == name}
        if matches:
            game.conditions.difference_update(matches)
            game._preview_cache = None
            return name
    return None


def crane_offered(game):
    # JP Team._crane_available and _CRANE_CHANCE. minigame_end supplies the
    # actual tier; the offline policy has no claw-machine result to settle.
    if game.turn < 25 or game.crane_game_queued or game.rng.random() >= 0.235:
        return False
    game.crane_game_queued = True
    game.event_outcomes.append(dict(kind='jp_crane_offer', event='クレーンゲーム',
                                    turn=game.turn, story_id=501133726, event_id=6002,
                                    status='minigame_result_unavailable', applied=False))
    return True


_ACUPUNCTURE_LABELS = ('增强体质', '学习回复技能', '强化体力', '提升魅力', '谢绝施针')
_ACUPUNCTURE_SUCCESS = (.30, .45, .70, .85)


def acupuncture_choices():
    # The existing observation fields cover numerical gains and new conditions.
    # Use branch labels for earned skills and curing one status.
    outcomes = (
        ('成功', dict(stats=[20] * 5), dict(stats=[-15] * 5, mood=-2, condition='夜ふかし気味')),
        ('成功，获得尚未习得的弯道回复○和直线回复', {}, dict(hp=-20, mood=-2)),
        ('成功，解除一个负面状态（如有）', dict(max_hp=12, hp=40), dict(hp=-20, mood=-2, condition='练习下手')),
        ('成功', dict(hp=20, mood=1, condition='爱娇'), dict(hp=-10, mood=-1, condition='练习下手')),
    )
    choices = []
    for label, chance, (success_label, success, failure) in zip(
            _ACUPUNCTURE_LABELS[:-1], _ACUPUNCTURE_SUCCESS, outcomes, strict=True):
        choices.append(dict(label=label, effect={}, outcome_kind='random', outcomes=[
            dict(label=success_label, probability=chance, effect=success),
            dict(label='失败', probability=1 - chance, effect=failure),
        ]))
    choices.append(dict(label=_ACUPUNCTURE_LABELS[4], effect=dict(hp=10)))
    return choices


def queue_acupuncture(game):
    if 501133720 in game.seen_random_events or game.rng.random() >= 1 / 400:
        return False
    game.seen_random_events.add(501133720)
    game.pending_events.append(dict(kind='jp_acupuncture', turn=game.turn, story_id=501133720,
        title='安心～竹針師、参☆上', source='JP event_engine._acupuncture_event',
        category='训练后事件', automatic=False, classification='player_choice',
        choices=[dict(label=label, effect={}) for label in _ACUPUNCTURE_LABELS]))
    return True


def resolve_acupuncture(game, index, selected_by, automatic):
    item = game.pending_events[0]
    if automatic or type(index) is not int or index not in range(5) or item['turn'] != game.turn:
        raise ValueError('invalid acupuncture choice')
    success = index == 4 or game.rng.random() < _ACUPUNCTURE_SUCCESS[index]
    if index == 0:
        game.add_stats([20 if success else -15] * 5)
        if not success:
            game.mood = max(1, game.mood - 2)
            game._grant_condition('夜ふかし気味')
    elif index == 1 and success:
        from skill_prices import tw_skill_id
        owned = {tw_skill_id(k, inherited=k in game.inherited_learned) for k in game.skills}
        game.skills.extend(str(sid) for sid in (200352, 200382) if sid not in owned)
        game._invalidate_skill_training_preview()
    elif index in (1, 2) and not success:
        game.hp_add(-20)
        game.mood = max(1, game.mood - 2)
        if index == 2:
            game._grant_condition('练习下手')
    elif index == 2:
        game.max_hp = min(120, game.max_hp + 12)
        game.hp_add(40)
        cure_one_negative(game)
    elif index == 3:
        game.hp_add(20 if success else -10)
        game.mood = min(5, max(1, game.mood + (1 if success else -1)))
        game._grant_condition('爱娇' if success else '练习下手')
    else:
        game.hp_add(10)
    game.event_outcomes.append(dict(kind=item['kind'], event=item['title'], story_id=item['story_id'],
                                    turn=game.turn, choice_index=index, selected_by=selected_by,
                                    status='settled', success=success))
    game._preview_cache = None
    game.pending_events.pop(0)
    if not game.pending_events and game.turn_in_progress:
        game._complete_turn()
