"""Bridge between the offline practice state and the existing preview sources."""

import importlib.util

from practice_room.core import internal


def load_preview(root, filename):
    path = root / 'integrations/legend_autoderby/src/legend_autoderby_island' / filename
    spec = importlib.util.spec_from_file_location('_practice_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def card_effect(card):
    return dict(youQing=card['friendship'], ganJing=card['motivation'], xunLian=card['training'],
                bonus=card['bonus'].copy(), vitalBonus=card.get('wisdom_heal', 0),
                failRateDrop=card.get('fail_drop', 0), vitalCostDrop=card.get('cost_drop', 0))


def ordinary_request(*, turn, stats, caps, growth, counts, hp, max_hp, mood,
                     facilities, branches, bonus_training, bonus_pioneer,
                     cards, positions, bonds, guest_positions, condition_ids, shiny, effect):
    members = [[] for _ in range(5)]
    for i, card in enumerate(cards):
        pos = positions[i]
        if pos not in range(5):
            continue
        # Map the friend to the current type when shiny so camp counts the
        # rainbow; its 0% friendship multiplier still applies.
        typ = pos if card['type'] == 5 and shiny(i) else card['type']
        members[pos].append(dict(person_id=i, kind='support_card' if typ < 5 else 'scenario_card',
                                 card_type=typ, friendship=bonds[i], effect=effect(i)))
    for i, pos in enumerate(guest_positions):
        if pos in range(5):
            members[pos].append(dict(person_id=10 + i, kind='guest'))
    bias = (-4 if '练习上手◎' in condition_ids else -2 if '练习上手' in condition_ids
            else 2 if '练习下手' in condition_ids else 0)
    return dict(schema_version=1, scenario_id='design_your_island', source_kind='synthetic', state=dict(
        turn=turn-1, state_revision=turn, fiveStatus=stats.copy(),
        fiveStatusLimit=[internal(c) for c in caps], fiveStatusBonus=growth.copy(),
        trainLevelCount=counts.copy(), vital=hp, maxVital=max_hp, motivation=mood,
        failureRateBias=bias, mj_facilityLevel=facilities.copy(), mj_facilityJukuren=branches.copy(),
        mj_bonusTrainingEffect=bonus_training, mj_bonusPioneerPt=bonus_pioneer, members=members))


def island_request(ordinary_state, *, turn, racing, camp, ticket, bonus_hint, guest_types,
                   cards, positions, bonds, facilities, guest_positions, shiny, effect, preview_rng):
    # The caller supplies a clone; only training may commit its state.
    state = {key: value for key, value in ordinary_state.items()
             if key not in ('trainLevelCount', 'failureRateBias', 'members')}
    state.update(stage=2, isRacing=bool(racing), mj_ticket=ticket, mj_bonusHint=bonus_hint,
                 mj_guestNum=len(guest_types), mj_guestType=guest_types.copy(), persons=[],
                 personDistribution=[[] for _ in range(5)], mj_islandHouse=[])
    house_candidates = [[], [], []]
    for i, card in enumerate(cards):
        pos = positions[i]
        typ = pos if card['type'] == 5 and shiny(i) else card['type']
        state['persons'].append(dict(personType=2 if typ < 5 else 1, cardType=typ,
                                     friendship=bonds[i], effect=effect(i)))
        if 0 <= pos < 5 and facilities[pos] > 0:
            state['personDistribution'][pos].append(i)
        else:
            house_candidates[0 if card['type'] == 5 else 1].append(i)
    for i, pos in enumerate(guest_positions):
        if 0 <= pos < 5 and facilities[pos] > 0 and len(state['personDistribution'][pos]) < 5:
            state['personDistribution'][pos].append(10 + i)
        else:
            house_candidates[2].append(10 + i)
    # The source model's priority among equal members is a practice approximation.
    if facilities[5] > 0:
        for group in house_candidates:
            preview_rng.shuffle(group)
        state['mj_islandHouse'] = [pid for group in house_candidates for pid in group][:5]
    for row in state['personDistribution']:
        row.extend([-1] * (5 - len(row)))
    return dict(schema_version=1, scenario_id='design_your_island', source_kind='synthetic',
                mode='available_preview', expected_state_revision=turn,
                expected_available=bool(ticket and not camp and not racing), state=state)
