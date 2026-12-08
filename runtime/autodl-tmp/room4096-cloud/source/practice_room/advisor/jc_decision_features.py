"""deep4096_context decision observations, version 1.

Each option carries 32 binary64 numbers in the order below. Identity blocks
are four stable signed binary fractions from a UTF-8 BLAKE2b fingerprint.
Missing identities yield four zeros. Counts and resource fields name their
divisors; flags are 0/1. An unverified family or chain ordinal has a zero mask.
Event hints describe visible possible payouts, never a sampled outcome.
Shop peers are the other executable purchases at the *current* quote.
"""
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from hashlib import blake2b
from struct import unpack

from engine import INHERITED_SKILL_PRICES, SKILL_REGISTRY, skill_ancestors, skill_id
from . import event_features, jc_joint_v3_state

ARCHITECTURE = 'deep4096_context'
SCHEMA = 'jc-decision-observations/v1'
FEATURE_DIM = 32


def _id_fields(name):
    return tuple(f'{name}_{i}' for i in range(4))


EVENT_FIELDS = (
    *_id_fields('event_id'), *_id_fields('option_label'), *_id_fields('source_card'),
    'source_card_known', 'chain_ordinal_known', 'chain_ordinal_one_based_div8',
    'choice_index_div64', 'visible_choices_div64', 'direct', 'conditional_known',
    'conditional_unknown', 'random_known', 'random_unknown', 'unknown_or_common',
    'reference_branches_present', 'possible_hints_div8', 'owned_hints_div8',
    'previously_hinted_div8', 'hint_at_cap_div8', 'inherited_hints_div8',
    'ambiguous_hints_div8', 'hints_with_owned_prerequisite_div8', 'new_to_hint_panel_div8',
)
SHOP_FIELDS = (
    *_id_fields('skill_id'), *_id_fields('prerequisite_family_root'), *_id_fields('direct_parent'),
    'final_shop', 'buy', 'points_before_div2500', 'cost_over_points_before',
    'points_left_div2500', 'peers_within_remaining_points_div64',
    'same_family_owned_div8', 'same_family_buyable_peers_div8', 'same_family_other_hints_div8',
    'owned_ancestors_div8', 'buyable_ancestors_div8', 'hinted_ancestors_div8',
    'hinted_descendants_div8', 'max_descendant_hint_div5', 'parent_explicitly_owned',
    'parent_hinted', 'explicit_hint', 'inherited_hint', 'family_known', 'ancestor_count_div8',
)
FEATURE_FIELDS = {'event': EVENT_FIELDS, 'shop_mid': SHOP_FIELDS, 'shop_final': SHOP_FIELDS}


@lru_cache(maxsize=2048)
def _identity(name):
    if not name:
        return (0.,) * 4
    digest = blake2b(name.encode('utf-8'), digest_size=8, person=b'jc-ctx-v1').digest()
    return tuple((word - 32768) / 32768 for word in unpack('>4H', digest))


def _hint_levels(game):
    levels = {}
    for panel in (game.hints, game.inherited_hints):
        for name, level in panel.items():
            key = skill_id(name)
            if level > 0:
                levels[key] = max(levels.get(key, 0), level)
    return levels


def _event_vectors(game, options):
    head = game._event_view()
    source = event_features._identity(game, head, event_features._owner(game, head))
    ref = head.get('legacy_card_candidate') or {}
    ordinal = ref.get('ordinal') if ref.get('kind') in ('chain', 'pack_chain') else None
    chain_known = type(ordinal) is int and ordinal >= 0
    levels = _hint_levels(game)
    owned = {skill_id(name) for name in (*game.skills, *game.inherited_learned)}
    for name in tuple(owned):
        owned.update(skill_ancestors(name))
    dense = jc_joint_v3_state.FEATURE_FIELDS['event']
    prob_i, reference_i = dense.index('probability_known'), dense.index('reference_count')
    random_i = dense.index('random')
    for option in options:
        idx = option['choice']
        choice = head['choices'][idx]
        kind, rows = event_features._sources(game, head, idx, choice, [])
        if kind in ('unknown', 'unknown_common'):
            # Match encode_event's common_effect and Practice.choose_event:
            # start from the base, then overlay only identical whole fields.
            common = dict(choice['effect'])
            alternatives = [row['effect'] for row in choice.get('outcomes', ())]
            if kind == 'unknown_common' and alternatives:
                common.update({key: value for key, value in alternatives[0].items()
                               if all(key in alt and alt[key] == value for alt in alternatives[1:])})
            effects = [common]
        else:
            effects = [effect for _, p, effect in rows
                       if p != 0 and (kind != 'conditional' or p is not None)]
        hints = {skill_id(name) for effect in effects
                 for name, level in ([effect['hint']] if 'hint' in effect else []) + list(effect.get('hints', ()))
                 if level > 0}
        known = bool(option['features'][prob_i])
        random = bool(option['features'][random_i])
        yield (
            *_identity(source['id']), *_identity(choice['label']), *_identity(source['card_id']),
            bool(source['card_id']), chain_known, (ordinal + 1) / 8 if chain_known else 0.,
            idx / 64, len(head['choices']) / 64, kind == 'direct' and not random,
            kind == 'conditional' and known, kind == 'conditional' and not known,
            random and known, random and not known, kind in ('unknown', 'unknown_common'),
            option['features'][reference_i] > 0, len(hints) / 8, len(hints & owned) / 8,
            len(hints & levels.keys()) / 8, sum(levels.get(n, 0) >= 5 for n in hints) / 8,
            len(hints & game.inherited_hints.keys()) / 8, len(hints & game.inherited_hint_conflicts) / 8,
            sum(any(p in owned for p in skill_ancestors(n)) for n in hints) / 8,
            len(hints - levels.keys()) / 8,
        )


def _shop_vectors(game, kind, options):
    points = game.skill_pt
    owned = {skill_id(n) for n in (*game.skills, *game.inherited_learned)}
    levels = _hint_levels(game)
    prices = {r['choice']['name']: r['choice']['cost'] for r in options if r['choice']['action'] == 'buy'}
    costs = sorted(prices.values())
    chains, roots = {}, {}
    for name in owned | levels.keys() | prices.keys():
        if name in game.inherited_hint_conflicts:
            continue
        if name in game.inherited_hints and name in INHERITED_SKILL_PRICES and name not in SKILL_REGISTRY:
            parent = INHERITED_SKILL_PRICES[name]['prerequisite']
            chain = (parent, *skill_ancestors(parent)) if parent else ()
        elif name in SKILL_REGISTRY:
            chain = tuple(skill_ancestors(name))
        else:
            continue
        chains[name] = chain
        roots[name] = chain[-1] if chain else name
    owned_families, buyable_families, hinted_families = (
        Counter(roots[n] for n in names if n in roots) for names in (owned, prices, levels))
    descendant_count, descendant_max = Counter(), Counter()
    for name, level in levels.items():
        for ancestor in chains.get(name, ()):
            descendant_count[ancestor] += 1
            descendant_max[ancestor] = max(descendant_max[ancestor], level)
    for option in options:
        choice = option['choice']
        name, cost = choice['name'], choice['cost']
        buy = choice['action'] == 'buy'
        root = roots.get(name)
        chain = chains.get(name, ())
        parent = chain[0] if chain else None
        left = points - cost
        peers = bisect_right(costs, left) - int(buy and cost <= left)
        yield (
            *_identity(name), *_identity(root), *_identity(parent),
            kind == 'shop_final', buy, points / 2500, cost / max(1, points), left / 2500,
            peers / 64, owned_families[root] / 8,
            (buyable_families[root] - int(bool(root) and buy)) / 8,
            (hinted_families[root] - int(bool(root) and name in levels)) / 8,
            sum(n in owned for n in chain) / 8, sum(n in prices for n in chain) / 8,
            sum(n in levels for n in chain) / 8, descendant_count[name] / 8, descendant_max[name] / 5,
            parent in owned, parent in levels, name in levels, name in game.inherited_hints,
            root is not None, len(chain) / 8,
        )


def with_decision_features(game, kind, options):
    """Return new option dictionaries; all original option fields retain their values."""
    if kind not in FEATURE_FIELDS:
        return options
    vectors = _event_vectors(game, options) if kind == 'event' else _shop_vectors(game, kind, options)
    return [dict(option, decision_features=list(map(float, vector)))
            for option, vector in zip(options, vectors, strict=True)]
