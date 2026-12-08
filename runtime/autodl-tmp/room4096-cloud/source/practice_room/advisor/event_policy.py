"""Frozen event advisor. Only the Python standard library is used at inference."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from . import policy as turn_policy

PROJECT = Path(__file__).resolve().parents[2]
V1 = 'a7cf76ee8e6a12c443f6524a25529aa532f6fadef5cc4f281ec58370a71073d5'
SCHEMA = 'island-six-event-visible-v2'
FORMAT = 'six-card-event-conditional-ranker/v2'
BUCKETS, EMBED, HIDDEN, EVENT_BUCKETS = 128, 6, 20, 32
BRANCH_MIX = .35
KINDS = ('direct', 'conditional', 'random', 'unknown_common', 'unknown')
EFFECT_FIELDS = (
    'hp_delta', 'hp_overflow', 'hp_delta_missing', 'max_hp', 'pt', 'mood_delta',
    'stat_gain_sum', 'stat_gain_speed', 'stat_gain_stamina', 'stat_gain_power',
    'stat_gain_guts', 'stat_gain_wisdom', 'stat_gain_at_current_level',
    'unrealized_stat_gain', 'bond_applied', 'bond_below_friendship',
    'marginal_hint_levels', 'already_learned_hint', 'prior_hint_levels',
    'discount_pt', 'known_skill_increment', 'new_hint_count', 'chain_end', 'friend_unlock',
    'pioneer', 'boost', 'guests', 'extra_event', 'unique_gain', 'clear_condition',
    'condition', 'new_condition', 'condition_blocked_by_luck', 'unknown_bond', 'card_event',
)
GLOBAL_FIELDS = ('turn', 'remaining', 'hp', 'max_hp', 'hp_fraction', 'mood', 'skill_pt',
                 'learned_count', 'hint_count', 'condition_count',
                 *(f'stat_{i}' for i in range(5)), *(f'cap_{i}' for i in range(5)),
                 *(f'room_{i}' for i in range(5)))
ACTION_FIELDS = ('effect_known', 'probability_known', 'branch_count', 'reference_count', 'risk_count',
                 *KINDS, *(f'{mode}_{name}' for mode in ('center', 'low', 'high')
                           for name in EFFECT_FIELDS))
DENSE = len(GLOBAL_FIELDS) + len(ACTION_FIELDS)
WIDTH = DENSE + 5 * EMBED + EVENT_BUCKETS


@lru_cache(maxsize=1)
def vocabulary():
    from engine import INHERITED_SKILL_PRICES, OWN_SKILLS, SKILL_REGISTRY, skill_id
    from practice_room.content.user_island import user_island_content
    from practice_room.events.positive_conditions import _IDENTITIES
    names = set(SKILL_REGISTRY) | set(INHERITED_SKILL_PRICES) | set(OWN_SKILLS)
    names.update(s['legacy_name'] for s in user_island_content().skills.values() if s.get('legacy_name'))
    keys = {skill_id(name) for name in names}
    keys.update('condition:' + name for name in (*_IDENTITIES.values(), '练习下手', '夜ふかし気味',
                                                  'なまけ癖', '肌あれ', '太り気味', '片頭痛'))
    return {name: i for i, name in enumerate(sorted(keys))}


def bucket_count():
    return len(vocabulary()) + BUCKETS


def contract():
    from . import event_features
    from practice_room.content.user_island import DEFAULT_DECK
    from practice_room.events.user_support_events import PACK_DIR

    turn_path = PROJECT / 'models/island-six-v1.json'
    if hashlib.sha256(turn_path.read_bytes()).hexdigest() != V1:
        raise ValueError('event advisor requires the frozen six-card V1 turn model')
    if event_features.FEATURE_VERSION != SCHEMA:
        raise ValueError('unsupported event feature version')
    domain = turn_policy.contract()
    packs = {}
    for key, _ in DEFAULT_DECK:
        if key.startswith('support-'):
            path = PACK_DIR / (key.split('-')[1] + '.json')
            packs[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(format=FORMAT, observation=SCHEMA, turn_sha256=V1,
                event_schema_sha256=hashlib.sha256(Path(event_features.__file__).read_bytes()).hexdigest(),
                event_packs=packs, deck=domain['deck'], preset=domain['preset'],
                episode_behavior=domain['episode_behavior'], content_sha256=domain['canonical_content_sha256'],
                global_fields=list(GLOBAL_FIELDS), action_fields=list(ACTION_FIELDS),
                skill_vocabulary_sha256=hashlib.sha256(json.dumps(list(vocabulary())).encode()).hexdigest(),
                known_skill_and_condition_tokens=len(vocabulary()), unknown_buckets=BUCKETS,
                pooling='weighted sum divided by sqrt of positive token count',
                branch_mix=BRANCH_MIX, score_type='relative_preference')


def shapes():
    return dict(embedding=(bucket_count(), EMBED), transform=(HIDDEN, WIDTH), bias=(HIDDEN,),
                skip=(len(ACTION_FIELDS),), teacher=(HIDDEN,), terminal=(HIDDEN + len(ACTION_FIELDS),))


def load_event_model(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(turn_policy.LIMIT_BYTES + 1)
    if len(raw) > turn_policy.LIMIT_BYTES:
        raise ValueError('event model too large')
    try:
        model = json.loads(raw, object_pairs_hook=turn_policy._unique_dict,
                           parse_constant=turn_policy._reject_number)
    except RecursionError as error:
        raise ValueError('invalid event model nesting') from error
    if (type(model) is not dict or set(model) != {'contract', 'training', 'weights'}
            or type(model['training']) is not dict or model['contract'] != contract()):
        raise ValueError('event model domain or format mismatch')
    w = model['weights']
    if type(w) is not dict or set(w) != set(shapes()):
        raise ValueError('unexpected event network parameters')
    for key, shape in shapes().items():
        if len(shape) == 1:
            turn_policy._vector(w[key], shape[0])
        else:
            if type(w[key]) is not list or len(w[key]) != shape[0]:
                raise ValueError('invalid event matrix ' + key)
            for row in w[key]:
                turn_policy._vector(row, shape[1])
    return w


def number(value):
    if type(value) not in (int, float) or not -1e7 <= value <= 1e7:
        raise ValueError('invalid event feature number')
    return float(value)


def five(row):
    if type(row) is not list or len(row) != 5:
        raise ValueError('expected five practice attributes')
    return [number(v) for v in row]


def name_bucket(name, buckets=BUCKETS):
    if type(name) is not str or not 0 < len(name) <= 512:
        raise ValueError('invalid event or skill identity')
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little') % buckets


def bag(weighted_names):
    """All identities contribute. Pooling is independent of the input list order."""
    result = {}
    count = 0
    vocab = vocabulary()
    for name, mass in weighted_names:
        key = vocab.get(name)
        if key is None:
            key = len(vocab) + name_bucket(name)
        if mass > 0:
            result[key] = result.get(key, 0.) + mass
            count += 1
    return {key: value / math.sqrt(max(1, count)) for key, value in result.items()}


def branch_values(effect, state):
    stats = five(state['stats'])
    raw, delta = five(effect['stats']), five(effect['stat_delta'])
    hp = number(effect['hp_delta'])
    bonds = effect['bonds']
    learned = set(state['learned']) | set(state['inherited_learned'])
    hints = state['hints']
    tokens = []
    gain = consumed = prior = discount = increment = fresh = 0.
    for hint in effect['hints']:
        name, level = hint['name'], number(hint['level'])
        owned = name in learned or hint.get('effective_owned') is True
        before = max(number(hints.get(name, 0)), number(state['inherited_hints'].get(name, 0)))
        extra = 0. if owned else max(0., min(5., before + level) - before)
        gain += extra
        consumed += float(owned)
        prior += before / 5
        fresh += float(before == 0 and extra > 0)
        if extra > 0:
            tokens.append((name, extra))
            prior_cost = hint.get('cost_before')
            if prior_cost is None and before == 0 and hint.get('price_status') == 'known':
                prior_cost = hint.get('base_cost')
            if prior_cost is not None and hint.get('cost_after') is not None:
                discount += max(0., number(prior_cost) - number(hint['cost_after']))
            if hint.get('score_increment') is not None:
                increment += number(hint['score_increment'])
    known_bonds = [b for b in bonds if b['delta'] is not None and b['current'] is not None]
    specials = effect['specials']
    condition = effect['condition']
    blocked = ('幸运体质' in state['conditions'] and condition not in state['conditions'] and
               condition in ('练习下手', '夜ふかし気味', 'なまけ癖', '肌あれ', '太り気味', '片頭痛'))
    if condition:
        tokens.append(('condition:' + condition, 1.))
    values = [hp / 25, number(effect['hp_overflow']) / 25,
              hp / 25 * (1 - state['hp'] / max(1, state['max_hp'])),
              number(effect['max_hp_delta']) / 10, number(effect['pt']) / 30,
              number(effect['mood_delta']), sum(delta) / 30, *(v / 20 for v in delta),
              sum(a * b for a, b in zip(stats, delta)) / 40000,
              (sum(raw) - sum(delta)) / 30, sum(number(b['delta']) for b in known_bonds) / 10,
              sum(min(max(0, 80 - number(b['current'])), max(0, number(b['delta']))) for b in known_bonds) / 10,
              gain / 2, consumed, prior, discount / 30, increment / 250, fresh,
              float(bool(specials.get('end_chain'))),
              float(bool(specials.get('unlock') or specials.get('unlock_occurs'))),
              number(specials.get('pioneer', 0)) / 50, number(specials.get('boost', 0)) / 5,
              number(specials.get('guests', 0)) / 5, float(bool(specials.get('extra_event'))),
              number(specials.get('unique_gain', 0)), float(bool(specials.get('clear_known_bad'))),
              float(bool(condition)), float(bool(condition and condition not in state['conditions'])),
              float(blocked), float(len(known_bonds) != len(bonds)), float(bool(specials.get('card_event')))]
    return values, tokens


def encode_rows(obs):
    from practice_room.content.user_island import DEFAULT_DECK

    return _encode_rows(obs, DEFAULT_DECK)


def _encode_rows(obs, deck):
    if type(obs) is not dict or obs.get('version') != SCHEMA or type(obs.get('actions')) is not list:
        raise ValueError('invalid event observation')
    actions = obs['actions']
    if not actions:
        return []
    if len(actions) > 64:
        raise ValueError('too many event options')
    s = obs['state']
    stats, caps = five(s['stats']), five(s['caps'])
    learned, hints = s['learned'], s['hints']
    if type(learned) is not list or type(hints) is not dict or max(len(learned), len(hints)) > 4096:
        raise ValueError('invalid skill state')
    if sorted((c['card_id'], c['level']) for c in s['cards']) != sorted(deck):
        raise ValueError('event observation deck mismatch')
    learned = sorted(set(learned) | set(s['inherited_learned']))
    hints = {k: max(number(hints.get(k, 0)), number(s['inherited_hints'].get(k, 0)))
             for k in hints.keys() | s['inherited_hints'].keys()}
    context_names = learned + ['condition:' + c for c in s['conditions']]
    learned_bag = bag((name, 1.) for name in context_names)
    hinted_bag = bag((name, number(level) / 5) for name, level in hints.items())
    event = name_bucket(obs['event']['id'], EVENT_BUCKETS)
    glob = [number(s['turn']) / 78, number(s['remaining']) / 78,
            number(s['hp']) / 100, number(s['max_hp']) / 100, s['hp'] / max(1, s['max_hp']),
            number(s['mood']) / 5, number(s['skill_pt']) / 1500,
            len(learned) / 25, len(hints) / 40, len(s['conditions']) / 4,
            *(v / 2000 for v in stats), *(v / 2000 for v in caps),
            *((c - v) / 2000 for c, v in zip(caps, stats))]
    rows = []
    seen = set()
    for a in actions:
        idx = a['id']
        if type(idx) is not int or not 0 <= idx < 64 or idx in seen or type(a['selectable']) is not bool:
            raise ValueError('invalid event candidate identity')
        seen.add(idx)
        if not a['selectable']:
            continue
        branches = a['branches']
        if type(branches) is not list or len(branches) > 128:
            raise ValueError('invalid event branch count')
        reference_count = sum(b['reference_only'] for b in branches)
        payouts = [b for b in branches if not b['reference_only']]
        if a['common_effect'] is not None:
            payouts = [dict(effect=a['common_effect'], probability=1.)]
        vectors, candidate_words, probabilities = [], [], []
        for b in payouts:
            vec, skill_words = branch_values(b['effect'], s)
            vectors.append(vec)
            candidate_words.append(skill_words)
            p = b['probability']
            probabilities.append(None if p is None else number(p))
        known = bool(payouts) and all(p is not None and 0 <= p <= 1 for p in probabilities)
        known = known and abs(sum(probabilities) - 1.) < 1e-6
        # Unweighted center describes the visible set when branch chances are
        # unavailable. Low/high and an explicit mask preserve that uncertainty.
        masses = probabilities if known else [1 / len(payouts)] * len(payouts) if payouts else []
        columns = list(zip(*vectors))
        center = [math.sumprod(col, masses) for col in columns]
        if columns:
            numeric = center + [min(col) for col in columns] + [max(col) for col in columns]
        else:
            numeric = [0.] * (3 * len(EFFECT_FIELDS))
        act = [float(a['effect_known']), float(known and reference_count == 0), len(branches) / 5, reference_count / 5, len(a['risks']) / 5,
               *(float(a['kind'] == k) for k in KINDS), *numeric]
        tokens = bag((name, p * mass) for p, words in zip(masses, candidate_words)
                     for name, mass in words)
        rows.append((idx, glob + act, learned_bag, hinted_bag, tokens, event))
    return rows


def _embed(weights, bag_):
    return [sum(weights[k][d] * mass for k, mass in bag_.items()) for d in range(EMBED)]


def rank_event(model, observation):
    """Return legal real option indices ordered by learned relative score."""
    try:
        rows = encode_rows(observation)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError('invalid event observation fields') from error
    return _rank_rows(model, rows)


def _rank_rows(model, rows):
    result = []
    for idx, dense, learned, hints, hints_now, event in rows:
        owned, previous, candidate = [_embed(model['embedding'], v) for v in (learned, hints, hints_now)]
        x = (dense + owned + previous + candidate + [a * b for a, b in zip(owned, candidate)] +
             [a * b for a, b in zip(previous, candidate)] + [float(i == event) for i in range(EVENT_BUCKETS)])
        h = [math.tanh(math.sumprod(row, x) + bias) for row, bias in zip(model['transform'], model['bias'])]
        act = dense[len(GLOBAL_FIELDS):]
        logit = math.sumprod(model['teacher'], h) + math.sumprod(model['skip'], act)
        advantage = math.sumprod(model['terminal'], h + act)
        result.append({'id': idx, 'score': logit + BRANCH_MIX * advantage})
    return sorted(result, key=lambda row: (-row['score'], row['id']))
