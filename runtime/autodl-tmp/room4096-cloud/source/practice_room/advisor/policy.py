"""Standard-library inference for the six-card manual practice advisor.

Scores are relative recommendation logits for the supplied legal candidates.
"""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

FORMAT = 'island-six-card-attention/v1'
FEATURE_VERSION = 'island-six-visible-v1'
CARD_WIDTH = 8
STATE_WIDTH = 24
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
LIMIT_BYTES = 2 * 1024 * 1024


def contract():
    from . import features
    from practice_room.content.user_island import DEFAULT_DECK, USER_PRESET
    from practice_room.core.runtime import resolve_runtime
    from practice_room.unified_config import CURRENT_EPISODE_BEHAVIOR

    if features.FEATURE_VERSION != FEATURE_VERSION:
        raise ValueError('unsupported advisor feature contract')
    fields = [features.GLOBAL_FIELDS, features.CARD_FIELDS, features.ACTION_FIELDS]
    fields_digest = hashlib.sha256(json.dumps(fields, separators=(',', ':')).encode()).hexdigest()
    return dict(fields_sha256=fields_digest, format=FORMAT, feature_version=FEATURE_VERSION,
                dimensions=[features.GLOBAL_DIM, features.CARD_DIM, features.ACTION_DIM],
                preset=USER_PRESET, deck=sorted([key, level] for key, level in DEFAULT_DECK),
                canonical_content_sha256=resolve_runtime(None, USER_PRESET).identity['selected_sha256'],
                episode_behavior=CURRENT_EPISODE_BEHAVIOR, score_type='relative_logit',
                quantile_levels=list(QUANTILES))


def shapes(dimensions):
    g, c, a = dimensions
    h, s = CARD_WIDTH, STATE_WIDTH
    # Matrix rows are output units, shared across card slots and action rows.
    return dict(card=(h, c), card_bias=(h,), query=(h, a), query_bias=(h,),
                global_state=(s, g), action_state=(s, a), member_state=(s, h),
                attended_state=(s, h), state_bias=(s,), behavior=(s,), advantage=(s,),
                quantile=(len(QUANTILES), s), quantile_bias=(len(QUANTILES),),
                return_location=(1,), return_scale=(1,))


def _number(value):
    return type(value) in (float, int) and -1e6 <= value <= 1e6


def _vector(data, length):
    if type(data) is not list or len(data) != length or not all(map(_number, data)):
        raise ValueError('invalid or nonfinite advisor vector')


def validate_obs(obs, dims):
    _validate_obs(obs, dims)


def _validate_obs(obs, dims, deck=None):
    if type(obs) is not dict or set(obs) != {'global', 'cards', 'actions'}:
        raise ValueError('unexpected observation schema')
    _vector(obs['global'], dims[0])
    if type(obs['cards']) is not list or len(obs['cards']) != 6:
        raise ValueError('expected six cards')
    from .features import CARD_FIELDS
    from practice_room.content.user_island import DEFAULT_DECK

    identity_columns = [CARD_FIELDS.index('identity_' + key) for key, _ in DEFAULT_DECK]
    level_column = CARD_FIELDS.index('level')
    deck_seen = set()
    for index, row in enumerate(obs['cards']):
        _vector(row, dims[1])
        bits = [row[i] for i in identity_columns]
        if deck is not None:
            card_id, level = deck[index]
            # Cards absent from V1 training have no learned identity bit. Their
            # real type, level, effects, bond and position remain in the row.
            if (bits != [float(card_id == known_id) for known_id, _ in DEFAULT_DECK]
                    or row[level_column] != level / 50):
                raise ValueError('trusted pool observation deck mismatch')
            continue
        if bits.count(1) != 1 or bits.count(0) != 5:
            raise ValueError('unknown advisor card')
        slot = bits.index(1)
        if slot in deck_seen or row[level_column] != DEFAULT_DECK[slot][1] / 50:
            raise ValueError('card deck or level mismatch')
        deck_seen.add(slot)
    actions = obs['actions']
    if type(actions) is not list or len(actions) > 11:
        raise ValueError('invalid candidate count')
    seen = set()
    for row in actions:
        if type(row) is not dict or set(row) != {'id', 'features', 'members'}:
            raise ValueError('invalid candidate schema')
        action = row['id']
        if type(action) is not int or not 0 <= action <= 10 or action in seen:
            raise ValueError('invalid or repeated action ID')
        seen.add(action)
        _vector(row['features'], dims[2])
        if row['features'][:11] != [float(i == action) for i in range(11)]:
            raise ValueError('candidate identity mismatch')
        members = row['members']
        if (type(members) is not list or len(members) > 6 or
                any(type(i) is not int or not 0 <= i < 6 for i in members) or
                len(set(members)) != len(members)):
            raise ValueError('invalid member indices')


@dataclass(frozen=True)
class Model:
    dimensions: tuple
    weights: dict


def _unique_dict(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate JSON key')
    return row


def load_model(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(LIMIT_BYTES + 1)
    if len(raw) > LIMIT_BYTES:
        raise ValueError('advisor model is too large')
    try:
        payload = json.loads(raw, object_pairs_hook=_unique_dict,
                             parse_constant=_reject_number)
    except RecursionError as error:
        raise ValueError('invalid advisor model nesting') from error
    expected = contract()
    if type(payload) is not dict or set(payload) != {'contract', 'weights', 'training'}:
        raise ValueError('invalid advisor model envelope')
    if payload['contract'] != expected or type(payload['training']) is not dict:
        raise ValueError('advisor contract mismatch')
    dims = tuple(expected['dimensions'])
    weights = payload['weights']
    sizes = shapes(dims)
    if type(weights) is not dict or set(weights) != set(sizes):
        raise ValueError('unexpected advisor weights')
    for key, shape in sizes.items():
        values = weights[key]
        if len(shape) == 1:
            _vector(values, shape[0])
        else:
            if type(values) is not list or len(values) != shape[0]:
                raise ValueError(f'invalid matrix {key}')
            for row in values:
                _vector(row, shape[1])
    if weights['return_scale'][0] <= 0:
        raise ValueError('invalid terminal score scale')
    return Model(dims, weights)


def _reject_number(text):
    raise ValueError(f'invalid JSON number: {text}')


def _linear(matrix, vector):
    return [math.sumprod(row, vector) for row in matrix]


def predict(model, obs):
    validate_obs(obs, model.dimensions)
    return _predict(model, obs)


def _predict_for_deck(model, obs, deck):
    _validate_obs(obs, model.dimensions, deck)
    return _predict(model, obs)


def _predict(model, obs):
    if not obs['actions']:
        return []
    w = model.weights
    keys = [[math.tanh(v + b) for v, b in zip(_linear(w['card'], row), w['card_bias'])]
            for row in obs['cards']]
    base = [v + b for v, b in zip(_linear(w['global_state'], obs['global']), w['state_bias'])]
    rows = []
    for action in obs['actions']:
        a, members = action['features'], action['members']
        query = [math.tanh(v + b) for v, b in zip(_linear(w['query'], a), w['query_bias'])]
        logits = [math.sumprod(query, key) / math.sqrt(CARD_WIDTH) for key in keys]
        maximum = max(logits)
        masses = [math.exp(x - maximum) for x in logits]
        total = sum(masses)
        attention = [sum(m * key[j] for m, key in zip(masses, keys)) / total
                     for j in range(CARD_WIDTH)]
        pooled = [sum(keys[i][j] for i in members) / max(1, len(members))
                  for j in range(CARD_WIDTH)]
        state = [math.tanh(sum(parts)) for parts in
                 zip(base, _linear(w['action_state'], a), _linear(w['member_state'], pooled),
                     _linear(w['attended_state'], attention))]
        score = math.sumprod(state, w['behavior']) + math.sumprod(state, w['advantage'])
        quantiles = sorted(w['return_location'][0] + w['return_scale'][0] * (v + b)
                           for v, b in zip(_linear(w['quantile'], state), w['quantile_bias']))
        rows.append(dict(id=action['id'], score=score, terminal_quantiles=quantiles))
    return sorted(rows, key=lambda row: (-row['score'], row['id']))
