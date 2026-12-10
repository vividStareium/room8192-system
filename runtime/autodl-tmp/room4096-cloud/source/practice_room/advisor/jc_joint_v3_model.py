"""CPU NumPy model for the six offline Japan Cup decisions.

An option supplies id, choice, features and cards. Feature producers own the
meaning of the shared and kind-specific offsets in the 256-wide option vector.
Cards have 80 fields using the fixed jc_joint_v3_state.CARD_INDEX contract.
Position interactions use the five visible physical training positions.
The candidate marker is new_card and the participant marker is candidate_member.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from itertools import chain, groupby, starmap
import json
import math
from numbers import Integral, Real
from operator import is_
import os
from pathlib import Path
import struct
import tempfile
from types import MappingProxyType

import numpy as np


KINDS = ("deck", "turn", "event", "facility", "shop_mid", "shop_final")
FEATURE_DIM = 284
CARD_DIM = 92
MAX_CARDS = 6
_FEATURE_STRUCT = struct.Struct(f"={FEATURE_DIM}d")
_CARD_STRUCT = struct.Struct(f"={CARD_DIM}d")
_IS_FLOAT_TYPE = partial(is_, float)
TOKEN_DIM = 32
POOL_COUNT = 4
SCHEMA = "island-jc-joint-v3"
FEATURE_SCHEMA = "jc-joint-v3-state-256x80"
_POSITION_VISIBLE = 60
_POSITION_ABSENT = 61
DEFAULT_CARD_FIELDS = MappingProxyType(
    {"candidate": 59, "participant": 72, "station": (62, 63, 64, 65, 66)}
)
DEFAULT_TEMPERATURES = MappingProxyType(dict(zip(KINDS, (1.25, 1.0, 0.9, 0.95, 1.1, 0.8))))
_BATCH_OPTIONS = 384


@dataclass(frozen=True)
class JointModel:
    hidden_size: int
    feature_schema: str
    card_fields: MappingProxyType
    params: MappingProxyType


def _index(value, limit, label):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < limit:
        raise ValueError(f"{label} must be an integer in [0, {limit})")
    return int(value)


def _card_fields(fields):
    if not isinstance(fields, Mapping) or set(fields) != set(DEFAULT_CARD_FIELDS):
        raise ValueError("card_fields needs candidate, participant and station")
    station = fields["station"]
    if isinstance(station, Integral):
        station = (station,)
    if not isinstance(station, (list, tuple)) or not station:
        raise ValueError("station needs one or more field indices")
    fields = {
        "candidate": _index(fields["candidate"], CARD_DIM, "candidate"),
        "participant": _index(fields["participant"], CARD_DIM, "participant"),
        "station": tuple(_index(i, CARD_DIM, "station") for i in station),
    }
    if fields != DEFAULT_CARD_FIELDS:
        raise ValueError("card_fields does not match the v3 state feature contract")
    return MappingProxyType(fields)


def _shapes(hidden_size):
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, Integral) or hidden_size not in (128, 256):
        raise ValueError("hidden_size must be 128 or 256")
    return {
        "token_w": (CARD_DIM, TOKEN_DIM),
        "token_b": (TOKEN_DIM,),
        "self_w": (TOKEN_DIM, TOKEN_DIM),
        "peer_w": (TOKEN_DIM, TOKEN_DIM),
        "interaction_b": (TOKEN_DIM,),
        "trunk_w": (FEATURE_DIM + POOL_COUNT * (TOKEN_DIM + 1), hidden_size),
        "trunk_b": (hidden_size,),
        "heads": (len(KINDS), hidden_size),
    }


def _model(hidden_size, feature_schema, card_fields, params):
    for array in params.values():
        if not np.isfinite(array).all():
            raise ValueError("nonfinite model parameters")
        array.setflags(write=False)
    return JointModel(hidden_size, feature_schema, card_fields, MappingProxyType(params))


def initialize(*, seed=0, hidden_size=128, card_fields=DEFAULT_CARD_FIELDS,
               feature_schema=FEATURE_SCHEMA):
    """Initialize float64 weights with a private, seeded CPU RNG."""
    shapes = _shapes(hidden_size)
    if not isinstance(feature_schema, str) or not feature_schema:
        raise ValueError("feature_schema must be a nonempty string")
    fields = _card_fields(card_fields)
    rng = np.random.default_rng(seed)
    params = {}
    for name, shape in shapes.items():
        if len(shape) == 1:
            params[name] = np.zeros(shape)
        else:
            fan_in = shape[-1] if name == "heads" else shape[0]
            params[name] = rng.standard_normal(shape) / math.sqrt(fan_in)
    return _model(int(hidden_size), feature_schema, fields, params)


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be numeric")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{label} is outside its finite range")
    return value


def _array(values, label):
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{label} must contain numbers")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain finite numbers")
    return array


def _phase(kind):
    try:
        return KINDS.index(kind)
    except ValueError:
        raise ValueError(f"unknown decision kind {kind!r}") from None


def _check_options(options):
    if not isinstance(options, (list, tuple)):
        raise ValueError("options must be a sequence")
    ids = []
    for option in options:
        if not isinstance(option, dict) or not {"id", "choice", "features", "cards"} <= option.keys():
            raise ValueError("each option needs id, choice, features and cards")
        ids.append(str(option["id"]))
    if len(set(ids)) != len(ids):
        raise ValueError("option IDs must be unique after str conversion")


def _all_floats(values):
    # Group type identities so a custom metaclass cannot run __eq__ during validation.
    types = groupby(map(type, values), _IS_FLOAT_TYPE)
    return next(types)[0] and next(types, None) is None


def _row_has_width(values, width):
    return (type(values) is list or type(values) is tuple) and len(values) == width


def _generated_card_list(cards):
    return ((type(cards) is list or type(cards) is tuple) and len(cards) <= MAX_CARDS
            and (not cards or (all(_row_has_width(row, CARD_DIM) for row in cards)
                               and _all_floats(chain.from_iterable(cards)))))


def _plain_option(option):
    return type(option) is dict and all(type(key) is str for key in option)


def _pack(model, options, *, compact_cards=False, generated=False):
    generated = generated and (type(options) is list or type(options) is tuple)
    features = np.zeros((len(options), FEATURE_DIM))
    cards = np.zeros((len(options), MAX_CARDS, CARD_DIM))
    present = np.zeros((len(options), MAX_CARDS), dtype=bool)
    packed_lists = {}
    unique = {}
    card_indices = np.empty(len(options), dtype=np.intp) if compact_cards else None
    unchecked_start = 0

    def flush_features(upto):
        nonlocal unchecked_start
        if upto > unchecked_start:
            if not np.isfinite(features[unchecked_start:upto]).all():
                raise ValueError("option features must contain finite numbers")
            unchecked_start = upto

    for row, option in enumerate(options):
        plain = generated and _plain_option(option)
        # A custom key or getter can run user code, so validate prior rows first.
        if generated and (not plain or "features" not in option):
            flush_features(row)
        raw_feat = option["features"]
        # A fallback converter can append rows to the input list during iteration.
        if (generated and row < features.shape[0] and _row_has_width(raw_feat, FEATURE_DIM)
                and _all_floats(raw_feat)):
            _FEATURE_STRUCT.pack_into(features, row * _FEATURE_STRUCT.size, *raw_feat)
        else:
            if generated:
                flush_features(row)
                unchecked_start = row + 1
            feature = _array(raw_feat, "option features")
            if feature.ndim != 1 or feature.size > FEATURE_DIM:
                raise ValueError(f"option features must be a vector of at most {FEATURE_DIM} values")
            features[row, :feature.size] = feature
            if generated:
                plain = _plain_option(option)
        if generated and (not plain or "cards" not in option):
            flush_features(row + 1)
        card_list = option["cards"]
        list_key = id(card_list) if type(card_list) is list else None
        if list_key in packed_lists:
            slot = packed_lists[list_key]
            if compact_cards:
                card_indices[row] = slot
            else:
                cards[row] = cards[slot]
                present[row] = present[slot]
            continue
        # Canonical arithmetic order removes roundoff differences under card permutation.
        if generated and _generated_card_list(card_list):
            ordered = ()
            if card_list:
                tokens = np.empty((len(card_list), CARD_DIM), dtype=np.float64)
                memoryview(tokens).cast("B")[:] = b"".join(starmap(_CARD_STRUCT.pack, card_list))
                if not np.isfinite(tokens).all():
                    flush_features(row + 1)
                    raise ValueError("card tokens must contain finite numbers")
                ordered = tokens
                if len(card_list) > 1:
                    # Compare rows as lists and keep their input order for ties, including signed zeros.
                    rows_cmp = [r if type(r) is list else list(r) for r in card_list]
                    indices = list(range(len(card_list)))
                    order = sorted(indices, key=rows_cmp.__getitem__)
                    if order != indices:
                        ordered = np.ascontiguousarray(tokens[order])
            if compact_cards:
                key = ordered.tobytes() if len(ordered) else b""
        else:
            if generated:
                flush_features(row + 1)
            tokens = _array(card_list, "card tokens")
            if tokens.shape != (0,) and (tokens.ndim != 2 or tokens.shape[1] != CARD_DIM or len(tokens) > MAX_CARDS):
                raise ValueError(f"expected up to {MAX_CARDS} card tokens of width {CARD_DIM}")
            ordered = sorted(tokens.tolist())
            if compact_cards:
                key = np.asarray(ordered, dtype=np.float64).tobytes()
        if compact_cards:
            slot = unique.setdefault(key, len(unique))
            card_indices[row] = slot
        else:
            slot = row
        if list_key is not None:
            packed_lists[list_key] = slot
        if len(ordered) and not present[slot, 0]:
            cards[slot, :len(ordered)] = ordered
            present[slot, :len(ordered)] = True

    if generated:
        flush_features(len(options))
    if compact_cards:
        if len(unique) == len(options):
            card_indices = None
        else:
            cards, present = cards[:len(unique)], present[:len(unique)]

    fields = model.card_fields
    position = cards[:, :, fields["station"]]
    assigned = (present & (cards[:, :, _POSITION_VISIBLE] > 0)
                & (cards[:, :, _POSITION_ABSENT] <= 0) & np.any(position != 0, axis=-1))
    same = (
        np.all(position[:, :, None] == position[:, None, :], axis=-1)
        & assigned[:, :, None] & assigned[:, None, :]
        & ~np.eye(MAX_CARDS, dtype=bool)
    )
    peer_weights = same / np.maximum(same.sum(axis=-1, keepdims=True), 1)
    candidate = present & (cards[:, :, fields["candidate"]] > 0)
    participant = present & (cards[:, :, fields["participant"]] > 0)
    active_peers = np.any(same & (candidate | participant)[:, :, None], axis=1)
    pools = np.stack((present, candidate, participant, active_peers), axis=1)
    counts = pools.sum(axis=-1)
    pool_weights = pools / np.maximum(counts[:, :, None], 1)
    pack = (np.arcsinh(features), np.arcsinh(cards), peer_weights, pool_weights, counts / MAX_CARDS)
    return (pack, card_indices) if compact_cards else pack


def _forward(params, phase, pack):
    features, cards, peer_weights, pool_weights, occupancy = pack
    encoded = np.tanh(cards @ params["token_w"] + params["token_b"])
    peers = peer_weights @ encoded
    interaction = np.tanh(
        encoded @ params["self_w"] + peers @ params["peer_w"] + params["interaction_b"]
    )
    pooled = pool_weights @ (encoded + interaction)
    trunk_in = np.concatenate((features, pooled.reshape(len(features), POOL_COUNT * TOKEN_DIM),
                               occupancy), axis=1)
    hidden = np.tanh(trunk_in @ params["trunk_w"] + params["trunk_b"])
    logits = hidden @ params["heads"][phase]
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite model scores")
    return logits, (cards, peer_weights, pool_weights, encoded, peers, interaction, trunk_in, hidden)


def _backward(params, phase, cache, score_grad, grad):
    cards, peer_weights, pool_weights, encoded, peers, interaction, trunk_in, hidden = cache
    grad["heads"][phase] += score_grad @ hidden
    hidden_grad = score_grad[:, None] * params["heads"][phase] * (1 - hidden ** 2)
    grad["trunk_w"] += trunk_in.T @ hidden_grad
    grad["trunk_b"] += hidden_grad.sum(axis=0)
    trunk_grad = hidden_grad @ params["trunk_w"].T
    pool_grad = trunk_grad[:, FEATURE_DIM:FEATURE_DIM + POOL_COUNT * TOKEN_DIM]
    joined_grad = pool_weights.transpose(0, 2, 1) @ pool_grad.reshape(-1, POOL_COUNT, TOKEN_DIM)
    interaction_grad = joined_grad * (1 - interaction ** 2)
    flat_interaction = interaction_grad.reshape(-1, TOKEN_DIM)
    grad["self_w"] += encoded.reshape(-1, TOKEN_DIM).T @ flat_interaction
    grad["peer_w"] += peers.reshape(-1, TOKEN_DIM).T @ flat_interaction
    grad["interaction_b"] += flat_interaction.sum(axis=0)
    peer_grad = interaction_grad @ params["peer_w"].T
    encoded_grad = (joined_grad + interaction_grad @ params["self_w"].T
                    + peer_weights.transpose(0, 2, 1) @ peer_grad)
    token_grad = (encoded_grad * (1 - encoded ** 2)).reshape(-1, TOKEN_DIM)
    grad["token_w"] += cards.reshape(-1, CARD_DIM).T @ token_grad
    grad["token_b"] += token_grad.sum(axis=0)


def score_options(model, kind, options):
    """Return float logits in input order with one batched forward pass."""
    phase = _phase(kind)
    _check_options(options)
    logits, _ = _forward(model.params, phase, _pack(model, options))
    return logits.tolist()


def rank(model, kind, options):
    return sorted(zip(options, score_options(model, kind, options)),
                  key=lambda row: (-row[1], str(row[0]["id"])))


def _temperature(kind, temperatures):
    if temperatures is None:
        temperatures = DEFAULT_TEMPERATURES
    return _number(temperatures.get(kind, DEFAULT_TEMPERATURES[kind]), "temperature", positive=True)


def _log_probabilities(logits, temperature):
    with np.errstate(over="ignore"):
        scaled = (logits - logits.max()) / temperature
    return scaled - np.log(np.exp(scaled).sum())


def rollout_probabilities(model, kind, options, *, temperatures=None):
    logits = np.asarray(score_options(model, kind, options))
    if not len(logits):
        raise ValueError("a decision needs at least one option")
    return np.exp(_log_probabilities(logits, _temperature(kind, temperatures))).tolist()


def sample_option(model, kind, options, *, rng, temperatures=None):
    """Sample with a NumPy Generator or random.Random and return (option, trace step)."""
    probabilities = rollout_probabilities(model, kind, options, temperatures=temperatures)
    selected = 0
    if len(probabilities) > 1:
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.0
        selected = int(np.searchsorted(cumulative, rng.random(), side="right"))
    step = {
        "kind": kind, "options": options, "selected": selected,
        "temperature": _temperature(kind, temperatures),
        "probabilities": probabilities, "probability": probabilities[selected],
    }
    return options[selected], step


def serialize(model):
    """Return a JSON-compatible checkpoint with explicit feature dimensions."""
    return {
        "schema": SCHEMA, "feature_schema": model.feature_schema, "kinds": list(KINDS),
        "feature_dim": FEATURE_DIM, "card_dim": CARD_DIM, "max_cards": MAX_CARDS,
        "token_dim": TOKEN_DIM, "hidden_size": model.hidden_size,
        "card_fields": {**model.card_fields, "station": list(model.card_fields["station"])},
        "params": {name: array.tolist() for name, array in model.params.items()},
    }


def save_model(model, path):
    """Atomically publish a deterministic UTF-8 JSON checkpoint to an existing directory."""
    path = Path(path)
    contents = json.dumps(serialize(model), allow_nan=False, ensure_ascii=False,
                          sort_keys=True, indent=2) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint key {key!r}")
        result[key] = value
    return result


def load_model(path, *, expected_feature_schema=FEATURE_SCHEMA, expected_card_fields=None,
               expected_hidden_size=None):
    with Path(path).open(encoding="utf-8") as source:
        payload = json.load(source, object_pairs_hook=_unique_keys)
    fixed = {"schema": SCHEMA, "kinds": list(KINDS), "feature_dim": FEATURE_DIM,
             "card_dim": CARD_DIM, "max_cards": MAX_CARDS, "token_dim": TOKEN_DIM}
    if not isinstance(payload, dict) or set(payload) != (
        fixed.keys() | {"feature_schema", "hidden_size", "card_fields", "params"}
    ):
        raise ValueError("invalid checkpoint keys")
    if any(type(payload[key]) is not type(value) or payload[key] != value
           for key, value in fixed.items()):
        raise ValueError("checkpoint schema or dimensions do not match")
    hidden = payload["hidden_size"]
    shapes = _shapes(hidden)
    schema = payload["feature_schema"]
    if not isinstance(schema, str) or not schema:
        raise ValueError("invalid checkpoint feature schema")
    if not isinstance(payload["card_fields"], dict):
        raise ValueError("invalid checkpoint card fields")
    fields = _card_fields(payload["card_fields"])
    if ((expected_feature_schema is not None and schema != expected_feature_schema)
            or (expected_hidden_size is not None and hidden != expected_hidden_size)
            or (expected_card_fields is not None and fields != _card_fields(expected_card_fields))):
        raise ValueError("checkpoint does not match the expected feature contract")
    serialized = payload["params"]
    if not isinstance(serialized, dict) or serialized.keys() != shapes.keys():
        raise ValueError("unexpected checkpoint parameter keys")
    params = {name: _array(serialized[name], name) for name in shapes}
    if any(params[name].shape != shape for name, shape in shapes.items()):
        raise ValueError("checkpoint parameter shape mismatch")
    return _model(hidden, schema, fields, params)


@dataclass(frozen=True)
class _Decision:
    options: list
    selected: int
    temperature: float
    coefficient: float
    recorded: np.ndarray | None = None


def _append(model, buckets, forced, step, coefficient, *, policy=False, temperatures=None):
    kind = step["kind"]
    phase = _phase(kind)
    options = step["options"]
    _check_options(options)
    selected = _index(step["selected"], len(options), "selected")
    temperature = _temperature(kind, temperatures) if policy else 1.0
    recorded = None
    if policy:
        if "temperature" in step:
            actual = _number(step["temperature"], "recorded temperature", positive=True)
            if temperatures is not None and actual != temperature:
                raise ValueError(f"{kind} sampling temperature does not match")
            temperature = actual
        if "probabilities" not in step:
            raise ValueError(f"{kind} trace needs the full sampling probabilities")
        recorded = _array(step["probabilities"], "sampling probabilities")
        if (recorded.shape != (len(options),) or np.any(recorded < 0) or np.any(recorded > 1)
                or not np.isclose(recorded.sum(), 1, rtol=0, atol=1e-12)
                or recorded[selected] <= 0):
            raise ValueError(f"{kind} invalid sampling probabilities")
        if "probability" in step and _number(step["probability"], "sampled probability") != recorded[selected]:
            raise ValueError(f"{kind} selected probability does not match its vector")
    if len(options) == 1:
        _pack(model, options)
        if recorded is not None and recorded[0] != 1.0:
            raise ValueError(f"{kind} forced probability must equal one")
        forced[kind] += 1
        return
    buckets[phase].append(_Decision(options, selected, temperature, coefficient, recorded))


def _examples(model, examples, buckets, forced):
    examples = list(examples)
    multi = sum(len(step["options"]) > 1 for step in examples)
    for step in examples:
        _append(model, buckets, forced, step, 1 / max(multi, 1))


def _chunks(decisions):
    start = size = 0
    for index, decision in enumerate(decisions):
        width = len(decision.options)
        if size and size + width > _BATCH_OPTIONS:
            yield decisions[start:index]
            start = index
            size = 0
        size += width
    if size:
        yield decisions[start:]


def _objective(model, buckets, *, differentiate=False, replay=False):
    params = model.params
    gradient = {name: np.zeros_like(array) for name, array in params.items()} if differentiate else None
    stats = {}
    losses = []
    for phase, decisions in enumerate(buckets):
        kind = KINDS[phase]
        selected_probabilities = []
        for chunk in _chunks(decisions):
            options = list(chain.from_iterable(decision.options for decision in chunk))
            logits, cache = _forward(params, phase, _pack(model, options))
            derivative = np.zeros_like(logits)
            start = 0
            for decision in chunk:
                finish = start + len(decision.options)
                logp = _log_probabilities(logits[start:finish], decision.temperature)
                probs = np.exp(logp)
                selected = decision.selected
                if replay and decision.recorded is not None and (
                    probs[selected] == 0 or
                    not np.allclose(probs, decision.recorded, rtol=1e-8, atol=1e-12) or
                    not np.isclose(probs[selected], decision.recorded[selected], rtol=1e-8, atol=0)
                ):
                    raise ValueError(f"{kind} sampling probabilities do not replay")
                selected_probabilities.append(float(probs[selected]))
                weight = decision.coefficient
                if weight:
                    losses.append(float(-weight * logp[selected]))
                    if differentiate:
                        probs[selected] -= 1
                        derivative[start:finish] = probs * (weight / decision.temperature)
                start = finish
            if differentiate:
                _backward(params, phase, cache, derivative, gradient)
        stats[kind] = {
            "decisions": len(decisions),
            "mean_selected_probability": (math.fsum(selected_probabilities) / len(decisions)
                                          if decisions else None),
        }
    loss = math.fsum(losses)
    if not math.isfinite(loss):
        raise ValueError("nonfinite training objective")
    return loss, stats, gradient


def _norm(arrays):
    return math.hypot(*(float(np.linalg.norm(array)) for array in arrays))


def _step(model, gradient, learning_rate):
    norm = _norm(gradient.values())
    if not math.isfinite(norm):
        raise ValueError("nonfinite training gradient")
    rate = learning_rate / max(norm, 1.0)
    params = {name: old - rate * gradient[name] for name, old in model.params.items()}
    return _model(model.hidden_size, model.feature_schema, model.card_fields, params)


def _report(old, new, before, after, forced):
    delta = {name: value - old.params[name] for name, value in new.params.items()}
    return {
        "loss_before": before[0], "loss_after": after[0],
        "forced_decisions": forced, "before": before[1], "after": after[1],
        "parameter_delta_l2": {
            "token": _norm(delta[name] for name in ("token_w", "token_b")),
            "interaction": _norm(delta[name] for name in ("self_w", "peer_w", "interaction_b")),
            "trunk": _norm(delta[name] for name in ("trunk_w", "trunk_b")),
            "heads": {kind: _norm([delta["heads"][index]]) for index, kind in enumerate(KINDS)},
        },
    }


def behavior_clone(model, examples, *, epochs=1, learning_rate=0.01):
    """Fit selected option indices with untempered cross-entropy.

    Examples are flat {kind, options, selected} records. Forced decisions are
    counted and validated, and contribute no gradient. The input model is immutable.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    rate = _number(learning_rate, "learning_rate", positive=True)
    buckets = [[] for _ in KINDS]
    forced = dict.fromkeys(KINDS, 0)
    _examples(model, examples, buckets, forced)
    before = current = _objective(model, buckets, differentiate=True)
    updated = model
    for index in range(epochs):
        updated = _step(updated, current[2], rate)
        current = _objective(updated, buckets, differentiate=index + 1 < epochs)
    return updated, _report(model, updated, before, current, forced)


def _advantages(returns, groups):
    by_group = {}
    for index, group in enumerate(groups):
        by_group.setdefault(group, []).append(index)
    advantages = [0.0] * len(returns)
    for indices in by_group.values():
        if len(indices) < 2:
            raise ValueError("same-seed policy groups require at least two episodes")
        # Center around a real return first so shared reward offsets cancel.
        offsets = [returns[index] - returns[indices[0]] for index in indices]
        mean = math.fsum(offsets) / len(indices)
        for index, offset in zip(indices, offsets):
            advantages[index] = (offset - mean) * (len(indices) / (len(indices) - 1))
    return advantages


def policy_update(model, traces, returns, *, groups, temperatures=None,
                  auxiliary=(), learning_rate=0.01):
    """Apply one REINFORCE step plus optional selected-index CE examples.

    traces is a sequence of episodes of sample_option records with aligned
    terminal returns (larger is better) and seed groups. Each advantage compares
    a return to the mean of its other same-seed episodes. The gradient uses the
    temperature of the replayed rollout. Auxiliary labels use behavior_clone's
    schema and unit temperature. The report recomputes loss and parameter deltas.
    """
    traces, groups = list(traces), list(groups)
    returns = [_number(value, "terminal return") for value in returns]
    if not len(traces) == len(returns) == len(groups):
        raise ValueError("traces, returns and groups need the same episode count")
    rate = _number(learning_rate, "learning_rate", positive=True)
    advantages = _advantages(returns, groups)
    buckets = [[] for _ in KINDS]
    forced = dict.fromkeys(KINDS, 0)
    for trace, advantage in zip(traces, advantages):
        for step in trace:
            _append(model, buckets, forced, step, advantage / len(traces),
                    policy=True, temperatures=temperatures)
    _examples(model, auxiliary, buckets, forced)
    before = _objective(model, buckets, differentiate=True, replay=True)
    updated = _step(model, before[2], rate)
    after = _objective(updated, buckets)
    report = _report(model, updated, before, after, forced)
    report["advantages"] = advantages
    return updated, report
