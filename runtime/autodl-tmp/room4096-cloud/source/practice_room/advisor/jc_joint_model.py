"""Candidate scoring for the joint Japan Cup policy. Inference uses only stdlib."""

from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
import random


KINDS = ("deck", "turn", "event", "facility", "shop_mid", "shop_final")
SCHEMA = "jc-joint-mlp/v1"
INFERENCE_VERSION = "jc-joint-inference/v1"
FEATURE_VERSION = "jc-joint-actions/v1"
FEATURE_CLIP = 8.0


@dataclass(frozen=True)
class _Phase:
    center: tuple
    scale: tuple
    bias: tuple
    output: tuple


@dataclass(frozen=True)
class JointModel:
    shared_weight: tuple
    shared_bias: tuple
    phases: dict
    prior_weight: float
    feature_version: str
    metadata: dict

    @property
    def dimensions(self):
        return {kind: len(phase.center) for kind, phase in self.phases.items()}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _vector(values, size, label):
    try:
        result = tuple(_number(value, label) for value in values)
    except TypeError as exc:
        raise ValueError(f"{label} must be a vector") from exc
    if len(result) != size:
        raise ValueError(f"{label} must have {size} entries, got {len(result)}")
    return result


def _dimensions(dimensions):
    if not isinstance(dimensions, dict) or set(dimensions) != set(KINDS):
        raise ValueError("dimensions must specify exactly the six joint policy phases")
    if any(type(dimension) is not int or dimension < 1 for dimension in dimensions.values()):
        raise ValueError("every phase must have a positive integer feature dimension")
    return dimensions


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def _metadata(value):
    if not isinstance(value, dict):
        raise ValueError("training metadata must be a JSON object")
    try:
        return json.loads(_json(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("training metadata must contain finite JSON values") from exc


def initialize(dimensions, *, seed=0, hidden_size=16, prior_weight=0.35,
               normalizers=None, feature_version=FEATURE_VERSION, metadata=None):
    """Initialize six heads sharing a tanh hidden layer over zero-padded features.

    Optional normalizers map a kind to (center, positive scale) feature vectors.
    Metadata may record training pool/protocol provenance and has no effect on scores.
    """
    dimensions = _dimensions(dimensions)
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("hidden_size must be a positive integer")
    width = max(dimensions.values())
    rng = random.Random(seed)
    limit = math.sqrt(6 / (width + hidden_size))
    shared_weight = [[rng.uniform(-limit, limit) for _ in range(width)]
                     for _ in range(hidden_size)]
    normalizers = {} if normalizers is None else normalizers
    if not isinstance(normalizers, dict) or normalizers.keys() - dimensions.keys():
        raise ValueError("normalizers must be keyed by phase")
    phases = {}
    for kind in KINDS:
        dimension = dimensions[kind]
        center, scale = normalizers.get(kind, ([0.0] * dimension, [1.0] * dimension))
        phases[kind] = {
            "center": list(center),
            "scale": list(scale),
            "bias": [rng.uniform(-0.1, 0.1) for _ in range(hidden_size)],
            "output": [rng.uniform(-0.05, 0.05) / hidden_size for _ in range(hidden_size)],
        }
    return _from_payload({
        "schema": SCHEMA,
        "inference_version": INFERENCE_VERSION,
        "feature_version": feature_version,
        "dimensions": dimensions,
        "prior_weight": prior_weight,
        "shared": {"weight": shared_weight, "bias": [0.0] * hidden_size},
        "phases": phases,
        "metadata": {} if metadata is None else metadata,
    })


def _from_payload(payload):
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("unsupported joint model schema")
    if payload.get("inference_version") != INFERENCE_VERSION:
        raise ValueError("unsupported joint inference version")
    try:
        dimensions = _dimensions(payload["dimensions"])
        feature_version = payload["feature_version"]
        if not isinstance(feature_version, str) or not feature_version.strip():
            raise ValueError("feature_version must identify the feature contract")
        prior_weight = _number(payload["prior_weight"], "prior_weight")
        if prior_weight < 0:
            raise ValueError("prior_weight must be nonnegative")
        shared = payload["shared"]
        hidden_size = len(shared["bias"])
        if hidden_size < 1 or len(shared["weight"]) != hidden_size:
            raise ValueError("shared weight and bias must have the same positive hidden size")
        shared_bias = _vector(shared["bias"], hidden_size, "shared.bias")
        width = max(dimensions.values())
        shared_weight = tuple(_vector(row, width, "shared.weight") for row in shared["weight"])
        if set(payload["phases"]) != set(KINDS):
            raise ValueError("joint model must contain all six phase heads")
        phases = {}
        for kind in KINDS:
            phase = payload["phases"][kind]
            center = _vector(phase["center"], dimensions[kind], f"{kind}.center")
            scale = _vector(phase["scale"], dimensions[kind], f"{kind}.scale")
            if any(value <= 0 for value in scale):
                raise ValueError(f"{kind}.scale must be positive")
            bias = _vector(phase["bias"], hidden_size, f"{kind}.bias")
            output = _vector(phase["output"], hidden_size, f"{kind}.output")
            phases[kind] = _Phase(center, scale, bias, output)
        metadata = _metadata(payload["metadata"])
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid joint model artifact structure") from exc
    return JointModel(shared_weight, shared_bias, phases, prior_weight, feature_version, metadata)


def serialize(model):
    """Return canonical JSON text for the caller to write to its own artifact path."""
    return _json({
        "schema": SCHEMA,
        "inference_version": INFERENCE_VERSION,
        "feature_version": model.feature_version,
        "dimensions": model.dimensions,
        "prior_weight": model.prior_weight,
        "shared": {"weight": model.shared_weight, "bias": model.shared_bias},
        "phases": {kind: vars(phase) for kind, phase in model.phases.items()},
        "metadata": model.metadata,
    })


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate joint model key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid joint model JSON constant: {value}")


def load_model(path, *, expected_dimensions=None, expected_feature_version=FEATURE_VERSION):
    """Load a model only for the expected feature contract, regardless of pool IDs."""
    payload = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique_keys,
                         parse_constant=_invalid_constant)
    model = _from_payload(payload)
    if model.feature_version != expected_feature_version:
        raise ValueError("joint model feature version mismatch")
    if expected_dimensions is not None and model.dimensions != _dimensions(expected_dimensions):
        raise ValueError("joint model feature dimensions mismatch")
    return model


def _phase(model, kind):
    try:
        return model.phases[kind]
    except KeyError as exc:
        raise ValueError(f"unknown joint policy phase: {kind}") from exc


def _option_inputs(model, phase, option):
    features = _vector(option["features"], len(phase.center), "candidate features")
    row = tuple(max(-FEATURE_CLIP, min(FEATURE_CLIP, (value - center) / scale))
                for value, center, scale in zip(features, phase.center, phase.scale))
    prior = model.prior_weight * math.tanh(_number(option["prior"], "candidate prior"))
    return row, prior


def explain_options(model, kind, options):
    """Expose each candidate's prior and learned logit in input order."""
    phase = _phase(model, kind)
    width = len(phase.center)
    weights = tuple(row[:width] for row in model.shared_weight)
    biases = tuple(shared + local for shared, local in zip(model.shared_bias, phase.bias))
    explanations = []
    for option in options:
        row, prior = _option_inputs(model, phase, option)
        hidden = (math.tanh(math.sumprod(weight, row) + bias)
                  for weight, bias in zip(weights, biases))
        residual = math.sumprod(phase.output, hidden)
        score = _number(prior + residual, "candidate score")
        explanations.append({"id": option["id"], "prior_logit": prior,
                             "learned_logit": residual, "score": score})
    return explanations


def score_options(model, kind, options):
    return [row["score"] for row in explain_options(model, kind, options)]


def _temperature(value):
    value = _number(value, "temperature")
    if value <= 0:
        raise ValueError("temperature must be positive")
    return value


def action_probabilities(scores, temperature=1.0):
    """Stable temperature softmax shared by rollout callers and policy-gradient math."""
    temperature = _temperature(temperature)
    scores = [_number(score, "score") for score in scores]
    if not scores:
        return []
    peak = max(scores)
    weights = [math.exp((score - peak) / temperature) for score in scores]
    total = math.fsum(weights)
    return [weight / total for weight in weights]
