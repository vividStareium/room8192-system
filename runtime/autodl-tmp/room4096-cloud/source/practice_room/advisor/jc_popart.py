"""PopArt statistics and raw value readout for PPO rollouts and updates."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from numbers import Integral, Real
import os
import re

RL_STATE_SCHEMA = "jc-rl-state/v1"
RL_STATE_DATA_KEYS = (
    "schema",
    "round_id",
    "objective_version",
    "popart_state",
    "bimodal_schedule",
    "aux_weight_schedule",
    "source_parameter_sha256",
    "source_checkpoint_file_sha256",
    "source_adam_iteration",
)
RL_STATE_KEYS = RL_STATE_DATA_KEYS + ("state_sha256",)


def _json_sha256(payload):
    try:
        wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid canonical RL state JSON") from exc
    return hashlib.sha256(wire).hexdigest()


def popart_state_sha256(state) -> str | None:
    if state is None:
        return None
    return _json_sha256(state.to_dict() if isinstance(state, PopArtState) else state)


def rl_state_digest(data: dict) -> str:
    return _json_sha256({key: data[key] for key in RL_STATE_DATA_KEYS})


def build_rl_state(*, round_id, objective_version, popart_state, bimodal_schedule, aux_weight_schedule,
                   source_parameter_sha256, source_checkpoint_file_sha256, source_adam_iteration) -> dict:
    state = dict(schema=RL_STATE_SCHEMA, round_id=round_id, objective_version=objective_version,
                 popart_state=popart_state.to_dict() if isinstance(popart_state, PopArtState) else popart_state,
                 bimodal_schedule=bimodal_schedule, aux_weight_schedule=aux_weight_schedule,
                 source_parameter_sha256=source_parameter_sha256,
                 source_checkpoint_file_sha256=source_checkpoint_file_sha256,
                 source_adam_iteration=source_adam_iteration)
    state["state_sha256"] = rl_state_digest(state)
    return validate_rl_state(state, require_committed=source_checkpoint_file_sha256 is not None)


def validate_rl_state(state, *, require_committed=True, expected_round_id=None, expected_parameter_sha256=None,
                      expected_file_sha256=None, expected_adam_iteration=None, expected_objective_version=None) -> dict:
    if not isinstance(state, dict) or state.keys() != set(RL_STATE_KEYS):
        raise ValueError("Unexpected rl_state keys")
    if state["schema"] != RL_STATE_SCHEMA:
        raise ValueError("Unknown rl_state schema")
    for key in ("round_id", "source_adam_iteration"):
        if type(state[key]) is not int or state[key] < 0:
            raise ValueError(f"rl_state {key} must be a nonnegative integer")
    if not isinstance(state["objective_version"], str) or not state["objective_version"]:
        raise ValueError("rl_state objective_version must be a nonempty string")
    if state["popart_state"] is not None:
        try:
            PopArtState.from_dict(state["popart_state"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid rl_state popart_state") from exc
    for key in ("bimodal_schedule", "aux_weight_schedule"):
        if state[key] is not None and not isinstance(state[key], dict):
            raise ValueError(f"rl_state {key} must be a dictionary or null")
    for key in ("source_parameter_sha256", "source_checkpoint_file_sha256"):
        value = state[key]
        if key == "source_checkpoint_file_sha256" and value is None and not require_committed:
            continue
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError(f"rl_state {key} must be a lowercase SHA-256")
    if state["state_sha256"] != rl_state_digest(state):
        raise ValueError("rl_state state_sha256 digest mismatch")
    for key, expected in (
        ("round_id", expected_round_id), ("source_parameter_sha256", expected_parameter_sha256),
        ("source_checkpoint_file_sha256", expected_file_sha256), ("source_adam_iteration", expected_adam_iteration),
        ("objective_version", expected_objective_version),
    ):
        if expected is not None and (type(state[key]) is not type(expected) or state[key] != expected):
            raise ValueError(f"rl_state {key} does not match the expected binding")
    return state


def _flag(value, name):
    if type(value) is bool:
        return value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("1", "true", "on"):
            return True
        if token in ("0", "false", "off"):
            return False
    raise ValueError(f"{name} must be a boolean (0/1, false/true, off/on)")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _validate_settings(beta, min_sigma, max_sigma):
    if not 0.0 < _finite(beta, "PopArt beta") <= 1.0:
        raise ValueError("PopArt beta must be in (0, 1]")
    if not 0.0 < _finite(min_sigma, "PopArt min_sigma") <= _finite(max_sigma, "PopArt max_sigma"):
        raise ValueError("PopArt sigma bounds must satisfy 0 < min_sigma <= max_sigma")


@dataclass(frozen=True)
class PopArtConfig:
    enabled: bool = False
    beta: float = 0.005
    min_sigma: float = 1e-2
    max_sigma: float = 1e4

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("PopArt enabled must be a boolean")
        _validate_settings(self.beta, self.min_sigma, self.max_sigma)


def resolve_popart_config(environ=None, *, popart=None, popart_beta=None):
    env = os.environ if environ is None else environ
    enabled = _flag(env.get("UMA_PPO_POPART", False) if popart is None else popart, "UMA_PPO_POPART")
    beta = env.get("UMA_PPO_POPART_BETA", PopArtConfig.beta) if popart_beta is None else popart_beta
    return PopArtConfig(enabled, float(beta) if isinstance(beta, str) else beta,
                       float(env.get("UMA_PPO_POPART_MIN_SIGMA", PopArtConfig.min_sigma)),
                       float(env.get("UMA_PPO_POPART_MAX_SIGMA", PopArtConfig.max_sigma)))


@dataclass
class PopArtState:
    mu: float = 0.0
    sigma: float = 1.0
    nu: float = 1.0
    beta: float = 0.005
    min_sigma: float = 1e-2
    max_sigma: float = 1e4
    updates: int = 0

    def __post_init__(self):
        for name in ("mu", "sigma", "nu", "beta", "min_sigma", "max_sigma"):
            setattr(self, name, _finite(getattr(self, name), f"PopArt {name}"))
        _validate_settings(self.beta, self.min_sigma, self.max_sigma)
        if self.sigma <= 0.0 or self.nu < 0.0:
            raise ValueError("PopArt requires positive sigma and nonnegative nu")
        if isinstance(self.updates, bool) or not isinstance(self.updates, Integral) or self.updates < 0:
            raise ValueError("PopArt updates must be a nonnegative integer")
        self.updates = int(self.updates)
        if self.updates and not self.min_sigma <= self.sigma <= self.max_sigma:
            raise ValueError("PopArt sigma is outside its configured bounds")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() != cls.__dataclass_fields__.keys():
            raise ValueError("unexpected PopArt state fields")
        return cls(**data)

    def normalize(self, y):
        return (y - self.mu) / self.sigma

    def denormalize(self, y_norm):
        return self.sigma * y_norm + self.mu

    def update_and_rescale(self, targets, value_w, value_bias, *,
                           adam_first_w=None, adam_second_w=None, adam_first_b=None, adam_second_b=None):
        """Update once using the caller's critic-supervised targets and rescale in place.

        Nonfinite targets are discarded. Detached Torch views allow the same
        in-place operations on leaf tensors without building an autograd graph.
        """
        import numpy as np

        old_mu, old_sigma = self.mu, self.sigma
        if hasattr(targets, "detach"):
            targets = targets.detach().cpu().double().numpy()
        targets = np.asarray(targets, dtype=np.float64)
        targets = targets[np.isfinite(targets)]
        ratio = 1.0
        if targets.size:
            with np.errstate(over="ignore", invalid="ignore"):
                mu = float(targets.mean())
                nu = float(np.square(targets).mean())
            if self.updates:
                mu = (1.0 - self.beta) * old_mu + self.beta * mu
                nu = (1.0 - self.beta) * self.nu + self.beta * nu
            if not math.isfinite(mu) or not math.isfinite(nu):
                raise ValueError("nonfinite PopArt batch statistics")
            sigma = min(self.max_sigma, max(self.min_sigma, math.sqrt(max(nu - mu * mu, 0.0))))
            ratio = old_sigma / sigma
            if not math.isfinite(ratio) or not math.isfinite(ratio * ratio):
                raise ValueError("nonfinite PopArt rescale ratio")
            bias = value_bias if isinstance(value_bias, np.ndarray) else value_bias.detach()
            bias[...] = (old_sigma * bias + old_mu - mu) / sigma
            for buf, scale in ((value_w, ratio), (adam_first_w, ratio), (adam_second_w, ratio * ratio),
                               (adam_first_b, ratio), (adam_second_b, ratio * ratio)):
                if isinstance(buf, np.ndarray):
                    buf *= scale
                elif buf is not None:
                    buf.detach().mul_(scale)
            self.mu, self.sigma, self.nu = mu, sigma, nu
            self.updates += 1
        return dict(old_mu=old_mu, old_sigma=old_sigma, new_mu=self.mu, new_sigma=self.sigma,
                    updates=self.updates, ratio=ratio)


def denormalize_critic_value(model, params, cache, popart_state):
    """Read raw reward-space values for rollout records and GAE."""
    if hasattr(model, "critic_values"):
        prediction = model.critic_values(params, cache)
    else:
        import numpy as np

        prediction = np.array([cache[-1].mean(axis=0) @ params["value_w"] + params["value_bias"][0]])
    return popart_state.denormalize(prediction)
