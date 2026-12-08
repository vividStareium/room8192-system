"""PopArt statistics and raw value readout for PPO rollouts and updates."""

from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
import os

import numpy as np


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
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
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
        if isinstance(self.updates, (bool, np.bool_)) or not isinstance(self.updates, Integral) or self.updates < 0:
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
        prediction = np.array([cache[-1].mean(axis=0) @ params["value_w"] + params["value_bias"][0]])
    return popart_state.denormalize(prediction)
