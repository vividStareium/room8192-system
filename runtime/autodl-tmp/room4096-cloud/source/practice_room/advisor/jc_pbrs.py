"""Bounded, episode-local potential shaping for Japan Cup PPO."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
import os

import numpy as np

from . import jc_joint_v3_model as v3


_SHOP_FINAL = v3.KINDS.index("shop_final")
_STAT_CAPS = (1850 / 2000, 1700 / 2000, 1700 / 2000, 1600 / 2000, 1350 / 2000)
_STAT_WEIGHTS = (0.30, 0.22, 0.22, 0.13, 0.13)


def _nonnegative(value, name):
    value = v3._number(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


@dataclass(frozen=True)
class PBRSConfig:
    mode: str = "off"
    beta: float | None = None
    phase_gate: bool = True
    gate_start: float = 0.85

    def __post_init__(self):
        if self.mode not in ("off", "critic_consistent", "learning"):
            raise ValueError("PBRS mode must be off, critic_consistent or learning")
        beta = self.beta
        if beta is None:
            beta = 0.0 if self.mode == "off" else 0.10
        object.__setattr__(self, "beta", _nonnegative(beta, "PBRS beta"))
        if type(self.phase_gate) is not bool:
            raise ValueError("PBRS phase_gate must be boolean")
        _validate_gate_start(self.gate_start)

    @property
    def enabled(self):
        return self.mode != "off" and self.beta > 0.0


@dataclass
class PBRSSchedule:
    beta_start: float
    beta_end: float
    anneal_rounds: int
    current_round: int = 0
    schedule_type: str = "linear"

    def __post_init__(self):
        self.beta_start = _nonnegative(self.beta_start, "beta_start")
        self.beta_end = _nonnegative(self.beta_end, "beta_end")
        for name in ("anneal_rounds", "current_round"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
            setattr(self, name, int(value))
        if self.schedule_type not in ("linear", "cosine"):
            raise ValueError("PBRS schedule_type must be linear or cosine")

    def current_beta(self) -> float:
        if self.current_round >= self.anneal_rounds:
            return self.beta_end
        fraction = self.current_round / self.anneal_rounds
        if self.schedule_type == "cosine":
            fraction = 0.5 * (1.0 - math.cos(math.pi * fraction))
        return (1.0 - fraction) * self.beta_start + fraction * self.beta_end

    def step_round(self) -> float:
        self.current_round += 1
        return self.current_beta()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data) -> "PBRSSchedule":
        return cls(**data)


def resolve_pbrs_config(environ=None, *, pbrs_mode=None, pbrs_beta=None, pbrs_phase_gate=None) -> PBRSConfig:
    """Resolve explicit overrides, then the environment, then mode defaults."""
    env = os.environ if environ is None else environ
    mode = env.get("UMA_PPO_PBRS_MODE", "off") if pbrs_mode is None else pbrs_mode
    if pbrs_beta is None:
        beta_env = env.get("UMA_PPO_PBRS_BETA", env.get("UMA_PPO_PBRS_COEF"))
        if beta_env is not None:
            pbrs_beta = float(beta_env)
    gate = env.get("UMA_PPO_PBRS_PHASE_GATE", "1") if pbrs_phase_gate is None else pbrs_phase_gate
    if gate in ("0", "1"):
        gate = gate == "1"
    return PBRSConfig(mode=mode, beta=pbrs_beta, phase_gate=gate)


def _validate_gate_start(gate_start):
    if not 0.0 < v3._number(gate_start, "gate_start") < 1.0:
        raise ValueError("gate_start must be in (0, 1)")


def _clip_unit(value):
    return min(1.0, max(0.0, float(value)))


def state_potential(global_vec, phase, *, phase_gate=True, gate_start=0.85) -> float:
    """Read stat, stamina, skill and goal progress from a visible global row."""
    if phase == 0 or global_vec is None or (phase_gate and phase == _SHOP_FINAL):
        return 0.0
    row = np.asarray(global_vec, dtype=np.float64)
    if row.ndim != 1 or len(row) < 94:
        return 0.0
    # Offsets follow features.GLOBAL_FIELDS and the JC expansion tail.
    turn_frac = _clip_unit(row[0])
    gate = 1.0
    if phase_gate:
        _validate_gate_start(gate_start)
        if turn_frac >= 1.0:
            return 0.0
        if turn_frac > gate_start:
            gate = 0.5 * (1.0 + math.cos(math.pi * (turn_frac - gate_start) / (1.0 - gate_start)))

    stat_score = 0.0
    for stat, cap, fallback, weight in zip(row[24:29], row[29:34], _STAT_CAPS, _STAT_WEIGHTS):
        cap = float(cap)
        stat_score += weight * _clip_unit(float(stat) / (cap if cap > 0 else fallback))
    skill = _clip_unit(row[16] / 1.5)
    if len(row) >= 104:
        stamina = _clip_unit(row[101])
        learned = _clip_unit((float(row[102]) + float(row[103])) / 2.0)
        skill = 0.5 * (skill + learned)
    else:
        stamina = _clip_unit(float(row[25]) * 2000.0 / 950.0)
    goal = _clip_unit(row[19] / 0.8)
    raw_phi = _clip_unit(0.45 * stat_score + 0.20 * stamina + 0.20 * skill + 0.15 * goal)
    return float(gate * raw_phi)


def _potential_vector(values, size):
    phis = v3._array(values, "potentials")
    if phis.shape != (size,) or np.any((phis < 0.0) | (phis > 1.0)):
        raise ValueError("potentials must match the trace and be in [0, 1]")
    return phis


def episode_potentials(trace, *, collected=False, explicit_potentials=None,
                       phase_gate=True, gate_start=0.85) -> np.ndarray:
    if explicit_potentials is not None:
        return _potential_vector(explicit_potentials, len(trace))

    phis = np.empty(len(trace), dtype=np.float64)
    for index, step in enumerate(trace):
        if collected:
            phase = step.phase
            global_vec = step.pack[6][0]
        else:
            phase = v3._phase(step["kind"])
            global_vec = None
            for option in step["options"]:
                visible = option.get("visible_state")
                if isinstance(visible, Mapping) and visible.get("global") is not None:
                    global_vec = visible["global"]
                    break
        phis[index] = state_potential(global_vec, phase, phase_gate=phase_gate, gate_start=gate_start)
    return phis


def shape_episode_gae(raw_rewards, old_values, phis, *, gamma, gae_lambda, config,
                      truncated=False, terminal_phi=None, bootstrap_value=0.0, phases=None,
                      grpo_actor_only=False):
    """Run FP64 GAE and audit both the potential boundary and critic equivalence."""
    from .jc_ppo256 import gae

    raw_rewards = v3._array(raw_rewards, "rewards")
    old_values = v3._array(old_values, "values")
    size = len(raw_rewards) if raw_rewards.ndim == 1 else 0
    terminated = np.zeros(size, dtype=bool) if truncated else None
    boot_raw = bootstrap_value if truncated else 0.0
    raw_adv, raw_targets = gae(raw_rewards, old_values, gamma=gamma, gae_lambda=gae_lambda,
                               terminated=terminated, bootstrap_value=boot_raw)
    shop_indices = []
    if phases is not None:
        if len(phases) != size:
            raise ValueError("phases must match rewards")
        shop_indices = [i for i, phase in enumerate(phases) if phase in (_SHOP_FINAL, "shop_final")]
    diag = dict(telescope_error=0.0, mean_abs_shaping=0.0, shop_final_steps=len(shop_indices),
                shop_final_sign_flips=0, truncated=bool(truncated), phi_terminal=0.0)
    if not config.enabled or grpo_actor_only or not size:
        return raw_adv, raw_targets, diag

    phis = _potential_vector(phis, size)
    phi_terminal = 0.0
    if truncated:
        phi_terminal = float(phis[-1]) if terminal_phi is None else float(terminal_phi)
        if not math.isfinite(phi_terminal) or not 0.0 <= phi_terminal <= 1.0:
            raise ValueError("terminal potential must be finite and in [0, 1]")
    gamma = float(gamma)
    beta = config.beta
    phi_next = np.empty_like(phis)
    phi_next[:-1], phi_next[-1] = phis[1:], phi_terminal
    shaping = beta * (gamma * phi_next - phis)
    discounts = gamma ** np.arange(size, dtype=np.float64)
    actual_sum = math.fsum((discounts * shaping).tolist())
    expected_sum = beta * (gamma ** size * phi_terminal - phis[0])
    telescope_error = abs(actual_sum - expected_sum)
    if telescope_error > 1e-10:
        raise ValueError(f"PBRS telescoping error {telescope_error:.17g} exceeds 1e-10")

    critic_consistent = config.mode == "critic_consistent"
    values = old_values - beta * phis if critic_consistent else old_values
    boot = float(boot_raw) - beta * phi_terminal if critic_consistent else boot_raw
    adv, targets = gae(raw_rewards + shaping, values, gamma=gamma, gae_lambda=gae_lambda,
                       terminated=terminated, bootstrap_value=boot)
    if critic_consistent:
        targets = old_values + adv
        if (np.max(np.abs(adv - raw_adv)) > 1e-10 or
                np.max(np.abs(targets - raw_targets)) > 1e-10):
            raise ValueError("PBRS critic-consistent GAE differs from unshaped GAE by more than 1e-10")

    flips = sum(bool((raw_adv[i] > 0 > adv[i]) or (adv[i] > 0 > raw_adv[i])) for i in shop_indices)
    diag.update(telescope_error=telescope_error, mean_abs_shaping=math.fsum(abs(shaping) / size),
                shop_final_sign_flips=flips, phi_terminal=phi_terminal)
    return adv, targets, diag
