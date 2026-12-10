"""Offline PPO over the frozen Japan Cup v3 option representation.

decide_neural samples from the network over the ordered legal options.
decide preserves the reference-prior policy for historical controls.
Keep the sampled step for the action actually executed in the environment.
"""

from collections.abc import Mapping
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import math
from numbers import Real
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
from types import ModuleType

import numpy as np

from . import jc_joint_v3_model as v3
from . import jc_aux_heads, jc_pbrs, jc_popart
from .jc_popart import PopArtState, denormalize_critic_value


KINDS = v3.KINDS
HIDDEN_SIZE = 256
OPEN_DECK_STEPS = 5
SCHEMA = "island-jc-ppo256-v1"
_SHAPES = {**v3._shapes(HIDDEN_SIZE), "value_w": (HIDDEN_SIZE,), "value_bias": (1,)}
_REPLAY_ATOL = 1e-10
_KL_LOG_RATIO_LIMIT = 88.0  # exp(88) fits FP32.
_BATCH_OPTIONS = 384
_NETWORK_SAMPLE = "network_sample_v1"
_ROOM_ARCHITECTURES = ("deep256_room256_trial", "deep512_room512_trial", "deep1024_room1024_trial", "deep4096_room4096_trial", "deep8192_room8192_trial")
_CONTEXT_ARCHITECTURES = ("deep4096_context", "deep4096_context256", "deep4096_visible256",
                          *_ROOM_ARCHITECTURES)
_CONTEXT_BRANCH = {KINDS.index("event"): 0, KINDS.index("shop_mid"): 1, KINDS.index("shop_final"): 1}
_DECK_PHASE = KINDS.index("deck")
_SHOP_FINAL_PHASE = KINDS.index("shop_final")
_AUX_PARAMS = ("aux_w", "aux_b", "critic_aux_w", "critic_aux_b")
_room256_input_capture = ContextVar("room256_input_capture", default=None)
_rollout_blend_alpha = ContextVar("rollout_blend_alpha", default=None)
_rollout_popart_state = ContextVar("rollout_popart_state", default=None)


def _context_branches(steps, params=None):
    """Adapter rows supported by this minibatch, including forced critic decisions."""
    from . import jc_ppo_deep as deep

    branches = deep._context_branch_map(params)
    return sorted({branches[s.phase] for s in steps if s.phase in branches})


def _observation_params(steps, params=None):
    visible = [s for s in steps if s.phase != _DECK_PHASE]
    if not visible:
        return ()
    names = ("obs_global_w", "obs_query", "obs_up")
    if any(s.pack[8][0, 0] for s in visible):
        names += ("obs_item_w",)
        if params is not None and "obs_item_gate_w" in params:
            names += ("obs_item_gate_w",)
    return names


def _model(params):
    return v3._model(HIDDEN_SIZE, v3.FEATURE_SCHEMA, v3.DEFAULT_CARD_FIELDS, params)


def _pack_options(model, options, kind):
    if getattr(model, "architecture", None) in _CONTEXT_ARCHITECTURES:
        return model.pack_options(options, kind)
    return v3._pack(model, options)


def _forward(model, params, phase, pack):
    method = getattr(model, "forward", None)
    return v3._forward(params, phase, pack) if method is None else method(params, phase, pack)


def _backward(model, params, phase, cache, score_grad, grad):
    method = getattr(model, "backward", None)
    if method is None:
        v3._backward(params, phase, cache, score_grad, grad)
    else:
        method(params, phase, cache, score_grad, grad)


def _with_params(model, params):
    method = getattr(model, "with_params", None)
    return _model(params) if method is None else method(params)


def initialize(*, seed=0, value_bias=0.0):
    """Seed the trainable v3 trunk; begin with zero actor residual and value weights."""
    params = dict(v3.initialize(seed=seed, hidden_size=HIDDEN_SIZE).params)
    params["heads"] = np.zeros(_SHAPES["heads"])
    params["value_w"] = np.zeros(HIDDEN_SIZE)
    params["value_bias"] = np.array([v3._number(value_bias, "value_bias")])
    return _model(params)


def _prior(options, reference_id, reference_probability, *, neural=False):
    v3._check_options(options)
    if not options:
        raise ValueError("a decision needs at least one legal option")
    if neural:
        if reference_id is not None or reference_probability is not None:
            raise ValueError("network_sample_v1 requires null reference_id and reference_probability")
        return np.zeros(len(options)), None
    ids = [str(option["id"]) for option in options]
    try:
        reference = ids.index(str(reference_id))
    except ValueError:
        raise ValueError("reference_id must identify a legal option") from None
    probability = v3._number(reference_probability, "reference_probability", positive=True)
    if len(options) == 1 and probability <= 1:
        return np.zeros(1), 1.0
    if not 1 / len(options) < probability < 1:
        raise ValueError("reference_probability must be strictly between uniform and one")
    other = math.log1p(-probability) - math.log(len(options) - 1)
    logits = np.full(len(options), other)
    # Preserve the strict reference argmax even if adjacent probabilities round to one logit.
    logits[reference] = max(math.log(probability), math.nextafter(other, math.inf))
    return logits, probability


def _distribution(residual, prior):
    logits = prior + residual
    log_probs = v3._log_probabilities(logits, 1.0)
    if not np.isfinite(log_probs).all():
        raise ValueError("nonfinite policy log probabilities")
    return logits, log_probs


def _value(params, state):
    value = float(state @ params["value_w"] + params["value_bias"][0])
    return v3._number(value, "critic value")


def _draw_index(log_probs, draw):
    cumulative = np.cumsum(np.exp(log_probs))
    cumulative /= cumulative[-1]
    return int(np.searchsorted(cumulative, draw, side="right"))


def decide(model, kind, options, reference_id, *, reference_probability, rng=None,
           blend_alpha=None, popart_state=None):
    """Choose from v3 options using prior-plus-residual logits.

    With an RNG (random.Random or NumPy Generator), the result is a rollout
    step. Use its selected choice in the environment and keep the dict intact.
    With rng=None, selected is the deterministic argmax.
    """
    return _decide(model, kind, options, reference_id, reference_probability, rng, neural=False,
                   blend_alpha=blend_alpha, popart_state=popart_state)


def decide_neural(model, kind, options, *, rng, blend_alpha=None, popart_state=None):
    """Sample the raw network softmax with the caller's dedicated policy RNG.

    Supply an RNG independent of the environment. A forced choice consumes no draw.
    With a rollout client, configure the blend and PopArt state on its server.
    """
    if isinstance(rng, ModuleType) or not callable(getattr(rng, "random", None)):
        raise ValueError("decide_neural requires an independent policy rng with a random() method")
    return _decide(model, kind, options, None, None, rng, neural=True,
                   blend_alpha=blend_alpha, popart_state=popart_state)


def _decide_room(model, kind, options, *, rng, blend_alpha=None, popart_state=None):
    """Consume the fresh candidate set built by the room policy for this stop."""
    if isinstance(rng, ModuleType) or not callable(getattr(rng, "random", None)):
        raise ValueError("decide_neural requires an independent policy rng with a random() method")
    return _decide(model, kind, options, None, None, rng, neural=True, own_room_options=True,
                   blend_alpha=blend_alpha, popart_state=popart_state)


def _rollout_client():
    module = sys.modules.get(f"{__package__}.jc_rollout_inference")
    return None if module is None else module.active_client()


def _decide(model, kind, options, reference_id, reference_probability, rng, *, neural,
            own_room_options=False, blend_alpha=None, popart_state=None):
    phase = v3._phase(kind)
    client = _rollout_client()
    if popart_state is None:
        popart_state = _rollout_popart_state.get()
    if own_room_options:
        prior = np.zeros(len(options))
        pack, indices = model._pack_room(options, kind, generated=True)
        if client is not None:
            residual, raw_value = client.infer(phase, pack, indices)
            cache = None
        else:
            residual, cache = model._forward_room(model.params, phase, pack, card_indices=indices)
    else:
        prior, reference_probability = _prior(options, reference_id, reference_probability, neural=neural)
        pack = _pack_options(model, options, kind)
        indices = None
        if client is not None:
            residual, raw_value = client.infer(phase, pack, None)
            cache = None
        else:
            residual, cache = _forward(model, model.params, phase, pack)
    logits, log_probs = _distribution(residual, prior)
    if client is not None:
        value = v3._number(raw_value, "critic value")
    elif getattr(model, "has_bimodal_critic", False) or popart_state is not None:
        alpha = _blend_alpha(_rollout_blend_alpha.get() if blend_alpha is None else blend_alpha)
        _check_popart_blend(popart_state, alpha)
        prediction = (model.critic_values(model.params, cache, blend_alpha=alpha) if popart_state is None
                      else denormalize_critic_value(model, model.params, cache, popart_state))
        value = v3._number(prediction[0], "critic value")
    elif "critic_global_w" in model.params:
        value = v3._number(model.critic_values(model.params, cache)[0], "critic value")
    else:
        value = _value(model.params, cache[-1].mean(axis=0))
    # Resolve exact ties by option ID, using the frozen v3 ranking convention.
    argmax_index = min(np.flatnonzero(logits == logits.max()).tolist(),
                       key=lambda index: str(options[index]["id"]))
    draw = None
    if rng is not None and len(options) > 1:
        draw = v3._number(rng.random(), "sampling draw")
        if not 0 <= draw < 1:
            raise ValueError("sampling draw must be in [0, 1)")
        selected = _draw_index(log_probs, draw)
    else:
        selected = argmax_index
    record = {
        "kind": kind, "options": deepcopy(options) if rng is not None and not own_room_options else options,
        "reference_id": None if neural else str(reference_id), "reference_probability": reference_probability,
        "selected": selected, "selected_id": str(options[selected]["id"]),
        "logits": logits.tolist(), "log_probs": log_probs.tolist(),
        "logp": float(log_probs[selected]), "value": value,
        "argmax_index": argmax_index, "argmax_id": str(options[argmax_index]["id"]),
        "sampled": rng is not None, "draw": draw,
    }
    if neural:
        record["policy_mode"] = _NETWORK_SAMPLE
    capture = _room256_input_capture.get()
    if capture is not None:
        # Keep the arrays used for the sampled decision. The worker replaces
        # the dense visible items with the existing episode table indices.
        inputs = tuple(a.astype(np.float32, copy=False) for a in pack[:7])
        inputs += (None, pack[8])
        capture.append(_Step(phase, inputs, prior, selected, log_probs, logits, value,
                             0.0, 0.0, indices, collected=True))
    return record


def _unit_interval(value, name):
    value = v3._number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def gae(rewards, values, *, gamma=1.0, gae_lambda=0.95, terminated=None, bootstrap_value=0.0):
    """Return (advantages, value targets); terminals cut TD and trace recursion."""
    gamma = _unit_interval(gamma, "gamma")
    gae_lambda = _unit_interval(gae_lambda, "gae_lambda")
    rewards = v3._array(rewards, "rewards")
    values = v3._array(values, "values")
    if rewards.ndim != 1 or values.shape != rewards.shape:
        raise ValueError("rewards and values need equal-length vectors")
    if terminated is None:
        terminated = np.zeros(len(rewards), dtype=bool)
        if len(terminated):
            terminated[-1] = True
    else:
        terminated = np.asarray(terminated)
        if terminated.dtype.kind != "b" or terminated.shape != rewards.shape:
            raise ValueError("terminated needs a boolean vector aligned to rewards")
    following_value = v3._number(bootstrap_value, "bootstrap_value")
    following_advantage = 0.0
    advantages = np.empty_like(rewards)
    for index in range(len(rewards) - 1, -1, -1):
        if terminated[index]:
            following_value = following_advantage = 0.0
        delta = rewards[index] + gamma * following_value - values[index]
        advantages[index] = delta + gamma * gae_lambda * following_advantage
        following_value = values[index]
        following_advantage = advantages[index]
    targets = values + advantages
    if not np.isfinite(advantages).all() or not np.isfinite(targets).all():
        raise ValueError("nonfinite GAE")
    return advantages, targets


def _clipped_loss(log_ratio, advantage, clip, dual_clip=None):
    """Negative clipped surrogate, derivative by new selected logp, clip active."""
    clipped = ((advantage > 0 and log_ratio > math.log1p(clip))
               or (advantage < 0 and log_ratio < math.log1p(-clip)))
    if clipped:
        ratio = 1 + clip if advantage > 0 else 1 - clip
        return -ratio * advantage, 0.0, True
    if advantage == 0:
        return 0.0, 0.0, False
    if dual_clip and advantage < 0 and log_ratio > math.log(dual_clip):
        return -dual_clip * advantage, 0.0, True
    loss = -math.exp(log_ratio) * advantage
    return loss, loss, False


@dataclass
class _Step:
    phase: int
    pack: tuple
    prior: np.ndarray
    selected: int
    old_log_probs: np.ndarray
    network_logits: np.ndarray | None
    old_value: float
    advantage: float
    target: float
    card_indices: np.ndarray | None = None
    item_table: np.ndarray | None = None
    collected: bool = False
    aux_target: np.ndarray | None = None
    critic_weight: float = 1.0
    failed: bool = False
    truncated: bool = False
    grpo_prefix_masked: bool = False

    @property
    def real_failure(self):
        return self.failed and not self.truncated

    @property
    def bimodal_supervise(self):
        return self.critic_weight > 0 and not self.truncated

    @property
    def aux_supervise(self):
        return (self.aux_target is not None and self.critic_weight > 0
                and not self.failed and not self.truncated)


@dataclass
class _Room256Collected:
    """Worker output paired with the same episode's archive."""

    steps: list


class _Room256Trace(list):
    """Collector-owned steps whose visible item lists contain indices into item_rows."""

    __slots__ = ("item_rows",)

    def __init__(self, steps, item_rows):
        super().__init__(steps)
        self.item_rows = item_rows


def _recorded_step(model, record, old_value, advantage, target, *, room256_item_table=None, failed=False,
                   truncated=False):
    if record.get("sampled") is not True:
        raise ValueError("PPO requires an actual sampled decision")
    options = record["options"]
    neural = "policy_mode" in record
    if neural and record["policy_mode"] != _NETWORK_SAMPLE:
        raise ValueError("unrecognized recorded policy_mode")
    if "reference_id" not in record or "reference_probability" not in record:
        raise ValueError("record must include reference_id and reference_probability")
    reference_id = record["reference_id"]
    reference_p = record["reference_probability"]
    if not neural and reference_id is None:
        raise ValueError("a legacy record requires a reference_id")
    prior, probability = _prior(options, reference_id, reference_p, neural=neural)
    if reference_p != probability:
        raise ValueError("a forced option must record reference_probability=1")
    network_logits = None
    if neural:
        network_logits = v3._array(record.get("logits"), "recorded network logits")
        if network_logits.shape != (len(options),):
            raise ValueError("recorded network logits must match the legal options")
    selected = v3._index(record["selected"], len(options), "selected")
    if record["selected_id"] != str(options[selected]["id"]):
        raise ValueError("selected_id differs from the selected legal option")
    log_probs = v3._array(record["log_probs"], "old log_probs")
    logp = v3._number(record["logp"], "old selected logp")
    if (log_probs.shape != (len(options),) or np.any(log_probs > 0)
            or not math.isclose(float(np.exp(log_probs).sum()), 1.0, abs_tol=1e-12, rel_tol=0)
            or logp != log_probs[selected]):
        raise ValueError("invalid recorded behavior distribution")
    if len(options) > 1:
        draw = v3._number(record["draw"], "recorded sampling draw")
        if not 0 <= draw < 1 or _draw_index(log_probs, draw) != selected:
            raise ValueError("selected action does not match the recorded sampling draw")
    elif record["draw"] is not None or logp != 0:
        raise ValueError("forced decisions must record logp=0 and no random draw")
    kind = record["kind"]
    phase = v3._phase(kind)
    if getattr(model, "architecture", None) in _ROOM_ARCHITECTURES:
        item_table = None if phase == _DECK_PHASE else room256_item_table
        pack, card_indices = model._pack_room(options, kind, room256_item_table=item_table)
        return _Step(phase, pack, prior, selected, log_probs, network_logits, old_value, advantage,
                     target, card_indices, item_table, failed=failed, truncated=truncated)
    pack = _pack_options(model, options, kind)
    return _Step(phase, pack, prior, selected, log_probs, network_logits, old_value, advantage,
                 target, failed=failed, truncated=truncated)


def _is_truncated(episode):
    terminal = episode.get("terminal")
    return (episode.get("truncated") is True
            or isinstance(terminal, dict) and terminal.get("status") == "truncated")


def _is_technical_truncated(episode) -> bool:
    value = episode.get("technical_truncated")
    if value is None:
        return False
    if type(value) is not bool:
        raise ValueError("technical_truncated must be a bool")
    if value and not _is_truncated(episode):
        raise ValueError("technical_truncated=True requires truncated=True")
    return value


def _check_rollout_blend_alpha(episode, alpha):
    if alpha is not None and "blend_alpha" in episode:
        recorded = _unit_interval(episode["blend_alpha"], "episode blend_alpha")
        if not math.isclose(recorded, alpha, abs_tol=1e-12, rel_tol=0.0):
            raise ValueError("Rollout and PPO blend_alpha mismatch: alpha must remain frozen for the entire round")


def _prepare(model, episodes, gamma, gae_lambda, *, pbrs_config=None, rollout_blend_alpha=None,
             legacy_pbrs_diagnostics=False, include_aux=True):
    config = jc_pbrs.PBRSConfig() if pbrs_config is None else pbrs_config
    steps = []
    forks = []
    openings = []
    deck_credits = 0
    rewards = {False: [], True: []}
    raw_rewards = []
    raw_outcomes = raw_failures = truncated_failed_flags = shaped_steps = sign_flips = 0
    shaping_sum = 0.0
    pbrs = dict(mode=config.mode, beta=config.beta, phase_gate=config.phase_gate, episodes_shaped=0,
                max_telescope_error=0.0, mean_abs_shaping=0.0, shop_final_steps=0,
                shop_final_sign_flip_rate=0.0, failure_rate=0.0, raw_terminal_reward_mean=0.0)
    if rollout_blend_alpha is not None:
        rollout_blend_alpha = _unit_interval(rollout_blend_alpha, "rollout_blend_alpha")
        episodes = list(episodes)
        for episode in episodes:
            _check_rollout_blend_alpha(episode, rollout_blend_alpha)
    for ep_index, episode in enumerate(episodes):
        reward = v3._number(episode["terminal_reward"], "terminal_reward")
        failed = episode.get("failed", False)
        truncated = _is_truncated(episode)
        technical_truncated = _is_technical_truncated(episode)
        if type(failed) is not bool or (failed and not truncated and reward >= 0):
            raise ValueError("failed episodes require an explicit negative terminal_reward")
        grpo_only = episode.get("grpo_actor_only") is True
        trace = episode["steps"]
        if grpo_only and not trace:
            continue
        if not truncated:
            rewards[failed].append(reward)
        if not grpo_only:
            raw_rewards.append(v3._number(episode.get("raw_terminal_reward", reward), "raw_terminal_reward"))
            raw_outcomes += not truncated
            raw_failures += failed and not truncated
            truncated_failed_flags += failed and truncated
        collected = type(trace) is _Room256Collected
        if collected:
            if getattr(model, "architecture", None) not in _ROOM_ARCHITECTURES:
                raise ValueError("Collected PPO inputs require Room256")
            trace = trace.steps
        deck_mode = episode["deck_mode"]
        if deck_mode not in ("fixed", "open"):
            raise ValueError("deck_mode must be fixed or open")
        if collected:
            deck_indices = [index for index, step in enumerate(trace) if step.phase == _DECK_PHASE]
        else:
            deck_indices = [index for index, step in enumerate(trace) if step["kind"] == "deck"]
        if deck_mode == "fixed" and deck_indices:
            raise ValueError("fixed deck steps must be omitted")
        if deck_mode == "open" and (trace or not (failed or truncated)):
            if deck_indices != list(range(OPEN_DECK_STEPS)):
                raise ValueError("open deck needs five contiguous, initial sampled steps")
        if not trace:
            if not (failed or truncated):
                raise ValueError("a successful episode needs at least one decision")
            continue
        # Rollout records and bootstrap values are always in raw reward units.
        old_values = ([step.old_value for step in trace] if collected
                      else [v3._number(step["value"], "old value") for step in trace])
        terminal_only = np.zeros(len(trace))
        terminal_only[-1] = 0.0 if technical_truncated else reward
        if grpo_only and collected:
            raise ValueError("actor-only GRPO requires archived shop_final decisions")
        bootstrap = 0.0
        if truncated:
            supplied = episode.get("bootstrap_value")
            bootstrap = old_values[-1] if supplied is None else v3._number(supplied, "bootstrap_value")
        shaping = config.enabled and not grpo_only
        phis = None
        if shaping:
            phis = jc_pbrs.episode_potentials(trace, collected=collected,
                         explicit_potentials=episode.get("potentials"),
                         phase_gate=config.phase_gate, gate_start=config.gate_start)
        deck_return = reward
        if truncated:
            deck_return = bootstrap if technical_truncated else reward + bootstrap
        learning_deck_delta = None
        if shaping or truncated:
            phases = ([step.phase for step in trace] if collected else [record["kind"] for record in trace])
            advantages, targets, diag = jc_pbrs.shape_episode_gae(
                terminal_only, old_values, phis, gamma=gamma, gae_lambda=gae_lambda, config=config,
                truncated=truncated, terminal_phi=episode.get("terminal_phi"), bootstrap_value=bootstrap,
                phases=phases, grpo_actor_only=grpo_only)
            if shaping:
                pbrs["episodes_shaped"] += 1
                pbrs["max_telescope_error"] = max(pbrs["max_telescope_error"], diag["telescope_error"])
                shaped_steps += len(trace)
                shaping_sum += diag["mean_abs_shaping"] * len(trace)
                sign_flips += diag["shop_final_sign_flips"]
                if gamma == 1.0 and deck_indices and config.mode == "learning":
                    learning_deck_delta = config.beta * (diag["phi_terminal"] - phis)
        else:
            advantages, targets = gae(terminal_only, old_values, gamma=gamma, gae_lambda=gae_lambda)
        room256_item_table = None
        if type(trace) is _Room256Trace and getattr(model, "architecture", None) in _ROOM_ARCHITECTURES:
            room256_item_table = model._pack_room256_item_table(trace.item_rows)
        ep_aux = episode.get("aux_targets") if include_aux and not (failed or truncated or grpo_only) else None
        if ep_aux is not None:
            ep_aux = np.asarray(ep_aux, dtype=np.float64)
            if ep_aux.shape != (jc_aux_heads.AUX_DIM,) or not np.isfinite(ep_aux).all():
                raise ValueError("aux_targets must contain 8 finite values")
        for index, (record, old_value, base, target) in enumerate(
                zip(trace, old_values, advantages, targets)):
            advantage = float(base)
            prefix_masked = record.grpo_prefix_masked if collected else record.get("grpo_prefix_masked")
            if prefix_masked is not None and type(prefix_masked) is not bool:
                raise ValueError("grpo_prefix_masked must be a bool")
            if prefix_masked and (not grpo_only or record["kind"] != "shop_final"):
                raise ValueError("grpo_prefix_masked requires a GRPO shop_final step")
            if collected:
                pbrs["shop_final_steps"] += record.phase == _SHOP_FINAL_PHASE
                if gamma == 1.0 and record.phase == _DECK_PHASE and len(record.prior) > 1:
                    advantage = deck_return - old_value
                    if learning_deck_delta is not None:
                        advantage += learning_deck_delta[index]
                    advantage = v3._number(advantage, "deck advantage")
                    deck_credits += 1
                steps.append(replace(record, advantage=advantage, target=float(target), aux_target=ep_aux,
                                     failed=failed, truncated=truncated))
                continue
            multi = len(record["options"]) > 1
            pbrs["shop_final_steps"] += not grpo_only and record["kind"] == "shop_final"
            if grpo_only:
                if record["kind"] != "shop_final":
                    raise ValueError("actor-only GRPO requires archived shop_final decisions")
                # A missing or nonfinite branch score supplies no actor credit.
                score = record.get("grpo_advantage")
                advantage = (float(score) if not prefix_masked and isinstance(score, Real) and not isinstance(score, bool)
                             and math.isfinite(score) else 0.0)
            elif "fork_baseline" in record:
                fork = v3._number(record["fork_baseline"], "fork_baseline")
                applied = gamma == 1.0 and multi and not technical_truncated
                if applied:
                    advantage = v3._number(reward - fork, "fork advantage")
                forks.append({"episode_index": ep_index, "step_index": index, "kind": record["kind"],
                              "fork_baseline": fork, "terminal_reward": reward,
                              "gae_advantage": float(base), "actor_advantage": advantage,
                              "applied": applied})
            elif gamma == 1.0 and record["kind"] == "deck" and multi:
                # The deck prefixes can precede 150+ decisions. Avoid lambda attenuation.
                advantage = deck_return - old_value
                if learning_deck_delta is not None:
                    advantage += learning_deck_delta[index]
                advantage = v3._number(advantage, "deck advantage")
                deck_credits += 1
            step_obj = _recorded_step(model, record, old_value, advantage, float(target),
                                      room256_item_table=room256_item_table, failed=failed, truncated=truncated)
            if grpo_only:
                step_obj = replace(step_obj, critic_weight=0.0,
                                   collected=episode.get("grpo_collected_behavior") is True,
                                   grpo_prefix_masked=prefix_masked is True)
            elif ep_aux is not None:
                step_obj = replace(step_obj, aux_target=ep_aux)
            steps.append(step_obj)
        if deck_indices:
            conditional = ([float(trace[index].old_log_probs[trace[index].selected])
                            for index in deck_indices] if collected
                           else [float(trace[index]["logp"]) for index in deck_indices])
            openings.append({"episode_index": ep_index, "step_count": len(deck_indices),
                             "conditional_logps": conditional, "joint_logp": math.fsum(conditional)})
    if rewards[True] and rewards[False] and max(rewards[True]) >= min(rewards[False]):
        raise ValueError("failure rewards must be below every successful terminal reward")
    pbrs["mean_abs_shaping"] = shaping_sum / max(shaped_steps, 1)
    pbrs["shop_final_sign_flip_rate"] = sign_flips / max(pbrs["shop_final_steps"], 1)
    pbrs["failure_rate"] = raw_failures / max(raw_outcomes, 1)
    if legacy_pbrs_diagnostics and config.enabled and raw_outcomes != len(raw_rewards):
        # The original PBRS diagnostic records the rollout's failed-flag
        # fraction, including technical endings. Preserve that report field
        # for legacy PBRS callers and expose the actual outcome rate separately.
        pbrs["real_failure_rate"] = pbrs["failure_rate"]
        pbrs["failure_rate"] = (raw_failures + truncated_failed_flags) / len(raw_rewards)
        pbrs["failure_rate_basis"] = "legacy_episode_failed_flag"
    if raw_rewards:
        pbrs["raw_terminal_reward_mean"] = math.fsum(reward / len(raw_rewards) for reward in raw_rewards)
    return steps, forks, deck_credits, len(rewards[True]), openings, pbrs


def _resolve_phase_entropy_coefs(environ=None, *, phase_entropy_coefs=None):
    env = os.environ if environ is None else environ
    if phase_entropy_coefs is None:
        value = env.get("UMA_PPO_PHASE_ENTROPY_COEFS")
        if value is None:
            return None
        value = value.strip()
        if value.startswith("{"):
            phase_entropy_coefs = json.loads(value, object_pairs_hook=v3._unique_keys)
        else:
            phase_entropy_coefs = {}
            for entry in value.split(","):
                phase, sep, coef = entry.partition("=")
                phase = phase.strip()
                if not sep or phase in phase_entropy_coefs:
                    raise ValueError("UMA_PPO_PHASE_ENTROPY_COEFS requires unique phase=coef pairs")
                phase_entropy_coefs[phase] = float(coef)
    if not isinstance(phase_entropy_coefs, Mapping):
        raise ValueError("phase_entropy_coefs must map phases to coefficients")
    resolved = {}
    for phase, coef in phase_entropy_coefs.items():
        if phase not in KINDS:
            raise ValueError(f"unknown entropy phase: {phase!r}")
        resolved[phase] = jc_pbrs._nonnegative(coef, f"{phase} entropy_coef")
    return resolved or None


def _phase_entropy_vector(entropy_coef, phase_entropy_coefs):
    coefs = _resolve_phase_entropy_coefs(phase_entropy_coefs=phase_entropy_coefs)
    return None if coefs is None else tuple(coefs.get(kind, entropy_coef) for kind in KINDS)


class _PhaseEntropy:
    def __init__(self):
        self.forced = [0] * len(KINDS)
        self.options = [0] * len(KINDS)
        self.sums = [0.0] * len(KINDS)
        self.normalized = [0.0] * len(KINDS)

    def add(self, phase, n_opts, entropy):
        if n_opts > 1:
            self.options[phase] += n_opts
            self.sums[phase] += entropy
            self.normalized[phase] += entropy / math.log(n_opts)
        else:
            self.forced[phase] += 1

    def report(self, counts, entropy_coef, phase_ent):
        return {
            kind: dict(count=int(count), forced_count=self.forced[phase],
                       mean_entropy=self.sums[phase] / max(int(count), 1),
                       mean_normalized_entropy=self.normalized[phase] / max(int(count), 1),
                       mean_n_opts=self.options[phase] / max(int(count), 1),
                       entropy_coef=entropy_coef if phase_ent is None else phase_ent[phase])
            for phase, (kind, count) in enumerate(zip(KINDS, counts))
        }


def _resolve_dual_clip(dual_clip):
    message = "UMA_PPO_DUAL_CLIP must be disabled or a finite number greater than 1"
    if dual_clip is None:
        setting = os.environ.get("UMA_PPO_DUAL_CLIP", "0").strip().lower()
        if setting in ("", "0"):
            return None
        if setting in ("1", "true", "on"):
            return 3.0
        try:
            dual_clip = float(setting)
        except ValueError as error:
            raise ValueError(message) from error
    else:
        if isinstance(dual_clip, (bool, np.bool_)) or not isinstance(dual_clip, Real):
            raise ValueError(message)
        if dual_clip == 0:
            return None
        try:
            dual_clip = float(dual_clip)
        except OverflowError as error:
            raise ValueError(message) from error
    if not math.isfinite(dual_clip) or dual_clip <= 1.0:
        raise ValueError(message)
    return dual_clip


def _stability_options(*, normalize_advantages, advantage_clip, max_grad_norm,
                       value_loss_type, huber_delta, value_clip, target_kl, dual_clip=None):
    """Resolve explicit overrides, individual environment settings, then bundle defaults."""
    def option(value, env, default):
        return os.environ.get("UMA_PPO_" + env, default) if value is None else value

    def flag(value, env, default):
        value = option(value, env, default)
        if type(value) is bool:
            return value
        if value in ("0", "1"):
            return value == "1"
        raise ValueError(f"UMA_PPO_{env} must be 0 or 1")

    def number(value, env, default, *, allow_zero=True):
        value = option(value, env, default)
        if value is None:
            return None
        return v3._number(float(value), f"UMA_PPO_{env}", positive=not allow_zero)

    bundled = flag(None, "RL_STABILITY", False)
    normalize = flag(normalize_advantages, "ADV_NORM", bundled)
    loss = option(value_loss_type, "VALUE_LOSS", "huber" if bundled else "mse")
    if loss not in ("mse", "huber"):
        raise ValueError("UMA_PPO_VALUE_LOSS must be mse or huber")
    settings = dict(
        normalize_advantages=normalize,
        advantage_clip=number(advantage_clip, "ADV_CLIP", 8.0 if normalize else None),
        max_grad_norm=number(max_grad_norm, "MAX_GRAD_NORM", 1.0 if bundled else None),
        value_loss_type=loss,
        huber_delta=number(huber_delta, "HUBER_DELTA", 1.0, allow_zero=False),
        value_clip=number(value_clip, "VALUE_CLIP", None),
        target_kl=number(target_kl, "TARGET_KL", 0.02 if bundled else None),
    )
    for name in ("advantage_clip", "max_grad_norm", "value_clip", "target_kl"):
        if settings[name] is not None:
            if settings[name] < 0:
                raise ValueError(f"{name} must be nonnegative")
            if settings[name] == 0:
                settings[name] = None
    dual_clip = _resolve_dual_clip(dual_clip)
    if dual_clip is not None:
        settings["dual_clip"] = dual_clip
    return settings


def _normalize_advantages(steps, normalize, clip):
    actor_indices = [i for i, step in enumerate(steps) if len(step.prior) > 1]
    indices = [i for i in actor_indices if not steps[i].grpo_prefix_masked]
    raw = np.asarray([steps[i].advantage for i in indices], dtype=np.float64)
    count = len(raw)
    mean, std = (float(raw.mean()), float(raw.std())) if count else (0.0, 0.0)
    applied = bool(normalize and count >= 2 and std >= 1e-8)
    clipped = 0
    if applied:
        scaled = (raw - mean) / (std + 1e-8)
        if clip is not None:
            clipped = int(np.count_nonzero(np.abs(scaled) > clip))
            np.clip(scaled, -clip, clip, out=scaled)
        for i, advantage in zip(indices, scaled):
            steps[i] = replace(steps[i], advantage=float(advantage))
    return dict(raw_mean=mean, raw_std=std, normalized=applied, actor_count=len(actor_indices),
                prefix_masked_count=len(actor_indices) - count, unmasked_actor_count=count,
                clipped_count=clipped)


def _critic_count(steps):
    return max(sum(step.critic_weight for step in steps), 1)


def _resolve_aux_coef(aux_coef):
    setting = os.environ.get("UMA_PPO_AUX_COEF") if aux_coef is None else aux_coef
    coef = 0.1 if setting is None else v3._number(float(setting), "aux_coef")
    if coef < 0:
        raise ValueError("aux_coef must be nonnegative")
    return coef


def _aux_metrics(before, after, aux_coef, supervised_steps):
    losses = dict(before=before.pop("aux_loss", 0.0),
                  after=after.pop("aux_loss", None if supervised_steps else 0.0))
    return dict(aux_loss=losses, aux=dict(**losses, supervised_steps=supervised_steps, aux_coef=aux_coef),
                aux_coef=aux_coef)


def _value_objective(value, target, old_value, loss_type, delta, clip):
    error = value - target
    if loss_type == "huber":
        slope = max(-delta, min(error, delta))
        loss = 0.5 * slope ** 2 + delta * (abs(error) - abs(slope))
    else:
        loss, slope = 0.5 * error ** 2, error
    if clip is not None and abs(value - old_value) > clip:
        clipped_value = old_value + math.copysign(clip, value - old_value)
        clipped_loss, _ = _value_objective(clipped_value, target, old_value, loss_type, delta, None)
        if clipped_loss >= loss:
            return clipped_loss, 0.0 if clipped_loss > loss else 0.5 * slope
    return loss, slope


@dataclass(frozen=True)
class _BimodalConfig:
    fail_head_coef: float
    cond_value_coef: float
    alpha: float
    detach_trunk: bool

    @property
    def isolated(self):
        return self.alpha == 0.0 and self.detach_trunk


_BIMODAL_PREFIXES = ("fail", "v_ok", "v_fail")
_BIMODAL_PARAMS = frozenset(prefix + suffix for prefix in _BIMODAL_PREFIXES for suffix in ("_w", "_b"))
_VALUE_PARAMS = ("value_w", "value_bias")


def _blend_alpha(value):
    value = os.environ.get("UMA_PPO_BIMODAL_BLEND_ALPHA", 0.0) if value is None else value
    return _unit_interval(float(value) if isinstance(value, str) else value, "bimodal_blend_alpha")


def _critic_options(model, *, fail_head_coef, cond_value_coef, bimodal_blend_alpha,
                    bimodal_detach_trunk, popart, popart_state):
    def coef(value, name):
        raw = os.environ.get("UMA_PPO_" + name.upper(), 0.0) if value is None else value
        value = v3._number(float(raw) if isinstance(raw, str) else raw, name)
        if value < 0.0:
            raise ValueError(f"{name} must be nonnegative")
        return value

    fail_coef = coef(fail_head_coef, "fail_head_coef")
    cond_coef = coef(cond_value_coef, "cond_value_coef")
    alpha = _blend_alpha(bimodal_blend_alpha)
    detach = jc_popart._flag(os.environ.get("UMA_PPO_BIMODAL_DETACH_TRUNK", True)
                            if bimodal_detach_trunk is None else bimodal_detach_trunk,
                            "UMA_PPO_BIMODAL_DETACH_TRUNK")
    if popart_state is None:
        config = jc_popart.resolve_popart_config(popart=popart)
        if config.enabled:
            popart_state = PopArtState(beta=config.beta, min_sigma=config.min_sigma, max_sigma=config.max_sigma)
    else:
        if not isinstance(popart_state, PopArtState):
            raise ValueError("popart_state must be a PopArtState")
        popart_state = PopArtState.from_dict(popart_state.to_dict())
    _check_popart_blend(popart_state, alpha)
    bimodal = None
    if fail_coef or cond_coef or alpha:
        if not getattr(model, "has_bimodal_critic", False):
            raise ValueError("bimodal critic requires add_bimodal_critic_heads(model) before PPO")
        bimodal = _BimodalConfig(fail_coef, cond_coef, alpha, detach)
    return bimodal, popart_state


def _check_popart_blend(state, alpha):
    if state is not None and alpha > 0.0:
        raise ValueError("PopArt cannot be combined with bimodal_blend_alpha > 0")


def _rescale_popart(model, steps, state, adam_state):
    """Rescale just the scalar readout and its moments, keeping caller buffers frozen."""
    targets = [step.target for step in steps if step.critic_weight > 0 and math.isfinite(step.target)]
    readout = {name: model.params[name].copy() for name in _VALUE_PARAMS}
    moments = {}
    if adam_state is not None and targets:
        adam_state = dict(adam_state)
        for moment in ("first", "second"):
            for short, name in (("w", "value_w"), ("b", "value_bias")):
                key = f"adam_{moment}_{name}"
                adam_state[key] = moments[f"adam_{moment}_{short}"] = adam_state[key].copy()
    rescale = state.update_and_rescale(targets, readout["value_w"], readout["value_bias"], **moments)
    if targets:
        model = _with_params(model, model.params | readout)
    return model, adam_state, rescale


def _critic_subset_counts(steps):
    ok = fail = 0
    for step in steps:
        if step.bimodal_supervise:
            fail += step.real_failure
            ok += not step.real_failure
    return ok, fail


def _inactive_readouts(params, steps, settings):
    """Keep resumed momentum from moving a head without a supervised row."""
    skipped = set()
    if "aux_w" in params and not (settings.get("aux_coef", 0.1) and any(s.aux_supervise for s in steps)):
        skipped.update(_AUX_PARAMS)
    bimodal = settings.get("bimodal")
    if "fail_w" in params:
        if bimodal is None:
            skipped.update(_BIMODAL_PARAMS)
        else:
            ok, fail = _critic_subset_counts(steps)
            blend = bimodal.alpha and settings["value_coef"] and (ok or fail)
            if not blend:
                for prefix, active in zip(_BIMODAL_PREFIXES, (
                        bimodal.fail_head_coef and (ok or fail),
                        bimodal.cond_value_coef and ok, bimodal.cond_value_coef and fail)):
                    if not active:
                        skipped.update((prefix + "_w", prefix + "_b"))
    if settings.get("popart_state") is not None and not any(step.critic_weight > 0 for step in steps):
        skipped.update(_VALUE_PARAMS)
    return skipped


def _isolated_readouts(settings):
    bimodal = settings.get("bimodal")
    return _BIMODAL_PARAMS if bimodal is not None and bimodal.isolated else ()


class _BimodalReport:
    def __init__(self, config, steps, value_loss_type, huber_delta):
        self.config = config
        self.ok_count, self.fail_count = _critic_subset_counts(steps)
        self.count = max(self.ok_count + self.fail_count, 1)
        self.truncated_count = sum(step.truncated and step.critic_weight > 0 for step in steps)
        self.loss_type, self.delta = value_loss_type, huber_delta
        self.bce = self.brier = self.p_fail = 0.0
        self.ok_abs = self.fail_abs = self.old_abs = self.old_ok_abs = self.mixture_abs = 0.0
        self.old_bias = self.mixture_bias = 0.0
        self.calibration_error = [0.0] * 10
        self.aux_loss = 0.0

    def add(self, parts, decision, step, derivative, raw_v_old):
        i, y, target = decision, step.real_failure, step.target
        p, logit = parts["p_fail"][i], parts["fail_logit"][i]
        bce = float(np.logaddexp(0.0, logit if not y else -logit))
        self.bce += step.critic_weight * bce
        self.brier += step.critic_weight * (p - y) ** 2
        self.p_fail += step.critic_weight * p
        old_error = abs(raw_v_old - target)
        mix_error = parts["v_mixture"][i] - target
        self.old_abs += old_error
        self.mixture_abs += abs(mix_error)
        self.old_bias += raw_v_old - target
        self.mixture_bias += mix_error
        self.calibration_error[min(int(p * 10), 9)] += p - y
        if y:
            cond_value, cond_count, index = parts["v_fail"][i], self.fail_count, 2
            self.fail_abs += abs(cond_value - target)
        else:
            cond_value, cond_count, index = parts["v_ok"][i], self.ok_count, 1
            self.ok_abs += abs(cond_value - target)
            self.old_ok_abs += old_error
        if self.config.fail_head_coef:
            weight = self.config.fail_head_coef * step.critic_weight / self.count
            self.aux_loss += weight * bce
            if derivative is not None:
                error = -np.exp(-np.logaddexp(0.0, logit)) if y else p
                derivative[0, i] = weight * error
        if self.config.cond_value_coef:
            loss, slope = _value_objective(cond_value, target, target, self.loss_type, self.delta, None)
            weight = self.config.cond_value_coef / max(cond_count, 1)
            self.aux_loss += weight * loss
            if derivative is not None:
                derivative[index, i] = weight * slope

    def metrics(self):
        return dict(enabled=True, alpha=self.config.alpha, frozen_alpha=self.config.alpha,
                    fail_head_coef=self.config.fail_head_coef,
                    cond_value_coef=self.config.cond_value_coef, detach_trunk=self.config.detach_trunk,
                    fail_bce=self.bce / self.count, fail_brier=self.brier / self.count,
                    mean_p_fail=self.p_fail / self.count, actual_fail_rate=self.fail_count / self.count,
                    fail_calibration_ece=math.fsum(map(abs, self.calibration_error)) / self.count,
                    truncated_excluded_steps=self.truncated_count,
                    v_ok_mae=self.ok_abs / max(self.ok_count, 1),
                    v_fail_mae=self.fail_abs / max(self.fail_count, 1),
                    v_old_mae=self.old_abs / self.count, v_old_mean_bias=self.old_bias / self.count,
                    v_old_ok_mae=self.old_ok_abs / max(self.ok_count, 1),
                    v_mixture_mae=self.mixture_abs / self.count,
                    v_mixture_mean_bias=self.mixture_bias / self.count)


def _critic_metrics(before, after, metrics, popart_state, rescale):
    before.pop("bimodal_critic", None)
    before.pop("raw_value_mae", None)
    if after is not metrics:
        after.pop("bimodal_critic", None)
        after.pop("raw_value_mae", None)
    report = {}
    if "bimodal_critic" in metrics:
        report["bimodal_critic"] = metrics.pop("bimodal_critic")
    if popart_state is not None:
        report["popart"] = dict(enabled=True, state=popart_state.to_dict(), rescale=rescale,
                                raw_value_mae=metrics.pop("raw_value_mae"))
    return report


class _StabilityReport:
    def __init__(self, max_grad_norm, target_kl):
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.grad_max = self.grad_sum = self.grad_after = 0.0
        self.grad_clipped = self.grad_samples = 0
        self.epochs = self.minibatches = 0
        self.epoch_sum = self.epoch_count = 0
        self.last_epoch_kl = self.max_minibatch_kl = 0.0
        self.triggered = False

    def gradient_scale(self, norm):
        if not math.isfinite(norm):
            raise ValueError("nonfinite PPO global gradient norm")
        self.grad_samples += 1
        self.grad_sum += norm
        self.grad_max = max(self.grad_max, norm)
        scale = 1.0
        if norm > self.max_grad_norm:
            self.grad_clipped += 1
            scale = self.max_grad_norm / (norm + 1e-12)
        self.grad_after = max(self.grad_after, norm * scale)
        return scale

    def minibatch_kl(self, total, count):
        if count == 0:
            return False
        mean = total / count
        self.epoch_sum += total
        self.epoch_count += count
        self.max_minibatch_kl = max(self.max_minibatch_kl, mean)
        self.triggered = self.minibatches > 0 and mean > 1.5 * self.target_kl
        return self.triggered

    def finish_epoch(self):
        self.last_epoch_kl = self.epoch_sum / max(self.epoch_count, 1)
        if not self.triggered:
            self.epochs += 1
            self.triggered = self.target_kl is not None and self.last_epoch_kl > self.target_kl
        self.epoch_sum = self.epoch_count = 0
        return self.triggered

    def metrics(self):
        measured = max(self.grad_samples, 1)
        return dict(
            grad_norm=dict(max=self.grad_max, mean=self.grad_sum / measured,
                           clip_fraction=self.grad_clipped / measured, max_grad_norm=self.max_grad_norm,
                           max_after_clip=self.grad_after, samples=self.grad_samples),
            kl_early_stop=dict(target_kl=self.target_kl, triggered=self.triggered, epochs_completed=self.epochs,
                               minibatches_completed=self.minibatches, last_epoch_approx_kl=self.last_epoch_kl,
                               max_minibatch_approx_kl=self.max_minibatch_kl),
        )


class _DualClipReport:
    """Minibatch actor evaluations, including the batch that triggers TargetKL."""

    def __init__(self, coef):
        self.coef = coef
        self.negatives = self.clipped = 0
        self.log_ratios = []

    def add(self, log_ratio, negative, dual_clipped):
        self.log_ratios.append(log_ratio)
        self.negatives += negative
        self.clipped += dual_clipped

    def extend(self, rows):
        log_ratios, negatives, clipped = rows.T
        self.log_ratios.extend(log_ratios.tolist())
        self.negatives += int(negatives.sum())
        self.clipped += int(clipped.sum())

    def metrics(self):
        ratios = np.exp(np.minimum(self.log_ratios, 80.0)) if self.log_ratios else np.ones(1)
        return dict(
            enabled=self.coef is not None, coef=self.coef,
            dual_clip_count=int(self.clipped), neg_advantage_count=int(self.negatives),
            dual_clip_fraction=float(self.clipped / max(self.negatives, 1)),
            ratio_quantiles=dict(zip(("p50", "p95", "p99", "max"),
                                     np.quantile(ratios, (0.5, 0.95, 0.99, 1.0)).tolist())),
        )


def _chunks(steps):
    start = count = 0
    for index, step in enumerate(steps):
        width = len(step.prior)
        if count and count + width > _BATCH_OPTIONS:
            yield steps[start:index]
            start = index
            count = 0
        count += width
    if count:
        yield steps[start:]


def _joined_card_indices(steps):
    if not any(step.card_indices is not None for step in steps):
        return None
    if len(steps) == 1:
        return steps[0].card_indices
    offset = 0
    parts = []
    for step in steps:
        n = len(step.pack[1])
        local = np.arange(n, dtype=np.intp) if step.card_indices is None else step.card_indices
        parts.append(local + offset)
        offset += n
    return np.concatenate(parts)


def _room_replay_items(params, steps):
    # Project one episode table at a time. Gather in bounded spans to retain
    # each row's original order and multiplicity in the per-decision reduction.
    tables = {}
    for step in steps:
        if step.item_table is not None:
            tables.setdefault(id(step.item_table), []).append(step)
    weight = params["obs_item_w"]
    obs_dim = weight.shape[1]
    if "critic_item_w" in params:
        weight = np.concatenate((weight, params["critic_item_w"]), axis=1)
    contexts = {}
    for group in tables.values():
        items = group[0].item_table
        projected = np.tanh(items @ weight)
        if "obs_item_gate_w" in params:
            projected[:, :obs_dim] *= 1 + np.tanh(items @ params["obs_item_gate_w"])
            projected[:, obs_dim:] *= 1 + np.tanh(items @ params["critic_item_gate_w"])
        for start in range(0, len(group), 16):
            block = group[start:start + 16]
            indices = [step.pack[7] for step in block]
            counts = np.array([len(index) for index in indices], dtype=np.intp)
            nonempty = counts > 0
            pooled = np.zeros((len(block), weight.shape[1]))
            if np.any(nonempty):
                offsets = (np.cumsum(counts) - counts)[nonempty]
                encoded = projected[np.concatenate(indices)]
                pooled[nonempty] = np.add.reduceat(encoded, offsets, axis=0) / np.sqrt(counts[nonempty, None])
            contexts.update((id(step), row) for step, row in zip(block, pooled))
    return contexts


def _room_batch_pack(chunk, pooled_only):
    packs = []
    for step in chunk:
        pack = step.pack
        if pooled_only:
            pack = (*pack[:7], None, pack[8])
        elif step.item_table is not None:
            pack = (*pack[:7], step.item_table[pack[7]], pack[8])
        packs.append(pack)
    return packs


def _aux_batch(model, params, chunk, cache, grad, coef, step_count, critic_count):
    """Read out supervised decisions and distribute their mean-pool gradients."""
    supervised = [index for index, step in enumerate(chunk) if step.aux_supervise]
    if not supervised:
        return 0.0, None, None
    sizes = np.array([len(step.prior) for step in chunk])
    starts = np.cumsum(sizes) - sizes
    hidden = cache[-1]
    actor_state = np.stack([hidden[starts[i]:starts[i] + sizes[i]].mean(axis=0) for i in supervised])
    critic_state = model._critic_features(cache)[supervised] if model.split_policy else actor_state
    targets = np.stack([chunk[i].aux_target for i in supervised])
    weights = np.array([chunk[i].critic_weight for i in supervised])[:, None]
    actor_error = actor_state @ params["aux_w"] + params["aux_b"] - targets
    critic_error = critic_state @ params["critic_aux_w"] + params["critic_aux_b"] - targets
    loss = 0.5 * coef * (np.square(actor_error).mean(axis=1).sum() / step_count
                         + (np.square(critic_error) * weights).mean(axis=1).sum() / critic_count)
    if grad is None:
        return float(loss), None, None

    actor_error *= coef / (jc_aux_heads.AUX_DIM * step_count)
    critic_error *= weights * (coef / (jc_aux_heads.AUX_DIM * critic_count))
    for prefix, states, derivative in (("aux", actor_state, actor_error),
                                       ("critic_aux", critic_state, critic_error)):
        grad[prefix + "_w"] += states.T @ derivative
        grad[prefix + "_b"] += derivative.sum(axis=0)
    actor_grad = np.zeros((len(chunk), hidden.shape[1]))
    actor_grad[supervised] = actor_error @ params["aux_w"].T
    critic_grad = critic_error @ params["critic_aux_w"].T
    if model.split_policy:
        value_grad = np.zeros((len(chunk), critic_state.shape[1]))
        value_grad[supervised] = critic_grad
    else:
        actor_grad[supervised] += critic_grad
        value_grad = None
    return float(loss), np.repeat(actor_grad / sizes[:, None], sizes, axis=0), value_grad


def _batch(model, steps, *, clip, entropy_coef, value_coef, grad=None, replay=False,
           replay_timing=None, value_loss_type="mse", huber_delta=1.0, value_clip=None, kl=None,
           phase_ent=None, phase_entropy=False, bimodal=None, popart_state=None, aux_coef=0.1,
           dual_clip=None, dual_report=None):
    params = model.params
    split_policy = "critic_global_w" in params
    stats = dict.fromkeys(("policy_loss", "value_loss", "entropy", "clip_fraction", "old_kl"), 0.0)
    actor_counts = np.zeros(len(KINDS), dtype=int)
    entropy_report = _PhaseEntropy() if phase_entropy else None
    weighted_entropy = 0.0
    active = np.zeros(len(KINDS), dtype=bool)
    buckets = [[] for _ in KINDS]
    for step in steps:
        buckets[step.phase].append(step)

    with_grad = grad is not None
    critic_count = _critic_count(steps)
    with_aux = aux_coef and "aux_w" in params and any(step.aux_supervise for step in steps)
    aux_loss = 0.0
    alpha = 0.0 if bimodal is None else bimodal.alpha
    bimodal_report = (_BimodalReport(bimodal, steps, value_loss_type, huber_delta)
                      if bimodal is not None else None)
    raw_abs = 0.0
    if popart_state is not None and value_clip is not None:
        value_clip /= popart_state.sigma
    if with_grad:
        actor_total = max(sum(len(step.prior) > 1 for step in steps), 1)
        if not split_policy:
            value_params = params | {"heads": params["value_w"][None, :]}
            value_grad = grad | {"heads": grad["value_w"][None, :]}

    timed = replay_timing is not None
    pack_ns = forward_ns = check_ns = 0
    room = getattr(model, "architecture", None) in _ROOM_ARCHITECTURES
    replay_items = {}
    if room and replay and not with_grad:
        started = perf_counter_ns() if timed else 0
        replay_items = _room_replay_items(params, steps)
        if timed:
            forward_ns += perf_counter_ns() - started
    for phase, bucket in enumerate(buckets):
        phase_coef = entropy_coef if phase_ent is None else phase_ent[phase]
        for chunk in _chunks(bucket):
            if timed:
                pack_started = perf_counter_ns()
            if room:
                pooled_only = phase != _DECK_PHASE and all(id(step) in replay_items for step in chunk)
                contexts = np.stack([replay_items[id(step)] for step in chunk]) if pooled_only else None
                packs = _room_batch_pack(chunk, pooled_only)
                indices = _joined_card_indices(chunk)
            else:
                packs = [step.pack for step in chunk]
            pack = packs[0] if len(packs) == 1 else tuple(
                None if fields[0] is None else np.concatenate(fields, axis=0) for fields in zip(*packs))
            if timed:
                forward_started = perf_counter_ns()
            if room:
                residual, cache = model._forward_room(
                    params, phase, pack, decision_sizes=tuple(len(s.prior) for s in chunk),
                    card_indices=indices, item_context=contexts)
            elif getattr(model, "architecture", None) in _CONTEXT_ARCHITECTURES:
                residual, cache = model.forward(params, phase, pack,
                                                decision_sizes=tuple(len(s.prior) for s in chunk))
            else:
                residual, cache = _forward(model, params, phase, pack)
            if timed:
                check_started = perf_counter_ns()
            hidden = cache[-1]
            parts = model.bimodal_critic_components(params, cache) if bimodal_report is not None else None
            if alpha:
                values = (1.0 - alpha) * parts["v_old"] + alpha * parts["v_mixture"]
            elif split_policy:
                values = model.critic_values(params, cache)
            else:
                values = None
            aux_derivative = np.zeros((3, len(chunk))) if with_grad and parts is not None else None
            blend_derivative = np.zeros(len(chunk)) if with_grad and alpha else None
            if with_grad:
                actor_derivative = np.zeros_like(residual)
                critic_derivative = np.zeros(len(chunk)) if split_policy else np.zeros_like(residual)
            start = 0
            for decision, step in enumerate(chunk):
                end = start + len(step.prior)
                span = slice(start, end)
                logits, log_probs = _distribution(residual[span], step.prior)
                value = (v3._number(values[decision], "critic value") if values is not None
                         else _value(params, hidden[span].mean(axis=0)))
                raw_value = value if popart_state is None else popart_state.denormalize(value)
                if replay and step.network_logits is not None and not np.allclose(
                        logits, step.network_logits, atol=_REPLAY_ATOL, rtol=0):
                    raise ValueError("recorded network logits do not replay under frozen model")
                if replay and (not np.allclose(log_probs, step.old_log_probs, atol=_REPLAY_ATOL, rtol=0)
                               or not math.isclose(raw_value, step.old_value, abs_tol=_REPLAY_ATOL, rel_tol=0)):
                    raise ValueError("rollout log probabilities or value do not replay under frozen model")
                if step.critic_weight:
                    target, old_value = step.target, step.old_value
                    if popart_state is not None:
                        raw_abs += step.critic_weight * abs(raw_value - target)
                        target = popart_state.normalize(target)
                        old_value = popart_state.normalize(old_value)
                    objective, slope = _value_objective(value, target, old_value,
                                                        value_loss_type, huber_delta, value_clip)
                    if bimodal_report is not None and step.bimodal_supervise:
                        raw_old = parts["v_old"][decision] if alpha else raw_value
                        bimodal_report.add(parts, decision, step, aux_derivative, raw_old)
                    stats["value_loss"] += step.critic_weight * objective
                    if with_grad:
                        error = slope * step.critic_weight
                        if alpha:
                            # Keep the frozen blended baseline for clipping.
                            # A bootstrap target only trains the scalar branch.
                            if step.bimodal_supervise:
                                blend_derivative[decision] = alpha * value_coef * error / critic_count
                            error *= 1.0 - alpha
                        if split_policy:
                            critic_derivative[decision] = value_coef * error / critic_count
                        else:
                            critic_derivative[span] = (value_coef * error) / (critic_count * len(step.prior))
                if len(step.prior) > 1:
                    probs = np.exp(log_probs)
                    entropy = -float(probs @ log_probs)
                    if phase_ent is not None:
                        weighted_entropy += phase_coef * entropy
                    if entropy_report is not None:
                        entropy_report.add(phase, len(step.prior), entropy)
                    log_ratio = float(log_probs[step.selected] - step.old_log_probs[step.selected])
                    if kl is not None:
                        log_delta = min(log_ratio, _KL_LOG_RATIO_LIMIT)
                        kl[0] += max(math.expm1(log_delta) - log_delta, 0.0)
                        kl[1] += 1
                    loss, slope, clipped = _clipped_loss(log_ratio, step.advantage, clip, dual_clip)
                    if dual_report is not None:
                        negative = step.advantage < 0
                        # The standard negative-advantage clip is below ratio one.
                        dual_report.add(log_ratio, negative, negative and clipped and log_ratio > 0)
                    stats["policy_loss"] += loss
                    stats["entropy"] += entropy
                    stats["clip_fraction"] += clipped
                    stats["old_kl"] += float(np.exp(step.old_log_probs) @ (step.old_log_probs - log_probs))
                    actor_counts[phase] += 1
                    if with_grad:
                        derivative = -slope * probs + phase_coef * probs * (log_probs + entropy)
                        derivative[step.selected] += slope
                        actor_derivative[span] = derivative / actor_total
                elif entropy_report is not None:
                    entropy_report.add(phase, len(step.prior), 0.0)
                start = end
            if timed:
                check_ns += perf_counter_ns() - check_started
                forward_ns += check_started - forward_started
                pack_ns += forward_started - pack_started
            actor_aux_grad = critic_aux_grad = None
            if with_aux:
                loss, actor_aux_grad, critic_aux_grad = _aux_batch(
                    model, params, chunk, cache, grad, aux_coef, len(steps), critic_count)
                aux_loss += loss
            if with_grad:
                actor_active = np.any(actor_derivative)
                active[phase] |= actor_active
                if actor_aux_grad is not None and np.any(actor_aux_grad):
                    model.backward(params, phase, cache, actor_derivative, grad, hidden_grad=actor_aux_grad)
                elif actor_active:
                    _backward(model, params, phase, cache, actor_derivative, grad)
                if critic_aux_grad is not None and np.any(critic_aux_grad):
                    model.critic_backward(params, phase, cache, critic_derivative, grad,
                                          hidden_grad=critic_aux_grad)
                elif np.any(critic_derivative) and split_policy:
                    model.critic_backward(params, phase, cache, critic_derivative, grad)
                elif not split_policy and np.any(critic_derivative):
                    # The old critic reuses the actor cache with a synthetic head.
                    _backward(model, value_params, 0, cache, critic_derivative, value_grad)
                    grad["value_bias"][0] += critic_derivative.sum()
            if aux_derivative is not None:
                blend = None
                if blend_derivative is not None:
                    p_fail = parts["p_fail"]
                    blend = (blend_derivative * (parts["v_fail"] - parts["v_ok"]) * p_fail * (1.0 - p_fail),
                             blend_derivative * (1.0 - p_fail), blend_derivative * p_fail)
                model.bimodal_critic_backward(params, phase, cache, aux_derivative, blend, grad,
                                              detach_trunk=bimodal.detach_trunk)

    if timed:
        summary_started = perf_counter_ns()
    actor_count = max(int(actor_counts.sum()), 1)
    stats["value_loss"] /= critic_count
    for name in ("policy_loss", "entropy", "clip_fraction", "old_kl"):
        stats[name] /= actor_count
    entropy_bonus = entropy_coef * stats["entropy"] if phase_ent is None else weighted_entropy / actor_count
    stats["loss"] = stats["policy_loss"] - entropy_bonus + value_coef * stats["value_loss"]
    if with_aux:
        stats["aux_loss"] = aux_loss
        stats["loss"] += aux_loss
    if bimodal_report is not None:
        stats["loss"] += bimodal_report.aux_loss
        stats["bimodal_critic"] = bimodal_report.metrics()
    if popart_state is not None:
        stats["raw_value_mae"] = raw_abs / critic_count
    if entropy_report is not None:
        stats["phase_entropy"] = entropy_report.report(actor_counts, entropy_coef, phase_ent)
    if timed:
        replay_timing.update(
            old_cpu64_pack_ns=pack_ns,
            old_cpu64_forward_ns=forward_ns,
            old_cpu64_check_ns=check_ns + (perf_counter_ns() - summary_started),
        )
    return stats, actor_counts, active


def _collected_before(steps, *, entropy_coef, value_coef, value_loss_type="mse", huber_delta=1.0,
                      value_clip=None, phase_ent=None, phase_entropy=False, popart_state=None, **_):
    # With the behavior policy on both sides, the ratio is one and KL is zero.
    counts = np.zeros(len(KINDS), dtype=int)
    entropy_report = _PhaseEntropy() if phase_entropy else None
    policy_loss = entropy = value_loss = weighted_entropy = 0.0
    for step in steps:
        if step.critic_weight:
            value, target = step.old_value, step.target
            if popart_state is not None:
                value, target = popart_state.normalize(value), popart_state.normalize(target)
            objective, _ = _value_objective(value, target, value,
                                            value_loss_type, huber_delta, value_clip)
            value_loss += step.critic_weight * objective
        if len(step.prior) > 1:
            counts[step.phase] += 1
            policy_loss -= step.advantage
            row_entropy = -float(np.exp(step.old_log_probs) @ step.old_log_probs)
            entropy += row_entropy
            if phase_ent is not None:
                weighted_entropy += phase_ent[step.phase] * row_entropy
            if entropy_report is not None:
                entropy_report.add(step.phase, len(step.prior), row_entropy)
        elif entropy_report is not None:
            entropy_report.add(step.phase, len(step.prior), 0.0)
    actors = max(int(counts.sum()), 1)
    policy_loss /= actors
    entropy /= actors
    value_loss /= _critic_count(steps)
    entropy_bonus = entropy_coef * entropy if phase_ent is None else weighted_entropy / actors
    stats = dict(policy_loss=policy_loss, entropy=entropy, value_loss=value_loss,
                 clip_fraction=0.0, old_kl=0.0,
                 loss=policy_loss - entropy_bonus + value_coef * value_loss)
    if entropy_report is not None:
        stats["phase_entropy"] = entropy_report.report(counts, entropy_coef, phase_ent)
    return stats, counts


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _has_training_signal(steps):
    # Forced GRPO decisions have neither a policy objective nor critic weight.
    return any(len(step.prior) > 1 or step.critic_weight > 0 for step in steps)


def _adam(model, steps, rng, rate, epochs, batch_size, settings, stability, *,
          persist_adam=False, adam_state=None):
    if adam_state is None:
        first = {name: np.zeros_like(weight) for name, weight in model.params.items()}
        second = {name: np.zeros_like(weight) for name, weight in model.params.items()}
        head_times = np.zeros(len(KINDS), dtype="<i8" if persist_adam else int)
        branch_times = [0] * len(model.params.get("ctx_up", (0, 0)))
        obs_times = {}
        iteration = 0
    else:
        from . import jc_ppo_deep as deep
        first = {name: adam_state[f"adam_first_{name}"].astype(np.float64) for name in model.params}
        second = {name: adam_state[f"adam_second_{name}"].astype(np.float64) for name in model.params}
        head_times = adam_state["adam_head_times"].copy()
        branch_times = adam_state["adam_branch_times"].tolist()
        obs_names = deep._room_adam_observations("obs_item_gate_w" in model.params)
        obs_times = dict(zip(obs_names, adam_state["adam_obs_times"].tolist()))
        iteration = adam_state["adam_iteration"].item()
    if persist_adam and iteration + epochs * ((len(steps) + batch_size - 1) // batch_size) > np.iinfo(np.int64).max:
        raise ValueError("Room Adam clocks would overflow")
    isolated = _isolated_readouts(settings)
    aux_fp64 = settings.get("aux_coef", 0.1) and "aux_w" in model.params and any(
        step.aux_supervise for step in steps)
    norm_dtype = "float64" if aux_fp64 else "float32"
    for _ in range(epochs):
        order = rng.permutation(len(steps))
        for start in range(0, len(steps), batch_size):
            selection = [steps[index] for index in order[start:start + batch_size]]
            if not _has_training_signal(selection):
                continue
            grad = {name: np.zeros_like(weight) for name, weight in model.params.items()}
            kl = [0.0, 0] if stability.target_kl is not None else None
            _, _, active = _batch(model, selection, grad=grad, kl=kl, **settings)
            if kl is not None and stability.minibatch_kl(*kl):
                break
            if stability.max_grad_norm is not None:
                norm = math.sqrt(sum(float(np.dot(row, row)) for name, weight in grad.items()
                                     if name not in isolated
                                     for row in np.nditer(weight, flags=["external_loop", "buffered"],
                                                          op_dtypes=[norm_dtype], casting="unsafe",
                                                          buffersize=1024 * 1024)))
                scale = stability.gradient_scale(norm)
                if scale < 1:
                    for name, weight in grad.items():
                        if name not in isolated:
                            weight *= scale
            params = {name: weight.copy() for name, weight in model.params.items()}
            iteration += 1
            head_times[active] += 1
            branches = _context_branches(selection, params) if "ctx_self" in params else []
            for branch in branches:
                branch_times[branch] += 1
            observations = _observation_params(selection, params) if "obs_up" in params else ()
            for name in observations:
                obs_times[name] = obs_times.get(name, 0) + 1
            skipped = _inactive_readouts(params, selection, settings)
            for name in params:
                if not np.isfinite(grad[name]).all():
                    raise ValueError(f"nonfinite gradient for {name}")
                if name in skipped:
                    continue
                if name == "heads":
                    updates = [(active, head_times[active, None])]
                elif "ctx_self" in params and name.startswith("ctx_"):
                    updates = [(b, branch_times[b]) for b in branches]
                elif name.startswith("obs_"):
                    updates = [(slice(None), obs_times[name])] if name in observations else []
                else:
                    updates = [(slice(None), iteration)]
                for rows, time in updates:
                    change = grad[name][rows]
                    first[name][rows] = 0.9 * first[name][rows] + 0.1 * change
                    second[name][rows] = 0.999 * second[name][rows] + 0.001 * change ** 2
                    mean = first[name][rows] / (1 - 0.9 ** time)
                    variance = second[name][rows] / (1 - 0.999 ** time)
                    params[name][rows] -= rate * mean / (np.sqrt(variance) + 1e-8)
            model = _with_params(model, params)
            stability.minibatches += 1
        if stability.finish_epoch():
            break
    if not persist_adam:
        return model
    from . import jc_ppo_deep as deep
    state = deep._adam_clocks(iteration, head_times, branch_times, obs_times, item_gate=model.item_gate)
    for moment, arrays in (("first", first), ("second", second)):
        state.update((f"adam_{moment}_{name}", array.astype("<f4")) for name, array in arrays.items())
    deep._validate_adam_state(state, **model._layout())
    return model, state


def update(model, episodes, *, gamma=1.0, gae_lambda=0.95, clip=0.2, entropy_coef=0.01,
           value_coef=0.5, learning_rate=3e-4, epochs=4, batch_size=32, seed=0, replay_after=True,
           normalize_advantages: bool | None = None, advantage_clip: float | None = None,
           max_grad_norm: float | None = None, value_loss_type: str | None = None,
           huber_delta: float | None = None, value_clip: float | None = None, target_kl: float | None = None,
           aux_coef: float | None = None, dual_clip: float | None = None,
           pbrs_mode: str | None = None, pbrs_beta: float | None = None,
           pbrs_phase_gate: bool | None = None, phase_entropy_coefs: dict[str, float] | None = None,
           fail_head_coef: float | None = None, cond_value_coef: float | None = None,
           bimodal_blend_alpha: float | None = None, bimodal_detach_trunk: bool | None = None,
           popart: bool | None = None, popart_state: PopArtState | None = None,
           persist_adam=False, adam_state=None):
    """Run mini-batch clipped PPO from one frozen rollout model.

    Episodes have steps, terminal_reward, failed and deck_mode (fixed/open).
    A fixed opening omits deck steps. An open opening records five consecutive
    initial deck decisions with their own legal prefix options and logp.
    Successful rewards are centered race-time returns (higher is better).
    The caller supplies negative failure rewards below the successful returns.
    For gamma=1, an optional step fork_baseline overrides its actor advantage
    with terminal_reward minus the independent same-state MC baseline. Without
    a fork override, each sampled deck prefix gets full terminal credit minus
    its old value. The critic regresses the real-trajectory GAE targets.
    Actor-only GRPO episodes contribute their supplied final-shop advantages.
    Finished careers may supply eight auxiliary labels for a model with aux heads.
    aux_coef overrides UMA_PPO_AUX_COEF (default 0.1). Zero skips the auxiliary objective.
    dual_clip overrides UMA_PPO_DUAL_CLIP (default off). Zero uses standard PPO.
    Auxiliary losses are reported before and after replay. After is None when
    supervision is active and replay_after=False skips post-update metrics.
    PBRS is opt-in. Phase entropy coefficients weight raw entropy in the loss.
    The report normalizes entropy over decisions with multiple legal options.
    Record raw behavior values using the current blend or PopArt state before
    calling update. Resume PopArt with PopArtState.from_dict(report["popart"]["state"]).
    Returns a frozen model and report, plus Room Adam state if persist_adam=True.
    """
    gamma = _unit_interval(gamma, "gamma")
    gae_lambda = _unit_interval(gae_lambda, "gae_lambda")
    clip = _unit_interval(clip, "clip")
    entropy_coef = v3._number(entropy_coef, "entropy_coef")
    value_coef = v3._number(value_coef, "value_coef")
    learning_rate = v3._number(learning_rate, "learning_rate", positive=True)
    epochs = _integer(epochs, "epochs")
    batch_size = _integer(batch_size, "batch_size")
    if not 0 < clip < 1 or min(entropy_coef, value_coef) < 0:
        raise ValueError("clip must be in (0, 1) and loss coefficients must be nonnegative")
    episodes = list(episodes)
    aux_coef = _resolve_aux_coef(aux_coef)
    if persist_adam:
        from . import jc_ppo_deep as deep
        if getattr(model, "architecture", None) not in deep.ROOM_ARCHITECTURES:
            raise ValueError("persistent Adam requires a Room policy")
        if adam_state is not None:
            deep._validate_adam_state(adam_state, **model._layout())
    elif adam_state is not None:
        raise ValueError("adam_state requires persist_adam=True")
    bimodal_blend_alpha = _blend_alpha(bimodal_blend_alpha)
    bimodal, popart_state = _critic_options(
        model, fail_head_coef=fail_head_coef, cond_value_coef=cond_value_coef,
        bimodal_blend_alpha=bimodal_blend_alpha, bimodal_detach_trunk=bimodal_detach_trunk,
        popart=popart, popart_state=popart_state)
    config = jc_pbrs.resolve_pbrs_config(pbrs_mode=pbrs_mode, pbrs_beta=pbrs_beta, pbrs_phase_gate=pbrs_phase_gate)
    phase_ent = _phase_entropy_vector(entropy_coef, phase_entropy_coefs)
    steps, forks, deck_credits, failures, openings, pbrs = _prepare(
        model, episodes, gamma, gae_lambda, pbrs_config=config, rollout_blend_alpha=bimodal_blend_alpha,
        legacy_pbrs_diagnostics=bimodal is None, include_aux=bool(aux_coef and "aux_w" in model.params))
    supervised_steps = sum(step.aux_supervise for step in steps)
    options = _stability_options(normalize_advantages=normalize_advantages, advantage_clip=advantage_clip,
                                 max_grad_norm=max_grad_norm, value_loss_type=value_loss_type,
                                 huber_delta=huber_delta, value_clip=value_clip, target_kl=target_kl,
                                 dual_clip=dual_clip)
    advantage_stats = _normalize_advantages(steps, options["normalize_advantages"], options["advantage_clip"])
    stability = _StabilityReport(options["max_grad_norm"], options["target_kl"])
    dual_report = _DualClipReport(options.get("dual_clip"))
    settings = dict(clip=clip, entropy_coef=entropy_coef, phase_ent=phase_ent, value_coef=value_coef,
                    aux_coef=aux_coef, dual_clip=dual_report.coef,
                    **{k: options[k] for k in ("value_loss_type", "huber_delta", "value_clip")})
    training_model, rescale = model, None
    if bimodal is not None:
        settings["bimodal"] = bimodal
    if popart_state is not None:
        training_model, adam_state, rescale = _rescale_popart(model, steps, popart_state, adam_state)
        settings["popart_state"] = popart_state
    before, counts, _ = _batch(training_model, steps, replay=True, phase_entropy=True, **settings)
    adam_settings = dict(settings, dual_report=dual_report)
    adam_options = dict(persist_adam=True, adam_state=adam_state) if persist_adam else {}
    result = _adam(training_model, steps, np.random.default_rng(seed), learning_rate, epochs, batch_size,
                   adam_settings, stability, **adam_options)
    if persist_adam:
        trained, adam_state = result
    else:
        trained = result
    metrics, after = {}, {"replayed": False}
    if replay_after or bimodal is not None or popart_state is not None:
        metrics, _, _ = _batch(trained, steps, phase_entropy=replay_after, **settings)
        if replay_after:
            after = metrics
    delta = trained.params["heads"] - model.params["heads"]
    critic_report = _critic_metrics(before, after, metrics, popart_state, rescale)
    report = {
        "episodes": len(episodes), "failed_episodes": failures, "steps": len(steps),
        "actor_samples": dict(zip(KINDS, counts.tolist())),
        "actor_head_delta": dict(zip(KINDS, np.linalg.norm(delta, axis=1).tolist())),
        "deck_steps": sum(opening["step_count"] for opening in openings),
        "open_episodes_with_deck": len(openings), "deck_openings": openings,
        "deck_credit_count": deck_credits,
        "fork_baseline_count": len(forks), "fork_override_count": sum(row["applied"] for row in forks),
        "fork_overrides": forks, "before": before, "after": after,
        "pbrs": pbrs, "phase_entropy": {"before": before.pop("phase_entropy"), "after": after.pop("phase_entropy", None)},
        **_aux_metrics(before, metrics, aux_coef, supervised_steps),
        "advantage_stats": advantage_stats, "dual_clip": dual_report.metrics(),
        **stability.metrics(), **critic_report,
    }
    return (trained, report, adam_state) if persist_adam else (trained, report)


def serialize(model):
    return {**v3.serialize(model), "schema": SCHEMA}


def deserialize(payload):
    """Validate an exact 256-wide PPO checkpoint and freeze its float64 weights."""
    metadata = {
        "schema": SCHEMA, "feature_schema": v3.FEATURE_SCHEMA, "hidden_size": HIDDEN_SIZE,
        "kinds": list(KINDS), "feature_dim": v3.FEATURE_DIM, "card_dim": v3.CARD_DIM,
        "max_cards": v3.MAX_CARDS, "token_dim": v3.TOKEN_DIM,
    }
    if (not isinstance(payload, Mapping) or payload.keys() != metadata.keys() | {"params", "card_fields"}
            or any(type(payload[key]) is not type(value) or payload[key] != value
                   for key, value in metadata.items())):
        raise ValueError("PPO checkpoint schema or dimensions do not match")
    v3._card_fields(payload["card_fields"])
    weights = payload["params"]
    if not isinstance(weights, Mapping) or weights.keys() != _SHAPES.keys():
        raise ValueError("unexpected PPO checkpoint parameter keys")
    params = {name: v3._array(weights[name], name).copy() for name in _SHAPES}
    if any(params[name].shape != shape for name, shape in _SHAPES.items()):
        raise ValueError("PPO checkpoint parameter shape mismatch")
    return _model(params)


def save_model(model, path):
    """Atomically write a deterministic UTF-8 JSON checkpoint."""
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


def load_model(path):
    with Path(path).open(encoding="utf-8") as source:
        return deserialize(json.load(source, object_pairs_hook=v3._unique_keys))
