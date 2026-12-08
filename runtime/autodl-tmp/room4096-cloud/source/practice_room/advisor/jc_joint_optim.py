"""CPU NumPy, on-policy terminal-return updates for the shared Japan Cup MLP."""

from collections import defaultdict
from dataclasses import replace
import math
from numbers import Integral

import numpy as np

from .jc_joint_model import KINDS, _number, _option_inputs, _phase, _temperature, _vector


def _advantages(count, rewards, advantages, groups):
    returns = None if rewards is None else np.asarray(_vector(rewards, count, "rewards"))
    if advantages is not None:
        if groups is not None:
            raise ValueError("groups apply only when deriving advantages from rewards")
        return returns, np.asarray(_vector(advantages, count, "advantages"))
    if returns is None:
        raise ValueError("a reward or advantage is required for every episode")
    groups = [None] * count if groups is None else list(groups)
    if len(groups) != count:
        raise ValueError("groups must have one entry per episode")
    indices = defaultdict(list)
    for index, group in enumerate(groups):
        indices[group].append(index)
    values = np.zeros(count)
    for peers in indices.values():
        if len(peers) > 1:
            samples = returns[peers]
            # r_i - mean(other r) equals a scaled, centered return.
            values[peers] = (samples - samples.mean()) * (len(peers) / (len(peers) - 1))
    return returns, values


def _collect(model, traces, advantages, prior_bonus):
    batches = {kind: [] for kind in KINDS}
    singletons = dict.fromkeys(KINDS, 0)
    for episode, advantage in zip(traces, advantages):
        for step in episode:
            kind = step["kind"]
            phase = _phase(model, kind)
            options = step["options"]
            selected = step["selected"]
            if (isinstance(selected, bool) or not isinstance(selected, Integral)
                    or not 0 <= selected < len(options)):
                raise ValueError("selected must index the rollout candidates")
            inputs = [_option_inputs(model, phase, option) for option in options]
            if prior_bonus:
                inputs = [(row, offset + prior_bonus * float(option["prior"]))
                          for (row, offset), option in zip(inputs, options)]
            if len(inputs) == 1:
                singletons[kind] += 1
            else:
                batches[kind].append((inputs, selected, advantage))
    return batches, singletons


def _phase_gradient(weight, bias, phase, batch, temperature):
    """Vectorize ragged candidate sets using one segment per decision."""
    lengths = np.array([len(inputs) for inputs, _, _ in batch])
    starts = np.cumsum(lengths) - lengths
    selected = starts + [index for _, index, _ in batch]
    values = np.asarray([advantage for _, _, advantage in batch])
    rows, priors = zip(*(row for inputs, _, _ in batch for row in inputs))
    x = np.asarray(rows)
    output = np.asarray(phase.output)
    hidden = np.tanh(x @ weight.T + (bias + phase.bias))
    scores = hidden @ output + priors
    centered = (scores - np.repeat(np.maximum.reduceat(scores, starts), lengths)) / temperature
    weights = np.exp(centered)
    totals = np.add.reduceat(weights, starts)
    probabilities = weights / np.repeat(totals, lengths)

    # Mean policy gradient within this phase, excluding forced choices.
    derivative = -probabilities
    derivative[selected] += 1
    derivative *= np.repeat(values / (len(batch) * temperature), lengths)
    hidden_gradient = derivative[:, None] * output * (1 - hidden**2)
    objective = np.mean(values * (centered[selected] - np.log(totals)))
    return hidden_gradient.T @ x, hidden_gradient.sum(axis=0), hidden.T @ derivative, objective


def optimize(model, traces, rewards=None, *, advantages=None, groups=None, temperature=1.0,
             prior_bonus=0.0, learning_rate=0.05, clip_norm=1.0, normalize_advantages=True):
    """Return (updated_model, report) after one update from on-policy episode traces.

    Each trace is a sequence of {"kind", "options", "selected"} decisions in one
    completed episode. "selected" is the zero-based index sampled from the
    options' softmax at this same model and temperature. If rollout added
    prior_bonus * candidate prior to each logit before softmax, pass that same
    prior_bonus for this batch. Use negative mean raw
    race seconds as rewards so larger returns are better. Optionally supply
    group IDs for leave-one-out baselines; a group of one gets zero advantage.
    Explicit advantages replace this baseline. Rewards can still be supplied
    alongside them for the report. The input model is left intact.
    """
    temperature = _temperature(temperature)
    prior_bonus = _number(prior_bonus, "prior_bonus")
    learning_rate = _number(learning_rate, "learning_rate")
    clip_norm = _number(clip_norm, "clip_norm")
    if learning_rate <= 0 or clip_norm <= 0:
        raise ValueError("learning_rate and clip_norm must be positive")
    traces = tuple(traces)
    if not traces:
        raise ValueError("at least one episode trace is required")
    returns, values = _advantages(len(traces), rewards, advantages, groups)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite episode advantages")
    if normalize_advantages:
        peak = float(np.max(np.abs(values)))
        if peak > 1e-6:
            scaled = values / peak
            values = scaled / math.sqrt(float(np.mean(scaled**2)))
    batches, singletons = _collect(model, traces, values, prior_bonus)
    active_count = sum(bool(batch) for batch in batches.values()) or 1

    weight = np.asarray(model.shared_weight)
    bias = np.asarray(model.shared_bias)
    weight_gradient = np.zeros_like(weight)
    bias_gradient = np.zeros_like(bias)
    phase_gradients = {}
    objectives = {}
    dimensions = model.dimensions
    for kind, batch in batches.items():
        if batch:
            width = dimensions[kind]
            dw, db, do, objective = _phase_gradient(
                weight[:, :width], bias, model.phases[kind], batch, temperature)
            weight_gradient[:, :width] += dw / active_count
            bias_gradient += db / active_count
            phase_gradients[kind] = (db / active_count, do / active_count)
            objectives[kind] = float(objective)

    blocks = [weight_gradient, bias_gradient]
    blocks.extend(block for gradients in phase_gradients.values() for block in gradients)
    gradient_norm = math.hypot(*(float(np.linalg.norm(block)) for block in blocks))
    if not math.isfinite(gradient_norm) or not all(map(math.isfinite, objectives.values())):
        raise ValueError("nonfinite joint policy gradient or objective")
    step_size = learning_rate
    if gradient_norm > clip_norm:
        step_size *= clip_norm / gradient_norm

    new_weight = weight + step_size * weight_gradient
    new_bias = bias + step_size * bias_gradient
    if not np.isfinite(new_weight).all() or not np.isfinite(new_bias).all():
        raise ValueError("nonfinite shared parameter update")
    phases = dict(model.phases)
    report = {}
    for kind in KINDS:
        bias_delta = output_delta = 0.0
        if kind in phase_gradients:
            phase = phases[kind]
            db, do = phase_gradients[kind]
            local_bias = phase.bias + step_size * db
            output = phase.output + step_size * do
            if not np.isfinite(local_bias).all() or not np.isfinite(output).all():
                raise ValueError(f"nonfinite {kind} parameter update")
            bias_delta = math.hypot(*(local_bias - phase.bias))
            output_delta = math.hypot(*(output - phase.output))
            phases[kind] = replace(phase, bias=tuple(local_bias.tolist()),
                                   output=tuple(output.tolist()))
        report[kind] = {
            "decisions": len(batches[kind]),
            "forced_decisions": singletons[kind],
            "objective": objectives.get(kind),
            "bias_delta_l2": bias_delta,
            "output_delta_l2": output_delta,
        }

    updated = replace(model, shared_weight=tuple(map(tuple, new_weight.tolist())),
                      shared_bias=tuple(new_bias.tolist()), phases=phases)
    return updated, {
        "episodes": len(traces),
        "reward_mean": None if returns is None else float(returns.mean()),
        "reward_min": None if returns is None else float(returns.min()),
        "reward_max": None if returns is None else float(returns.max()),
        "nonzero_advantage_episodes": int(np.count_nonzero(values)),
        "temperature": temperature,
        "prior_bonus": prior_bonus,
        "gradient_norm": gradient_norm,
        "gradient_clipped": gradient_norm > clip_norm,
        "shared_weight_delta_l2": math.hypot(*(new_weight - weight).flat),
        "shared_bias_delta_l2": math.hypot(*(new_bias - bias)),
        "phases": report,
    }
