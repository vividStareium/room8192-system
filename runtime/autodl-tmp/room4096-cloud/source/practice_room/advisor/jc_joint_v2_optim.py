"""Offline fitting for the current joint Japan Cup model format."""

from collections import Counter
from dataclasses import dataclass, replace
import math
from numbers import Integral

import numpy as np

from . import jc_joint_model as joint, jc_joint_optim


@dataclass(frozen=True)
class _Batch:
    features: np.ndarray
    rule_scores: np.ndarray
    lengths: np.ndarray
    starts: np.ndarray
    selected: np.ndarray
    tie_first: np.ndarray


def _zero_prior(model):
    if model.prior_weight != 0.0:
        raise ValueError("joint v2 requires deployable prior_weight=0")


def _positive(value, name):
    value = joint._number(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _selection(step):
    options = step["options"]
    selected = step["selected"]
    if (isinstance(selected, bool) or not isinstance(selected, Integral)
            or not 0 <= selected < len(options)):
        raise ValueError("selected must be an index in options")
    return options, int(selected)


def _example(model, step):
    kind = step["kind"]
    phase = joint._phase(model, kind)
    options, selected = _selection(step)
    # The deployed ranker resolves ties using str(id).
    ids = [str(option["id"]) for option in options]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique within a decision")
    order = sorted(range(len(options)), key=ids.__getitem__)
    rows = [joint._option_inputs(model, phase, options[i])[0] for i in order]
    rules = [float(options[i]["prior"]) for i in order]
    if kind == "deck" and any(rules):
        raise ValueError("deck candidates must have zero prior")
    return rows, rules, order.index(selected)


def _prepare(model, traces):
    examples = {kind: [] for kind in joint.KINDS}
    forced = dict.fromkeys(joint.KINDS, 0)
    for episode in traces:
        for step in episode:
            rows, rules, selected = _example(model, step)
            kind = step["kind"]
            if len(rows) == 1:
                forced[kind] += 1
            else:
                examples[kind].append((rows, rules, selected))
    batches = {}
    for kind, decisions in examples.items():
        if decisions:
            lengths = np.asarray([len(rows) for rows, _, _ in decisions])
            starts = np.cumsum(lengths) - lengths
            batches[kind] = _Batch(
                np.asarray([row for rows, _, _ in decisions for row in rows]),
                np.asarray([rule for _, rules, _ in decisions for rule in rules]),
                lengths, starts, starts + [selected for _, _, selected in decisions],
                np.arange(lengths.sum()),
            )
    if not batches:
        raise ValueError("at least one decision with multiple candidates is required")
    return batches, forced


def _parameters(model):
    return (
        np.asarray(model.shared_weight), np.asarray(model.shared_bias),
        np.asarray([model.phases[kind].bias for kind in joint.KINDS]),
        np.asarray([model.phases[kind].output for kind in joint.KINDS]),
    )


def _updated_model(model, params):
    if not all(np.isfinite(block).all() for block in params):
        raise ValueError("nonfinite joint v2 parameter update")
    weight, bias, local_bias, output = params
    phases = {
        kind: replace(model.phases[kind], bias=tuple(local_bias[i].tolist()),
                      output=tuple(output[i].tolist()))
        for i, kind in enumerate(joint.KINDS)
    }
    return replace(model, shared_weight=tuple(map(tuple, weight.tolist())),
                   shared_bias=tuple(bias.tolist()), phases=phases)


def _norm(*blocks):
    norm = math.hypot(*(float(np.linalg.norm(block.ravel())) for block in blocks))
    if not math.isfinite(norm):
        raise ValueError("nonfinite joint v2 gradient or parameter delta")
    return norm


def _forward(params, i, features):
    weight, bias, local_bias, output = params
    hidden = np.tanh(features @ weight[:, :features.shape[1]].T + (bias + local_bias[i]))
    return hidden, hidden @ output[i]


def _probabilities(scores, batch):
    peaks = np.maximum.reduceat(scores, batch.starts)
    centered = scores - np.repeat(peaks, batch.lengths)
    log_probs = centered - np.repeat(
        np.log(np.add.reduceat(np.exp(centered), batch.starts)), batch.lengths)
    if not np.isfinite(log_probs).all():
        raise ValueError("nonfinite joint v2 log probabilities")
    return log_probs, np.exp(log_probs), peaks


def _diagnostics(scores, log_probs, peaks, batch):
    winners = np.minimum.reduceat(
        np.where(scores == np.repeat(peaks, batch.lengths),
                 batch.tie_first, scores.size), batch.starts)
    return {
        "hit_rate": float(np.mean(winners == batch.selected)),
        "cross_entropy": float(-np.mean(log_probs[batch.selected])),
    }, winners


def _objective(params, batches, targets=None, *, diagnostics=False):
    gradients = tuple(np.zeros_like(block) for block in params)
    dw, db, dlocal, dout = gradients
    stats = {}
    for i, kind in enumerate(joint.KINDS):
        if kind not in batches:
            continue
        batch = batches[kind]
        hidden, logits = _forward(params, i, batch.features)
        log_probs, derivative, peaks = _probabilities(logits, batch)
        if targets is None:
            derivative[batch.selected] -= 1.0
        else:
            derivative -= targets[kind][1]
        derivative /= len(batch.starts)
        hidden_gradient = derivative[:, None] * params[3][i] * (1.0 - hidden**2)
        phase_dw = hidden_gradient.T @ batch.features
        phase_db = hidden_gradient.sum(axis=0)
        phase_dout = hidden.T @ derivative
        dw[:, :batch.features.shape[1]] += phase_dw / len(batches)
        db += phase_db / len(batches)
        dlocal[i] = phase_db / len(batches)
        dout[i] = phase_dout / len(batches)
        if diagnostics:
            learned, winners = _diagnostics(logits, log_probs, peaks, batch)
            rules = np.tanh(batch.rule_scores)
            rule_log_probs, _, rule_peaks = _probabilities(rules, batch)
            rule_only, rule_winners = _diagnostics(rules, rule_log_probs, rule_peaks, batch)
            stats[kind] = {
                "full": learned,
                "residual_only": dict(learned),
                "rule_only": rule_only,
                "deployment_prior_logit_max_abs": 0.0,
                "residual_logit_mean_span": float(np.mean(
                    peaks - np.minimum.reduceat(logits, batch.starts))),
                "winner_disagrees_with_rule_rate": float(np.mean(winners != rule_winners)),
                "shared_gradient_l2": _norm(phase_dw, phase_db),
                "head_bias_gradient_l2": _norm(phase_db),
                "head_output_gradient_l2": _norm(phase_dout),
            }
            if targets is not None:
                target_log_probs, target_probs = targets[kind]
                divergence = np.add.reduceat(target_probs * (target_log_probs - log_probs),
                                            batch.starts)
                stats[kind]["anchor_kl"] = max(0.0, float(np.mean(divergence)))
    return gradients, stats


def _phase_report(batches, forced, before, after, old, new):
    return {
        kind: {
            "decisions": len(batches[kind].starts) if kind in batches else 0,
            "forced_decisions": forced[kind],
            "objective_weight": 1 / len(batches) if kind in batches else 0.0,
            "before": before.get(kind),
            "after": after.get(kind),
            "head_bias_delta_l2": _norm(new[2][i] - old[2][i]),
            "head_output_delta_l2": _norm(new[3][i] - old[3][i]),
        }
        for i, kind in enumerate(joint.KINDS)
    }


def behavior_clone(traces, *, dimensions=None, seed=0, hidden_size=32, epochs=48,
                   learning_rate=0.008, clip_norm=1.0, metadata=None):
    """Fit teacher indices by cross-entropy and return (JointModel, JSON report).

    Each trace is an iterable of {kind, options, selected} decisions. Use the
    selected index in the original candidate order. The caller supplies the
    old coach's labels, including any deck labels derived from paired returns.
    Forced steps are counted separately. Every phase needs a real choice and
    receives equal weight in every full-batch Adam update.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    learning_rate = _positive(learning_rate, "learning_rate")
    clip_norm = _positive(clip_norm, "clip_norm")
    if dimensions is None:
        from .jc_joint_actions import FEATURE_DIMS
        dimensions = FEATURE_DIMS
    model = joint.initialize(dimensions, seed=seed, hidden_size=hidden_size,
                             prior_weight=0.0, metadata=metadata)
    batches, forced = _prepare(model, traces)
    missing = [kind for kind in joint.KINDS if kind not in batches]
    if missing:
        raise ValueError(f"warm traces lack multi-candidate choices for: {', '.join(missing)}")
    old = _parameters(model)
    params = old
    first = tuple(np.zeros_like(block) for block in params)
    second = tuple(np.zeros_like(block) for block in params)
    clipped_steps = 0
    for epoch in range(1, epochs + 1):
        gradient, stats = _objective(params, batches, diagnostics=epoch == 1)
        norm = _norm(*gradient)
        if epoch == 1:
            before, initial_norm = stats, norm
        if norm > clip_norm:
            gradient = tuple(block * (clip_norm / norm) for block in gradient)
            clipped_steps += 1
        first = tuple(0.9 * m + 0.1 * g for m, g in zip(first, gradient))
        second = tuple(0.999 * v + 0.001 * g**2 for v, g in zip(second, gradient))
        params = tuple(p - learning_rate * (m / (1.0 - 0.9**epoch))
                       / (np.sqrt(v / (1.0 - 0.999**epoch)) + 1e-8)
                       for p, m, v in zip(params, first, second))
    gradient, after = _objective(params, batches, diagnostics=True)
    phases = _phase_report(batches, forced, before, after, old, params)
    unchanged = [kind for kind in joint.KINDS if phases[kind]["head_output_delta_l2"] == 0.0]
    if unchanged:
        raise ValueError(f"warm cloning did not update the output heads for: {', '.join(unchanged)}")
    return _updated_model(model, params), {
        "seed": seed, "hidden_size": hidden_size, "epochs": epochs,
        "learning_rate": learning_rate, "clip_norm": clip_norm,
        "prior_weight": model.prior_weight, "clipped_steps": clipped_steps,
        "gradient_norm_before": initial_norm, "gradient_norm_after": _norm(*gradient),
        "shared_weight_delta_l2": _norm(params[0] - old[0]),
        "shared_bias_delta_l2": _norm(params[1] - old[1]),
        "phases": phases,
    }


def rollout_probabilities(model, kind, options, *, temperature=1.0, prior_bonus=0.0):
    """Return the policy-gradient sampling distribution in candidate order."""
    _zero_prior(model)
    prior_bonus = joint._number(prior_bonus, "prior_bonus")
    options = tuple(options)
    if not options:
        raise ValueError("sampling requires at least one candidate")
    rules = [joint._number(option["prior"], "candidate prior") for option in options]
    if kind == "deck" and any(rules):
        raise ValueError("deck candidates must have zero prior")
    logits = joint.score_options(model, kind, options)
    return joint.action_probabilities(
        [logit + prior_bonus * rule for logit, rule in zip(logits, rules)],
        temperature,
    )


def joint_update(model, traces, raw_seconds, *, groups, anchor_model, anchor_traces,
                 temperature=1.0, prior_bonus=0.0, learning_rate=0.025,
                 clip_norm=1.0, anchor_learning_rate=0.01):
    """Update on same-seed terminal returns, then take one warm-anchor KL step.

    Supply one 36-race raw-seconds sequence and one opening seed in groups per
    episode. Use rollout_probabilities with the same model, temperature and
    bonus for sampling. Store the chosen probability as step["probability"],
    and optionally the full vector as step["probabilities"]. Pass the original
    warm model and teacher traces as the fixed deployment-policy anchor.
    """
    _zero_prior(model)
    _zero_prior(anchor_model)
    temperature = joint._temperature(temperature)
    prior_bonus = joint._number(prior_bonus, "prior_bonus")
    anchor_learning_rate = _positive(anchor_learning_rate, "anchor_learning_rate")
    if (anchor_model.dimensions != model.dimensions
            or anchor_model.feature_version != model.feature_version):
        raise ValueError("anchor feature contract must match the rollout model")
    for kind in joint.KINDS:
        if (anchor_model.phases[kind].center != model.phases[kind].center
                or anchor_model.phases[kind].scale != model.phases[kind].scale):
            raise ValueError("anchor normalizers must match the rollout model")
    traces = [tuple(episode) for episode in traces]
    groups = list(groups)
    panels = [joint._vector(seconds, 36, "raw race seconds") for seconds in raw_seconds]
    if not traces or len(traces) != len(groups) or len(traces) != len(panels):
        raise ValueError("each episode requires one same-seed group and one timing panel")
    if any(not episode for episode in traces) or any(size < 2 for size in Counter(groups).values()):
        raise ValueError("every opening requires at least two nonempty same-seed traces")
    if any(value <= 0 for panel in panels for value in panel):
        raise ValueError("raw race seconds must be positive")
    verified = dict.fromkeys(joint.KINDS, 0)
    verified_full = 0
    max_error = 0.0
    for episode in traces:
        for step in episode:
            kind = step["kind"]
            options, selected = _selection(step)
            if len({str(option["id"]) for option in options}) != len(options):
                raise ValueError("candidate IDs must be unique within a decision")
            probs = rollout_probabilities(model, kind, options, temperature=temperature,
                                          prior_bonus=prior_bonus)
            recorded = joint._number(step.get("probability"), "sampled probability")
            if not 0 < recorded <= 1 or not math.isclose(
                    recorded, probs[selected], rel_tol=1e-9, abs_tol=0.0):
                raise ValueError(f"{kind} sampled probability does not replay")
            max_error = max(max_error, abs(recorded - probs[selected]))
            if "probabilities" in step:
                full = joint._vector(step["probabilities"], len(probs), "sampling distribution")
                if any(not 0 <= value <= 1 or not math.isclose(
                        value, expected, rel_tol=1e-9, abs_tol=0.0)
                       for value, expected in zip(full, probs)):
                    raise ValueError(f"{kind} sampling distribution does not replay")
                verified_full += 1
            verified[kind] += 1
    seconds = [math.fsum(panel) / len(panel) for panel in panels]
    batches, forced = _prepare(model, anchor_traces)
    anchor = _parameters(anchor_model)
    targets = {}
    for i, kind in enumerate(joint.KINDS):
        if kind in batches:
            batch = batches[kind]
            _, logits = _forward(anchor, i, batch.features)
            targets[kind] = _probabilities(logits, batch)[:2]
    updated, policy_report = jc_joint_optim.optimize(
        model, traces, [-value for value in seconds], groups=groups, temperature=temperature,
        prior_bonus=prior_bonus, learning_rate=learning_rate, clip_norm=clip_norm)
    params = _parameters(updated)
    gradient, before = _objective(params, batches, targets, diagnostics=True)
    norm = _norm(*gradient)
    anchor_step = anchor_learning_rate / max(1.0, norm / clip_norm)
    result = tuple(p - anchor_step * g for p, g in zip(params, gradient))
    _, after = _objective(result, batches, targets, diagnostics=True)
    return _updated_model(updated, result), {
        "mean_raw_seconds_by_episode": seconds,
        "probability_replay": {"verified_by_phase": verified, "verified_full_vectors": verified_full,
                               "max_selected_abs_error": max_error},
        "policy_gradient": policy_report,
        "anchor": {"gradient_norm": norm, "effective_step_size": anchor_step,
                   "phases": _phase_report(batches, forced, before, after, params, result)},
    }
