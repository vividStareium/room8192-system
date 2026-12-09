"""Round 5C-2 surrogate, backend parity and paired failure-cliff ablation."""

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_torch as ppo
from test_phase_a_ppo_opt import model, options, tensor_factory, torch_threads
from test_r3_phase_c_critic_popart import _adam_state
from test_r5_phase_c1_aux_parity import _compare_arrays, _compare_report, _format_ci


CLIP = 0.2
COEF = 3.0
CLIFF = -20.0
ISOLATED = dict(aux_coef=0.0, pbrs_mode="off", fail_head_coef=0.0,
                cond_value_coef=0.0, bimodal_blend_alpha=0.0, popart=False)


def _torch_update(model, episodes, **kwargs):
    return ppo.update(model, episodes, device="torch-cpu", **kwargs)


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_config_resolution(update, model, monkeypatch):
    monkeypatch.delenv("UMA_PPO_DUAL_CLIP", raising=False)
    _, report = update(model, [], epochs=1)
    assert report["dual_clip"] == dict(enabled=False, coef=None, dual_clip_count=0,
                                       neg_advantage_count=0, dual_clip_fraction=0.0,
                                       ratio_quantiles=dict.fromkeys(("p50", "p95", "p99", "max"), 1.0))
    for value, expected in (("0", None), ("", None), ("1", 3.0), ("true", 3.0),
                            ("on", 3.0), ("2.5", 2.5)):
        monkeypatch.setenv("UMA_PPO_DUAL_CLIP", value)
        _, report = update(model, [], epochs=1)
        assert report["dual_clip"]["coef"] == expected
        assert report["dual_clip"]["enabled"] is (expected is not None)
    for value in ("0.5", "-2.0", "nan", "inf", "false", "1.0"):
        monkeypatch.setenv("UMA_PPO_DUAL_CLIP", value)
        with pytest.raises(ValueError, match="UMA_PPO_DUAL_CLIP"):
            update(model, [], epochs=1)
    for value in (1.0, 0.5, -2.0, math.nan, math.inf, -math.inf, True, False, np.bool_(False), "3.0"):
        with pytest.raises(ValueError, match="UMA_PPO_DUAL_CLIP"):
            update(model, [], epochs=1, dual_clip=value)
    for value, expected in ((0, None), (2.75, 2.75)):
        _, report = update(model, [], epochs=1, dual_clip=value)
        assert report["dual_clip"]["coef"] == expected


def _record(policy, choices, draw):
    return core.decide_neural(policy, "turn", choices, rng=SimpleNamespace(random=lambda: draw))


def _episode(records, reward):
    return dict(steps=records, terminal_reward=reward, failed=reward == CLIFF, deck_mode="fixed")


def _conflicting_rewards(policy):
    rng = np.random.default_rng(925)
    phase = core.KINDS.index("turn")
    records = []
    for width in (1, 5, 6):
        choices = options(phase, width, rng)
        for index, choice in enumerate(choices):
            choice["features"][:12] = [2.0 if index == 0 else -2.0] * 12
        records.append(_record(policy, choices, 0.0))
    # Success and cliff trajectories include the same action.
    return [_episode(records, reward) for reward in [CLIFF] + [4.0] * 9]


def _cliff_choices(phase, width, rng, *, item_count=2):
    choices = options(phase, width, rng, item_count=item_count)
    for action, choice in enumerate(choices):
        choice["features"][:16] = [3.0 if action == 0 else -3.0] * 16
        choice["features"][16:32] = [4.0 if width > 2 and action else 0.0] * 16
    return choices


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_disabled_default_and_explicit_zero_are_bit_exact(update, model, monkeypatch):
    monkeypatch.delenv("UMA_PPO_DUAL_CLIP", raising=False)
    episodes = _conflicting_rewards(model)
    kwargs = dict(epochs=3, batch_size=13, persist_adam=True, adam_state=_adam_state(model, warm=True))
    baseline, expected, baseline_adam = update(model, episodes, **kwargs)
    monkeypatch.setenv("UMA_PPO_DUAL_CLIP", "1")
    actual, report, adam = update(model, episodes, dual_clip=0, **kwargs)
    _compare_arrays(actual.params, baseline.params, 0)
    _compare_arrays(adam, baseline_adam, 0)
    assert report == expected
    assert report["dual_clip"]["neg_advantage_count"] > 0


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_all_signs_boundaries_and_extremes(dtype):
    ratios = (0.4, 0.8, 1.0, 1.2, 2.0, 3.0, 4.0)
    deltas = (-1000.0, *(math.log(r) for r in ratios), 1000.0)
    deltas = tuple(math.log1p(-CLIP) if r == math.log(0.8) else
                   math.log1p(CLIP) if r == math.log(1.2) else r for r in deltas)
    as_double = (2.0, -20.0, 0.0)
    batch = [(delta, advantage) for advantage in as_double for delta in deltas]
    x = torch.tensor([delta for delta, _ in batch], dtype=dtype, requires_grad=True)
    a = torch.tensor([advantage for _, advantage in batch], dtype=dtype)
    policy, stopped, dual = ppo._policy_surrogate(torch, x, a, CLIP, COEF)
    policy.sum().backward()
    assert policy.dtype == x.grad.dtype == dtype
    assert torch.isfinite(policy).all() and torch.isfinite(x.grad).all()
    for index, (delta, advantage) in enumerate(batch):
        upper = advantage > 0 and delta > math.log1p(CLIP)
        lower = advantage < 0 and delta < math.log1p(-CLIP)
        ceiling = advantage < 0 and delta > math.log(COEF)
        clipped = upper or lower or ceiling
        safe_ratio = 1.2 if upper else 0.8 if lower else COEF if ceiling else (
            1.0 if advantage == 0.0 else math.exp(delta))
        expected = -safe_ratio * advantage
        expected_grad = 0.0 if clipped else expected
        loss, grad, cpu_clipped = core._clipped_loss(delta, advantage, CLIP, COEF)
        assert cpu_clipped is clipped
        assert loss == pytest.approx(expected, abs=1e-13, rel=0)
        assert grad == pytest.approx(expected_grad, abs=1e-13, rel=0)
        assert bool(stopped[index]) is (clipped or advantage == 0)
        assert bool(dual[index]) is ceiling
        assert policy[index].item() == pytest.approx(expected, abs=1e-13 if dtype == torch.float64 else 5e-6,
                                                     rel=0)
        if expected_grad == 0.0:
            assert x.grad[index].item() == 0.0
        else:
            assert x.grad[index].item() == pytest.approx(expected_grad, abs=5e-6, rel=0)


@pytest.mark.parametrize(("ratio", "advantage"), [(1.05, 2.0), (2.5, -20.0), (4.0, -20.0)])
def test_central_finite_difference(ratio, advantage):
    delta, h = math.log(ratio), 1e-6
    losses = [core._clipped_loss(delta + sign * h, advantage, CLIP, COEF)[0] for sign in (-1, 1)]
    x = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
    a = torch.full_like(x, advantage)
    ppo._policy_surrogate(torch, x, a, CLIP, COEF)[0].backward()
    central = (losses[1] - losses[0]) / (2 * h)
    assert central == pytest.approx(core._clipped_loss(delta, advantage, CLIP, COEF)[1], abs=1e-8, rel=0)
    assert x.grad.item() == pytest.approx(central, abs=1e-8, rel=0)
    if ratio > COEF:
        assert central == x.grad.item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_padded_groups_stop_activity_and_exclude_forced(model, monkeypatch, dtype):
    episode = _conflicting_rewards(model)[0]
    steps = core._prepare(model, [episode], 1.0, 0.95)[0]
    steps = [replace(step, old_log_probs=np.array(
        [-1000.0] + [-math.log(len(step.prior) - 1)] * (len(step.prior) - 1)))
        if len(step.prior) > 1 else replace(step, old_log_probs=np.array([-1000.0])) for step in steps]
    settings = dict(clip=CLIP, dual_clip=COEF, value_coef=0.0, entropy_coef=0.0)
    expected = core._DualClipReport(COEF)
    grads = {name: np.zeros_like(weight) for name, weight in model.params.items()}
    metrics, _, expected_activity = core._batch(model, steps, grad=grads, dual_report=expected, **settings)

    def group_with_forced(chunk, *args, **kwargs):
        yield chunk[0][0], chunk[-1][1], tuple((width, group) for _, width, group in chunk)

    monkeypatch.setattr(ppo, "_loss_groups", group_with_forced)
    tensor = tensor_factory(dtype)
    params = {name: tensor(weight).requires_grad_() for name, weight in model.params.items()}
    fixed = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), str(dtype).split(".")[-1])
    report = core._DualClipReport(COEF)
    parts = []
    actual_activity = ppo._gradients(torch, params, steps, tensor, settings, model.depth, 24,
                                     fixed=fixed, loss_parts=parts, dual_report=report)
    assert not expected_activity.any()
    np.testing.assert_array_equal(actual_activity, expected_activity)
    for weight in params.values():
        if weight.grad is not None:
            assert torch.isfinite(weight.grad).all() and not weight.grad.any()
    assert sum(parts).item() == pytest.approx(metrics["loss"], abs=5e-6, rel=0)
    assert report.metrics() == expected.metrics() == dict(
        enabled=True, coef=COEF, dual_clip_count=2, neg_advantage_count=2, dual_clip_fraction=1.0,
        ratio_quantiles=dict.fromkeys(("p50", "p95", "p99", "max"), math.exp(80)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native CUDA required")
def test_cuda_fp32_surrogate_peak_memory():
    device = torch.device("cuda")
    x = torch.tensor([1000.0, -1000.0, 0.0, 2.0] * 8192, device=device, requires_grad=True)
    a = torch.full_like(x, -20.0)
    torch.cuda.synchronize()
    beginning = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        policy, _, _ = ppo._policy_surrogate(torch, x, a, CLIP, COEF)
        policy.sum().backward()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - beginning <= 64 * 2**20
    assert policy.dtype == x.grad.dtype == torch.float32
    assert torch.isfinite(policy).all() and torch.isfinite(x.grad).all()
    assert policy[0].item() == 60.0 and x.grad[0].item() == 0.0


def test_fp64_multi_epoch_update_parity(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    phase = core.KINDS.index("turn")
    rng = np.random.default_rng(927)
    positive = _cliff_choices(phase, 2, rng)
    negative = _cliff_choices(phase, 10, rng)
    forced = options(phase, 1, rng)
    # Warm action 0 in the narrow context and an alternative in the wide
    # context so the same action starts common in one and rare in the other.
    warmup = [_episode([_record(model, positive, 0.0)], 4.0),
              _episode([_record(model, negative, 0.6)], 4.0)]
    warm, _, warm_adam = core.update(model, warmup, epochs=1, learning_rate=0.005,
                                     normalize_advantages=False, dual_clip=0,
                                     persist_adam=True, **ISOLATED)
    forced_record = _record(warm, forced, 0.0)
    episodes = [_episode([forced_record, _record(warm, negative, 0.0)], CLIFF)]
    episodes += [_episode([forced_record, _record(warm, positive, 0.0)], 4.0) for _ in range(9)]
    common = ISOLATED | dict(dual_clip=COEF, epochs=4, batch_size=6, learning_rate=0.06,
                            value_loss_type="mse", max_grad_norm=0.0, target_kl=0.0,
                            persist_adam=True, adam_state=warm_adam)
    expected, expected_report, expected_adam = core.update(warm, episodes, **common)
    actual, report, adam = _torch_update(warm, episodes, **common)
    assert report["dual_clip"]["dual_clip_count"] > 0
    assert expected_adam["adam_iteration"].item() == 17  # One warmup and four minibatches per epoch.
    assert report["pre_update_ratio_check"]["samples"] == common["batch_size"]
    assert report["pre_update_ratio_check"]["mean_ratio"] == pytest.approx(1.0, abs=1e-12, rel=0)
    assert report["pre_update_ratio_check"]["p99_abs_log_ratio"] == pytest.approx(0.0, abs=1e-12, rel=0)
    param_diff = _compare_arrays(actual.params, expected.params, 1e-10)
    adam_diff = _compare_arrays(adam, expected_adam, 1e-10)
    for key in ("before", "after", "advantage_stats", "dual_clip", "grad_norm", "kl_early_stop"):
        _compare_report(expected_report[key], report[key])
    print(f"FP64 parity max parameter delta {param_diff:.6e}, max Adam delta {adam_diff:.6e}, "
          f"dual clips {report['dual_clip']['dual_clip_count']}")


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_dual_clip_preserves_targets_audit_and_stability_controls(update, model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    monkeypatch.delenv("UMA_PPO_DUAL_CLIP", raising=False)
    episodes = _conflicting_rewards(model)
    original = core._prepare
    observations = []

    def observe(*args, **kwargs):
        prepared = original(*args, **kwargs)
        observations.append((tuple(ep["terminal_reward"] for ep in args[1]),
                             tuple((s.advantage, s.target, s.old_value) for s in prepared[0])))
        return prepared

    monkeypatch.setattr(core, "_prepare", observe)
    common = ISOLATED | dict(epochs=4, batch_size=15, learning_rate=0.04,
                            target_kl=1e-4, max_grad_norm=0.05)
    reports = [update(model, episodes, dual_clip=coef, **common)[1] for coef in (None, COEF)]
    assert observations[0] == observations[1]
    assert observations[0][0].count(CLIFF) == 1
    off, on = reports
    for key in ("before", "pbrs", "advantage_stats", "pre_update_ratio_check", "grad_norm", "kl_early_stop"):
        assert off.get(key) == on.get(key), key
    if update is _torch_update:
        assert on["pre_update_ratio_check"]["samples"] == 15
        assert on["pre_update_ratio_check"]["mean_ratio"] == pytest.approx(1.0, abs=1e-12, rel=0)
    assert on["kl_early_stop"]["triggered"]
    assert on["kl_early_stop"]["minibatches_completed"] < 8
    assert on["grad_norm"]["clip_fraction"] > 0.0
    assert on["grad_norm"]["max_after_clip"] <= 0.05


METRICS = ("failure_rate", "raw_reward", "critic_mae", "approx_kl", "dual_clip_fraction", "ratio_p99")
FAILURE_MARGIN = 0.05


def _cliff_contexts(seed, count):
    phase = core.KINDS.index("turn")
    rng = np.random.default_rng(seed)
    contexts = []
    for index in range(count):
        width = (3, 6, 10, 14)[index % 4]
        choices = options(phase, width, rng, item_count=0)
        payoffs = rng.uniform(-1.0, 1.0, width).tolist()
        exposures = rng.uniform(-1.0, 1.0, width).tolist()
        for choice, payoff, exposure in zip(choices, payoffs, exposures, strict=True):
            choice["features"][:8] = [3.0 * payoff] * 8
            choice["features"][8:16] = [3.0 * exposure] * 8
            choice["features"][16:32] = rng.normal(0, 1.6, 16).tolist()
        choices[0]["visible_state"]["global"][0] = (index % 4 - 1.5) * 0.6
        contexts.append((choices, payoffs, exposures))
    return contexts


def _cliff_rollouts(policy, seed, size, contexts):
    env_seed, draw_seed = seed.spawn(2)
    env = np.random.default_rng(env_seed)
    draws = np.random.default_rng(draw_seed)
    # Near the failure cliff, each action trades payoff against exposure to a
    # terminal failure. Fresh careers sample both the context and the hazard.
    for _ in range(size):
        hazard, base_reward = env.random(), env.uniform(0.3, 1.3)
        choices, payoffs, exposures = contexts[env.integers(len(contexts))]
        record = _record(policy, choices, draws.random())
        action = record["selected"]
        failure_prob = 0.37 + 0.022 * exposures[action]
        reward = CLIFF if hazard < failure_prob else base_reward + 2.5 * payoffs[action]
        yield _episode([record], reward)


def test_three_paired_seeds_twelve_rounds(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    monkeypatch.delenv("UMA_PPO_DUAL_CLIP", raising=False)
    results = {"off": [], "on": []}
    clip_counts = {"off": [], "on": []}
    completed_clip_counts = []
    contexts = _cliff_contexts(811, 32)
    print("\n12 rounds, 96 fresh training careers per round and 512 held-out careers per seed and arm.")
    print("TargetKL=4.0 allows large policy moves in this stress test. GradClip uses the bundle default.")
    print("KL and minibatch p99 are averaged across rounds. The clip fraction pools negative evaluations.")
    print(f"{'seed':>4} {'arm':>7} " + " ".join(f"{name:>18}" for name in METRICS))
    for seed in (101, 202, 303):
        init_seed, rollout_seed, shuffle_seed, held_seed = np.random.SeedSequence(seed).spawn(4)
        rng = np.random.default_rng(init_seed)
        initial = model.with_params({name: rng.normal(0, 0.03, weight.shape)
                                     for name, weight in model.params.items()})
        rollout_seeds = rollout_seed.generate_state(12)
        shuffle_seeds = shuffle_seed.generate_state(12)
        held_context_seed, held_rollout_seed = held_seed.generate_state(2)
        held_contexts = _cliff_contexts(held_context_seed, 512)
        round_results = {"off": [], "on": []}
        for arm, coef in (("off", None), ("on", COEF)):
            policy, adam = initial, None
            dual_count = negative_count = completed_clip_count = 0
            kls, p99s = [], []
            for round_index, (data_seed, update_seed) in enumerate(zip(rollout_seeds, shuffle_seeds, strict=True)):
                episodes = list(_cliff_rollouts(policy, np.random.SeedSequence(data_seed), 96, contexts))
                # Follow the initial stress update with smaller on-policy steps.
                rate = 0.029 if round_index == 0 else 0.003
                policy, report, adam = core.update(
                    policy, episodes, dual_clip=coef, seed=update_seed, epochs=5, batch_size=24,
                    learning_rate=rate, entropy_coef=0.04, target_kl=4.0, persist_adam=True, adam_state=adam,
                    replay_after=False, **ISOLATED)
                json.dumps(report, allow_nan=False)
                assert report["pbrs"]["episodes_shaped"] == report["aux"]["supervised_steps"] == 0
                assert not policy.has_bimodal_critic
                assert report["grad_norm"]["max_grad_norm"] == 1.0
                kl_stats = report["kl_early_stop"]
                dual_stats = report["dual_clip"]
                clips = dual_stats["dual_clip_count"]
                dual_count += clips
                negative_count += dual_stats["neg_advantage_count"]
                # The report includes the minibatch that trips TargetKL. An
                # uninterrupted round guarantees every counted clip was used.
                if not kl_stats["triggered"]:
                    completed_clip_count += clips
                kls.append(kl_stats["last_epoch_approx_kl"])
                p99s.append(dual_stats["ratio_quantiles"]["p99"])
                round_results[arm].append((clips, kl_stats["minibatches_completed"], kls[-1], p99s[-1]))
            if arm == "on":
                completed_clip_counts.append(completed_clip_count)
            held = list(_cliff_rollouts(policy, np.random.SeedSequence(held_rollout_seed), 512, held_contexts))
            rewards = np.array([ep["terminal_reward"] for ep in held])
            values = np.array([ep["steps"][0]["value"] for ep in held])
            metrics = [np.mean(rewards == CLIFF), rewards.mean(), np.mean(np.abs(values - rewards)),
                       np.mean(kls), dual_count / max(negative_count, 1), np.mean(p99s)]
            assert np.isfinite(metrics).all()
            clip_counts[arm].append(dual_count)
            results[arm].append(metrics)
            print(f"{seed:4d} {arm:>7} " + " ".join(f"{value:18.7f}" for value in metrics))
        delta = np.subtract(results["on"][-1], results["off"][-1])
        print(f"{seed:4d} {'on-off':>7} " + " ".join(f"{value:+18.7f}" for value in delta))
        print(f"Rounds for seed {seed}. Each arm shows clips, completed minibatches, KL and p99.")
        for index, (off_round, on_round) in enumerate(zip(round_results["off"], round_results["on"], strict=True), 1):
            print(f"{index:2d} " + " | ".join(f"{clips:3d} {batches:2d} {kl:11.5g} {p99:9.5g}"
                                                for clips, batches, kl, p99 in (off_round, on_round)))
    off, on = np.asarray(results["off"]), np.asarray(results["on"])
    paired = on - off
    print("\nMean ± 95% Student t CI, df=2. The independent unit is the paired seed.")
    print(f"{'metric':>18} {'off':>27} {'on':>27} {'on-off':>27}")
    for index, name in enumerate(METRICS):
        print(f"{name:>18} " + " ".join(
            f"{_format_ci(values[:, index]):>27}" for values in (off, on, paired)))
    print(f"Dual-clip activations by seed {clip_counts['on']}")
    print(f"Dual-clip activations in uninterrupted rounds by seed {completed_clip_counts}")
    assert not any(clip_counts["off"]) and all(c >= 3 for c in clip_counts["on"]), clip_counts
    assert all(c >= 3 for c in completed_clip_counts), completed_clip_counts
    assert np.any(np.abs(paired[:, :2]) > 1e-8), paired
    assert np.all(np.any(np.abs(paired[:, [3, 5]]) > 1e-8, axis=1)), paired
    failure_delta = paired[:, 0]
    upper_ci = failure_delta.mean() + 4.3026527297 * failure_delta.std(ddof=1) / math.sqrt(3)
    print(f"Paired failure-rate CI upper endpoint {upper_ci:.7f}, margin {FAILURE_MARGIN:.7f}")
    assert upper_ci < FAILURE_MARGIN, (upper_ci, FAILURE_MARGIN)
