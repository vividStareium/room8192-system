"""Focused CPU checks for the PPO minibatch reduction and CUDA admission model."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core, jc_ppo_deep as deep, jc_ppo_torch as ppo
from test_phase_a_ppo_opt import model, tensor_factory, torch_threads
from test_r5_phase_c1_aux_parity import _compare_arrays, _mixed, aux_model
from test_r5_phase_c2_dual_clip import ISOLATED
from test_r6_phase_0_semantics_sync import assert_metrics


@pytest.mark.parametrize("scaled", [False, True], ids=["fp64", "fp16-loss-scaling"])
def test_steady_state_minibatch_has_one_packed_transfer(aux_model, monkeypatch, scaled):
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    transfers = []
    stage = None
    attempt_count = 0
    adam, gradients, ratio_metrics = ppo._adam, ppo._gradients, ppo._ratio_metrics
    attempt, status = ppo._gradient_attempt, ppo._gradient_status

    def observe_adam(*args, **kwargs):
        nonlocal stage
        stage = "adam"
        if scaled:
            kwargs["scaler"] = ppo._FP16LossScaler()
        try:
            return adam(*args, **kwargs)
        finally:
            stage = None

    def observe_gradients(*args, **kwargs):
        nonlocal attempt_count
        attempt_count += 1
        return gradients(*args, **kwargs)

    def observe(stage_name, fn):
        def wrapped(*args, **kwargs):
            nonlocal stage
            previous, stage = stage, stage_name
            try:
                return fn(*args, **kwargs)
            finally:
                stage = previous
        return wrapped

    def observe_tensor(method, fn):
        def wrapped(tensor, *args, **kwargs):
            if stage is not None:
                transfers.append((attempt_count, stage, method, tuple(tensor.shape), tensor.dtype))
            return fn(tensor, *args, **kwargs)
        return wrapped

    def unexpected_sync(*args, **kwargs):
        pytest.fail("CUDA synchronization inside the CPU PPO verification")

    monkeypatch.setattr(ppo, "_adam", observe_adam)
    monkeypatch.setattr(ppo, "_gradients", observe_gradients)
    monkeypatch.setattr(ppo, "_gradient_attempt", observe("microbatch", attempt))
    monkeypatch.setattr(ppo, "_gradient_status", observe("status", status))
    monkeypatch.setattr(ppo, "_ratio_metrics", observe("ratios", ratio_metrics))
    for method in ("item", "cpu", "numpy"):
        monkeypatch.setattr(torch.Tensor, method, observe_tensor(method, getattr(torch.Tensor, method)))
    monkeypatch.setattr(torch.cuda, "synchronize", unexpected_sync)

    kwargs = ISOLATED | dict(max_grad_norm=1.0, target_kl=0.05, dual_clip=3.0, aux_coef=0.1,
                             epochs=2, batch_size=5, learning_rate=0.0002, replay_after=False)
    timing = {}
    _, report = ppo.update(aux_model, _mixed(aux_model), device="torch-cpu", option_batch=5,
                           phase_timing=timing, **kwargs)
    assert report["aux"]["supervised_steps"] > 0
    assert report["kl_early_stop"]["epochs_completed"] == 2
    assert attempt_count == report["grad_norm"]["samples"] > 2
    assert timing["finite_activity_sync_host_ns"] > 0

    status_size = (len(core.KINDS) + 4,)
    assert [entry for entry in transfers if entry[1] == "status"] == [
        (index, "status", method, status_size, torch.float64)
        for index in range(1, attempt_count + 1) for method in ("cpu", "numpy")
    ]
    other = [(index, location, method) for index, location, method, _, _ in transfers if location != "status"]
    assert other == [(1, "ratios", "cpu"), (1, "ratios", "numpy"),
                     (attempt_count, "adam", "cpu"), (attempt_count, "adam", "numpy")]
    # R6.0 exports dual-clip rows once after the optimizer loop.
    assert all(shape[1:] == (3,) for _, _, _, shape, _ in transfers[-2:])


@pytest.mark.parametrize("params_kind", ["empty", "isolated", "zero", "missing"])
def test_zero_global_norm_and_empty_foreach_guard(params_kind, monkeypatch):
    params = {}
    if params_kind != "empty":
        name = "fail_w" if params_kind == "isolated" else "trunk_b"
        params[name] = weight = torch.zeros(2, requires_grad=True)
        if params_kind != "missing":
            weight.grad = torch.full_like(weight, 30.0 if name == "fail_w" else 0.0)
    foreach = torch._foreach_norm

    def checked_foreach(group, *args, **kwargs):
        assert group
        return foreach(group, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_norm", checked_foreach)
    tensor = tensor_factory(torch.float32)
    active, grad_finite, norm, kl = ppo._gradient_status(
        torch, params, tensor, [[] for _ in core.KINDS], [tensor(1)], None, None, None,
        compute_grad_norm=True, isolated=core._BIMODAL_PARAMS)
    assert not active.any()
    assert grad_finite and norm == kl == 0.0
    assert core._StabilityReport(1.0, None).gradient_scale(norm) == 1.0
    if params_kind == "missing":
        torch.testing.assert_close(params["trunk_b"].grad, torch.zeros(2), atol=0, rtol=0)


@pytest.mark.parametrize("bad_name", ["trunk_b", "fail_w"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("use_scaler", [False, True], ids=["reject", "fp16-retry"])
def test_nonfinite_gradient_and_scaler_backoff(bad_name, bad, use_scaler, monkeypatch):
    other = "fail_w" if bad_name == "trunk_b" else "trunk_b"
    params = {name: torch.zeros(2, requires_grad=True) for name in (bad_name, other)}
    tensor = tensor_factory(torch.float32)
    settings = dict(bimodal=SimpleNamespace(isolated=True))
    scaler = ppo._FP16LossScaler(8.0) if use_scaler else None
    attempts = []
    good_buffers = []
    multiplications = []

    def inject(*args):
        scale = scaler.get_scale() if scaler is not None else 1.0
        attempts.append(scale)
        assert all(weight.grad is None for weight in params.values())
        params[bad_name].grad = tensor([bad, 0.0] if len(attempts) == 1 else [3.0 * scale, 0.0])
        params[other].grad = tensor([0.0, 4.0 * scale])
        good_buffers.append(params[other].grad)
        return [[] for _ in core.KINDS], [tensor(1.0)]

    monkeypatch.setattr(ppo, "_gradient_attempt", inject)
    monkeypatch.setattr(torch, "_foreach_mul_", lambda *args: multiplications.append(args))
    norm = []
    if use_scaler:
        ppo._gradients(torch, params, [], tensor, settings, 1, None, scaler=scaler, grad_norm=norm)
        assert attempts == [8.0, 4.0]
        assert norm == [3.0 if bad_name == "trunk_b" else 4.0]
        torch.testing.assert_close(params[bad_name].grad, tensor([3.0, 0.0]), atol=0, rtol=0)
    else:
        with pytest.raises(ValueError, match="^nonfinite Torch PPO gradient$"):
            ppo._gradients(torch, params, [], tensor, settings, 1, None, grad_norm=norm)
        assert attempts == [1.0]
        assert norm == []
    assert not multiplications
    for grad in good_buffers:
        torch.testing.assert_close(grad, tensor([0.0, 4.0]), atol=0, rtol=0)


def test_isolated_gradient_is_checked_when_clip_set_is_empty(monkeypatch):
    tensor = tensor_factory(torch.float32)
    weight = tensor([0.0]).requires_grad_()

    def inject(*args):
        weight.grad = tensor([-math.inf])
        return [[] for _ in core.KINDS], [tensor(1.0)]

    monkeypatch.setattr(ppo, "_gradient_attempt", inject)
    with pytest.raises(ValueError, match="^nonfinite Torch PPO gradient$"):
        ppo._gradients(torch, {"fail_w": weight}, [], tensor, dict(bimodal=SimpleNamespace(isolated=True)),
                       1, None, grad_norm=[])


def test_loss_finiteness_is_reduced_before_copy_and_checked_first():
    tensor = tensor_factory(torch.float32)
    weight = tensor([0.0]).requires_grad_()
    weight.grad = tensor([math.nan])
    with pytest.raises(ValueError, match="^nonfinite Torch PPO loss$"):
        ppo._gradient_status(torch, {"trunk_b": weight}, tensor, [[] for _ in core.KINDS],
                             [tensor(1.0), tensor(0.0), tensor(1.0)], None, None, None,
                             compute_grad_norm=True)


def test_large_fp32_gradients_have_finite_global_norm_and_clip():
    tensor = tensor_factory(torch.float32)
    params = {name: tensor([0.0, 0.0]).requires_grad_() for name in ("trunk_b", "token_b")}
    for param in params.values():
        param.grad = tensor([1e20, -1e20])
    _, finite, norm, _ = ppo._gradient_status(
        torch, params, tensor, [[] for _ in core.KINDS], [tensor(1.0)], None, None, None,
        compute_grad_norm=True)
    assert finite and norm == pytest.approx(2e20, rel=1e-7)
    stability = core._StabilityReport(1.0, None)
    ppo._clip_grad_norm(torch, params, stability.gradient_scale(norm))
    for param in params.values():
        torch.testing.assert_close(param.grad, tensor([0.5, -0.5]), atol=1e-7, rtol=0)


def test_fp64_isolated_clipping_matches_core(aux_model, monkeypatch):
    model = deep.add_bimodal_critic_heads(aux_model)
    episodes = _mixed(model)
    clip = ppo._clip_grad_norm
    checked = []

    def observe_clip(torch, params, scale, isolated):
        assert set(isolated) == set(deep._BIMODAL_NAMES)
        before = {name: weight.grad.clone() for name, weight in params.items()}
        clip(torch, params, scale, isolated)
        for name, weight in params.items():
            expected = before[name] if name in isolated else before[name] * scale
            torch.testing.assert_close(weight.grad, expected, atol=0, rtol=0)
        checked.append(any(before[name].abs().sum() > 0 for name in isolated))

    monkeypatch.setattr(ppo, "_clip_grad_norm", observe_clip)
    kwargs = ISOLATED | dict(epochs=2, batch_size=5, max_grad_norm=0.01, aux_coef=0.1,
                             fail_head_coef=0.3, cond_value_coef=0.4, persist_adam=True)
    expected, expected_report, expected_adam = core.update(model, episodes, **kwargs)
    trained, report, adam = ppo.update(model, episodes, device="torch-cpu", option_batch=5, **kwargs)
    assert any(checked)
    _compare_arrays(trained.params, expected.params, 1e-12)
    _compare_arrays(adam, expected_adam, 1e-12)
    assert_metrics(report["grad_norm"], expected_report["grad_norm"], atol=1e-10, rtol=0)


def test_kl_aborted_minibatch_does_not_record_grad_norm(aux_model, monkeypatch):
    episodes = _mixed(aux_model)
    kwargs = ISOLATED | dict(epochs=3, batch_size=5, learning_rate=0.06, max_grad_norm=0.1,
                             target_kl=1e-5, dual_clip=3.0, aux_coef=0.1, persist_adam=True)
    attempts = []
    status = ppo._gradient_status

    def observe_status(*args, **kwargs):
        result = status(*args, **kwargs)
        attempts.append(result[2])
        return result

    expected, expected_report, expected_adam = core.update(aux_model, episodes, **kwargs)
    monkeypatch.setattr(ppo, "_gradient_status", observe_status)
    trained, report, adam = ppo.update(aux_model, episodes, device="torch-cpu", option_batch=5, **kwargs)
    kl = report["kl_early_stop"]
    assert kl["triggered"]
    assert len(attempts) == report["grad_norm"]["samples"] + 1 == kl["minibatches_completed"] + 1
    assert_metrics(kl, expected_report["kl_early_stop"], atol=1e-10, rtol=0)
    assert_metrics(report["grad_norm"], expected_report["grad_norm"], atol=1e-10, rtol=0)
    _compare_arrays(trained.params, expected.params, 1e-10)
    _compare_arrays(adam, expected_adam, 1e-10)


@pytest.fixture
def room_params():
    return {name: torch.empty(shape, device="meta") for name, shape in dict(
        trunk_b=(8192,), token_w=(67, 2048), obs_item_w=(24, 2048), critic_item_w=(24, 2048),
        critic_global_w=(32, 2048), residual_1_right=(2048, 8192),
    ).items()}


def room_step(kind, width, items):
    pack = (None, np.empty((1, 6, 0)), None, None, None, None, None, range(items))
    return SimpleNamespace(phase=core.KINDS.index(kind), prior=range(width), pack=pack)


def room_steps(items):
    return [room_step("turn" if i % 2 else "shop_final", 6, items) for i in range(719)] + [
        room_step("turn", 1, 250)]


def vram(allocated=5_800_000_000):
    total = 25_769_803_776
    return cuda.CudaMemoryBudget(
        total_bytes=total, allocated_bytes=allocated, free_bytes=total - allocated, reserved_bytes=allocated,
        target_bytes=20_000_000_000, admission_bytes=22_000_000_000, absolute_bytes=24_000_000_000)


def peak_at(monkeypatch, budget, params, steps, cap, *, batched=True, padding_waste=0.35):
    rows = []
    estimate = budget.estimate_row_working_set

    def record(**kwargs):
        size = estimate(**kwargs)
        rows.append((size, kwargs))
        return size

    with monkeypatch.context() as patch:
        patch.setattr(budget, "estimate_row_working_set", record)
        assert ppo._option_budget(budget, params, steps, 5, cap, 0, batched, padding_waste) == cap
    return max(size for size, _ in rows), [row for _, row in rows]


def test_forced_decision_visible_items_do_not_tax_other_options(room_params, monkeypatch):
    steps = room_steps(40)
    budget = vram()
    assert ppo._option_budget(budget, room_params, steps, 5, 4096, 2_300_000_000, True) == 4096
    legacy_width = 12 + 8 * 5 + 12 * 6 * 2048 / 8192 + 4 * 250 * 4096 / 8192
    assert budget.admit_option_budget(4096, 6, hidden_size=8192, decision_rows=len(steps),
                                      width_factor=legacy_width, extra_bytes=2_300_000_000) <= 512
    # With identical grouping, removing the forced decision's items only
    # changes the item activations of its own microbatch and the margin.
    _, rows = peak_at(monkeypatch, budget, room_params, steps, 4096)
    steps[-1] = room_step("turn", 1, 0)
    _, without_items = peak_at(monkeypatch, budget, room_params, steps, 4096)
    assert sorted(x["visible_item_rows"] - y["visible_item_rows"]
                  for x, y in zip(rows, without_items, strict=True)) == [0, 250]


@pytest.mark.parametrize(("allocated", "extra", "items", "expected"), [
    (19_500_000_000, 0, 40, 1024),
    (5_800_000_000, 2_300_000_000, 500, 1024),
])
def test_row_budget_shrinks_under_actual_activation_pressure(
        room_params, monkeypatch, allocated, extra, items, expected):
    budget, steps = vram(allocated), room_steps(items)
    cap = ppo._option_budget(budget, room_params, steps, 5, 4096, extra, True)
    assert cap == expected
    # Measure the exact candidate peaks with roomy telemetry so admission
    # does not halve the rejected candidate during this comparison.
    roomy = vram(0)
    admitted, _ = peak_at(monkeypatch, roomy, room_params, steps, cap)
    rejected, _ = peak_at(monkeypatch, roomy, room_params, steps, 2 * cap)
    assert admitted <= budget.headroom(budget.admission, budget.snapshot()) - extra < rejected


def test_row_budget_rejects_when_one_decision_cannot_fit(room_params):
    steps = [room_step("event", 64, 250)]
    with pytest.raises(MemoryError, match="^CUDA PPO cannot admit one complete decision within the VRAM budget$"):
        ppo._option_budget(vram(21_950_000_000), room_params, steps, 5, 4096, 0)


@pytest.mark.parametrize(("shared", "unshared"), [("turn", "deck"), ("shop_final", "event")])
def test_shared_phases_save_trunk_rows(room_params, monkeypatch, shared, unshared):
    budget = vram()
    shared_peak, [shared_rows] = peak_at(
        monkeypatch, budget, room_params, [room_step(shared, 8, 0)] * 256, 2048)
    other_peak, [other_rows] = peak_at(
        monkeypatch, budget, room_params, [room_step(unshared, 8, 0)] * 256, 2048)
    assert shared_rows["trunk_rows"] == 256
    assert other_rows["trunk_rows"] == shared_rows["padded_option_rows"] == other_rows["padded_option_rows"] == 2048
    assert other_peak > 2 * shared_peak


def test_row_estimate_follows_padding_and_microbatch_boundaries(room_params, monkeypatch):
    steps = [room_step("event", width, i * 10) for i, width in enumerate((2, 3, 4), start=1)]
    budget = vram()
    _, padded = peak_at(monkeypatch, budget, room_params, steps, 9)
    _, unpadded = peak_at(monkeypatch, budget, room_params, steps, 9, padding_waste=0)
    assert [(row["trunk_rows"], row["padded_option_rows"], row["visible_item_rows"]) for row in padded] == [
        (5, 6, 30), (4, 4, 30)]
    assert [(row["trunk_rows"], row["padded_option_rows"], row["visible_item_rows"]) for row in unpadded] == [
        (9, 9, 60)]
