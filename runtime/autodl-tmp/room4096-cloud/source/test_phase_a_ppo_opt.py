"""CPU verification of the Phase A PPO math and mocked CUDA policy."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo


SETTINGS = dict(clip=0.2, entropy_coef=0.01, value_coef=0.5)
CPU = torch.device("cpu")
WIDTHS = (1, 2, 3, 5, 7, 12, 18)
SEED_PATH = (Path.home() / ".gemini/antigravity/brain/3630ca16-0946-478a-8289-3f3f95416825"
             / "scratch/room256-v2-factored.npz")


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def options(phase, width, rng, item_count=2):
    # Adjacent candidates repeat the same card row. Alternate coverage of
    # occupied slots, peers, and compact and noncompact decisions.
    cards = rng.normal(0, 0.15, (2, 2, core.v3.CARD_DIM))
    cards[:, :, 59:61] = 1
    cards[:, :, 61] = 0
    cards[:, :, 62:67] = (1, 0, 0, 0, 0)
    cards = cards.tolist()
    choices = [dict(id=str(i), choice=i, features=rng.normal(0, 0.2, core.v3.FEATURE_DIM).tolist(),
                    cards=cards[(i // 2) % 2],
                    decision_features=rng.normal(0, 0.1, deep.CONTEXT_DIM).tolist())
               for i in range(width)]
    if phase != core._DECK_PHASE:
        choices[0]["visible_state"] = {
            "global": rng.normal(0, 0.1, deep._GLOBAL_DIM).tolist(),
            "items": rng.normal(0, 0.1, (item_count, deep._ITEM_DIM)).tolist(),
        }
    return choices


@pytest.fixture(scope="module")
def model():
    # Independent, reproducible parameters. The parity cases exercise every
    # path even when the migrated checkpoint initializes a readout to zero.
    rng = np.random.default_rng(24)
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=64, visible_dim=64,
                  split_policy=True, residual_rank=64, candidate_dim=64, critic_depth=2)
    shapes = deep._shapes(**layout)
    return deep._model({k: rng.normal(0, 0.03, shape) for k, shape in shapes.items()}, **layout)


@pytest.fixture(scope="module")
def mixed_steps(model):
    rng = np.random.default_rng(351)
    steps = []
    for phase, kind in enumerate(core.KINDS):
        for index, width in enumerate(WIDTHS):
            choices = options(phase, width, rng, item_count=index % 3)
            pack, card_ids = model._pack_room(choices, kind)
            prior = rng.normal(0, 0.5, width)
            _, logs = core._distribution(rng.normal(0, 0.8, width), prior)
            steps.append(core._Step(phase, pack, prior, width - 1, logs, None, 0.2,
                                    (-1) ** index * 0.7, 0.1 * index, card_ids,
                                    aux_target=rng.normal(0, 0.3, 8) if index % 3 != 1 else None))
    return steps


def tensor_factory(dtype):
    return lambda x: torch.tensor(np.asarray(x), dtype=dtype)


def weights(model, tensor, *, aux=True):
    params = dict(model.params)
    if aux:
        rng = np.random.default_rng(59)
        params.update(aux_w=rng.normal(0, 0.03, (model.hidden_size, 8)),
                      critic_aux_w=rng.normal(0, 0.03, (len(params["value_w"]), 8)),
                      aux_b=np.zeros(8), critic_aux_b=np.zeros(8))
    return {k: tensor(v).requires_grad_() for k, v in params.items()}


def gradients(model, steps, dtype, *, option_batch=4096, batched_loss=False, dense=False):
    class DenseInputs(ppo._RoomInputs):
        def trunk_inputs(self, ids):
            pack, compact, _ = super().trunk_inputs(ids)
            return pack, compact, None

    tensor = tensor_factory(dtype)
    fixed = (DenseInputs if dense else ppo._RoomInputs)(
        torch, steps, tensor, CPU, str(dtype).split(".")[1])
    params = weights(model, tensor)
    losses = []
    active = ppo._gradients(torch, params, steps, tensor, SETTINGS, model.depth,
                            option_batch, fixed=fixed, batched_loss=batched_loss, loss_parts=losses)
    return params, active, float(sum(losses)), tensor, fixed


def predictions(model, params, steps, tensor, fixed, *, batched):
    result = {}
    with torch.no_grad():
        for chunk, groups in ppo._microbatches(steps, 4096, batched, 0.35, False):
            for phase, width, group, states, ids, mask, sizes, value_state, widths in ppo._chunk_predictions(
                    torch, params, chunk, groups, tensor, model.depth, None, fixed,
                    ppo._matmul, ppo._residual_trunk):
                residual = (states @ params["heads"][phase][:, None]).squeeze(1)
                logits, logs, _, valid = ppo._policy_predictions(
                    torch, group, width, residual, tensor, fixed, ids, mask, widths)
                values, _ = ppo._critic_values(torch, params, group, width, states, mask, sizes, value_state)
                for row, step in enumerate(group):
                    n = len(step.prior)
                    if valid is not None:
                        assert valid[row, :n].all() and not valid[row, n:].any()
                        assert (logits[row, n:] == -1e30).all()
                        assert (logs[row, n:].exp() == 0).all()
                    valid_logs = logs[row, :n]
                    assert float(valid_logs.exp().sum()) == pytest.approx(1, abs=1e-6)
                    kl = np.exp(step.old_log_probs) @ (step.old_log_probs - valid_logs.numpy())
                    delta = float(valid_logs[step.selected]) - step.old_log_probs[step.selected]
                    result[id(step)] = (logits[row, :n].numpy(), valid_logs.numpy(), float(values[row]),
                                        float(-valid_logs.exp() @ valid_logs), kl,
                                        abs(np.expm1(delta)) > SETTINGS["clip"])
    return result


def assert_close(a, b, limit):
    assert np.max(np.abs(np.asarray(a) - np.asarray(b))) < limit


def compare_gradients(left, right, tol=1e-5):
    assert left.keys() == right.keys()
    for name in left:
        assert float((left[name].grad - right[name].grad).abs().max()) < tol, name


@pytest.mark.parametrize(("dtype", "tol"), [(torch.float32, 1e-5), (torch.float64, 1e-11)])
def test_dense_route_matches_index_select(model, mixed_steps, dtype, tol):
    assert any(s.card_indices is not None and len(set(s.card_indices)) < len(s.card_indices)
               for s in mixed_steps)
    indexed = gradients(model, mixed_steps, dtype)
    dense = gradients(model, mixed_steps, dtype, dense=True)
    compare_gradients(indexed[0], dense[0], tol)
    np.testing.assert_array_equal(indexed[1], dense[1])
    assert_close(indexed[2], dense[2], tol)
    expected = predictions(model, dense[0], mixed_steps, dense[3], dense[4], batched=False)
    found = predictions(model, indexed[0], mixed_steps, indexed[3], indexed[4], batched=False)
    for key, row in found.items():
        for actual, reference in zip(row[:-1], expected[key][:-1]):
            assert_close(actual, reference, tol)


def test_padding_preserves_gradients_losses_and_valid_statistics(model, mixed_steps):
    plain = gradients(model, mixed_steps, torch.float32)
    padded = gradients(model, mixed_steps, torch.float32, batched_loss=True, option_batch=64)
    compare_gradients(plain[0], padded[0])
    assert_close(plain[2], padded[2], 1e-5)
    np.testing.assert_array_equal(plain[1], padded[1])
    np.testing.assert_array_equal(padded[1], np.ones(len(core.KINDS), dtype=bool))
    expected = predictions(model, plain[0], mixed_steps, plain[3], plain[4], batched=False)
    found = predictions(model, padded[0], mixed_steps, padded[3], padded[4], batched=True)
    for key, row in found.items():
        for actual, reference in zip(row[:-1], expected[key][:-1]):
            assert_close(actual, reference, 1e-5)
        assert row[-1] == expected[key][-1]
    bucketed = list(ppo._microbatches(mixed_steps, 64, True, 0.35, False))
    assert any(len(buckets) > 1 for _, groups in bucketed for _, _, buckets in groups)
    for _, groups in bucketed:
        padded_count = 0
        for _, width, buckets in groups:
            count = width * sum(len(group) for _, group in buckets)
            valid = sum(actual * len(group) for actual, group in buckets)
            assert (count - valid) / count <= 0.35
            assert all((actual == 1) == (width == 1) for actual, _ in buckets)
            padded_count += count
        assert padded_count <= 64


def test_padding_excludes_scores_below_the_mask_sentinel(mixed_steps):
    choices = mixed_steps[1:3]
    tensor = tensor_factory(torch.float32)
    mask = tensor([[1, 1, 0], [1, 1, 1]])
    residuals = torch.full((6,), -1e35, requires_grad=True)
    logits, logs, _, _ = ppo._policy_predictions(
        torch, choices, 3, residuals, tensor, None, None, mask, ((2, 1), (3, 1)))
    torch.testing.assert_close(logs[0, :2], torch.full((2,), -np.log(2)))
    assert logits[0, 2] == logs[0, 2] == -1e30
    (logs[0, 0] + logs[1, 0]).backward()
    assert residuals.grad[2] == 0
    assert torch.isfinite(residuals.grad).all()


def test_round_inputs_reuse_shared_item_table_and_preserve_index_order(mixed_steps):
    table = np.arange(3 * deep._ITEM_DIM, dtype=np.float32).reshape(3, deep._ITEM_DIM)
    first, second = mixed_steps[8:10]
    first = replace(first, pack=(*first.pack[:7], np.array([2, 0]), first.pack[8]), item_table=table)
    second = replace(second, pack=(*second.pack[:7], np.array([1, 1, 2]), second.pack[8]), item_table=table)
    tensor = tensor_factory(torch.float32)
    fixed = ppo._RoomInputs(torch, [first, second], tensor, CPU, "float32")
    assert fixed.padding_item == len(table)
    ids = fixed.ids([second, first])
    np.testing.assert_array_equal(fixed.items(ids).numpy(), table[[1, 1, 2, 2, 0]])
    np.testing.assert_array_equal(fixed.items(ids, pad_to=3).numpy()[-1], np.zeros(deep._ITEM_DIM))


def adam(model, steps, option_batch, *, initial=None, budget=None):
    tensor = tensor_factory(torch.float32)
    params = weights(model, tensor, aux=False)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, "float32")
    updated, first, second, clocks = ppo._adam(
        torch, params, steps, tensor, seed=8, rate=2e-4, epochs=1, batch_size=len(steps),
        settings=SETTINGS, depth=model.depth, option_batch=option_batch, persist_adam=True,
        adam_state=initial, fixed=fixed, budget=budget)
    for moment, values in (("first", first), ("second", second)):
        clocks.update((f"adam_{moment}_{k}", v.detach().numpy().copy()) for k, v in values.items())
    return params, updated, clocks


def test_microbatch_invariance_and_single_adam_clock(model, mixed_steps, monkeypatch):
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    small = gradients(model, mixed_steps, torch.float32, option_batch=64, batched_loss=True)
    large = gradients(model, mixed_steps, torch.float32, option_batch=4096, batched_loss=True)
    compare_gradients(small[0], large[0])
    _, small_heads, small_adam = adam(model, mixed_steps, 64)
    _, large_heads, large_adam = adam(model, mixed_steps, 4096)
    np.testing.assert_array_equal(small_heads, large_heads)
    for name in ("adam_iteration", "adam_head_times", "adam_branch_times", "adam_obs_times"):
        np.testing.assert_array_equal(small_adam[name], large_adam[name])
    assert small_adam["adam_iteration"] == 1
    assert np.all(small_adam["adam_head_times"] == 1)


def episode(model, phases, *, seed=17, items=2):
    rng = np.random.default_rng(seed)
    records = [core.decide_neural(model, core.KINDS[phase], options(phase, width, rng, items), rng=rng)
               for phase, width in phases]
    return dict(failed=False, terminal_reward=0.6, deck_mode="open" if phases[0][0] == 0 else "fixed",
                steps=records)


def simulated_float32(monkeypatch):
    monkeypatch.setattr(ppo, "_resolved", lambda spec: ppo.ResolvedDevice(spec, "cuda", 0, "mock", "float32"))
    monkeypatch.setattr(ppo, "_native_device", lambda torch, resolved: CPU)


def legacy_adam(param, grad, first, second, scratch, rate, time, chunk_size):
    w, g, m, v = (x.detach().numpy() for x in (param, grad, first, second))
    m[:] = 0.9 * m + 0.1 * g
    v[:] = 0.999 * v + 0.001 * g ** 2
    w[:] -= rate * (m / (1 - 0.9 ** time)) / (np.sqrt(v / (1 - 0.999 ** time)) + 1e-8)


def test_persistent_adam_five_updates_and_inactive_rows(model, monkeypatch):
    simulated_float32(monkeypatch)
    monkeypatch.setenv("UMA_CUDA_ADAM_SCRATCH_MAX_MIB", "1")
    actual = expected = model
    actual_adam = expected_adam = None
    inactive_heads = [0, 1, 3, 4, 5]
    for index in range(5):
        # Only the event head and branch zero are used. The item tensor stays
        # inactive after the first round even with nonzero incoming momentum.
        rollout = [episode(actual, [(2, 5), (2, 1)], items=2 if index == 0 else 0)]
        expected_rollout = [episode(expected, [(2, 5), (2, 1)], items=2 if index == 0 else 0)]
        previous_adam, previous_model = actual_adam, actual
        actual, _, actual_adam = ppo.update(
            actual, rollout, device="cuda", epochs=1, batch_size=32, persist_adam=True, adam_state=actual_adam)
        with monkeypatch.context() as patch:
            patch.setattr(ppo, "_adam_change", legacy_adam)
            expected, _, expected_adam = ppo.update(
                expected, expected_rollout, device="cuda", epochs=1, batch_size=32, persist_adam=True,
                adam_state=expected_adam)
        for name in actual.params:
            assert_close(actual.params[name], expected.params[name], 1e-5)
            if name.startswith("ctx_"):
                np.testing.assert_array_equal(actual.params[name][1], model.params[name][1])
                assert not actual_adam[f"adam_first_{name}"][1].any()
                assert not actual_adam[f"adam_second_{name}"][1].any()
        for name in actual_adam:
            assert actual_adam[name].dtype == expected_adam[name].dtype
            assert_close(actual_adam[name], expected_adam[name], 1e-5)
        np.testing.assert_array_equal(actual.params["heads"][inactive_heads], model.params["heads"][inactive_heads])
        assert not actual_adam["adam_first_heads"][inactive_heads].any()
        assert not actual_adam["adam_second_heads"][inactive_heads].any()
        if previous_adam is not None:
            for name in ("adam_first_obs_item_w", "adam_second_obs_item_w"):
                np.testing.assert_array_equal(actual_adam[name], previous_adam[name])
            np.testing.assert_array_equal(actual.params["obs_item_w"], previous_model.params["obs_item_w"])
        assert actual_adam["adam_iteration"] == index + 1
        np.testing.assert_array_equal(actual_adam["adam_head_times"], [0, 0, index + 1, 0, 0, 0])
        np.testing.assert_array_equal(actual_adam["adam_branch_times"], [index + 1, 0])
        item_clock = deep._ROOM_ADAM_OBSERVATIONS.index("obs_item_w")
        assert actual_adam["adam_obs_times"][item_clock] == 1


def test_adam_update_uses_bounded_scratch():
    rng = np.random.default_rng(4)
    args = [torch.tensor(rng.uniform(0, 0.2, 33), dtype=torch.float32) for _ in range(4)]
    reference = [t.clone() for t in args]
    ppo._adam_change(*args, torch.empty(7), 1e-3, 5, 7)
    legacy_adam(*reference, None, 1e-3, 5, 7)
    for got, expected in zip(args, reference):
        assert_close(got.numpy(), expected.numpy(), 1e-7)


@pytest.mark.parametrize("total", [24_000_000_000, 12_000_000_000])
def test_cache_and_admission_limits(total, monkeypatch):
    controller = cuda.CudaMemoryBudget(total_bytes=total, allocated_bytes=total - 3_000_000_000,
                                       free_bytes=3_000_000_000)
    cap = controller.input_cache_budget_bytes()
    assert cap <= min(768 * 1024 ** 2, 300_000_000)
    if total == 24_000_000_000:
        assert cap == 0
    else:
        assert cap == 300_000_000
    request = 8192
    estimate = dict(hidden_size=8192, decision_rows=512, dtype_bytes=4, width_factor=30)
    admitted = controller.admit_option_budget(request, 140, **estimate)
    assert 140 <= admitted < request
    peak = controller.estimate_working_set(padded_options=admitted, **estimate)
    assert total - 3_000_000_000 + peak <= min(total, 22_000_000_000)
    low_use = cuda.CudaMemoryBudget(total_bytes=total, free_bytes=total)
    assert low_use.input_cache_budget_bytes() == 768 * cuda.MIB
    assert low_use.admit_option_budget(128, 160, **estimate) == 160
    assert controller.shrink_on_oom(512, 140) == 256
    assert controller.shrink_on_oom(256, 140) == 140
    assert controller.shrink_on_oom(140, 140) == 140
    assert controller.shrink_on_oom(64, 20) == 64
    with pytest.raises(MemoryError, match="complete decision"):
        controller.admit_option_budget(request, request, **estimate)
    monkeypatch.setenv("UMA_CUDA_INPUT_CACHE_MAX_MIB", "48")
    monkeypatch.setenv("UMA_CUDA_OPTION_MICROBATCH", "512")
    monkeypatch.setenv("UMA_CUDA_ABSOLUTE_BYTES", "30_000_000_000")
    tuned = cuda.CudaMemoryBudget(total_bytes=total, free_bytes=total)
    assert tuned.input_cache_budget_bytes() == 48 * cuda.MIB
    assert tuned.admit_option_budget(None, 128, **estimate) == 512
    assert tuned.absolute == 24_000_000_000


def test_mock_cuda_memory_telemetry_and_cache_target():
    device = torch.device("cuda:0")
    telemetry = Mock()
    telemetry.cuda.mem_get_info.return_value = (4_500_000_000, 24_000_000_000)
    telemetry.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=24_000_000_000)
    telemetry.cuda.memory_allocated.return_value = 17_000_000_000
    telemetry.cuda.memory_reserved.return_value = 19_000_000_000
    controller = cuda.CudaMemoryBudget(device, torch=telemetry)
    assert controller.snapshot().committed == 17_500_000_000
    assert controller.input_cache_budget_bytes(reserved_for_training=2_300_000_000) == 199_999_999
    telemetry.cuda.mem_get_info.assert_called_with(device)
    telemetry.cuda.memory_allocated.assert_called_with(device)
    telemetry.cuda.memory_reserved.assert_called_with(device)
    telemetry.cuda.get_device_properties.assert_called_with(device)


def test_cuda_allocator_and_tf32_settings_are_scoped(monkeypatch):
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 0.99)
    set_fraction = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)
    budget = cuda.CudaMemoryBudget(device, total_bytes=25_000_000_000, free_bytes=24_000_000_000,
                                   allocated_bytes=0)
    previous = torch.backends.cuda.matmul.fp32_precision
    with pytest.raises(RuntimeError, match="failure"):
        with ppo._cuda_precision(torch, device, cuda.AmpMode("fp32", True), budget) as (gemm, _, readout):
            assert torch.backends.cuda.matmul.fp32_precision == "tf32"
            with readout():
                assert torch.backends.cuda.matmul.fp32_precision == "ieee"
                assert gemm(torch.ones(2, 2), torch.ones(2, 2)).dtype == torch.float32
            assert torch.backends.cuda.matmul.fp32_precision == "tf32"
            raise RuntimeError("failure")
    assert torch.backends.cuda.matmul.fp32_precision == previous
    assert [call.args for call in set_fraction.call_args_list] == [(23 / 25, device), (0.99, device)]


@pytest.mark.parametrize(("sm", "requested", "mode", "tf32"), [
    ((7, 5), "auto", "fp32", False), ((7, 5), "bf16", "fp32", False),
    ((7, 5), "fp16", "fp16", False), ((8, 9), "auto", "bf16", True),
    ((8, 0), "bf16", "bf16", True), ((8, 9), "off", "fp32", True),
])
def test_amp_mode(sm, requested, mode, tf32, monkeypatch):
    monkeypatch.setenv("UMA_PPO_TF32", "1")
    backend = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda _: sm))
    assert cuda.resolve_amp_mode("cuda:0", requested, torch=backend) == cuda.AmpMode(mode, tf32)
    monkeypatch.setenv("UMA_PPO_TF32", "0")
    assert not cuda.resolve_amp_mode("cuda:0", requested, torch=backend).tf32
    for device in ("cpu", "privateuseone"):
        assert cuda.resolve_amp_mode(device, requested, torch=backend) == cuda.AmpMode("off")


def test_oom_retries_gradients_transactionally(model, mixed_steps, monkeypatch):
    expected, _, expected_state = adam(model, mixed_steps, 128)
    controller = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    original = ppo._gradient_attempt
    attempts = []
    empty = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 256)

    def fail_once(torch, params, steps, tensor, settings, depth, option_batch, *args):
        attempts.append(option_batch)
        assert all(param.grad is None for param in params.values())
        if len(attempts) == 1:
            next(iter(params.values())).square().sum().backward()
            raise torch.OutOfMemoryError("synthetic backward failure")
        return original(torch, params, steps, tensor, settings, depth, option_batch, *args)

    monkeypatch.setattr(ppo, "_gradient_attempt", fail_once)
    actual, _, actual_state = adam(model, mixed_steps, 256, budget=controller)
    assert attempts == [256, 128]
    empty.assert_called_once_with()
    compare_gradients(actual, expected)
    for name in actual_state:
        np.testing.assert_array_equal(actual_state[name], expected_state[name])
    assert actual_state["adam_iteration"] == 1


def test_oom_in_adam_is_never_retried(model, mixed_steps, monkeypatch):
    controller = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    first_change = Mock(side_effect=torch.OutOfMemoryError("synthetic Adam failure"))
    empty = Mock()
    monkeypatch.setattr(ppo, "_adam_change", first_change)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    with pytest.raises(torch.OutOfMemoryError, match="Adam failure"):
        adam(model, mixed_steps, 256, budget=controller)
    first_change.assert_called_once()
    empty.assert_not_called()


@pytest.mark.parametrize("bad", ["nonfinite", "mask"])
def test_preupdate_rejects_invalid_ratio_inputs(model, mixed_steps, bad):
    step = mixed_steps[3]
    choices = [replace(step, old_log_probs=np.full(len(step.prior), -1000.0))] if bad == "nonfinite" else [step]
    tensor = tensor_factory(torch.float32)
    fixed = ppo._RoomInputs(torch, choices, tensor, CPU, "float32")
    if bad == "mask":
        fixed.policy[0][:, 1] = 0
    with pytest.raises(ValueError, match="nonfinite.*ratio" if bad == "nonfinite" else "action_index"):
        ppo._gradients(torch, weights(model, tensor), choices, tensor, SETTINGS, model.depth,
                       64, fixed=fixed, ratio_report={})


def test_hybrid_audit_cadence_drift_and_gpu_only(model, monkeypatch):
    simulated_float32(monkeypatch)
    monkeypatch.setattr(ppo, "_CUDA_AUDIT_CALLS", {})
    monkeypatch.setenv("UMA_PPO_CPU64_AUDIT_INTERVAL", "3")
    monkeypatch.delenv("UMA_PPO_AUDIT_MODE", raising=False)
    cpu_replay = Mock(wraps=core._batch)
    monkeypatch.setattr(core, "_batch", cpu_replay)
    actual_gpu_audit = ppo._gpu_audit
    gpu_audit = Mock(side_effect=lambda *args: actual_gpu_audit(
        *args[:7], cuda.CudaMemoryBudget(total_bytes=24_000_000_000), *args[8:]))
    monkeypatch.setattr(ppo, "_gpu_audit", gpu_audit)
    trained, state = model, None
    for expected_cpu in (True, False, True, True):
        rollout = episode(trained, [(2, 5), (2, 7), (3, 1)])
        packed, *_ = core._prepare(trained, [rollout], 1.0, 0.95)
        collected = dict(rollout, steps=core._Room256Collected([replace(s, collected=True) for s in packed]))
        if cpu_replay.call_count == 2:
            monkeypatch.setenv("UMA_PPO_GPU_AUDIT_ATOL", "1e-12")
        trained, report, state = ppo.update(
            trained, [rollout, collected], device="cuda", persist_adam=True, adam_state=state,
            epochs=1, replay_after=False, option_batch=64)
        assert report["audit_mode"] == "hybrid"
        assert report["audit_cpu64_replayed"] is expected_cpu
        assert report["audit_gpu"]["passed"] is (cpu_replay.call_count < 3)
        assert report["pre_update_ratio_check"]["nonfinite_count"] == 0
    assert gpu_audit.call_count == 4
    assert cpu_replay.call_count == 3
    monkeypatch.setenv("UMA_PPO_AUDIT_MODE", "gpu")
    with pytest.raises(ValueError, match="CUDA PPO audit drift"):
        ppo.update(model, [rollout, collected], device="cuda", epochs=1, replay_after=False)
    assert gpu_audit.call_count == 5
    assert cpu_replay.call_count == 3


@pytest.fixture(scope="module")
def real_seed():
    if not SEED_PATH.is_file():
        pytest.skip(f"V2 seed checkpoint unavailable at {SEED_PATH}")
    return deep.load_model(SEED_PATH, with_adam=True)


@pytest.mark.parametrize("float32", [False, True])
def test_real_v2_seed_update_and_checkpoint_roundtrip(real_seed, float32, monkeypatch, tmp_path):
    model, saved_adam = real_seed
    rollout = [episode(model, [(0, 3), (0, 1), (0, 3), (0, 2), (0, 1),
                               (1, 7), (2, 5), (3, 1), (4, 12), (5, 2)])]
    kwargs = dict(device="torch-cpu", epochs=1, batch_size=32, option_batch=64, phase_timing={})
    if float32:
        simulated_float32(monkeypatch)
        monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
        kwargs.update(device="cuda", persist_adam=True, adam_state=saved_adam)
    trained, report, *adam_result = ppo.update(model, rollout, **kwargs)
    assert report["audit_mode"] == "strict_cpu64"
    assert report["audit_cpu64_replayed"]
    assert report["steps"] == 10
    assert report["old_policy_replay_steps"] == 10
    for phase in ("before", "after"):
        assert all(np.isfinite(v) for v in report[phase].values())
    ratio = report["pre_update_ratio_check"]
    assert ratio["nonfinite_count"] == 0
    assert ratio["samples"] == 10
    assert ratio["mean_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert ratio["p99_abs_log_ratio"] < 1e-5
    assert abs(ratio["approx_kl"]) < 1e-10
    assert kwargs["phase_timing"]["minibatches"] == 1
    assert kwargs["phase_timing"]["backward_host_ns"] > 0
    checkpoint = tmp_path / "updated.npz"
    state = adam_result[0] if adam_result else None
    deep.save_model(trained, checkpoint, adam_state=state)
    restored, moments = deep.load_model(checkpoint, with_adam=True)
    for name, array in trained.params.items():
        assert np.isfinite(array).all()
        np.testing.assert_array_equal(array, restored.params[name])
    if state is None:
        assert moments is None
    else:
        assert state.keys() == moments.keys()
        for name in state:
            np.testing.assert_array_equal(state[name], moments[name])
