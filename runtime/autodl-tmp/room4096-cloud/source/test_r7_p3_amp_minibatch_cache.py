"""CPU and mock-CUDA regression checks for the PPO minibatch autocast cache."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from math import prod
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from torch.overrides import TorchFunctionMode

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core, jc_ppo_deep as deep, jc_ppo_torch as ppo
from test_phase_a_ppo_opt import CPU, SETTINGS, model, tensor_factory, torch_threads, weights
from test_r5_phase_c1_aux_parity import _mixed, aux_model


CUDA = torch.device("cuda:0")
TENSOR = tensor_factory(torch.float32)
GATES = (20_000_000_000, 22_000_000_000, 24_000_000_000)
ENTER = "autocast_enter(cache_enabled=True)"
EXIT = "autocast_exit(cache_enabled=True)"
CLEAR = "clear_autocast_cache"


class MockCudaTorch:
    """Use CPU autocast for arithmetic while recording the CUDA API contract."""

    def __init__(self, allocated=0):
        self.enabled = self.in_scope = False
        self.events = []
        self.contexts = []
        self.cast_cache = {}
        self.amp = SimpleNamespace(autocast=self.autocast)
        self.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(fp32_precision="ieee")))
        self.cuda = SimpleNamespace(
            get_device_capability=lambda device: (8, 9),
            get_per_process_memory_fraction=lambda device: 1.0,
            set_per_process_memory_fraction=Mock(),
            empty_cache=Mock(),
            reset_peak_memory_stats=Mock(),
            max_memory_allocated=Mock(return_value=19_100_000_000),
            max_memory_reserved=Mock(return_value=19_800_000_000),
        )
        self.budget = cuda.CudaMemoryBudget(
            CUDA, total_bytes=GATES[2], allocated_bytes=allocated, free_bytes=GATES[2] - allocated,
            target_bytes=GATES[0], admission_bytes=GATES[1], absolute_bytes=GATES[2])

    def __getattr__(self, name):
        return getattr(torch, name)

    def is_autocast_enabled(self, device):
        assert device == "cuda"
        return self.enabled

    @contextmanager
    def autocast(self, device, *, enabled, dtype=None, cache_enabled=None):
        if device != "cuda":
            with torch.amp.autocast(device, enabled=enabled, dtype=dtype, cache_enabled=cache_enabled):
                yield
            return
        self.contexts.append((enabled, dtype, cache_enabled))
        previous = self.enabled
        self.enabled = enabled
        training = enabled and cache_enabled is True
        if training:
            assert not self.in_scope
            self.in_scope = True
            self.events.append(ENTER)
        try:
            with torch.amp.autocast("cpu", enabled=enabled, dtype=dtype, cache_enabled=cache_enabled):
                yield
        finally:
            self.enabled = previous
            if training:
                self.in_scope = False
                self.events.append(EXIT)

    def clear_autocast_cache(self):
        assert not self.enabled and not self.in_scope
        self.events.append(CLEAR)
        self.cast_cache.clear()
        torch.clear_autocast_cache()

    def tensor(self, data, **kwargs):
        if kwargs.get("device") == CUDA:
            kwargs["device"] = CPU
        return torch.tensor(data, **kwargs)

    def precision(self, mode="bf16"):
        return ppo._cuda_precision(self, CUDA, cuda.AmpMode(mode, True), self.budget)

    def install_update(self, monkeypatch):
        monkeypatch.setattr(ppo, "_torch", lambda: self)
        monkeypatch.setattr(ppo, "_native_device", lambda *args: CUDA)
        monkeypatch.setattr(ppo, "_resolved", lambda device: ppo.ResolvedDevice(
            device, "cuda", 0, "mock RTX 4090", "float32"))
        monkeypatch.setattr(ppo, "_pinned_transfers", lambda *args: nullcontext())
        monkeypatch.setattr(cuda, "CudaMemoryBudget", lambda *args, **kwargs: self.budget)
        monkeypatch.setenv("UMA_PPO_AMP", "bf16")
        monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "0")
        self.budget.cache_max = 1024 * cuda.MIB
        # Resident inputs use ordinary CPU indexing in the mock.
        room_inputs = ppo._RoomInputs
        monkeypatch.setattr(ppo, "_RoomInputs", lambda t, s, tensor, device, dtype, **kw:
                            room_inputs(t, s, tensor, CPU, dtype, **kw))


@pytest.mark.parametrize("legacy_query", [False, True])
def test_gemm_scope_exits_and_clears_before_adam(monkeypatch, legacy_query):
    mock = MockCudaTorch()
    if legacy_query:
        mock.is_autocast_enabled = lambda: mock.enabled
    weight = TENSOR([[4.0]]).requires_grad_()
    seen = []

    class Input:
        def __matmul__(self, param):
            assert mock.in_scope and mock.enabled
            if param not in mock.cast_cache:
                mock.cast_cache[param] = param.detach().to(torch.bfloat16)
            return mock.cast_cache[param]

    def attempt(t, params, steps, tensor, settings, depth, options, timing, fixed, gemm, *args):
        mock.events.append("gradient_attempt")
        # The same leaf's cast is reused by both microbatch forwards.
        seen.append([gemm(Input(), weight).item(), gemm(Input(), weight).item()])
        assert len(mock.cast_cache) == 1
        weight.grad = torch.ones_like(weight)
        return [[] for _ in core.KINDS], [TENSOR(1.0)]

    status, adam_change = ppo._gradient_status, ppo._adam_change

    def observe_status(*args, **kwargs):
        assert not mock.in_scope and not mock.enabled and not mock.cast_cache
        mock.events.append("gradient_status")
        return status(*args, **kwargs)

    def observe_adam(*args):
        assert not mock.in_scope and not mock.enabled and not mock.cast_cache
        mock.events.append("adam_update")
        adam_change(*args)

    monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", "0")
    monkeypatch.setattr(ppo, "_gradient_attempt", attempt)
    monkeypatch.setattr(ppo, "_gradient_status", observe_status)
    monkeypatch.setattr(ppo, "_adam_change", observe_adam)
    step = SimpleNamespace(prior=[0, 0])
    with mock.precision() as (gemm, scope, readout):
        ppo._adam(mock, {"weight": weight}, [step, step], TENSOR, seed=1, rate=1.0, epochs=1,
                  batch_size=1, settings={}, depth=1, option_batch=2, gemm=gemm,
                  gemm_scope=scope, readout=readout)
    assert mock.events == [ENTER, "gradient_attempt", EXIT, CLEAR, "gradient_status", "adam_update"] * 2
    assert seen == [[4.0, 4.0], [3.0, 3.0]]
    assert mock.contexts == [(False, None, None), (True, torch.bfloat16, True), (True, torch.bfloat16, True)]


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, ppo._CompiledBackwardError])
def test_oom_retry_uses_fresh_scope_and_clears_cache(monkeypatch, error):
    mock = MockCudaTorch()
    weight = TENSOR([[4.0]]).requires_grad_()
    options = []

    def attempt(t, params, steps, tensor, settings, depth, max_options, *args):
        assert mock.in_scope and mock.enabled and weight.grad is None and not mock.cast_cache
        mock.events.append("gradient_attempt")
        options.append(max_options)
        weight.grad = torch.ones_like(weight)
        mock.cast_cache[weight] = object()
        if len(options) == 1:
            raise error("failed backward")
        return [[] for _ in core.KINDS], [TENSOR(1.0)]

    compiler = None
    if error is ppo._CompiledBackwardError:
        compiler = SimpleNamespace(disable=Mock(side_effect=lambda reason: mock.events.append("disable_compile")),
                                   close=Mock(side_effect=lambda **kw: mock.events.append("close_compile")))
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 256)
    monkeypatch.setattr(ppo, "_gradient_attempt", attempt)
    mock.cuda.empty_cache.side_effect = lambda: mock.events.append("empty_allocator")
    step = SimpleNamespace(prior=[0, 0])
    with mock.precision() as (gemm, scope, readout):
        ppo._gradients(mock, {"weight": weight}, [step], TENSOR, {}, 1, 256, budget=mock.budget,
                       gemm=gemm, gemm_scope=scope, readout=readout, compiler=compiler)
    attempt_events = [ENTER, "gradient_attempt", EXIT, CLEAR]
    recovery = ["empty_allocator"] if compiler is None else ["disable_compile", "close_compile", "empty_allocator"]
    assert mock.events == attempt_events + recovery + attempt_events
    assert options == ([256, 128] if compiler is None else [256, 256])


def test_readout_disables_autocast_and_tf32_and_restores():
    mock = MockCudaTorch()
    matmul = mock.backends.cuda.matmul
    with mock.precision("fp16") as (_, scope, readout):
        with scope():
            assert mock.enabled and matmul.fp32_precision == "tf32"
            with pytest.raises(ValueError, match="readout"):
                with readout():
                    assert not mock.enabled and matmul.fp32_precision == "ieee"
                    assert mock.contexts[-1] == (False, None, None)
                    raise ValueError("readout")
            assert mock.enabled and matmul.fp32_precision == "tf32"
    assert not mock.enabled and matmul.fp32_precision == "ieee"
    assert mock.events == [ENTER, EXIT, CLEAR]

    # A bare object makes any accidental Torch API access fail.
    for device in (CPU, torch.device("privateuseone:0")):
        with ppo._cuda_precision(object(), device, cuda.AmpMode("off"), None) as precision:
            assert precision == (ppo._matmul, nullcontext, nullcontext)


class DtypeChecks(TorchFunctionMode):
    def __init__(self, mock):
        self.mock = mock
        self.seen = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func.__name__
        if name == "matmul" and getattr(args[0], "_pool_weights", False):
            assert not self.mock.enabled and result.dtype == torch.float32
            self.seen["pool"] += 1
        if name in {"add", "tanh", "segment_reduce", "mean", "log_softmax", "exp"}:
            if isinstance(result, torch.Tensor) and result.is_floating_point():
                assert result.dtype == torch.float32, name
                self.seen[name] += 1
            if name == "tanh":
                result._on_mock_cuda = True  # Use the CUDA ragged-visible reduction.
        return result


def test_first_projection_pool_matmul_stays_fp32(aux_model, monkeypatch):
    mock = MockCudaTorch()
    model = deep.add_bimodal_critic_heads(aux_model)
    steps = core._prepare(model, _mixed(model), 1.0, 0.95)[0]
    bimodal, _ = core._critic_options(model, fail_head_coef=0.25, cond_value_coef=0.5,
                                     bimodal_blend_alpha=0.3, bimodal_detach_trunk=False,
                                     popart=False, popart_state=None)
    settings = SETTINGS | dict(bimodal=bimodal, aux_coef=0.1, aux_fp32=True,
                               value_loss_type="huber", huber_delta=1.0)
    device = torch.Tensor.device
    monkeypatch.setattr(torch.Tensor, "device", property(
        lambda tensor: CUDA if getattr(tensor, "_on_mock_cuda", False) else device.__get__(tensor)))

    def tensor(data):
        result = TENSOR(data)
        result._on_mock_cuda = True
        return result

    class DenseInputs(ppo._RoomInputs):
        def trunk_inputs(self, ids):
            pack, compact, _ = super().trunk_inputs(ids)
            pack[3]._on_mock_cuda = pack[3]._pool_weights = True
            return pack, compact, None

    fixed = DenseInputs(mock, steps, tensor, CPU, "float32")
    seen = Counter()

    def observe(name, fn, *, readout=False):
        def checked(*args, **kwargs):
            if readout:
                assert not mock.enabled and mock.backends.cuda.matmul.fp32_precision == "ieee"
            output = fn(*args, **kwargs)
            for value in (output if isinstance(output, tuple) else (output,)):
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    assert value.dtype == torch.float32, name
            seen[name] += 1
            return output
        return checked

    for name in ("_first_projection", "_residual_blocks", "_visible_contexts", "_visible_hidden",
                 "_context_hidden", "_candidate_mean", "_matmul_without_autocast"):
        monkeypatch.setattr(ppo, name, observe(name, getattr(ppo, name)))
    for name in ("_policy_predictions", "_critic_values", "_critic_readout", "_bimodal_aux_loss",
                 "_aux_loss", "_group_loss"):
        monkeypatch.setattr(ppo, name, observe(name, getattr(ppo, name), readout=True))

    predictions = ppo._chunk_predictions

    def check_predictions(*args, **kwargs):
        for row in predictions(*args, **kwargs):
            assert row[3].dtype == row[7].dtype == torch.float32
            seen["_chunk_predictions"] += 1
            yield row

    monkeypatch.setattr(ppo, "_chunk_predictions", check_predictions)

    def run(cached):
        params = weights(model, TENSOR, aux=False)
        losses = []
        with mock.precision() as (gemm, scope, readout), DtypeChecks(mock) as checked:
            active = ppo._gradients(
                mock, params, steps, tensor, settings, model.depth, 12, fixed=fixed,
                gemm=gemm, gemm_scope=scope if cached else nullcontext, readout=readout,
                batched_loss=True, loss_parts=losses)
        assert {"pool", "add", "tanh", "segment_reduce", "mean", "log_softmax", "exp"} <= checked.seen.keys()
        return active, torch.stack(losses), {name: param.grad for name, param in params.items()}

    active, losses, grads = run(True)
    assert len(seen) == 14
    reference_active, reference_losses, reference_grads = run(False)
    np.testing.assert_array_equal(active, reference_active)
    torch.testing.assert_close(losses, reference_losses, rtol=0, atol=0)
    assert losses.dtype == torch.float32
    for name, grad in grads.items():
        assert grad.dtype == torch.float32 and torch.isfinite(grad).all(), name
        expected = reference_grads[name]
        if name in {"heads", "value_w", "value_bias", *deep._BIMODAL_NAMES, *deep._AUX_NAMES}:
            torch.testing.assert_close(grad, expected, rtol=0, atol=0, msg=name)
            continue
        # A shared BF16 cast can collect multiple branch gradients before
        # converting the sum to FP32. Compare at the scale of the full gradient
        # so cancellation in individual elements cannot inflate relative error.
        error = torch.linalg.vector_norm(grad - expected)
        limit = 0.01 * torch.linalg.vector_norm(expected) + 1e-7
        assert error <= limit, (name, error.item(), limit.item())


def test_non_gradient_paths_isolated_from_train_scope(aux_model, monkeypatch):
    mock = MockCudaTorch()
    mock.install_update(monkeypatch)
    monkeypatch.setenv("UMA_PPO_AUDIT_MODE", "gpu")
    model = deep.add_bimodal_critic_heads(aux_model)
    episodes = _mixed(model)
    packed = core._prepare(model, episodes[:1], 1.0, 0.95)[0]
    collected = core._Room256Collected([replace(step, collected=True) for step in packed])
    episodes[0] = dict(episodes[0], steps=collected)
    def observe(name, fn, *, audit_gemms):
        def checked(*args, **kwargs):
            assert not mock.in_scope and not mock.enabled
            mock.events.append(name)
            first = len(mock.contexts)
            result = fn(*args, **kwargs)
            scopes = mock.contexts[first:]
            assert (False, None, None) in scopes
            assert not any(enabled and cached for enabled, _, cached in scopes)
            assert any(enabled for enabled, _, _ in scopes) == audit_gemms
            assert not mock.in_scope and not mock.enabled
            return result
        return checked

    for name in ("_gpu_audit", "_collected_aux_loss", "_post_update_critic_metrics"):
        monkeypatch.setattr(ppo, name, observe(name, getattr(ppo, name),
                                              audit_gemms=name != "_post_update_critic_metrics"))
    critic_features = ppo._critic_chunk_features

    def strict_critic(*args):
        assert not torch.is_grad_enabled() and not mock.enabled and not mock.in_scope
        assert mock.backends.cuda.matmul.fp32_precision == "ieee" and args[-1] is ppo._matmul
        yield from critic_features(*args)

    monkeypatch.setattr(ppo, "_critic_chunk_features", strict_critic)
    _, report = ppo.update(model, episodes, device="cuda", epochs=1, batch_size=32, option_batch=12,
                           replay_after=False, fail_head_coef=0.25)
    assert mock.events == ["_gpu_audit", "_collected_aux_loss", ENTER, EXIT, CLEAR,
                           "_post_update_critic_metrics"]
    assert report["audit_gpu"]["passed"] and report["aux_loss"]["before"] > 0


def test_amp_cache_budget_no_double_counting_and_telemetry(model, monkeypatch):
    shapes = deep._shapes(deep.ROOM8192_ARCHITECTURE, 2048, 2048, split_policy=True,
                          residual_rank=2048, candidate_dim=2048, critic_depth=2, has_bimodal_critic=True)
    elements = sum(prod(shape) for shape in shapes.values())
    assert elements == 299_624_468
    weight_bytes = elements * 4
    episodes = _mixed(model)[:1]
    _, cpu_report = ppo.update(model, episodes, device="torch-cpu", epochs=1)

    class SizedWeight(np.ndarray):
        size = 0

    # Carry the Room8192 parameter count through both budget calculations
    # while running only the small fixture's forward and Adam arithmetic.
    trunk = model.params["trunk_w"].view(SizedWeight)
    trunk.size = elements - sum(weight.size for name, weight in model.params.items() if name != "trunk_w")
    model = replace(model, params=model.params | {"trunk_w": trunk})
    mock = MockCudaTorch(allocated=15_000_000_000)
    mock.install_update(monkeypatch)
    budget = mock.budget
    snap = budget.snapshot()
    assert (budget.target, budget.admission, budget.absolute) == GATES
    scratch_bytes = 4096
    training_bytes = 4 * weight_bytes + scratch_bytes
    target_cache = budget.headroom(budget.target, snap) - training_bytes - 1
    assert 0 < target_cache < weight_bytes // 2
    assert budget.input_cache_budget_bytes(reserved_for_training=training_bytes) == target_cache
    assert budget.input_cache_budget_bytes(reserved_for_training=training_bytes + weight_bytes // 2) == 0
    working_set = budget.headroom(budget.admission, snap) - 2 * weight_bytes
    assert budget.admit_estimated_options(2, 2, lambda _: working_set, 2 * weight_bytes) == 2
    with pytest.raises(MemoryError, match="cannot admit"):
        budget.admit_estimated_options(2, 2, lambda _: working_set, 2 * weight_bytes + weight_bytes // 2)
    with pytest.raises(MemoryError, match="absolute"):
        budget.require_capacity(budget.headroom(budget.absolute, snap) + 1)

    for name in ("require_capacity", "input_cache_budget_bytes", "admit_estimated_options"):
        monkeypatch.setattr(budget, name, Mock(wraps=getattr(budget, name)))
    monkeypatch.setattr(budget, "estimate_row_working_set", Mock(return_value=working_set))
    monkeypatch.setattr(ppo, "_adam_scratch_elements", lambda params: scratch_bytes // 4)
    adam = ppo._adam

    def sized_adam(t, params, *args, **kwargs):
        mock.cuda.reset_peak_memory_stats.assert_called_once_with(CUDA)
        mock.cuda.max_memory_allocated.assert_not_called()
        mock.cuda.max_memory_reserved.assert_not_called()
        params["trunk_w"].numel = lambda: trunk.size
        return adam(t, params, *args, **kwargs)

    monkeypatch.setattr(ppo, "_adam", sized_adam)
    _, report = ppo.update(model, episodes, device="cuda", epochs=1, option_batch=12)
    assert budget.require_capacity.call_args_list == [call(0), call(4 * weight_bytes),
                                                      call(3 * weight_bytes + scratch_bytes)]
    budget.input_cache_budget_bytes.assert_called_once_with(reserved_for_training=training_bytes)
    assert budget.admit_estimated_options.call_count == 1
    assert budget.admit_estimated_options.call_args.args[-1] == 2 * weight_bytes
    mock.cuda.max_memory_allocated.assert_called_once_with(CUDA)
    mock.cuda.max_memory_reserved.assert_called_once_with(CUDA)
    telemetry = {
        "amp_cache_estimated_bytes": weight_bytes // 2,
        "amp_cache_peak_allocated_bytes": 19_100_000_000,
        "amp_cache_peak_reserved_bytes": 19_800_000_000,
    }
    for key, value in telemetry.items():
        assert type(report[key]) is int and report[key] == value
        assert type(cpu_report[key]) is int and cpu_report[key] == 0
