"""Round 3B static compilation, transactional fallback, and bounded Adam checks."""

import ast
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
from unittest.mock import Mock
import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from test_phase_a_ppo_opt import (CPU, SETTINGS, episode, mixed_steps, model, simulated_float32,
                                  tensor_factory, torch_threads, weights)


def compile_config(**env):
    return cuda.resolve_compile_config({"UMA_PPO_TORCH_COMPILE": "1", **env})


def test_compile_config():
    assert cuda.resolve_compile_config({}) == cuda.CompileConfig(False, "default", "inductor",
                                                                  (16, 64, 256, 1024), 4)
    for flag in ("1", "true", "on"):
        assert cuda.resolve_compile_config({"UMA_PPO_TORCH_COMPILE": flag}).enabled
    assert compile_config(UMA_PPO_TORCH_COMPILE_MODE="default").mode == "default"
    assert compile_config(UMA_PPO_TORCH_COMPILE_MAX_VARIANTS="2").buckets == (16, 64)
    assert compile_config(UMA_PPO_TORCH_COMPILE_MAX_VARIANTS="16").max_variants == 16
    assert compile_config(UMA_PPO_TORCH_COMPILE_BUCKETS="64, 16,64").buckets == (16, 64)
    for mode in ("reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"):
        with pytest.raises(ValueError, match="CUDA Graphs"):
            compile_config(UMA_PPO_TORCH_COMPILE_MODE=mode)
    for limit in ("0", "17", "bad"):
        with pytest.raises(ValueError):
            compile_config(UMA_PPO_TORCH_COMPILE_MAX_VARIANTS=limit)
    for buckets in ("", "0,16", "-1", "16,", "1,2,3,4,5"):
        with pytest.raises(ValueError, match="BUCKETS"):
            compile_config(UMA_PPO_TORCH_COMPILE_BUCKETS=buckets)


def test_static_buckets_exact_forward_backward_and_actual_graph_count(monkeypatch):
    real_compile = torch.compile
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    compile_spy = Mock(side_effect=lambda fn, **kw: real_compile(fn, **dict(kw, backend=backend)))
    monkeypatch.setattr(torch, "compile", compile_spy)
    config = compile_config(UMA_PPO_TORCH_COMPILE_BACKEND="eager")
    runner = ppo._BucketedCompiledRunner(torch, CPU, config, None)
    w = torch.diag(torch.tensor([0.5, 0.25, 0.125, 0.0], dtype=torch.float64)).requires_grad_()
    right = torch.eye(4, dtype=torch.float64, requires_grad=True)
    b = torch.full((4,), 0.125, dtype=torch.float64, requires_grad=True)
    params = {"residual_1_w": w, "residual_1_right": right, "residual_1_b": b}
    try:
        for rows in (1, 5, 16, 17, 63, 64, 65, 257):
            hidden = torch.full((rows, 8), 0.25, dtype=torch.float64)[:, ::2].requires_grad_()
            upstream = torch.zeros_like(hidden)
            upstream[-1] = torch.tensor([0.5, 0.25, -0.125, 1.0], dtype=hidden.dtype)
            comparisons = (
                (runner.trunk(torch, params, 2, hidden, ppo._matmul),
                 ppo._residual_trunk(torch, params, 2, hidden), (hidden, w, right, b)),
                (runner.critic(hidden, w, b),
                 ppo._critic_mlp(hidden, w, b, torch=torch, gemm=ppo._matmul), (hidden, w, b)),
            )
            for actual, expected, inputs in comparisons:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                got = torch.autograd.grad(actual, inputs, upstream)
                ref = torch.autograd.grad(expected, inputs, upstream)
                for a, e in zip(got, ref):
                    torch.testing.assert_close(a, e, atol=0, rtol=0)
                assert torch.count_nonzero(got[0][:-1]) == 0
        assert runner.telemetry()["compiled_variants"] == {"trunk": 4, "critic_mlp": 4}
        assert runner.compiled_calls == 16 and len(graphs) == 8 and compile_spy.call_count == 2
    finally:
        runner.close()


def test_bucket_overflow_variant_cap_and_secondary_padding(monkeypatch):
    compile_spy = Mock(side_effect=lambda fn, **_: fn)
    monkeypatch.setattr(torch, "compile", compile_spy)
    # A manually supplied policy with more buckets than the limit also fails safe.
    config = replace(compile_config(), buckets=(4, 8), max_variants=1)
    runner = ppo._BucketedCompiledRunner(torch, CPU, config, None)
    padded = []

    def operation(left, right, weight):
        padded.append((left.detach().clone(), right.detach().clone()))
        return (left + right) * weight

    runner.functions["trunk"] = operation
    try:
        for rows in (3, 5, 9):
            x = torch.ones(rows, 2, requires_grad=True)
            y = torch.full_like(x, 2, requires_grad=True)
            weight = torch.tensor(2.0, requires_grad=True)
            out = runner.run("trunk", x, weight, width_factor=4, row_inputs=(y,))
            torch.testing.assert_close(out, torch.full_like(x, 6))
            out.sum().backward()
            assert weight.grad == 6 * rows
            torch.testing.assert_close(x.grad, torch.full_like(x, 2))
            torch.testing.assert_close(y.grad, torch.full_like(y, 2))
            if rows == 5:
                assert runner.fallback_reason == "variant_budget"
        assert runner.fallback_reason == "bucket_overflow"
        assert runner.compiled_calls == 1 and runner.eager_calls == 2
        assert [a.shape[0] for a, _ in padded] == [4, 5, 9]
        assert padded[0][0][-1].count_nonzero() == padded[0][1][-1].count_nonzero() == 0
    finally:
        runner.close()


def update_room(model, **kwargs):
    rollout = [episode(model, [(0, 3), (0, 1), (0, 3), (0, 2), (0, 1), (1, 7), (2, 5)])]
    options = dict(device="torch-cpu", epochs=2, batch_size=4, option_batch=8, replay_after=False)
    return ppo.update(model, rollout, **dict(options, **kwargs))


def assert_params_equal(actual, reference, atol=0):
    assert tuple(actual.params) == tuple(reference.params)
    for name in reference.params:
        np.testing.assert_allclose(actual.params[name], reference.params[name], atol=atol, rtol=0, err_msg=name)


def test_default_off_and_inductor_compile_contract_and_teardown(model, monkeypatch):
    monkeypatch.delenv("UMA_PPO_TORCH_COMPILE", raising=False)
    monkeypatch.setenv("UMA_TORCH_COMPILE", "1")
    wrappers = []

    def make_wrapper(fn, **_):
        def wrapped(*args):
            return fn(*args)
        wrappers.append(weakref.ref(wrapped))
        return wrapped

    compile_spy = Mock(side_effect=make_wrapper)
    reset = Mock()
    monkeypatch.setattr(torch, "compile", compile_spy)
    monkeypatch.setattr(torch._dynamo, "reset", reset)
    reference, off = update_room(model)
    assert not off["torch_compile"]["enabled"]
    compile_spy.assert_not_called()
    reset.assert_not_called()

    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "on")
    actual, report = update_room(model)
    assert_params_equal(actual, reference, atol=1e-12)
    assert tuple(actual.params) == tuple(model.params)
    assert compile_spy.call_count == 2
    for call in compile_spy.call_args_list:
        assert call.kwargs == dict(mode="default", backend="inductor", dynamic=False,
                                   options={"triton.cudagraphs": False}, fullgraph=True)
    stats = report["torch_compile"]
    assert stats["enabled"] and stats["active"] and stats["cudagraphs_disabled"]
    assert stats["compiled_calls"] > 0 and stats["eager_calls"] == 0
    reset.assert_called_once_with()
    assert len(wrappers) == 2 and all(ref() is None for ref in wrappers)


def test_inductor_mode_options_compatibility(monkeypatch):
    def compile_fn(fn, **kw):
        assert kw["options"] == {"triton.cudagraphs": False}
        if "mode" in kw:
            raise RuntimeError("Either mode or options can be specified, but both can't be specified at the same time.")
        return fn

    compile_spy = Mock(side_effect=compile_fn)
    monkeypatch.setattr(torch, "compile", compile_spy)
    runner = ppo._BucketedCompiledRunner(torch, CPU, compile_config(), None)
    try:
        x = torch.ones(5, 3)
        torch.testing.assert_close(runner.critic(x, None, None), x.tanh(), atol=0, rtol=0)
        assert compile_spy.call_count == 2 and runner.compiled_calls == 1
    finally:
        runner.close()


@pytest.mark.parametrize("where", ["compile", "forward", "backward"])
def test_compiler_errors_fall_back_to_exact_eager(model, monkeypatch, where):
    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "0")
    simulated_float32(monkeypatch)
    reference, _, ref_adam = update_room(model, device="cuda", persist_adam=True)

    class FailBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, grad):
            raise RuntimeError("synthetic compiled backward failure")

    def fail(fn, **_):
        if where == "compile":
            raise ImportError("compiler unavailable")

        def run(*args):
            if where == "forward":
                raise RuntimeError("synthetic compiled forward failure")
            return FailBackward.apply(fn(*args))

        return run

    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "1")
    compile_spy = Mock(side_effect=fail)
    monkeypatch.setattr(torch, "compile", compile_spy)
    actual, report, adam = update_room(model, device="cuda", persist_adam=True)
    assert_params_equal(actual, reference)
    for name in ref_adam:
        np.testing.assert_array_equal(adam[name], ref_adam[name], err_msg=name)
    stats = report["torch_compile"]
    assert stats["enabled"] and not stats["active"]
    assert stats["fallback_reason"].startswith("compile_error:")
    assert stats["eager_calls"] > 0
    assert compile_spy.call_count == (2 if where == "backward" else 1)


def test_compiled_value_contract_error_propagates_and_still_tears_down(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "1")
    reset = Mock()
    monkeypatch.setattr(torch._dynamo, "reset", reset)

    def run(*args):
        raise ValueError("nonfinite contract")

    monkeypatch.setattr(torch, "compile", lambda *args, **kw: run)
    with pytest.raises(ValueError, match="nonfinite contract"):
        update_room(model)
    reset.assert_called_once_with()


@pytest.mark.parametrize("backend", ["cudagraphs", "eager"])
def test_unsupported_backend_and_directml_eager(monkeypatch, backend):
    config = compile_config(UMA_PPO_TORCH_COMPILE_BACKEND=backend)
    device = torch.device("privateuseone") if backend == "eager" else CPU
    compile_spy = Mock()
    monkeypatch.setattr(torch, "compile", compile_spy)
    runner = ppo._BucketedCompiledRunner(torch, device, config, None)
    x = torch.ones(2, 2)
    torch.testing.assert_close(runner.critic(x, None, None), x.tanh())
    assert runner.fallback_reason == ("unsupported_device" if backend == "eager" else "unsupported_backend")
    compile_spy.assert_not_called()


def test_compile_budget_rejects_new_and_cached_variants(monkeypatch):
    cap = cuda.CudaMemoryBudget(total_bytes=24_000_000_000, allocated_bytes=0, free_bytes=24_000_000_000)
    assert (cap.target, cap.admission, cap.absolute) == (20_000_000_000, 22_000_000_000, 24_000_000_000)
    available = [19_999_999_999, 0, 20_000_000_000]
    snapshot = Mock(side_effect=lambda: cuda.MemorySnapshot(24_000_000_000, 24_000_000_000 - available[0],
                                                           available[0], available[0]))
    monkeypatch.setattr(cap, "snapshot", snapshot)
    compile_spy = Mock(side_effect=lambda fn, **_: fn)
    monkeypatch.setattr(torch, "compile", compile_spy)
    runner = ppo._BucketedCompiledRunner(torch, CPU, compile_config(), cap)
    x = torch.ones(4, 2)
    try:
        for used in [available[0], *available[1:]]:
            available[0] = used
            torch.testing.assert_close(runner.critic(x, None, None), x.tanh(), atol=0, rtol=0)
        assert runner.compiled_calls == 1 and runner.eager_calls == 2
        assert runner.fallback_reason == "vram_budget"
        compile_spy.assert_called_once()
        assert snapshot.call_count == 3
    finally:
        runner.close()


def test_ppo_finishes_in_eager_when_compile_budget_is_tight(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "0")
    reference, _ = update_room(model)
    cap = cuda.CudaMemoryBudget(total_bytes=24_000_000_000, allocated_bytes=20_000_000_000,
                                free_bytes=4_000_000_000)
    controller = ppo._BucketedCompiledRunner
    monkeypatch.setattr(ppo, "_BucketedCompiledRunner", lambda t, d, c, b, g: controller(t, d, c, cap, g))
    compile_spy = Mock()
    monkeypatch.setattr(torch, "compile", compile_spy)
    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "1")
    actual, report = update_room(model)
    assert_params_equal(actual, reference)
    stats = report["torch_compile"]
    assert stats["fallback_reason"] == "vram_budget" and stats["eager_calls"] > 0
    assert not stats["compiled_calls"] and not stats["active"]
    compile_spy.assert_not_called()


def optimizer_run(model, steps, dtype, *, option_batch=64, epochs=1, batch_size=None,
                  adam_state=None, compiler=None, budget=None):
    tensor = tensor_factory(dtype)
    params = weights(model, tensor, aux=False)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, str(dtype).split(".")[1])
    _, first, second, state = ppo._adam(
        torch, params, steps, tensor, seed=19, rate=2e-4, epochs=epochs, batch_size=batch_size or len(steps),
        settings=SETTINGS, depth=model.depth, option_batch=option_batch, fixed=fixed, persist_adam=True,
        adam_state=adam_state, compiler=compiler, budget=budget)
    for moment, tensors in (("first", first), ("second", second)):
        state.update((f"adam_{moment}_{key}", value.detach().numpy().copy()) for key, value in tensors.items())
    trained = model.with_params({key: value.detach().numpy().astype(np.float64) for key, value in params.items()})
    return trained, state


def assert_optimizer_equal(actual, reference, atol):
    assert_params_equal(actual[0], reference[0], atol)
    assert actual[1].keys() == reference[1].keys()
    for name, expected in reference[1].items():
        if np.issubdtype(expected.dtype, np.integer):
            np.testing.assert_array_equal(actual[1][name], expected, err_msg=name)
        else:
            np.testing.assert_allclose(actual[1][name], expected, atol=atol, rtol=0, err_msg=name)


def test_compiled_oom_discards_partial_gradients_and_retries_whole_batch(model, mixed_steps, monkeypatch):
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    reference = optimizer_run(model, mixed_steps, torch.float64, option_batch=128)
    real_attempt, real_chunk = ppo._gradient_attempt, ppo._chunk_loss
    attempts, changes = [], []
    reset, empty_cache = Mock(), Mock()
    monkeypatch.setattr(torch._dynamo, "reset", reset)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    cap = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 256)
    fail_next = False

    def compile_fn(fn, **_):
        def run(*args):
            nonlocal fail_next
            if fail_next:
                fail_next = False
                try:
                    raise torch.OutOfMemoryError("simulated after a successful compiled microbatch")
                except torch.OutOfMemoryError as error:
                    raise RuntimeError("compiler wrapped the CUDA allocator error") from error
            return fn(*args)
        return run

    monkeypatch.setattr(torch, "compile", compile_fn)
    runner = ppo._BucketedCompiledRunner(torch, CPU, compile_config(), cap)
    calls = 0

    def attempt(torch, params, steps, tensor, settings, depth, option_batch, *args):
        assert all(p.grad is None for p in params.values())
        assert not changes
        attempts.append((tuple(map(id, steps)), option_batch))
        return real_attempt(torch, params, steps, tensor, settings, depth, option_batch, *args)

    def chunk(torch, params, *args):
        nonlocal calls, fail_next
        calls += 1
        if calls == 2:
            assert runner.compiled_calls > 0
            assert any(p.grad is not None for p in params.values())
            fail_next = True
        return real_chunk(torch, params, *args)

    adam_change = ppo._adam_change

    def change(*args):
        changes.append(len(attempts))
        return adam_change(*args)

    monkeypatch.setattr(ppo, "_gradient_attempt", attempt)
    monkeypatch.setattr(ppo, "_chunk_loss", chunk)
    monkeypatch.setattr(ppo, "_adam_change", change)
    actual = optimizer_run(model, mixed_steps, torch.float64, option_batch=256, compiler=runner, budget=cap)
    assert len(attempts) == 2 and attempts[0][0] == attempts[1][0]
    assert [options for _, options in attempts] == [256, 128]
    assert changes and set(changes) == {2}
    assert_optimizer_equal(actual, reference, atol=0)
    assert actual[1]["adam_iteration"] == 1
    assert runner.fallback_reason == "oom" and not runner.wrappers and runner.disabled
    reset.assert_called_once_with()
    empty_cache.assert_called_once_with()


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
def test_foreach_multi_epoch_room256_active_only_state(model, mixed_steps, dtype, atol, monkeypatch):
    first_steps = [step for step in mixed_steps if step.phase in (0, 1, 2) and len(step.prior) in (2, 3)]
    second_steps = [step for step in mixed_steps if step.phase == 2 and len(step.prior) in (1, 5)]
    assert "obs_item_w" in core._observation_params(first_steps)
    assert "obs_item_w" not in core._observation_params(second_steps)
    versions = []
    for flag in ("0", "1"):
        monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", flag)
        first = optimizer_run(model, first_steps, dtype, epochs=3, batch_size=3)
        second = optimizer_run(first[0], second_steps, dtype, epochs=2, batch_size=2, adam_state=first[1])
        versions.append((first, second))
    for ref, actual in zip(*versions):
        assert_optimizer_equal(actual, ref, atol)
        state = actual[1]
        np.testing.assert_array_equal(state["adam_head_times"][3:], [0, 0, 0])
        assert (state["adam_head_times"][:3] > 0).all()
        assert state["adam_branch_times"][0] > 0 and state["adam_branch_times"][1] == 0
    first, second = versions[1]
    assert first[1]["adam_iteration"] == 6 and second[1]["adam_iteration"] == 8
    item_clock = deep._ROOM_ADAM_OBSERVATIONS.index("obs_item_w")
    assert first[1]["adam_obs_times"][item_clock] == second[1]["adam_obs_times"][item_clock] > 0
    np.testing.assert_array_equal(first[0].params["obs_item_w"], second[0].params["obs_item_w"])
    for moment in ("first", "second"):
        key = f"adam_{moment}_obs_item_w"
        np.testing.assert_array_equal(first[1][key], second[1][key])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="native CUDA foreach requires a CUDA build and device"))])
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-12), (torch.float32, 1e-6)])
@pytest.mark.parametrize("has_foreach_copy", [True, False])
def test_foreach_tight_scratch_storage_and_kernels(device, dtype, atol, has_foreach_copy, monkeypatch):
    cap = 7
    rng = torch.Generator().manual_seed(7)
    items = [(*[torch.rand(n, dtype=dtype, generator=rng).to(device) for _ in range(4)], t)
             for n, t in [(17, 1), (3, 1), (9, 3), (1, 1), (1, 7), (4, 3)]]
    reference = [(*(x.clone() for x in item[:4]), item[4]) for item in items]
    scratch = torch.empty(cap, dtype=dtype, device=device)
    expected_scratch = torch.empty_like(scratch)
    for w, g, m, v, t in reference:
        ppo._adam_change(w, g, m, v, expected_scratch, 2e-4, t, cap)
    base = scratch.untyped_storage().data_ptr()
    storage = {base, *(x.untyped_storage().data_ptr() for item in items for x in item[:4])}
    calls = {}

    class CheckStorage(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func._schema.name
            if name.startswith("aten::_foreach_"):
                lists = [arg for arg in args if isinstance(arg, (list, tuple))]
                for tensors in lists:
                    assert 0 < sum(t.numel() for t in tensors) <= cap
                calls.setdefault(name, []).append(len(lists[0]))
                if lists[0][0].untyped_storage().data_ptr() == base:
                    ranges = [(t.storage_offset(), t.storage_offset() + t.numel()) for t in lists[0]]
                    assert all(t.untyped_storage().data_ptr() == base for t in lists[0])
                    assert ranges[-1][1] <= cap
                    assert all(end <= start for (_, end), (start, _) in zip(ranges, ranges[1:]))
            result = func(*args, **(kwargs or {}))
            for tensor in result if isinstance(result, (list, tuple)) else (result,):
                if isinstance(tensor, torch.Tensor):
                    assert tensor.untyped_storage().data_ptr() in storage, name
            return result

    if not has_foreach_copy:
        monkeypatch.delattr(torch, "_foreach_copy_")
    with CheckStorage():
        ppo._adam_change_foreach(torch, items, scratch, 2e-4, cap)
    for actual, expected in zip(items, reference):
        for a, e in zip(actual[:4], expected[:4]):
            torch.testing.assert_close(a, e, atol=atol, rtol=0)
    addcdiv_sizes = calls["aten::_foreach_addcdiv_"]
    assert len(addcdiv_sizes) > 2 and 1 in addcdiv_sizes and max(addcdiv_sizes) > 1
    assert ("aten::_foreach_copy_" in calls) == has_foreach_copy
    assert set(calls) - {"aten::_foreach_copy_"} == {
        "aten::_foreach_mul_", "aten::_foreach_add_", "aten::_foreach_addcmul_",
        "aten::_foreach_div_", "aten::_foreach_sqrt_", "aten::_foreach_addcdiv_",
    }


def test_room256_adam_cpu_dispatch_microbenchmark(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", "0")
    args = dict(epochs=5, batch_size=4)
    samples = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", flag)
        timings = []
        for _ in range(3):
            timing = {}
            update_room(model, phase_timing=timing, **args)
            timings.append(timing["adam_host_dispatch_ns"] / timing["minibatches"] / 1e6)
        samples[flag] = float(np.median(timings))
    size = sum(param.size for param in model.params.values())
    print(f"Room256 CPU Adam host dispatch median over 3 runs ({size:,} weights, ms/minibatch) "
          f"UMA_PPO_FOREACH_ADAM=0 {samples['0']:.3f} | UMA_PPO_FOREACH_ADAM=1 {samples['1']:.3f}")
    assert min(samples.values()) > 0


def test_phase_b_pinned_sources_and_asts():
    root = Path(__file__).resolve().parent
    sha256 = {
        "train_jc_joint_v3.py": "f9f941684c1ce5d4bf1ec22d67ab6da766ca25419aef817dba271cea1d494983",
        "serve.py": "ca41d66fdc50959d7e874fc7a7f86126c97b02cecd79a5159bf1a0a04b75fb57",
        "practice_room/japan_cup/timing.py": "1935b2539f695bb0d79489e9e0a8d2e1a8dd17baad927ec35c6e5419b7572c4c",
    }
    for name, expected in sha256.items():
        raw = (root / name).read_bytes()
        # Git checkouts can use either CRLF or LF for these Python sources.
        candidates = {raw, raw.replace(b"\r\n", b"\n"), raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")}
        assert expected in {hashlib.sha256(source).hexdigest() for source in candidates}, name

    names = {"strict_baseline", "finish", "reward", "rng_sha", "make_jobs"}

    def pinned_functions(source):
        return {node.name: ast.dump(node) for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name in names}

    current = pinned_functions((root / "train_jc_ppo256.py").read_bytes())
    base = subprocess.check_output(["git", "show", "HEAD:./train_jc_ppo256.py"], cwd=root)
    assert current.keys() == names and current == pinned_functions(base)
