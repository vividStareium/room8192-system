"""CPU regression checks for Room turn context and its persistence contract."""

from dataclasses import replace
import io
import json
import math
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import finetune_jc_ppo256 as finetune
from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as rollout
from test_phase_a_ppo_opt import model, options, tensor_factory, torch_threads
from test_phase_b_rollout_opt import config, decision
from test_r3_phase_c_critic_popart import _adam_state
from test_r5_phase_c1_aux_parity import _career, _numpy_gradients, _torch_gradients, SETTINGS, TARGET


CTX = tuple(deep._CONTEXT256_SHAPES)
TURN = core.KINDS.index("turn")


def _shape_only_archive(shapes, metadata):
    # ZIP directory and metadata are real. Sentinel parameter headers let
    # the test stop exactly at the allocation-free checkpoint preflight.
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(metadata, dtype="u1"),
             **{name: np.zeros(1) for name in shapes})
    return stream.getvalue()


class _ReportedLength(io.BytesIO):
    def __init__(self, data, length):
        super().__init__(data)
        self.length = length

    def tell(self):
        if self.length is not None:
            length, self.length = self.length, None
            return length
        return super().tell()


def _check_room8192_size_gates(monkeypatch):
    arch = deep.ROOM8192_ARCHITECTURE
    layout = (arch, 2048, 2048, True, 2048, 2048, 2)
    legacy = deep._shapes(*layout)
    migrated = deep._shapes(*layout, turn_context=True)
    count = lambda shapes: sum(map(math.prod, shapes.values()))
    assert count(migrated) - count(legacy) == 42_012_672
    assert count(migrated) * 16 == 5_466_095_888
    assert count(deep._shapes(*layout, has_bimodal_critic=True, turn_context=True)) * 16 == 5_466_194_240
    old_limit = deep._max_checkpoint_bytes(arch)
    new_limit = deep._max_checkpoint_bytes(arch, turn_context=True)
    assert old_limit == 5200 * cuda.MIB
    assert new_limit == 5920 * cuda.MIB == 6_207_569_920

    directory = deep._npz_central_directory
    seen = []

    def check_directory(source, length, counts):
        seen.append(length)
        return directory(source, len(source.getbuffer()), counts)

    class ReachedParameterHeader(Exception):
        pass

    header = deep._npy_header

    def stop_at_parameter(member, info, *args, **kwargs):
        if info.filename != "metadata.npy":
            raise ReachedParameterHeader
        return header(member, info, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(deep, "_npz_central_directory", check_directory)
        patch.setattr(deep, "_npy_header", stop_at_parameter)
        for enabled, shapes, limit in ((False, legacy, old_limit), (True, migrated, new_limit)):
            data = _shape_only_archive(shapes, deep._metadata_bytes(*layout, turn_context=enabled))
            with pytest.raises(ReachedParameterHeader):
                deep._inspect_stream(_ReportedLength(data, limit), build=False, with_adam=False)
            assert seen[-1] == limit
            error = "bounded request size" if enabled else "metadata-selected architecture limit"
            with pytest.raises(ValueError, match=error):
                deep._inspect_stream(_ReportedLength(data, limit + 1), build=False, with_adam=False)
        assert seen == [old_limit, old_limit + 1, new_limit]
        small = (deep.ROOM_ARCHITECTURE, 64, 64, True, 64, 64, 2)
        data = _shape_only_archive(deep._shapes(*small, turn_context=True),
                                   deep._metadata_bytes(*small, turn_context=True))
        with pytest.raises(ValueError, match="metadata-selected architecture limit"):
            deep._inspect_stream(_ReportedLength(data, new_limit), build=False, with_adam=False)


def test_checkpoint_cap_5920_mib_and_legacy_metadata_bit_exact(model, tmp_path, monkeypatch):
    _check_room8192_size_gates(monkeypatch)
    parent = model.with_params({name: np.full(weight.shape, (i + 1) / 1024)
                                for i, (name, weight) in enumerate(model.params.items())})
    migrated, moments = deep.add_turn_context(parent, _adam_state(parent, warm=True))
    for candidate, adam in [(parent, None), (migrated, moments)]:
        path = tmp_path / f"turn-{candidate.turn_context}.npz"
        deep.save_model(candidate, path, adam_state=adam)
        restored, saved_adam = deep.load_model(path, with_adam=True)
        assert deep.parameter_sha(restored) == deep.parameter_sha(candidate)
        assert finetune.checked_model(restored, restored.architecture) is restored
        with np.load(path) as archive:
            stored = {name: archive[name] for name in archive.files}
        meta = json.loads(stored["metadata"].tobytes())
        if not candidate.turn_context:
            assert "turn_context" not in meta
            assert deep.parameter_sha(restored) == "a3993a774073f242c288f5881aeb057536a2af171ec4b0f0d942392bec06a0d2"
        else:
            assert meta["turn_context"] is True
            for name, value in moments.items():
                assert saved_adam[name].tobytes() == value.tobytes()
    contract = finetune.decision_context_contract(migrated.architecture, model=migrated)
    assert contract["heads"] == ["event", "shop_mid", "shop_final"]
    assert contract["branch_by_head"] == dict(event=0, shop_mid=1, shop_final=1, turn=2)

    bad = tmp_path / "mismatch.npz"
    for flag in (False, 1, None):
        altered = dict(meta, turn_context=flag)
        if flag is None:
            del altered["turn_context"]
        np.savez(bad, **(stored | {"metadata": np.frombuffer(json.dumps(altered).encode(), dtype="u1")}))
        with pytest.raises(ValueError):
            deep.load_model(bad, with_adam=True)
    names = (*CTX, *(f"adam_{moment}_{name}" for moment in ("first", "second") for name in CTX),
             "adam_branch_times")
    for name in names:
        broken = stored[name][:2]
        np.savez(bad, **(stored | {name: broken}))
        # The weights-only path must still validate all Adam shapes.
        with pytest.raises(ValueError, match="shape|member exceeds"):
            deep.load_model(bad)
        if name in CTX:
            corrupt = replace(migrated, params=migrated.params | {name: broken})
            with pytest.raises(ValueError, match="parameter layout"):
                finetune.checked_model(corrupt, corrupt.architecture)
            with pytest.raises(ValueError, match=name):
                deep.save_model(corrupt, bad)
        else:
            with pytest.raises(ValueError, match=name):
                deep.save_model(migrated, bad, adam_state=moments | {name: broken})

    with pytest.raises(ValueError, match="two-branch"):
        deep.add_turn_context(migrated)
    for arch in (deep.ROOM_ARCHITECTURE, deep.VISIBLE_ARCHITECTURE):
        with pytest.raises(ValueError, match="split-policy Room"):
            deep._shapes(arch, turn_context=True)
    with pytest.raises(ValueError, match="two-branch"):
        splitless = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32)
        deep.add_turn_context(deep._model({name: np.zeros(shape) for name, shape in
                                          deep._shapes(**splitless).items()}, **splitless))


def _readouts(architecture, params, cache):
    critic = architecture._critic_features(cache)
    return (architecture.critic_values(params, cache, blend_alpha=0.4),
            cache[-1] @ params["aux_w"] + params["aux_b"],
            critic @ params["critic_aux_w"] + params["critic_aux_b"],
            *architecture.bimodal_critic_components(params, cache).values())


def _warm_parent(model):
    rng = np.random.default_rng(91)
    parent = deep.add_bimodal_critic_heads(deep.add_aux_heads(model))
    return parent.with_params(parent.params | {
        name: rng.normal(0, 0.05, parent.params[name].shape)
        for name in (*deep._AUX_NAMES, *deep._BIMODAL_NAMES)
    })


def _torch_fp32(monkeypatch):
    resolved = replace(ppo.resolve_device("torch-cpu"), dtype="float32")
    monkeypatch.setattr(ppo, "_resolved", lambda _: resolved)


def _unchanged_branches(actual, expected, state, old_state, branches):
    for branch in branches:
        for name in CTX:
            assert actual.params[name][branch].tobytes() == expected.params[name][branch].tobytes()
            for moment in ("first", "second"):
                key = f"adam_{moment}_{name}"
                assert state[key][branch].tobytes() == old_state[key][branch].tobytes()
        assert state["adam_branch_times"][branch] == old_state["adam_branch_times"][branch]


def test_add_turn_context_step0_exact_and_conditional_grad_flow(model, monkeypatch):
    parent = _warm_parent(model)
    adam = _adam_state(parent, warm=True)
    adam["adam_branch_times"][:] = [2, 3]
    policy, state = deep.add_turn_context(parent, adam, seed=41)
    repeated = deep.add_turn_context(parent, seed=41)
    assert state["adam_branch_times"].tolist() == [2, 3, 0]
    assert state["adam_branch_times"].dtype.str == "<i8"
    for name, value in parent.params.items():
        if name in CTX:
            assert policy.params[name][:2].tobytes() == value.tobytes()
            assert policy.params[name][2].tobytes() == repeated.params[name][2].tobytes()
            assert np.any(policy.params[name][2]) == (name not in ("ctx_up", "ctx_b1", "ctx_b2"))
        else:
            assert policy.params[name] is value
    for name, value in adam.items():
        if name.startswith(("adam_first_ctx_", "adam_second_ctx_")):
            assert state[name][:2].tobytes() == value.tobytes()
            assert not np.any(state[name][2])
        elif name != "adam_branch_times":
            assert state[name].tobytes() == value.tobytes()

    rng = np.random.default_rng(235)
    for phase, kind in enumerate(core.KINDS):
        choices = options(phase, 3, rng)
        if phase == TURN:
            for choice in choices:
                del choice["decision_features"]
        pack = parent.pack_options(choices, kind)
        baseline, old_cache = parent.forward(parent.params, phase, pack)
        logits, cache = policy.forward(policy.params, phase, pack)
        np.testing.assert_array_equal(logits, baseline)
        for actual, expected in zip(_readouts(policy, policy.params, cache),
                                    _readouts(parent, parent.params, old_cache), strict=True):
            np.testing.assert_array_equal(actual, expected)

    turn = [_career(policy, rng, (2, 3, 4), kind="turn", aux_targets=TARGET)]
    other = [_career(policy, rng, (2, 3), kind="shop_mid", aux_targets=TARGET)]
    steps = core._prepare(policy, turn, 1.0, 0.95)[0]
    assert core._context_branches(steps) == []
    assert core._context_branches(steps, policy.params) == [2]
    for gradients in (_numpy_gradients, _torch_gradients):
        grads, _ = gradients(policy, steps, SETTINGS)
        assert {name for name in CTX if np.any(grads[name][2])} == {"ctx_up"}

    kwargs = dict(epochs=1, persist_adam=True, adam_state=state, seed=73, replay_after=False)
    learned, _, after = core.update(policy, turn, **kwargs)
    assert after["adam_branch_times"].tolist() == [2, 3, 1]
    grads, _ = _numpy_gradients(policy, steps, SETTINGS)
    expected_first = 0.1 * grads["ctx_up"][2]
    expected_second = 0.001 * grads["ctx_up"][2] ** 2
    np.testing.assert_allclose(after["adam_first_ctx_up"][2], expected_first, atol=1e-9, rtol=1e-6)
    np.testing.assert_allclose(after["adam_second_ctx_up"][2], expected_second, atol=1e-12, rtol=1e-6)
    expected_update = -3e-4 * grads["ctx_up"][2] / (np.abs(grads["ctx_up"][2]) + 1e-8)
    np.testing.assert_allclose(learned.params["ctx_up"][2], expected_update, atol=1e-12, rtol=0)
    for gradients in (_numpy_gradients, _torch_gradients):
        grads, _ = gradients(learned, steps, SETTINGS)
        assert {name for name in CTX if np.any(grads[name][2])} == set(CTX) - {"ctx_side"}

    _torch_fp32(monkeypatch)
    for update, extra in ((core.update, {}), (ppo.update, dict(device="torch-cpu", option_batch=4))):
        free, _, free_state = update(policy, other, **kwargs, **extra)
        _unchanged_branches(free, policy, free_state, state, (2,))
        trained, _, trained_state = update(policy, turn, **kwargs, **extra)
        _unchanged_branches(trained, policy, trained_state, state, (0, 1))
        assert trained_state["adam_branch_times"].tolist() == [2, 3, 1]


def _requests(dtype="float64"):
    cache = rollout._FixedSlabItemCache(None, config())
    requests = []
    for index, (kind, width, version) in enumerate((
            ("turn", 3, 1), ("turn", 4, 2), ("turn", 5, 3), ("event", 2, 2),
            ("shop_mid", 3, 3), ("deck", 3, 1), ("shop_final", 4, 1)), start=1):
        phase, pack, ids = decision(kind, width=width, n_items=3, compact=version != 1)
        dtype_code = int(version != 1 and dtype == "float32")
        delta = None
        if version == 3:
            rows = np.ascontiguousarray(pack[7], dtype="<f4" if dtype_code else "<f8")
            delta = rollout._ItemDelta(0, 0, 0, rows, np.arange(len(rows), dtype="<i4"))
        raw = rollout._encode_infer_request(index, index, phase, pack, ids, version=version,
                                             delta=delta, dtype_code=dtype_code)
        request = rollout._decode_infer_request(raw, 0)
        if delta is not None:
            assert cache.prepare((1, request.slot, request.episode_id), request) is None
            np.testing.assert_array_equal(request.visible_items, rows)
        if phase == TURN:
            assert request.side is None
        requests.append(request)
    return requests


def _batch_outputs(engine, requests):
    return engine.infer_batch(requests)[0]


def _numpy_predictions(policy, requests):
    out = []
    for r in requests:
        fields = tuple(np.asarray(a, dtype=np.float64) for a in rollout._dense_fields(r))
        side = np.zeros((r.n_opts, deep.CONTEXT_DIM)) if r.side is None else np.asarray(r.side, dtype=np.float64)
        pack = (*fields, side, r.visible_global.astype(np.float64), r.visible_items.astype(np.float64),
                np.array([[len(r.visible_items)]]))
        logits, cache = policy._forward_room(policy.params, r.phase, pack, card_indices=r.card_indices)
        out.append((logits, policy.critic_values(policy.params, cache, blend_alpha=0.4)[0]))
    return out


def _training_predictions(policy, requests, dtype, compiler):
    tensor = tensor_factory(dtype)
    params = {name: tensor(value) for name, value in policy.params.items()}
    steps = []
    for r in requests:
        side = np.zeros((r.n_opts, deep.CONTEXT_DIM)) if r.side is None else r.side
        pack = (*rollout._dense_fields(r), side, r.visible_global, r.visible_items,
                np.array([[len(r.visible_items)]]))
        steps.append(core._Step(r.phase, pack, np.zeros(r.n_opts), 0, np.zeros(r.n_opts),
                                None, 0.2, 0.7, 0.1, r.card_indices))
    fixed = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), str(dtype).split(".")[1])
    outputs = {}
    padded_turn = False
    with torch.no_grad():
        for chunk, groups in ppo._microbatches(steps, 64, True, 0.35, False):
            for phase, width, group, hidden, _, mask, _, critic, _ in ppo._chunk_predictions(
                    torch, params, chunk, groups, tensor, policy.depth, None, fixed,
                    ppo._matmul, ppo._residual_trunk, compiler):
                logits = (hidden @ params["heads"][phase]).reshape(len(group), width)
                old = critic @ params["value_w"] + params["value_bias"][0]
                fail, ok, fail_value = (critic @ params[f"{name}_w"] + params[f"{name}_b"][0]
                                        for name in ("fail", "v_ok", "v_fail"))
                values = 0.6 * old + 0.4 * ((1 - fail.sigmoid()) * ok + fail.sigmoid() * fail_value)
                padded_turn |= phase == TURN and mask is not None
                for row, step in enumerate(group):
                    outputs[id(step)] = (logits[row, :len(step.prior)].numpy(), values[row].item())
    assert padded_turn
    return [outputs[id(step)] for step in steps]


def _assert_outputs(expected, actual, tolerance):
    for (logits, value), (other_logits, other_value) in zip(expected, actual, strict=True):
        assert np.max(np.abs(logits - other_logits)) < tolerance
        assert abs(value - other_value) < tolerance


@pytest.mark.parametrize(("precision", "tolerance"), [("float64", 1e-12), ("float32", 1e-6)])
def test_nonzero_ctx_up_three_engine_and_real_wire_roundtrip_parity(model, monkeypatch, precision, tolerance):
    parent = _warm_parent(model)
    policy, moments = deep.add_turn_context(parent, _adam_state(parent, warm=True), seed=351)
    up = policy.params["ctx_up"].copy()
    up[2] = np.random.default_rng(105).normal(0, 0.05, up[2].shape)
    policy = policy.with_params(policy.params | {"ctx_up": up})
    cfg = config(precision, blend_alpha=0.4)
    engine = rollout.BatchedTorchEngine(policy, cfg)
    reference = rollout._CpuReferenceEngine(policy, cfg)
    dtype = getattr(torch, precision)
    requests = _requests(precision)
    explicit_side = np.full((requests[1].n_opts, deep.CONTEXT_DIM), 0.25, dtype=precision)
    mixed_side = [requests[0], replace(requests[1], side=explicit_side), *requests[2:]]
    compile_config = cuda.CompileConfig(True, "default", "eager", (16, 64), 2)
    runner = ppo._BucketedCompiledRunner(torch, torch.device("cpu"), compile_config, None)
    for batch in (requests, mixed_side, requests[:3]):
        expected = _numpy_predictions(policy, batch)
        for rollout_engine in (engine, reference):
            _assert_outputs(expected, _batch_outputs(rollout_engine, batch), tolerance)
        for compiler in (None, runner):
            _assert_outputs(expected, _training_predictions(policy, batch, dtype, compiler), tolerance)
    assert runner.compiled_calls > 0
    assert set(runner.wrappers) == {"trunk", "critic_mlp"}

    competing = requests[0]
    changed = competing.features.copy()
    changed[1] += 0.2
    modified = replace(competing, features=changed)

    def adapter_effect(request):
        return _numpy_predictions(policy, [request])[0][0] - _numpy_predictions(parent, [request])[0][0]

    # The first option itself is unchanged. Remove the parent's shared-turn
    # trunk effect and observe a change in the learned turn adapter residual.
    assert abs(adapter_effect(competing)[0] - adapter_effect(modified)[0]) > 1e-7

    rng = np.random.default_rng(318)
    episodes = [_career(policy, rng, (3, 4), kind=kind, reward=reward, aux_targets=TARGET)
                for kind, reward in (("turn", 0.7), ("event", 0.4), ("shop_final", 1.2))]
    kwargs = dict(epochs=2, batch_size=6, seed=74, learning_rate=5e-5, persist_adam=True, adam_state=moments,
                  replay_after=False, aux_coef=0.15, fail_head_coef=0.1, cond_value_coef=0.2,
                  bimodal_blend_alpha=0.0)
    baseline, _, baseline_state = core.update(policy, episodes, **kwargs)
    assert baseline_state["adam_branch_times"].tolist() == [3, 3, 2]
    if precision == "float32":
        _torch_fp32(monkeypatch)
    for compile_enabled in ("0", "1"):
        monkeypatch.setenv("UMA_PPO_TORCH_COMPILE", compile_enabled)
        monkeypatch.setenv("UMA_PPO_TORCH_COMPILE_BACKEND", "eager")
        monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
        trained, report, trained_state = ppo.update(policy, episodes, device="torch-cpu", option_batch=7, **kwargs)
        if compile_enabled == "1":
            assert report["torch_compile"]["compiled_calls"] > 0
        for actual, expected in ((trained.params, baseline.params), (trained_state, baseline_state)):
            for name in expected:
                assert np.max(np.abs(actual[name] - expected[name])) < tolerance, name
        trained_engine = rollout.BatchedTorchEngine(trained, cfg)
        _assert_outputs(_numpy_predictions(baseline, mixed_side),
                        _batch_outputs(trained_engine, mixed_side), tolerance)


class _LiveTensorPeak(TorchDispatchMode):
    """Track live unique storage across real CPU operations and inference views."""

    def __init__(self, existing=()):
        self.existing = {tensor.untyped_storage().data_ptr() for tensor in existing}
        self.references = []
        self.peak = 0

    def live_bytes(self):
        live = {}
        retained = []
        for ref in self.references:
            tensor = ref()
            if tensor is not None:
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in self.existing:
                    live[storage.data_ptr()] = storage.nbytes()
                    retained.append(ref)
        self.references = retained
        return sum(live.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.references.extend(weakref.ref(t) for t in tree_leaves(result) if isinstance(t, torch.Tensor))
        self.peak = max(self.peak, self.live_bytes())
        return result


def _budget_at(allocated):
    total = 24_000_000_000
    return cuda.CudaMemoryBudget(total_bytes=total, allocated_bytes=allocated, free_bytes=total - allocated)


def test_real_context_width_budget_and_rollout_admission_gates(monkeypatch):
    for context_width in (64, 16):
        quarter = (dict(visible_dim=64, residual_rank=64, candidate_dim=64) if context_width == 64 else {})
        layout = dict(token_dim=32, architecture=deep.ROOM_ARCHITECTURE, split_policy=True,
                      turn_context=True, **quarter)
        params = {name: torch.empty(shape, device="meta") for name, shape in deep._shapes(**layout).items()}
        steps = [SimpleNamespace(phase=TURN, prior=range(25000),
                                 pack=(None, np.empty((25000, 6, 0)), None, None, None, None, None, ()))]

        def estimate(**kwargs):
            assert kwargs["token"] == 32
            assert kwargs["context_width"] == context_width and kwargs["turn_context"]
            base = 4 * ((4 + 8 * 5) * 256 + 12 * 25000 * 256 + 12 * 25000 * 6 * 32)
            extra = 4 * 25000 * (2 * 256 + 4 * context_width)
            assert kwargs["padded_option_rows"] == 25000
            result = cuda.CudaMemoryBudget.estimate_row_working_set(**kwargs)
            assert result == base + extra + max(64 * cuda.MIB, int(0.15 * (base + extra)))
            return result

        budget = _budget_at(0)
        monkeypatch.setattr(budget, "estimate_row_working_set", estimate)
        assert ppo._option_budget(budget, params, steps, 5, 25000, 0) == 25000
    with pytest.raises(ValueError, match="positive context width"):
        cuda.CudaMemoryBudget.estimate_row_working_set(
            trunk_rows=0, padded_option_rows=0, card_rows=0, card_tokens=6, visible_item_rows=0,
            hidden=256, token=32, item_width=32, depth=5, turn_context=True)

    # Exercise real full-batch and mixed-branch tensor lifetimes on CPU,
    # including BF16 GEMM casts and FP32 activation storage.
    compact_layout = dict(token_dim=32, architecture=deep.ROOM_ARCHITECTURE, split_policy=True)
    rng = np.random.default_rng(11)
    small = deep._model({name: rng.normal(0, 0.02, shape) for name, shape in
                         deep._shapes(**compact_layout).items()}, **compact_layout)
    engine = rollout.BatchedTorchEngine(deep.add_turn_context(small), config("bfloat16"))
    engine._width = max(small.hidden_size, small.token_dim * core.v3.MAX_CARDS)
    requests = _requests()
    requests[1] = replace(requests[1], side=np.full((requests[1].n_opts, deep.CONTEXT_DIM), 0.2))
    apply_context = engine._apply_context

    def observed_apply(hidden, indices, batch, gemm):
        existing = (hidden, *indices.values(), *engine.params.values())
        with _LiveTensorPeak(existing) as usage:
            apply_context(hidden, indices, batch, gemm)
        assert usage.live_bytes() == 0
        _, count, full, _, sizes = batch
        rows = int(sum(sizes))
        assert usage.peak <= rollout._rollout_context_bytes(
            rows, count, small.hidden_size, engine.context_width, 4, 2)
        assert full == (rows == len(hidden))

    monkeypatch.setattr(engine, "_apply_context", observed_apply)
    for batch in (requests[:3], requests):
        with _LiveTensorPeak((*engine.params.values(), engine.vis_global_w, engine.vis_item_w)) as usage:
            engine.infer_batch(batch)
        rows = sum(max(r.n_opts, r.m_cards) for r in batch)
        assert usage.peak <= rollout._rollout_working_set(engine, rows, len(batch))

    # Room8192 projection and optimizer residency are shape-only. Exercise
    # each decimal gate one byte on either side of the estimated peak.
    layout = (deep.ROOM8192_ARCHITECTURE, 2048, 2048, True, 2048, 2048, 2)
    shapes = deep._shapes(*layout, has_aux=True, has_bimodal_critic=True, turn_context=True)
    weight_bytes = 4 * sum(math.prod(shape) for shape in shapes.values())
    assert weight_bytes * 4 < cuda.TARGET_GPU_BYTES
    wide = SimpleNamespace(context_branch_count=3, hidden_size=8192, context_width=2048,
                           _width=2048 * 6, numpy_dtype=np.float32, config=config("bfloat16"))
    options, decisions = rollout._OPTION_LIMIT // 2, 24
    estimate = lambda n: rollout._rollout_working_set(wide, n, min(n, decisions))
    activation = estimate(options)
    training = cuda.CudaMemoryBudget.estimate_row_working_set(
        trunk_rows=decisions * 2, padded_option_rows=4096, card_rows=4096, card_tokens=6, visible_item_rows=0,
        hidden=8192, token=2048, item_width=4096, depth=5, turn_context=True, context_width=2048)
    for working in (activation, training):
        assert _budget_at(cuda.TARGET_GPU_BYTES - working).compile_has_headroom(working)
        assert not _budget_at(cuda.TARGET_GPU_BYTES - working + 1).compile_has_headroom(working)
        admitted = _budget_at(cuda.ADMISSION_LIMIT_BYTES - working)
        assert admitted.admit_estimated_options(options, options, lambda _: working, 0) == options
        with pytest.raises(MemoryError, match="admit one complete decision"):
            _budget_at(cuda.ADMISSION_LIMIT_BYTES - working + 1).admit_estimated_options(
                options, options, lambda _: working, 0)
        _budget_at(cuda.ABSOLUTE_LIMIT_BYTES - working).require_capacity(working)
        with pytest.raises(MemoryError, match="absolute VRAM budget"):
            _budget_at(cuda.ABSOLUTE_LIMIT_BYTES - working + 1).require_capacity(working)
    assert _budget_at(cuda.ADMISSION_LIMIT_BYTES - activation + 1).admit_estimated_options(
        options, 4096, estimate, 0) == options // 2
    budget = _budget_at(weight_bytes)
    max_options = rollout._OPTION_LIMIT
    fitted = budget.admit_estimated_options(max_options, 4096, estimate, 0)
    assert fitted < max_options
    assert estimate(fitted) + weight_bytes <= cuda.ADMISSION_LIMIT_BYTES < estimate(2 * fitted) + weight_bytes
