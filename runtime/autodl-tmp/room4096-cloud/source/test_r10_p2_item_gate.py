"""CPU acceptance tests for the R10.2 visible-item saliency gates."""

from dataclasses import replace
from itertools import product
import json
import math

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as finetune
from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as ri
from test_phase_a_ppo_opt import adam, episode, model, tensor_factory, torch_threads
from test_phase_b_rollout_opt import request_for
from test_r3_phase_c_critic_popart import _adam_state
from test_r4_phase_a_delta_ipc import config
from test_r5_phase_c1_aux_parity import (
    _compare_arrays, _mixed, _numpy_gradients, _torch_gradients, SETTINGS,
)
from test_r6_phase_0_semantics_sync import assert_metrics, critic_options
from test_r9_p2_slab_project_batch import ProjectionLifetime, assert_consistent, delta_request, make_cache
from test_r9_p4_turn_context import (
    _numpy_predictions, _ReportedLength, _requests, _shape_only_archive,
    _torch_fp32, _training_predictions, _warm_parent,
)


OBS, CRITIC = GATES = ("obs_item_gate_w", "critic_item_gate_w")
EVENT = core.KINDS.index("event")
LEGACY_CLOCKS = ("obs_global_w", "obs_item_w", "obs_query", "obs_up")


@pytest.fixture(scope="module")
def asymmetric():
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32, visible_dim=4,
                  split_policy=True, residual_rank=32, candidate_dim=8)
    rng = np.random.default_rng(102)
    return deep._model({name: rng.normal(0, 0.05, shape) for name, shape in deep._shapes(**layout).items()},
                       **layout)


@pytest.fixture
def gated(asymmetric):
    policy = deep.add_item_gate(deep.add_turn_context(_warm_parent(asymmetric)))
    rng = np.random.default_rng(76)
    return policy.with_params(policy.params | {name: rng.normal(0, 0.7, (24, 1)) for name in GATES})


def _outputs_close(actual, expected, atol=1e-12):
    for (logits, value), (ref_logits, ref_value) in zip(actual, expected, strict=True):
        np.testing.assert_allclose(logits, ref_logits, atol=atol, rtol=0)
        assert value == pytest.approx(ref_value, abs=atol, rel=0)
        if atol == 0:
            assert logits.tobytes() == ref_logits.tobytes()
            assert np.float64(value).tobytes() == np.float64(ref_value).tobytes()


@pytest.mark.parametrize("turn_context", [False, True])
def test_zero_gate_equivalence_and_migration(model, tmp_path, monkeypatch, turn_context):
    golden = model.with_params({name: np.full(weight.shape, (i + 1) / 1024)
                                for i, (name, weight) in enumerate(model.params.items())})
    assert deep.parameter_sha(golden) == "a3993a774073f242c288f5881aeb057536a2af171ec4b0f0d942392bec06a0d2"
    path = tmp_path / "legacy.npz"
    deep.save_model(golden, path)
    with np.load(path) as archive:
        assert "item_gate" not in json.loads(archive["metadata"].tobytes())
    assert deep.checkpoint_parameter_sha(path) == deep.parameter_sha(golden)

    parent = _warm_parent(model)
    if turn_context:
        parent = deep.add_turn_context(parent)
    old = _adam_state(parent, warm=True)
    old["adam_obs_times"][:] = [3, 1, 2, 0]
    policy, state = deep.add_item_gate(parent, old)
    assert deep.parameter_sha(policy) != deep.parameter_sha(parent)
    assert policy._layout() == parent._layout() | {"item_gate": True}
    assert sum(policy.params[n].size for n in GATES) == 48
    for name in parent.params:
        assert policy.params[name] is parent.params[name]
    for name in old.keys() - {"adam_obs_times"}:
        assert state[name] is old[name]
    assert deep._ROOM_ADAM_OBSERVATIONS == LEGACY_CLOCKS
    assert deep._room_adam_observations(True) == (*LEGACY_CLOCKS, OBS)
    np.testing.assert_array_equal(state["adam_obs_times"], [3, 1, 2, 0, 0])
    for name in GATES:
        np.testing.assert_array_equal(policy.params[name], np.zeros((24, 1), dtype=np.float64))
        for moment in ("first", "second"):
            np.testing.assert_array_equal(state[f"adam_{moment}_{name}"], np.zeros((24, 1), dtype=np.float32))

    requests = _requests()
    _outputs_close(_numpy_predictions(policy, requests), _numpy_predictions(parent, requests), 0)
    _outputs_close(_training_predictions(policy, requests, torch.float64, None),
                   _training_predictions(parent, requests, torch.float64, None), 0)
    cfg = config(blend_alpha=0.4)
    reference = [ri._CpuReferenceEngine(m, cfg) for m in (policy, parent)]
    _outputs_close(*(engine.infer_batch(requests)[0] for engine in reference), 0)
    engines = [ri.BatchedTorchEngine(m, cfg) for m in (policy, parent)]
    try:
        _outputs_close(*(engine.infer_batch(requests)[0] for engine in engines), 0)
        cached = []
        for engine in engines:
            engine.item_cache = cache = make_cache(monkeypatch, engine, 12)
            req = delta_request(cache, 1, [3, 0, 3, 1])
            cold = engine.infer_batch([req])[0]
            _outputs_close(engine.infer_batch([req])[0], cold, 0)
            cached.append(cold)
        _outputs_close(*cached, 0)
    finally:
        for engine in engines:
            engine.close()

    learned = policy.with_params(policy.params | {n: np.full((24, 1), 0.25) for n in GATES})
    state["adam_first_" + OBS][0, 0] = 0.125
    before = {name: array.copy() for name, array in state.items()}
    sha = deep.parameter_sha(learned)
    with pytest.raises(ValueError, match="already has item gate"):
        deep.add_item_gate(learned, state)
    assert deep.parameter_sha(learned) == sha
    _compare_arrays(state, before, 0)


def _project_numpy(policy, items):
    return np.concatenate([
        np.tanh(items @ policy.params[f"{branch}_item_w"])
        * (1 + np.tanh(items @ policy.params[f"{branch}_item_gate_w"]))
        for branch in ("obs", "critic")
    ], axis=1)


def test_nonzero_asymmetric_parity(gated, monkeypatch):
    policy = gated
    assert policy.params["obs_item_w"].shape[1] != policy.params["critic_item_w"].shape[1]
    assert not np.array_equal(policy.params[OBS], policy.params[CRITIC])
    requests = _requests()
    expected = _numpy_predictions(policy, requests)
    for name, affected in ((OBS, 0), (CRITIC, 1)):
        ungated = policy.with_params(policy.params | {name: np.zeros((24, 1))})
        for before, after in zip(expected[:5], _numpy_predictions(ungated, requests[:5]), strict=True):
            assert np.max(np.abs(before[affected] - after[affected])) > 1e-8
            np.testing.assert_array_equal(before[1 - affected], after[1 - affected])

    cfg = config(blend_alpha=0.4)
    engine = ri.BatchedTorchEngine(policy, cfg)
    ref = ri._CpuReferenceEngine(policy, cfg)
    try:
        outputs = engine.infer_batch(requests)[0]
        _outputs_close(outputs, expected)
        _outputs_close(ref.infer_batch(requests)[0], expected)
        errors, _, _ = ri._compare_shadow(ref, [(r, i, *row)
                                               for i, (r, row) in enumerate(zip(requests, outputs, strict=True))])
        assert max(max(row[-2:]) for row in errors) <= 1e-12

        engine.item_cache = slab = make_cache(monkeypatch, engine, 8)
        batch = [delta_request(slab, 1, ids) for ids in ([4, 0, 4, 1], [2, 1, 2, 4], [])]
        table = batch[0].item_delta.new_rows
        steps = []
        for req in batch:
            ids = req.item_delta.item_ids
            prior = np.zeros(req.n_opts)
            pack = (*ri._dense_fields(req), req.side, req.visible_global, req.visible_items, np.array([[len(ids)]]))
            logits, cache = policy._forward_room(policy.params, req.phase, pack, card_indices=req.card_indices)
            _, log_probs = core._distribution(logits, prior)
            value = policy.critic_values(policy.params, cache)[0]
            pack = (*pack[:7], ids, pack[8])
            steps.append(core._Step(req.phase, pack, prior, 0, log_probs, None, value,
                                    0.7, 0.1, req.card_indices, table))
        contexts = core._room_replay_items(policy.params, steps)
        for req, step in zip(batch, steps, strict=True):
            rows = req.visible_items
            np.testing.assert_allclose(contexts[id(step)], _project_numpy(policy, rows).sum(0)
                                       / math.sqrt(max(1, len(rows))), atol=1e-12, rtol=0)
        assert_metrics(core._batch(policy, steps, replay=True, **SETTINGS)[0],
                       core._batch(policy, steps, **SETTINGS)[0], atol=1e-12, rtol=0)
        for _ in range(2):
            _outputs_close(engine.infer_batch(batch)[0], _numpy_predictions(policy, batch))
        assert slab._misses == 6 and slab._hits == 10
        assert_consistent(slab)
    finally:
        engine.close()
        ref.close()

    _outputs_close(_training_predictions(policy, requests, torch.float64, None), expected)
    opts = critic_options("both")
    bimodal, popart = core._critic_options(
        policy, bimodal_detach_trunk=True, **{name: opts[name] for name in (
            "fail_head_coef", "cond_value_coef", "bimodal_blend_alpha", "popart", "popart_state")})
    settings = SETTINGS | dict(bimodal=bimodal, popart_state=popart, value_loss_type="huber", huber_delta=1.0)
    full = core._batch(policy, steps, **settings)[0]
    tensor = tensor_factory(torch.float64)
    fixed = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), "float64")
    params = {name: tensor(value) for name, value in policy.params.items() if not name.startswith("obs_")}
    actual = ppo._post_update_critic_metrics(torch, params, steps, tensor, settings, policy.depth, 8, fixed=fixed)
    assert_metrics(actual, {name: full[name] for name in actual}, atol=1e-12, rtol=0)


def test_cpu_compiled_training(gated):
    if not callable(getattr(torch, "compile", None)) or not torch._dynamo.is_dynamo_supported():
        pytest.skip("torch.compile is unavailable on this CPU runtime")
    runner = ppo._BucketedCompiledRunner(
        torch, torch.device("cpu"), cuda.CompileConfig(True, "default", "eager", (16, 64), 2), None)
    requests = _requests()
    try:
        _outputs_close(_training_predictions(gated, requests, torch.float64, runner),
                       _numpy_predictions(gated, requests))
        assert runner.compiled_calls > 0
    finally:
        runner.close()

    req, pack = request_for(width=3, n_items=4)
    prior = np.zeros(req.n_opts)
    group = [core._Step(req.phase, pack, prior, 0, prior, None, 0.0, 1.0, 0.0)]
    params = {name: torch.tensor(weight, dtype=torch.float64) for name, weight in gated.params.items()}

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64)

    def visible(params):
        return ppo._visible_contexts(torch, params, group, tensor)

    for actual, expected in zip(torch.compile(visible, backend="eager")(params), visible(params), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("failure", ["critic gate GEMM", "slab write"])
def test_gated_slab_atomic_publish_and_precision_promotion(gated, monkeypatch, failure):
    audited = ri.AuditedRolloutEngine(gated, config(dtype="bfloat16", blend_alpha=0.4))
    engine = audited.fast
    engine.item_cache = slab = make_cache(monkeypatch, engine, 4)
    req = delta_request(slab, 1, [4, 1, 4, 0], dtype_code=1)
    free = slab._free_slots.copy()
    write = torch.Tensor.index_copy_

    def checked_gemm(left, right):
        if right is engine.params[CRITIC] and failure == "critic gate GEMM":
            assert req.item_cache_entry.gpu_slots is None
            raise RuntimeError(failure)
        return engine._gemm(left, right)

    def checked_write(tensor, dim, index, src):
        if tensor is slab._slab and failure == "slab write":
            assert req.item_cache_entry.gpu_slots is None
            write(tensor, dim, index[-1:], src[-1:])
            raise RuntimeError(failure)
        return write(tensor, dim, index, src)

    try:
        with monkeypatch.context() as patch, torch.inference_mode():
            patch.setattr(torch.Tensor, "index_copy_", checked_write)
            with pytest.raises(RuntimeError, match=failure):
                slab.project_batch(engine, checked_gemm, [req])
        assert req.item_cache_entry.gpu_slots is None
        np.testing.assert_array_equal(slab._free_slots, free)
        assert_consistent(slab)

        with torch.inference_mode():
            slab.project_batch(engine, engine._gemm, [req])
            assert req.item_cache_entry.gpu_slots is not None
        assert audited._promote()
        engine = audited.fast
        assert slab._projection_precision(engine) == (torch.float32, False)
        slab.pin((), engine)
        assert req.item_cache_entry.gpu_slots is None
        with torch.inference_mode():
            actual = slab.project_batch(engine, engine._gemm, [req])
        np.testing.assert_allclose(actual.numpy(), _project_numpy(gated, req.visible_items), atol=1e-7, rtol=0)
        assert_consistent(slab)
    finally:
        audited.close()


def test_gradients(gated):
    steps = core._prepare(gated, _mixed(gated), 1.0, 0.95)[0]
    analytical, report = _numpy_gradients(gated, steps, SETTINGS)
    for fixed in (False, True):
        actual, loss = _torch_gradients(gated, steps, SETTINGS, fixed=fixed)
        _compare_arrays(actual, analytical, 1e-12)
        assert loss == pytest.approx(report["loss"], abs=1e-12, rel=0)
    for name in ("obs_item_w", "critic_item_w", *GATES):
        grad = analytical[name]
        assert np.abs(grad).max() > 1e-8
        for index in np.argsort(np.abs(grad), axis=None)[-3:]:
            losses = []
            for offset in (-1e-5, 1e-5):
                weight = gated.params[name].copy()
                weight.flat[index] += offset
                perturbed = gated.with_params(gated.params | {name: weight})
                losses.append(core._batch(perturbed, steps, **SETTINGS)[0]["loss"])
            assert (losses[1] - losses[0]) / 2e-5 == pytest.approx(grad.flat[index], abs=1e-7, rel=0)


@pytest.mark.parametrize("turn,item_gate,aux,bimodal", tuple(product((False, True), repeat=4)))
def test_codec_roundtrip(asymmetric, tmp_path, turn, item_gate, aux, bimodal):
    policy = asymmetric
    state = _adam_state(policy, warm=True)
    if item_gate:
        policy, state = deep.add_item_gate(policy, state)
    if turn:
        policy, state = deep.add_turn_context(policy, state)
    if aux:
        policy, state = deep.add_aux_heads(policy, state)
    if bimodal:
        policy, state = deep.add_bimodal_critic_heads(policy, state)
    if item_gate:
        policy = policy.with_params(policy.params | {OBS: np.full((24, 1), 0.125)})
        state["adam_second_" + OBS][:] = 0.25

    for moments in (None, state):
        path = tmp_path / f"gate-{moments is not None}.npz"
        deep.save_model(policy, path, adam_state=moments)
        restored, loaded_state = deep.load_model(path, with_adam=True)
        assert finetune.checked_model(restored, policy.architecture) is restored
        assert restored._layout() == policy._layout()
        _compare_arrays(restored.params, policy.params, 0)
        assert deep.checkpoint_parameter_sha(path) == deep.parameter_sha(policy)
        if moments is None:
            assert loaded_state is None
        else:
            _compare_arrays(loaded_state, moments, 0)


def test_codec_rejects_inconsistent_metadata_parameters_and_adam(asymmetric, tmp_path):
    policy, state = deep.add_item_gate(asymmetric, _adam_state(asymmetric))
    ungated = tmp_path / "legacy.npz"
    gated = tmp_path / "gated.npz"
    deep.save_model(asymmetric, ungated, adam_state=_adam_state(asymmetric))
    deep.save_model(policy, gated, adam_state=state)
    with np.load(gated) as archive:
        members = dict(archive)
    with np.load(ungated) as archive:
        old = dict(archive)
    meta = json.loads(members["metadata"].tobytes())

    def metadata(flags):
        return np.frombuffer(json.dumps(flags).encode(), dtype=np.uint8)

    malformed = tmp_path / "malformed.npz"
    cases = [
        members | {"metadata": metadata(meta | {"item_gate": value})} for value in (1, False, None)
    ] + [
        members | {"metadata": old["metadata"]},
        old | {"metadata": members["metadata"]},
        {name: value for name, value in members.items() if name != OBS},
        members | {"adam_obs_times": old["adam_obs_times"]},
        old | {"adam_obs_times": members["adam_obs_times"]},
        members | {"adam_first_" + CRITIC: np.zeros((24, 2), dtype=np.float32)},
        {name: value for name, value in members.items() if name != "adam_second_" + OBS},
    ]
    for case in cases:
        np.savez(malformed, **case)
        for reader in (deep.load_model, deep.checkpoint_parameter_sha):
            with pytest.raises(ValueError):
                reader(malformed)

    with pytest.raises(ValueError, match="adam_obs_times"):
        deep.save_model(policy, tmp_path / "bad-save.npz", adam_state=state | {
            "adam_obs_times": old["adam_obs_times"],
        })
    with pytest.raises(ValueError, match="adam_obs_times"):
        deep.add_item_gate(asymmetric, _adam_state(asymmetric) | {
            "adam_obs_times": state["adam_obs_times"],
        })
    with pytest.raises(ValueError, match="parameter layout"):
        finetune.checked_model(replace(policy, item_gate=False), policy.architecture)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep._shapes(deep.VISIBLE_ARCHITECTURE, split_policy=True, item_gate=True)
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32)
    shared = deep._model({name: np.zeros(shape) for name, shape in deep._shapes(**layout).items()}, **layout)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep.add_item_gate(shared)


@pytest.mark.parametrize("turn,cap", [(False, 5200), (True, 5920)])
def test_full_room8192_checkpoint_cap(monkeypatch, turn, cap):
    arch = deep.ROOM8192_ARCHITECTURE
    dims = (2048, 2048, True, 2048, 2048, 2)
    flags = dict(has_bimodal_critic=True, turn_context=turn, item_gate=True)
    shapes = deep._shapes(arch, *dims, has_aux=True, **flags)
    adam_layout = deep._room_adam_layout(*dims, has_aux=True, **flags)
    length = deep._max_checkpoint_bytes(arch, turn_context=turn, shapes=shapes)
    assert length == cap * cuda.MIB
    weights = sum(math.prod(shape) * 8 for shape in shapes.values())
    moments = sum(math.prod(shape) * np.dtype(dtype).itemsize for shape, dtype in adam_layout.values())
    assert weights + moments + (len(shapes) + len(adam_layout) + 1) * 4096 < length

    # Use real ZIP membership and metadata, but stop before weights are read.
    directory, header = deep._npz_central_directory, deep._npy_header

    class ReachedHeader(Exception):
        pass

    def inspect_header(member, info, *args, **kwargs):
        if info.filename != "metadata.npy":
            raise ReachedHeader
        return header(member, info, *args, **kwargs)

    monkeypatch.setattr(deep, "_npz_central_directory",
                        lambda source, size, counts: directory(source, len(source.getbuffer()), counts))
    monkeypatch.setattr(deep, "_npy_header", inspect_header)
    payload = _shape_only_archive(shapes | adam_layout, deep._metadata_bytes(arch, *dims, **flags))
    with pytest.raises(ReachedHeader):
        deep._inspect_stream(_ReportedLength(payload, length), build=False, with_adam=False)
    with pytest.raises(ValueError, match="architecture limit|bounded request size"):
        deep._inspect_stream(_ReportedLength(payload, length + 1), build=False, with_adam=False)


@pytest.mark.parametrize("foreach", ["0", "1"])
def test_warm_then_no_items_and_fp32_readback(asymmetric, monkeypatch, foreach):
    monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", foreach)
    policy = deep.add_item_gate(asymmetric)
    initial = _adam_state(policy)
    options = dict(epochs=1, batch_size=1, persist_adam=True, replay_after=False,
                   learning_rate=2e-4, normalize_advantages=False)
    with_items = [episode(policy, [(EVENT, 3)], items=3)]
    warm, _, state = core.update(policy, with_items, adam_state=initial, **options)
    torch_warm, _, torch_state = ppo.update(policy, with_items, device="torch-cpu", adam_state=initial, **options)
    _compare_arrays(torch_warm.params, warm.params, 1e-12)
    _compare_arrays(torch_state, state, 1e-12)
    np.testing.assert_array_equal(state["adam_obs_times"], [1, 1, 1, 1, 1])
    for name in GATES:
        for moment in ("first", "second"):
            assert np.any(state[f"adam_{moment}_{name}"])

    empty_items = [episode(warm, [(EVENT, 3)], items=0)]
    expected, _, ref_state = core.update(warm, empty_items, adam_state=state, **options)
    first = 0.9 * state["adam_first_" + CRITIC].astype(np.float64)
    second = 0.999 * state["adam_second_" + CRITIC].astype(np.float64)
    update = options["learning_rate"] * (first / (1 - 0.9**2)) / (np.sqrt(second / (1 - 0.999**2)) + 1e-8)
    np.testing.assert_array_equal(expected.params[CRITIC], warm.params[CRITIC] - update)
    assert np.any(update)
    np.testing.assert_array_equal(ref_state["adam_first_" + CRITIC], first.astype(np.float32))
    np.testing.assert_array_equal(ref_state["adam_second_" + CRITIC], second.astype(np.float32))

    for fp32 in (False, True):
        if fp32:
            _torch_fp32(monkeypatch)
            assert warm.params[OBS].astype(np.float32).astype(np.float64).tobytes() != warm.params[OBS].tobytes()
        actual, _, resumed = ppo.update(warm, empty_items, device="torch-cpu", adam_state=state, **options)
        atol = 1e-7 if fp32 else 1e-12
        for key, reference in ((actual, resumed), (expected, ref_state)):
            assert key.params[OBS].tobytes() == warm.params[OBS].tobytes()
            for moment in ("first", "second"):
                name = f"adam_{moment}_{OBS}"
                assert reference[name].tobytes() == state[name].tobytes()
            np.testing.assert_array_equal(reference["adam_obs_times"], [2, 1, 2, 2, 1])
            assert reference["adam_iteration"] == 2
        np.testing.assert_allclose(actual.params[CRITIC], expected.params[CRITIC], atol=atol, rtol=0)
        for moment in ("first", "second"):
            name = f"adam_{moment}_{CRITIC}"
            np.testing.assert_allclose(resumed[name], ref_state[name], atol=atol, rtol=0)


@pytest.mark.parametrize("foreach", ["0", "1"])
def test_global_clock_at_5000(asymmetric, monkeypatch, foreach):
    monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", foreach)
    parent_state = _adam_state(asymmetric, warm=True)
    parent_state["adam_iteration"][...] = 5000
    policy, state = deep.add_item_gate(asymmetric, parent_state)
    episodes = [episode(policy, [(EVENT, 4)], items=4)]
    steps, *_ = core._prepare(policy, episodes, 1.0, 0.95)
    grads, _ = _numpy_gradients(policy, steps, SETTINGS)
    g = grads[CRITIC]
    assert np.abs(g).max() > 1e-6
    lr = 2e-4
    expected = -lr * (0.1 * g / (1 - 0.9**5001)) / (np.sqrt(0.001 * g**2 / (1 - 0.999**5001)) + 1e-8)
    kwargs = dict(epochs=1, batch_size=1, persist_adam=True, replay_after=False, learning_rate=lr,
                  adam_state=state, normalize_advantages=False)
    for update, device in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        trained, _, resumed = update(policy, episodes, **kwargs, **device)
        np.testing.assert_allclose(trained.params[CRITIC], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(resumed["adam_first_" + CRITIC], (0.1 * g).astype(np.float32),
                                   atol=1e-12, rtol=0)
        assert resumed["adam_iteration"] == 5001 and resumed["adam_obs_times"][4] == 1


@pytest.mark.parametrize("detach_trunk", [False, True])
def test_aux_bimodal_popart_resume(gated, detach_trunk):
    kwargs = critic_options("both") | dict(
        bimodal_detach_trunk=detach_trunk, aux_coef=0.3, epochs=2, batch_size=5, persist_adam=True,
        adam_state=_adam_state(gated, warm=True), learning_rate=1e-4,
    )
    token = core._rollout_popart_state.set(kwargs["popart_state"])
    try:
        episodes = _mixed(gated)
    finally:
        core._rollout_popart_state.reset(token)
    baseline, ref_report, ref_state = core.update(gated, episodes, **kwargs)
    actual, report, state = ppo.update(gated, episodes, device="torch-cpu", option_batch=7, **kwargs)
    _compare_arrays(actual.params, baseline.params, 1e-12)
    _compare_arrays(state, ref_state, 1e-12)
    assert_metrics(report["after"], ref_report["after"], atol=1e-12, rtol=0)


def test_oom_retries_entire_gated_minibatch(gated, monkeypatch):
    steps = core._prepare(gated, _mixed(gated), 1.0, 0.95)[0]
    initial = _adam_state(gated, warm=True)
    baseline, _, ref_state = adam(gated, steps, 128, initial=initial)
    budget = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 256)
    cleared = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    original = ppo._gradient_attempt
    attempts = []

    def fail_once(torch, params, steps, tensor, settings, depth, option_batch, *args):
        attempts.append(option_batch)
        assert all(param.grad is None for param in params.values())
        if len(attempts) == 1:
            (params[OBS].sum() + params[CRITIC].sum()).backward()
            raise torch.OutOfMemoryError("after accumulating gate gradients")
        return original(torch, params, steps, tensor, settings, depth, option_batch, *args)

    monkeypatch.setattr(ppo, "_gradient_attempt", fail_once)
    trained, _, state = adam(gated, steps, 256, initial=initial, budget=budget)
    assert attempts == [256, 128] and cleared == [True]
    for name in trained:
        torch.testing.assert_close(trained[name], baseline[name], atol=0, rtol=0)
    _compare_arrays(state, ref_state, 0)
    assert state["adam_iteration"] == initial["adam_iteration"] + 1
    assert state["adam_obs_times"][4] == initial["adam_obs_times"][4] + 1


def test_training_budget(gated):
    rows, width = 300_000, 128
    args = dict(trunk_rows=0, padded_option_rows=0, card_rows=0, card_tokens=0, token=0,
                visible_item_rows=rows, hidden=0, item_width=width, depth=1)
    for enabled, term in ((False, 6 * width), (True, 7 * width + 8)):
        activations = 4 * rows * term
        assert cuda.CudaMemoryBudget.estimate_row_working_set(**args, item_gate=enabled) == (
            activations + max(64 * cuda.MIB, int(0.15 * activations)))

    class Budget:
        default_options = 8

        def admit_estimated_options(self, requested, largest, estimate, extra_bytes):
            assert estimate(requested) > 64 * cuda.MIB
            return requested

        def estimate_row_working_set(self, **kwargs):
            assert kwargs["item_gate"] is True
            assert kwargs["item_width"] == 36
            return cuda.CudaMemoryBudget.estimate_row_working_set(**kwargs)

    steps = core._prepare(gated, [episode(gated, [(EVENT, 3)], items=4)], 1.0, 0.95)[0]
    params = {name: torch.from_numpy(weight.copy()) for name, weight in gated.params.items()}
    assert ppo._option_budget(Budget(), params, steps, gated.depth, None, 0) == 3


class GatedLifetime(ProjectionLifetime):
    """Track unique row storage across the three BF16 GEMMs and slab copies."""

    def __init__(self, cache, item_count):
        super().__init__(cache, item_count)
        self.inplace = []
        self.mm_widths = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        ops = torch.ops.aten
        if func in (ops.index_select.default, ops.index_copy_.default):
            assert self.live("gate") == 0
        gemms = (ops.mm.default, ops.matmul.default)
        if func in (*gemms, ops._to_copy.default, ops.to.dtype):
            # _gemm casts pre-tanh results back to the inference state dtype.
            self.measure()
            result = func(*args, **(kwargs or {}))
            if func in gemms:
                self.mm_widths.append(result.shape[1])
                return self.track(result, "conversion")
            if result.data_ptr() == args[0].data_ptr():
                return result
            if result.dtype == torch.bfloat16:
                return self.track(result, "conversion")
            return self.track(result, "gate" if result.shape[1] == 1 else "projection")
        if func in (ops.tanh_.default, ops.add_.Tensor, ops.mul_.Tensor):
            self.inplace.append(func)
        # Slices and in-place results alias buffers already tracked above.
        return super().__torch_dispatch__(func, types, args, kwargs)


def test_rollout_w4_all_miss_lifetime_and_budget(asymmetric, monkeypatch):
    # Production layouts are wider. Shrink both item branches to two
    # channels to test the lowest per-row headroom without a CUDA allocator.
    model = deep.add_item_gate(asymmetric)
    p = model.params
    small = replace(model, params=p | {
        **{name: p[name][:, :2] for name in ("obs_item_w", "obs_global_w", "obs_query",
                                            "critic_item_w", "critic_global_w", "critic_card_w", "critic_phase_b")},
        "obs_up": p["obs_up"][:2], "value_w": p["value_w"][:2],
    })
    engine = ri.BatchedTorchEngine(small, config(dtype="bfloat16"))
    n = 257
    rows = np.random.default_rng(14).normal(0, 0.2, (n, 24))
    engine.item_cache = slab = make_cache(monkeypatch, engine, n)
    req = delta_request(slab, 1, np.arange(n)[::-1], rows=rows, dtype_code=1)
    tracker = GatedLifetime(slab, n)
    to_f, to_i64 = engine._to_f, engine._to_i64
    try:
        assert engine.has_item_gate and engine._item_width == 4
        assert engine.compute_dtype == torch.bfloat16 and engine.state_dtype == torch.float32
        with monkeypatch.context() as patch, torch.inference_mode(), tracker:
            patch.setattr(engine, "_to_f", lambda array: tracker.track(to_f(array), "input"))
            patch.setattr(engine, "_to_i64", lambda array: tracker.track(to_i64(array), "index"))
            projected = slab.project_batch(engine, engine._gemm, [req])
        ops = torch.ops.aten
        assert tracker.mm_widths == [4, 1, 1]
        assert tracker.inplace == [ops.tanh_.default, *([ops.tanh_.default, ops.add_.Tensor, ops.mul_.Tensor] * 2)]
        assert tracker.copies == ["slab"]
        assert 170 * n <= tracker.peak <= 176 * n
        assert_consistent(slab)
        torch.testing.assert_close(projected, slab.project_batch(engine, engine._gemm, [req]), atol=0, rtol=0)

        class Budget:
            def admit_estimated_options(self, rows, largest, estimate, extra_bytes):
                assert extra_bytes == 176 * n
                return rows

        monkeypatch.setattr(engine, "_budget", Budget())
        monkeypatch.setattr(engine, "_cuda_limits", lambda: torch.inference_mode())
        assert len(engine.infer_batch([req])[0]) == 1
    finally:
        engine.close()
