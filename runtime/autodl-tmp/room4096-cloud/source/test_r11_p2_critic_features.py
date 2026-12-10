"""CPU acceptance tests for the R11.2 split-critic candidate-feature summary."""

from contextlib import nullcontext
from dataclasses import replace
from itertools import permutations, product
import json
import math
from pathlib import Path
from types import SimpleNamespace
import weakref
import zipfile

import numpy as np
import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

import finetune_jc_ppo256 as finetune
import train_jc_room_auto as auto
from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as ri
from practice_room.advisor.jc_popart import PopArtState
from test_phase_a_ppo_opt import adam, episode, model, options, tensor_factory, torch_threads
from test_r3_phase_c_critic_popart import _adam_state
from test_r4_phase_a_delta_ipc import config
from test_r5_phase_c1_aux_parity import _compare_arrays, _mixed, _numpy_gradients, _torch_gradients, SETTINGS
from test_r6_phase_0_semantics_sync import assert_metrics, critic_options
from test_r7_p4_resident_rl_state import ROUND, STEPS, room
from test_r9_p4_turn_context import _numpy_predictions, _ReportedLength, _shape_only_archive, _warm_parent
from test_r9_p5_turn_context_migration import load_migrated, migration_room, system
from test_r10_p2_item_gate import asymmetric, _outputs_close
from test_r10_p3_critic_card_max import _assert_ragged_mask, _numpy_features, _post_metrics, _training_features
from test_r10_p4_migration_registry import enable_file_backed_training, ENTRIES, forbidden, invoke, snapshot


MEAN, MAX = FEATURES = ("critic_feature_mean_w", "critic_feature_max_w")
MOMENTS = {f"adam_{moment}_{name}" for name in FEATURES for moment in ("first", "second")}
TARGETS = ("turn_context", "item_gate", "critic_card_max", "critic_features")
ADAPTERS = (deep.add_turn_context, deep.add_item_gate, deep.add_critic_card_max, deep.add_critic_features)
TOL = 1e-12


@pytest.fixture
def full_policy(model):
    policy = _warm_parent(model)
    for migrate in ADAPTERS:
        policy = migrate(policy)
    rng = np.random.default_rng(103)
    return policy.with_params(policy.params | {
        name: rng.normal(0, 0.025, policy.params[name].shape)
        for name in (*FEATURES, "critic_card_max_w", "ctx_up", "obs_item_gate_w", "critic_item_gate_w")
    })


@pytest.fixture
def cpu_compiler():
    if not hasattr(torch, "compile"):
        yield None
        return
    runner = ppo._BucketedCompiledRunner(
        torch, torch.device("cpu"), cuda.CompileConfig(True, "default", "eager", (16, 64), 2), None)
    try:
        yield runner
    finally:
        runner.close()


def _cases(policy):
    requests, steps, rows = [], [], []
    for index, (kind, columns) in enumerate((
        ("turn", [(-4, -1), (-2, -3)]),
        ("turn", [(-1, -4), (-2, -3), (-3, -2), (-4, -1), (-5, -5)]),
        ("turn", [(-0.5, -0.25)]),
        ("event", [(-3, -1), (-2, -2), (-1, -4), (-0.5, -3)]),
        ("event", [(-4, -3), (-3, -4), (2, -2), (-1, 1)]),
    )):
        phase = core.KINDS.index(kind)
        width = len(columns)
        values = np.full((width, deep.v3.FEATURE_DIM), -0.75)
        values[:, :2] = columns
        choices = options(phase, width, np.random.default_rng(index + 40), item_count=3)
        for choice, features in zip(choices, values, strict=True):
            choice["features"] = np.sinh(features).tolist()
        pack, indices = policy._pack_room(choices, kind)
        raw = ri._encode_infer_request(index + 1, index + 1, phase, pack, indices, version=ri.PROTOCOL_VERSION_V2)
        requests.append(ri._decode_infer_request(raw, 0))
        steps.append(core._Step(phase, pack, np.zeros(width), 0, np.full(width, -np.log(width)), None,
                                0.1, 0.4, 1.25, indices, aux_target=np.arange(8) / 10, failed=bool(index % 2)))
        rows.append(values)
    return requests, steps, rows


def _rollout(policy, requests, *, deterministic=False, blend_alpha=0.0):
    cfg = config(deterministic=deterministic, blend_alpha=blend_alpha)
    engine = ri.BatchedTorchEngine(policy, cfg)
    try:
        if deterministic:
            return [engine.infer_batch([request])[0][0] for request in requests]
        return engine.infer_batch(requests)[0]
    finally:
        engine.close()


@pytest.mark.parametrize("turn", [False, True])
def test_zero_init_bit_exact_and_adam_preserved(model, turn, cpu_compiler):
    parent = deep.add_critic_card_max(deep.add_item_gate(_warm_parent(model)))
    if turn:
        parent = deep.add_turn_context(parent)
    warm = _adam_state(parent, warm=True)
    policy, state = deep.add_critic_features(parent, warm)
    assert policy._layout() == parent._layout() | {"critic_features": True}
    assert policy.params.keys() == parent.params.keys() | set(FEATURES)
    assert state.keys() == warm.keys() | MOMENTS
    assert all(policy.params[name] is array for name, array in parent.params.items())
    assert all(state[name] is array for name, array in warm.items())
    shape = (284, parent.params["critic_global_w"].shape[1])
    for name in FEATURES:
        assert policy.params[name].dtype == np.float64 and policy.params[name].shape == shape
        np.testing.assert_array_equal(policy.params[name], 0)
    for name in MOMENTS:
        assert state[name].dtype == np.float32 and state[name].shape == shape
        np.testing.assert_array_equal(state[name], 0)
    assert deep.parameter_sha(policy) != deep.parameter_sha(parent)

    requests, steps, _ = _cases(policy)
    _outputs_close(_numpy_predictions(policy, requests), _numpy_predictions(parent, requests), 0)
    for actual, expected in zip(_training_features(policy, steps)[0], _training_features(parent, steps)[0], strict=True):
        assert all(x.tobytes() == y.tobytes() for x, y in zip(actual, expected, strict=True))
    for deterministic in (False, True):
        kwargs = dict(deterministic=deterministic, blend_alpha=0.4)
        _outputs_close(_rollout(policy, requests, **kwargs), _rollout(parent, requests, **kwargs), 0)
    cfg = config(blend_alpha=0.4)
    _outputs_close(ri._CpuReferenceEngine(policy, cfg).infer_batch(requests)[0],
                   ri._CpuReferenceEngine(parent, cfg).infer_batch(requests)[0], 0)

    if cpu_compiler is not None:
        actual, masks = _training_features(policy, steps, cpu_compiler)
        _assert_ragged_mask(steps, masks)
        compiled_parent = _training_features(parent, steps, cpu_compiler)[0]
        for got, want in zip(actual, compiled_parent, strict=True):
            assert all(x.tobytes() == y.tobytes() for x, y in zip(got, want, strict=True))
        assert cpu_compiler.variants["critic_mlp"] and cpu_compiler.fallback_reason is None


def test_composition_and_duplicate_keep_trained_weights_and_moments(asymmetric):
    parent = _warm_parent(asymmetric)
    initial = _adam_state(parent, warm=True)
    expected = None
    for order in permutations(ADAPTERS):
        policy, state = parent, initial
        for migrate in order:
            policy, state = migrate(policy, state)
            if migrate is deep.add_critic_features:
                policy = policy.with_params(policy.params | {
                    name: np.full_like(policy.params[name], (i + 1) / -128) for i, name in enumerate(FEATURES)
                })
                for name in MOMENTS:
                    state[name].fill(0.125)
                learned = {name: policy.params[name] for name in FEATURES} | {name: state[name] for name in MOMENTS}
        assert all(getattr(policy, name) for name in (*TARGETS, "has_aux", "has_bimodal_critic"))
        assert all((policy.params | state)[name] is array for name, array in learned.items())
        before = {name: value.copy() for name, value in state.items()}
        sha = deep.parameter_sha(policy)
        with pytest.raises(ValueError, match="already has critic features"):
            deep.add_critic_features(policy, state)
        assert deep.parameter_sha(policy) == sha
        _compare_arrays(state, before, 0)
        if expected is None:
            expected = sha, state
        assert sha == expected[0]
        _compare_arrays(state, expected[1], 0)


def test_per_occurrence_summaries_negative_ragged_and_pooled_replay(asymmetric):
    policy = deep.add_critic_features(asymmetric)
    params = dict(policy.params)
    for name in ("critic_global_w", "critic_item_w", "critic_card_w", "critic_phase_b", "value_w", "value_bias",
                 *FEATURES):
        params[name] = np.zeros_like(params[name])
    params["value_w"][0] = 1.0
    params[MEAN][:2, 0] = (0.125, -0.0625)
    params[MAX][:2, 0] = (0.25, 0.125)
    policy = policy.with_params(params)
    requests, steps, rows = _cases(policy)
    assert steps[1].card_indices is not None and len(steps[1].pack[1]) < len(rows[1])
    for step, features in zip(steps, rows, strict=True):
        np.testing.assert_allclose(step.pack[0], features, atol=TOL, rtol=0)
    expected = np.tanh([features.mean(axis=0) @ params[MEAN][:, 0] + features.max(axis=0) @ params[MAX][:, 0]
                        for features in rows])
    assert expected[0] < -0.5  # Zero-padding the shorter all-negative decision breaks this.
    for fixed in (True, False):
        predictions, masks = _training_features(policy, steps, fixed=fixed)
        _assert_ragged_mask(steps, masks)
        np.testing.assert_allclose([hidden[0] for _, hidden in predictions], expected, atol=TOL, rtol=0)

    numpy = _numpy_features(policy, steps)
    np.testing.assert_allclose([hidden[0] for _, hidden in numpy], expected, atol=TOL, rtol=0)
    outputs = [(logits, value) for (logits, _), value in zip(numpy, expected, strict=True)]
    _outputs_close(ri._CpuReferenceEngine(policy, config()).infer_batch(requests)[0], outputs)
    for deterministic in (False, True):
        _outputs_close(_rollout(policy, requests, deterministic=deterministic), outputs)
    samples = [(request, i, *output) for i, (request, output) in enumerate(zip(requests, outputs, strict=True))]
    errors, _, _ = ri._compare_shadow(ri._CpuReferenceEngine(policy, config()), samples)
    assert max(max(row[-2:]) for row in errors) <= TOL

    settings = SETTINGS | {"popart_state": PopArtState()}
    for fixed in (True, False):
        for step, value in zip(steps, expected, strict=True):
            assert _post_metrics(policy, [step], settings, fixed=fixed)["raw_value_mae"] == pytest.approx(
                abs(step.target - value), abs=TOL, rel=0)
        assert _post_metrics(policy, steps, settings, fixed=fixed)["raw_value_mae"] == pytest.approx(
            np.abs(expected - 1.25).mean(), abs=TOL, rel=0)
    replay = []
    item_table = np.concatenate([step.pack[7] for step in steps])
    start = 0
    for step, (residual, value) in zip(steps, outputs, strict=True):
        logits, logs = core._distribution(residual, step.prior)
        end = start + len(step.pack[7])
        pack = (*step.pack[:7], np.arange(start, end), step.pack[8])
        replay.append(replace(step, pack=pack, item_table=item_table,
                              old_value=value, old_log_probs=logs, network_logits=logits))
        start = end
    assert len(core._room_replay_items(policy.params, replay)) == len(replay)
    assert_metrics(core._batch(policy, replay, replay=True, **settings)[0],
                   core._batch(policy, replay, **settings)[0], atol=TOL, rtol=0)


def test_full_nonzero_value_aux_bimodal_and_gradients(full_policy, cpu_compiler):
    policy = full_policy
    requests, steps, _ = _cases(policy)
    expected = _numpy_features(policy, steps)
    trials = [(False, None), (True, None)]
    if cpu_compiler is not None:
        trials.append((True, cpu_compiler))
    for fixed, compiler in trials:
        predictions, masks = _training_features(policy, steps, compiler, fixed=fixed)
        _assert_ragged_mask(steps, masks)
        for (logits, hidden), (ref_logits, ref_hidden) in zip(predictions, expected, strict=True):
            np.testing.assert_allclose(logits, ref_logits, atol=TOL, rtol=0)
            np.testing.assert_allclose(hidden, ref_hidden, atol=TOL, rtol=0)

    for deterministic in (False, True):
        _outputs_close(_rollout(policy, requests, deterministic=deterministic, blend_alpha=0.4),
                       _numpy_predictions(policy, requests))
    settings = SETTINGS | dict(bimodal=core._BimodalConfig(0.25, 0.5, 0.0, False),
                               popart_state=PopArtState(), value_loss_type="mse", huber_delta=1.0)
    metrics = core._batch(policy, steps, **settings)[0]
    for fixed in (False, True):
        assert_metrics(_post_metrics(policy, steps, settings, fixed=fixed),
                       {name: metrics[name] for name in ("bimodal_critic", "raw_value_mae")}, atol=TOL, rtol=0)
    for detach in (False, True):
        settings = SETTINGS | dict(value_coef=0.0, aux_coef=0.0, value_loss_type="mse", huber_delta=1.0)
        for case, expects_grad in (
            (settings | {"bimodal": core._BimodalConfig(0.25, 0.5, 0.0, detach)}, not detach),
            (settings | {"aux_coef": 0.3}, True),
            (settings | {"value_coef": 0.5}, True),
        ):
            analytical, report = _numpy_gradients(policy, steps, case)
            for fixed in (False, True):
                actual, loss = _torch_gradients(policy, steps, case, fixed=fixed)
                _compare_arrays(actual, analytical, TOL)
                assert loss == pytest.approx(report["loss"], abs=TOL, rel=0)
            for name in FEATURES:
                assert bool(np.linalg.norm(analytical[name])) == expects_grad

    step = steps[1]
    _, cache = policy._forward_room(policy.params, step.phase, step.pack, card_indices=step.card_indices)
    grad = {name: np.zeros_like(weight) for name, weight in policy.params.items()}
    policy.critic_backward(policy.params, step.phase, cache, np.ones(1), grad)
    h = 0.0003
    for name in FEATURES:
        index = np.abs(grad[name]).argmax()
        assert abs(grad[name].flat[index]) > 1e-8
        values = []
        for factor in (-2, -1, 1, 2):
            weight = policy.params[name].copy()
            weight.flat[index] += factor * h
            params = policy.params | {name: weight}
            _, cache = policy._forward_room(params, step.phase, step.pack, card_indices=step.card_indices)
            values.append(policy.critic_values(params, cache)[0])
        numerical = (8 * (values[2] - values[1]) - (values[3] - values[0])) / (12 * h)
        assert numerical == pytest.approx(grad[name].flat[index], abs=TOL, rel=0)


def test_legacy_golden_sha(asymmetric, tmp_path):
    parent = deep.add_item_gate(deep.add_turn_context(asymmetric))
    parent = parent.with_params({name: np.full(weight.shape, (i + 1) / 1024)
                                 for i, (name, weight) in enumerate(parent.params.items())})
    path = tmp_path / "legacy.npz"
    deep.save_model(parent, path)
    with np.load(path) as archive:
        assert "critic_features" not in json.loads(archive["metadata"].tobytes())
    golden = "099d606ea44ad54a44e8de859f89b27c86c58d613472a0b2d87a5914b363a04c"
    assert deep.parameter_sha(parent) == deep.checkpoint_parameter_sha(path) == golden
    assert deep.parameter_sha(deep.add_critic_features(parent)) != golden


@pytest.mark.parametrize("flags", list(product((False, True), repeat=6)))
def test_checkpoint_codec_matrix(asymmetric, tmp_path, flags):
    policy, state = asymmetric, _adam_state(asymmetric, warm=True)
    for enabled, migrate in zip(flags, (*ADAPTERS, deep.add_aux_heads, deep.add_bimodal_critic_heads), strict=True):
        if enabled:
            policy, state = migrate(policy, state)
    if policy.critic_features:
        policy = policy.with_params(policy.params | {name: np.full_like(policy.params[name], -0.25) for name in FEATURES})
        for name in MOMENTS:
            state[name].fill(0.125)
    sha = deep.parameter_sha(policy)
    for optimizer in (None, state):
        path = tmp_path / f"policy-adam-{optimizer is not None}.npz"
        deep.save_model(policy, path, adam_state=optimizer)
        with np.load(path) as archive:
            meta = json.loads(archive["metadata"].tobytes())
        assert ("critic_features" in meta) == flags[3]
        assert meta.get("critic_features", False) is flags[3]
        assert deep.checkpoint_parameter_sha(path) == sha
        restored, loaded = deep.load_model(path, with_adam=True)
        assert finetune.checked_model(restored, policy.architecture) is restored
        assert restored._layout() == policy._layout()
        _compare_arrays(restored.params, policy.params, 0)
        assert deep.parameter_sha(deep.load_model(path)) == sha
        if optimizer is None:
            assert loaded is None
        else:
            _compare_arrays(loaded, state, 0)


def test_codec_rejects_invalid_flags_members_and_moments(asymmetric, tmp_path):
    initial = _adam_state(asymmetric)
    policy, state = deep.add_critic_features(asymmetric, initial)
    path = tmp_path / "new.npz"
    deep.save_model(policy, path, adam_state=state)
    with np.load(path) as archive:
        members = dict(archive)
    meta = json.loads(members["metadata"].tobytes())
    cases = []
    for invalid in (False, 1, "true", None):
        wrong = json.dumps(meta | {"critic_features": invalid})
        cases.append(members | {"metadata": np.frombuffer(wrong.encode(), dtype=np.uint8)})
    legacy = dict(meta)
    legacy.pop("critic_features")
    cases.append(members | {"metadata": np.frombuffer(json.dumps(legacy).encode(), dtype=np.uint8)})
    for name in (*FEATURES, *sorted(MOMENTS)):
        cases.append({key: value for key, value in members.items() if key != name})
        cases.append(members | {name: members[name].ravel()})
    cases.append(members | {"critic_feature_extra_w": members[MAX]})
    malformed = tmp_path / "bad.npz"
    for case in cases:
        np.savez(malformed, **case)
        for read in (deep.load_model, deep.checkpoint_parameter_sha):
            with pytest.raises(ValueError):
                read(malformed)
        with pytest.raises(ValueError):
            deep.load_model(malformed, with_adam=True)
    bad_moment = "adam_first_" + MEAN
    with pytest.raises(ValueError, match=bad_moment):
        deep.save_model(policy, tmp_path / "bad-save.npz", adam_state=state | {bad_moment: state[bad_moment].ravel()})
    with pytest.raises(ValueError, match="Adam keys"):
        deep.add_critic_features(asymmetric, initial | {bad_moment: state[bad_moment]})
    with pytest.raises(ValueError, match="parameter layout"):
        finetune.checked_model(replace(policy, critic_features=False), policy.architecture)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep._shapes(asymmetric.architecture, **(asymmetric._layout() | {"critic_features": 1}))
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32)
    shared = deep._model({name: np.zeros(shape) for name, shape in deep._shapes(**layout).items()}, **layout)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep.add_critic_features(shared)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep._shapes(deep.VISIBLE_ARCHITECTURE, split_policy=True, critic_features=True)


@pytest.mark.parametrize("turn,cap_mib", [(False, 5200), (True, 5920)])
def test_full_room8192_cap_preflight(monkeypatch, turn, cap_mib):
    arch = deep.ROOM8192_ARCHITECTURE
    dims = (2048, 2048, True, 2048, 2048, 2)
    flags = dict(turn_context=turn, item_gate=True, critic_card_max=True, has_bimodal_critic=True)
    parent = deep._shapes(arch, *dims, has_aux=True, **flags)
    flags["critic_features"] = True
    shapes = deep._shapes(arch, *dims, has_aux=True, **flags)
    moments = deep._room_adam_layout(*dims, has_aux=True, **flags)
    cap = deep._max_checkpoint_bytes(arch, turn_context=turn, shapes=shapes)
    assert cap == cap_mib * cuda.MIB
    assert shapes[MEAN] == shapes[MAX] == (284, 2048)
    assert sum(map(math.prod, shapes.values())) - sum(map(math.prod, parent.values())) == 1_163_264
    weights_bytes = sum(math.prod(shape) * 8 for shape in shapes.values())
    moment_bytes = sum(math.prod(shape) * np.dtype(dtype).itemsize for shape, dtype in moments.values())
    assert weights_bytes + moment_bytes + (len(shapes) + len(moments) + 1) * 4096 < cap
    assert (cuda.TARGET_GPU_BYTES, cuda.ADMISSION_LIMIT_BYTES, cuda.ABSOLUTE_LIMIT_BYTES) == (
        20_000_000_000, 22_000_000_000, 24_000_000_000)

    directory, header = deep._npz_central_directory, deep._npy_header

    class ReachedWeights(Exception):
        pass

    def inspect_header(member, info, *args, **kwargs):
        if info.filename != "metadata.npy":
            raise ReachedWeights
        return header(member, info, *args, **kwargs)

    monkeypatch.setattr(deep, "_npz_central_directory",
                        lambda source, size, counts: directory(source, len(source.getbuffer()), counts))
    monkeypatch.setattr(deep, "_npy_header", inspect_header)
    for members in (shapes, shapes | moments):
        payload = _shape_only_archive(members, deep._metadata_bytes(arch, *dims, **flags))
        with pytest.raises(ReachedWeights):
            deep._inspect_stream(_ReportedLength(payload, cap), build=False, with_adam=False)
        with pytest.raises(ValueError, match="architecture limit|bounded request size"):
            deep._inspect_stream(_ReportedLength(payload, cap + 1), build=False, with_adam=False)


@pytest.mark.parametrize("foreach", ["0", "1"])
def test_global_adam_clock_at_5000(asymmetric, monkeypatch, foreach):
    monkeypatch.setenv("UMA_PPO_FOREACH_ADAM", foreach)
    initial = _adam_state(asymmetric, warm=True)
    initial["adam_iteration"][...] = 5000
    policy, state = deep.add_critic_features(asymmetric, initial)
    episodes = [episode(policy, [(core.KINDS.index("event"), 4)], items=4)]
    steps = core._prepare(policy, episodes, 1.0, 0.95)[0]
    gradients = _numpy_gradients(policy, steps, SETTINGS)[0]
    rate = 2e-4
    kwargs = dict(epochs=1, batch_size=1, persist_adam=True, replay_after=False, learning_rate=rate,
                  adam_state=state, normalize_advantages=False)
    for update, device in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        trained, _, resumed = update(policy, episodes, **kwargs, **device)
        for name in FEATURES:
            grad = gradients[name]
            assert np.abs(grad).max() > 1e-6
            first, second = 0.1 * grad, 0.001 * grad**2
            first_corrected = first / (1 - 0.9**5001)
            std = np.sqrt(second / (1 - 0.999**5001))
            expected = -rate * first_corrected / (std + 1e-8)
            without_epsilon = np.divide(-rate * first_corrected, std, out=np.zeros_like(first), where=std != 0)
            assert np.max(np.abs(without_epsilon - expected)) > TOL
            np.testing.assert_allclose(trained.params[name], expected, atol=TOL, rtol=0)
            for moment, value in (("first", first), ("second", second)):
                np.testing.assert_allclose(resumed[f"adam_{moment}_{name}"], value.astype(np.float32), atol=TOL, rtol=0)
        assert resumed["adam_iteration"] == 5001 and resumed.keys() == state.keys()


@pytest.mark.parametrize("detach", [False, True])
def test_popart_with_aux_and_bimodal(full_policy, detach):
    kwargs = critic_options("both") | dict(
        bimodal_detach_trunk=detach, aux_coef=0.3, epochs=2, batch_size=5, persist_adam=True,
        adam_state=_adam_state(full_policy, warm=True), learning_rate=1e-4)
    token = core._rollout_popart_state.set(kwargs["popart_state"])
    try:
        episodes = _mixed(full_policy)
    finally:
        core._rollout_popart_state.reset(token)
    expected, ref_report, ref_state = core.update(full_policy, episodes, **kwargs)
    actual, report, state = ppo.update(full_policy, episodes, device="torch-cpu", option_batch=7, **kwargs)
    _compare_arrays(actual.params, expected.params, TOL)
    _compare_arrays(state, ref_state, TOL)
    assert_metrics(report["after"], ref_report["after"], atol=TOL, rtol=0)


def test_oom_retry_drops_partial_feature_gradients(full_policy, monkeypatch):
    steps = core._prepare(full_policy, _mixed(full_policy), 1.0, 0.95)[0]
    initial = _adam_state(full_policy, warm=True)
    expected, _, expected_state = adam(full_policy, steps, 128, initial=initial)
    budget = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 256)
    cleared, attempts = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cleared.append(True))
    original = ppo._gradient_attempt

    def fail_once(torch, params, steps, tensor, settings, depth, option_batch, *args):
        attempts.append(option_batch)
        assert all(param.grad is None for param in params.values())
        if len(attempts) == 1:
            (params[MEAN].sum() + params[MAX].sum()).backward()
            raise torch.OutOfMemoryError("after accumulating candidate-feature gradients")
        return original(torch, params, steps, tensor, settings, depth, option_batch, *args)

    monkeypatch.setattr(ppo, "_gradient_attempt", fail_once)
    actual, _, state = adam(full_policy, steps, 256, initial=initial, budget=budget)
    assert attempts == [256, 128] and cleared == [True]
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    _compare_arrays(state, expected_state, 0)
    assert state["adam_iteration"] == initial["adam_iteration"] + 1


@pytest.mark.parametrize("scale,state,compute", [(1, 4, 2), (100_000, 4, 4), (100_000, 8, 8)])
def test_training_estimator_exact_feature_terms_before_margin(scale, state, compute):
    padded, decisions, width, features = 11 * scale, 3 * scale, 2048, 284
    args = dict(trunk_rows=2 * scale, padded_option_rows=padded, card_rows=5 * scale,
                card_tokens=6, visible_item_rows=3 * scale, hidden=256, token=64,
                item_width=128, depth=3, dtype_bytes=state, decision_rows=decisions, critic_width=width,
                feature_width=features, compute_bytes=compute)
    base = state * scale * ((4 + 8 * 3) * 2 * 256 + 12 * 11 * 256 + 12 * 5 * 6 * 64 + 6 * 128 * 3)
    activation = state * (features * (4 * padded + 6 * decisions) + 6 * decisions * width) + 2 * padded
    workspace = (2 * state + compute) * 2 * features * width
    estimate = cuda.CudaMemoryBudget.estimate_row_working_set
    assert estimate(**args) == base + max(64 * cuda.MIB, int(0.15 * base))
    total = base + activation + workspace
    assert estimate(**args, critic_features=True) == total + max(64 * cuda.MIB, int(0.15 * total))


@pytest.mark.parametrize("dtype,amp,state,compute", [(torch.float64, False, 8, 8), (torch.float32, True, 4, 2)])
def test_option_budget_derives_feature_shape_precision_and_decisions(full_policy, dtype, amp, state, compute):
    _, steps, _ = _cases(full_policy)
    steps = steps[:3]
    params = {name: tensor_factory(dtype)(weight) for name, weight in full_policy.params.items()}

    class Budget:
        default_options = 64

        def admit_estimated_options(self, requested, largest, estimate, extra_bytes):
            assert estimate(self.default_options) > 64 * cuda.MIB
            return requested

        @staticmethod
        def estimate_row_working_set(**kwargs):
            assert kwargs["critic_features"] is True
            assert (kwargs["dtype_bytes"], kwargs["compute_bytes"]) == (state, compute)
            assert (kwargs["decision_rows"], kwargs["padded_option_rows"]) == (3, 11)
            assert (kwargs["feature_width"], kwargs["critic_width"]) == full_policy.params[MEAN].shape
            return cuda.CudaMemoryBudget.estimate_row_working_set(**kwargs)

    assert ppo._option_budget(Budget(), params, steps, full_policy.depth, None, 0, True, amp_active=amp) == 8


def test_ragged_training_releases_padding_and_masked_rows_before_gemms(full_policy, monkeypatch):
    _, steps, _ = _cases(full_policy)
    steps = steps[:2]
    tensor = tensor_factory(torch.float64)
    params = {name: tensor(weight).requires_grad_() for name, weight in full_policy.params.items()}
    padding, temporaries, summaries = [], [], []
    project = []
    original_pad = ppo._padded_candidates

    def pad(torch, rows, widths, width):
        result = original_pad(torch, rows, widths, width)
        if rows.shape[-1] == 284:
            assert result.untyped_storage()._cdata != rows.untyped_storage()._cdata
            padding.append(StorageWeakRef(result.untyped_storage()))
        return result

    class Masks(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.where.self, torch.ops.aten.masked_fill.Scalar) and result.shape == (2, 5, 284):
                temporaries.append(StorageWeakRef(result.untyped_storage()))
            return result

    def gemm(left, right):
        for name in FEATURES:
            if right is params[name]:
                assert left.shape == (2, 284)
                assert len(padding) == 1 and len(temporaries) == 2
                assert all(ref.expired() for ref in (*padding, *temporaries))
                project.append(name)
                summaries.append(StorageWeakRef(left.untyped_storage()))
        return left @ right

    monkeypatch.setattr(ppo, "_padded_candidates", pad)
    chunk, losses = next(iter(ppo._microbatches(steps, 64, True, 0.35, False)))
    with Masks():
        _, _, _, _, _, _, _, value_state, _ = next(ppo._chunk_predictions(
            torch, params, chunk, losses, tensor, full_policy.depth, None, None, gemm, ppo._residual_trunk))
    assert project == list(FEATURES) and all(not ref.expired() for ref in summaries)
    value_state.sum().backward()
    assert all(ref.expired() for ref in summaries)


@pytest.mark.parametrize("dtype,state,compute", [("float64", 8, 8), ("bfloat16", 4, 2)])
@pytest.mark.parametrize("deterministic", [False, True])
def test_rollout_admission_and_sequential_feature_lifetimes(asymmetric, monkeypatch, dtype, state, compute, deterministic):
    policy = deep.add_critic_features(asymmetric)
    requests = _cases(policy)[0][:1 if deterministic else 2]
    count = len(requests)
    engine = ri.BatchedTorchEngine(policy, config(dtype=dtype, deterministic=deterministic))
    summaries, projections, scatter, admitted = {}, [], [], []
    original_mean, original_max = engine._decision_mean, engine._decision_max

    def mean(rows, indices, sizes, decisions):
        result = original_mean(rows, indices, sizes, decisions)
        if rows.shape[1] == 284:
            summaries[MEAN] = weakref.ref(result)
            assert not scatter
        return result

    class Scatter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.scatter_reduce_.two:
                target, _, index, rows, reduce = args
                assert reduce == "amax" and kwargs == {"include_self": False}
                assert target.element_size() == rows.element_size() == state
                assert index.shape == rows.shape and index.stride(1) == 0
                scatter.append(index.untyped_storage()._cdata)
            return func(*args, **(kwargs or {}))

    def maximum(rows, indices, decisions):
        assert summaries[MEAN]() is None
        with Scatter():
            result = original_max(rows, indices, decisions)
        assert scatter == ([] if deterministic else [indices.untyped_storage()._cdata])
        assert result.element_size() == state and result.dtype == rows.dtype
        summaries[MAX] = weakref.ref(result)
        return result

    original_gemm = ri.matmul if state == compute else engine._gemm

    def gemm(left, right):
        for name in FEATURES:
            if right is engine.params[name]:
                assert summaries[name]() is left and left.shape == (count, 284)
                assert tuple(summaries) == (*projections, name)
                projections.append(name)
        return original_gemm(left, right)

    def admit(requested, largest, estimate, extra_bytes):
        expected = cuda.CudaMemoryBudget.estimate_working_set(engine._width, requested, count, state, 16)
        delta = max(2 * count * 284 * state, count * 284 * (state + compute)
                    + count * engine.critic_dim * (2 * state + compute))
        assert estimate(requested) == expected + delta
        admitted.append(requested)
        return requested

    try:
        assert engine.has_critic_features
        engine._width = max(engine.hidden_size, policy.token_dim * deep.v3.MAX_CARDS)
        engine._budget = SimpleNamespace(admit_estimated_options=admit)
        monkeypatch.setattr(engine, "_cuda_limits", nullcontext)
        monkeypatch.setattr(engine, "_decision_mean", mean)
        monkeypatch.setattr(engine, "_decision_max", maximum)
        if state == compute:
            monkeypatch.setattr(ri, "matmul", gemm)
        else:
            monkeypatch.setattr(engine, "_gemm", gemm)
        assert len(engine.infer_batch(requests)[0]) == count
        assert admitted == [sum(request.n_opts for request in requests)]
        assert projections == list(FEATURES) and all(ref() is None for ref in summaries.values())
    finally:
        engine.close()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("target", TARGETS)
def test_registry_cli_success_and_exact_receipt(migration_room, system, monkeypatch, entry, target):
    assert tuple(auto.MIGRATIONS) == TARGETS
    assert auto.MIGRATIONS["critic_features"] == ("jc-critic-features-migration/v1", "add_critic_features/v1")
    room = migration_room
    assert invoke(entry, room, system, monkeypatch, target) == 0
    state, receipt = load_migrated(room)
    (auto.verify_committed_artifacts if entry == "standard" else system.verify)(state)
    common = {"schema", "round", "next_seed", "source_adam_iteration", "parent", "child",
              "parent_rl_state_sha256", "child_rl_state_sha256", "trainer_receipt"}
    schema, operation = auto.MIGRATIONS[target]
    assert receipt["schema"] == schema
    if target == "turn_context":
        assert receipt.keys() == common | {"seed", "migration"}
        assert receipt["migration"] == operation and receipt["seed"] == 0
    else:
        assert receipt.keys() == common | {"operation"}
        assert receipt["operation"] == operation
    child = Path(state["current"]["path"])
    assert auto.checkpoint_generation(child, room.base, ROUND) == "migration"
    assert auto._migration_generation(child, room.base, ROUND) == target
    restored, optimizer = deep.load_model(child, with_adam=True)
    assert {flag for flag in TARGETS if getattr(restored, flag)} == {target}
    assert optimizer["adam_iteration"].item() == room.adam["adam_iteration"].item()


def test_registry_exact_feature_generation_whitelist(tmp_path):
    name = "round-000001-migrate-critic-features-20261210T123456123456Z-0123456789ab"
    path = tmp_path / name / "checkpoint.npz"
    assert auto.checkpoint_generation(path, tmp_path, 1) == "migration"
    assert auto.checkpoint_generation(path, tmp_path, 2) is None
    assert auto.checkpoint_generation(path.with_name("other.npz"), tmp_path, 1) is None
    assert auto.checkpoint_generation(path, tmp_path / "other", 1) is None
    for broken in (name[:-1], name + "-extra", name.replace("-features-", "_features-"),
                   name.replace("6789ab", "6789AB"), name.replace("critic-features", "unknown")):
        assert auto.checkpoint_generation(tmp_path / broken / path.name, tmp_path, 1) is None


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("first,second", [*permutations(TARGETS, 2), ("critic_features", "critic_features")])
def test_registry_all_directed_reentries_and_duplicate_are_read_only(
        migration_room, system, monkeypatch, entry, first, second):
    room = migration_room
    assert invoke(entry, room, system, monkeypatch, first) == 0
    before = snapshot(room.root)
    monkeypatch.setattr(auto, "verify_continuation", forbidden)
    monkeypatch.setattr(auto, "verify_committed_artifacts", forbidden)
    monkeypatch.setattr(system.coordinator, "release_assets", forbidden)
    monkeypatch.setattr(deep, "load_model", forbidden)
    monkeypatch.setattr(deep, "checkpoint_parameter_sha", forbidden)
    original_open = zipfile.ZipFile.open

    def header_only(archive, member, *args, **kwargs):
        name = member.filename if isinstance(member, zipfile.ZipInfo) else member
        assert name in {"metadata.npy", "adam_iteration.npy"}
        return original_open(archive, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", header_only)
    message = "already has critic features" if first == second else "active migration"
    with pytest.raises(RuntimeError, match=message):
        invoke(entry, room, system, monkeypatch, second)
    assert snapshot(room.root) == before


@pytest.mark.parametrize("entry", ENTRIES)
def test_feature_cli_rejects_seed(migration_room, system, monkeypatch, entry):
    seed_flag = "--migration-seed" if entry == "standard" else "--seed"
    before = snapshot(migration_room.root)
    with pytest.raises(SystemExit) as error:
        invoke(entry, migration_room, system, monkeypatch, "critic_features", seed_flag, "42")
    assert error.value.code == 2
    assert snapshot(migration_room.root) == before


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("fault", ("checkpoint", "release", "continuation"))
def test_feature_migration_verifies_full_parent_before_writing(migration_room, system, monkeypatch, entry, fault):
    room = migration_room
    assert room.state.get("migration") is None
    if fault == "checkpoint":
        with room.parent.open("ab") as checkpoint:
            checkpoint.write(b"changed parent after publication")
        auto.inspect_room_npz(room.parent)
        message = "SHA-256"
    else:
        message = f"bad committed {fault}"

        def corrupt(*_):
            raise RuntimeError(message)

        if fault == "release":
            monkeypatch.setattr(auto, "release_assets", corrupt)
            monkeypatch.setattr(system.coordinator, "release_assets", corrupt)
        else:
            monkeypatch.setattr(auto, "verify_continuation", corrupt)
    before = snapshot(room.root)
    monkeypatch.setattr(deep, "load_model", forbidden)
    with pytest.raises(RuntimeError, match=message):
        invoke(entry, room, system, monkeypatch, "critic_features")
    assert snapshot(room.root) == before


@pytest.mark.parametrize("mode", ("resident", "nonresident"))
def test_next_round_atomically_consumes_feature_migration(migration_room, system, monkeypatch, mode):
    room = migration_room
    monkeypatch.setenv("UMA_PPO_POPART", "1")
    if mode == "nonresident":
        enable_file_backed_training(room, monkeypatch)
    assert invoke("standard", room, system, monkeypatch, "critic_features") == 0
    state, receipt = load_migrated(room)
    number = ROUND + 1
    commits, synced = [], []
    save, sync = auto.save_state, auto._sync_checkpoint_dir

    def observe_save(root, candidate):
        if candidate["rounds_completed"] == number:
            assert "migration" not in candidate and candidate["pending"] is None
            before = auto.read_json(room.state_path)
            if before["rounds_completed"] == ROUND:
                assert before["migration"] == state["migration"]
                assert Path(receipt["child"]["path"]).is_file()
                commits.append(candidate["current"])
        save(root, candidate)

    def observe_sync(path):
        if path == room.root and auto.read_json(room.state_path)["rounds_completed"] == number:
            assert commits
            synced.append(path)
        sync(path)

    monkeypatch.setattr(auto, "save_state", observe_save)
    monkeypatch.setattr(auto, "_sync_checkpoint_dir", observe_sync)
    if mode == "resident":
        auto.run_resident_rounds(room.root, state, 1, 60)
    else:
        auto.run_rounds(room.root, state, 1)
    published = auto.read_json(room.state_path)
    assert published["rounds_completed"] == number and "migration" not in published
    assert commits == [published["current"]] and synced == [room.root]
    info = auto.inspect_room_npz(published["current"]["path"])
    assert info["metadata"]["critic_features"] is True
    assert info["adam_iteration"] == state["source_adam_iteration"] + STEPS
