"""CPU acceptance tests for the R10.3 split-critic card-max residual."""

from dataclasses import replace
import hashlib
import inspect
from itertools import permutations, product
import json
import math
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import finetune_jc_ppo256 as finetune
from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as ri
from practice_room.advisor.jc_popart import PopArtState
from test_phase_a_ppo_opt import adam, episode, model, options, tensor_factory, torch_threads
from test_r3_phase_c_critic_popart import _adam_state
from test_r4_phase_a_delta_ipc import config
from test_r5_phase_c1_aux_parity import (
    _compare_arrays, _mixed, _numpy_gradients, _torch_gradients, SETTINGS,
)
from test_r6_phase_0_semantics_sync import assert_metrics, critic_options
from test_r9_p4_turn_context import (
    _numpy_predictions, _ReportedLength, _requests, _shape_only_archive,
    _training_predictions, _warm_parent,
)
from test_r10_p2_item_gate import asymmetric, _outputs_close


CARD_MAX = "critic_card_max_w"
FIRST, SECOND = (f"adam_{moment}_{CARD_MAX}" for moment in ("first", "second"))
TURN, EVENT = (core.KINDS.index(kind) for kind in ("turn", "event"))
TOL = 1e-12


@pytest.fixture
def full_policy(model):
    parent = deep.add_item_gate(deep.add_turn_context(_warm_parent(model), seed=37))
    policy = deep.add_critic_card_max(parent)
    rng = np.random.default_rng(56)
    return policy.with_params(policy.params | {
        name: rng.normal(0, 0.22, policy.params[name].shape)
        for name in (CARD_MAX, "ctx_up", "obs_item_gate_w", "critic_item_gate_w")
    })


def _rollout_predictions(policy, requests, *, blend_alpha=0.0):
    cfg = config(blend_alpha=blend_alpha)
    reference = ri._CpuReferenceEngine(policy, cfg)
    engine = ri.BatchedTorchEngine(policy, cfg)
    try:
        return reference.infer_batch(requests)[0], engine.infer_batch(requests)[0]
    finally:
        engine.close()


def test_legacy_canonical_checkpoint_and_sha(asymmetric, tmp_path):
    # Values and digests recorded from 0bb30c1, including both earlier adapters.
    parent = deep.add_item_gate(deep.add_turn_context(asymmetric))
    parent = parent.with_params({name: np.full(weight.shape, (i + 1) / 1024)
                                 for i, (name, weight) in enumerate(parent.params.items())})
    path = tmp_path / "legacy.npz"
    deep.save_model(parent, path)
    with np.load(path) as archive:
        metadata = archive["metadata"].tobytes()
    assert "critic_card_max" not in json.loads(metadata)
    assert hashlib.sha256(metadata).hexdigest() == "1fef478b0ff98aeb98b69ddafa30da4744dcff596597095e1fa739e93da2960b"
    golden = "099d606ea44ad54a44e8de859f89b27c86c58d613472a0b2d87a5914b363a04c"
    assert deep.parameter_sha(parent) == deep.checkpoint_parameter_sha(path) == golden
    assert deep.parameter_sha(deep.add_critic_card_max(parent)) != golden


@pytest.mark.parametrize("turn,gate", tuple(product((False, True), repeat=2)))
def test_zero_init_step0_and_adam_preservation(model, turn, gate):
    parent = _warm_parent(model)
    if turn:
        parent = deep.add_turn_context(parent)
    if gate:
        parent = deep.add_item_gate(parent)
    old = _adam_state(parent, warm=True)
    policy, state = deep.add_critic_card_max(parent, old)
    shape = (deep.v3.CARD_DIM, parent.params["critic_global_w"].shape[1])
    assert policy._layout() == parent._layout() | {"critic_card_max": True}
    assert policy.params.keys() == parent.params.keys() | {CARD_MAX}
    assert state.keys() == old.keys() | {FIRST, SECOND}
    assert all(policy.params[name] is value for name, value in parent.params.items())
    assert all(state[name] is value for name, value in old.items())
    assert policy.params[CARD_MAX].dtype == np.float64
    np.testing.assert_array_equal(policy.params[CARD_MAX], np.zeros(shape))
    for name in (FIRST, SECOND):
        assert state[name].dtype == np.float32
        np.testing.assert_array_equal(state[name], np.zeros(shape))

    requests = _requests()
    _outputs_close(_numpy_predictions(policy, requests), _numpy_predictions(parent, requests), 0)
    _outputs_close(_training_predictions(policy, requests, torch.float64, None),
                   _training_predictions(parent, requests, torch.float64, None), 0)
    for actual, expected in zip(_rollout_predictions(policy, requests, blend_alpha=0.4),
                                _rollout_predictions(parent, requests, blend_alpha=0.4), strict=True):
        _outputs_close(actual, expected, 0)


def test_composition_and_duplicate_preserve_learned_residual(asymmetric):
    parent = _warm_parent(asymmetric)
    initial = _adam_state(parent, warm=True)
    expected = None
    for order in permutations((deep.add_turn_context, deep.add_item_gate, deep.add_critic_card_max)):
        policy, state = parent, initial
        for migrate in order:
            policy, state = migrate(policy, state)
            if migrate is deep.add_critic_card_max:
                policy = policy.with_params(policy.params | {CARD_MAX: np.full_like(policy.params[CARD_MAX], -0.25)})
                state[FIRST].fill(0.125)
                state[SECOND].fill(0.25)
        assert policy.turn_context and policy.item_gate and policy.critic_card_max
        assert policy.has_aux and policy.has_bimodal_critic
        np.testing.assert_array_equal(policy.params[CARD_MAX], -0.25)
        np.testing.assert_array_equal(state[FIRST], 0.125)
        np.testing.assert_array_equal(state[SECOND], 0.25)
        snapshot = {name: value.copy() for name, value in state.items()}
        sha = deep.parameter_sha(policy)
        with pytest.raises(ValueError, match="already has critic card max"):
            deep.add_critic_card_max(policy, state)
        assert deep.parameter_sha(policy) == sha
        _compare_arrays(state, snapshot, 0)
        if expected is None:
            expected = sha, state
        assert sha == expected[0]
        _compare_arrays(state, expected[1], 0)


def _deck(values, secondary=-0.5):
    cards = np.zeros((len(values), deep.v3.CARD_DIM))
    cards[:, 0] = np.arange(len(values))  # Make the two peaks occupy different sorted slots.
    cards[:, 1] = values
    cards[:, 2] = secondary
    return np.sinh(cards).tolist()


def _case(policy, kind, decks, mean):
    phase = core.KINDS.index(kind)
    choices = options(phase, len(decks), np.random.default_rng(74), item_count=3)
    for choice, deck in zip(choices, decks, strict=True):
        choice["cards"] = deck
    pack, indices = policy._pack_room(choices, kind)
    raw = ri._encode_infer_request(1, 1, phase, pack, indices, version=ri.PROTOCOL_VERSION_V2)
    request = ri._decode_infer_request(raw, 0)
    prior = np.zeros(len(decks))
    step = core._Step(phase, pack, prior, 0, np.full(len(decks), -np.log(len(decks))),
                      None, 0.1, 0.4, 1.25, indices, aux_target=np.arange(8) / 10)
    return request, step, mean


def _card_cases(policy):
    a = _deck((4, 4, -1, -2, -3, -4))
    b = _deck((0, 0, -1, -2, 2, 2), secondary=-1)
    negatives = [_deck([-1] * count) for count in range(1, 6)]
    return [
        _case(policy, "turn", [a, b], (3, -0.75)),
        _case(policy, "turn", [b, a, b, a, b], (14 / 5, -4 / 5)),
        _case(policy, "turn", [[]], (0, 0)),
        _case(policy, "event", [a, a, a, b], (3.5, -0.625)),
        _case(policy, "event", negatives, (0, 0)),
    ]


def _critic_inputs(policy, steps, *, fixed=True):
    tensor = tensor_factory(torch.float64)
    params = {name: tensor(weight) for name, weight in policy.params.items()}
    inputs = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), "float64") if fixed else None
    return params, tensor, inputs


def _training_features(policy, steps, compiler=None, *, fixed=True):
    params, tensor, inputs = _critic_inputs(policy, steps, fixed=fixed)
    outputs, masks = {}, {}
    with torch.no_grad():
        for chunk, losses in ppo._microbatches(steps, 64, True, 0.35, False):
            for phase, width, group, states, _, mask, sizes, hidden, _ in ppo._chunk_predictions(
                    torch, params, chunk, losses, tensor, policy.depth, None, inputs,
                    ppo._matmul, ppo._residual_trunk, compiler):
                logits = (states @ params["heads"][phase]).reshape(len(group), width)
                for row, step in enumerate(group):
                    outputs[id(step)] = (logits[row, :len(step.prior)].numpy(), hidden[row].numpy())
                    if mask is not None:
                        masks[id(step)] = mask[row].numpy(), sizes[row].item()
    return [outputs[id(step)] for step in steps], masks


def _assert_ragged_mask(steps, masks):
    for step in steps[:2]:
        width = len(step.prior)
        mask, count = masks[id(step)]
        assert count == width
        np.testing.assert_array_equal(mask, np.arange(5) < width)
    # Training isolates forced candidates and computes their exact one-row mean.
    assert id(steps[2]) not in masks


def _numpy_features(policy, steps):
    output = []
    for step in steps:
        logits, cache = policy._forward_room(policy.params, step.phase, step.pack, card_indices=step.card_indices)
        output.append((logits, policy._critic_features(cache)[0]))
    return output


def _post_metrics(policy, steps, settings, *, fixed=True):
    params, tensor, inputs = _critic_inputs(policy, steps, fixed=fixed)
    return ppo._post_update_critic_metrics(torch, params, steps, tensor, settings, policy.depth, 64, fixed=inputs)


def test_exact_six_slot_max_occurrence_mean_and_ragged_engines(asymmetric):
    policy = deep.add_critic_card_max(asymmetric)
    params = dict(policy.params)
    for name in ("critic_card_w", "critic_global_w", "critic_item_w", "critic_phase_b", "value_w", "value_bias"):
        params[name] = np.zeros_like(params[name])
    params["value_w"][0] = 1.0
    params[CARD_MAX] = np.zeros_like(params[CARD_MAX])
    params[CARD_MAX][1:3, 0] = (0.125, 0.0625)
    policy = policy.with_params(params)
    requests, steps, means = map(list, zip(*_card_cases(policy), strict=True))
    projection = policy.params[CARD_MAX][1:3, 0]
    expected = np.tanh(np.asarray(means) @ projection)

    np.testing.assert_array_equal(steps[2].pack[1], np.zeros((1, 6, 92)))
    for count, cards in enumerate(steps[4].pack[1], start=1):
        assert np.count_nonzero(cards[:, 1] < 0) == count
        assert np.count_nonzero(cards[:, 1] == 0) == 6 - count
        np.testing.assert_array_equal(cards.max(axis=0)[1:3], 0.0)
    np.testing.assert_allclose(steps[0].pack[1].max(axis=1)[:, 1:3], [[4, -0.5], [2, -1]], atol=TOL, rtol=0)
    assert np.count_nonzero(steps[0].pack[1][0, :, 1] == 4) == 2
    np.testing.assert_array_equal(steps[3].card_indices, [0, 0, 0, 1])
    wrong_axis = np.tanh(steps[0].pack[1].mean(axis=0).max(axis=0)[1:3] @ projection)
    wrong_multiplicity = np.tanh(np.mean([[4, -0.5], [2, -1]], axis=0) @ projection)

    eager, masks = _training_features(policy, steps)
    uncached, _ = _training_features(policy, steps, fixed=False)
    _assert_ragged_mask(steps, masks)
    ref, rollout = _rollout_predictions(policy, requests)
    for values in ([hidden[0] for _, hidden in _numpy_features(policy, steps)],
                   [hidden[0] for _, hidden in eager], [hidden[0] for _, hidden in uncached],
                   [value for _, value in ref], [value for _, value in rollout]):
        np.testing.assert_allclose(values, expected, atol=TOL, rtol=0)
        assert abs(values[0] - wrong_axis) > 0.01
        assert abs(values[3] - wrong_multiplicity) > 0.01

    settings = SETTINGS | {"popart_state": PopArtState()}
    for fixed in (False, True):
        for step, value in zip(steps, expected, strict=True):
            mae = _post_metrics(policy, [step], settings, fixed=fixed)["raw_value_mae"]
            assert mae == pytest.approx(abs(step.target - value), abs=TOL, rel=0)
        mae = _post_metrics(policy, steps, settings, fixed=fixed)["raw_value_mae"]
        assert mae == pytest.approx(np.abs(expected - 1.25).mean(), abs=TOL, rel=0)

    bad = (*steps[2].pack[:1], steps[2].pack[1][:, :0], *steps[2].pack[2:])
    with pytest.raises(ri._RolloutContractError, match="dense input shapes"):
        ri._encode_infer_request(1, 1, TURN, bad, None, version=ri.PROTOCOL_VERSION_V2)
    engine = ri.BatchedTorchEngine(policy, config())
    try:
        with pytest.raises(ri._RolloutContractError):
            engine.infer_batch([replace(requests[2], cards=bad[1])])
    finally:
        engine.close()


def test_full_nonzero_critic_path_parity(full_policy):
    policy = full_policy
    requests, steps, _ = map(list, zip(*_card_cases(policy), strict=True))
    np_outputs = _numpy_features(policy, steps)
    eager, masks = _training_features(policy, steps)
    _assert_ragged_mask(steps, masks)
    np_values = []
    for (expected_logits, hidden), (logits, actual_hidden) in zip(np_outputs, eager, strict=True):
        np.testing.assert_allclose(actual_hidden, hidden, atol=TOL, rtol=0)
        np.testing.assert_allclose(logits, expected_logits, atol=TOL, rtol=0)
        p = policy.params
        old = hidden @ p["value_w"] + p["value_bias"][0]
        fail, ok, fail_value = (hidden @ p[f"{name}_w"] + p[f"{name}_b"][0] for name in ("fail", "v_ok", "v_fail"))
        probability = 1 / (1 + np.exp(-fail))
        np_values.append(0.6 * old + 0.4 * ((1 - probability) * ok + probability * fail_value))
    for outputs in _rollout_predictions(policy, requests, blend_alpha=0.4):
        _outputs_close(outputs, [(logits, value) for (logits, _), value in zip(np_outputs, np_values, strict=True)])

    settings = critic_options("both")
    bimodal, popart = core._critic_options(policy, bimodal_detach_trunk=False, **{
        name: settings[name] for name in ("fail_head_coef", "cond_value_coef", "bimodal_blend_alpha",
                                          "popart", "popart_state")
    })
    settings = SETTINGS | dict(bimodal=bimodal, popart_state=popart, value_loss_type="mse", huber_delta=1.0)
    expected = core._batch(policy, steps, **settings)[0]
    metrics = {name: expected[name] for name in ("bimodal_critic", "raw_value_mae")}
    for fixed in (False, True):
        assert_metrics(_post_metrics(policy, steps, settings, fixed=fixed), metrics, atol=TOL, rtol=0)


def test_cpu_compiler_keeps_three_input_boundary(full_policy):
    parameters = inspect.signature(ppo._critic_mlp).parameters
    assert list(parameters) == ["critic_input", "residual", "bias", "torch", "gemm"]
    assert all(parameters[name].kind == inspect.Parameter.KEYWORD_ONLY for name in ("torch", "gemm"))
    assert list(inspect.signature(ppo._BucketedCompiledRunner.critic).parameters) == [
        "self", "critic_input", "residual", "bias",
    ]
    runner = ppo._BucketedCompiledRunner(
        torch, torch.device("cpu"), cuda.CompileConfig(True, "default", "eager", (16, 64), 2), None)
    _, steps, _ = map(list, zip(*_card_cases(full_policy), strict=True))
    try:
        compiled, masks = _training_features(full_policy, steps, runner)
        _assert_ragged_mask(steps, masks)
        for actual, expected in zip(compiled, _numpy_features(full_policy, steps), strict=True):
            np.testing.assert_allclose(actual[0], expected[0], atol=TOL, rtol=0)
            np.testing.assert_allclose(actual[1], expected[1], atol=TOL, rtol=0)
        assert runner.compiled_calls > 0
        assert runner.variants["critic_mlp"]
        assert runner.fallback_reason is None
    finally:
        runner.close()


def test_fp64_gradients_and_five_point_differences(full_policy):
    policy = full_policy
    steps = core._prepare(policy, _mixed(policy), 1.0, 0.95)[0]
    analytical, report = _numpy_gradients(policy, steps, SETTINGS)
    for fixed in (False, True):
        actual, loss = _torch_gradients(policy, steps, SETTINGS, fixed=fixed)
        _compare_arrays(actual, analytical, TOL)
        assert loss == pytest.approx(report["loss"], abs=TOL, rel=0)
    # Check backward on the scalar critic output alone. This avoids subtracting
    # large, unrelated PPO loss terms when forming the numerical derivative.
    _, step, _ = _card_cases(policy)[3]
    _, cache = policy._forward_room(policy.params, step.phase, step.pack, card_indices=step.card_indices)
    critic_grad = {name: np.zeros_like(weight) for name, weight in policy.params.items()}
    policy.critic_backward(policy.params, step.phase, cache, np.ones(1), critic_grad)
    for name in (CARD_MAX, "critic_card_w", "critic_global_w", "critic_residual_w", "critic_item_gate_w"):
        grad = critic_grad[name]
        index = np.abs(grad).argmax()
        assert abs(grad.flat[index]) > 1e-8
        h = 0.0003
        values = []
        for factor in (-2, -1, 1, 2):
            weight = policy.params[name].copy()
            weight.flat[index] += factor * h
            params = policy.params | {name: weight}
            _, cache = policy._forward_room(params, step.phase, step.pack, card_indices=step.card_indices)
            values.append(policy.critic_values(params, cache)[0])
        numerical = (8 * (values[2] - values[1]) - (values[3] - values[0])) / (12 * h)
        assert numerical == pytest.approx(grad.flat[index], abs=TOL, rel=0), name


@pytest.mark.parametrize("detach", [False, True])
def test_aux_and_bimodal_share_hidden_and_preserve_detach(full_policy, detach):
    policy = full_policy
    _, steps, _ = map(list, zip(*_card_cases(policy), strict=True))
    steps[1] = replace(steps[1], failed=True, target=-1.25)
    settings = SETTINGS | dict(value_coef=0.0, aux_coef=0.0, value_loss_type="mse", huber_delta=1.0)
    bimodal = core._BimodalConfig(0.25, 0.5, 0.0, detach)
    cases = (settings | {"bimodal": bimodal}, settings | {"aux_coef": 0.3})
    for index, case in enumerate(cases):
        expected, _ = _numpy_gradients(policy, steps, case)
        actual, _ = _torch_gradients(policy, steps, case)
        _compare_arrays(actual, expected, TOL)
        if index == 0:
            assert np.linalg.norm(actual["fail_w"]) > 0
            assert (np.linalg.norm(actual[CARD_MAX]) == 0) == detach
        else:
            assert np.linalg.norm(actual["critic_aux_w"]) > 0
            assert np.linalg.norm(actual[CARD_MAX]) > 0


@pytest.mark.parametrize("turn,gate,maximum,aux,bimodal", tuple(product((False, True), repeat=5)))
def test_checkpoint_codec_matrix(asymmetric, tmp_path, turn, gate, maximum, aux, bimodal):
    policy = asymmetric
    state = _adam_state(policy, warm=True)
    for enabled, migrate in (
        (turn, deep.add_turn_context), (gate, deep.add_item_gate), (maximum, deep.add_critic_card_max),
        (aux, deep.add_aux_heads), (bimodal, deep.add_bimodal_critic_heads),
    ):
        if enabled:
            policy, state = migrate(policy, state)
    if maximum:
        policy = policy.with_params(policy.params | {CARD_MAX: np.full_like(policy.params[CARD_MAX], -0.125)})
        state[FIRST].fill(-0.03125)
        state[SECOND].fill(0.0625)
    sha = deep.parameter_sha(policy)
    for adam_state in (None, state):
        path = tmp_path / f"checkpoint-{adam_state is not None}.npz"
        deep.save_model(policy, path, adam_state=adam_state)
        with np.load(path) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
        assert ("critic_card_max" in metadata) == maximum
        if maximum:
            assert metadata["critic_card_max"] is True
        assert deep.checkpoint_parameter_sha(path) == sha
        restored, loaded = deep.load_model(path, with_adam=True)
        assert finetune.checked_model(restored, policy.architecture) is restored
        assert restored._layout() == policy._layout()
        _compare_arrays(restored.params, policy.params, 0)
        assert deep.parameter_sha(deep.load_model(path)) == sha
        if adam_state is None:
            assert loaded is None
        else:
            _compare_arrays(loaded, state, 0)


def test_codec_rejects_invalid_metadata_members_and_moments(asymmetric, tmp_path):
    old_state = _adam_state(asymmetric)
    policy, state = deep.add_critic_card_max(asymmetric, old_state)

    def members(model, adam_state=None):
        path = tmp_path / ("new.npz" if model.critic_card_max else "old.npz")
        deep.save_model(model, path, adam_state=adam_state)
        with np.load(path) as archive:
            return dict(archive)

    def metadata(flags):
        return np.frombuffer(json.dumps(flags).encode(), dtype=np.uint8)

    old, new = members(asymmetric), members(policy, state)
    meta = json.loads(new["metadata"].tobytes())
    weights = {name: value for name, value in new.items() if not name.startswith("adam_")}
    bad_shape = (policy.params[CARD_MAX].size,)  # Keep byte size unchanged to reach header validation.
    malformed = tmp_path / "malformed.npz"
    cases = [weights | {"metadata": metadata(meta | {"critic_card_max": flag})} for flag in (1, False, None)]
    cases += [
        old | {"metadata": weights["metadata"]},
        old | {CARD_MAX: weights[CARD_MAX]},
        weights | {CARD_MAX: np.zeros(bad_shape)},
        new | {FIRST: np.zeros(bad_shape, dtype=np.float32)},
        new | {SECOND: np.zeros(bad_shape, dtype=np.float32)},
        {name: array for name, array in new.items() if name != SECOND},
    ]
    for case in cases:
        np.savez(malformed, **case)
        with pytest.raises(ValueError):
            deep.load_model(malformed)
        with pytest.raises(ValueError):
            deep.load_model(malformed, with_adam=True)
        with pytest.raises(ValueError):
            deep.checkpoint_parameter_sha(malformed)
    with pytest.raises(ValueError, match=FIRST):
        deep.save_model(policy, tmp_path / "bad-save.npz", adam_state=state | {FIRST: state[FIRST].ravel()})
    with pytest.raises(ValueError, match="Adam keys"):
        deep.add_critic_card_max(asymmetric, old_state | {FIRST: state[FIRST]})
    with pytest.raises(ValueError, match="parameter layout"):
        finetune.checked_model(replace(policy, critic_card_max=False), policy.architecture)
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32)
    shared = deep._model({name: np.zeros(shape) for name, shape in deep._shapes(**layout).items()}, **layout)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep.add_critic_card_max(shared)
    with pytest.raises(ValueError, match="split-policy Room"):
        deep._shapes(deep.VISIBLE_ARCHITECTURE, split_policy=True, critic_card_max=True)


@pytest.mark.parametrize("turn,cap_mib", [(False, 5200), (True, 5920)])
def test_full_room8192_cap_preflight(monkeypatch, turn, cap_mib):
    arch = deep.ROOM8192_ARCHITECTURE
    dims = (2048, 2048, True, 2048, 2048, 2)
    flags = dict(turn_context=turn, item_gate=True, critic_card_max=True, has_bimodal_critic=True)
    shapes = deep._shapes(arch, *dims, has_aux=True, **flags)
    adam_layout = deep._room_adam_layout(*dims, has_aux=True, **flags)
    cap = deep._max_checkpoint_bytes(arch, turn_context=turn, shapes=shapes)
    assert cap == cap_mib * cuda.MIB
    assert shapes[CARD_MAX] == (92, 2048)
    assert math.prod(shapes[CARD_MAX]) == 188_416
    weights = sum(math.prod(shape) * 8 for shape in shapes.values())
    moments = sum(math.prod(shape) * np.dtype(dtype).itemsize for shape, dtype in adam_layout.values())
    assert weights + moments + (len(shapes) + len(adam_layout) + 1) * 4096 < cap
    assert (cuda.TARGET_GPU_BYTES, cuda.ADMISSION_LIMIT_BYTES, cuda.ABSOLUTE_LIMIT_BYTES) == (
        20_000_000_000, 22_000_000_000, 24_000_000_000,
    )

    # Real ZIP names and metadata exercise both preflight stages without allocating weights.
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
    for members in (shapes, shapes | adam_layout):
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
    policy, state = deep.add_critic_card_max(asymmetric, initial)
    episodes = [episode(policy, [(EVENT, 4)], items=4)]
    steps = core._prepare(policy, episodes, 1.0, 0.95)[0]
    grad = _numpy_gradients(policy, steps, SETTINGS)[0][CARD_MAX]
    assert np.abs(grad).max() > 1e-6
    rate = 2e-4
    first, second = 0.1 * grad, 0.001 * grad**2
    expected = -rate * (first / (1 - 0.9**5001)) / (np.sqrt(second / (1 - 0.999**5001)) + 1e-8)
    without_epsilon = np.divide(-rate * first, np.sqrt(second / (1 - 0.999**5001)),
                                out=np.zeros_like(first), where=second != 0)
    assert np.max(np.abs(without_epsilon - expected)) > TOL
    kwargs = dict(epochs=1, batch_size=1, persist_adam=True, replay_after=False, learning_rate=rate,
                  adam_state=state, normalize_advantages=False)
    for update, device in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        trained, _, resumed = update(policy, episodes, **kwargs, **device)
        np.testing.assert_allclose(trained.params[CARD_MAX], expected, atol=TOL, rtol=0)
        np.testing.assert_allclose(resumed[FIRST], first.astype(np.float32), atol=TOL, rtol=0)
        np.testing.assert_allclose(resumed[SECOND], second.astype(np.float32), atol=TOL, rtol=0)
        assert resumed["adam_iteration"] == 5001
        assert resumed.keys() == state.keys()


@pytest.mark.parametrize("detach", [False, True])
def test_popart_with_aux_and_bimodal(full_policy, detach):
    kwargs = critic_options("both") | dict(
        bimodal_detach_trunk=detach, aux_coef=0.3, epochs=2, batch_size=5, persist_adam=True,
        adam_state=_adam_state(full_policy, warm=True), learning_rate=1e-4,
    )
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


def test_oom_retries_whole_minibatch(full_policy, monkeypatch):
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
            params[CARD_MAX].sum().backward()
            raise torch.OutOfMemoryError("after accumulating card-max gradients")
        return original(torch, params, steps, tensor, settings, depth, option_batch, *args)

    monkeypatch.setattr(ppo, "_gradient_attempt", fail_once)
    actual, _, state = adam(full_policy, steps, 256, initial=initial, budget=budget)
    assert attempts == [256, 128] and cleared == [True]
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    _compare_arrays(state, expected_state, 0)
    assert state["adam_iteration"] == initial["adam_iteration"] + 1


@pytest.mark.parametrize("scale,dtype_bytes", [(1, 4), (100_000, 8)])
def test_training_estimator_adds_card_max_before_margin(scale, dtype_bytes):
    args = dict(trunk_rows=2 * scale, padded_option_rows=7 * scale, card_rows=3 * scale,
                card_tokens=6, visible_item_rows=3 * scale, hidden=256, token=64,
                item_width=128, depth=3, dtype_bytes=dtype_bytes)
    base = dtype_bytes * scale * ((4 + 8 * 3) * 2 * 256 + 12 * 7 * 256 + 12 * 3 * 6 * 64 + 6 * 128 * 3)
    estimate = cuda.CudaMemoryBudget.estimate_row_working_set
    for enabled in (False, True):
        activation = base + enabled * dtype_bytes * 92 * scale * (3 + 4 * 7 + 2 * 2)
        assert estimate(**args, critic_card_max=enabled) == activation + max(64 * cuda.MIB, int(0.15 * activation))


@pytest.mark.parametrize("ragged", [False, True])
def test_option_budget_derives_card_max_for_shared_and_ragged(full_policy, ragged):
    if ragged:
        steps = [case[1] for case in _card_cases(full_policy)[:3]]
        expected = (3, 11, 5)
    else:
        deck = _deck((1,))
        steps = [_case(full_policy, "turn", [deck] * 6, (1, 0))[1]]
        expected = (1, 6, 1)

    class Budget:
        default_options = 64

        def admit_estimated_options(self, requested, largest, estimate, extra_bytes):
            # Request a cap large enough to exercise ragged padding together.
            assert estimate(self.default_options) > 64 * cuda.MIB
            return requested

        @staticmethod
        def estimate_row_working_set(**kwargs):
            assert kwargs["critic_card_max"] is True
            assert tuple(kwargs[name] for name in ("trunk_rows", "padded_option_rows", "card_rows")) == expected
            return cuda.CudaMemoryBudget.estimate_row_working_set(**kwargs)

    params, _, _ = _critic_inputs(full_policy, steps)
    assert ppo._option_budget(Budget(), params, steps, full_policy.depth, None, 0, True) == sum(
        len(step.prior) for step in steps)


class _CardMaxLifetime(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.buffers = []
        self.peaks = {}
        self.projected = 0

    def live(self):
        return sum(size for ref, size in self.buffers if ref() is not None)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        ops = torch.ops.aten
        tracked = bool(args) and any(ref() is args[0] for ref, _ in self.buffers)
        operation = None
        if func == ops.amax.default and args[0].ndim == 3 and args[0].shape[1:] == (6, 92):
            operation = "max"
        elif tracked:
            operation = {
                ops.index_select.default: "gather", ops.new_zeros.default: "totals",
                ops.sum.dim_IntList: "totals", ops.div.Tensor: "mean",
            }.get(func)
        result = func(*args, **(kwargs or {}))
        if operation is not None:
            self.buffers.append((weakref.ref(result), result.numel() * result.element_size()))
            self.peaks[operation] = self.live()
        return result


@pytest.mark.parametrize("compact", [False, True])
def test_rollout_card_max_lifetime_and_budget(asymmetric, compact, monkeypatch):
    policy = deep.add_critic_card_max(asymmetric)
    policy = policy.with_params(policy.params | {CARD_MAX: np.full_like(policy.params[CARD_MAX], 0.03125)})
    if compact:
        a, b, c, d = (_deck((i,)) for i in range(1, 5))
        requests = [_case(policy, "event", [a, a, b, c, d], (0, 0))[0]]
    else:
        requests = [_case(policy, "event", [_deck((i,))], (0, 0))[0] for i in range(1, 4)]
    batch = len(requests)
    options_count = sum(req.n_opts for req in requests)
    cards_count = sum(req.m_cards for req in requests)
    upper_bound = max(options_count, cards_count)
    tracker = _CardMaxLifetime()
    engine = ri.BatchedTorchEngine(policy, config(deterministic=False))
    try:
        assert engine.has_critic_card_max
        engine._width = max(policy.hidden_size, policy.token_dim * deep.v3.MAX_CARDS)
        state_bytes = np.dtype(engine.numpy_dtype).itemsize
        row_bytes = 92 * state_bytes
        bound = row_bytes * max(2 * upper_bound, upper_bound + 2 * batch)
        baseline = SimpleNamespace(_width=engine._width, numpy_dtype=engine.numpy_dtype, has_critic_card_max=False)
        assert ri._rollout_working_set(engine, upper_bound, batch) == (
            ri._rollout_working_set(baseline, upper_bound, batch) + bound)
        gemm = ri.matmul

        def checked_gemm(left, right):
            if right is engine.params[CARD_MAX]:
                assert tracker.live() == batch * row_bytes, tracker.peaks
                tracker.projected += 1
            return gemm(left, right)

        monkeypatch.setattr(ri, "matmul", checked_gemm)
        with tracker:
            assert len(engine.infer_batch(requests)[0]) == batch
        assert tracker.projected == 1
        assert tracker.live() == 0
        assert tracker.peaks["mean"] == (options_count + 2 * batch) * row_bytes
        if compact:
            assert tracker.peaks["gather"] == (cards_count + options_count) * row_bytes
        else:
            assert options_count == batch and "gather" not in tracker.peaks
        assert max(tracker.peaks.values()) <= bound
    finally:
        engine.close()
