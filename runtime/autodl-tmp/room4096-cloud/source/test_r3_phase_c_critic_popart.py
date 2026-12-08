"""Round 3C migration, optimizer parity and independent critic ablations."""

from dataclasses import replace
import hashlib
import json
import math

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_popart
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as rollout
from test_phase_a_ppo_opt import model, options, torch_threads
from test_phase_b_rollout_opt import request_for


PHASE = core.KINDS.index("turn")
CLIFF = -20.0


def _adam_state(model, *, warm=False):
    state = {name: np.zeros(shape, dtype=dtype)
             for name, (shape, dtype) in deep._room_adam_layout(**model._layout()).items()}
    state["adam_version"][...] = 1
    if warm:
        state["adam_iteration"][...] = 3
        state["adam_head_times"][:] = 2
        state["adam_branch_times"][:] = 1
        state["adam_obs_times"][:] = 2
        for name, array in state.items():
            if name.startswith(("adam_first_", "adam_second_")):
                array.fill(0.015625 if name.startswith("adam_second_") else -0.03125)
    return state


def _episodes(model, rewards, *, seed=33, alpha=0.0, state=None, width=2):
    rng = np.random.default_rng(seed)
    episodes = []
    for index, reward in enumerate(rewards):
        kind = ("turn", "event", "shop_final")[index % 3]
        phase = core.KINDS.index(kind)
        choices = options(phase, width + (index % 2 if width > 1 else 0), rng)
        choices[0]["visible_state"]["global"][0] = -2.0 if reward < 0 else 2.0
        record = core.decide_neural(model, kind, choices, rng=rng, blend_alpha=alpha, popart_state=state)
        episodes.append(dict(steps=[record], terminal_reward=reward, failed=reward < 0, deck_mode="fixed"))
    return episodes


def _compare_arrays(actual, expected, *, atol=0.0, names=None):
    for name in expected if names is None else names:
        np.testing.assert_allclose(actual[name], expected[name], atol=atol, rtol=0, err_msg=name)


def _torch_update(model, episodes, **kwargs):
    return ppo.update(model, episodes, device="torch-cpu", **kwargs)


def test_legacy_checkpoint_bytes(model, tmp_path, monkeypatch):
    # Captured from the pre-migration writer with binary-exact fixture weights.
    legacy = model.with_params({name: np.full(array.shape, (i + 1) / 1024)
                               for i, (name, array) in enumerate(model.params.items())})
    cases = [
        (None, "8f10d95fed54418f17f6be8d86d08b86deba511d54421301ac3ad4da99ee1ac8"),
        (_adam_state(legacy), "acf20585ffa297d56b4ff22d0dea42dab28dac09c912454fbd9b65371a9e0bcd"),
    ]
    for i, (state, expected) in enumerate(cases):
        path = tmp_path / f"legacy-{i}.npz"
        assert deep.save_model(legacy, path, adam_state=state) == expected
        restored, moments = deep.load_model(path, with_adam=True)
        assert not restored.has_bimodal_critic
        assert deep.parameter_sha(restored) == "a3993a774073f242c288f5881aeb057536a2af171ec4b0f0d942392bec06a0d2"
        saved_again = tmp_path / f"legacy-copy-{i}.npz"
        assert deep.save_model(restored, saved_again, adam_state=moments) == expected
        assert path.read_bytes() == saved_again.read_bytes()

    for name in ("UMA_PPO_FAIL_HEAD_COEF", "UMA_PPO_COND_VALUE_COEF", "UMA_PPO_BIMODAL_BLEND_ALPHA",
                 "UMA_PPO_BIMODAL_DETACH_TRUNK", "UMA_PPO_POPART"):
        monkeypatch.delenv(name, raising=False)
    episodes = _episodes(legacy, [0.3, CLIFF, 1.4])
    for update in (core.update, _torch_update):
        implicit_model, implicit = update(legacy, episodes, epochs=1)
        explicit_model, explicit = update(legacy, episodes, epochs=1, fail_head_coef=0.0,
                                          cond_value_coef=0.0, bimodal_blend_alpha=0.0, popart=False)
        assert implicit == explicit
        assert deep.parameter_sha(implicit_model) == deep.parameter_sha(explicit_model)


def test_bimodal_migration_single_pass_and_rollout(model, tmp_path, monkeypatch):
    parent = deep.add_aux_heads(model)
    adam = _adam_state(parent, warm=True)
    migrated, migrated_adam = deep.add_bimodal_critic_heads(parent, adam)
    assert migrated.has_bimodal_critic and migrated.has_aux
    for name, array in parent.params.items():
        assert migrated.params[name] is array
    for name, array in adam.items():
        assert migrated_adam[name] is array
    for name, shape in deep._bimodal_shapes(parent.params["value_w"].size).items():
        np.testing.assert_array_equal(migrated.params[name], np.zeros(shape, dtype=np.float64))
        for moment in ("first", "second"):
            buf = migrated_adam[f"adam_{moment}_{name}"]
            assert buf.dtype.str == "<f4"
            np.testing.assert_array_equal(buf, np.zeros(shape))
    same_model, same_adam = deep.add_bimodal_critic_heads(migrated, migrated_adam)
    assert same_model is migrated and same_adam is migrated_adam
    path = tmp_path / "migrated.npz"
    with monkeypatch.context() as ctx:
        def unexpected(*args, **kwargs):
            pytest.fail("save_model must verify in a single pass without reopening the codec")
        ctx.setattr(deep, "_read_stream", unexpected)
        sha = deep.save_model(migrated, path, adam_state=migrated_adam)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    restored, restored_adam = deep.load_model(path, with_adam=True)
    assert restored.has_bimodal_critic
    assert deep.parameter_sha(restored) == deep.parameter_sha(migrated)
    _compare_arrays(restored_adam, migrated_adam)
    with np.load(path) as archive:
        assert json.loads(archive["metadata"].tobytes())["has_bimodal_critic"] is True

    requests = []
    for kind in ("deck", "turn", "event", "shop_final"):
        request, pack = request_for(kind, width=3)
        requests.append(request)
        args = (request.phase, pack)
        left, cache_old = parent._forward_room(parent.params, *args, card_indices=request.card_indices)
        right, cache_new = restored._forward_room(restored.params, *args, card_indices=request.card_indices)
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(parent.critic_values(parent.params, cache_old),
                                      restored.critic_values(restored.params, cache_new, blend_alpha=0.0))
    config = rollout.resolve_config({rollout.ENV_MODE: "cpu-ref", rollout.ENV_DTYPE: "float64"})
    expected = rollout.BatchedTorchEngine(parent, config).infer_batch(requests)[0]
    actual = rollout.BatchedTorchEngine(restored, config).infer_batch(requests)[0]
    for (logits, value), (old_logits, old_value) in zip(actual, expected):
        np.testing.assert_array_equal(logits, old_logits)
        assert value == old_value
    config = replace(config, blend_alpha=0.5)
    blended = rollout.BatchedTorchEngine(restored, config).infer_batch(requests)[0]
    shadow = rollout._CpuReferenceEngine(restored, config).infer_batch(requests)[0]
    for (_, value), (_, old_value), (_, ref_value) in zip(blended, expected, shadow):
        assert value == 0.5 * old_value
        assert value == pytest.approx(ref_value, abs=1e-12)


@pytest.mark.parametrize("architecture", sorted(deep.ROOM_ARCHITECTURES))
def test_room_layouts_add_only_six_tensors(architecture):
    width = deep._WIDE_TOKEN.get(architecture, 64)
    args = (architecture, width, width, True, width, width, 2)
    old = deep._shapes(*args)
    new = deep._shapes(*args, has_bimodal_critic=True)
    assert new == old | deep._bimodal_shapes(width)
    extra = sum(math.prod(new[name]) for name in deep._BIMODAL_NAMES)
    assert extra == 3 * (width + 1)
    if architecture in (deep.ROOM4096_ARCHITECTURE, deep.ROOM8192_ARCHITECTURE):
        assert extra / sum(map(math.prod, old.values())) < 0.00005


def test_bimodal_on_original_shared_critic_layout():
    rng = np.random.default_rng(3)
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=deep.ROOM_COMPACT_TOKEN_DIM)
    original = deep._model({name: rng.normal(0, 0.03, shape)
                            for name, shape in deep._shapes(**layout).items()}, **layout)
    migrated = deep.add_bimodal_critic_heads(original)
    old = _episodes(original, [0.3, CLIFF, 1.4])
    new = _episodes(migrated, [0.3, CLIFF, 1.4])
    assert old == new
    sample = _episodes(migrated, [0.3, CLIFF, 1.4], alpha=0.5)
    settings = dict(epochs=3, fail_head_coef=0.2, cond_value_coef=0.5, bimodal_blend_alpha=0.5)
    numpy_model, _ = core.update(migrated, sample, **settings)
    torch_model, _ = _torch_update(migrated, sample, **settings)
    _compare_arrays(torch_model.params, numpy_model.params, atol=1e-10)


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_detached_aux_matches_scalar_update_even_with_gradient_clipping(model, update):
    episodes = _episodes(model, [CLIFF, 0.2, 0.4, 1.2, CLIFF, 0.9])
    migrated = deep.add_bimodal_critic_heads(model)
    common = dict(epochs=3, batch_size=3, max_grad_norm=0.01, value_loss_type="huber")
    baseline, report = update(model, episodes, **common)
    trained, aux_report = update(migrated, episodes, **common, fail_head_coef=0.2, cond_value_coef=0.5)
    _compare_arrays(trained.params, baseline.params, atol=1e-12)
    assert report["kl_early_stop"] == aux_report["kl_early_stop"]
    assert report["grad_norm"] == aux_report["grad_norm"]
    assert aux_report["bimodal_critic"]["detach_trunk"] is True
    assert aux_report["bimodal_critic"]["alpha"] == 0.0
    assert all(np.any(trained.params[name]) for name in deep._BIMODAL_NAMES)


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_conditional_readouts_and_grpo_masks_apply_to_resumed_moments(model, update):
    model = deep.add_bimodal_critic_heads(model)
    adam = _adam_state(model, warm=True)
    survived = _episodes(model, [0.2, 0.8, 1.2], width=1)
    # The last episode is a shop_final record. Give it a large negative
    # reward and a failed label to catch leakage into every critic objective.
    grpo = dict(survived[-1], terminal_reward=-1000.0, failed=True, grpo_actor_only=True)
    args = dict(epochs=2, fail_head_coef=0.2, cond_value_coef=0.5, persist_adam=True, adam_state=adam)
    expected, expected_report, expected_adam = update(model, survived, **args)
    actual, report, actual_adam = update(model, survived + [grpo], **args)
    _compare_arrays(actual.params, expected.params, atol=1e-12)
    _compare_arrays(actual_adam, expected_adam, atol=1e-12)
    assert report["bimodal_critic"] == pytest.approx(expected_report["bimodal_critic"])
    assert report["bimodal_critic"]["actual_fail_rate"] == 0.0
    assert report["bimodal_critic"]["v_fail_mae"] == 0.0
    fail_names = ("v_fail_w", "v_fail_b")
    _compare_arrays(actual.params, model.params, names=fail_names)
    _compare_arrays(actual_adam, adam, names=[f"adam_{moment}_{name}" for moment in ("first", "second")
                                              for name in fail_names])
    failed = _episodes(model, [CLIFF, CLIFF, CLIFF], width=1)
    actual, report, _ = update(model, failed, **args)
    _compare_arrays(actual.params, model.params, names=("v_ok_w", "v_ok_b"))
    assert report["bimodal_critic"]["v_ok_mae"] == 0.0


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_live_aux_and_blended_trunk_gradients(model, update):
    model = deep.add_bimodal_critic_heads(model)
    model = model.with_params(model.params | {"v_ok_w": np.full(model.params["v_ok_w"].shape, 0.2),
                                              "v_fail_w": np.full(model.params["v_fail_w"].shape, -0.1),
                                              "v_ok_b": np.array([0.25])})
    opts = dict(epochs=1, cond_value_coef=0.5, value_coef=0.0)
    episodes = _episodes(model, [CLIFF, 0.7], width=1)
    detached, _ = update(model, episodes, **opts)
    attached, _ = update(model, episodes, **opts, bimodal_detach_trunk=False)
    _compare_arrays(detached.params, model.params, names=("critic_global_w", "critic_residual_w"))
    assert np.max(np.abs(attached.params["critic_global_w"] - model.params["critic_global_w"])) > 1e-5
    episodes = _episodes(model, [CLIFF, 0.7], alpha=1.0, width=1)
    blended, _ = update(model, episodes, epochs=1, bimodal_blend_alpha=1.0)
    _compare_arrays(blended.params, model.params, names=("heads", "value_w", "value_bias"))
    assert np.max(np.abs(blended.params["critic_global_w"] - model.params["critic_global_w"])) > 1e-5
    assert np.max(np.abs(blended.params["fail_w"] - model.params["fail_w"])) > 1e-5


@pytest.mark.parametrize(("fail_coef", "cond_coef", "alpha", "loss_type"), [
    (0.2, 0.0, 0.0, "mse"), (0.0, 0.5, 0.0, "mse"), (0.2, 0.5, 0.0, "mse"),
    (0.2, 0.5, 0.5, "mse"), (0.2, 0.5, 0.5, "huber"),
])
def test_bimodal_fp64_parity_across_phases_and_microbatches(model, monkeypatch, fail_coef, cond_coef, alpha, loss_type):
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    model = deep.add_bimodal_critic_heads(model)
    episodes = _episodes(model, [CLIFF, 0.5, 1.2, 0.9, CLIFF, 0.2], alpha=alpha)
    args = dict(epochs=3, batch_size=4, fail_head_coef=fail_coef, cond_value_coef=cond_coef,
                bimodal_blend_alpha=alpha, value_loss_type=loss_type, persist_adam=True,
                adam_state=_adam_state(model, warm=True))
    expected, ref, ref_adam = core.update(model, episodes, **args)
    actual, report, actual_adam = _torch_update(model, episodes, option_batch=4, **args)
    _compare_arrays(actual.params, expected.params, atol=1e-10)
    _compare_arrays(actual_adam, ref_adam, atol=1e-10)
    assert report["after"]["loss"] == pytest.approx(ref["after"]["loss"], abs=1e-10, rel=0)
    assert report["bimodal_critic"] == pytest.approx(ref["bimodal_critic"], abs=1e-10, rel=0)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_torch_actual_bimodal_loss_and_gradients_match_numpy(model, alpha):
    model = deep.add_bimodal_critic_heads(model)
    episodes = _episodes(model, [CLIFF, 0.5, 1.2, 0.9, CLIFF, 0.2], alpha=alpha)
    grpo = dict(episodes[2], grpo_actor_only=True, failed=True, terminal_reward=-500.0)
    steps = core._prepare(model, episodes + [grpo], 1.0, 0.95)[0]
    settings = dict(clip=0.2, entropy_coef=0.01, value_coef=0.5, value_loss_type="mse", huber_delta=1.0,
                    bimodal=core._BimodalConfig(0.2, 0.5, alpha, True))
    gradients = {name: np.zeros_like(value) for name, value in model.params.items()}
    stats, _, _ = core._batch(model, steps, grad=gradients, **settings)
    def tensor(array):
        return torch.tensor(np.asarray(array), dtype=torch.float64)
    fixed = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), "float64")
    params = {name: tensor(value).requires_grad_() for name, value in model.params.items()}
    losses = []
    ppo._gradients(torch, params, steps, tensor, settings, model.depth, 5,
                   fixed=fixed, batched_loss=True, loss_parts=losses)
    _compare_arrays({name: value.grad.numpy() for name, value in params.items()}, gradients, atol=1e-12)
    assert float(sum(losses)) == pytest.approx(stats["loss"], abs=1e-12, rel=0)


@pytest.mark.parametrize("as_tensor", [False, True])
def test_popart_exact_rescale_serialization_and_moments(as_tensor):
    rng = np.random.default_rng(22)
    features = rng.normal(size=(17, 5))
    weight = rng.normal(size=5)
    bias = np.array([0.125])
    moments = [np.full_like(weight, 0.5), np.full_like(weight, 0.25), np.array([-0.125]), np.array([0.5])]
    if as_tensor:
        weight, bias = (torch.tensor(array, requires_grad=True) for array in (weight, bias))
        moments = [torch.tensor(array) for array in moments]
        features = torch.as_tensor(features)
    state = jc_popart.PopArtState(beta=0.6)
    for index, targets in enumerate(([0.6, 1.0, 1.4, math.nan], [-20.0, -20.0, math.inf], [1.0] * 4), 1):
        before = state.denormalize(features @ weight + bias)
        old_moments = [np.asarray(moment).copy() for moment in moments]
        diag = state.update_and_rescale(targets, weight, bias, adam_first_w=moments[0], adam_second_w=moments[1],
                                        adam_first_b=moments[2], adam_second_b=moments[3])
        assert diag["updates"] == index
        after = state.denormalize(features @ weight + bias)
        if as_tensor:
            before, after = before.detach(), after.detach()
        np.testing.assert_allclose(after, before, atol=1e-12, rtol=0)
        for i, (old, new) in enumerate(zip(old_moments, moments)):
            np.testing.assert_allclose(new, old * diag["ratio"] ** (1 + i % 2), atol=1e-12, rtol=0)
        assert jc_popart.PopArtState.from_dict(json.loads(json.dumps(state.to_dict(), allow_nan=False))) == state
        if index == 1:
            assert state.mu == pytest.approx(1.0)
            assert state.nu == pytest.approx((0.6 ** 2 + 1.0 + 1.4 ** 2) / 3)
        if index == 2:
            assert state.mu == pytest.approx(0.4 * 1.0 + 0.6 * -20.0)
    assert state.update_and_rescale([math.nan, math.inf], weight, bias)["ratio"] == 1.0
    assert state.updates == 3
    for change in (dict(mu=math.nan), dict(sigma=0), dict(updates=1.5), dict(extra=True), dict(beta=0)):
        with pytest.raises(ValueError):
            jc_popart.PopArtState.from_dict(state.to_dict() | change)


@pytest.mark.parametrize("loss_type", ["mse", "huber"])
def test_popart_fp64_parity_clipping_resume_and_raw_rollout(model, loss_type):
    initial = jc_popart.PopArtState(mu=-2.5, sigma=2.0, nu=10.25, beta=0.2, updates=1)
    before_state = initial.to_dict()
    episodes = _episodes(model, [CLIFF, 0.8, 1.4, CLIFF, 0.6, 1.1], state=initial)
    grpo = dict(episodes[2], terminal_reward=10000.0, grpo_actor_only=True)
    args = dict(epochs=4, batch_size=4, popart_state=initial, value_loss_type=loss_type,
                value_clip=0.002, persist_adam=True, adam_state=_adam_state(model, warm=True))
    steps = core._prepare(model, episodes, 1.0, 0.95)[0]
    assert steps[0].old_value == episodes[0]["steps"][0]["value"]
    assert steps[0].advantage == pytest.approx(CLIFF - steps[0].old_value, abs=1e-12)
    adapted = jc_popart.PopArtState.from_dict(before_state)
    rescaled, scaled_adam, diag = core._rescale_popart(model, steps, adapted, args["adam_state"])
    for name in ("adam_version", "adam_iteration", "adam_head_times", "adam_branch_times", "adam_obs_times"):
        assert scaled_adam[name] is args["adam_state"][name]
    for key in ("value_w", "value_bias"):
        for moment, power in (("first", 1), ("second", 2)):
            name = f"adam_{moment}_{key}"
            np.testing.assert_allclose(scaled_adam[name], args["adam_state"][name] * diag["ratio"] ** power,
                                       atol=0, rtol=0)
    for old, new in zip(episodes, _episodes(rescaled, [CLIFF, 0.8, 1.4, CLIFF, 0.6, 1.1], state=adapted)):
        assert new["steps"][0]["value"] == pytest.approx(old["steps"][0]["value"], abs=1e-12, rel=0)
    expected, ref, ref_adam = core.update(model, episodes + [grpo], **args)
    actual, report, actual_adam = _torch_update(model, episodes + [grpo], option_batch=5, **args)
    assert initial.to_dict() == before_state
    _compare_arrays(expected.params, actual.params, atol=1e-10)
    _compare_arrays(ref_adam, actual_adam, atol=1e-10)
    assert report["popart"]["state"] == adapted.to_dict() == ref["popart"]["state"]
    assert report["popart"]["rescale"] == ref["popart"]["rescale"]
    assert report["popart"]["raw_value_mae"] == pytest.approx(ref["popart"]["raw_value_mae"], abs=1e-10, rel=0)
    assert report["after"]["loss"] == pytest.approx(ref["after"]["loss"], abs=1e-10, rel=0)
    request, pack = request_for("turn")
    _, cache = actual._forward_room(actual.params, request.phase, pack, card_indices=request.card_indices)
    config = rollout.resolve_config({rollout.ENV_MODE: "cpu-ref", rollout.ENV_DTYPE: "float64"}, popart_state=adapted)
    (_, raw), = rollout.BatchedTorchEngine(actual, config).infer_batch([request])[0]
    assert raw == pytest.approx(jc_popart.denormalize_critic_value(actual, actual.params, cache, adapted)[0], abs=1e-12)


@pytest.mark.parametrize("update", [core.update, _torch_update])
def test_opt_ins_validation_and_all_grpo_exclusion(model, monkeypatch, update):
    monkeypatch.setenv("UMA_PPO_FAIL_HEAD_COEF", "0.2")
    episodes = _episodes(model, [0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="add_bimodal_critic_heads"):
        update(model, episodes)
    with pytest.raises(ValueError, match="bimodal_blend_alpha"):
        update(model, episodes, bimodal_blend_alpha=1.01)
    with pytest.raises(ValueError, match="cannot be combined"):
        update(deep.add_bimodal_critic_heads(model), episodes, popart=True, bimodal_blend_alpha=0.5)
    config = jc_popart.resolve_popart_config({"UMA_PPO_POPART": "on", "UMA_PPO_POPART_BETA": "1",
                                             "UMA_PPO_POPART_MIN_SIGMA": "0.2", "UMA_PPO_POPART_MAX_SIGMA": "400"})
    assert config == jc_popart.PopArtConfig(True, 1.0, 0.2, 400.0)
    with pytest.raises(ValueError):
        jc_popart.resolve_popart_config({"UMA_PPO_POPART_BETA": "nan"})
    adam = _adam_state(model, warm=True)
    grpo = dict(episodes[-1], grpo_actor_only=True)
    trained, report, _ = update(model, [grpo], fail_head_coef=0.0, popart=True,
                                persist_adam=True, adam_state=adam, replay_after=False)
    assert report["popart"]["state"]["updates"] == 0
    assert report["popart"]["raw_value_mae"] == 0.0
    assert report["after"] == {"replayed": False}
    _compare_arrays(trained.params, model.params, names=core._VALUE_PARAMS)


def _race_batch(model, seed, count, *, alpha=0.0, popart_state=None):
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(count):
        choices = options(PHASE, 2, rng)
        risky_stint = rng.random() < 0.35
        choices[0]["visible_state"]["global"][0] = -3.0 if risky_stint else 3.0
        hazard = rng.random()
        race_time_return = rng.uniform(0.2, 1.3)
        record = core.decide_neural(model, "turn", choices, rng=rng, blend_alpha=alpha, popart_state=popart_state)
        boost = record["selected"] == 1
        fail = hazard < (0.60 if boost else 0.35) if risky_stint else hazard < (0.10 if boost else 0.015)
        reward = CLIFF if fail else race_time_return + 0.2 * boost
        episodes.append(dict(steps=[record], terminal_reward=reward, failed=fail, deck_mode="fixed"))
    return episodes


def _race_metrics(model, alpha, state):
    episodes = _race_batch(model, 9221, 96, alpha=alpha, popart_state=state)
    targets = np.array([episode["terminal_reward"] for episode in episodes])
    failed = np.array([episode["failed"] for episode in episodes])
    values = np.array([episode["steps"][0]["value"] for episode in episodes])
    errors = np.abs(values - targets)
    return dict(raw_mae=float(errors.mean()), ok_mae=float(errors[~failed].mean()),
                failure_rate=float(failed.mean()), raw_reward=float(targets.mean()))


def test_twelve_round_independent_ablation(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    initial = deep.add_bimodal_critic_heads(model)
    labels = ("baseline_huber", "bimodal_stage1_2_aux", "bimodal_stage3_blend", "popart_only")
    print("\nHeld-out races after 12 rounds (same seeds, 96 evaluation races per group)")
    print(f"{'group':25s} {'raw MAE':>9s} {'ok MAE':>9s} {'fail rate':>10s} {'raw reward':>11s} "
          f"{'Brier':>9s} {'V_ok MAE':>9s} {'V_old ok':>9s} {'mu':>9s} {'sigma':>9s}")
    for label in labels:
        trained, state = initial, None
        aux = label.startswith("bimodal")
        use_popart = label == "popart_only"
        for round_index in range(12):
            alpha = 0.5 if label == "bimodal_stage3_blend" and round_index >= 4 else 0.0
            batch = _race_batch(trained, 800 + round_index, 32, alpha=alpha, popart_state=state)
            trained, report = core.update(trained, batch, epochs=2, batch_size=16, learning_rate=0.006,
                                          seed=300 + round_index, fail_head_coef=0.25 if aux else 0.0,
                                          cond_value_coef=0.5 if aux else 0.0, bimodal_blend_alpha=alpha,
                                          bimodal_detach_trunk=True, popart=use_popart, popart_state=state)
            if use_popart:
                state = jc_popart.PopArtState.from_dict(report["popart"]["state"])
            json.dumps(report, allow_nan=False)
            assert all(np.isfinite(weight).all() for weight in trained.params.values())
        metrics = _race_metrics(trained, alpha, state)
        if aux:
            held_out = _race_batch(trained, 9221, 96, alpha=alpha)
            steps = core._prepare(trained, held_out, 1.0, 0.95)[0]
            cfg = core._BimodalConfig(0.25, 0.5, alpha, True)
            stats = core._batch(trained, steps, clip=0.2, entropy_coef=0.01, value_coef=0.5,
                                bimodal=cfg, replay=True, value_loss_type="huber")[0]["bimodal_critic"]
            assert stats["fail_brier"] < 0.23  # The zero-initialized classifier scores 0.25.
            metrics.update(brier=stats["fail_brier"], v_ok_mae=stats["v_ok_mae"], v_old_ok=stats["v_old_ok_mae"])
        if use_popart:
            assert state.updates == 12
            metrics.update(mu=state.mu, sigma=state.sigma)
        assert all(math.isfinite(value) for value in metrics.values())
        columns = ("raw_mae", "ok_mae", "failure_rate", "raw_reward", "brier", "v_ok_mae", "v_old_ok", "mu", "sigma")
        cells = [f"{metrics[name]:.5f}" if name in metrics else "·" for name in columns]
        print(f"{label:25s} " + " ".join(f"{cell:>{width}s}" for cell, width in
                                            zip(cells, (9, 9, 10, 11, 9, 9, 9, 9, 9))))
