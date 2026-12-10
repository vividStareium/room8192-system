"""Phase C regression tests and a deterministic sparse-return learning benchmark."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_shop_grpo as shop
from test_phase_a_ppo_opt import (
    CPU, SEED_PATH, SETTINGS, episode, mixed_steps, model, simulated_float32,
    tensor_factory, torch_threads, weights,
)


def test_whitening_uses_actor_rows_and_preserves_targets(mixed_steps):
    actor, forced = mixed_steps[1], mixed_steps[0]
    steps = [replace(actor, advantage=float(value), target=target)
             for value, target in zip((-3, 2, 7), (-20.0, -0.0, 0.125))]
    steps.insert(1, replace(forced, advantage=1e10))
    targets = np.array([step.target for step in steps]).view(np.uint64).copy()
    summary = core._normalize_advantages(steps, True, 8.0)
    normalized = [step.advantage for step in steps if len(step.prior) > 1]
    assert np.mean(normalized) == pytest.approx(0.0, abs=1e-12)
    assert np.std(normalized) == pytest.approx(1.0, abs=1e-8)
    assert steps[1].advantage == 1e10
    np.testing.assert_array_equal(np.array([step.target for step in steps]).view(np.uint64), targets)
    assert summary == dict(raw_mean=2.0, raw_std=np.std((-3, 2, 7)), normalized=True,
                           actor_count=3, prefix_masked_count=0, unmasked_actor_count=3, clipped_count=0)

    outliers = [replace(actor, advantage=0)] * 99 + [replace(actor, advantage=100)]
    assert core._normalize_advantages(outliers, True, 8.0)["clipped_count"] == 1
    assert outliers[-1].advantage == 8.0


@pytest.mark.parametrize("advantages", [(), (9.0,), (1.0, 1.0 + 1e-10)])
def test_whitening_skips_degenerate_batches(mixed_steps, advantages):
    steps = [replace(mixed_steps[1], advantage=advantage) for advantage in advantages]
    assert not core._normalize_advantages(steps, True, 0.1)["normalized"]
    assert tuple(step.advantage for step in steps) == advantages


def test_stability_environment_and_explicit_overrides(monkeypatch):
    kwargs = dict.fromkeys(("normalize_advantages", "advantage_clip", "max_grad_norm", "value_loss_type",
                            "huber_delta", "value_clip", "target_kl"))
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "0")
    assert core._stability_options(**kwargs) == dict(
        normalize_advantages=False, advantage_clip=None, max_grad_norm=None, value_loss_type="mse",
        huber_delta=1.0, value_clip=None, target_kl=None)
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    assert core._stability_options(**kwargs) == dict(
        normalize_advantages=True, advantage_clip=8.0, max_grad_norm=1.0, value_loss_type="huber",
        huber_delta=1.0, value_clip=None, target_kl=0.02)
    for name, value in dict(ADV_NORM="0", ADV_CLIP="2", MAX_GRAD_NORM="0.5", VALUE_LOSS="mse",
                            HUBER_DELTA="2", VALUE_CLIP="0.4", TARGET_KL="0.012").items():
        monkeypatch.setenv("UMA_PPO_" + name, value)
    assert core._stability_options(**kwargs) == dict(
        normalize_advantages=False, advantage_clip=2.0, max_grad_norm=0.5, value_loss_type="mse",
        huber_delta=2.0, value_clip=0.4, target_kl=0.012)
    assert core._stability_options(**(kwargs | dict(
        normalize_advantages=True, advantage_clip=3, max_grad_norm=0, value_loss_type="huber",
        huber_delta=0.75, value_clip=0, target_kl=0))) == dict(
        normalize_advantages=True, advantage_clip=3.0, max_grad_norm=None, value_loss_type="huber",
        huber_delta=0.75, value_clip=None, target_kl=None)


def test_clip_once_after_all_microbatches(model, mixed_steps, monkeypatch):
    steps = [replace(step, advantage=1200.0) for step in mixed_steps]
    tensor = tensor_factory(torch.float32)
    params = weights(model, tensor, aux=False)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, "float32")
    stability = core._StabilityReport(0.5, None)
    original_chunk, original_clip = ppo._chunk_loss, ppo._clip_grad_norm
    events = []

    def observe_chunk(*args, **kwargs):
        events.append("microbatch")
        return original_chunk(*args, **kwargs)

    def observe_clip(torch, params, scale, isolated):
        events.append("clip")
        before = {key: param.grad.data_ptr() for key, param in params.items()}
        original_clip(torch, params, scale, isolated)
        assert {key: param.grad.data_ptr() for key, param in params.items()} == before
        measured = math.sqrt(sum(float(param.grad.double().square().sum()) for param in params.values()))
        assert 0.49999 <= measured <= 0.50001

    monkeypatch.setattr(ppo, "_chunk_loss", observe_chunk)
    monkeypatch.setattr(ppo, "_clip_grad_norm", observe_clip)
    _, _, _, clocks = ppo._adam(torch, params, steps, tensor, seed=4, rate=1e-3, epochs=1,
                                batch_size=len(steps), settings=SETTINGS, depth=model.depth,
                                option_batch=32, fixed=fixed, persist_adam=True, stability=stability)
    assert events.count("microbatch") > 2
    assert events.count("clip") == clocks["adam_iteration"] == 1
    assert events[-1] == "clip"
    norms = stability.metrics()["grad_norm"]
    assert norms["max"] > 1.0 and norms["clip_fraction"] == 1.0
    assert norms["max_after_clip"] == pytest.approx(0.5)


def test_clip_has_bounded_allocations_and_leaves_absent_gradients_alone():
    class BoundedGradOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.pow.Tensor_Scalar, torch.ops.aten._to_copy.default):
                assert result.numel() <= 1024 * 1024
            assert func not in (torch.ops.aten.cat.default, torch.ops.aten.clone.default)
            return result

    params = {key: torch.empty(1024 * 1024 + 5, dtype=torch.float64, requires_grad=True) for key in ("a", "b")}
    params["unused"] = torch.empty(3, requires_grad=True)
    for key in ("a", "b"):
        params[key].grad = torch.ones_like(params[key])
    scale = core._StabilityReport(0.5, None).gradient_scale(math.sqrt(2 * (1024 * 1024 + 5)))
    with BoundedGradOps():
        ppo._clip_grad_norm(torch, params, scale)
    assert params["unused"].grad is None
    assert math.sqrt(sum(float(params[k].grad.square().sum()) for k in ("a", "b"))) == pytest.approx(0.5)


def group_objective(steps, hidden, settings, *, fixed=None, widths=None, mask=None):
    tensor = tensor_factory(hidden.dtype)
    width = len(hidden) // len(steps)
    params = dict(value_w=tensor([1.0]), value_bias=tensor([0.0]))
    return ppo._group_loss(
        torch, params, steps, width, steps[0].phase, hidden, hidden[:, 0] * 0, tensor,
        settings, len(steps), max(sum(len(s.prior) > 1 for s in steps), 1), [[] for _ in core.KINDS],
        fixed=fixed, ids=None if fixed is None else fixed.device_indices(fixed.ids(steps)), widths=widths,
        mask=mask, sizes=None if mask is None else mask.sum(dim=1))


@pytest.mark.parametrize(("loss_type", "expected", "derivative"), [("huber", 19.5, 1.0), ("mse", 200.0, 20.0)])
def test_failure_value_loss_includes_forced_decisions(mixed_steps, loss_type, expected, derivative):
    forced = replace(mixed_steps[0], target=-20.0)
    hidden = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
    loss = group_objective([forced], hidden, SETTINGS | dict(value_loss_type=loss_type, value_coef=1))
    assert loss.item() == expected
    loss.backward()
    assert hidden.grad.item() == derivative


@pytest.mark.parametrize(("loss_type", "clipped_loss"), [("mse", 3.125), ("huber", 2.0)])
@pytest.mark.parametrize("use_fixed", [False, True])
def test_clipped_value_objective_and_padding_mask(mixed_steps, loss_type, clipped_loss, use_fixed):
    narrow, wide = [replace(step, target=3.0, old_value=0.0, advantage=0.0) for step in mixed_steps[1:3]]
    steps = [narrow, wide]
    tensor = tensor_factory(torch.float64)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, "float64") if use_fixed else None
    hidden = tensor([[2.0], [2.0], [1e20], [2.0], [2.0], [2.0]]).requires_grad_()
    mask = tensor([[1, 1, 0], [1, 1, 1]])
    settings = SETTINGS | dict(value_loss_type=loss_type, value_coef=1, entropy_coef=0, value_clip=0.5)
    loss = group_objective(steps, hidden, settings, fixed=fixed, widths=((2, 1), (3, 1)), mask=mask)
    assert loss.item() == clipped_loss
    loss.backward()
    assert torch.count_nonzero(hidden.grad) == 0

    loss = group_objective(steps, hidden, settings | {"value_clip": None}, fixed=fixed,
                           widths=((2, 1), (3, 1)), mask=mask)
    assert loss.item() == 0.5
    loss.backward()
    assert hidden.grad[2].item() == 0
    assert hidden.grad.sum().item() == pytest.approx(-1.0)


def test_kl_stop_commits_no_additional_parameters_or_clocks(model, monkeypatch):
    simulated_float32(monkeypatch)
    model = deep.add_aux_heads(model)
    phases = [(0, 3)] * core.OPEN_DECK_STEPS + [(phase, 3) for phase in range(1, len(core.KINDS))]
    rollout = episode(model, phases + [(1, 1)])
    rollout["aux_targets"] = np.linspace(0.1, 0.8, 8)
    args = dict(device="cuda", learning_rate=0.08, batch_size=len(rollout["steps"]),
                option_batch=6, persist_adam=True, replay_after=False)
    once, _, once_adam = ppo.update(model, [rollout], epochs=1, **args)
    stopped, report, stopped_adam = ppo.update(model, [rollout], epochs=4, target_kl=0.001, **args)
    kl = report["kl_early_stop"]
    assert all(count > 0 for count in report["actor_samples"].values())
    assert kl["triggered"] and kl["epochs_completed"] == kl["minibatches_completed"] == 1
    assert kl["max_minibatch_approx_kl"] > 0.0015
    assert deep.parameter_sha(stopped) == deep.parameter_sha(once)
    assert stopped_adam["adam_iteration"].item() == 1
    for name, expected in once_adam.items():
        np.testing.assert_array_equal(stopped_adam[name], expected)

    prepared, *_ = core._prepare(model, [rollout], 1, 0.95)
    tensor = tensor_factory(torch.float32)
    fixed = ppo._RoomInputs(torch, prepared, tensor, CPU, "float32")
    kl_accumulator = []
    ppo._gradients(torch, weights(stopped, tensor, aux=False), prepared, tensor, SETTINGS,
                   model.depth, 6, fixed=fixed, kl=kl_accumulator)
    expected = []
    for record in rollout["steps"]:
        if len(record["options"]) > 1:
            pack, indices = stopped._pack_room(record["options"], record["kind"])
            residual, _ = stopped._forward_room(stopped.params, core.KINDS.index(record["kind"]), pack,
                                                card_indices=indices)
            _, log_probs = core._distribution(residual, np.zeros(len(residual)))
            log_ratio = log_probs[record["selected"]] - record["logp"]
            expected.append(math.expm1(log_ratio) - log_ratio)
    assert kl_accumulator[1] == len(expected)
    assert kl_accumulator[0] == pytest.approx(sum(expected), rel=1e-5)
    assert kl["last_epoch_approx_kl"] == pytest.approx(np.mean(expected), rel=1e-5)


def test_epoch_kl_is_weighted_by_actual_actor_count():
    stability = core._StabilityReport(None, 0.02)
    stability.minibatches = 1
    assert not stability.minibatch_kl(0.024 * 8, 8)
    assert not stability.minibatch_kl(0, 1)
    assert not stability.minibatch_kl(0, 0)
    assert stability.finish_epoch()
    assert stability.last_epoch_kl == pytest.approx(0.024 * 8 / 9)


@pytest.mark.parametrize(("architecture", "token"), [
    (deep.ROOM_ARCHITECTURE, 512), *deep._WIDE_TOKEN.items(),
])
def test_room_aux_parameter_and_adam_contracts(architecture, token):
    wide = architecture in deep._WIDE_TOKEN
    layout = (token, token if wide else None, wide, token if wide else None, token if wide else None,
              2 if wide else 1)
    legacy = deep._shapes(architecture, *layout, has_aux=False)
    enabled = deep._shapes(architecture, *layout, has_aux=True)
    assert deep._shapes(architecture, *layout) == (enabled if token == 2048 else legacy)
    assert enabled.keys() - legacy.keys() == set(deep._AUX_NAMES)
    assert enabled["aux_w"] == (legacy["trunk_b"][0], 8)
    assert enabled["critic_aux_w"] == (legacy["value_w"][0], 8)
    assert deep._room_adam_layout(*layout, has_aux=True).keys() - deep._room_adam_layout(
        *layout, has_aux=False).keys() == {f"adam_{moment}_{name}" for moment in ("first", "second")
                                          for name in deep._AUX_NAMES}


def test_real_seed_aux_migration_and_adam_roundtrip(tmp_path, monkeypatch):
    parent, old_state = deep.load_model(SEED_PATH, with_adam=True)
    assert old_state is None and not parent.has_aux
    assert deep.parameter_sha(parent) == "47558871f7bec3b9791eb98d682f80a34660601281475fe80ec3ebf84892ee61"
    migrated = deep.add_aux_heads(parent)
    assert migrated.has_aux and deep.add_aux_heads(migrated) is migrated
    assert all(migrated.params[key] is value for key, value in parent.params.items())
    phases = [(0, 3)] * core.OPEN_DECK_STEPS + [(phase, 4) for phase in range(1, len(core.KINDS))]
    before, initialized = episode(parent, phases), episode(migrated, phases)
    for old, new in zip(before["steps"], initialized["steps"]):
        np.testing.assert_array_equal(old["logits"], new["logits"])
        assert old["value"] == new["value"]

    simulated_float32(monkeypatch)
    initialized["aux_targets"] = np.linspace(-0.7, 0.8, 8)
    args = dict(device="cuda", epochs=1, persist_adam=True)
    _, _, old_state = ppo.update(parent, [before], **args)
    migrated, warm_state = deep.add_aux_heads(parent, old_state)
    for key in old_state:
        np.testing.assert_array_equal(warm_state[key], old_state[key])
    for name in deep._AUX_NAMES:
        assert not warm_state[f"adam_first_{name}"].any()
        assert not warm_state[f"adam_second_{name}"].any()
    monkeypatch.setenv("UMA_PPO_AUX_COEF", "0.17")
    disabled, disabled_report, _ = ppo.update(migrated, [initialized], aux_coef=0, adam_state=warm_state, **args)
    assert disabled_report["aux_coef"] == 0
    assert all(not disabled.params[name].any() for name in deep._AUX_NAMES)
    trained, report, state = ppo.update(migrated, [initialized], adam_state=warm_state, **args)
    assert report["aux_coef"] == 0.17
    assert all(trained.params[name].any() for name in deep._AUX_NAMES)
    path = tmp_path / "aux-with-adam.npz"
    deep.save_model(trained, path, adam_state=state)
    loaded, restored = deep.load_model(path, with_adam=True)
    assert loaded.has_aux and deep.parameter_sha(loaded) == deep.parameter_sha(trained)
    assert deep.parameter_sha(deep.load_model(path)) == deep.parameter_sha(loaded)
    for key in state:
        np.testing.assert_array_equal(restored[key], state[key])


@pytest.mark.parametrize("has_aux", [False, True])
def test_wide_checkpoint_roundtrip(tmp_path, has_aux):
    width = deep._WIDE_TOKEN[deep.ROOM512_ARCHITECTURE]
    layout = dict(token_dim=width, visible_dim=width, split_policy=True, residual_rank=width,
                  candidate_dim=width, critic_depth=2, has_aux=has_aux)
    shapes = deep._shapes(deep.ROOM512_ARCHITECTURE, **layout)
    params = {name: np.zeros(shape) for name, shape in shapes.items()}
    model = deep._model(params, architecture=deep.ROOM512_ARCHITECTURE, **layout)
    state = {name: np.zeros(shape, dtype) for name, (shape, dtype) in deep._room_adam_layout(**layout).items()}
    state["adam_version"][...] = deep._ROOM_ADAM_VERSION
    state["adam_iteration"][...] = 1
    state["adam_first_value_w"][0] = 0.125
    if has_aux:
        state["adam_second_critic_aux_w"][0, 0] = 0.25
    path = tmp_path / "wide.npz"
    deep.save_model(model, path, adam_state=state)
    restored, restored_state = deep.load_model(path, with_adam=True)
    assert restored.has_aux == has_aux
    assert deep.parameter_sha(restored) == deep.parameter_sha(model)
    for name in state:
        np.testing.assert_array_equal(restored_state[name], state[name])


def test_grpo_is_actor_only_in_both_updaters(model):
    model = deep.add_aux_heads(model)
    final = core.KINDS.index("shop_final")
    normal = episode(model, [(final, 1)], seed=5)
    normal["aux_targets"] = np.full(8, 0.3)
    rewards = [-2.0, 1.0, 4.0]
    scores = shop.compute_grpo_advantages(rewards)
    branches = []
    for i, reward in enumerate(rewards):
        recorded = episode(model, [(final, 3)], seed=20 + i)["steps"]
        recorded[0]["fork_baseline"] = scores["mean_reward"]
        branches.append(dict(branch_index=i, trace=recorded, reward=reward, mean_raw_seconds=90 - reward,
                             race_count=36, grpo_advantage=scores["advantages"][i],
                             grpo_centered=scores["centered"][i]))
    grpo = shop.build_shop_grpo_ppo_episodes({"branches": branches})
    assert all(ep["grpo_actor_only"] for ep in grpo)
    steps, forks, *_ = core._prepare(model, [normal, *grpo], 1.0, 0.95)
    assert not forks
    assert [s.advantage for s in steps[1:]] == scores["advantages"]
    assert [s.critic_weight for s in steps] == [1.0, 0.0, 0.0, 0.0]

    tensor = tensor_factory(torch.float32)
    # Force aux labels onto zero-weight rows to verify the critic-aux mask
    # independently of episode preparation, which drops them entirely.
    with_labels = steps[:1] + [replace(step, aux_target=np.full(8, 20.0)) for step in steps[1:]]
    grads = []
    for batch in (steps[:1], with_labels):
        params = weights(model, tensor, aux=False)
        fixed = ppo._RoomInputs(torch, batch, tensor, CPU, "float32")
        ppo._gradients(torch, params, batch, tensor, SETTINGS, model.depth, 4, fixed=fixed)
        grads.append({name: param.grad for name, param in params.items()})
    for name in grads[0]:
        if name.startswith(("value_", "critic_")):
            torch.testing.assert_close(grads[0][name], grads[1][name], atol=0, rtol=0)
    assert torch.count_nonzero(grads[1]["heads"][final]) > 0
    for updater, args in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        trained, _ = updater(model, grpo, epochs=1, **args)
        assert np.any(trained.params["heads"][final] != model.params["heads"][final])
        for name in model.params:
            if name.startswith(("value_", "critic_")):
                np.testing.assert_array_equal(trained.params[name], model.params[name])


class SparseCareer:
    """A 25-decision career with hidden failures and three terminal race draws."""

    widths = (1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1, 4, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 2)
    failures = 3
    careers = 20
    failure_reward = -20.0
    race_offsets = np.array([-0.5, 0.0, 0.5])
    # Each of the three IID races has equal probability of each offset.
    best_of_three_p = np.diff(np.array([0, 1, 2, 3]) ** 3) / 27

    def __init__(self):
        self.options = [self.choices(step, width) for step, width in enumerate(self.widths)]
        self.recovery_options = [self.choices(step, width, recovery=True) for step, width in enumerate(self.widths)]
        self.actor_count = sum(width > 1 for width in self.widths)

    @staticmethod
    def choices(step, width, *, recovery=False):
        choices = []
        features = [0.0] * core.v3.FEATURE_DIM
        for i in range(width):
            features[0] = 0.0 if width == 1 or recovery else (1.0 if i == 0 else -1.0)
            choices.append(dict(id=str(i), choice=i, features=features.copy(), cards=[]))
        observation = [0.0] * deep._GLOBAL_DIM
        observation[0], observation[1] = 32.0, step / 24
        choices[0]["visible_state"] = {"global": observation, "items": []}
        return choices

    @staticmethod
    def initial_model():
        layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=32, visible_dim=32,
                      split_policy=True, residual_rank=32, candidate_dim=8)
        params = {key: np.zeros(shape) for key, shape in deep._shapes(**layout).items()}
        params["trunk_w"][0, 0] = 0.5
        params["candidate_up"][0, 0] = 1.0
        params["critic_global_w"][0, 0] = 0.5 / 32
        params["value_w"][0] = 0.4
        params["value_bias"][0] = 3.5
        return deep._model(params, **layout)

    def rollouts(self, model, round_index):
        rng = np.random.default_rng(3491 + round_index)
        failed = set(rng.choice(self.careers, self.failures, replace=False))
        # Model an irrecoverable failure. Recovery choices remain legal and
        # sampled, with no action capable of lifting the -20 terminal return.
        templates = [
            [core._decide_room(model, "turn", choices, rng=rng) for choices in options]
            for options in (self.options, self.recovery_options)
        ]
        episodes = []
        for career in range(self.careers):
            trace = []
            for record in templates[career in failed]:
                if len(record["options"]) == 1:
                    trace.append(record)
                else:
                    draw = float(rng.random())
                    logs = record["log_probs"]
                    selected = core._draw_index(np.asarray(logs), draw)
                    trace.append(dict(record, draw=draw, selected=selected, selected_id=str(selected),
                                      logp=logs[selected]))
            good_actions = sum(record["selected"] == 0 for record in trace if len(record["options"]) > 1)
            best_of_three = float(rng.choice(self.race_offsets, 3).max())
            reward = (self.failure_reward if career in failed
                      else 1.0 + 8.0 * good_actions / self.actor_count + best_of_three)
            episodes.append(dict(steps=trace, deck_mode="fixed", terminal_reward=reward, failed=career in failed))
        return episodes

    def evaluate(self, model):
        """Exact expected reward and terminal-outcome MAE under the frozen policy."""
        probabilities = np.array([1.0])
        estimates = []
        for choices in self.options:
            pack, indices = model._pack_room(choices, "turn", generated=True)
            residual, cache = model._forward_room(model.params, 1, pack, card_indices=indices)
            estimates.append(model.critic_values(model.params, cache)[0])
            if len(choices) > 1:
                _, log_probs = core._distribution(residual, np.zeros(len(choices)))
                good = np.exp(log_probs[0])
                probabilities = np.convolve(probabilities, [1 - good, good])
        returns = (1.0 + 8.0 * np.arange(len(probabilities))[:, None] / self.actor_count + self.race_offsets)
        weights = probabilities[:, None] * self.best_of_three_p
        failure_rate = self.failures / self.careers
        reward = (1 - failure_rate) * np.sum(returns * weights) + failure_rate * self.failure_reward
        estimates = np.array(estimates)
        success_mae = np.mean(np.sum(np.abs(estimates[:, None, None] - returns) * weights, axis=(1, 2)))
        mae = (1 - failure_rate) * success_mae + failure_rate * np.abs(estimates - self.failure_reward).mean()
        return float(reward), float(mae)


def test_synthetic_sparse_reward_convergence(monkeypatch):
    env = SparseCareer()
    histories = {}
    for name, bundle in (("baseline", "0"), ("stabilized", "1")):
        monkeypatch.setenv("UMA_PPO_RL_STABILITY", bundle)
        model = env.initial_model()
        history = [env.evaluate(model)]
        norms = []
        for round_index in range(12):
            episodes = env.rollouts(model, round_index)
            assert sum(ep["failed"] for ep in episodes) == 3
            model, report = ppo.update(model, episodes, device="torch-cpu", epochs=2,
                                       batch_size=125, learning_rate=0.012, seed=590 + round_index,
                                       replay_after=False)
            json.dumps(report, allow_nan=False)
            history.append(env.evaluate(model))
            norms.append(report["grad_norm"])
        histories[name] = np.asarray(history)
        if bundle == "1":
            print("Phase C gradient norm pre/post max:",
                  max(norm["max"] for norm in norms), max(norm["max_after_clip"] for norm in norms))
        print(f"{name} expected reward / terminal-outcome critic MAE by round:")
        for index, (reward, mae) in enumerate(history):
            print(f"  {index:2d} {reward:9.6f} {mae:9.6f}")
        if bundle == "1":
            assert all(norm["samples"] > 0 and norm["max_after_clip"] <= 1.0 + 1e-5 for norm in norms)
            assert any(norm["clip_fraction"] > 0 for norm in norms)

    baseline, stabilized = histories["baseline"], histories["stabilized"]
    assert np.isfinite(baseline).all() and np.isfinite(stabilized).all()
    assert np.all(np.diff(stabilized[:, 0]) > 0)
    assert stabilized[-1, 0] > stabilized[0, 0] + 0.2
    assert stabilized[-1, 1] < baseline[-1, 1]
    assert stabilized[1:, 1].mean() < baseline[1:, 1].mean()
    assert np.diff(stabilized[:, 1]).std() < np.diff(baseline[:, 1]).std()
    print(f"critic MAE 12-round mean: {baseline[1:, 1].mean():.6f} / {stabilized[1:, 1].mean():.6f}")
    print(f"critic MAE change std: {np.diff(baseline[:, 1]).std():.6f} / {np.diff(stabilized[:, 1]).std():.6f}")
