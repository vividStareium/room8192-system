"""Room256 FP64 auxiliary-head alignment and paired sparse-reward ablation."""

from collections import Counter
from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as finetune
from practice_room.advisor import jc_aux_heads as aux
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from practice_room.advisor import jc_rollout_inference as rollout
from test_phase_a_ppo_opt import model, options, tensor_factory, torch_threads
from test_phase_b_rollout_opt import config, request_for
from test_r3_phase_c_critic_popart import _adam_state


SETTINGS = dict(clip=0.2, entropy_coef=0.01, value_coef=0.5)
TARGET = np.linspace(-0.2, 0.7, aux.AUX_DIM)
CLIFF = -20.0


@pytest.fixture
def aux_model(model):
    rng = np.random.default_rng(15)
    model = deep.add_aux_heads(model)
    return model.with_params(dict(model.params) | {
        name: rng.normal(0, 0.05, model.params[name].shape) for name in deep._AUX_NAMES
    })


def _career(model, rng, widths, *, kind="turn", reward=0.5, **metadata):
    phase = core.KINDS.index(kind)
    trace = [core.decide_neural(model, kind, options(phase, width, rng, item_count=i % 3), rng=rng)
             for i, width in enumerate(widths)]
    return dict(steps=trace, terminal_reward=reward, failed=False, deck_mode="fixed") | metadata


def _mixed(model, *, seed=39):
    rng = np.random.default_rng(seed)
    grpo = _career(model, rng, (2, 3), kind="shop_final", grpo_actor_only=True, aux_targets=TARGET)
    for step, advantage in zip(grpo["steps"], (0.6, -0.6), strict=True):
        step["grpo_advantage"] = advantage
    return [
        _career(model, rng, (2, 3, 1, 2), aux_targets=TARGET),
        _career(model, rng, (2, 3), kind="event", aux_targets=-TARGET, reward=1.25),
        _career(model, rng, (3, 2), failed=True, reward=CLIFF, aux_targets=TARGET),
        _career(model, rng, (2, 3), truncated=True, reward=0.0, aux_targets=TARGET),
        _career(model, rng, (3, 2), kind="shop_final", aux_targets=None),
        grpo,
    ]


def _update_torch(model, episodes, **kwargs):
    return ppo.update(model, episodes, device="torch-cpu", **kwargs)


def _compare_arrays(actual, expected, atol):
    maximum = 0.0
    for name, array in expected.items():
        if atol == 0:
            assert actual[name].tobytes() == array.tobytes(), name
        else:
            np.testing.assert_allclose(actual[name], array, atol=atol, rtol=0, err_msg=name)
        maximum = max(maximum, float(np.max(np.abs(actual[name] - array), initial=0)))
    return maximum


def _numpy_gradients(model, steps, settings):
    grads = {name: np.zeros_like(value) for name, value in model.params.items()}
    stats, _, _ = core._batch(model, steps, grad=grads, **settings)
    return grads, stats


def _torch_gradients(model, steps, settings, *, fixed=True):
    tensor = tensor_factory(torch.float64)
    params = {k: tensor(v).requires_grad_() for k, v in model.params.items()}
    inputs = ppo._RoomInputs(torch, steps, tensor, torch.device("cpu"), "float64") if fixed else None
    if not fixed:
        steps = [replace(step, pack=(step.pack[0], *(a[step.card_indices] for a in step.pack[1:5]),
                                     *step.pack[5:]), card_indices=None)
                 if step.card_indices is not None else step for step in steps]
    losses = []
    ppo._gradients(torch, params, steps, tensor, settings, model.depth, 10, fixed=inputs,
                   batched_loss=True, loss_parts=losses)
    return {name: weight.grad.numpy() for name, weight in params.items()}, float(sum(losses))


@pytest.mark.parametrize("update", [core.update, _update_torch])
def test_legacy_checkpoint_and_disabled_aux_bit_exact(model, tmp_path, update, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    monkeypatch.setenv("UMA_PPO_AUX_COEF", "0.33")
    legacy_path = tmp_path / "legacy.npz"
    deep.save_model(model, legacy_path, adam_state=_adam_state(model, warm=True))
    legacy, warm = deep.load_model(legacy_path, with_adam=True)
    assert not legacy.has_aux
    episodes = _mixed(legacy)
    no_labels = [dict(ep, aux_targets=None) for ep in episodes]
    migrated, migrated_state = deep.add_aux_heads(legacy, warm)
    common = dict(epochs=2, batch_size=7, persist_adam=True)
    reference, expected_log, expected_adam = update(legacy, no_labels, adam_state=warm, **common)
    for initial, state, data, coef in (
        (legacy, warm, episodes, None),
        (migrated, migrated_state, episodes, 0.0),
        (migrated, migrated_state, no_labels, None),
    ):
        trained, report, adam = update(initial, data, adam_state=state, aux_coef=coef, **common)
        assert _compare_arrays(trained.params, reference.params, 0) == 0.0
        assert _compare_arrays(adam, expected_adam, 0) == 0.0
        for key in ("before", "after", "grad_norm", "kl_early_stop"):
            assert report[key] == expected_log[key]
        assert report["aux"] == dict(before=0.0, after=0.0, supervised_steps=0,
                                     aux_coef=0.33 if coef is None else 0.0)
        for name in deep._AUX_NAMES if initial.has_aux else ():
            assert not trained.params[name].any()
            assert not adam[f"adam_first_{name}"].any() and not adam[f"adam_second_{name}"].any()


def test_zero_init_and_inference_inputs(model, aux_model):
    migrated = deep.add_aux_heads(model)
    requests = [request_for(kind, width=width, n_items=3, compact=True)
                for kind, width in (("deck", 3), ("turn", 2), ("turn", 4), ("event", 3), ("shop_final", 1))]
    packed = [request for request, _ in requests]
    assert all(not hasattr(request, "aux_targets") and len(pack) == 9 for request, pack in requests)
    engines = [rollout.BatchedTorchEngine(policy, config()) for policy in (model, migrated, aux_model)]
    reference = engines[0].infer_batch(packed)[0]
    for policy, engine in zip((migrated, aux_model), engines[1:], strict=True):
        for request, pack in requests:
            arguments = dict(card_indices=request.card_indices)
            logits, cache = model._forward_room(model.params, request.phase, pack, **arguments)
            actual, actual_cache = policy._forward_room(policy.params, request.phase, pack, **arguments)
            assert actual.tobytes() == logits.tobytes()
            assert policy.critic_values(policy.params, actual_cache).tobytes() == model.critic_values(
                model.params, cache).tobytes()
        for (logits, value), (expected_logits, expected_value) in zip(
                engine.infer_batch(packed)[0], reference, strict=True):
            assert logits.tobytes() == expected_logits.tobytes()
            assert value == expected_value

    labelled = core._prepare(migrated, _mixed(migrated), 1.0, 0.95)[0]
    bare = [replace(step, aux_target=None) for step in labelled]
    for calc in (_numpy_gradients, _torch_gradients):
        expected, _ = calc(model, bare, SETTINGS)
        disabled, _ = calc(migrated, labelled, SETTINGS | {"aux_coef": 0.0})
        no_targets, _ = calc(migrated, bare, SETTINGS)
        assert _compare_arrays(disabled, expected, 0) == 0.0
        assert _compare_arrays(no_targets, expected, 0) == 0.0
        # With zero head weights, the head learns on the first update while
        # all shared policy/value gradients still match their legacy bytes.
        first, _ = calc(migrated, labelled, SETTINGS)
        assert _compare_arrays(first, expected, 0) == 0.0
        assert all(np.any(first[name]) for name in deep._AUX_NAMES)


def _terminal(*, raw_seconds=117.8, status="complete"):
    return dict(status=status, display_stats=[1670, 1190, 1520, 950, 1340],
                points_remaining=325, learned_skills=["skill-a", "skill-b", "skill-c"],
                mean_raw_seconds=raw_seconds)


def _rollout_row(career, terminal, **metadata):
    mode = finetune.train.POLICY_MODE
    return dict(trace=[dict(step, sampled=True, policy_mode=mode) for step in career["steps"]],
                terminal_reward=career["terminal_reward"], failed=career["failed"], deck_mode="fixed",
                policy_mode=mode, action_selection="sample", terminal=terminal,
                decision_counts=Counter(step["kind"] for step in career["steps"]),
                job={"group": "FIXED"}) | metadata


def test_trainer_extracts_only_completed_career_targets(aux_model):
    supervised, _, failed, truncated, unlabeled, grpo = _mixed(aux_model)
    terminal = _terminal()
    episodes = finetune.ppo_episodes([
        _rollout_row(supervised, terminal, shop_grpo_episodes=[grpo]),
        _rollout_row(failed, terminal),
        _rollout_row(truncated, {"status": "truncated"}),
        _rollout_row(unlabeled, None),
    ])
    expected = np.array([0.835, 0.595, 0.76, 0.475, 0.67, 0.13, 0.075, 0.18])
    extracted = aux.extract_aux_targets(terminal)
    np.testing.assert_allclose(extracted, expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(episodes[0]["aux_targets"], extracted)
    assert episodes[1]["grpo_actor_only"] and episodes[3]["truncated"]
    assert all(ep["aux_targets"] is None for ep in episodes[1:])
    steps = core._prepare(aux_model, episodes, 1.0, 0.95)[0]
    assert sum(step.aux_supervise for step in steps) == len(supervised["steps"])
    assert not any(step.aux_target is not None for step in steps[len(supervised["steps"]):])


@pytest.mark.parametrize("update", [core.update, _update_torch])
def test_excluded_rows_keep_resumed_heads_and_moments_frozen(aux_model, update):
    episodes = _mixed(aux_model)[2:]
    steps = core._prepare(aux_model, episodes, 1.0, 0.95)[0]
    assert all(step.aux_target is None for step in steps)
    # Defense at the loss boundary also masks stale labels on excluded rows.
    stale = [replace(step, aux_target=TARGET) if step.failed or step.truncated or not step.critic_weight
             else step for step in steps]
    for calc in (_numpy_gradients, _torch_gradients):
        grads, loss = calc(aux_model, stale, SETTINGS)
        expected, expected_loss = calc(aux_model, steps, SETTINGS)
        assert _compare_arrays(grads, expected, 0) == 0.0
        assert loss == expected_loss
        assert all(not grads[name].any() for name in deep._AUX_NAMES)
    warm = _adam_state(aux_model, warm=True)
    trained, report, adam = update(aux_model, episodes, epochs=2, batch_size=4, persist_adam=True, adam_state=warm)
    assert report["aux_loss"] == dict(before=0.0, after=0.0)
    assert report["aux"]["supervised_steps"] == 0
    assert adam["adam_iteration"].item() > warm["adam_iteration"].item()
    for name in deep._AUX_NAMES:
        np.testing.assert_array_equal(trained.params[name], aux_model.params[name])
        for moment in ("first", "second"):
            key = f"adam_{moment}_{name}"
            np.testing.assert_array_equal(adam[key], warm[key])


@pytest.mark.parametrize("split_policy", [True, False])
def test_fp64_aux_gradients_and_central_differences(aux_model, model, split_policy):
    if not split_policy:
        layout = dict(architecture=model.architecture, has_aux=True)
        rng = np.random.default_rng(11)
        aux_model = deep._model({name: rng.normal(0, 0.04, shape)
                                 for name, shape in deep._shapes(**layout).items()}, **layout)
    steps = [replace(step, advantage=0.0)
             for step in core._prepare(aux_model, _mixed(aux_model), 1.0, 0.95)[0]]
    # Only the auxiliary objective contributes, including to the shared trunks.
    settings = SETTINGS | dict(aux_coef=0.37, entropy_coef=0.0, value_coef=0.0)
    analytical, report = _numpy_gradients(aux_model, steps, settings)
    for fixed in (False, True):
        actual, loss = _torch_gradients(aux_model, steps, settings, fixed=fixed)
        _compare_arrays(actual, analytical, 1e-12)
        assert loss == pytest.approx(report["aux_loss"], abs=1e-12, rel=0)
    names = (*deep._AUX_NAMES, "trunk_w", "residual_1_w")
    if split_policy:
        names += ("critic_global_w", "critic_residual_w")
    for name in names:
        gradient = analytical[name]
        entries = np.argsort(np.abs(gradient), axis=None)[-3:]
        assert np.abs(gradient).max() > 1e-8, name
        for entry in entries:
            weight = aux_model.params[name].copy()
            epsilon = 1e-5
            losses = []
            for sign in (-1, 1):
                weight.flat[entry] = aux_model.params[name].flat[entry] + sign * epsilon
                trial = aux_model.with_params(dict(aux_model.params) | {name: weight.copy()})
                losses.append(core._batch(trial, steps, **settings)[0]["loss"])
            assert (losses[1] - losses[0]) / (2 * epsilon) == pytest.approx(
                gradient.flat[entry], abs=1e-6, rel=0), name


def _compare_report(expected, actual):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            _compare_report(expected[name], actual[name])
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-10, rel=0)
    else:
        assert actual == expected


def test_fp64_update_parity_padded_multi_epoch_resumed_adam(aux_model, monkeypatch, tmp_path):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    monkeypatch.setenv("UMA_PPO_AUX_COEF", "0.17")
    numpy_model = torch_model = aux_model
    numpy_state = torch_state = _adam_state(aux_model, warm=True)
    padded_groups = []
    original = ppo._microbatches

    def observe_padding(*args, **kwargs):
        for chunk, groups in original(*args, **kwargs):
            padded_groups.extend(len(buckets) for _, _, buckets in groups if len(buckets) > 1)
            yield chunk, groups

    monkeypatch.setattr(ppo, "_microbatches", observe_padding)
    for round_id in range(2):
        episodes = _mixed(numpy_model, seed=70 + round_id)
        settings = dict(epochs=3, batch_size=7, learning_rate=0.002, max_grad_norm=0.1,
                        target_kl=0.1, persist_adam=True, seed=50 + round_id)
        numpy_model, expected, numpy_state = core.update(numpy_model, episodes, adam_state=numpy_state, **settings)
        torch_model, actual, torch_state = _update_torch(
            torch_model, episodes, adam_state=torch_state, option_batch=10, **settings)
        assert numpy_state["adam_iteration"].item() == 3 + 6 * (round_id + 1)
        assert expected["grad_norm"]["clip_fraction"] > 0.0
        assert expected["aux"]["supervised_steps"] == 6 and expected["aux_coef"] == 0.17
        assert expected["aux_loss"]["before"] > 0.0 and expected["aux_loss"]["after"] > 0.0
        params_diff = _compare_arrays(torch_model.params, numpy_model.params, 1e-10)
        state_diff = _compare_arrays(torch_state, numpy_state, 1e-10)
        for key in ("before", "after", "aux", "aux_loss", "grad_norm", "kl_early_stop", "phase_entropy"):
            _compare_report(expected[key], actual[key])
        print(f"Resume {round_id + 1}: max parameter diff={params_diff:.3g}, max Adam diff={state_diff:.3g}")
        for backend, trained, state in (("numpy", numpy_model, numpy_state), ("torch", torch_model, torch_state)):
            checkpoint = tmp_path / f"{backend}-{round_id}.npz"
            deep.save_model(trained, checkpoint, adam_state=state)
            reloaded, restored = deep.load_model(checkpoint, with_adam=True)
            assert _compare_arrays(reloaded.params, trained.params, 0) == 0.0
            assert _compare_arrays(restored, state, 0) == 0.0
            if backend == "numpy":
                numpy_model, numpy_state = reloaded, restored
            else:
                torch_model, torch_state = reloaded, restored
    assert padded_groups


def test_collected_aux_before_uses_training_forward(aux_model, monkeypatch):
    # Exercise the accelerated collected-input path on a CPU-only machine.
    monkeypatch.setattr(ppo, "_resolved", lambda device: ppo.ResolvedDevice(
        "torch-cpu", "torch-cpu", 0, "simulated FP32", "float32"))
    episodes = _mixed(aux_model)
    packed = core._prepare(aux_model, episodes[:1], 1.0, 0.95)[0]
    collected = core._Room256Collected([replace(step, collected=True) for step in packed])
    updated, report = _update_torch(aux_model, [dict(episodes[0], steps=collected), *episodes[1:]],
                                    epochs=1, replay_after=False)
    prepared = core._prepare(aux_model, episodes, 1.0, 0.95)[0]
    expected = core._batch(aux_model, prepared, **SETTINGS)[0]["aux_loss"]
    assert updated is not aux_model
    assert report["old_policy_reused_steps"] == len(packed)
    assert report["aux"] == dict(before=pytest.approx(expected, abs=1e-8, rel=0), after=None,
                                 supervised_steps=6, aux_coef=0.1)
    assert report["after"] == {"replayed": False}


METRICS = ("failure_rate", "raw_reward", "critic_mae", "aux_mse", "approx_kl")


def _race_batch(policy, seed, count):
    rng = np.random.default_rng(seed)
    phase = core.KINDS.index("turn")
    episodes = []
    for _ in range(count):
        risky = rng.random() < 0.35
        hazard = rng.random()
        base_return = rng.uniform(0.2, 1.3)
        trace = []
        for index, width in enumerate((1, 2, 2)):
            choices = options(phase, width, rng, item_count=1)
            choices[0]["visible_state"]["global"][:2] = [-3.0 if risky else 3.0, index / 2]
            for option, choice in enumerate(choices):
                choice["features"][:3] = [float(risky), index / 2, float(option)]
            trace.append(core.decide_neural(policy, "turn", choices, rng=rng))
        boosts = sum(step["selected"] for step in trace)
        fail_prob = 0.35 + 0.125 * boosts if risky else 0.015 + 0.0425 * boosts
        failed = hazard < fail_prob
        reward = CLIFF if failed else base_return + 0.2 * boosts
        terminal = _terminal(raw_seconds=116.0 - reward)
        terminal["display_stats"][0] += 60 * boosts - 180 * risky
        terminal["display_stats"][1] += 160 * risky
        episodes.append(dict(steps=trace, terminal_reward=reward, failed=failed, deck_mode="fixed",
                             aux_targets=None if failed else aux.extract_aux_targets(terminal)))
    return episodes


def _held_out_metrics(policy, seed, approx_kl):
    episodes = _race_batch(policy, seed, 96)
    successful = [ep for ep in episodes if not ep["failed"]]
    labelled = core._prepare(policy, successful, 1.0, 0.95)[0]
    mse = core._batch(policy, labelled, aux_coef=1.0, **SETTINGS)[0]["aux_loss"]
    return dict(failure_rate=1 - len(successful) / len(episodes),
                raw_reward=float(np.mean([ep["terminal_reward"] for ep in episodes])),
                critic_mae=float(np.mean([abs(step["value"] - ep["terminal_reward"])
                                          for ep in episodes for step in ep["steps"]])),
                aux_mse=mse, approx_kl=float(np.mean(approx_kl)))


def _format_ci(values):
    # Two-sided Student t, df=2. The independent unit is one paired seed.
    half_width = 4.3026527297 * values.std(ddof=1) / math.sqrt(len(values))
    return f"{values.mean():+.7f} ± {half_width:.7f}"


def test_three_paired_seeds_twelve_rounds(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")
    results = {"aux_off": [], "aux_on": []}
    print("\nRoom256 sparse terminal rewards, 12 rounds and 96 held-out careers per seed and arm.")
    print("Aux MSE averages both heads over successful held-out steps. "
          "Approx KL averages each round's final PPO epoch.")
    print(f"{'seed':>4}  {'arm':>8} " + " ".join(f"{name:>13}" for name in METRICS))
    for seed in (101, 202, 303):
        init_rng, train_rng, shuffle_rng, held_out_rng = np.random.SeedSequence(seed).spawn(4)
        rng = np.random.default_rng(init_rng)
        shared = model.with_params({name: rng.normal(0, 0.03, value.shape)
                                    for name, value in model.params.items()})
        start = deep.add_aux_heads(shared)
        rollout_seeds = train_rng.generate_state(12)
        update_seeds = shuffle_rng.generate_state(12)
        held_out_seed = held_out_rng.generate_state(1)[0]
        for label, coef in (("aux_off", 0.0), ("aux_on", 0.1)):
            policy, adam = start, None
            approx_kl = []
            for data_seed, update_seed in zip(rollout_seeds, update_seeds, strict=True):
                episodes = _race_batch(policy, data_seed, 24)
                policy, report, adam = core.update(
                    policy, episodes, aux_coef=coef, seed=update_seed, epochs=2,
                    batch_size=24, learning_rate=0.004, pbrs_mode="off", fail_head_coef=0.0,
                    cond_value_coef=0.0, bimodal_blend_alpha=0.0, popart=False,
                    persist_adam=True, adam_state=adam, replay_after=False)
                json.dumps(report, allow_nan=False)
                assert report["pbrs"]["episodes_shaped"] == 0 and not policy.has_bimodal_critic
                approx_kl.append(report["kl_early_stop"]["last_epoch_approx_kl"])
            metrics = _held_out_metrics(policy, held_out_seed, approx_kl)
            values = [metrics[name] for name in METRICS]
            assert np.isfinite(values).all()
            results[label].append(values)
            print(f"{seed:4d}  {label:>8} " + " ".join(f"{value:13.7f}" for value in values))
        delta = np.subtract(results["aux_on"][-1], results["aux_off"][-1])
        print(f"{seed:4d}  {'on-off':>8} " + " ".join(f"{value:+13.7f}" for value in delta))
    off, on = (np.array(results[label]) for label in ("aux_off", "aux_on"))
    print("\nAcross seeds, mean ± 95% Student t CI (paired deltas use within-seed on-off).")
    print(f"{'metric':>13} {'aux_off':>27} {'aux_on':>27} {'on-off':>27}")
    for index, name in enumerate(METRICS):
        cells = [_format_ci(values[:, index]) for values in (off, on, on - off)]
        print(f"{name:>13} " + " ".join(f"{cell:>27}" for cell in cells))
