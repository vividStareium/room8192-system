"""Round 2 PBRS contracts, PPO parity, and controlled sparse-return experiments."""

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as finetune
from practice_room.advisor import features, jc_feature_expansion
from practice_room.advisor import jc_pbrs as pbrs
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from test_phase_a_ppo_opt import CPU, SETTINGS, episode, model, simulated_float32, tensor_factory, torch_threads
from test_phase_c_rl_stability import SparseCareer


TURN = core.KINDS.index("turn")
FINAL = core.KINDS.index("shop_final")
COEFS = {"deck": 0.03, "turn": 0.01, "shop_final": 0.02}


def global_row(turn=0.72, progress=0.8):
    row = np.zeros(len(features.GLOBAL_FIELDS))
    row[0], row[16], row[19] = turn, 1.5 * progress, 0.8 * progress
    row[29:34] = np.asarray([1850, 1700, 1700, 1600, 1350]) / 2000
    row[24:29] = row[29:34] * progress
    return row


def test_bounded_physics_potential_and_cosine_gate():
    assert len(features.GLOBAL_FIELDS) == 94
    row = global_row(progress=0.62)
    stamina = min(row[25] * 2000 / 950, 1.0)
    expected = (0.45 + 0.20 + 0.15) * 0.62 + 0.20 * stamina
    assert pbrs.state_potential(row, TURN) == pytest.approx(expected, abs=1e-15)
    legacy_caps = row.copy()
    legacy_caps[29:34] = 0.0
    assert pbrs.state_potential(legacy_caps, TURN) == pbrs.state_potential(row, TURN)

    game = SimpleNamespace(display_stats=row[24:29] * 2000, skills=(), race_results=())
    expanded = jc_feature_expansion.expand_global_row(game, row.tolist())
    assert len(expanded) == 104
    assert pbrs.state_potential(expanded, TURN) == pytest.approx(expected - 0.10 * 0.62, abs=1e-15)
    expanded[101:104] = [0.34, 1.2, 0.4]
    expected = 0.60 * 0.62 + 0.20 * 0.34 + 0.20 * (0.62 + 0.8) / 2
    assert pbrs.state_potential(expanded, TURN) == pytest.approx(expected, abs=1e-15)
    assert pbrs.state_potential(expanded, 0) == 0.0
    assert pbrs.state_potential(expanded, FINAL) == 0.0
    assert pbrs.state_potential(expanded, FINAL, phase_gate=False) == pytest.approx(expected)
    for empty in (None, [], [0.0] * 94, [0.0] * 104):
        assert pbrs.state_potential(empty, TURN) == 0.0

    def gate(turn):
        expanded[0] = turn
        return pbrs.state_potential(expanded, TURN) / expected

    assert [gate(t) for t in (0.85, 0.925, 1.0)] == pytest.approx([1.0, 0.5, 0.0], abs=1e-15)
    assert gate(0.85000001) == pytest.approx(1.0, abs=1e-12)
    assert gate(0.99999999) == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(94)
    for size in (94, 104):
        for vec in rng.uniform(-5, 5, size=(50, size)):
            assert 0.0 <= pbrs.state_potential(vec, TURN) <= 1.0


def test_archive_and_collected_potential_extraction():
    row = global_row()
    archive = [dict(kind="turn", options=[{}, {"visible_state": {"global": row}}]),
               dict(kind="shop_final", options=[{}])]
    collected = [SimpleNamespace(phase=TURN, pack=(None,) * 6 + (row[None],)),
                 SimpleNamespace(phase=FINAL, pack=(None,) * 6 + (row[None],))]
    phis = pbrs.episode_potentials(archive)
    assert phis.dtype == np.float64 and phis.shape == (2,)
    assert phis[0] > 0 and phis[1] == 0
    np.testing.assert_array_equal(pbrs.episode_potentials(collected, collected=True), phis)
    explicit = pbrs.episode_potentials(archive, explicit_potentials=np.array([0.25, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(explicit, [0.25, 1.0])
    assert explicit.dtype == np.float64
    for invalid in ([0.0], [0, math.inf], [0, math.nan], [-0.1, 0], [1.1, 0], [[0], [0]]):
        with pytest.raises(ValueError, match="potentials"):
            pbrs.episode_potentials(archive, explicit_potentials=invalid)


@pytest.mark.parametrize("gamma", [1.0, 0.99])
@pytest.mark.parametrize(("terminal_reward", "truncated"), [(1.25, False), (-20.0, False), (-20.0, True)])
def test_gae_telescoping_and_critic_consistency(gamma, terminal_reward, truncated):
    rewards = np.array([0.0, 0.0, 0.0, terminal_reward])
    values = np.array([0.5, 0.7, -0.03, 0.6])
    phis = np.array([0.31, 1.0, 0.0, 0.825])
    boundary_phi = phis[-1] if truncated else 0.0
    boot = 2.75
    opts = dict(gamma=gamma, gae_lambda=0.87, truncated=truncated, bootstrap_value=boot,
                phases=[TURN, TURN, TURN, FINAL])
    off_adv, off_targets, _ = pbrs.shape_episode_gae(rewards, values, None, config=pbrs.PBRSConfig(), **opts)
    for mode in ("critic_consistent", "learning"):
        config = pbrs.PBRSConfig(mode, 0.15)
        adv, targets, diag = pbrs.shape_episode_gae(rewards, values, phis, config=config, **opts)
        assert adv.dtype == targets.dtype == np.float64
        assert diag["truncated"] is truncated
        assert diag["phi_terminal"] == boundary_phi
        assert diag["telescope_error"] <= 1e-10
        unclipped = 0.15 * (gamma * np.r_[phis[1:], boundary_phi] - phis)
        assert diag["mean_abs_shaping"] == pytest.approx(abs(unclipped).mean(), abs=1e-15)
        if mode == "critic_consistent":
            np.testing.assert_allclose(adv, off_adv, rtol=0, atol=1e-10)
            np.testing.assert_allclose(targets, off_targets, rtol=0, atol=1e-10)
        else:
            assert adv[-1] - off_adv[-1] == pytest.approx(unclipped[-1], abs=1e-14)
            assert adv[1] - off_adv[1] == pytest.approx(
                np.dot(unclipped[1:], (gamma * opts["gae_lambda"]) ** np.arange(3)), abs=1e-14)
    assert off_targets[-1] == pytest.approx(terminal_reward + (gamma * boot if truncated else 0))


def test_explicit_truncation_boundary_and_unclipped_jumps():
    rewards = values = [0.0, 0.0, 0.0]
    config = pbrs.PBRSConfig("learning", 0.9)
    options = dict(gamma=0.99, gae_lambda=0.0, truncated=True, config=config, bootstrap_value=0.2)
    adv, _, diag = pbrs.shape_episode_gae(rewards, values, [0, 1, 0], terminal_phi=0.5, **options)
    np.testing.assert_allclose(adv, [.9 * .99, -.9, .99 * (.2 + .9 * .5)], rtol=0, atol=1e-15)
    assert diag["phi_terminal"] == 0.5 and diag["telescope_error"] <= 1e-10
    for phi in (-1.0, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError, match="terminal potential"):
            pbrs.shape_episode_gae(rewards, values, [0, 1, 0], terminal_phi=phi, **options)


@pytest.mark.parametrize("truncation", [None, "flag", "status"])
def test_full_ppo_critic_consistency_in_both_backends(model, truncation):
    rollout = episode(model, [(0, 2)] * 5 + [(TURN, 3), (TURN, 1), (FINAL, 4)])
    rollout["potentials"] = [0] * 5 + [0.3, 0.7, 0.4]
    if truncation:
        rollout.update(failed=True, terminal_reward=-20.0)
        if truncation == "flag":
            rollout.update(truncated=True, bootstrap_value=1.25)
        else:
            rollout["terminal"] = {"status": "truncated"}
    for updater, kwargs in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        kwargs.update(epochs=3, batch_size=5, learning_rate=6e-4)
        control, base = updater(model, [rollout], pbrs_mode="off", **kwargs)
        safe, shaped = updater(model, [rollout], pbrs_mode="critic_consistent", pbrs_beta=0.1, **kwargs)
        assert base["deck_credit_count"] == shaped["deck_credit_count"] == 5
        assert shaped["pbrs"]["episodes_shaped"] == 1
        assert shaped["pbrs"]["failure_rate"] == float(bool(truncation))
        assert shaped["pbrs"]["raw_terminal_reward_mean"] == rollout["terminal_reward"]
        assert shaped["pbrs"]["max_telescope_error"] <= 1e-10
        for name in control.params:
            np.testing.assert_allclose(safe.params[name], control.params[name], atol=1e-10, rtol=0, err_msg=name)
    steps, *_ = core._prepare(model, [rollout], 1.0, 0.95)
    boot = rollout.get("bootstrap_value", rollout["steps"][-1]["value"]) if truncation else 0.0
    assert steps[-1].target == pytest.approx(rollout["terminal_reward"] + boot)
    assert steps[0].advantage == pytest.approx(rollout["terminal_reward"] + boot - steps[0].old_value)
    learned, *_ = core._prepare(model, [rollout], 1.0, 0.95, pbrs_config=pbrs.PBRSConfig("learning", 0.1))
    assert learned[0].advantage - steps[0].advantage == pytest.approx(0.04 if truncation else 0)


def test_gated_shop_final_has_no_negative_kickback():
    model = core.initialize()
    rng = np.random.default_rng(5)
    row = global_row(turn=0.96, progress=0.8)
    choices = [dict(id=str(i), choice=i, features=[0.0] * core.v3.FEATURE_DIM, cards=[],
                    visible_state={"global": row.tolist(), "items": []}) for i in range(2)]
    rollout = dict(steps=[core.decide_neural(model, phase, choices, rng=rng) for phase in ("turn", "shop_final")],
                   terminal_reward=0.02, failed=False, deck_mode="fixed")
    ungated, gated = [core.update(model, [rollout], epochs=1, pbrs_mode="learning", pbrs_beta=0.15,
                                 pbrs_phase_gate=gate)[1]["pbrs"] for gate in (False, True)]
    assert ungated["shop_final_sign_flip_rate"] == 1.0
    assert gated["shop_final_sign_flip_rate"] == 0.0
    assert ungated["shop_final_steps"] == gated["shop_final_steps"] == 1
    assert 0.0 < gated["mean_abs_shaping"] < ungated["mean_abs_shaping"]
    assert max(row["max_telescope_error"] for row in (ungated, gated)) <= 1e-10


def test_grpo_is_excluded_from_pbrs(model):
    rollout = episode(model, [(FINAL, 3), (FINAL, 2)])
    rollout.update(grpo_actor_only=True, potentials=[math.nan], truncated=True)
    for step, score in zip(rollout["steps"], (0.8, -1.5), strict=True):
        step["grpo_advantage"] = score
    steps, *_, diagnostics = core._prepare(model, [rollout], 0.99, 0.95,
                                          pbrs_config=pbrs.PBRSConfig("learning", 0.15))
    assert [s.advantage for s in steps] == [0.8, -1.5]
    assert all(s.critic_weight == 0.0 for s in steps)
    assert diagnostics["episodes_shaped"] == diagnostics["shop_final_steps"] == 0
    for updater, kwargs in ((core.update, {}), (ppo.update, {"device": "torch-cpu"})):
        off, _ = updater(model, [rollout], pbrs_mode="off", epochs=1, **kwargs)
        learned, report = updater(model, [rollout], pbrs_mode="learning", epochs=1, **kwargs)
        assert report["pbrs"]["episodes_shaped"] == 0
        for name in off.params:
            np.testing.assert_array_equal(off.params[name], learned.params[name])


def test_best_of_three_raw_ranking_is_invariant(monkeypatch):
    rows = []
    for seed, seconds in enumerate((92, None, 89, 90)):
        terminal = {"status": "eliminated"} if seconds is None else {
            "status": "ok", "samples": [seconds] * 36, "mean_raw_seconds": seconds,
        }
        rows.append(dict(job=dict(group="OPEN", seed=seed, policy_seed=100 + seed), deck_mode="open",
                         seed=seed, policy_seed=100 + seed, terminal=terminal, failed=seconds is None,
                         terminal_reward=finetune.train.reward(terminal)))
    expected = finetune.best_of_three_rewards(rows)
    for mode in ("off", "critic_consistent", "learning"):
        monkeypatch.setenv("UMA_PPO_PBRS_MODE", mode)
        monkeypatch.setenv("UMA_PPO_PBRS_BETA", "0.15")
        assert finetune.best_of_three_rewards(rows) == expected
    assert expected[1] < expected[0] < expected[3] < expected[2]


def test_pbrs_environment_and_validation():
    assert pbrs.resolve_pbrs_config({}) == pbrs.PBRSConfig("off", 0.0, True)
    env = {"UMA_PPO_PBRS_MODE": "learning", "UMA_PPO_PBRS_COEF": "0.12", "UMA_PPO_PBRS_PHASE_GATE": "0"}
    assert pbrs.resolve_pbrs_config(env) == pbrs.PBRSConfig("learning", 0.12, False)
    env["UMA_PPO_PBRS_BETA"] = "0.09"
    assert pbrs.resolve_pbrs_config(env).beta == 0.09
    assert pbrs.resolve_pbrs_config(env, pbrs_mode="critic_consistent", pbrs_beta=0, pbrs_phase_gate=True
                                    ) == pbrs.PBRSConfig("critic_consistent", 0, True)
    assert pbrs.resolve_pbrs_config({"UMA_PPO_PBRS_MODE": "learning"}).beta == 0.10
    for kwargs in ({"mode": "adaptive"}, {"beta": -0.1}, {"beta": math.inf}, {"beta": math.nan},
                   {"phase_gate": 1}, {"gate_start": 1.0}, {"gate_start": 0.0}):
        with pytest.raises(ValueError):
            pbrs.PBRSConfig(**kwargs)
    with pytest.raises(ValueError, match="phase_gate"):
        pbrs.resolve_pbrs_config({"UMA_PPO_PBRS_PHASE_GATE": "2"})


@pytest.mark.parametrize("schedule_type", ["linear", "cosine"])
def test_pbrs_schedule_roundtrip(schedule_type):
    schedule = pbrs.PBRSSchedule(0.15, 0.0, 4, schedule_type=schedule_type)
    for i in range(5):
        fraction = i / 4
        weight = fraction if schedule_type == "linear" else (1 - math.cos(math.pi * fraction)) / 2
        expected = 0.15 * (1 - weight)
        assert schedule.current_beta() == pytest.approx(expected, abs=1e-15)
        assert schedule.current_beta() == schedule.current_beta()
        metadata = json.loads(json.dumps({"pbrs_schedule": schedule.to_dict()}))
        restored = pbrs.PBRSSchedule.from_dict(metadata["pbrs_schedule"])
        assert restored.to_dict() == schedule.to_dict()
        assert restored.step_round() == schedule.step_round()
    assert schedule.current_beta() == schedule.step_round() == 0.0


def test_schedule_does_not_change_checkpoint_parameter_layout_or_adam_clocks(model, monkeypatch):
    simulated_float32(monkeypatch)
    schedule = pbrs.PBRSSchedule(0.15, 0.0, 10)
    schedule.step_round()
    rollout = episode(model, [(TURN, 3), (TURN, 1), (FINAL, 2)])
    rollout["potentials"] = [0.3, 0.6, 0.0]
    args = dict(device="cuda", epochs=2, batch_size=3, persist_adam=True)
    off, _, off_adam = ppo.update(model, [rollout], pbrs_mode="off", **args)
    active, _, active_adam = ppo.update(model, [rollout], pbrs_mode="learning",
                                        pbrs_beta=schedule.current_beta(), **args)
    assert schedule.current_round == 1
    assert {k: v.shape for k, v in active.params.items()} == {k: v.shape for k, v in off.params.items()}
    assert {k: v.shape for k, v in active_adam.items()} == {k: v.shape for k, v in off_adam.items()}
    clocks = [name for name in off_adam if "time" in name or name == "adam_iteration"]
    assert "adam_iteration" in clocks and len(clocks) > 1
    for name in clocks:
        np.testing.assert_array_equal(active_adam[name], off_adam[name])


@pytest.mark.parametrize("spec", ['{"deck": 0.03, "turn": 0.01, "shop_final": 0.02}',
                                  "deck=0.03,turn=0.01,shop_final=0.02"])
def test_phase_entropy_environment(spec):
    env = {"UMA_PPO_PHASE_ENTROPY_COEFS": spec}
    assert core._resolve_phase_entropy_coefs(env) == COEFS
    assert core._resolve_phase_entropy_coefs(env, phase_entropy_coefs={"turn": 0}) == {"turn": 0.0}


@pytest.mark.parametrize("spec", ["unknown=0.1", "deck=-0.2", "turn=nan", "turn=inf", "turn=0,turn=1",
                                  '{"turn": true}', '{"shop_final": -0.1}', '{"deck": 0.2, "deck": 0.3}'])
def test_invalid_phase_entropy_configuration(spec):
    with pytest.raises(ValueError):
        core._resolve_phase_entropy_coefs({"UMA_PPO_PHASE_ENTROPY_COEFS": spec})


@pytest.mark.parametrize("width", [1, 2, 5, 20])
def test_uniform_entropy_is_normalized_and_forced_options_do_not_train_actor(model, width):
    model = model.with_params(dict(model.params, heads=np.zeros_like(model.params["heads"])))
    rollout = episode(model, [(TURN, width)])
    steps, *_ = core._prepare(model, [rollout], 1.0, 0.95)
    settings = SETTINGS | dict(phase_ent=core._phase_entropy_vector(0.01, COEFS),
                               phase_entropy=True, value_coef=0.0)
    grad = {name: np.zeros_like(weight) for name, weight in model.params.items()}
    stats, counts, active = core._batch(model, steps, grad=grad, **settings)
    collected, collected_counts = core._collected_before(steps, **settings)
    np.testing.assert_array_equal(counts, collected_counts)
    assert collected == stats
    row = stats["phase_entropy"]["turn"]
    if width == 1:
        assert row == dict(count=0, forced_count=1, mean_entropy=0.0, mean_normalized_entropy=0.0,
                           mean_n_opts=0.0, entropy_coef=0.01)
        assert stats["policy_loss"] == stats["entropy"] == stats["loss"] == 0.0
        assert not active.any() and not grad["heads"].any()
    else:
        assert row["mean_normalized_entropy"] == pytest.approx(1.0, abs=1e-15)
        assert row["mean_entropy"] == pytest.approx(math.log(width))
        assert (row["count"], row["forced_count"], row["mean_n_opts"]) == (1, 0, width)
        assert stats["policy_loss"] - stats["loss"] == pytest.approx(COEFS["turn"] * math.log(width))


@pytest.mark.parametrize("use_fixed", [False, True])
def test_torch_padded_forced_rows_have_zero_policy_entropy_and_gradient(model, use_fixed):
    rollout = episode(model, [(TURN, 1), (TURN, 4)])
    steps, *_ = core._prepare(model, [rollout], 1.0, 0.95)
    forced, wide = replace(steps[0], advantage=1e6), steps[1]
    tensor = tensor_factory(torch.float64)
    phase_ent = core._phase_entropy_vector(0.01, {"turn": 0.3})
    settings = SETTINGS | {"phase_ent": phase_ent, "value_coef": 0.0}

    def objective(group, logits, *, padded=False):
        width = len(logits) // len(group)
        residual = tensor(logits).requires_grad_()
        hidden = torch.zeros((len(logits), 1), dtype=torch.float64, requires_grad=True)
        params = dict(value_w=tensor([1.0]), value_bias=tensor([0.0]))
        mask = tensor([[1, 0, 0, 0], [1, 1, 1, 1]]) if padded else None
        fixed = ppo._RoomInputs(torch, group, tensor, CPU, "float64") if use_fixed else None
        activity = [[] for _ in core.KINDS]
        loss = ppo._group_loss(
            torch, params, group, width, TURN, hidden, residual, tensor, settings, len(group), 1, activity,
            fixed=fixed, ids=None if fixed is None else fixed.ids(group),
            widths=((1, 1), (4, 1)) if padded else None, mask=mask,
            sizes=None if mask is None else mask.sum(dim=1))
        loss.backward()
        return loss.item(), residual.grad, activity[TURN]

    forced_loss, grad, activity = objective([forced], [20.0])
    assert forced_loss == 0.0 and grad is None and not activity
    logits = [0.1, -0.2, 0.7, 0.3]
    wide_loss, wide_grad, wide_activity = objective([wide], logits)
    padded_loss, padded_grad, padded_activity = objective([forced, wide], [20.0] * 4 + logits, padded=True)
    assert padded_loss == wide_loss
    assert torch.count_nonzero(padded_grad[:4]) == 0
    torch.testing.assert_close(padded_grad[4:], wide_grad, atol=0, rtol=0)
    assert padded_activity == wide_activity == [1]


def test_weighted_phase_entropy_cpu_torch_parity_and_fixed_learning_rate(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_KL_ADAPTIVE_LR", "1")
    phases = [(0, 2)] * 5 + [(TURN, 1), (TURN, 4), (2, 3), (FINAL, 3), (FINAL, 1)]
    rollouts = [episode(model, phases, seed=seed) for seed in (2, 19)]
    lr = 7e-4
    rates = []
    numpy_adam = core._adam
    torch_change = ppo._adam_change

    def numpy_rate(model, steps, rng, rate, *args):
        rates.append(rate)
        return numpy_adam(model, steps, rng, rate, *args)

    def torch_rate(weight, grad, first, second, scratch, rate, time, chunk_size):
        rates.append(rate)
        return torch_change(weight, grad, first, second, scratch, rate, time, chunk_size)

    monkeypatch.setattr(core, "_adam", numpy_rate)
    monkeypatch.setattr(ppo, "_adam_change", torch_rate)
    opts = dict(phase_entropy_coefs=COEFS, entropy_coef=0.04, learning_rate=lr,
                epochs=3, batch_size=9, target_kl=1.0)
    numpy_model, np_stats = core.update(model, rollouts, **opts)
    torch_model, torch_stats = ppo.update(model, rollouts, device="torch-cpu", **opts)
    assert rates and set(rates) == {lr}
    assert np_stats["kl_early_stop"]["minibatches_completed"] == torch_stats["kl_early_stop"]["minibatches_completed"] == 9
    for stage in ("before", "after"):
        assert torch_stats[stage] == pytest.approx(np_stats[stage], abs=1e-10, rel=0)
        rows = np_stats["phase_entropy"][stage]
        for kind in core.KINDS:
            assert rows[kind]["entropy_coef"] == COEFS.get(kind, opts["entropy_coef"])
            assert torch_stats["phase_entropy"][stage][kind] == pytest.approx(rows[kind], abs=1e-10, rel=0)
    for name in numpy_model.params:
        np.testing.assert_allclose(numpy_model.params[name], torch_model.params[name], atol=1e-10, rtol=0,
                                   err_msg=name)


def _pbrs_sparse_rollouts(model, seed, career_count):
    scenario_rng = np.random.default_rng(seed)
    failed = set(scenario_rng.choice(career_count, 3 * career_count // 20, replace=False))
    lengths = scenario_rng.integers(20, 26, size=career_count)
    race_noise = scenario_rng.choice(SparseCareer.race_offsets, size=(career_count, 3)).max(axis=1)
    policy_rng = np.random.default_rng(seed + 1)
    draws = policy_rng.random((career_count, 25))
    templates = {}
    episodes = []
    for career, length in enumerate(lengths):
        recovery = career in failed
        widths = {2: 2, 7: 2, 12: 3, 17: 2, length - 1: 2}
        phases = ("deck",) * 5 + ("turn",) * (length - 6) + ("shop_final",)
        trace = []
        good_actions = 0
        for step, kind in enumerate(phases):
            width = widths.get(step, 1)
            key = (length, step, good_actions, recovery)
            if key not in templates:
                options = SparseCareer.choices(step, width, recovery=recovery)
                if kind == "deck":
                    del options[0]["visible_state"]
                else:
                    progress = good_actions / len(widths)
                    row = np.pad(global_row(turn=step / length, progress=progress), (0, 10))
                    row[101:] = (min(row[25] * 2000 / 950, 1.0), progress, progress)
                    options[0]["visible_state"]["global"] = row.tolist()
                if kind == "shop_final":
                    for option in options:
                        option["decision_features"] = [0.0] * deep.CONTEXT_DIM
                templates[key] = core._decide_room(model, kind, options, rng=policy_rng)
            record = templates[key]
            if width > 1:
                draw = float(draws[career, step])
                logs = record["log_probs"]
                selected = core._draw_index(np.asarray(logs), draw)
                record = dict(record, draw=draw, selected=selected, selected_id=str(selected), logp=logs[selected])
                good_actions += selected == 0
            trace.append(record)
        reward = (SparseCareer.failure_reward if recovery
                  else float(1.0 + 8.0 * good_actions / len(widths) + race_noise[career]))
        episodes.append(dict(steps=trace, deck_mode="open", terminal_reward=reward, failed=recovery))
    return episodes


def _pbrs_raw_policy_metrics(model):
    # Reuse one held-out scenario and draw set at the start and end of training.
    episodes = _pbrs_sparse_rollouts(model, seed=9718, career_count=100)
    rewards = [episode["terminal_reward"] for episode in episodes]
    errors = [abs(step["value"] - reward)
              for episode, reward in zip(episodes, rewards, strict=True) for step in episode["steps"]]
    return float(np.mean(rewards)), float(np.mean(errors))


def test_pbrs_five_group_ab_convergence_benchmark(monkeypatch, capsys):
    for suffix in ("ADV_NORM", "ADV_CLIP", "MAX_GRAD_NORM", "VALUE_LOSS", "HUBER_DELTA", "VALUE_CLIP", "TARGET_KL"):
        monkeypatch.delenv(f"UMA_PPO_{suffix}", raising=False)
    monkeypatch.setenv("UMA_PPO_RL_STABILITY", "1")

    normalize = core._normalize_advantages

    def checked_advantages(steps, enabled, clip):
        assert np.isfinite([step.advantage for step in steps]).all()
        report = normalize(steps, enabled, clip)
        assert report["normalized"]
        assert np.isfinite([step.advantage for step in steps]).all()
        return report

    monkeypatch.setattr(core, "_normalize_advantages", checked_advantages)

    groups = (
        ("control_off", "off", 0.0),
        ("safety_critic_consistent", "critic_consistent", 0.10),
        ("learning_b005", "learning", 0.05),
        ("learning_b010", "learning", 0.10),
        ("learning_b015", "learning", 0.15),
    )
    initial_model = SparseCareer.initial_model()
    raw_reward_start, initial_critic_mae = _pbrs_raw_policy_metrics(initial_model)
    assert np.isfinite([raw_reward_start, initial_critic_mae]).all()
    summary = {}
    for name, mode, beta in groups:
        model = initial_model
        diagnostics = []
        for round_index in range(10):
            episodes = _pbrs_sparse_rollouts(model, seed=3491 + round_index, career_count=20)
            model, report = ppo.update(
                model, episodes, device="torch-cpu", gamma=0.99, epochs=2, batch_size=125,
                learning_rate=0.012, seed=590 + round_index, phase_entropy_coefs=COEFS,
                pbrs_mode=mode, pbrs_beta=beta, pbrs_phase_gate=True,
            )
            for param_name, weight in model.params.items():
                assert np.isfinite(weight).all(), (name, round_index, param_name)
            json.dumps(report, allow_nan=False)
            assert report["value_loss_type"] == "huber"
            assert report["grad_norm"]["samples"] > 0
            assert report["grad_norm"]["max_after_clip"] <= 1.0 + 1e-5
            diag = report["pbrs"]
            assert diag["episodes_shaped"] == (0 if mode == "off" else len(episodes))
            if mode != "off":
                assert diag["mean_abs_shaping"] > 0.0
            assert diag["max_telescope_error"] <= 1e-10, (name, round_index)
            assert diag["shop_final_steps"] == len(episodes)
            assert diag["shop_final_sign_flip_rate"] == 0.0, (name, round_index)
            assert diag["failure_rate"] == 0.15
            diagnostics.append(diag)

        raw_reward_end, final_critic_mae = _pbrs_raw_policy_metrics(model)
        assert np.isfinite([raw_reward_end, final_critic_mae]).all()
        entropy = report["phase_entropy"]["after"]
        assert all(entropy[phase]["count"] > 0 for phase in COEFS)
        summary[name] = dict(
            final_critic_mae=final_critic_mae, raw_reward_end=raw_reward_end,
            shop_final_sign_flip_rate=max(row["shop_final_sign_flip_rate"] for row in diagnostics),
            failure_rate=float(np.mean([row["failure_rate"] for row in diagnostics])),
            max_telescope_error=max(row["max_telescope_error"] for row in diagnostics),
            entropy={phase: entropy[phase]["mean_normalized_entropy"] for phase in COEFS},
        )

    with capsys.disabled():
        print("\nPBRS benchmark: 10 training rounds, 20 careers per round, 100 held-out careers")
        print("Group                     final_critic_mae  raw_reward_start -> end  "
              "shop_final_sign_flip_rate  failure_rate  max_telescope_error  mean_normalized_entropy (deck/turn/shop_final)")
        for name, row in summary.items():
            entropy = "/".join(f"{row['entropy'][phase]:.6f}" for phase in COEFS)
            print(f"{name:25} {row['final_critic_mae']:16.6f}  "
                  f"{raw_reward_start:15.6f} -> {row['raw_reward_end']:.6f}  "
                  f"{row['shop_final_sign_flip_rate']:25.6f}  {row['failure_rate']:12.2%}  "
                  f"{row['max_telescope_error']:19.3e}  {entropy}")

    control = summary["control_off"]
    safety = summary["safety_critic_consistent"]
    for metric in ("final_critic_mae", "raw_reward_end"):
        assert safety[metric] == pytest.approx(control[metric], abs=1e-10, rel=0)
