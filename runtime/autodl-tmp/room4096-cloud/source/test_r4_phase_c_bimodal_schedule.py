"""Round 4C schedule, critic supervision, and frozen rollout/PPO integration."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import gzip
import json
import math
from unittest.mock import Mock

import numpy as np
import pytest

import finetune_jc_ppo256 as fine
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as torch_ppo
from practice_room.advisor import jc_rollout_inference as rollout
from practice_room.advisor.jc_bimodal_schedule import (
    BimodalAlphaSchedule, base_rate_brier, resolve_bimodal_schedule_config,
)
from test_phase_a_ppo_opt import model, options, torch_threads
from test_phase_b_rollout_opt import config, ipc_context
from test_r4_phase_a_delta_ipc import test_pinned_legacy_shas_and_trainer_asts as check_legacy_pins


PASS = dict(fail_brier=0.12, base_rate_brier=0.20, v_mixture_mae=1.0, v_old_mae=2.0,
            v_mixture_mean_bias=0.1, v_old_mean_bias=-0.15, eval_raw_reward=-1.0, ref_raw_reward=-1.0,
            eval_failure_rate=0.2, ref_failure_rate=0.2, calibration_ece=0.05)
NEUTRAL = dict(PASS, fail_brier=0.19)
DEGRADED = dict(PASS, eval_failure_rate=0.25)
TURN = core.KINDS.index("turn")
CHECKPOINT = "a" * 64


def test_warmup_pass_streak_neutral_and_alpha_cap():
    schedule = BimodalAlphaSchedule()
    for _ in range(5):
        decision = schedule.evaluate_round(PASS)
        assert (decision["action"], decision["next_alpha"], decision["reasons"]) == ("warmup", 0.0, [])
    for _ in range(2):
        assert schedule.evaluate_round(PASS)["action"] == "pass"
    assert schedule.evaluate_round(NEUTRAL)["action"] == "hold"
    assert schedule.consecutive_passes == schedule.consecutive_degradations == 0
    for i in range(1, 31):
        decision = schedule.evaluate_round(PASS)
        assert schedule.alpha == min(0.5, round(0.05 * (i // 3), 10))
        assert (decision["action"] == "advance") == (i % 3 == 0)
    assert schedule.evaluate_round(PASS)["next_alpha"] == 0.5
    assert BimodalAlphaSchedule(alpha_max=0.8, allow_high_alpha=True).alpha_max == 0.8
    with pytest.raises(ValueError, match="alpha_max"):
        BimodalAlphaSchedule(alpha_max=0.8)


def test_rollback_consecutive_degradation_cooldown_and_safety_freeze():
    schedule = BimodalAlphaSchedule(alpha=0.25, rounds_observed=8)
    assert schedule.evaluate_round(DEGRADED)["action"] == "degraded"
    assert schedule.alpha == 0.25
    schedule.evaluate_round(NEUTRAL)
    assert schedule.consecutive_degradations == 0
    assert schedule.evaluate_round(DEGRADED)["action"] == "degraded"
    assert schedule.evaluate_round(DEGRADED)["action"] == "rollback"
    assert (schedule.alpha, schedule.cooldown_remaining) == (0.15, 5)
    for expected in range(4, -1, -1):
        assert schedule.evaluate_round(PASS)["action"] == "cooldown"
        assert schedule.cooldown_remaining == expected
        assert schedule.alpha == 0.15 and schedule.consecutive_passes == 0
    assert schedule.evaluate_round(PASS)["action"] == "pass"
    invalid = dict(PASS, v_mixture_mean_bias=float("nan"))
    assert schedule.evaluate_round(invalid)["reasons"] == ["non_finite:v_mixture_mean_bias"]
    assert (schedule.alpha, schedule.cooldown_remaining) == (0.05, 5)
    assert schedule.evaluate_round(dict(PASS, calibration_ece=math.inf))["action"] == "rollback"
    assert (schedule.alpha, schedule.cooldown_remaining) == (0.0, 5)
    assert schedule.evaluate_round(invalid)["action"] == "cooldown"
    assert schedule.cooldown_remaining == 5


@pytest.mark.parametrize(("metrics", "action", "reason"), [
    (dict(PASS, v_mixture_mean_bias=1.0), "degraded", "mean_bias"),
    (dict(PASS, v_mixture_mean_bias=1.0, v_old_mean_bias=-0.6), "pass", None),
    (dict(PASS, eval_raw_reward=-1.01), "degraded", "raw_reward"),
    (dict(PASS, v_mixture_mae=2.1), "degraded", "mixture_mae"),
    (dict(PASS, fail_brier=0.21), "degraded", "fail_brier"),
    (dict(PASS, paired_ci_passed=False), "hold", "paired_ci"),
])
def test_gate_reasons(metrics, action, reason):
    schedule = BimodalAlphaSchedule(rounds_observed=5)
    row = schedule.evaluate_round(metrics)
    assert row["action"] == action
    assert row["reasons"] == ([] if reason is None else [reason])


def test_training_base_rate_configuration_and_checkpoint_round_trip():
    assert base_rate_brier([0, 1, 1, 1], 0.25) == 0.4375
    assert base_rate_brier([0, 1, 1, 1], 0.25) != base_rate_brier([0, 1, 1, 1], 0.75)
    assert resolve_bimodal_schedule_config({}) is None
    cfg = resolve_bimodal_schedule_config({
        "UMA_PPO_BIMODAL_SCHEDULE": "1", "UMA_PPO_BIMODAL_SCHEDULE_MAX_OBJECTIVE_REGRESSION": "0.2",
    })
    assert (cfg.alpha, cfg.alpha_max, cfg.max_objective_regression) == (0.0, 0.5, 0.2)
    with pytest.raises(ValueError):
        resolve_bimodal_schedule_config({"UMA_PPO_BIMODAL_SCHEDULE": "on"})
    schedule = BimodalAlphaSchedule(alpha=0.20, rounds_observed=5, history_limit=2)
    for round_id in (1, 2, 3):
        schedule.alpha_for_round(round_id)
        schedule.mark_round_finished(round_id)
        schedule.step_after_round(PASS, round_id=round_id)
    assert schedule.alpha == 0.25 and [row["round_id"] for row in schedule.history] == [2, 3]
    schedule.evaluate_round(DEGRADED)
    schedule.evaluate_round(DEGRADED)
    schedule.alpha_for_round(4)
    state = json.loads(json.dumps(schedule.to_dict(), allow_nan=False))
    restored = BimodalAlphaSchedule.from_dict(state)
    assert restored.to_dict() == state
    assert restored.frozen_round_id == 4
    for patch in ({"schema_version": "other"}, {"alpha": math.nan}, {"alpha_max": 0.8},
                  {"cooldown_remaining": -1}, {"consecutive_passes": 1.5}, {"active_round_alpha": 0.2},
                  {"history": [{"unexpected": "field"}]}):
        with pytest.raises(ValueError):
            BimodalAlphaSchedule.from_dict(state | patch)
    restored.mark_round_finished(4)
    assert restored.step_after_round(PASS, round_id=4) == {
        **restored.history[-1], "action": "cooldown",
    }


def _model_with_heads(model):
    bimodal = deep.add_bimodal_critic_heads(model)
    return bimodal.with_params(bimodal.params | {"v_ok_b": np.array([1.25]), "v_fail_b": np.array([-12.5])})


def _episode(policy, reward, rng, *, alpha, width=2, choices=None):
    if choices is None:
        choices = options(TURN, width, rng, item_count=0)
    step = core.decide_neural(policy, "turn", choices, rng=rng, blend_alpha=alpha)
    return dict(steps=[step], terminal_reward=reward, failed=reward < 0,
                deck_mode="fixed", blend_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.0, 0.25])
def test_truncation_excluded_from_bce_conditional_targets_and_calibration(model, alpha):
    policy = _model_with_heads(model)
    rng = np.random.default_rng(22)
    completed = [_episode(policy, reward, rng, alpha=alpha, width=1) for reward in (0.8, -20.0)]
    truncated = _episode(policy, -90.0, rng, alpha=alpha, width=1)
    truncated["terminal"] = {"status": "truncated"}
    prepared = core._prepare(policy, completed + [truncated], 1.0, 1.0)[0]
    assert (prepared[-1].truncated, prepared[-1].real_failure, prepared[-1].bimodal_supervise) == (True, False, False)
    assert core._critic_subset_counts(prepared) == (1, 1)
    settings = dict(epochs=1, fail_head_coef=0.25, cond_value_coef=0.5, value_coef=0.0,
                    bimodal_blend_alpha=alpha, replay_after=False, option_batch=32)
    results = []
    for update, opts in ((core.update, {}), (torch_ppo.update, {"device": "torch-cpu"})):
        kwargs = settings if opts else {k: v for k, v in settings.items() if k != "option_batch"}
        clean_policy, clean = update(policy, completed, **opts, **kwargs)
        trained, report = update(policy, completed + [truncated], **opts, **kwargs)
        assert report["failed_episodes"] == 1
        assert report["pbrs"]["failure_rate"] == 0.5
        critic = dict(report["bimodal_critic"])
        assert critic.pop("truncated_excluded_steps") == 1
        assert clean["bimodal_critic"]["truncated_excluded_steps"] == 0
        assert critic == pytest.approx({k: v for k, v in clean["bimodal_critic"].items()
                                        if k != "truncated_excluded_steps"}, abs=1e-12, rel=0)
        assert critic["frozen_alpha"] == alpha and critic["actual_fail_rate"] == 0.5
        assert 0.0 <= critic["fail_calibration_ece"] <= 1.0
        for name in core._BIMODAL_PARAMS:
            np.testing.assert_allclose(trained.params[name], clean_policy.params[name], atol=1e-12, rtol=0)
        assert all(not np.array_equal(trained.params[name], policy.params[name])
                   for name in ("fail_w", "v_ok_b", "v_fail_b"))
        results.append(critic)
        if alpha:
            only_truncated, _ = update(policy, [dict(truncated, truncated=True)], **opts,
                                       **(kwargs | {"value_coef": 0.5}))
            for name in core._BIMODAL_PARAMS:
                np.testing.assert_array_equal(only_truncated.params[name], policy.params[name])
    assert results[0] == pytest.approx(results[1], abs=1e-12, rel=0)


def test_frozen_alpha_through_persistent_server_worker_archive_and_ppo(model, ipc_context, monkeypatch):
    policy = _model_with_heads(model)
    schedule = BimodalAlphaSchedule(rounds_observed=5, pass_streak_required=1, step_up=0.25)
    base = config(record_blend_alpha=True, deterministic=True, audit_episode_id=25)
    choices = options(TURN, 2, np.random.default_rng(42), item_count=0)
    job = dict(seed=25, policy_seed=32, group="FIXED")

    def play(_job, encoder, _space, checksum):
        with rollout.episode_scope(job["seed"]):
            record = core._decide_room(encoder, "turn", deepcopy(choices), rng=np.random.default_rng(43))
        return dict(trace=[record], terminal_reward=0.5, failed=False, terminal={"status": "ok"},
                    deck_mode="fixed", action_selection="sample", policy_mode=fine.train.POLICY_MODE,
                    decision_counts={"turn": 1})

    monkeypatch.setattr(fine, "fixed_play", play)
    monkeypatch.setattr(fine, "WORKER", (None, None, deep.RoomInputEncoder(policy.architecture), CHECKPOINT),
                        raising=False)
    # Run an actual persistent server and pipe. The test drives the worker in
    # this process so no native simulator/assets are needed for the career.
    monkeypatch.setattr(fine, "ProcessPoolExecutor", Mock())
    with fine.PersistentRolloutPool() as pool, ExitStack() as stack:
        pool.configure(({}, None, "", None, CHECKPOINT, None, {}, policy.architecture, False, None),
                       worker_count=1, worker_concurrency=1, mp_context=ipc_context)
        for round_id, expected_alpha in ((1, 0.0), (2, 0.25)):
            alpha = schedule.alpha_for_round(round_id)
            assert alpha == schedule.alpha_for_round(round_id) == expected_alpha
            with pytest.raises(ValueError, match="PPO must finish"):
                schedule.step_after_round(PASS, round_id=round_id)
            with pytest.raises(ValueError, match="active round"):
                schedule.alpha_for_round(round_id + 1)
            with pytest.raises(ValueError, match="does not match"):
                schedule.step_after_round(PASS, round_id=round_id + 1)
            cfg = replace(base, blend_alpha=alpha)
            server, _, _ = pool.begin_round(policy, cfg, checkpoint_sha=CHECKPOINT, round_id=round_id)
            with pytest.raises(RuntimeError, match="release the previous"):
                server.activate_round(policy, replace(cfg, blend_alpha=0.5),
                                      checkpoint_sha=CHECKPOINT, round_id=round_id + 1)
            with pytest.raises(ValueError, match="only change when activating a drained round"):
                server.config = replace(cfg, blend_alpha=0.5)
            if round_id == 1:
                client = rollout.RolloutInferenceClient.attach(server.worker_endpoint(), close_others=False)
                stack.callback(client.close)
            else:
                client.rebind(round_id, CHECKPOINT)
            with rollout.use_client(client):
                archive = fine.worker_play(job, rollout_blend_alpha=alpha)
            row = json.loads(gzip.decompress(archive))
            fine._restore_room256_trace(row["trace"])
            episodes = fine.ppo_episodes([row])
            step = core._prepare(policy, episodes, 1.0, 0.95, rollout_blend_alpha=alpha)[0][0]
            direct = core._decide_room(policy, "turn", deepcopy(choices), rng=np.random.default_rng(43),
                                       blend_alpha=alpha)["value"]
            legacy_record = core._decide_room(model, "turn", deepcopy(choices), rng=np.random.default_rng(43))
            assert row["blend_alpha"] == episodes[0]["blend_alpha"] == server.telemetry()["blend_alpha"] == alpha
            assert server.telemetry()["fp64_audit_requests"] == 1
            assert step.old_value == direct
            assert step.advantage == 0.5 - step.old_value
            if alpha == 0.0:
                assert abs(step.old_value - legacy_record["value"]) == 0.0
            else:
                assert step.old_value != legacy_record["value"]
            for update, kwargs in ((core.update, {}), (torch_ppo.update, {"device": "torch-cpu"})):
                trained, stats = update(policy, episodes, epochs=1, bimodal_blend_alpha=alpha, **kwargs)
                if alpha == 0.0:
                    untagged = {key: val for key, val in episodes[0].items() if key != "blend_alpha"}
                    legacy, _ = update(model, [untagged], epochs=1, **kwargs)
                    assert max(np.max(np.abs(legacy.params[k] - trained.params[k])) for k in legacy.params) == 0.0
                else:
                    assert stats["bimodal_critic"]["frozen_alpha"] == alpha
                with pytest.raises(ValueError, match="alpha must remain frozen for the entire round"):
                    update(policy, [dict(episodes[0], blend_alpha=alpha + 0.01)], bimodal_blend_alpha=alpha,
                           **kwargs)
            pool.end_round()
            assert server.telemetry()["round_drained"]
            assert schedule.alpha == alpha
            schedule.mark_round_finished(round_id)
            schedule.step_after_round(PASS, round_id=round_id)
        assert schedule.alpha == 0.5


def _race_cohort(policy, seed, count, fail_count, alpha):
    rng = np.random.default_rng(seed)
    outcomes = [True] * fail_count + [False] * (count - fail_count)
    rng.shuffle(outcomes)
    episodes = []
    for failed in outcomes:
        choices = options(TURN, 2, rng, item_count=0)
        choices[0]["visible_state"]["global"][0] = 3.0 if failed else -3.0
        episodes.append(_episode(policy, -20.0 if failed else rng.uniform(0.2, 1.5), rng,
                                 alpha=alpha, choices=choices))
    return episodes


def test_finetune_freezes_alpha_and_seals_paired_holdout_decisions(model, tmp_path, monkeypatch):
    checkpoint = tmp_path / "seed.npz"
    deep.save_model(_model_with_heads(model), checkpoint)
    schedule = BimodalAlphaSchedule(rounds_observed=5, pass_streak_required=1)
    monkeypatch.setattr(fine.jc_bimodal_schedule, "resolve_bimodal_schedule_config", lambda: schedule)
    monkeypatch.setattr(fine, "bimodal_calibration_metrics", lambda *_args, **_kwargs: PASS)
    monkeypatch.setenv("ROOM256_GPU_ROLLOUT", "0")
    seen = {}

    def collect(jobs, path, frozen, workers, output, *, _rollout_config, _rollout_model=None, **_):
        alpha = _rollout_config.blend_alpha
        assert _rollout_config.record_blend_alpha
        if output.name.startswith("calibration"):
            assert schedule.active_round_finished
            key = (output.parent.name, output.name)
        else:
            key = output.name
            if key.startswith("batch"):
                assert not schedule.active_round_finished
        seen[key] = (alpha, {job["seed"] for job in jobs})
        policy = _rollout_model if _rollout_model is not None else fine.load_checkpoint(path, model.architecture)
        rows = []
        for index, job in enumerate(jobs):
            rng = np.random.default_rng(job["policy_seed"])
            opened = job["group"] == "OPEN"
            episode = _episode(policy, -20.0 if index % 2 else 1.0, rng, alpha=alpha)
            trace = episode["steps"]
            if opened:
                trace[:0] = [core.decide_neural(policy, "deck", options(core._DECK_PHASE, 2, rng),
                                               rng=rng, blend_alpha=alpha) for _ in range(5)]
            terminal = dict(status="failed" if episode["failed"] else "ok",
                            mean_raw_seconds=None if episode["failed"] else 92.0,
                            gates_sha256=fine.train.timing.GATE_SHA,
                            samples=[dict(seed=seed, gate=1) for seed in fine.train.timing.SEEDS])
            deck = job.get("deck", ())
            rows.append(dict(job=job, seed=job["seed"], policy_seed=job["policy_seed"],
                             opening=dict(seed=job["seed"], deck=deck), deck=deck, player_seconds=0.0,
                             deck_mode="open" if opened else "fixed", trace=trace, blend_alpha=alpha,
                             decision_counts=dict(turn=1, **({"deck": 5} if opened else {})),
                             action_selection="sample", policy_mode=fine.train.POLICY_MODE,
                             terminal=terminal, terminal_reward=episode["terminal_reward"], failed=episode["failed"]))
        return rows, dict(blend_alpha=alpha, checkpoint_sha256=fine.checkpoint_sha(path))

    monkeypatch.setattr(fine, "collect", collect)
    # Exercise the real trainer, PPO updates and checkpoint receipts with
    # controlled career collection so the test needs no native race runner.
    output = tmp_path / "run"
    args = fine.arguments(["--checkpoint", str(checkpoint), "--output-dir", str(output), "--batches", "2",
                           "--episodes-per-batch", "2", "--validation-seeds", "1", "--workers", "1"])
    report = fine.run(args)
    assert report["status"] == "completed"
    for batch, alpha in ((1, 0.0), (2, 0.05)):
        name = f"batch-{batch:04d}"
        receipt = json.loads((output / name / "update.json").read_text(encoding="utf-8"))
        assert receipt["ppo"]["bimodal_critic"]["frozen_alpha"] == alpha
        assert receipt["bimodal_alpha_schedule"]["decision"]["frozen_alpha"] == alpha
        assert seen[name][0] == seen[(name, "calibration-reference")][0] == seen[(name, "calibration-evaluation")][0]
        assert seen[(name, "calibration-reference")][1] == seen[(name, "calibration-evaluation")][1]
        assert seen[name][1].isdisjoint(seen[(name, "calibration-evaluation")][1])
    assert seen[("batch-0001", "calibration-evaluation")][1].isdisjoint(
        seen[("batch-0002", "calibration-evaluation")][1])
    assert BimodalAlphaSchedule.from_dict(report["bimodal_alpha_schedule"]).alpha == 0.10


def test_fourteen_round_independent_calibration_and_recovery(model):
    policy = deep.add_bimodal_critic_heads(model)
    params = {name: weight.copy() for name, weight in policy.params.items()}
    # The simulator supplies a pre-race hazard signal. Its terminals remain
    # held out, and the classifier and conditional heads start at zero.
    params["critic_global_w"][0, :] = 1.0
    params["value_bias"][:] = 22.0
    policy = policy.with_params(params)
    schedule = BimodalAlphaSchedule(warmup_rounds=3, pass_streak_required=2, step_up=0.05,
                                    fail_streak_required=2, step_down=0.10, cooldown_rounds=3,
                                    alpha_max=0.5)
    decisions = []
    print("\nround frozen_alpha    brier base_brier v_old_mae v_mix_mae mix_bias action     next_alpha")
    for round_id in range(1, 15):
        alpha = schedule.alpha_for_round(round_id)
        training = _race_cohort(policy, 1000 + round_id, 16, 8, alpha)
        trained, report = core.update(policy, training, epochs=4, batch_size=4, learning_rate=0.018,
                                      seed=4000 + round_id, value_loss_type="huber", value_clip=0.025, fail_head_coef=0.25,
                                      cond_value_coef=0.5, bimodal_blend_alpha=alpha)
        assert report["bimodal_critic"]["frozen_alpha"] == alpha
        assert all(episode["blend_alpha"] == alpha for episode in training)
        evaluation = _race_cohort(trained, 9000 + round_id, 25, 10, alpha)
        reference = _race_cohort(policy, 9000 + round_id, 25, 10, alpha)
        metrics = fine.bimodal_calibration_metrics(trained, training, evaluation, reference, alpha=alpha)
        assert metrics["train_failure_base_rate"] == 0.5
        assert metrics["base_rate_brier"] == 0.25
        assert metrics["eval_failure_rate"] == 0.4
        if round_id in (8, 9):
            metrics["fail_brier"] = metrics["base_rate_brier"] + 0.1
        schedule.mark_round_finished(round_id)
        decision = schedule.step_after_round(metrics, round_id=round_id)
        decisions.append(decision)
        print(f'{round_id:5} {alpha:12.2f} {metrics["fail_brier"]:8.5f} {metrics["base_rate_brier"]:10.5f} '
              f'{metrics["v_old_mae"]:9.4f} {metrics["v_mixture_mae"]:9.4f} '
              f'{metrics["v_mixture_mean_bias"]:8.4f} {decision["action"]:10} {schedule.alpha:10.2f}')
        policy = trained
    assert [row["action"] for row in decisions] == [
        "warmup", "warmup", "warmup", "pass", "advance", "pass", "advance",
        "degraded", "rollback", "cooldown", "cooldown", "cooldown", "pass", "advance",
    ]
    assert decisions[2]["reasons"] == []
    assert decisions[8]["frozen_alpha"] == 0.10 and decisions[8]["next_alpha"] == 0.0
    assert decisions[-1]["next_alpha"] == 0.05
    check_legacy_pins()
