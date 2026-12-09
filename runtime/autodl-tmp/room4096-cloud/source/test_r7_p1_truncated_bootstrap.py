"""CPU regressions for the PPO technical truncation boundary."""

import json

import numpy as np
import pytest

import finetune_jc_ppo256 as finetune
from practice_room.advisor import jc_pbrs as pbrs
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_torch as ppo
from test_phase_a_ppo_opt import episode, model, torch_threads


TURN = core.KINDS.index("turn")
SHOP_FINAL = core.KINDS.index("shop_final")
OPENING = [(core._DECK_PHASE, 2)] * core.OPEN_DECK_STEPS


@pytest.mark.parametrize("phases", [[(TURN, 2)], OPENING + [(TURN, 3), (SHOP_FINAL, 2)]],
                         ids=["single-step", "open-deck"])
@pytest.mark.parametrize("explicit_bootstrap", [True, False], ids=["explicit", "fallback"])
def test_technical_truncated_pure_bootstrap(model, phases, explicit_bootstrap):
    rollout = episode(model, phases)
    rollout.update(truncated=True, technical_truncated=True, terminal_reward=-20.0,
                   failed=True, potentials=[0.0] * (len(phases) - 1) + [0.625])
    for index, record in enumerate(rollout["steps"], start=1):
        record["value"] = index / 8
    if rollout["deck_mode"] == "open":
        rollout["steps"][-1]["fork_baseline"] = 0.5
    last_value = rollout["steps"][-1]["value"]
    if explicit_bootstrap:
        rollout["bootstrap_value"] = 1.25
    boot = rollout.get("bootstrap_value", last_value)

    raw, forks, deck_credits, *_ = core._prepare(model, [rollout], 1.0, 0.95)
    assert raw[-1].target == pytest.approx(boot, abs=1e-12, rel=0)
    assert raw[-1].advantage == pytest.approx(boot - last_value, abs=1e-12, rel=0)
    if rollout["deck_mode"] == "open":
        assert deck_credits == core.OPEN_DECK_STEPS
        # Each sampled deck decision receives deck_return minus its old value.
        assert all(step.advantage == boot - step.old_value for step in raw[:deck_credits])
        assert not forks[0]["applied"]

    for mode in ("critic_consistent", "learning"):
        shaped, *_, diagnostics = core._prepare(
            model, [rollout], 1.0, 0.95, pbrs_config=pbrs.PBRSConfig(mode, 0.125))
        assert diagnostics["episodes_shaped"] == 1
        assert diagnostics["max_telescope_error"] <= 1e-10
        assert shaped[-1].target == raw[-1].target
        assert shaped[-1].advantage == raw[-1].advantage
        if mode == "critic_consistent":
            assert [(step.target, step.advantage) for step in shaped] == [
                (step.target, step.advantage) for step in raw]


@pytest.mark.parametrize(("truncated", "flag", "message"), [
    (True, 1, "technical_truncated must be a bool"),
    (True, 0, "technical_truncated must be a bool"),
    (False, True, "technical_truncated=True requires truncated=True"),
])
def test_technical_truncated_rejects_invalid_flags(model, truncated, flag, message):
    rollout = dict(episode(model, [(TURN, 2)]), truncated=truncated, technical_truncated=flag)
    with pytest.raises(ValueError, match=message):
        core._prepare(model, [rollout], 1.0, 0.95)


@pytest.mark.parametrize("metadata", [{}, {"technical_truncated": False}, {"technical_truncated": None}],
                         ids=["omitted", "explicit-false", "none"])
def test_legacy_truncated_preserves_r2_contract(model, metadata):
    rollout = episode(model, OPENING + [(TURN, 2)])
    rollout.update(truncated=True, terminal={"status": "truncated"}, failed=True,
                   terminal_reward=-20.0, bootstrap_value=1.25, **metadata)
    steps, _, deck_credits, *_ = core._prepare(model, [rollout], 1.0, 0.95)
    expected = -20.0 + 1.25
    assert steps[-1].target == pytest.approx(expected, abs=1e-12, rel=0)
    assert steps[-1].advantage == expected - steps[-1].old_value
    assert deck_credits == core.OPEN_DECK_STEPS
    assert all(step.advantage == expected - step.old_value for step in steps[:deck_credits])

    for failed, reward in ((False, 0.625), (True, -20.0)):
        complete = dict(rollout, truncated=False, failed=failed, terminal_reward=reward)
        complete.pop("terminal")
        steps, _, deck_credits, failures, *_ = core._prepare(model, [complete], 1.0, 0.95)
        rewards = np.zeros(len(steps))
        rewards[-1] = reward
        values = [record["value"] for record in complete["steps"]]
        advantages, targets = core.gae(rewards, values, gamma=1.0, gae_lambda=0.95)
        advantages[:deck_credits] = reward - np.asarray(values[:deck_credits])
        assert failures == int(failed)
        assert np.asarray([step.target for step in steps]).tobytes() == targets.tobytes()
        assert np.asarray([step.advantage for step in steps]).tobytes() == advantages.tobytes()


def test_ppo_episodes_sets_technical_truncated(model):
    mode = finetune.train.POLICY_MODE
    trace = [dict(step, sampled=True, policy_mode=mode) for step in episode(model, [(TURN, 2)])["steps"]]
    row = dict(trace=trace, terminal_reward=-20.0, failed=True, deck_mode="fixed",
               policy_mode=mode, action_selection="sample", terminal={"status": "truncated"},
               decision_counts={"turn": 1}, job={"group": "FIXED"})
    completed = dict(row, terminal={"status": "ok"}, terminal_reward=0.625, failed=False)
    failed = dict(row, terminal={"status": "eliminated"})
    inferred, opted_out, null_flag, by_flag, explicit, *finished = finetune.ppo_episodes([
        row, dict(row, technical_truncated=False), dict(row, technical_truncated=None),
        dict(row, terminal=None, truncated=True),
        dict(row, terminal=None, truncated=True, technical_truncated=True), completed, failed,
    ])
    assert all(ep["truncated"] is True for ep in (inferred, opted_out, null_flag, by_flag, explicit))
    assert all(ep["technical_truncated"] is True for ep in (inferred, null_flag, explicit))
    assert opted_out["technical_truncated"] is False
    assert "technical_truncated" not in by_flag
    assert all("technical_truncated" not in ep and "truncated" not in ep for ep in finished)
    with pytest.raises(ValueError, match="technical_truncated must be a bool"):
        finetune.ppo_episodes([dict(row, technical_truncated=1)])
    with pytest.raises(ValueError, match="technical_truncated=True requires truncated=True"):
        finetune.ppo_episodes([dict(completed, technical_truncated=True)])


@pytest.mark.parametrize("mode", ["critic_consistent", "learning"])
def test_technical_truncated_pbrs_and_dual_backend_parity(model, mode):
    rollout = episode(model, OPENING + [(TURN, 3), (SHOP_FINAL, 2)])
    rollout.update(truncated=True, technical_truncated=True, terminal_reward=-20.0,
                   failed=True, bootstrap_value=1.25, potentials=[0.0] * len(OPENING) + [0.25, 0.625])
    settings = dict(epochs=1, batch_size=len(rollout["steps"]), pbrs_mode=mode, pbrs_beta=0.125)
    numpy_model, numpy_report = core.update(model, [rollout], **settings)
    torch_model, torch_report = ppo.update(model, [rollout], device="torch-cpu", **settings)
    for report in (numpy_report, torch_report):
        json.dumps(report, allow_nan=False)
        assert report["pbrs"]["episodes_shaped"] == 1
        assert report["pbrs"]["mean_abs_shaping"] > 0.0
        assert report["pbrs"]["max_telescope_error"] <= 1e-10
    max_abs_diff = 0.0
    updated = False
    for name, expected in numpy_model.params.items():
        actual = torch_model.params[name]
        assert actual.dtype == expected.dtype == np.float64
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        max_abs_diff = max(max_abs_diff, float(np.max(np.abs(actual - expected), initial=0)))
        updated |= not np.array_equal(expected, model.params[name])
    assert updated
    assert max_abs_diff < 1e-12
