"""Round 5B shop GRPO math, evaluation identity, and PPO integration."""

from collections import Counter
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import math
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import finetune_jc_ppo256 as finetune
import train_jc_ppo256 as train
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as torch_ppo
from practice_room.advisor import jc_shop_grpo as shop
from test_phase_a_ppo_opt import episode, model, simulated_float32, torch_threads


FLAGS = ("UMA_SHOP_GRPO_RLOO", "UMA_SHOP_GRPO_DROP_ZERO_SPREAD", "UMA_SHOP_GRPO_EVAL_DEDUP")
FINAL = core.KINDS.index("shop_final")
EQUAL_REWARDS = [1.25] * 4


@pytest.fixture(autouse=True)
def default_flags(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


def group(rewards, trace=()):
    scores = shop.compute_grpo_advantages(rewards, rloo=True)
    branches = [
        dict(branch_index=i, trace=trace, reward=reward, mean_raw_seconds=116 - reward,
             race_count=36, grpo_advantage=scores["advantages"][i], grpo_centered=scores["centered"][i])
        for i, reward in enumerate(rewards)
    ]
    return dict(scores, branches=branches)


def test_default_off_config_and_legacy_outputs(monkeypatch):
    config = shop.resolve_shop_grpo_config()
    assert config == shop.ShopGRPOConfig(False, False, False)
    with pytest.raises(FrozenInstanceError):
        config.rloo = True
    for value in ("1", " true ", "ON"):
        assert shop.resolve_shop_grpo_config(dict.fromkeys(FLAGS, value)) == shop.ShopGRPOConfig(True, True, True)
    assert shop.resolve_shop_grpo_config(dict(zip(FLAGS, ("0", "false", "garbage")))) == config

    rewards = [1.0, 2.0, 5.0, 8.0]
    centered = [-3.0, -2.0, 1.0, 4.0]
    std = math.sqrt(7.5)
    assert shop.compute_grpo_advantages(rewards) == dict(
        mean_reward=4.0, std_reward=std, centered=centered,
        advantages=[c / std for c in centered], normalized=True,
        baseline_mode="group_mean", exact_zero_spread=False,
    )
    trace = [{"kind": "shop_final", "choice": "exit"}]
    result = group(EQUAL_REWARDS, trace)
    expected = [
        dict(deck_mode="fixed", failed=False, terminal_reward=1.25,
             steps=[dict(trace[0], grpo_advantage=0.0)], grpo_actor_only=True,
             grpo_branch_index=i, grpo_advantage=0.0, grpo_centered=0.0,
             mean_raw_seconds=114.75, race_count=36)
        for i in range(4)
    ]
    assert shop.build_shop_grpo_ppo_episodes(result) == expected
    assert trace == [{"kind": "shop_final", "choice": "exit"}]
    monkeypatch.setenv(FLAGS[1], "on")
    assert shop.build_shop_grpo_ppo_episodes(result) == []
    assert shop.build_shop_grpo_ppo_episodes(dict(result, drop_zero_spread=False)) == expected
    assert shop.build_shop_grpo_ppo_episodes(result, drop_zero_spread=False) == expected
    with pytest.raises(ValueError, match="RLOO v1 prohibits intra-group std normalization"):
        shop.compute_grpo_advantages(rewards, rloo=True, normalize=True)


@pytest.mark.parametrize("k", [2, 4, 8])
def test_rloo_formula(k):
    rewards = [1.25, -3.0, 0.5, -2.25, 3.5, 7.0, -8.25, 1.75][:k]
    scores = shop.compute_grpo_advantages(rewards, rloo=True)
    centered = shop.compute_grpo_advantages(rewards, normalize=False)["advantages"]
    expected = [r - math.fsum(rewards[:i] + rewards[i + 1:]) / (k - 1) for i, r in enumerate(rewards)]
    assert scores["advantages"] == pytest.approx(expected, rel=0.0, abs=1e-14)
    assert scores["advantages"] == [k / (k - 1) * c for c in centered]
    assert scores["baseline_mode"] == "rloo"
    assert scores["normalized"] is False
    assert abs(math.fsum(scores["advantages"])) <= 1e-12
    assert all(map(math.isfinite, scores["advantages"]))


def test_exact_zero_spread_filter_and_group_diagnostics():
    trace = [{"kind": "shop_final", "choice": "exit"}]
    equal = group(EQUAL_REWARDS, trace)
    near = group([1.25, 1.25 + 1e-9, 1.25, 1.25], trace)
    assert equal["exact_zero_spread"] is True
    assert near["exact_zero_spread"] is False
    assert equal["advantages"] == [0.0] * 4
    assert abs(math.fsum(near["advantages"])) <= 1e-12
    assert shop.build_shop_grpo_ppo_episodes(equal, drop_zero_spread=True) == []
    kept = shop.build_shop_grpo_ppo_episodes(near, drop_zero_spread=True)
    assert len(kept) == 4
    assert all(ep["grpo_actor_only"] for ep in kept)
    assert [ep["grpo_advantage"] for ep in kept] == near["advantages"]
    dropped = {"shop_grpo_summary": {"dropped": True}}
    assert finetune.shop_grpo_batch_diagnostics([{}, dropped]) == dict(
        total_grpo_groups=1, dropped_zero_spread_groups=1, effective_group_ratio=0.0)
    assert finetune.shop_grpo_batch_diagnostics([dropped, {"shop_grpo_episodes": kept}]) == dict(
        total_grpo_groups=2, dropped_zero_spread_groups=1, effective_group_ratio=0.5)
    assert finetune.shop_grpo_batch_diagnostics([{}]) == {}


@pytest.fixture
def shop_rollout(monkeypatch):
    builds = [(101, 102, 103), (101, 102, 103), (101, 102, 104), (101, 102)]
    source = SimpleNamespace(pending=SimpleNamespace(kind="shop_final"), game=SimpleNamespace(rng=Random(42)))
    forks = []

    def fork(ep):
        i = len(forks)
        branch = deepcopy(ep)
        branch.game.skills = builds[i]
        branch.game.stats = [1200, 950, 1100, 700, 800]
        branch.game.skill_pt = 200
        branch.game.done = True
        forks.append((branch, branch.game.rng.getstate()))
        return branch

    def run(branch, *_args, **_kwargs):
        assert branch._shop_grpo_done is True
        assert core._room256_input_capture.get() is None
        skills = branch.game.skills
        trace = [dict(kind="shop_final", selected_id=0, choice="ignored"),
                 dict(kind="shop_final", choice=skills[1]),
                 *[dict(kind="shop_final", choice=skill) for skill in skills[2:]],
                 dict(kind="shop_final", choice="exit")]
        return trace, Counter(shop_final=len(trace)), None

    monkeypatch.setattr(shop.runner, "fork_episode", fork)
    monkeypatch.setattr(train, "run_career", run)
    return source, forks


@pytest.fixture
def native_domain(monkeypatch):
    timing = shop.timing
    stamp = ("japan_cup.exe", 4096, 3, 4, 5)
    assets = [stamp, (("master_sim.db", 1024, 6, 7, 8),), "community-patch"]

    class Native:
        def __str__(self):
            return assets[0][0]

        def stat(self):
            return SimpleNamespace(st_mtime_ns=assets[0][2])

    def export(game):
        return dict(display_stats=dict(zip(timing.STATS, game.stats)), aptitudes={"草地": "A", "中距离": "A", "前列": "A"},
                    rarity=3, fan_count=100, learned_skills=list(game.skills))

    def map_skills(game):
        return dict(skills=[{"id": skill, "level": 1} for skill in game.skills],
                    rows=[], catalog={"revision": getattr(game, "catalog", "pinned")})

    monkeypatch.setattr(timing, "NATIVE", Native())
    monkeypatch.setattr(timing, "require_timing_domain", lambda game: None)
    monkeypatch.setattr(timing, "is_finished_product", lambda game: game.done)
    monkeypatch.setattr(timing, "_settled", lambda game: game.done)
    monkeypatch.setattr(timing, "_assets", lambda: tuple(assets))
    monkeypatch.setattr(timing, "_export", export)
    monkeypatch.setattr(timing, "_map_skills", map_skills)
    return assets


@pytest.mark.parametrize("panel_blocks", [2, 4])
def test_native_dedup_keeps_all_branches_and_prefix(shop_rollout, native_domain, panel_blocks, monkeypatch):
    source, forks = shop_rollout
    calls = []

    def races(request, count):
        calls.append(request)
        raw = 118.0 - math.fsum(skill["id"] for skill in request["skills"]) / 100.0
        return [dict(seed=240001 + i, gate_number=i % 18 + 1, raw_seconds=raw, scaled_seconds=raw,
                     finish_order=1, finish_seconds=raw, activation_ids=[], skill_spans=[],
                     player_id=1, player_index=0, horse_number=i % 18 + 1, frame_number=1,
                     opponent_horse_numbers=[]) for i in range(count)]

    def simulate(request):
        metadata = dict(opponents_sha256="opponents", gate_schedule_sha256="gates", community_patch_sha256="patch")
        return dict(samples=races(request, 36), native_metadata=metadata, opponents=[],
                    data_sha256={}, coef=1), "binary"

    def multi_panel(request_bytes, *_identity):
        request = json.loads(request_bytes)
        return json.dumps(dict(runs=races(request, request["panel_blocks"] * 18)))

    monkeypatch.setattr(shop.timing, "_simulate", simulate)
    monkeypatch.setattr(shop, "_run_native_multi_panel", multi_panel)
    canonical_evaluator = shop.evaluate_multi_panel
    observer = Mock(wraps=canonical_evaluator)
    monkeypatch.setattr(shop, "evaluate_multi_panel", observer)
    monkeypatch.setattr(shop, "_NATIVE_EVALUATOR", observer)
    source_before = source.game.rng.getstate()
    no_dedup = shop.sample_shop_grpo(source, None, None, rloo=True, panel_blocks=panel_blocks)
    assert len(calls) == observer.call_count == 4
    assert no_dedup["eval_cache_hits"] == 0
    assert all(b.game.rng.getstate() == state for b, state in forks)
    calls.clear()
    forks.clear()
    observer.reset_mock()
    monkeypatch.setenv(FLAGS[0], "true")
    monkeypatch.setenv(FLAGS[2], "on")
    dedup = shop.sample_shop_grpo(source, None, None, panel_blocks=panel_blocks)
    assert len(calls) == observer.call_count == 3
    assert dedup["eval_dedup_enabled"] is True
    assert dedup["eval_total_branches"] == dedup["num_samples"] == 4
    assert dedup["eval_unique_builds"] == 3
    assert dedup["eval_cache_hits"] == 1
    assert source.game.rng.getstate() == source_before
    assert all(b.game.rng.getstate() == state for b, state in forks)
    assert dedup["branches"] == no_dedup["branches"]
    assert dedup["branches"][0]["learned_skills"] is not dedup["branches"][1]["learned_skills"]
    assert dedup["shared_prefix_len"] == 2
    assert dedup["shared_prefix_steps"] == 8
    assert dedup["total_shop_steps"] == 15
    assert dedup["shared_prefix_ratio"] == 8 / 15
    episodes = shop.build_shop_grpo_ppo_episodes(dedup)
    assert episodes == shop.build_shop_grpo_ppo_episodes(no_dedup)
    assert len(episodes) == 4
    for branch, actor in zip(dedup["branches"], episodes, strict=True):
        assert actor["steps"] == branch["trace"]
        assert actor["grpo_advantage"] == branch["grpo_advantage"]


def test_native_eval_key_changes_with_request_receipt_and_assets(native_domain, monkeypatch):
    game = SimpleNamespace(done=True, skills=(101,), stats=[1200, 950, 1100, 700, 800], skill_pt=200)
    key = shop._native_eval_key(game, panel_blocks=2)
    assert key != shop._native_eval_key(game, panel_blocks=4)
    for field, value in dict(skills=(102,), stats=[1201, 950, 1100, 700, 800],
                             skill_pt=201, catalog="new").items():
        assert key != shop._native_eval_key(SimpleNamespace(**(vars(game) | {field: value})), panel_blocks=2)
    with monkeypatch.context() as patch:
        patch.setattr(shop.timing, "SEEDS", (240111, *shop.timing.SEEDS[1:]))
        assert key != shop._native_eval_key(game, panel_blocks=2)
    with monkeypatch.context() as patch:
        patch.setattr(shop.timing, "GATE_DOMAIN_SEEDS", ("new-gates", shop.timing.GATE_DOMAIN_SEEDS[1]))
        assert key != shop._native_eval_key(game, panel_blocks=2)
    stamp = native_domain[0]
    for replacement in (("other.exe", *stamp[1:]), (*stamp[:2], 99, *stamp[3:])):
        native_domain[0] = replacement
        assert key != shop._native_eval_key(game, panel_blocks=2)
    native_domain[0] = stamp
    native_domain[2] = "new-patch"
    assert key != shop._native_eval_key(game, panel_blocks=2)
    game.done = False
    assert shop._native_eval_key(game, panel_blocks=2) is None


def mock_panel(game, *, panel_blocks):
    return dict(mean_raw_seconds=116.0, std_raw_seconds=0.0, race_count=18 * panel_blocks,
                panel_blocks=panel_blocks, learned_skills=list(game.skills), points_remaining=game.skill_pt)


def mock_key(game, *, panel_blocks):
    return shop.timing._json([panel_blocks, game.skills, game.stats, game.skill_pt])


@pytest.mark.parametrize("marked_stochastic", [False, True])
def test_stochastic_or_unmarked_evaluator_is_never_cached(shop_rollout, monkeypatch, marked_stochastic):
    source, forks = shop_rollout

    def stochastic(game, *, panel_blocks):
        return dict(mock_panel(game, panel_blocks=panel_blocks), mean_raw_seconds=116 + game.rng.random())

    evaluator = Mock(side_effect=stochastic)
    if marked_stochastic:
        evaluator._deterministic_dedup_key = mock_key
        evaluator._stochastic = True
    monkeypatch.setattr(shop, "evaluate_multi_panel", evaluator)
    result = shop.sample_shop_grpo(source, None, None, eval_dedup=True)
    assert evaluator.call_count == result["eval_unique_builds"] == 4
    assert result["eval_cache_hits"] == 0
    assert all(b.game.rng.getstate() != state for b, state in forks)


def test_mock_evaluator_requires_explicit_key_and_stable_rng(shop_rollout, monkeypatch):
    source, forks = shop_rollout
    evaluator = Mock(side_effect=mock_panel)
    evaluator._deterministic_dedup_key = mock_key
    monkeypatch.setattr(shop, "evaluate_multi_panel", evaluator)
    career_inputs = [object()]
    token = core._room256_input_capture.set(career_inputs)
    try:
        assert shop.sample_shop_grpo(source, None, None, eval_dedup=True)["eval_cache_hits"] == 1
        assert core._room256_input_capture.get() is career_inputs and len(career_inputs) == 1
    finally:
        core._room256_input_capture.reset(token)
    assert evaluator.call_count == 3
    forks.clear()

    def bad_panel(game, **kwargs):
        game.rng.random()
        return mock_panel(game, **kwargs)

    evaluator.side_effect = bad_panel
    with pytest.raises(RuntimeError, match="terminal evaluation changed the branch RNG"):
        shop.sample_shop_grpo(source, None, None, eval_dedup=True)
    forks.clear()

    def bad_key(game, **kwargs):
        game.rng.random()
        return mock_key(game, **kwargs)

    evaluator._deterministic_dedup_key = bad_key
    with pytest.raises(RuntimeError, match="evaluation key changed the branch RNG"):
        shop.sample_shop_grpo(source, None, None, eval_dedup=True)


@pytest.fixture(params=["numpy", "torch"])
def updater(request):
    if request.param == "torch":
        return lambda model, eps, **kw: torch_ppo.update(model, eps, device="torch-cpu", **kw)
    return core.update


def career_row(career):
    return dict(trace=[dict(step, sampled=True, policy_mode=train.POLICY_MODE) for step in career["steps"]],
                terminal_reward=career["terminal_reward"], failed=False, deck_mode="fixed",
                policy_mode=train.POLICY_MODE, action_selection="sample",
                decision_counts={"shop_final": len(career["steps"])}, job={"group": "FIXED"})


def test_torch_retains_grpo_behavior_from_collected_career(model, monkeypatch):
    simulated_float32(monkeypatch)
    career = episode(model, [(FINAL, 3)])
    packed, *_ = core._prepare(model, [career], 1.0, 0.95)
    row = dict(career_row(career), trace=core._Room256Collected([replace(packed[0], collected=True)]))
    # A live rollout's float32 value can differ from its archival CPU64 replay.
    live_trace = [dict(career["steps"][0], value=career["steps"][0]["value"] + 1e-6)]
    result = group([1.0, 2.0], live_trace)
    row["shop_grpo_episodes"] = shop.build_shop_grpo_ppo_episodes(result)
    episodes = finetune.ppo_episodes([career_row(career), row])
    prepared, *_ = core._prepare(model, episodes, 1.0, 0.95)
    assert [step.collected for step in prepared] == [False, True, True, True]
    assert [step.critic_weight for step in prepared] == [1.0, 1.0, 0.0, 0.0]
    _, report = torch_ppo.update(model, episodes, device="torch-cpu", epochs=1)
    assert report["old_policy_replay_steps"] == 1
    assert report["old_policy_reused_steps"] == 3


def test_drop_preserves_career_losses_and_updates(model, updater, monkeypatch):
    model = deep.add_bimodal_critic_heads(deep.add_aux_heads(model))
    career = episode(model, [(FINAL, 3), (FINAL, 2)])
    targets = np.full(8, 0.3)
    monkeypatch.setattr("practice_room.advisor.jc_aux_heads.extract_aux_targets", lambda row: targets)
    row = dict(career_row(career), terminal={})
    dropped = shop.build_shop_grpo_ppo_episodes(group(EQUAL_REWARDS, career["steps"]), drop_zero_spread=True)
    with_group = dict(row, shop_grpo_summary={"dropped": True}, shop_grpo_episodes=dropped)
    clean, included = finetune.ppo_episodes([row]), finetune.ppo_episodes([with_group])
    assert len(clean) == len(included) == 1
    np.testing.assert_array_equal(included[0]["aux_targets"], targets)
    kw = dict(epochs=2, persist_adam=True, fail_head_coef=0.25, cond_value_coef=0.5)
    baseline, report, state = updater(model, clean, **kw)
    filtered, observed, filtered_state = updater(model, included, **kw)
    for phase in ("before", "after"):
        for name in ("value_loss", "loss", "entropy", "old_kl"):
            assert report[phase][name] == observed[phase][name]
    assert report["bimodal_critic"] == observed["bimodal_critic"]
    assert report["phase_entropy"] == observed["phase_entropy"]
    for name in model.params:
        np.testing.assert_array_equal(filtered.params[name], baseline.params[name])
    for name in state:
        np.testing.assert_array_equal(filtered_state[name], state[name])


def test_empty_and_zero_actor_grpo_never_advance_adam(model, updater, monkeypatch):
    career = episode(model, [(FINAL, 1)])
    trained, report, state = updater(model, [career], epochs=1, persist_adam=True)
    # A forced career decision still supplies a real critic objective.
    assert sum(report["actor_samples"].values()) == 0
    assert state["adam_iteration"].item() == 1
    assert np.any(state["adam_first_value_w"] != 0)
    forced_trace = episode(trained, [(FINAL, 1)])["steps"]
    simulated_float32(monkeypatch)
    gradient = Mock(side_effect=AssertionError("empty GRPO should skip gradients"))
    monkeypatch.setattr(torch_ppo, "_gradients", gradient)
    dropped = shop.build_shop_grpo_ppo_episodes(group(EQUAL_REWARDS, forced_trace), drop_zero_spread=True)
    forced = shop.build_shop_grpo_ppo_episodes(group(EQUAL_REWARDS, forced_trace), drop_zero_spread=False)
    for episodes, count in [(dropped, 0), ([dict(forced[0], steps=[])], 0), (forced, 4)]:
        result, report, same_state = updater(trained, episodes, epochs=2, persist_adam=True, adam_state=state)
        assert report["steps"] == count
        assert report["kl_early_stop"]["minibatches_completed"] == 0
        assert sum(report["actor_samples"].values()) == 0
        assert result is trained
        for name in state:
            np.testing.assert_array_equal(same_state[name], state[name])
    gradient.assert_not_called()
