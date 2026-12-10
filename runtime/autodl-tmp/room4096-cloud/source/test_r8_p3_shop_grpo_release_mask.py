"""CPU gates for pinned Shop GRPO and shared-prefix PPO credit."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import train_jc_ppo256 as train
from practice_room.advisor import jc_ppo256 as core, jc_ppo_torch as torch_ppo, jc_shop_grpo as shop
from practice_room.japan_cup import jc_candidate_bridge as bridge, jc_release_assets as assets
from practice_room.japan_cup import jc_training_release as release, timing
from test_phase_a_ppo_opt import episode, model, tensor_factory, torch_threads
from test_r7_p2_reference_stamp_cache import GATES, write_json


SKILL = 210291
SCALING = dict(skill_id=SKILL, detail=1, slot=1, scenario_data_kind=11001, jp_table="Skill.Test")
TABLES = bridge.jp_tables


@pytest.fixture(autouse=True)
def clean_release_environment(monkeypatch):
    monkeypatch.setattr(release, "_worker_release", None)
    for name in (release.PATH_ENV, release.SHA_ENV, TABLES.PATH_ENV, TABLES.SHA_ENV):
        monkeypatch.delenv(name, raising=False)


def finished_game():
    return SimpleNamespace(
        done=True, failed=False, final_shop=False, planning=False, pending_events=[],
        turn_in_progress=False, _race_pending=lambda: False, log=[timing.FINISHED_LOG],
        rng=Random(42), skill_pt=200, display_stats=[1200, 950, 1100, 700, 800],
        skills=[str(SKILL)], inherited_learned=set(), inherited_hint_conflicts=set(),
        evolution_history={"records": []}, card_instances=[], unique_stars=3,
        unique_initial_level=1, unique_level_delta=0, fans_estimate=100, fans_complete=True,
        aptitudes={"草地": "A", "中距离": "A", "前列": "A"},
        island_point_totals=[40, 60], evaluation_settled_turns=[1, 2],
        _skill_binding=lambda: SimpleNamespace(chrono=True), _unique_name=lambda: "unique",
    )


def candidate_receipt(request, receipt):
    opponents = [dict(reference_id=f"ref-{n:02d}", synthetic=True, skills=[]) for n in range(1, 18)]
    raw, scaled = 115.0, 136.0
    scaling = dict(SCALING, status="jp_table_applied", local_execution="jp_pinned_scenario_table",
                   jp_source_sha256=receipt["jp_scaling_tables"]["source_sha256"],
                   jp_artifact_sha256=receipt["jp_scaling_tables"]["artifact_sha256"],
                   scenario_data_value=request["scenario_data_array"][0]["value"],
                   scenario_data_present=True, applied_usage_multiplier=1.0)
    runs = [
        dict(seed=seed, player_id="chrono-genesis", player_index=gate - 1, gate_number=gate,
             horse_number=gate, frame_number=timing.FRAMES[gate - 1],
             opponent_horse_numbers=[n for n in range(1, 19) if n != gate],
             raw_seconds=raw, finish_seconds=scaled, finish_time_scaled=scaled, finish_order=1,
             winner_raw_seconds=raw, winner_finish_seconds=scaled, winner_number=gate,
             activation_ids=[], activations=[], skill_spans=[], quarter_windows=[],
             skill_scaling_diagnostics=[dict(scaling, horse_index=gate - 1)])
        for seed, gate in zip(timing.SEEDS, GATES, strict=True)
    ]
    return dict(
        schema="japan-cup-native-v2", native_profile=bridge.PROFILE, engine_revision=timing.REVISION,
        candidate_manifest_sha256=receipt["candidate_manifest_sha256"], data_sha256=receipt["data_sha256"],
        community_patch_sha256="a" * 64, jp_scaling_tables=receipt["jp_scaling_tables"],
        partial_ids=[], alpha_ids=[203441], submitted_skill_ids=[s["id"] for s in request["skills"]],
        preset="japan-cup-balanced-gates-v2", player_id="chrono-genesis", course_id=10606,
        race_instance_id=101901, race_id=1019, race_number=11, race_type=9, ground=1, turn=2,
        ground_condition=1, weather=1, season=3, time=2, running_style=2, motivation=3,
        opponents=opponents, opponents_sha256=sha256(timing._json(opponents)).hexdigest(),
        gate_schedule=GATES, gate_schedule_sha256=timing.GATE_SHA, gate_domain_seeds=list(timing.GATE_DOMAIN_SEEDS),
        runs=runs, finish_time_coef=1.18, score=-raw, mean_raw_seconds=raw, mean_scaled_seconds=scaled,
    )


@pytest.fixture
def pinned_release(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_file = data_dir / "master_sim.db"
    data_file.write_bytes(b"frozen master fixture")
    alpha = data_dir / "alpha_selected.json"
    write_json(alpha, {"203441": {}})
    files = {path.name: sha256(path.read_bytes()).hexdigest() for path in (data_file, alpha)}
    manifest = tmp_path / "manifest.json"
    manifest_pin = write_json(manifest, dict(engine_revision=timing.REVISION, files=files,
                                           alpha_ids=[203441], community_patch={"sha256": "a" * 64}))
    exe = tmp_path / "candidate.exe"
    exe.write_bytes(b"frozen native fixture")
    descriptor = tmp_path / "release.json"
    pin = write_json(descriptor, dict(schema=assets.SCHEMA, release_id="r8.3-test",
                                     engine_revision=timing.REVISION, exe_path=str(exe),
                                     exe_sha256=sha256(exe.read_bytes()).hexdigest(), data_dir=str(data_dir),
                                     manifest_path=str(manifest), manifest_sha256=manifest_pin))
    table_path = tmp_path / "tables.json"
    table_pin = write_json(table_path, dict(source_sha256="b" * 64, tables={"Test": []}))
    for name, value in ((release.PATH_ENV, str(descriptor)), (release.SHA_ENV, pin),
                        (TABLES.PATH_ENV, str(table_path)), (TABLES.SHA_ENV, table_pin)):
        monkeypatch.setenv(name, value)

    def catalog(verified, _manifest, info, *, table_selection):
        assert verified.data_dir == str(data_dir)
        artifact = TABLES.load(table_selection)
        metadata = dict(native_catalog_sha256=sha256(timing._json(info)).hexdigest(),
                        jp_scaling_tables=TABLES.identity(table_selection, artifact))
        return bridge.skills.SkillCatalog(
            {}, {203441: {}}, frozenset({SKILL, 203441}), {}, frozenset(), metadata,
            tw_rows={SKILL: {"details": []}}, jp_scaling={SKILL: SCALING}, jp_tables=artifact,
        )

    fixture = SimpleNamespace(data_file=data_file, descriptor=descriptor, exe=exe, table=table_path,
                              requests=[], receipt=None, corrupt=None)

    def native(argv, *, input, env, **kwargs):
        assert env[bridge.DATA_ENV] == str(data_dir)
        assert (env[TABLES.PATH_ENV], env[TABLES.SHA_ENV]) == TABLES.selection()
        assert argv[:3] == [str(exe), "--profile", bridge.PROFILE]
        if input is None:
            assert argv[3:] == ["--skill-catalog"]
            value = dict(native_profile=bridge.PROFILE, candidate_manifest_sha256=manifest_pin)
        else:
            assert len(argv) == 3 and kwargs["cwd"] == str(exe.parent)
            request = json.loads(input)
            fixture.requests.append(request)
            value = candidate_receipt(request, fixture.receipt)
            if fixture.corrupt is not None:
                fixture.corrupt(value)
        return SimpleNamespace(returncode=0, stdout=timing._json(value), stderr=b"")

    monkeypatch.setattr(bridge, "_catalog", catalog)
    monkeypatch.setattr(bridge.subprocess, "run", native)
    monkeypatch.setattr(timing, "require_timing_domain", lambda game: None)
    fixture.receipt = release.prepare()
    trainer = SimpleNamespace(v3=train.v3)
    assert release.install_worker(trainer, fixture.receipt) == fixture.receipt
    fixture.trainer = trainer
    return fixture


def test_pinned_release_panel2_routes_candidate_bridge_and_multipanel_fails_fast(pinned_release, monkeypatch):
    game = finished_game()
    legacy = Mock(side_effect=AssertionError("legacy 36-heat path"))
    multi = Mock(side_effect=AssertionError("legacy multi-panel path"))
    monkeypatch.setattr(timing, "evaluate_finished", legacy)
    monkeypatch.setattr(timing, "NATIVE", None)
    monkeypatch.setattr(shop, "_run_native_multi_panel", multi)

    key = shop._native_eval_key(game, panel_blocks=2)
    assert json.loads(key[0][0]) == pinned_release.receipt
    result = shop.evaluate_multi_panel(game, panel_blocks=2)
    assert result["race_count"] == 36
    receipt = result["native_receipt"]
    assert pinned_release.trainer.v3.terminal(game)[1] == receipt
    assert receipt["engine"]["native_profile"] == bridge.PROFILE
    assert receipt["engine"]["data_sha256"] == pinned_release.receipt["data_sha256"]
    assert receipt["skill_coverage"]["rows"][0]["source"] == "tw_master"
    assert receipt["samples"][0]["skill_scaling_diagnostics"][0]["status"] == "jp_table_applied"
    request = pinned_release.requests[0]
    assert request["skills"] == [{"id": SKILL, "level": 1}]
    assert request["scenario_data_array"] == [{"type": 11001, "value": 100}]
    assert key[1:3] == (2, timing._json(request))
    game.island_point_totals[0] += 1
    assert shop._native_eval_key(game, panel_blocks=2) != key

    for blocks in (1, 3, 4):
        with pytest.raises(release.BindingError, match="requires panel_blocks=2"):
            shop.evaluate_multi_panel(game, panel_blocks=blocks)
        with pytest.raises(release.BindingError, match="requires panel_blocks=2"):
            shop._native_eval_key(game, panel_blocks=blocks)
    assert len(pinned_release.requests) == 2
    legacy.assert_not_called()
    multi.assert_not_called()

    for corrupt, message in (
        (lambda raw: raw.update(data_sha256={}), "data mismatch"),
        (lambda raw: raw.update(jp_scaling_tables=None), "different JP scaling tables"),
        (lambda raw: raw.update(gate_schedule_sha256="wrong"), "invalid 36-race"),
        (lambda raw: raw["runs"][0]["skill_scaling_diagnostics"][0].update(scenario_data_value=0),
         "does not match equipped TW slot"),
    ):
        pinned_release.corrupt = corrupt
        with pytest.raises(bridge.BridgeError, match=message):
            shop.evaluate_multi_panel(game)

    monkeypatch.setattr(release, "_worker_release", None)
    for missing in (None, release.PATH_ENV, release.SHA_ENV):
        with monkeypatch.context() as patch:
            if missing is not None:
                patch.delenv(missing)
            with pytest.raises(release.BindingError):
                shop.evaluate_multi_panel(game)
            with pytest.raises(release.BindingError):
                shop._native_eval_key(game, panel_blocks=2)
    monkeypatch.delenv(release.PATH_ENV)
    monkeypatch.delenv(release.SHA_ENV)
    legacy.side_effect = None
    legacy.return_value = receipt
    assert shop.evaluate_multi_panel(game)["native_receipt"] is receipt
    legacy.assert_called_once_with(game)

    monkeypatch.setattr(timing, "NATIVE", pinned_release.exe)
    monkeypatch.setattr(timing, "_map_skills", lambda game: dict(skills=[], rows=[]))
    multi.side_effect = None
    multi.return_value = json.dumps({"runs": [
        dict(seed=i, gate_number=i + 1, finish_order=1, raw_seconds=115.0, finish_seconds=136.0)
        for i in range(18)
    ]})
    assert shop.evaluate_multi_panel(game, panel_blocks=1)["race_count"] == 18
    assert json.loads(multi.call_args.args[0])["panel_blocks"] == 1


@pytest.mark.parametrize("change", ["asset", "descriptor", "missing_pin", "changed_pin", "missing_pair",
                                    "jp_same_digest_new_path", "jp_missing_path"])
def test_post_cache_hit_tampering_and_env_switch_fail_closed(pinned_release, monkeypatch, change):
    source = SimpleNamespace(pending=SimpleNamespace(kind="shop_final"), game=finished_game())
    monkeypatch.setattr(timing, "evaluate_finished", Mock(side_effect=AssertionError("legacy evaluator")))
    branches_seen = 0
    tamper = False

    def fork(ep):
        nonlocal branches_seen
        branches_seen += 1
        if tamper and branches_seen == 3:
            # The preceding two branches already evaluated once and reused one cached result.
            assert len(pinned_release.requests) == 1
            if change == "asset":
                pinned_release.data_file.write_bytes(b"changed frozen data")
            elif change == "descriptor":
                pinned_release.descriptor.write_bytes(b"changed descriptor")
            elif change == "missing_pin":
                monkeypatch.delenv(release.SHA_ENV)
            elif change == "changed_pin":
                monkeypatch.setenv(release.SHA_ENV, "c" * 64)
            elif change == "missing_pair":
                monkeypatch.delenv(release.PATH_ENV)
                monkeypatch.delenv(release.SHA_ENV)
            elif change == "jp_same_digest_new_path":
                copy = pinned_release.table.with_name("other_tables.json")
                copy.write_bytes(pinned_release.table.read_bytes())
                monkeypatch.setenv(TABLES.PATH_ENV, str(copy))
            else:
                monkeypatch.setenv(TABLES.PATH_ENV, str(pinned_release.table.with_name("absent.json")))
        return deepcopy(ep)

    monkeypatch.setattr(shop.runner, "fork_episode", fork)
    monkeypatch.setattr(train, "run_career",
                        lambda *args, **kw: ([dict(kind="shop_final", choice="exit")], Counter(shop_final=1), None))
    result = shop.sample_shop_grpo(source, None, None, num_samples=3, eval_dedup=True)
    assert result["eval_cache_hits"] == 2
    assert len(pinned_release.requests) == 1
    pinned_release.requests.clear()
    branches_seen = 0
    tamper = True
    with pytest.raises(release.BindingError):
        shop.sample_shop_grpo(source, None, None, num_samples=3, eval_dedup=True)
    assert branches_seen == 3 and len(pinned_release.requests) == 1
    with pytest.raises(release.BindingError):
        shop.evaluate_multi_panel(source.game)


def test_prefix_mask_end_to_end_mixed_normalization_and_dual_backend(model, monkeypatch):
    source = SimpleNamespace(pending=SimpleNamespace(kind="shop_final"), game=finished_game())
    final = core.KINDS.index("shop_final")
    scores = iter([(0.0, 2), (-2.0, 2), (2.0, 3)])

    def fork(ep):
        branch = deepcopy(ep)
        branch.game.reward, branch.length = next(scores)
        return branch

    def roll(branch, *_args, **_kwargs):
        steps = episode(model, [(final, 3)] * branch.length)["steps"]
        selections = ["shared", f"branch-{branch.game.reward}", "exit"]
        for step, selected_id in zip(steps, selections):
            step["selected_id"] = selected_id
            step["options"][step["selected"]]["id"] = selected_id
        return steps, Counter(shop_final=len(steps)), None

    with monkeypatch.context() as patch:
        patch.setattr(shop.runner, "fork_episode", fork)
        patch.setattr(train, "run_career", roll)
        patch.setattr(shop, "evaluate_multi_panel", lambda game, *, panel_blocks: dict(
            mean_raw_seconds=116.0 - game.reward, std_raw_seconds=0.0, race_count=36,
            panel_blocks=panel_blocks, learned_skills=[], points_remaining=game.skill_pt))
        result = shop.sample_shop_grpo(source, model, None, num_samples=3, normalize=False,
                                       rloo=False, drop_zero_spread=False, eval_dedup=False)

    assert result["shared_prefix_len"] == 1 and result["shared_prefix_masked_steps"] == 3
    episodes = shop.build_shop_grpo_ppo_episodes(result)
    for branch, ep, advantage in zip(result["branches"], episodes, (0.0, -2.0, 2.0), strict=True):
        assert ep["grpo_advantage"] == branch["grpo_advantage"] == advantage
        assert ep["grpo_centered"] == branch["grpo_centered"] == advantage
        assert ep["steps"] == branch["trace"]
        assert ep["steps"][0]["grpo_prefix_masked"] is True
        assert ep["steps"][0]["grpo_advantage"] == 0.0
        assert all(step["grpo_prefix_masked"] is False and step["grpo_advantage"] == advantage
                   for step in ep["steps"][1:])

    natural_zero = episode(model, [(final, 3)], seed=30)
    natural_zero["terminal_reward"] = natural_zero["steps"][0]["value"]
    natural_zero["steps"][0]["grpo_prefix_masked"] = None
    batch = [*episodes, natural_zero]

    def prepare(episodes):
        return core._prepare(model, episodes, 1.0, 0.95)[0]

    steps = prepare(batch)
    assert [step.grpo_prefix_masked for step in steps] == [True, False, True, False, True, False, False, False]
    assert [step.advantage for step in steps] == [0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 2.0, 0.0]
    stats = core._normalize_advantages(steps, True, None)
    mean, std = np.mean([0, -2, 2, 2, 0]), np.std([0, -2, 2, 2, 0])
    assert stats == dict(raw_mean=mean, raw_std=std, normalized=True, actor_count=8,
                         prefix_masked_count=3, unmasked_actor_count=5, clipped_count=0)
    assert all(step.advantage == 0.0 for step in steps if step.grpo_prefix_masked)
    assert steps[1].advantage == steps[-1].advantage == -mean / (std + 1e-8)

    all_masked = [dict(ep, steps=[dict(ep["steps"][0], grpo_advantage=99.0)]) for ep in episodes]
    masked = prepare(all_masked)
    assert core._normalize_advantages(masked, True, 1.0) == dict(
        raw_mean=0.0, raw_std=0.0, normalized=False, actor_count=3, prefix_masked_count=3,
        unmasked_actor_count=0, clipped_count=0,
    )
    for ep in (
        dict(episodes[0], steps=[dict(episodes[0]["steps"][0], grpo_prefix_masked=1)]),
        dict(episodes[0], grpo_actor_only=False),
        dict(episodes[0], steps=[dict(episodes[0]["steps"][0], kind="turn")]),
    ):
        with pytest.raises(ValueError, match="grpo_prefix_masked"):
            prepare([ep])

    settings = dict(clip=0.2, entropy_coef=0.0, value_coef=0.5)
    grads = {name: np.zeros_like(weight) for name, weight in model.params.items()}
    report, *_ = core._batch(model, masked, grad=grads, **settings)
    assert report["policy_loss"] == 0.0
    assert max(np.abs(grad).max(initial=0.0) for grad in grads.values()) == 0.0
    tensor = tensor_factory(torch.float64)
    params = {name: tensor(value).requires_grad_() for name, value in model.params.items()}
    fixed = torch_ppo._RoomInputs(torch, masked, tensor, torch.device("cpu"), "float64")
    losses = []
    torch_ppo._gradients(torch, params, masked, tensor, settings, model.depth, 24,
                         fixed=fixed, loss_parts=losses)
    assert sum(losses).item() == 0.0
    assert any(value.grad is not None for value in params.values())
    assert all(value.grad is None or torch.count_nonzero(value.grad).item() == 0 for value in params.values())

    kwargs = dict(epochs=2, normalize_advantages=True, pbrs_mode="off", persist_adam=True)
    cpu, cpu_report, cpu_adam = core.update(model, batch, **kwargs)
    actual, torch_report, torch_adam = torch_ppo.update(model, batch, device="torch-cpu", **kwargs)
    assert cpu_report["advantage_stats"] == torch_report["advantage_stats"] == stats
    max_abs_diff = max(np.abs(cpu.params[name] - actual.params[name]).max(initial=0.0) for name in cpu.params)
    assert max_abs_diff < 1e-12
    assert any(np.any(cpu.params[name] != model.params[name]) for name in cpu.params)
    for name, state in cpu_adam.items():
        np.testing.assert_allclose(torch_adam[name], state, atol=1e-12, rtol=0.0)

    stop = SimpleNamespace(kind="shop_final", serial=1)
    source.pending = stop
    source.handled_mid = set(train.runner.MID_SHOP_TURNS)
    source.game.hp = 100
    deck = train.DEFAULT_DECK
    monkeypatch.setenv("ROOM256_SHOP_GRPO_SAMPLES", "3")
    monkeypatch.setattr(shop, "sample_shop_grpo", Mock(return_value=result))
    monkeypatch.setattr(train, "choose_deck", lambda *args, **kwargs: (deck, []))
    monkeypatch.setattr(train.v3, "new_game", lambda *args: source.game)
    monkeypatch.setattr(train.runner, "resume_episode", lambda *args, **kwargs: source)
    monkeypatch.setattr(train.runner, "require_pool_coach", lambda game: deck)
    monkeypatch.setattr(train.runner, "next_stop", lambda ep: ep.pending)
    monkeypatch.setattr(train, "career_options", lambda *args, **kwargs: [])
    monkeypatch.setattr(train, "decide_neural", lambda *args, **kwargs: {"kind": "shop_final"})

    def execute(ep, stop, step, stats):
        ep.pending = SimpleNamespace(kind="done")
        return step

    monkeypatch.setattr(train.v3, "execute", execute)
    monkeypatch.setattr(train, "finish", lambda *args: (dict(
        status="ok", samples=[{}] * 36, mean_raw_seconds=115.0, learned_skills=[], native_skills=[]), None))
    row = train._play(42, object(), None, deck_mode="fixed", policy_seed=1, checkpoint_sha="test-policy")
    assert row["shop_grpo_summary"]["shared_prefix_masked_steps"] == 3
    assert row["shop_grpo_episodes"] == episodes
