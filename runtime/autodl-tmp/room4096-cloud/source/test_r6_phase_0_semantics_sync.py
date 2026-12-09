"""CPU parity and orchestration coverage for Round 6.0."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import weakref

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as fine
import train_jc_room_auto as auto
from practice_room.advisor import jc_cuda_budget as cuda, jc_opt_profiles as profiles
from practice_room.advisor import jc_ppo256 as core, jc_ppo_deep as deep, jc_ppo_torch as ppo
from practice_room.advisor.jc_popart import PopArtState
from test_phase_a_ppo_opt import CPU, SETTINGS, model, options, tensor_factory, torch_threads, weights
from test_r5_phase_c2_dual_clip import ISOLATED, _conflicting_rewards


PROFILE_SWITCHES = ("UMA_DECISION_READ_CACHE", "UMA_INCREMENTAL_PANEL_PROJ", "UMA_ROLLOUT_ASYNC_COMPRESS")
CRITIC_CASES = ("bimodal", "popart", "combined")


@pytest.fixture(params=[True, False], ids=["split", "shared"])
def critic_model(model, request):
    if not request.param:
        rng = np.random.default_rng(68)
        layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=deep.ROOM_COMPACT_TOKEN_DIM)
        model = deep._model({name: rng.normal(0, 0.03, shape)
                             for name, shape in deep._shapes(**layout).items()}, **layout)
    model = deep.add_bimodal_critic_heads(model)
    rng = np.random.default_rng(60)
    return model.with_params(model.params | {
        name: rng.normal(0, 0.12, model.params[name].shape) for name in deep._BIMODAL_NAMES
    })


def critic_options(case):
    bimodal, popart = case != "popart", case != "bimodal"
    state = PopArtState(mu=1.75, sigma=2.125, nu=7.578125, beta=0.25) if popart else None
    return ISOLATED | dict(fail_head_coef=0.25 if bimodal else 0,
                           cond_value_coef=0.5 if bimodal else 0, popart=popart, popart_state=state)


def critic_episodes(model, state):
    rng = np.random.default_rng(62)
    episodes = []
    for index, reward in enumerate((1.5, -20.0, 0.5, 2.0, -20.0, 4.0, 3.0, -20.0, 0.2)):
        kind = ("turn", "event", "shop_final")[index % 3]
        candidates = options(core.KINDS.index(kind), 1 + index % 4, rng, item_count=index % 4)
        record = core.decide_neural(model, kind, candidates, rng=rng, popart_state=state)
        episode = dict(steps=[record], terminal_reward=reward, failed=reward < 0, deck_mode="fixed")
        if index == 4:
            episode["terminal"] = {"status": "truncated"}
        episodes.append(episode)
    return episodes


def assert_metrics(actual, expected, *, atol, rtol):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if isinstance(value, dict):
            assert_metrics(actual[name], value, atol=atol, rtol=rtol)
        elif isinstance(value, (float, np.floating)):
            assert actual[name] == pytest.approx(value, abs=atol, rel=rtol), name
        else:
            assert actual[name] == value, name


@pytest.mark.parametrize("case", CRITIC_CASES)
def test_update_uses_critic_metrics_without_cpu_replay(critic_model, case):
    kwargs = critic_options(case)
    episodes = critic_episodes(critic_model, kwargs["popart_state"])
    kwargs |= dict(device="torch-cpu", epochs=1, batch_size=5, option_batch=5)
    with patch.object(core, "_batch", wraps=core._batch) as batch:
        trained, streamed = ppo.update(critic_model, episodes, replay_after=False, **kwargs)
        batch.assert_called_once()
        assert batch.call_args.kwargs["replay"] is True
        assert batch.call_args.args[0] is not trained
    with patch.object(core, "_batch", wraps=core._batch) as batch:
        replayed, exact = ppo.update(critic_model, episodes, replay_after=True, **kwargs)
        assert batch.call_count == 2
        assert batch.call_args.args[0] is replayed
        assert batch.call_args.kwargs["phase_entropy"] is True
        assert "replay" not in batch.call_args.kwargs
        replay_args = batch.call_args
    reference = core._batch(*replay_args.args, **replay_args.kwargs)[0]
    assert exact["after"] == {name: reference[name] for name in exact["after"]}
    assert streamed["after"] == {"replayed": False}
    assert "loss" in exact["after"]
    for name in ("bimodal_critic", "popart"):
        if name in exact:
            assert_metrics(streamed[name], exact[name], atol=1e-12, rtol=1e-12)
    for name in trained.params:
        np.testing.assert_array_equal(trained.params[name], replayed.params[name])


@pytest.mark.parametrize("case", CRITIC_CASES)
@pytest.mark.parametrize(("dtype", "atol", "rtol"), [
    (torch.float64, 1e-12, 1e-12), (torch.float32, 1e-6, 1e-5),
])
def test_critic_evaluator_parity_and_isolation(critic_model, case, dtype, atol, rtol):
    kwargs = critic_options(case)
    episodes = critic_episodes(critic_model, kwargs["popart_state"])
    steps = core._prepare(critic_model, episodes, 1.0, 0.95)[0]
    steps[0] = replace(steps[0], critic_weight=0.25)
    steps[2] = replace(steps[2], critic_weight=0.0)
    bimodal, state = core._critic_options(critic_model, bimodal_detach_trunk=True, **{
        name: kwargs[name] for name in ("fail_head_coef", "cond_value_coef", "bimodal_blend_alpha",
                                        "popart", "popart_state")
    })
    if state is not None:
        critic_model, _, _ = core._rescale_popart(critic_model, steps, state, None)
    settings = SETTINGS | dict(bimodal=bimodal, popart_state=state, value_loss_type="huber", huber_delta=1.0)
    full = core._batch(critic_model, steps, **settings)[0]
    expected = {name: full[name] for name in ("bimodal_critic", "raw_value_mae") if name in full}

    tensor = tensor_factory(dtype)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, str(dtype).partition(".")[2])
    params = weights(critic_model, tensor, aux=False)
    saved = {name: param.detach().clone() for name, param in params.items()}
    state_before = state.to_dict() if state is not None else None
    readout_calls = []

    @contextmanager
    def readout():
        assert not torch.is_grad_enabled()
        readout_calls.append(True)
        yield

    with ExitStack() as stack:
        if critic_model.split_policy:
            for name in ("_first_projection", "_residual_trunk", "_visible_hidden", "_context_hidden"):
                stack.enter_context(patch.object(ppo, name, side_effect=AssertionError(name)))
            for name in ("heads", "obs_global_w", "obs_item_w"):
                del params[name]
            saved = {name: saved[name] for name in params}
        stack.enter_context(patch.object(ppo, "_group_loss", side_effect=AssertionError("loss")))
        actual = ppo._post_update_critic_metrics(
            torch, params, steps, tensor, settings, critic_model.depth, 5, fixed=fixed, readout=readout)
    assert readout_calls == [True]
    assert_metrics(actual, expected, atol=atol, rtol=rtol)
    for name, param in params.items():
        assert param.grad is None
        torch.testing.assert_close(param, saved[name], atol=0, rtol=0)
    assert (state.to_dict() if state is not None else None) == state_before


@pytest.mark.parametrize("empty", [True, False], ids=["empty", "forced-grpo"])
def test_no_minibatches_use_unchanged_model(critic_model, empty, monkeypatch):
    kwargs = critic_options("combined")
    episodes = [] if empty else critic_episodes(critic_model, kwargs["popart_state"])[:1]
    prepare = core._prepare

    def forced_grpo(*args, **kwargs):
        steps, *rest = prepare(*args, **kwargs)
        return [replace(step, critic_weight=0.0) for step in steps], *rest

    monkeypatch.setattr(core, "_prepare", forced_grpo)
    with patch.object(core, "_batch", wraps=core._batch) as batch:
        trained, report = ppo.update(critic_model, episodes, device="torch-cpu", epochs=1,
                                     replay_after=False, **kwargs)
    assert trained is critic_model
    assert report["steps"] == len(episodes)
    assert report["kl_early_stop"]["minibatches_completed"] == 0
    assert report["popart"]["raw_value_mae"] == report["bimodal_critic"]["v_old_mae"] == 0.0
    batch.assert_called_once()
    assert batch.call_args.kwargs["replay"] is True


def test_float32_restored_readouts_match_replay(critic_model, monkeypatch):
    resolved = replace(ppo.resolve_device("torch-cpu"), dtype="float32")
    monkeypatch.setattr(ppo, "_resolved", lambda _: resolved)
    kwargs = critic_options("combined") | dict(fail_head_coef=0.0)
    episodes = [ep for ep in critic_episodes(critic_model, kwargs["popart_state"]) if not ep["failed"]]
    kwargs |= dict(device="torch-cpu", epochs=1, option_batch=5)
    trained, streamed = ppo.update(critic_model, episodes, replay_after=False, **kwargs)
    _, exact = ppo.update(critic_model, episodes, replay_after=True, **kwargs)
    for name in ("fail_w", "fail_b", "v_fail_w", "v_fail_b"):
        assert trained.params[name] is critic_model.params[name]
    for name in ("bimodal_critic", "popart"):
        assert_metrics(streamed[name], exact[name], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("coef", [None, 0, 3.0])
@pytest.mark.parametrize("empty", [False, True], ids=["kl-stop", "empty"])
def test_dual_clip_report_matches_numpy(model, coef, empty, monkeypatch):
    monkeypatch.delenv("UMA_PPO_DUAL_CLIP", raising=False)
    episodes = [] if empty else _conflicting_rewards(model)
    config = ISOLATED | dict(dual_clip=coef, epochs=4, batch_size=15, learning_rate=0.06,
                             normalize_advantages=True, max_grad_norm=0, target_kl=1e-4,
                             replay_after=False)
    _, expected = core.update(model, episodes, **config)
    _, actual = ppo.update(model, episodes, device="torch-cpu", option_batch=12, **config)
    assert actual["kl_early_stop"]["triggered"] is (not empty)
    assert actual["kl_early_stop"]["minibatches_completed"] == expected["kl_early_stop"]["minibatches_completed"]
    assert_metrics(actual["dual_clip"], expected["dual_clip"], atol=1e-12, rtol=1e-12)
    if coef and not empty:
        assert actual["dual_clip"]["dual_clip_count"] > 0


def run_adam(model, steps, report, cap, *, budget=None, epochs=2, batch_size=13):
    tensor = tensor_factory(torch.float64)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, "float64")
    return ppo._adam(torch, weights(model, tensor, aux=False), steps, tensor,
                     seed=51, rate=0.02, epochs=epochs, batch_size=batch_size, settings=SETTINGS,
                     depth=model.depth, option_batch=cap, fixed=fixed, budget=budget, dual_report=report)


def test_dual_rows_are_copied_once_in_microbatch_order(model, monkeypatch):
    monkeypatch.setenv("UMA_PPO_BATCHED_LOSS", "1")
    steps = core._prepare(model, _conflicting_rewards(model), 1.0, 0.95)[0]
    positions = {id(step): i for i, step in enumerate(steps)}
    order = []
    raw_rows = []
    copies = []
    numpy_views = []
    attempt = ppo._gradient_attempt
    group_loss = ppo._group_loss
    cpu, numpy = torch.Tensor.cpu, torch.Tensor.numpy
    inside_attempt = False

    def record_group(*args, **kwargs):
        group = args[2]
        rows = kwargs["dual_rows"]
        start = len(rows)
        result = group_loss(*args, **kwargs)
        order.extend(positions[id(step)] for step in group if len(step.prior) > 1)
        raw_rows.extend(rows[start:])
        return result

    def check_attempt(*args):
        nonlocal inside_attempt
        inside_attempt = True
        start = len(raw_rows)
        try:
            result = attempt(*args)
            stored = args[-1]
            assert stored and all(not row.requires_grad and row.is_contiguous() for row in stored)
            assert {row.data_ptr() for row in raw_rows[start:]}.isdisjoint(row.data_ptr() for row in stored)
            return result
        finally:
            inside_attempt = False

    def checked_cpu(tensor, *args, **kwargs):
        if tensor.ndim == 2 and tensor.shape[1] == 3:
            assert not inside_attempt
            copies.append(tensor)
        return cpu(tensor, *args, **kwargs)

    def checked_numpy(tensor, *args, **kwargs):
        if tensor.ndim == 2 and tensor.shape[1] == 3:
            assert not inside_attempt
            numpy_views.append(tensor)
        return numpy(tensor, *args, **kwargs)

    monkeypatch.setattr(ppo, "_group_loss", record_group)
    monkeypatch.setattr(ppo, "_gradient_attempt", check_attempt)
    monkeypatch.setattr(torch.Tensor, "cpu", checked_cpu)
    monkeypatch.setattr(torch.Tensor, "numpy", checked_numpy)
    report = core._DualClipReport(None)
    run_adam(model, steps, report, 12)
    assert len(copies) == len(numpy_views) == 1
    torch.testing.assert_close(copies[0], torch.cat(raw_rows), atol=0, rtol=0)
    assert report.log_ratios == copies[0][:, 0].tolist()

    expected = []
    rng = np.random.default_rng(51)
    for _ in range(2):
        shuffled = rng.permutation(len(steps))
        for start in range(0, len(steps), 13):
            expected.extend(sorted((index for index in shuffled[start:start + 13] if len(steps[index].prior) > 1),
                                   key=lambda index: (steps[index].phase, len(steps[index].prior))))
    assert order == expected


def test_oom_discards_failed_dual_rows(model, monkeypatch):
    steps = core._prepare(model, _conflicting_rewards(model), 1.0, 0.95)[0]
    clean = core._DualClipReport(None)
    run_adam(model, steps, clean, 8, epochs=1, batch_size=len(steps))
    budget = cuda.CudaMemoryBudget(total_bytes=24_000_000_000)
    monkeypatch.setattr(ppo, "_option_budget", lambda *args: 16)
    monkeypatch.setattr(budget, "shrink_on_oom", lambda current, largest: max(largest, current // 2))
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    original, chunk_loss = ppo._gradient_attempt, ppo._chunk_loss
    caps, discarded = [], []

    def inject_oom(*args):
        caps.append(args[6])
        attempt_rows = args[-1]
        if len(caps) == 1:
            def fail_after_rows(*args, **kwargs):
                if attempt_rows:
                    discarded.extend(weakref.ref(row) for row in attempt_rows)
                    raise torch.OutOfMemoryError("after successful microbatch")
                return chunk_loss(*args, **kwargs)

            with patch.object(ppo, "_chunk_loss", side_effect=fail_after_rows):
                return original(*args)
        assert discarded and all(ref() is None for ref in discarded)
        return original(*args)

    monkeypatch.setattr(ppo, "_gradient_attempt", inject_oom)
    retried = core._DualClipReport(None)
    run_adam(model, steps, retried, 16, budget=budget, epochs=1, batch_size=len(steps))
    assert caps == [16, 8]
    empty_cache.assert_called_once()
    assert retried.log_ratios == clean.log_ratios
    assert retried.metrics() == clean.metrics()


@pytest.mark.parametrize("preset", profiles.PRESETS)
def test_new_switches_follow_preset_defaults(preset):
    settings = profiles.resolve_opt_profile(preset, environ={}).env
    assert tuple(settings[key] for key in PROFILE_SWITCHES) == (("0" if preset == "legacy" else "1"),) * 3


@pytest.mark.parametrize("overrides", [False, True], ids=["preset-only", "explicit"])
@pytest.mark.parametrize("fail", [False, True], ids=["return", "exception"])
def test_resident_preset_resources_and_environment(tmp_path, monkeypatch, overrides, fail):
    for key in profiles.resolve_opt_profile("ada24g_speed", environ={}).env:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("UMA_ASYNC_CHECKPOINT_MAX_BYTES", raising=False)
    monkeypatch.setenv(profiles.PRESET_ENV, "ada24g_speed")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: overrides)
    props = Mock(return_value=SimpleNamespace(major=8, minor=9, total_memory=23_500_000_000))
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    if overrides:
        monkeypatch.setenv("UMA_DECISION_READ_CACHE", "0")
        monkeypatch.setenv("UMA_ROLLOUT_ASYNC_COMPRESS", "")
        monkeypatch.setenv("ROOM256_GPU_ROLLOUT", "cuda:1")
        monkeypatch.setenv("UMA_ASYNC_CHECKPOINT_MAX_BYTES", "314159")
    snapshot = dict(os.environ)
    state = dict(config=dict(update_device="cuda:0", gpu_rollout=True),
                 release=dict(descriptor_path="release.json", descriptor_sha256="a" * 64))
    created = []

    def resident(root, state, limit, minutes, *, persistent_pool, _async_checkpoint):
        assert isinstance(persistent_pool, fine.PersistentRolloutPool)
        assert isinstance(_async_checkpoint, fine.AsyncCheckpointWriter)
        created.extend((persistent_pool, _async_checkpoint))
        assert _async_checkpoint.max_bytes == (314159 if overrides else fine._DEFAULT_CHECKPOINT_SNAPSHOT_BYTES)
        assert os.environ["UMA_CUDA_ABSOLUTE_LIMIT_BYTES"] == ("23500000000" if overrides else "24000000000")
        environment = auto.work_environment(root, state["release"], state["config"])
        with auto.hook_environment(environment):
            assert os.environ["ROOM256_GPU_ROLLOUT"] == ("cuda:1" if overrides else "1")
            assert tuple(os.environ[key] for key in PROFILE_SWITCHES) == (("0", "1", "") if overrides
                                                                           else ("1", "1", "1"))
            if fail:
                raise RuntimeError("resident test failure")
        return "ready"

    monkeypatch.setattr(auto, "_run_resident_rounds", resident)
    if fail:
        with pytest.raises(RuntimeError, match="resident test failure"):
            auto.run_resident_rounds(tmp_path, state, 1, 1)
    else:
        assert auto.run_resident_rounds(tmp_path, state, 1, 1) == "ready"
    assert dict(os.environ) == snapshot
    assert all(resource._closed for resource in created)
    assert [call.args[0] for call in props.call_args_list] == ([0, 1] if overrides else [])


def test_resident_without_preset_or_explicit_env_uses_defaults(monkeypatch):
    for key in (profiles.PRESET_ENV, "UMA_PERSISTENT_WORKERS", "UMA_ASYNC_CHECKPOINT"):
        monkeypatch.delenv(key, raising=False)
    resident = Mock(return_value="ready")
    monkeypatch.setattr(auto, "_run_resident_rounds", resident)
    assert auto.run_resident_rounds(None, {}, 1, 1) == "ready"
    resident.assert_called_once_with(None, {}, 1, 1)


def test_system_room_forwards_checkpoint_writer():
    path = Path(__file__).resolve().parents[3] / "system-room" / "system_room.py"
    spec = importlib.util.spec_from_file_location("system_room_r6_test", path)
    system_room = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(system_room)
    commit = Mock(return_value={"status": "ready"})
    coordinator = SimpleNamespace(local_path=Mock(), verify_artifact=Mock(), save_state=Mock(),
                                  commit_resident_round=commit)
    system_room.install_system_only_checks(coordinator)
    writer, selections = object(), {"20": "selection"}
    points = [{"round": 20}]
    args = (Path("room"), {}, object(), 20, 42, {}, {}, points, "ready")
    state = coordinator.commit_resident_round(*args, selections=selections, _async_checkpoint=writer)
    commit.assert_called_once_with(*args, selections=selections, _async_checkpoint=writer)
    assert state == {"status": "ready", "resident_curve": points}
    coordinator.save_state.assert_called_once_with(args[0], state)
