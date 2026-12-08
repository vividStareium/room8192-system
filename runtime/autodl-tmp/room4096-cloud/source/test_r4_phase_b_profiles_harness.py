"""Round 4B decimal gates, preset safety and five-stage CPU verification."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

import bench_ada24g_verify as bench
from practice_room.advisor import jc_cuda_budget as cuda, jc_opt_profiles as profiles


def test_decimal_byte_gates_and_gib_admission():
    budget = cuda.CudaMemoryBudget(total_bytes=24_000_000_000, target_bytes=20_000_000_000,
                                   admission_bytes=22_000_000_000, absolute_bytes=24_000_000_000)
    assert (cuda.TARGET_GPU_BYTES, cuda.ADMISSION_LIMIT_BYTES, cuda.ABSOLUTE_LIMIT_BYTES) == (
        20_000_000_000, 22_000_000_000, 24_000_000_000)
    assert [row["decimal_gb"] for row in budget.gates().values()] == [20, 22, 24]
    assert [row["binary_gib"] for row in budget.gates().values()] == pytest.approx([18.63, 20.49, 22.35], abs=0.01)
    assert cuda.memory_units(22 * 2**30)["decimal_gb"] == pytest.approx(23.62, abs=0.01)
    for used in (22_000_000_000, 22 * 2**30):
        with pytest.raises(MemoryError, match="admit one complete decision"):
            budget.admit_option_budget(1, 1, hidden_size=1, decision_rows=1, extra_bytes=used)


def test_budget_config_and_physical_headroom(monkeypatch):
    for key, value in zip(cuda.VRAM_ENV, (12_000_000_000, 14_000_000_000, 15_000_000_000), strict=True):
        monkeypatch.setenv(key, str(value))
    budget = cuda.CudaMemoryBudget(total_bytes=16_000_000_000, free_bytes=10_000_000_000,
                                   allocated_bytes=1_000_000_000, reserved_bytes=3_000_000_000)
    snapshot = budget.snapshot()
    assert snapshot.external_reserved == 3_000_000_000
    assert [row["bytes"] for row in budget.gates().values()] == [12_000_000_000, 13_000_000_000, 13_000_000_000]
    budget.require_capacity(10_000_000_000)
    with pytest.raises(MemoryError, match="absolute VRAM budget"):
        budget.require_capacity(12_000_000_001)
    assert cuda.CudaMemoryBudget(absolute_bytes=50_000_000_000).absolute_bytes == 24_000_000_000
    clamped = cuda.CudaMemoryBudget(target_bytes=30, admission_bytes=20, absolute_bytes=10)
    assert (clamped.target_bytes, clamped.admission_bytes, clamped.absolute_bytes) == (10, 10, 10)


@pytest.mark.parametrize(("preset", "maturity", "amp", "batch", "in_flight", "vram"), [
    ("legacy", "baseline", "off", "32", "64", (20, 22, 24)),
    ("ada24g_speed", "experimental", "bf16", "32", "64", (20, 22, 24)),
    ("ada24g_balanced", "experimental", "bf16", "32", "64", (20, 22, 24)),
    ("t4_16g", "experimental", "fp16", "16", "32", (12, 14, 15)),
])
def test_preset_defaults(preset, maturity, amp, batch, in_flight, vram):
    receipt = profiles.resolve_opt_profile(preset, environ={})
    env = receipt.env
    assert (receipt.preset, receipt.maturity, receipt.overrides) == (preset, maturity, {})
    assert tuple(row["bytes"] for row in receipt.vram_gates.values()) == tuple(n * 10**9 for n in vram)
    assert env["UMA_PPO_AMP"] == amp
    assert env["ROOM256_GPU_ROLLOUT_MAX_BATCH"] == batch
    assert env["ROOM256_GPU_ROLLOUT_MAX_IN_FLIGHT"] == in_flight
    assert env["UMA_PPO_AUDIT_MODE"] == "hybrid"
    assert env["UMA_PPO_TORCH_COMPILE"] == "0"
    assert env["UMA_PPO_TORCH_COMPILE_MODE"] == "default"
    assert env["UMA_PPO_TORCH_COMPILE_MAX_VARIANTS"] == "4"
    assert env["UMA_PPO_BIMODAL_BLEND_ALPHA"] == "0.0"
    assert env["UMA_PPO_BIMODAL_DETACH_TRUNK"] == "1"
    assert env["UMA_PPO_POPART"] == "0" and env["UMA_PPO_PBRS_MODE"] == "off"
    assert all(env[key] == ("0" if preset == "legacy" else "1") for key in (
        "UMA_PPO_BATCHED_LOSS", "ROOM256_GPU_ROLLOUT", "ROOM256_ROLLOUT_ITEM_DELTA",
        "UMA_PERSISTENT_WORKERS", "UMA_ROLLOUT_ASYNC_ARCHIVE", "UMA_ASYNC_CHECKPOINT",
        "UMA_PPO_PINNED_TRANSFER", "UMA_PPO_FOREACH_ADAM"))
    if preset == "ada24g_balanced":
        assert (env["UMA_PPO_RL_STABILITY"], env["UMA_PPO_FAIL_HEAD_COEF"],
                env["UMA_PPO_COND_VALUE_COEF"]) == ("1", "0.25", "0.5")
    if preset == "t4_16g":
        assert env["ROOM256_ROLLOUT_DTYPE"] == "fp16"
        assert env["ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB"] == "128"
        assert env["UMA_CUDA_ALLOW_TF32"] == "0"
        assert receipt.safety_checks["allow_tf32"] is False


def test_apply_valid_overrides_and_no_opt_in():
    env = {"UNRELATED": "unchanged"}
    assert profiles.apply_opt_profile(environ=env) is None
    assert env == {"UNRELATED": "unchanged"}
    env.update(UMA_OPT_PRESET="ada24g_speed", UMA_PPO_AUDIT_MODE="strict_cpu64",
               UMA_PPO_TORCH_COMPILE="1", UMA_CUDA_TARGET_BYTES="19000000000",
               ROOM256_GPU_ROLLOUT_MAX_BATCH="12")
    receipt = profiles.apply_opt_profile(environ=env, device_capability=(8, 9), device_total_bytes=23_500_000_000)
    assert receipt.env["UMA_PPO_AUDIT_MODE"] == env["UMA_PPO_AUDIT_MODE"] == "strict_cpu64"
    assert receipt.overrides["UMA_PPO_TORCH_COMPILE"] == "1"
    assert receipt.overrides["ROOM256_GPU_ROLLOUT_MAX_BATCH"] == "12"
    assert receipt.vram_gates["target"]["bytes"] == 19_000_000_000
    assert receipt.vram_gates["absolute"]["bytes"] == 23_500_000_000
    assert "UNRELATED" not in receipt.to_dict()["env"]
    assert env["UNRELATED"] == "unchanged"


@pytest.mark.parametrize(("preset", "capability", "key", "value"), [
    ("legacy", None, "UMA_CUDA_TARGET_BYTES", "24000000001"),
    ("legacy", None, "UMA_CUDA_ADMISSION_BYTES", "24000000001"),
    ("legacy", None, "UMA_CUDA_ABSOLUTE_LIMIT_BYTES", "24000000001"),
    ("legacy", None, "UMA_CUDA_ABSOLUTE_BYTES", "24000000001"),
    ("legacy", None, "UMA_CUDA_TARGET_BYTES", "22000000001"),
    ("legacy", None, "UMA_PPO_TORCH_COMPILE_MODE", "reduce-overhead"),
    ("legacy", None, "UMA_PPO_TORCH_COMPILE_BACKEND", "cudagraphs"),
    ("legacy", None, "UMA_PPO_AUDIT_MODE", "off"),
    ("legacy", None, "UMA_PPO_AUDIT_MODE", "none"),
    ("legacy", None, "UMA_CUDA_ADAM_SCRATCH_MAX_MIB", "513"),
    ("legacy", None, "UMA_PPO_PINNED_TRANSFER_MAX_MIB", "513"),
    ("legacy", None, "ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB", "257"),
    ("t4_16g", None, "UMA_PPO_AMP", "bf16"),
    ("t4_16g", None, "ROOM256_ROLLOUT_DTYPE", "bfloat16"),
    ("t4_16g", None, "UMA_CUDA_ALLOW_TF32", "1"),
    ("t4_16g", None, "UMA_PPO_TF32", "1"),
    ("t4_16g", None, "UMA_CUDA_ABSOLUTE_LIMIT_BYTES", "15000000001"),
    ("legacy", (7, 5), "UMA_PPO_AMP", "bf16"),
    ("legacy", (7, 5), "UMA_CUDA_ALLOW_TF32", "1"),
])
def test_reject_unsafe_overrides(preset, capability, key, value):
    with pytest.raises(ValueError):
        profiles.resolve_opt_profile(preset, environ={key: value}, device_capability=capability)


def test_explicit_vram_gate_cannot_exceed_physical_capacity():
    with pytest.raises(ValueError, match="UMA_CUDA_ABSOLUTE_LIMIT_BYTES"):
        profiles.resolve_opt_profile(environ={"UMA_CUDA_ABSOLUTE_LIMIT_BYTES": "24000000000"},
                                     device_total_bytes=23_999_999_999)


def test_trainer_applies_and_restores_explicit_preset(monkeypatch):
    import finetune_jc_ppo256 as finetune

    monkeypatch.setenv("UMA_OPT_PRESET", "ada24g_balanced")
    monkeypatch.setenv("ROOM256_GPU_ROLLOUT", "cpu-ref")
    monkeypatch.delenv("UMA_PPO_FAIL_HEAD_COEF", raising=False)

    def run(args, *, opt_profile, _async_checkpoint, **kwargs):
        assert opt_profile.preset == "ada24g_balanced"
        assert isinstance(_async_checkpoint, finetune.AsyncCheckpointWriter)
        assert os.environ["ROOM256_GPU_ROLLOUT"] == "cpu-ref"
        assert os.environ["UMA_PPO_FAIL_HEAD_COEF"] == "0.25"
        return "ran"

    monkeypatch.setattr(finetune, "_run", run)
    assert finetune.run(SimpleNamespace(update_device="torch-cpu")) == "ran"
    assert "UMA_PPO_FAIL_HEAD_COEF" not in os.environ


def test_room256_verification_end_to_end(tmp_path):
    output = tmp_path / "acceptance.json"
    receipt = bench.run_verification(target="cpu-sim", preset="ada24g_speed", architecture="room256",
                                     in_flight=12, max_width=24, compile=1, output_json=output)
    assert json.loads(output.read_text(encoding="utf-8")) == receipt
    assert receipt["overall_passed"], receipt.get("error")
    assert receipt["cuda_verified"] is False
    assert receipt["verification_scope"] == "cpu_sim_not_cuda_verified"
    assert tuple(receipt["stages"]) == bench.STAGES
    for stage in receipt["stages"].values():
        assert stage["passed"] is True and stage["seconds"] > 0
        assert stage["allocated"] == cuda.memory_units(stage["allocated_bytes"])
        assert stage["reserved"] == cuda.memory_units(stage["reserved_bytes"])
    rollout, release, ppo, checkpoint, round2 = receipt["stages"].values()
    assert rollout["peak_in_flight"] == 12 and rollout["total_requests"] == 36
    assert rollout["mean_batch_decisions"] > 1 and rollout["peak_gpu_forward_concurrency"] == 1
    assert rollout["shadow_requests"] > 0
    assert rollout["ipc_v3_bytes_saved"] > 0 and rollout["cache_saturated"] and rollout["finite_outputs"]
    assert rollout["peak_item_cache_gpu_bytes"] <= rollout["item_cache_hard_cap"]["bytes"]
    assert release["zero_dual_residency"] and release["engine_released"] and release["round_drained"]
    assert release["item_cache_cpu_bytes"] == release["item_cache_gpu_bytes"] == release["item_cache_slab_bytes"] == 0
    assert ppo["adam_iteration"] == 3 and ppo["steps_per_second"] > 0
    assert ppo["audit_mode"] == "strict_cpu64" and ppo["audit_cpu64_replayed"]
    assert ppo["torch_compile"]["backend"] == "eager" and ppo["torch_compile"]["active"]
    assert checkpoint["drained"] and checkpoint["single_pass_streaming"] and checkpoint["includes_adam"]
    assert len(checkpoint["sha256"]) == 64 and checkpoint["sha256"] == checkpoint["readback_sha256"]
    assert round2["round_id"] == 2 and round2["policy_version"] == checkpoint["sha256"] and round2["clean_shutdown"]
    assert round2["round2_parameter_sha256"] != round2["original_parameter_sha256"]
    assert list(tmp_path.iterdir()) == [output]


def test_cuda_request_refuses_cpu_only_host(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="4090 requires CUDA, but CUDA is unavailable"):
        bench.run_verification(target="4090")
    with pytest.raises(SystemExit) as error:
        bench.main(["--target", "4090"])
    assert error.value.code == 2
    assert "4090 requires CUDA, but CUDA is unavailable" in capsys.readouterr().err
