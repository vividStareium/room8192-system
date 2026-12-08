"""Exercise the Room rollout, PPO and checkpoint paths on a specific CUDA adapter."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import re
import socket
import sys
from threading import Barrier, Lock
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_opt_profiles as profiles


ARCHITECTURES = ("room256", "room512", "room1024", "room4096", "room8192")
STAGES = ("rollout_burst", "drain_release", "ppo_epoch", "async_checkpoint", "round2_rebind")
NVML_NOTE = ("NVML sampling is supplementary and cannot alone prove transient peak safety; "
             "PyTorch allocator peaks and CudaMemoryBudget admission enforce hard bounds")
_DEVICE_NAMES = {
    "4090": (r"\bRTX 4090\b", (8, 9)),
    "l4": (r"\bL4\b", (8, 9)),
    "t4": (r"\bT4\b", (7, 5)),
}
_RUN_LOCK = Lock()


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _select_device(torch, target):
    if target == "cpu-sim" or (target is None and not torch.cuda.is_available()):
        return "cpu-sim", torch.device("cpu"), None
    if target is not None and target not in _DEVICE_NAMES:
        raise ValueError(f"Unknown target {target!r}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"Target {target} requires CUDA, but CUDA is unavailable")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        for candidate in (tuple(_DEVICE_NAMES) if target is None else (target,)):
            pattern, capability = _DEVICE_NAMES[candidate]
            if re.search(pattern, props.name, re.I) and (props.major, props.minor) == capability:
                return candidate, torch.device("cuda", index), props
    raise RuntimeError(f"CUDA has no matching adapter for target {target or '4090, L4 or T4'}")


@contextmanager
def _nvml_sampler(props):
    uuid = getattr(props, "uuid", None)
    if uuid is None:
        yield lambda: None
        return
    try:
        import pynvml
    except ImportError:
        yield lambda: None
        return
    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        handle = pynvml.nvmlDeviceGetHandleByUUID(str(uuid))
    except pynvml.NVMLError:
        handle = None

    def sample():
        if handle is None:
            return None
        try:
            return pynvml.nvmlDeviceGetMemoryInfo(handle).used
        except pynvml.NVMLError:
            return None

    try:
        yield sample
    finally:
        if initialized:
            pynvml.nvmlShutdown()


class _Measurements:
    def __init__(self, torch, device, budget, receipt, nvml_sample):
        self.torch, self.device, self.budget = torch, device, budget
        self.stages, self.nvml_sample = receipt["stages"], nvml_sample
        self.cuda = device.type == "cuda"

    def snapshot(self):
        if self.cuda:
            self.torch.cuda.synchronize(self.device)
        return self.budget.snapshot()

    @contextmanager
    def stage(self, name):
        record = self.stages[name]
        start = self.snapshot()
        nvml_before = self.nvml_sample()
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        started = perf_counter()
        try:
            yield record
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            record.update(status="passed", passed=True)
        finally:
            end = self.snapshot()
            allocated = self.torch.cuda.max_memory_allocated(self.device) if self.cuda else 0
            reserved = self.torch.cuda.max_memory_reserved(self.device) if self.cuda else 0
            external = max(start.external_reserved, end.external_reserved)
            record.update(seconds=perf_counter() - started, allocated_bytes=allocated, reserved_bytes=reserved,
                          allocated=cuda.memory_units(allocated), reserved=cuda.memory_units(reserved),
                          external_reserved_bytes=external, external_reserved=cuda.memory_units(external))
            nvml = [reading for reading in (nvml_before, self.nvml_sample()) if reading is not None]
            if nvml:
                record.update(nvml_used_bytes=max(nvml), nvml_used=cuda.memory_units(max(nvml)))


def _make_model(deep, np, architecture, rng):
    model_arch = next(arch for arch in deep.ROOM_ARCHITECTURES if arch.endswith(f"_{architecture}_trial"))
    token = deep._WIDE_TOKEN.get(model_arch, deep.ROOM_QUARTER_WIDTH)
    layout = dict(architecture=model_arch, token_dim=token, visible_dim=token, split_policy=True,
                  residual_rank=token, candidate_dim=token, critic_depth=2, has_bimodal_critic=True)
    weights = {}
    for name, shape in deep._shapes(**layout).items():
        values = rng.standard_normal(shape)
        values *= 0.15 / math.sqrt(shape[0])
        weights[name] = values
    return deep._model(weights, **layout)


def _decision(ri, np, rng, width, n_items):
    phase = ri.v3.KINDS.index("event")
    dense = tuple(rng.normal(0, 0.2, shape) for shape in ri._dense_shapes(width, width))
    side = rng.normal(0, 0.2, (width, ri.deep.CONTEXT_DIM))
    visible = rng.normal(0, 0.2, (1, ri.deep._GLOBAL_DIM))
    items = rng.normal(0, 0.2, (n_items, ri.deep._ITEM_DIM))
    return phase, (*dense, side, visible, items, np.array([[n_items]], dtype=np.int64)), None


def _local_ipc():
    context = multiprocessing.get_context("spawn")
    try:
        left, right = context.Pipe(duplex=True)
    except PermissionError:
        if os.name != "nt":
            raise

        def pipe(*, duplex):
            left, right = socket.socketpair()
            return Connection(left.detach()), Connection(right.detach())

        return SimpleNamespace(Pipe=pipe, Value=context.Value)
    left.close()
    right.close()
    return context


@contextmanager
def _checkpoint_workspace(parent):
    directory = parent / f".room-vram-verify-{uuid4().hex}"
    # Inherit workspace ACLs on Windows, where mkdir(mode=0o700) installs
    # a restricted ACL that can exclude the workspace's execution token.
    directory.mkdir()
    try:
        yield directory
    finally:
        (directory / "round2.npz").unlink(missing_ok=True)
        directory.rmdir()


def _rollout_server_type(ri):
    class BurstRolloutServer(ri.BatchedRolloutServer):
        def _next_batch(self):
            # Stage one starts with a reproducible full queue. The production
            # scheduler still forms and executes every batch.
            if self._round_id == 1 and not self._total_batches:
                with self._cond:
                    ready = self._cond.wait_for(
                        lambda: self._in_flight_requests == self.config.max_in_flight
                        or not self._engine_requested or self._stop_event.is_set()
                        or self._fatal_error is not None, timeout=self.config.request_timeout_s)
                    _require(ready, "Timed out filling the rollout burst queue")
            return super()._next_batch()

    return BurstRolloutServer


def _run_burst(server, clients, ri, np, rng, max_width, metrics):
    initial = server.telemetry()
    slab_bytes = initial["item_cache_slab_bytes"]
    row_bytes = initial["item_cache_row_bytes"]
    _require(slab_bytes > 0 and row_bytes > 0, "Item projection slab could not be admitted")
    item_rows, remainder = divmod(slab_bytes // row_bytes, len(clients))
    heavy = [_decision(ri, np, rng, max_width, item_rows + (index < remainder))
             for index in range(len(clients))]
    light = [_decision(ri, np, rng, max_width, 16) for _ in clients]
    barrier = Barrier(len(clients), timeout=server.config.request_timeout_s)

    def episode(index, client):
        try:
            with client.episode_scope(index + 1):
                for decision in (heavy[index], heavy[index], light[index]):
                    barrier.wait()
                    output = client.infer(*decision)
                    _require(np.isfinite(output[0]).all() and math.isfinite(output[1]),
                             "Rollout returned nonfinite predictions")
                return output
        except BaseException:
            barrier.abort()
            raise

    with ThreadPoolExecutor(max_workers=len(clients)) as executor:
        futures = [executor.submit(episode, index, client) for index, client in enumerate(clients)]
        outputs = [future.result() for future in futures]
    telemetry = server.telemetry()
    cap = server.config.item_cache_hard_mib * cuda.MIB
    metrics.update(telemetry, item_cache_hard_cap=cuda.memory_units(cap), finite_outputs=True,
                   item_cache_peak=cuda.memory_units(telemetry["peak_item_cache_gpu_bytes"]),
                   item_cache_slab=cuda.memory_units(slab_bytes),
                   max_item_rows_per_episode=item_rows + bool(remainder), decisions_per_episode=3,
                   cache_saturated=telemetry["peak_item_cache_gpu_bytes"] == slab_bytes)
    _require(telemetry["total_requests"] == 3 * len(clients) and
             telemetry["peak_in_flight"] == len(clients) and telemetry["peak_gpu_forward_concurrency"] == 1,
             "Rollout did not execute the full burst through one forward executor")
    _require(metrics["cache_saturated"] and telemetry["peak_item_cache_gpu_bytes"] <= slab_bytes <= cap,
             "Rollout did not saturate its admitted cache within the hard cap")
    _require(telemetry["ipc_v3_bytes_saved"] > 0 and telemetry["errors"] == 0,
             "Delta IPC failed to save bytes or rejected requests")
    _require(telemetry["shadow_requests"] > 0 and
             (len(clients) == 1 or telemetry["mean_batch_decisions"] > 1),
             "Rollout did not exercise precision audits and decision batching")
    return light, outputs


def _release(server, measurements):
    before = measurements.snapshot()
    server.drain_round()
    drained = server.telemetry()
    server.release_engine()
    after = measurements.snapshot()
    released = server.telemetry()
    _require(drained["round_drained"] and released["engine_released"] and
             all(released[key] == 0 for key in ("item_cache_gpu_bytes", "item_cache_cpu_bytes",
                                                "item_cache_slab_bytes")), "Rollout drain leaked cache or engine state")
    _require(not measurements.cuda or after.allocated < before.allocated,
             "Rollout CUDA allocations did not drop at engine release")
    return dict(engine_released=True, round_drained=True, item_cache_gpu_bytes=0,
                item_cache_cpu_bytes=0, item_cache_slab_bytes=0,
                allocated_before_release=cuda.memory_units(before.allocated),
                allocated_after_release=cuda.memory_units(after.allocated),
                reserved_after_release=cuda.memory_units(after.reserved))


def _ppo_episodes(core, np, model, decisions, outputs, rng, *, use_collected):
    episodes = []
    for index, ((phase, pack, ids), (residual, value)) in enumerate(zip(decisions, outputs, strict=True)):
        collected = use_collected and index != 0
        if not collected:
            residual, context = model._forward_room(model.params, phase, pack, card_indices=ids)
            value = float(model.critic_values(model.params, context)[0])
        prior = np.zeros(len(residual))
        logits, log_probs = core._distribution(residual, prior)
        action = core._draw_index(log_probs, rng.random())
        step = core._Step(phase, pack, prior, action, log_probs, logits, value, 0.0, 0.0,
                          card_indices=ids, collected=collected)
        failed = index % 3 == 1
        episodes.append(dict(steps=core._Room256Collected([step]), deck_mode="fixed", failed=failed,
                             terminal_reward=-0.5 if failed else 0.6))
    return episodes


def _exercise(torch, device, receipt, measurements, scratch, in_flight, max_width, batch_size,
              compile_enabled, rollout_env):
    import numpy as np
    from practice_room.advisor import jc_ppo256 as core, jc_ppo_deep as deep
    from practice_room.advisor import jc_ppo_torch as ppo, jc_rollout_inference as ri
    import finetune_jc_ppo256 as finetune

    rng = np.random.default_rng(8024)
    model = _make_model(deep, np, receipt["architecture"], rng)
    receipt["parameter_count"] = sum(array.size for array in model.params.values())
    original_sha = deep.parameter_sha(model)
    if measurements.cuda:
        torch.cuda.empty_cache()
    baseline = measurements.snapshot()
    with ExitStack() as resources:
        with measurements.stage("rollout_burst") as stage:
            config = ri.resolve_config(rollout_env, update_device=str(device))
            # Force a shadow lane even for an FP32 CPU simulation.
            config = replace(config, audit_episode_id=0xFFFFFFFF)
            server = resources.enter_context(_rollout_server_type(ri)(
                model, config, max_workers=in_flight, checkpoint_sha=original_sha, round_id=1,
                worker_concurrency=int(rollout_env["ROOM256_WORKER_CONCURRENCY"]), mp_context=_local_ipc()))
            clients = []
            for _ in range(in_flight):
                client = ri.RolloutInferenceClient.attach(server.worker_endpoint(), close_others=False)
                resources.callback(client.close)
                clients.append(client)
            decisions, outputs = _run_burst(server, clients, ri, np, rng, max_width, stage)
        with measurements.stage("drain_release") as stage:
            stage.update(_release(server, measurements))
            snapshot = measurements.snapshot()
            stage["baseline_allocated"] = cuda.memory_units(baseline.allocated)
            stage["baseline_reserved"] = cuda.memory_units(baseline.reserved)
            stage["zero_dual_residency"] = (snapshot.allocated <= baseline.allocated and
                                             snapshot.reserved <= baseline.reserved)
            _require(stage["zero_dual_residency"], "PPO would start before rollout VRAM returned to baseline")
        with measurements.stage("ppo_epoch") as stage:
            probe_decision, probe_before = decisions[0], outputs[0]
            steps = _ppo_episodes(core, np, model, decisions[:batch_size], outputs[:batch_size], rng,
                                  use_collected=measurements.cuda)
            del decisions, outputs
            timing, step_seconds = {}, []
            updated, report, adam = ppo.update(
                model, steps, device=str(device) if measurements.cuda else "torch-cpu",
                epochs=3, batch_size=batch_size, option_batch=batch_size * max_width, persist_adam=True,
                phase_timing=timing, optimizer_step_seconds=step_seconds, replay_after=False, target_kl=0.0)
            updated_sha = deep.parameter_sha(updated)
            del model, steps
            compiler = report["torch_compile"]
            stage.update(phase_timing=timing, optimizer_step_seconds=step_seconds,
                         steps_per_second=report["steps"] * len(step_seconds) / sum(step_seconds),
                         adam_iteration=int(adam["adam_iteration"]), torch_compile=compiler,
                         audit_mode=report["audit_mode"], audit_gpu=report["audit_gpu"],
                         audit_cpu64_replayed=report["audit_cpu64_replayed"],
                         old_policy_replay_steps=report["old_policy_replay_steps"])
            _require(len(step_seconds) == stage["adam_iteration"] == 3 and updated_sha != original_sha,
                     "PPO did not perform all optimizer steps and change the policy")
            stage.update(cold_compile_step_seconds=step_seconds[0] if compile_enabled else None,
                         warmup_step_seconds=step_seconds[1], steady_state_step_seconds=step_seconds[2])
            if compile_enabled:
                _require(compiler["active"] and compiler["fallback_reason"] is None and
                         max(compiler["buckets"]) in compiler["compiled_bucket_sizes"]["trunk"],
                         "PPO compile fell back or did not execute the largest configured bucket")
        with measurements.stage("async_checkpoint") as stage:
            checkpoint_path = scratch / "round2.npz"
            timings = {}
            with finetune.AsyncCheckpointWriter(finetune.resolve_async_checkpoint_config().max_bytes) as writer:
                submitted = writer.submit(checkpoint_path, updated, updated.architecture,
                                          adam_state=adam, phase_timing=timings)
                saved = writer.drain()
            with checkpoint_path.open("rb") as stream:
                verified_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            _require(saved.path == checkpoint_path and saved.sha256 == verified_sha and saved.snapshot_bytes == submitted,
                     "Checkpoint SHA-256 or async drain receipt did not match")
            stage.update(sha256=saved.sha256, readback_sha256=verified_sha, drained=True,
                         snapshot_bytes=submitted, checkpoint_bytes=checkpoint_path.stat().st_size,
                         single_pass_streaming=True, includes_adam=True, phase_timing=timings)
            del adam
        with measurements.stage("round2_rebind") as stage:
            server.activate_round(updated, config, checkpoint_sha=saved.sha256, round_id=2)
            client = clients[0]
            client.rebind(2, saved.sha256)
            with client.episode_scope(1):
                residual, value = client.infer(*probe_decision)
            del probe_decision
            policy_delta = max(float(np.max(np.abs(residual - probe_before[0]))), abs(value - probe_before[1]))
            stage.update(_release(server, measurements))
            resources.close()
            stage.update(round_id=server.telemetry()["round_id"], policy_version=client.checkpoint_sha,
                         original_parameter_sha256=original_sha, round2_parameter_sha256=updated_sha,
                         probe_output_max_abs_delta=policy_delta,
                         clean_shutdown=server.telemetry()["clean_shutdown"])
            _require(stage["round_id"] == client.round_id == 2 and client.checkpoint_sha == saved.sha256
                     and np.isfinite(residual).all() and math.isfinite(value) and policy_delta > 0
                     and stage["clean_shutdown"],
                     "Round 2 failed policy rebind, finite inference, or clean shutdown")


def run_verification(target=None, preset=None, architecture=None, *, in_flight=None, max_width=24,
                     compile=None, output_json=None):
    """Run all five acceptance stages and optionally write a JSON receipt."""
    import torch

    target, device, props = _select_device(torch, target)
    is_cuda = device.type == "cuda"
    architecture = architecture or ("room8192" if is_cuda else "room256")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown Room architecture {architecture!r}")
    if in_flight is None:
        in_flight = 32 if target == "t4" else 64 if is_cuda else 12
    if not 1 <= in_flight <= 128 or not 2 <= max_width <= 1024:
        raise ValueError("in_flight must be in 1..128 and max_width in 2..1024")
    if compile not in (None, 0, 1):
        raise ValueError("compile must be 0 or 1")
    preset = preset or os.environ.get(profiles.PRESET_ENV, "t4_16g" if target == "t4" else "ada24g_speed")
    total = props.total_memory if props is not None else None
    env = os.environ.copy()
    profile = profiles.apply_opt_profile(preset, environ=env,
                                         device_capability=(props.major, props.minor) if is_cuda else None,
                                         device_total_bytes=total)
    batch_size = min(in_flight, 8)
    compile_enabled = cuda.resolve_compile_config(env).enabled if compile is None else bool(compile)
    settings = {
        "ROOM256_GPU_ROLLOUT": "1" if is_cuda else "cpu-ref",
        "ROOM256_GPU_ROLLOUT_DEVICE": str(device),
        "ROOM256_GPU_ROLLOUT_MAX_IN_FLIGHT": str(in_flight),
        "ROOM256_GPU_ROLLOUT_WAIT_MS": "500",
        "ROOM256_ROLLOUT_ITEM_DELTA": "1",
        "UMA_PPO_FOREACH_ADAM": "1",
        "UMA_PPO_BATCHED_LOSS": "1",
        "UMA_PPO_PINNED_TRANSFER": "1",
        "UMA_ASYNC_CHECKPOINT": "1",
        "UMA_PPO_TORCH_COMPILE": str(int(compile_enabled)),
    }
    if compile_enabled:
        settings["UMA_PPO_TORCH_COMPILE_BUCKETS"] = f"{batch_size},{batch_size * max_width}"
    if not is_cuda:
        settings.update(ROOM256_ROLLOUT_DTYPE="fp32", ROOM256_ROLLOUT_ITEM_CACHE_SOFT_MIB="1",
                        ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB="1", UMA_PPO_TORCH_COMPILE_BACKEND="eager")
    env.update(settings)
    cuda.resolve_compile_config(env)
    receipt = dict(schema="room-optimization-verification/v1", target=target, architecture=architecture,
                   device_type=device.type, device=str(device), torch_version=str(torch.__version__),
                   device_name=props.name if props is not None else "Torch CPU",
                   device_total_memory=cuda.memory_units(total) if total is not None else None,
                   profile=profile.to_dict(), workload_overrides=settings, in_flight=in_flight, max_width=max_width,
                   verification_scope="cuda_hardware_verified" if is_cuda else "cpu_sim_not_cuda_verified",
                   stages={name: dict(status="skipped", passed=False) for name in STAGES},
                   nvml_polling_note=NVML_NOTE)
    output = Path(output_json).resolve() if output_json is not None else None
    scratch_parent = output.parent if output is not None else Path.cwd()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
    # The trainer import configures BLAS environment variables. Scope those
    # variables alongside the feature overrides for this synthetic workload.
    scoped_env = {**profile.env, **settings, **dict.fromkeys(
        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")}
    with _RUN_LOCK, profiles.scoped_opt_environment(scoped_env), _nvml_sampler(props) as nvml_sample:
        previous_threads = torch.get_num_threads()
        previous_bytecode_setting = sys.dont_write_bytecode
        try:
            if not is_cuda:
                torch.set_num_threads(1)
            budget = cuda.CudaMemoryBudget(device, torch=torch)
            measurements = _Measurements(torch, device, budget, receipt, nvml_sample)
            initial = measurements.snapshot()
            with _checkpoint_workspace(scratch_parent) as scratch:
                try:
                    _exercise(torch, device, receipt, measurements, scratch, in_flight,
                              max_width, batch_size, compile_enabled, env)
                except Exception as error:
                    receipt["error"] = f"{type(error).__name__}: {error}"
            final = measurements.snapshot()
        finally:
            sys.dont_write_bytecode = previous_bytecode_setting
            if not is_cuda:
                torch.set_num_threads(previous_threads)

    stages = tuple(receipt["stages"].values())
    external = max(initial.external_reserved, final.external_reserved,
                   *(stage.get("external_reserved_bytes", 0) for stage in stages))
    peak = max((max(stage.get("allocated_bytes", 0), stage.get("reserved_bytes", 0)) for stage in stages))
    gates = {name: cuda.memory_units(cuda.effective_limit_bytes(getattr(budget, name), initial.total, external))
             for name in ("target", "admission", "absolute")}
    target_ok = peak <= gates["target"]["bytes"]
    admission_ok = peak <= gates["admission"]["bytes"]
    absolute_ok = peak < gates["absolute"]["bytes"]
    all_stages_passed = all(stage["passed"] for stage in stages) and "error" not in receipt
    overall = all_stages_passed and admission_ok and absolute_ok
    receipt.update(peak_bytes=peak, peak_memory=cuda.memory_units(peak), vram_gates=gates,
                   external_reserved=cuda.memory_units(external), target_ok=target_ok,
                   admission_ok=admission_ok, absolute_ok=absolute_ok,
                   all_stages_passed=all_stages_passed, overall_passed=overall, cuda_verified=is_cuda and overall)
    if output is not None:
        output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*_DEVICE_NAMES, "cpu-sim"))
    parser.add_argument("--preset", choices=profiles.PRESETS)
    parser.add_argument("--architecture", choices=ARCHITECTURES)
    parser.add_argument("--in-flight", type=int)
    parser.add_argument("--max-width", type=int, default=24)
    parser.add_argument("--compile", type=int, choices=(0, 1))
    parser.add_argument("--output-json", type=Path)
    try:
        report = run_verification(**vars(parser.parse_args(argv)))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{report['device_name']} | {report['architecture']} | {report['verification_scope']}")
    print(f"{'Stage':<22} {'Seconds':>10} {'Peak GB':>10} {'Peak GiB':>10} {'Status':>9}")
    for name, stage in report["stages"].items():
        peak = cuda.memory_units(max(stage.get("allocated_bytes", 0), stage.get("reserved_bytes", 0)))
        print(f"{name:<22} {stage.get('seconds', 0):10.3f} {peak['decimal_gb']:10.3f} "
              f"{peak['binary_gib']:10.3f} {stage['status']:>9}")
    for name, gate in report["vram_gates"].items():
        verdict = "PASS" if report[f"{name}_ok"] else "FAIL"
        print(f"{name:<22} {'':10} {gate['decimal_gb']:10.3f} {gate['binary_gib']:10.3f} {verdict:>9}")
    ppo_rate = report["stages"]["ppo_epoch"].get("steps_per_second")
    if ppo_rate is not None:
        print(f"PPO throughput {ppo_rate:.2f} decisions/sec")
    print(f"Overall {'PASS' if report['overall_passed'] else 'FAIL'} | cuda_verified={report['cuda_verified']}")
    if "error" in report:
        print(report["error"], file=sys.stderr)
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
