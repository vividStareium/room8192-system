"""Round 4 optimizer presets and their startup safety checks."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os

from . import jc_cuda_budget as cuda


PRESET_ENV = "UMA_OPT_PRESET"
_LEGACY = {
    **dict.fromkeys((
        "UMA_PPO_BATCHED_LOSS", "ROOM256_GPU_ROLLOUT", "ROOM256_ROLLOUT_ITEM_DELTA",
        "UMA_PERSISTENT_WORKERS", "UMA_ROLLOUT_ASYNC_ARCHIVE", "UMA_ASYNC_CHECKPOINT",
        "UMA_PPO_PINNED_TRANSFER", "UMA_PPO_FOREACH_ADAM", "UMA_PPO_TORCH_COMPILE",
        "UMA_PPO_RL_STABILITY", "UMA_PPO_POPART",
        "UMA_DECISION_READ_CACHE", "UMA_INCREMENTAL_PANEL_PROJ", "UMA_ROLLOUT_ASYNC_COMPRESS",
    ), "0"),
    "UMA_PPO_AMP": "off",
    "UMA_PPO_AUDIT_MODE": "hybrid",
    "UMA_PPO_TORCH_COMPILE_MODE": "default",
    "UMA_PPO_TORCH_COMPILE_MAX_VARIANTS": "4",
    "ROOM256_ROLLOUT_DTYPE": "auto",
    "ROOM256_GPU_ROLLOUT_MAX_BATCH": "32",
    "ROOM256_GPU_ROLLOUT_MAX_IN_FLIGHT": "64",
    "ROOM256_ROLLOUT_ITEM_CACHE_SOFT_MIB": "128",
    "ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB": str(cuda.ITEM_CACHE_HARD_MAX_MIB),
    "ROOM256_ROLLOUT_ITEM_CPU_CACHE_MIB": "64",
    "ROOM256_WORKER_CONCURRENCY": "1",
    "UMA_PPO_PINNED_TRANSFER_CHUNK_MIB": str(cuda.PINNED_TRANSFER_CHUNK_MIB),
    "UMA_PPO_PINNED_TRANSFER_MAX_MIB": str(cuda.PINNED_TRANSFER_MAX_MIB),
    "UMA_CUDA_ADAM_SCRATCH_MAX_MIB": str(cuda.ADAM_SCRATCH_MAX_MIB),
    "UMA_PPO_FAIL_HEAD_COEF": "0",
    "UMA_PPO_COND_VALUE_COEF": "0",
    "UMA_PPO_BIMODAL_BLEND_ALPHA": "0.0",
    "UMA_PPO_BIMODAL_DETACH_TRUNK": "1",
    "UMA_PPO_PBRS_MODE": "off",
}
_SPEED = {
    **_LEGACY,
    **dict.fromkeys((
        "UMA_PPO_BATCHED_LOSS", "ROOM256_GPU_ROLLOUT", "ROOM256_ROLLOUT_ITEM_DELTA",
        "UMA_PERSISTENT_WORKERS", "UMA_ROLLOUT_ASYNC_ARCHIVE", "UMA_ASYNC_CHECKPOINT",
        "UMA_PPO_PINNED_TRANSFER", "UMA_PPO_FOREACH_ADAM",
        "UMA_DECISION_READ_CACHE", "UMA_INCREMENTAL_PANEL_PROJ", "UMA_ROLLOUT_ASYNC_COMPRESS",
    ), "1"),
    "UMA_PPO_AMP": "bf16",
    "ROOM256_ROLLOUT_DTYPE": "bf16",
    "ROOM256_WORKER_CONCURRENCY": "2",
}
_PRESETS = {
    "legacy": _LEGACY,
    "ada24g_speed": _SPEED,
    "ada24g_balanced": {
        **_SPEED,
        "UMA_PPO_RL_STABILITY": "1",
        "UMA_PPO_FAIL_HEAD_COEF": "0.25",
        "UMA_PPO_COND_VALUE_COEF": "0.5",
    },
    "t4_16g": {
        **_SPEED,
        "UMA_PPO_AMP": "fp16",
        "ROOM256_ROLLOUT_DTYPE": "fp16",
        "ROOM256_GPU_ROLLOUT_MAX_BATCH": "16",
        "ROOM256_GPU_ROLLOUT_MAX_IN_FLIGHT": "32",
        "ROOM256_ROLLOUT_ITEM_CACHE_SOFT_MIB": "64",
        "ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB": "128",
    },
}
PRESETS = tuple(_PRESETS)


@dataclass(frozen=True)
class OptProfileReceipt:
    preset: str
    maturity: str
    env: dict
    overrides: dict
    vram_gates: dict
    safety_checks: dict

    def to_dict(self):
        return asdict(self)


def resolve_opt_profile(preset=None, *, environ=None, device_capability=None, device_total_bytes=None):
    source = os.environ if environ is None else environ
    preset = source.get(PRESET_ENV, "legacy") if preset is None else preset
    if preset not in _PRESETS:
        raise ValueError(f"{PRESET_ENV} must be one of {', '.join(PRESETS)}")
    if device_total_bytes is not None and (type(device_total_bytes) is not int or device_total_bytes < 1):
        raise ValueError("device_total_bytes must be a positive integer byte count")

    capability = tuple(device_capability) if device_capability is not None else None
    t4 = preset == "t4_16g" or capability == (7, 5)
    defaults = dict(_PRESETS[preset])
    if t4 and preset == "legacy":
        defaults["ROOM256_ROLLOUT_DTYPE"] = "fp32"
    defaults["UMA_CUDA_ALLOW_TF32"] = "0" if t4 or (capability and capability[0] < 8) else "1"
    limits = cuda.T4_VRAM_BYTES if t4 else cuda.VRAM_DEFAULTS
    physical_cap = device_total_bytes if device_total_bytes is not None else cuda.ABSOLUTE_LIMIT_BYTES
    defaults.update((key, str(min(value, physical_cap))) for key, value in zip(cuda.VRAM_ENV, limits))

    extra = ("UMA_PPO_TORCH_COMPILE_BACKEND", "UMA_PPO_TORCH_COMPILE_BUCKETS")
    overrides = {key: str(source[key]) for key in (*defaults, *extra) if key in source}
    aliases = {cuda.LEGACY_ABSOLUTE_ENV: cuda.VRAM_ENV[2], "UMA_PPO_TF32": "UMA_CUDA_ALLOW_TF32"}
    for alias, canonical in aliases.items():
        if alias in source:
            overrides[alias] = str(source[alias])
            overrides.setdefault(canonical, overrides[alias])
    env = {**defaults, **overrides, PRESET_ENV: preset}

    gates = []
    for key in cuda.VRAM_ENV:
        value = int(env[key])
        cap = min(physical_cap, limits[2])
        if not 1 <= value <= cap:
            raise ValueError(f"{key} must be in 1..{cap} decimal bytes")
        gates.append(value)
    if cuda.LEGACY_ABSOLUTE_ENV in overrides and not 1 <= int(overrides[cuda.LEGACY_ABSOLUTE_ENV]) <= cap:
        raise ValueError(f"{cuda.LEGACY_ABSOLUTE_ENV} must be in 1..{cap} decimal bytes")
    if not gates[0] <= gates[1] <= gates[2]:
        raise ValueError("CUDA VRAM gates must satisfy target <= admission <= absolute")

    compile_config = cuda.resolve_compile_config(env)
    if "cudagraph" in compile_config.backend.lower():
        raise ValueError("CUDA Graphs are disabled")
    amp = env["UMA_PPO_AMP"]
    dtype = env["ROOM256_ROLLOUT_DTYPE"]
    if amp not in {"off", "auto", "fp32", "fp16", "bf16"}:
        raise ValueError("invalid UMA_PPO_AMP")
    if dtype not in {"auto", "fp32", "fp64", "fp16", "bf16", "float32", "float64", "float16", "bfloat16"}:
        raise ValueError("invalid ROOM256_ROLLOUT_DTYPE")
    tf32 = env["UMA_CUDA_ALLOW_TF32"]
    if tf32 not in {"0", "1"} or env.get("UMA_PPO_TF32", "0") not in {"0", "1"}:
        raise ValueError("TF32 must be configured as 0 or 1")
    if t4 and (amp not in {"fp16", "off"} or dtype not in {"fp16", "float16", "fp32", "float32"}
               or tf32 != "0" or env.get("UMA_PPO_TF32", "0") != "0"):
        raise ValueError("T4/SM75 forbids BF16 and TF32; use PPO fp16/off and rollout fp16/fp32")
    if env["UMA_PPO_AUDIT_MODE"] not in {"strict_cpu64", "hybrid", "legacy", "gpu"}:
        raise ValueError("UMA_PPO_AUDIT_MODE must enable PPO correctness auditing")
    for key, cap, minimum in (
        ("UMA_CUDA_ADAM_SCRATCH_MAX_MIB", cuda.ADAM_SCRATCH_MAX_MIB, 1),
        ("UMA_PPO_PINNED_TRANSFER_MAX_MIB", cuda.PINNED_TRANSFER_MAX_MIB, 1),
        ("ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB", cuda.ITEM_CACHE_HARD_MAX_MIB, 0),
    ):
        if not minimum <= int(env[key]) <= cap:
            raise ValueError(f"{key} must be in {minimum}..{cap} MiB")
    if not 0 <= int(env["ROOM256_ROLLOUT_ITEM_CACHE_SOFT_MIB"]) <= int(env["ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB"]):
        raise ValueError("rollout item cache requires 0 <= soft MiB <= hard MiB")

    return OptProfileReceipt(
        preset, "baseline" if preset == "legacy" else "experimental", env, overrides,
        dict(zip(("target", "admission", "absolute"), map(cuda.memory_units, gates), strict=True)),
        dict(vram_gates_valid=True, cuda_graphs_disabled=True, allow_tf32=cuda.tf32_enabled(env),
             ppo_audit_mode=env["UMA_PPO_AUDIT_MODE"], rollout_audit_preserved=True, memory_caps_valid=True),
    )


def apply_opt_profile(preset=None, *, environ=None, device_capability=None, device_total_bytes=None):
    """Apply the selected profile in place. An unset profile leaves the mapping alone."""
    target = os.environ if environ is None else environ
    if preset is None and PRESET_ENV not in target:
        return None
    receipt = resolve_opt_profile(preset, environ=target, device_capability=device_capability,
                                  device_total_bytes=device_total_bytes)
    target.update(receipt.env)
    return receipt


@contextmanager
def scoped_opt_environment(settings):
    """Restore the affected process settings after a trainer or harness run."""
    previous = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
