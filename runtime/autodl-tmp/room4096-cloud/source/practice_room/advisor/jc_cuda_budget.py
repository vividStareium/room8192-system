"""CUDA PPO admission and precision policy with injectable memory telemetry."""

from dataclasses import dataclass
import importlib
import math
import os


MIB = 1024 ** 2
TARGET_GPU_BYTES = 20_000_000_000
ADMISSION_LIMIT_BYTES = 22_000_000_000
ABSOLUTE_LIMIT_BYTES = 24_000_000_000
INPUT_CACHE_MAX_MIB = 768
INPUT_CACHE_MAX_FRACTION = 0.10
DEFAULT_OPTION_MICROBATCH = 2048
ADAM_SCRATCH_MAX_MIB = 512


def _env_int(name, default, *, minimum=1):
    value = int(os.environ.get(name, default))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class MemorySnapshot:
    total: int
    free: int
    allocated: int
    reserved: int

    @property
    def committed(self):
        # Include other GPU users and driver overhead. PyTorch's unused
        # reserved blocks are available to this process.
        return max(self.allocated, self.total - self.free - max(0, self.reserved - self.allocated))


class CudaMemoryBudget:
    def __init__(self, device=None, *, total_bytes=None, allocated_bytes=None,
                 free_bytes=None, reserved_bytes=None, torch=None):
        self.device = device
        self.torch = torch
        self.overrides = total_bytes, allocated_bytes, free_bytes, reserved_bytes
        self.absolute = min(ABSOLUTE_LIMIT_BYTES, _env_int("UMA_CUDA_ABSOLUTE_BYTES", ABSOLUTE_LIMIT_BYTES))
        self.admission = min(self.absolute, _env_int("UMA_CUDA_ADMISSION_BYTES", ADMISSION_LIMIT_BYTES))
        self.target = min(self.admission, _env_int("UMA_CUDA_TARGET_BYTES", TARGET_GPU_BYTES))
        self.cache_max = min(INPUT_CACHE_MAX_MIB, _env_int(
            "UMA_CUDA_INPUT_CACHE_MAX_MIB", INPUT_CACHE_MAX_MIB, minimum=0)) * MIB
        self.default_options = _env_int("UMA_CUDA_OPTION_MICROBATCH", DEFAULT_OPTION_MICROBATCH)

    def snapshot(self, device=None):
        device = self.device if device is None else device
        total, allocated, free, reserved = self.overrides
        if total is not None and allocated is not None and free is not None:
            return MemorySnapshot(total, free, allocated, allocated if reserved is None else reserved)
        if getattr(device, "type", str(device).split(":")[0]) == "cuda":
            torch = self.torch or importlib.import_module("torch")
            if free is None:
                free, reported_total = torch.cuda.mem_get_info(device)
            else:
                reported_total = total
            if total is None:
                total = int(torch.cuda.get_device_properties(device).total_memory)
                if reported_total is not None:
                    total = min(total, reported_total)
            if allocated is None:
                allocated = torch.cuda.memory_allocated(device)
            if reserved is None:
                reserved = torch.cuda.memory_reserved(device)
        else:
            total = self.absolute if total is None else total
            allocated = 0 if allocated is None else allocated
            free = max(0, total - allocated) if free is None else free
            reserved = allocated if reserved is None else reserved
        return MemorySnapshot(total, free, allocated, reserved)

    def input_cache_budget_bytes(self, device=None, *, reserved_for_training=0):
        memory = self.snapshot(device)
        headroom = min(self.target, memory.total) - memory.committed - reserved_for_training - 1
        return max(0, min(self.cache_max, int(memory.free * INPUT_CACHE_MAX_FRACTION), headroom))

    @staticmethod
    def estimate_working_set(hidden_size, padded_options, decision_rows, dtype_bytes, width_factor):
        # Candidate activations, per-decision state and the backward workspaces.
        return math.ceil(hidden_size * dtype_bytes * (padded_options + decision_rows) * width_factor)

    def require_capacity(self, extra_bytes):
        memory = self.snapshot()
        if memory.committed + extra_bytes > min(self.absolute, memory.total):
            raise MemoryError("CUDA PPO exceeds the absolute VRAM budget")

    def admit_option_budget(self, requested_options, largest_decision, *, hidden_size,
                            decision_rows, dtype_bytes=4, width_factor=16, extra_bytes=0):
        memory = self.snapshot()
        options = max(largest_decision, self.default_options if requested_options is None else requested_options)
        base = memory.committed + extra_bytes
        limit = min(self.admission, memory.total)
        while True:
            peak = base + self.estimate_working_set(
                hidden_size, options, min(options, decision_rows), dtype_bytes, width_factor)
            if peak <= limit:
                return options
            if options == largest_decision:
                raise MemoryError("CUDA PPO cannot admit one complete decision within the VRAM budget")
            options = max(largest_decision, options // 2)

    @staticmethod
    def shrink_on_oom(current_options, largest_decision):
        return min(current_options, max(128, largest_decision, current_options // 2))


@dataclass(frozen=True)
class AmpMode:
    mode: str
    tf32: bool = False


def resolve_amp_mode(device, requested=None, *, torch=None):
    """Resolve AMP and TF32 independently for the actual adapter capability."""
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return AmpMode("off")
    torch = torch or importlib.import_module("torch")
    major, _ = torch.cuda.get_device_capability(device)
    mode = os.environ.get("UMA_PPO_AMP", "off") if requested is None else requested
    if mode not in {"off", "fp32", "auto", "bf16", "fp16"}:
        raise ValueError("UMA_PPO_AMP must be off, fp32, auto, bf16, or fp16")
    if mode in {"auto", "bf16"}:
        mode = "bf16" if major >= 8 else "fp32"
    if mode == "off":
        mode = "fp32"
    return AmpMode(mode, major >= 8 and os.environ.get("UMA_PPO_TF32", "1") == "1")
