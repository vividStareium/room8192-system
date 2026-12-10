"""CUDA PPO admission and precision policy with injectable memory telemetry."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib
import math
import os

import numpy as np

from .jc_joint_v3_model import CARD_DIM, FEATURE_DIM


MIB = 1024 ** 2
TARGET_GPU_BYTES = 20_000_000_000
ADMISSION_LIMIT_BYTES = 22_000_000_000
ABSOLUTE_LIMIT_BYTES = 24_000_000_000
T4_VRAM_BYTES = (12_000_000_000, 14_000_000_000, 15_000_000_000)
VRAM_DEFAULTS = (TARGET_GPU_BYTES, ADMISSION_LIMIT_BYTES, ABSOLUTE_LIMIT_BYTES)
VRAM_ENV = ("UMA_CUDA_TARGET_BYTES", "UMA_CUDA_ADMISSION_BYTES", "UMA_CUDA_ABSOLUTE_LIMIT_BYTES")
LEGACY_ABSOLUTE_ENV = "UMA_CUDA_ABSOLUTE_BYTES"
INPUT_CACHE_MAX_MIB = 768
INPUT_CACHE_MAX_FRACTION = 0.10
DEFAULT_OPTION_MICROBATCH = 2048
ADAM_SCRATCH_MAX_MIB = 512
PINNED_TRANSFER_MAX_MIB = 512
PINNED_TRANSFER_CHUNK_MIB = 128
ITEM_CACHE_HARD_MAX_MIB = 256


def memory_units(byte_count):
    return dict(bytes=byte_count, decimal_gb=byte_count / 10**9, binary_gib=byte_count / 2**30)


def effective_limit_bytes(configured_bytes, device_total_bytes, external_reserved_bytes=0):
    return min(configured_bytes, max(0, device_total_bytes - external_reserved_bytes))


def tf32_enabled(environ, default="1"):
    return environ.get("UMA_CUDA_ALLOW_TF32", environ.get("UMA_PPO_TF32", default)) == "1"


def _env_int(name, default, *, minimum=1):
    value = int(os.environ.get(name, default))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class CompileConfig:
    enabled: bool
    mode: str
    backend: str
    buckets: tuple[int, ...]
    max_variants: int


def resolve_compile_config(environ=None):
    env = os.environ if environ is None else environ
    enabled = env.get("UMA_PPO_TORCH_COMPILE", "0").strip().lower() in ("1", "true", "on")
    mode = env.get("UMA_PPO_TORCH_COMPILE_MODE", "default").strip()
    if mode != "default":
        raise ValueError('UMA_PPO_TORCH_COMPILE_MODE must be "default" (CUDA Graphs are disabled)')
    max_variants = int(env.get("UMA_PPO_TORCH_COMPILE_MAX_VARIANTS", "4"))
    if not 1 <= max_variants <= 16:
        raise ValueError("UMA_PPO_TORCH_COMPILE_MAX_VARIANTS must be in 1..16")
    raw_buckets = env.get("UMA_PPO_TORCH_COMPILE_BUCKETS")
    if raw_buckets is None:
        buckets = (16, 64, 256, 1024)[:max_variants]
    else:
        try:
            buckets = tuple(sorted({int(value) for value in raw_buckets.split(",")}))
        except ValueError as error:
            raise ValueError("UMA_PPO_TORCH_COMPILE_BUCKETS must contain positive integers") from error
        if buckets[0] < 1 or len(buckets) > max_variants:
            raise ValueError("UMA_PPO_TORCH_COMPILE_BUCKETS must be positive and fit the variant limit")
    backend = env.get("UMA_PPO_TORCH_COMPILE_BACKEND", "inductor").strip() or "inductor"
    return CompileConfig(enabled, mode, backend, buckets, max_variants)


@dataclass(frozen=True)
class PinnedTransferConfig:
    enabled: bool
    chunk_bytes: int
    max_bytes: int


def resolve_pinned_transfer_config(environ=None):
    env = os.environ if environ is None else environ
    enabled = env.get("UMA_PPO_PINNED_TRANSFER", "0").strip().lower() in ("1", "true", "on")
    chunk = PINNED_TRANSFER_CHUNK_MIB
    limit = PINNED_TRANSFER_MAX_MIB
    if enabled:
        chunk = int(env.get("UMA_PPO_PINNED_TRANSFER_CHUNK_MIB", chunk))
        limit = min(limit, int(env.get("UMA_PPO_PINNED_TRANSFER_MAX_MIB", limit)))
        if min(chunk, limit) < 1:
            raise ValueError("Pinned transfer chunk and cap must be positive")
    return PinnedTransferConfig(enabled, chunk * MIB, limit * MIB)


class PinnedTransferPool:
    """Double-buffer CUDA transfers without allocating staging tensors on the GPU."""

    def __init__(self, torch, device, *, chunk_bytes=PINNED_TRANSFER_CHUNK_MIB * MIB,
                 max_bytes=PINNED_TRANSFER_MAX_MIB * MIB, stream=None, event_factory=None):
        max_bytes = min(max_bytes, PINNED_TRANSFER_MAX_MIB * MIB)
        if min(chunk_bytes, max_bytes // 2) < 8:
            raise ValueError("Pinned transfer needs two slots of at least eight bytes")
        # A CUDA host allocator may round each slot up to a power of two.
        slot_limit = 1 << ((max_bytes // 2).bit_length() - 1)
        self.chunk_bytes = min(chunk_bytes, slot_limit) // 8 * 8
        self._torch = torch
        self._device = torch.device(device)
        self._cuda = self._device.type == "cuda"
        if not self._cuda and (stream is None or event_factory is None):
            raise ValueError("CPU transfer simulation requires a stream and event factory")
        self._stream = torch.cuda.Stream(device=device) if stream is None else stream
        make_event = torch.cuda.Event if event_factory is None else event_factory
        self._events = [make_event(), make_event()]
        self._slots = [torch.empty(self.chunk_bytes, dtype=torch.uint8, device="cpu",
                                   pin_memory=self._cuda) for _ in self._events]
        self._pending = set()

    @property
    def allocated_bytes(self):
        return len(self._slots) * self.chunk_bytes

    @contextmanager
    def _stream_context(self):
        if not self._slots:
            raise RuntimeError("Pinned transfer pool is released")
        context = nullcontext()
        if self._cuda:
            self._stream.wait_stream(self._torch.cuda.current_stream(self._device))
            context = self._torch.cuda.stream(self._stream)
        try:
            with context:
                yield
        except BaseException:
            if self._pending:
                self._stream.synchronize()
                self._pending.clear()
            raise

    def _wait(self, slot):
        if slot in self._pending:
            self._events[slot].synchronize()
            self._pending.remove(slot)

    def _copy(self, slot, target, source):
        self._pending.add(slot)
        target.copy_(source, non_blocking=True)
        self._events[slot].record(self._stream)

    def _view(self, slot, size, tensor):
        return self._slots[slot][:size * tensor.element_size()].view(tensor.dtype)

    def upload(self, source, dtype):
        """Stage and upload a NumPy array, including bounded host-side dtype conversion."""
        torch = self._torch
        source = np.asarray(source)
        array = source.reshape(-1) if source.flags.c_contiguous else source.flat
        # Allocate on the caller's stream, where the result will be used.
        target = torch.empty(source.shape, dtype=dtype, device=self._device)
        with self._stream_context(), torch.no_grad():
            flat = target.view(-1)
            stride = self.chunk_bytes // target.element_size()
            for index, start in enumerate(range(0, source.size, stride)):
                slot = index % 2
                end = min(start + stride, source.size)
                self._wait(slot)
                stage = self._view(slot, end - start, target)
                np.copyto(stage.numpy(), array[start:end], casting="unsafe")
                self._copy(slot, flat[start:end], stage)
            for slot in range(2):
                self._wait(slot)
        return target

    def download(self, tensor, dtype):
        """Export one contiguous tensor, waiting for each slot before its CPU read."""
        array = np.empty(tuple(tensor.shape), dtype=dtype)
        flat = tensor.detach().view(-1)
        output = array.reshape(-1)
        stride = self.chunk_bytes // tensor.element_size()
        queued = {}

        def consume(slot):
            self._wait(slot)
            start, end, stage = queued.pop(slot)
            np.copyto(output[start:end], stage.numpy(), casting="unsafe")

        with self._stream_context():
            for index, start in enumerate(range(0, flat.numel(), stride)):
                slot = index % 2
                end = min(start + stride, flat.numel())
                if slot in queued:
                    consume(slot)
                stage = self._view(slot, end - start, tensor)
                self._copy(slot, stage, flat[start:end])
                queued[slot] = start, end, stage
            for slot in tuple(queued):
                consume(slot)
        return array

    def release(self):
        if not self._slots:
            return
        if self._pending:
            # Also covers a failure between dispatching a copy and recording its event.
            self._stream.synchronize()
            self._pending.clear()
        self._slots.clear()
        self._events.clear()
        self._stream = None
        if self._cuda:
            empty_host_cache = getattr(getattr(self._torch, "accelerator", None), "empty_host_cache", None)
            if empty_host_cache is not None:
                empty_host_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


@dataclass(frozen=True)
class MemorySnapshot:
    total: int
    free: int
    allocated: int
    reserved: int

    @property
    def external_reserved(self):
        return max(0, self.total - self.free - max(self.allocated, self.reserved))

    @property
    def committed(self):
        return self.allocated + self.external_reserved


class CudaMemoryBudget:
    def __init__(self, device=None, *, total_bytes=None, allocated_bytes=None,
                 free_bytes=None, reserved_bytes=None, torch=None,
                 target_bytes=None, admission_bytes=None, absolute_bytes=None):
        self.device = device
        self.torch = torch
        self.overrides = total_bytes, allocated_bytes, free_bytes, reserved_bytes
        defaults = VRAM_DEFAULTS
        if total_bytes is None and getattr(device, "type", str(device).split(":")[0]) == "cuda":
            backend = torch or importlib.import_module("torch")
            if backend.cuda.get_device_capability(device) == (7, 5):
                defaults = T4_VRAM_BYTES
        values = []
        for key, explicit, default in zip(VRAM_ENV, (target_bytes, admission_bytes, absolute_bytes), defaults):
            if key == VRAM_ENV[2] and key not in os.environ:
                key = LEGACY_ABSOLUTE_ENV
            value = _env_int(key, default) if explicit is None else explicit
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer byte count")
            values.append(value)
        target, admission, absolute = values
        self.absolute = min(defaults[2], absolute)
        self.admission = min(self.absolute, admission)
        self.target = min(self.admission, target)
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

    @property
    def target_bytes(self):
        return self.target

    @property
    def admission_bytes(self):
        return self.admission

    @property
    def absolute_bytes(self):
        return self.absolute

    def effective_limit(self, configured_bytes, memory=None):
        memory = self.snapshot() if memory is None else memory
        return effective_limit_bytes(configured_bytes, memory.total, memory.external_reserved)

    def gates(self, memory=None):
        memory = self.snapshot() if memory is None else memory
        return {name: memory_units(self.effective_limit(getattr(self, name), memory))
                for name in ("target", "admission", "absolute")}

    def headroom(self, configured_bytes, memory):
        # Enforce the adapter-wide ceiling as well as the process's physical headroom.
        return min(self.effective_limit(configured_bytes, memory) - memory.allocated,
                   configured_bytes - memory.committed)

    def input_cache_budget_bytes(self, device=None, *, reserved_for_training=0):
        memory = self.snapshot(device)
        headroom = self.headroom(self.target, memory) - reserved_for_training - 1
        return max(0, min(self.cache_max, int(memory.free * INPUT_CACHE_MAX_FRACTION), headroom))

    @staticmethod
    def estimate_working_set(hidden_size, padded_options, decision_rows, dtype_bytes, width_factor):
        # Candidate activations, per-decision state and the backward workspaces.
        return math.ceil(hidden_size * dtype_bytes * (padded_options + decision_rows) * width_factor)

    @staticmethod
    def estimate_row_working_set(*, trunk_rows, padded_option_rows, card_rows, card_tokens,
                                 visible_item_rows, hidden, token, item_width, depth, dtype_bytes=4,
                                 turn_context=False, context_width=0, item_gate=False, critic_card_max=False,
                                 critic_features=False, decision_rows=0, critic_width=0, feature_width=FEATURE_DIM,
                                 compute_bytes=None):
        activations = dtype_bytes * (
            (4 + 8 * depth) * trunk_rows * hidden
            + 12 * padded_option_rows * hidden
            + 12 * card_rows * card_tokens * token
            + (7 * item_width + 8 if item_gate else 6 * item_width) * visible_item_rows
        )
        if turn_context:
            if context_width <= 0:
                raise ValueError("turn context requires a positive context width")
            activations += dtype_bytes * padded_option_rows * (2 * hidden + 4 * context_width)
        if critic_card_max:
            activations += dtype_bytes * CARD_DIM * (card_rows + 4 * padded_option_rows + 2 * trunk_rows)
        if critic_features:
            state = dtype_bytes
            compute = state if compute_bytes is None else compute_bytes
            padded, decisions = padded_option_rows, decision_rows
            activations += state * (
                feature_width * (4 * padded + 6 * decisions) + 6 * decisions * critic_width) + 2 * padded
            activations += (2 * state + compute) * 2 * feature_width * critic_width
        return activations + max(64 * MIB, int(0.15 * activations))

    def require_capacity(self, extra_bytes):
        memory = self.snapshot()
        if extra_bytes > self.headroom(self.absolute, memory):
            raise MemoryError("CUDA PPO exceeds the absolute VRAM budget")

    def compile_has_headroom(self, extra_bytes):
        memory = self.snapshot()
        return extra_bytes <= self.headroom(self.target, memory)

    def admit_option_budget(self, requested_options, largest_decision, *, hidden_size,
                            decision_rows, dtype_bytes=4, width_factor=16, extra_bytes=0):
        def estimate(options):
            return self.estimate_working_set(
                hidden_size, options, min(options, decision_rows), dtype_bytes, width_factor)

        return self.admit_estimated_options(requested_options, largest_decision, estimate, extra_bytes)

    def admit_estimated_options(self, requested_options, largest_decision, estimate, extra_bytes):
        memory = self.snapshot()
        options = max(largest_decision, self.default_options if requested_options is None else requested_options)
        headroom = self.headroom(self.admission, memory) - extra_bytes
        while True:
            if estimate(options) <= headroom:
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


def resolve_amp_mode(device, requested=None, *, torch=None, environ=None):
    """Resolve AMP and TF32 independently for the actual adapter capability."""
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return AmpMode("off")
    torch = torch or importlib.import_module("torch")
    major, _ = torch.cuda.get_device_capability(device)
    env = os.environ if environ is None else environ
    mode = env.get("UMA_PPO_AMP", "off") if requested is None else requested
    if mode not in {"off", "fp32", "auto", "bf16", "fp16"}:
        raise ValueError("UMA_PPO_AMP must be off, fp32, auto, bf16, or fp16")
    if mode in {"auto", "bf16"}:
        mode = "bf16" if major >= 8 else "fp32"
    if mode == "off":
        mode = "fp32"
    return AmpMode(mode, major >= 8 and tf32_enabled(env))
