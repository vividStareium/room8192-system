"""Single-owner batched Torch rollout inference spanning CPU worker processes.

Enabled explicitly via environment variable ``ROOM256_GPU_ROLLOUT``:
- unset / ``0`` / ``false`` / ``off``: disabled (standard per-worker CPU NumPy).
- ``1`` / ``true`` / ``on`` / ``cuda`` / ``cuda:N``: Linux/CUDA single-GPU-owner
  batched inference with capability-aware precision.
- ``cpu-ref`` / ``cpu_ref`` / ``torch-cpu``: Torch CPU reference mode with
  FP64 by default, using the same IPC and batching pipeline.

``ROOM256_ROLLOUT_DTYPE`` selects auto, bf16, fp16, fp32, or fp64.

Workers pack legal option arrays on CPU, preserve their own per-episode policy
RNG and legality checks, and send packed numeric buffers over dedicated duplex
pipes to one frozen-weight inference owner in the parent process.
"""

from __future__ import annotations

import atexit
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
import importlib
import logging
import math
import multiprocessing
from operator import matmul
import os
from pathlib import Path
import re
import struct
import sys
import threading
from time import monotonic, perf_counter
from typing import Any

import numpy as np

from . import jc_joint_v3_model as v3
from . import jc_ppo_deep as deep
from . import jc_cuda_budget as cuda_budget
from .jc_popart import PopArtState, denormalize_critic_value
from .jc_ppo_torch import _cuda_precision


ENV_MODE = "ROOM256_GPU_ROLLOUT"
ENV_DEVICE = "ROOM256_GPU_ROLLOUT_DEVICE"
ENV_MAX_BATCH = "ROOM256_GPU_ROLLOUT_MAX_BATCH"
ENV_MAX_OPTIONS = "ROOM256_GPU_ROLLOUT_MAX_OPTIONS"
ENV_WAIT_MS = "ROOM256_GPU_ROLLOUT_WAIT_MS"
ENV_TIMEOUT_S = "ROOM256_GPU_ROLLOUT_TIMEOUT_S"
ENV_PREFER_PHASE = "ROOM256_GPU_ROLLOUT_PREFER_PHASE"
ENV_MAX_IN_FLIGHT = "ROOM256_GPU_ROLLOUT_MAX_IN_FLIGHT"
ENV_DETERMINISTIC = "ROOM256_GPU_ROLLOUT_DETERMINISTIC"
ENV_DTYPE = "ROOM256_ROLLOUT_DTYPE"
ENV_ITEM_DELTA = "ROOM256_ROLLOUT_ITEM_DELTA"
ENV_ITEM_CACHE_SOFT_MIB = "ROOM256_ROLLOUT_ITEM_CACHE_SOFT_MIB"
ENV_ITEM_CACHE_HARD_MIB = "ROOM256_ROLLOUT_ITEM_CACHE_HARD_MIB"
ENV_ITEM_CPU_CACHE_MIB = "ROOM256_ROLLOUT_ITEM_CPU_CACHE_MIB"

PROTOCOL_VERSION_V1 = 1
PROTOCOL_VERSION_V2 = 2
PROTOCOL_VERSION_V3 = 3
PROTOCOL_VERSION = PROTOCOL_VERSION_V2

_MSG_HELLO = 1
_MSG_ACK = 2
_MSG_INFER = 3
_MSG_STATE = 4
_MSG_RESULT = 5
_MSG_ERROR = 6
_MSG_REBIND = 7
_MSG_EP_END = 8
_MSG_RESYNC = 9

_STATE_IDLE = 0
_STATE_ACTIVE = 1
_STATE_BYE = 2

_HELLO_STRUCT = struct.Struct("<BBII")
_ACK_STRUCT = struct.Struct("<BB")
_ACK_STRUCT_V2 = struct.Struct("<BBBq")
_REBIND_STRUCT = struct.Struct("<BBIQ")
_REBIND_ACK_ID = struct.Struct("<I")
_STATE_STRUCT = struct.Struct("<BBB")
_INFER_STRUCT_V1 = struct.Struct("<BBIIIIIIIIII")
_INFER_STRUCT = _INFER_STRUCT_V1
_INFER_STRUCT_V2 = struct.Struct("<BBBIIIIIIIIII")
_INFER_STRUCT_V3 = struct.Struct("<BBB14I")
_RESULT_STRUCT = struct.Struct("<BIdI")
_ERROR_STRUCT = struct.Struct("<BII")
_EP_END_STRUCT = struct.Struct("<BBQII")
_RESYNC_STRUCT = struct.Struct("<BIII")

_WIRE_DTYPES = (np.dtype("<f8"), np.dtype("<f4"))
_DTYPE_ALIASES = {
    "bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "float16": "float16",
    "fp32": "float32", "float32": "float32", "fp64": "float64", "float64": "float64",
}
_OPTION_LIMIT = 65536
_NUMERICAL_PREFIX = "numerical rollout error: "
_SHADOW_MAX_INFLIGHT_BATCHES = 8
_SHADOW_MAX_INFLIGHT_BYTES = 64 * 1024 * 1024
_SHADOW_DRAIN_TIMEOUT_S = 30.0
_LOG = logging.getLogger(__name__)
_DECK_PHASE = v3.KINDS.index("deck")
_CONTEXT_BRANCH = deep._CONTEXT_BRANCH
_DISABLED_VALUES = frozenset({"", "0", "false", "off", "no"})
_CUDA_ENABLE_VALUES = frozenset({"1", "true", "on", "yes"})
_CPU_REF_VALUES = frozenset({"cpu-ref", "cpu_ref", "torch-cpu"})

_ACTIVE_CLIENT: ContextVar["RolloutInferenceClient | None"] = ContextVar(
    "room256_rollout_client", default=None
)
_ACTIVE_EPISODE_ID: ContextVar[int] = ContextVar("room256_rollout_episode_id", default=0)
_WORKER_CLIENT: "RolloutInferenceClient | None" = None


@dataclass(frozen=True)
class RolloutConfig:
    enabled: bool
    mode: str  # "disabled", "cuda", "cpu-ref"
    requested: str
    backend: str  # "numpy", "cuda", "torch-cpu"
    device: str  # "cpu", "cuda:N"
    index: int
    name: str
    dtype: str
    torch_version: str | None
    max_batch_decisions: int
    max_batch_options: int
    batch_wait_ms: float
    request_timeout_s: float
    cpu_fallback: bool = False
    audit_episode_id: int | None = None
    prefer_phase: bool = True
    allow_tf32: bool = False
    max_in_flight: int = 64
    deterministic: bool = False
    blend_alpha: float = 0.0
    popart_state: PopArtState | None = None
    item_delta: bool = False
    item_cache_soft_mib: int = 128
    item_cache_hard_mib: int = 256
    item_cpu_cache_mib: int = 64
    record_blend_alpha: bool = False

    def __post_init__(self):
        object.__setattr__(self, "max_in_flight", min(128, max(1, self.max_in_flight)))
        if self.deterministic:
            object.__setattr__(self, "max_batch_decisions", 1)
        if not math.isfinite(self.blend_alpha) or not 0.0 <= self.blend_alpha <= 1.0:
            raise ValueError("rollout blend_alpha must be in [0, 1]")
        gpu_limit = cuda_budget.ABSOLUTE_LIMIT_BYTES // cuda_budget.MIB if self.backend == "cuda" else 256
        if not 0 <= self.item_cache_soft_mib <= self.item_cache_hard_mib <= gpu_limit:
            raise ValueError(f"rollout item cache requires 0 <= soft MiB <= hard MiB <= {gpu_limit}")
        if self.item_cpu_cache_mib < 0:
            raise ValueError("rollout CPU item cache MiB must be nonnegative")
        if self.popart_state is not None:
            if self.blend_alpha:
                raise ValueError("PopArt cannot be combined with blend_alpha > 0")
            if not isinstance(self.popart_state, PopArtState):
                raise ValueError("popart_state must be a PopArtState")
            object.__setattr__(self, "popart_state", PopArtState.from_dict(self.popart_state.to_dict()))

    def info(self) -> dict[str, Any]:
        source = Path(__file__).resolve()
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        data = {
            "enabled": self.enabled,
            "mode": self.mode,
            "requested": self.requested,
            "backend": self.backend,
            "device": self.device,
            "index": self.index,
            "name": self.name,
            "dtype": self.dtype,
            "worker_device": "cpu",
            "cpu_fallback": self.cpu_fallback,
            "max_batch_decisions": self.max_batch_decisions,
            "max_batch_options": self.max_batch_options,
            "batch_wait_ms": self.batch_wait_ms,
            "prefer_phase": self.prefer_phase,
            "request_timeout_s": self.request_timeout_s,
            "max_in_flight": self.max_in_flight,
            "deterministic": self.deterministic,
            "source_sha256": source_sha,
        }
        if self.audit_episode_id is not None:
            data.update(audit_episode_id=self.audit_episode_id, audit_dtype="float64")
        if self.torch_version is not None:
            data["torch_version"] = self.torch_version
        if self.record_blend_alpha or self.blend_alpha:
            data["blend_alpha"] = self.blend_alpha
        if self.popart_state is not None:
            data["popart_state"] = self.popart_state.to_dict()
        if self.item_delta:
            data.update(item_delta=True, item_cache_soft_mib=self.item_cache_soft_mib,
                        item_cache_hard_mib=self.item_cache_hard_mib, item_cpu_cache_mib=self.item_cpu_cache_mib)
        return data

    def collection_device_label(self) -> str:
        if not self.enabled:
            return "cpu"
        if self.mode == "cuda":
            return self.device
        return "torch-cpu"


def _torch():
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required when ROOM256_GPU_ROLLOUT is enabled"
        ) from exc


def _parse_int_env(environ, name: str, default: int, low: int, high: int, *, clamp=False) -> int:
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer in {low}..{high}, got {raw!r}") from exc
    if clamp:
        return min(high, max(low, value))
    if not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}, got {value}")
    return value


def _parse_float_env(environ, name: str, default: float, low: float, high: float) -> float:
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite float in {low}..{high}, got {raw!r}") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite float in {low}..{high}, got {value}")
    return value


def _probe_torch_device(torch, native_device, dtype, spec: str):
    probe = torch.ones(1, device=native_device, dtype=dtype)
    if probe.device != native_device or float((probe + probe).cpu()[0]) != 2.0:
        raise RuntimeError(f"rollout inference device probe failed: {spec}")


def _resolve_dtype(environ, device, torch):
    requested = str(environ.get(ENV_DTYPE, "auto")).strip().lower() or "auto"
    if requested != "auto" and requested not in _DTYPE_ALIASES:
        raise ValueError(f"{ENV_DTYPE} must be auto, bf16, fp16, fp32, or fp64")
    if device.type == "cpu":
        return _DTYPE_ALIASES.get(requested, "float64"), False
    dtype = _DTYPE_ALIASES.get(requested)
    if dtype in ("float32", "float64"):
        return dtype, False
    mode = {"auto": "auto", "bf16": "bf16", "bfloat16": "bf16",
            "fp16": "fp16", "float16": "fp16"}[requested]
    amp = cuda_budget.resolve_amp_mode(device, mode, torch=torch, environ=environ)
    if mode == "bf16" and amp.mode != "bf16":
        raise ValueError(f"{ENV_DTYPE}=bf16 requires native CUDA bfloat16 support (SM80+)")
    return _DTYPE_ALIASES[amp.mode], amp.tf32


def resolve_config(environ=None, *, update_device: str | None = None, popart_state=None) -> RolloutConfig:
    """Resolve and strictly validate ROOM256_GPU_ROLLOUT configuration.

    Never falls back to CPU if CUDA rollout was requested.
    """
    env = os.environ if environ is None else environ
    raw_mode = env.get(ENV_MODE)
    normalized = "" if raw_mode is None else str(raw_mode).strip().lower()

    max_batch = _parse_int_env(env, ENV_MAX_BATCH, 32, 1, 256)
    max_options = _parse_int_env(env, ENV_MAX_OPTIONS, 4096, 32, _OPTION_LIMIT)
    wait_ms = _parse_float_env(env, ENV_WAIT_MS, 1.0, 0.0, 500.0)
    timeout_s = _parse_float_env(env, ENV_TIMEOUT_S, 60.0, 0.1, 3600.0)
    prefer_phase = bool(_parse_int_env(env, ENV_PREFER_PHASE, 1, 0, 1))

    limits = {
        "max_in_flight": _parse_int_env(env, ENV_MAX_IN_FLIGHT, 64, 1, 128, clamp=True),
        "deterministic": bool(_parse_int_env(env, ENV_DETERMINISTIC, 0, 0, 1)),
        "blend_alpha": _parse_float_env(env, "UMA_PPO_BIMODAL_BLEND_ALPHA", 0.0, 0.0, 1.0),
        "record_blend_alpha": "UMA_PPO_BIMODAL_BLEND_ALPHA" in env,
        "popart_state": popart_state,
    }
    item_delta = str(env.get(ENV_ITEM_DELTA, "0")).strip().lower()
    if item_delta not in _DISABLED_VALUES | {"1", "true", "on"}:
        raise ValueError(f"{ENV_ITEM_DELTA} must be 0, 1, false, true, off, or on")
    if item_delta in {"1", "true", "on"}:
        max_mib = cuda_budget.ITEM_CACHE_HARD_MAX_MIB
        limits.update(
            item_delta=True,
            item_cache_soft_mib=_parse_int_env(env, ENV_ITEM_CACHE_SOFT_MIB, 128, 0, max_mib),
            item_cache_hard_mib=_parse_int_env(env, ENV_ITEM_CACHE_HARD_MIB, 256, 0, max_mib),
            item_cpu_cache_mib=_parse_int_env(env, ENV_ITEM_CPU_CACHE_MIB, 64, 0, sys.maxsize // cuda_budget.MIB),
        )

    if normalized in _DISABLED_VALUES:
        return RolloutConfig(
            enabled=False,
            mode="disabled",
            requested="0" if raw_mode is None else str(raw_mode),
            backend="numpy",
            device="cpu",
            index=0,
            name="CPU NumPy (per-worker)",
            dtype="float64",
            torch_version=None,
            max_batch_decisions=max_batch,
            max_batch_options=max_options,
            batch_wait_ms=wait_ms,
            request_timeout_s=timeout_s,
            cpu_fallback=False,
            prefer_phase=prefer_phase,
            **limits,
        )

    device_env = env.get(ENV_DEVICE)
    device_env_clean = None if device_env is None or not str(device_env).strip() else str(device_env).strip().lower()

    if normalized in _CPU_REF_VALUES:
        if device_env_clean not in (None, "cpu", "torch-cpu"):
            raise ValueError(
                f"{ENV_DEVICE}={device_env!r} conflicts with {ENV_MODE}={raw_mode!r}"
            )
        torch = _torch()
        native = torch.device("cpu")
        dtype, allow_tf32 = _resolve_dtype(env, native, torch)
        _probe_torch_device(torch, native, getattr(torch, dtype), "torch-cpu")
        return RolloutConfig(
            enabled=True,
            mode="cpu-ref",
            requested=str(raw_mode),
            backend="torch-cpu",
            device="cpu",
            index=0,
            name="Torch CPU (reference)",
            dtype=dtype,
            torch_version=str(torch.__version__),
            max_batch_decisions=max_batch,
            max_batch_options=max_options,
            batch_wait_ms=wait_ms,
            request_timeout_s=timeout_s,
            cpu_fallback=False,
            prefer_phase=prefer_phase,
            **limits,
            allow_tf32=allow_tf32,
        )

    is_cuda_spec = re.fullmatch(r"cuda(?::[0-9]+)?", normalized) is not None
    if normalized in _CUDA_ENABLE_VALUES or is_cuda_spec:
        if not sys.platform.startswith("linux"):
            raise RuntimeError(
                f"{ENV_MODE}={raw_mode!r} requires Linux with CUDA "
                f"(current platform: {sys.platform}); use {ENV_MODE}=cpu-ref for offline CPU tests"
            )
        if is_cuda_spec:
            cuda_spec = normalized
            if device_env_clean is not None and device_env_clean != cuda_spec:
                raise ValueError(
                    f"{ENV_DEVICE}={device_env!r} conflicts with {ENV_MODE}={raw_mode!r}"
                )
        elif device_env_clean is not None:
            if re.fullmatch(r"cuda(?::[0-9]+)?", device_env_clean) is None:
                raise ValueError(
                    f"{ENV_DEVICE} must be cuda[:N], got {device_env!r}"
                )
            cuda_spec = device_env_clean
        elif isinstance(update_device, str) and re.fullmatch(r"cuda(?::[0-9]+)?", update_device):
            cuda_spec = update_device
        else:
            cuda_spec = "cuda:0"

        _, _, suffix = cuda_spec.partition(":")
        index = int(suffix or 0)
        torch = _torch()
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(
                f"{ENV_MODE}={raw_mode!r} requested CUDA device {cuda_spec}, "
                f"but CUDA is unavailable (cuda_available={torch.cuda.is_available()}, "
                f"device_count={torch.cuda.device_count() if torch.cuda.is_available() else 0})"
            )
        native = torch.device("cuda", index)
        dtype, allow_tf32 = _resolve_dtype(env, native, torch)
        _probe_torch_device(torch, native, getattr(torch, dtype), f"cuda:{index}")
        gpu_name = torch.cuda.get_device_name(index)
        return RolloutConfig(
            enabled=True,
            mode="cuda",
            requested=str(raw_mode),
            backend="cuda",
            device=f"cuda:{index}",
            index=index,
            name=str(gpu_name),
            dtype=dtype,
            torch_version=str(torch.__version__),
            max_batch_decisions=max_batch,
            max_batch_options=max_options,
            batch_wait_ms=_parse_float_env(env, ENV_WAIT_MS, 2.0, 0.0, 500.0),
            request_timeout_s=timeout_s,
            cpu_fallback=False,
            prefer_phase=prefer_phase,
            **limits,
            allow_tf32=allow_tf32,
        )

    raise ValueError(
        f"unsupported {ENV_MODE} value {raw_mode!r}; expected 0, 1, cuda[:N], or cpu-ref"
    )


def active_client() -> "RolloutInferenceClient | None":
    client = _ACTIVE_CLIENT.get()
    return client if client is not None else _WORKER_CLIENT


def set_worker_client(client: "RolloutInferenceClient | None") -> None:
    global _WORKER_CLIENT
    _WORKER_CLIENT = client


@contextmanager
def use_client(client: "RolloutInferenceClient | None"):
    token = _ACTIVE_CLIENT.set(client)
    try:
        yield client
    finally:
        _ACTIVE_CLIENT.reset(token)


@contextmanager
def episode_scope(episode_id: int = 0):
    """Mark a worker as actively issuing rollout decisions for an episode.

    Exiting this scope (e.g. before terminal native timing) notifies the server
    so other active workers never wait on this worker during coalesce windows.
    """
    client = active_client()
    ep_token = _ACTIVE_EPISODE_ID.set(int(episode_id) & 0xFFFFFFFF)
    try:
        with client.episode_scope(_ACTIVE_EPISODE_ID.get()) if client is not None else nullcontext():
            yield
    finally:
        _ACTIVE_EPISODE_ID.reset(ep_token)


@dataclass(frozen=True)
class _ItemDelta:
    generation: int
    seq: int
    base_count: int
    new_rows: np.ndarray
    item_ids: np.ndarray


@dataclass
class _InferRequest:
    slot: int
    req_id: int
    episode_id: int
    phase: int
    n_opts: int
    m_cards: int
    features: np.ndarray
    cards: np.ndarray
    peer_weights: np.ndarray
    pool_weights: np.ndarray
    occupancy: np.ndarray
    card_indices: np.ndarray | None
    side: np.ndarray | None
    visible_global: np.ndarray | None
    visible_items: np.ndarray | None
    enqueued_at: float
    item_delta: _ItemDelta | None = None
    item_cache_entry: _CachedItemEpisode | None = None
    v2_wire_bytes: int = 0


class _RolloutContractError(ValueError):
    pass


class _NumericalError(ValueError):
    pass


def _dense_fields(req):
    return req.features, req.cards, req.peer_weights, req.pool_weights, req.occupancy


def _dense_shapes(n_opts, m_cards):
    return (
        (n_opts, v3.FEATURE_DIM), (m_cards, v3.MAX_CARDS, v3.CARD_DIM),
        (m_cards, v3.MAX_CARDS, v3.MAX_CARDS), (m_cards, v3.POOL_COUNT, v3.MAX_CARDS),
        (m_cards, v3.POOL_COUNT),
    )


def _check_header_counts(phase, n_opts, m_cards):
    if not 0 <= phase < len(v3.KINDS) or not (
        1 <= n_opts <= _OPTION_LIMIT and 1 <= m_cards <= _OPTION_LIMIT
    ):
        raise _RolloutContractError("invalid phase, option count, or card count in inference request")


def _check_card_indices(indices, n_opts, m_cards):
    if indices is None:
        if m_cards != n_opts:
            raise _RolloutContractError("m_cards must equal n_opts when card_indices are omitted")
    elif (indices.shape != (n_opts,) or indices.dtype.kind not in "iu"
          or int(indices.min()) < 0 or int(indices.max()) >= m_cards):
        raise _RolloutContractError("invalid shape or out-of-bounds card_indices in inference request")


def _check_contract(req, *, has_context, has_visible):
    _check_header_counts(req.phase, req.n_opts, req.m_cards)
    if any(field.shape != shape for field, shape in zip(
        _dense_fields(req), _dense_shapes(req.n_opts, req.m_cards), strict=True
    )):
        raise _RolloutContractError("invalid dense input shapes in inference request")
    _check_card_indices(req.card_indices, req.n_opts, req.m_cards)
    if req.side is None:
        if has_context and req.phase in _CONTEXT_BRANCH:
            raise _RolloutContractError("context phase requires decision_features side input")
    elif req.side.shape != (req.n_opts, deep.CONTEXT_DIM):
        raise _RolloutContractError("invalid decision_features shape")
    if req.item_delta is not None and req.visible_global is not None and req.visible_items is None:
        if req.visible_global.shape != (1, deep._GLOBAL_DIM):
            raise _RolloutContractError("invalid visible_state shapes")
    elif req.visible_global is None or req.visible_items is None:
        if has_visible or req.visible_global is not req.visible_items:
            raise _RolloutContractError("inference request requires complete visible_state inputs")
    elif (req.visible_global.shape != (1, deep._GLOBAL_DIM) or req.visible_items.ndim != 2
          or req.visible_items.shape[1] != deep._ITEM_DIM):
        raise _RolloutContractError("invalid visible_state shapes")


def _require_finite(array, field):
    if array is not None and not np.isfinite(array).all():
        raise _NumericalError(f"nonfinite {field} in rollout inference request")


def _as_c_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype="<f8")


def _encode_v3(fields, dtype_code, parts, delta):
    payload_length = sum(memoryview(part).nbytes for part in parts)
    payload_length += delta.new_rows.nbytes + delta.item_ids.nbytes
    header = _INFER_STRUCT_V3.pack(
        _MSG_INFER, PROTOCOL_VERSION_V3, dtype_code, *fields,
        delta.generation, delta.seq, delta.base_count, len(delta.new_rows), len(delta.item_ids), payload_length,
    )
    return b"".join((header, *parts, delta.new_rows, delta.item_ids))


def _encode_infer_request(
    req_id: int,
    episode_id: int,
    phase: int,
    pack: tuple,
    card_indices: np.ndarray | None,
    *,
    version: int = PROTOCOL_VERSION,
    dtype_code: int = 0,
    delta: _ItemDelta | None = None,
) -> bytes:
    if version not in (PROTOCOL_VERSION_V1, PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3) or dtype_code not in (0, 1):
        raise _RolloutContractError("unsupported protocol version or request dtype")
    if (version == PROTOCOL_VERSION_V3) != (delta is not None):
        raise _RolloutContractError("IPC v3 requires episode item delta metadata")
    if version == PROTOCOL_VERSION_V1 and dtype_code != 0:
        raise _RolloutContractError("IPC v1 requires float64")
    if len(pack) not in (5, 6, 9):
        raise _RolloutContractError("invalid inference option pack")
    dtype = _WIRE_DTYPES[dtype_code]
    dense_fields = tuple(np.asarray(field) for field in pack[:5])
    n_opts, m_cards = len(dense_fields[0]), len(dense_fields[1])
    _check_header_counts(phase, n_opts, m_cards)
    if tuple(field.shape for field in dense_fields) != _dense_shapes(n_opts, m_cards):
        raise _RolloutContractError("invalid dense input shapes in inference request")
    # Narrowing can turn finite float64 into infinity. The receiver's finite
    # check rejects it along with any infinities or NaNs already in the pack.
    with np.errstate(over="ignore", invalid="ignore") if dtype_code else nullcontext():
        arrays = ([np.concatenate([field.ravel() for field in dense_fields], dtype=dtype)] if dtype_code
                  else [np.ascontiguousarray(field, dtype=dtype) for field in dense_fields])
        has_side = len(pack) >= 6 and phase in _CONTEXT_BRANCH
        has_visible = len(pack) == 9
        side = np.ascontiguousarray(pack[5], dtype=dtype) if has_side else None
        if side is not None and side.shape != (n_opts, deep.CONTEXT_DIM):
            raise _RolloutContractError("invalid decision_features shape")
        if len(pack) >= 6 and not has_side:
            _require_finite(pack[5], "decision_features")
        if has_visible:
            vis_g = np.ascontiguousarray(pack[6], dtype=dtype).reshape(1, deep._GLOBAL_DIM)
            if delta is None:
                vis_items = np.ascontiguousarray(pack[7], dtype=dtype).reshape(-1, deep._ITEM_DIM)
    indices = np.asarray(card_indices) if card_indices is not None else None
    _check_card_indices(indices, n_opts, m_cards)
    if indices is not None:
        arrays.append(np.ascontiguousarray(indices, dtype="<i4"))
    if side is not None:
        arrays.append(side)
    fields = (phase, req_id & 0xFFFFFFFF, episode_id & 0xFFFFFFFF, n_opts, m_cards,
              indices is not None, has_side, has_visible)
    if has_visible:
        arrays.append(vis_g)
    if delta is not None:
        return _encode_v3(fields, dtype_code, arrays, delta)
    if has_visible:
        arrays.append(vis_items)
    fields += (len(vis_items) if has_visible else 0,)
    if version == PROTOCOL_VERSION_V1:
        header = _INFER_STRUCT_V1.pack(_MSG_INFER, version, *fields, 0)
    else:
        header = _INFER_STRUCT_V2.pack(_MSG_INFER, version, dtype_code, *fields,
                                       sum(array.nbytes for array in arrays))
    return b"".join((header, *(array for array in arrays if array.size)))


def _decode_infer_request(raw: bytes, slot: int) -> _InferRequest:
    mv = memoryview(raw)
    if len(mv) < 2 or mv[0] != _MSG_INFER:
        raise _RolloutContractError("invalid inference request header")
    version = mv[1]
    dtype_code = 0
    delta = None
    if version == PROTOCOL_VERSION_V1 and len(mv) >= _INFER_STRUCT_V1.size:
        _, _, *fields, _reserved = _INFER_STRUCT_V1.unpack_from(mv)
        offset = _INFER_STRUCT_V1.size
    elif version in (PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3):
        header = _INFER_STRUCT_V3 if version == PROTOCOL_VERSION_V3 else _INFER_STRUCT_V2
        if len(mv) < header.size:
            raise _RolloutContractError("truncated inference request header")
        _, _, dtype_code, *fields, payload_length = header.unpack_from(mv)
        offset = header.size
        if dtype_code not in (0, 1) or payload_length != len(mv) - offset:
            raise _RolloutContractError("invalid inference dtype code or payload_length")
        if version == PROTOCOL_VERSION_V3:
            *fields, generation, seq, base_count, new_row_count, step_item_count = fields
            fields.append(step_item_count)
    else:
        raise _RolloutContractError("truncated inference request header or unsupported protocol version")
    phase, req_id, episode_id, n_opts, m_cards, has_card_indices, has_side, has_visible, k_items = fields
    _check_header_counts(phase, n_opts, m_cards)
    if any(flag not in (0, 1) for flag in (has_card_indices, has_side, has_visible)) or (
        not has_visible and (k_items or (version == PROTOCOL_VERSION_V3 and new_row_count))
    ):
        raise _RolloutContractError("invalid inference request field flags")
    dtype = _WIRE_DTYPES[dtype_code]

    def take(count, dtype):
        nonlocal offset
        nbytes = count * dtype.itemsize
        end = offset + nbytes
        if end > len(mv):
            raise _RolloutContractError("truncated inference request payload")
        arr = np.frombuffer(mv, dtype=dtype, count=count, offset=offset)
        offset = end
        return arr

    shapes = _dense_shapes(n_opts, m_cards)
    sizes = tuple(map(math.prod, shapes))
    dense = take(sum(sizes), dtype)
    dense_views = []
    cursor = 0
    for shape, size in zip(shapes, sizes, strict=True):
        dense_views.append(dense[cursor:cursor + size].reshape(shape))
        cursor += size
    features, cards, peer_weights, pool_weights, occupancy = dense_views
    card_indices = take(n_opts, np.dtype("<i4")) if has_card_indices else None
    side = take(n_opts * deep.CONTEXT_DIM, dtype).reshape(n_opts, deep.CONTEXT_DIM) if has_side else None
    visible_global = None
    visible_items = None
    if has_visible:
        raw_item_count = k_items if version != PROTOCOL_VERSION_V3 else 0
        visible = take(deep._GLOBAL_DIM + raw_item_count * deep._ITEM_DIM, dtype)
        visible_global = visible[:deep._GLOBAL_DIM].reshape(1, deep._GLOBAL_DIM)
        if version != PROTOCOL_VERSION_V3:
            visible_items = visible[deep._GLOBAL_DIM:].reshape(k_items, deep._ITEM_DIM)
    v2_wire_bytes = 0
    if version == PROTOCOL_VERSION_V3:
        v2_wire_bytes = offset - _INFER_STRUCT_V3.size + _INFER_STRUCT_V2.size + k_items * deep._ITEM_DIM * dtype.itemsize
        new_rows = take(new_row_count * deep._ITEM_DIM, dtype).reshape(new_row_count, deep._ITEM_DIM)
        item_ids = take(k_items, np.dtype("<i4"))
        delta = _ItemDelta(generation, seq, base_count, new_rows, item_ids)
    if offset != len(mv):
        raise _RolloutContractError("trailing bytes in inference request payload")
    _check_card_indices(card_indices, n_opts, m_cards)
    return _InferRequest(
        slot=slot,
        req_id=req_id,
        episode_id=episode_id,
        phase=phase,
        n_opts=n_opts,
        m_cards=m_cards,
        features=features,
        cards=cards,
        peer_weights=peer_weights,
        pool_weights=pool_weights,
        occupancy=occupancy,
        card_indices=card_indices,
        side=side,
        visible_global=visible_global,
        visible_items=visible_items,
        enqueued_at=perf_counter(),
        item_delta=delta,
        v2_wire_bytes=v2_wire_bytes,
    )


def _encode_result(req_id: int, value: float, residuals: np.ndarray) -> bytes:
    res = _as_c_f64(residuals)
    header = _RESULT_STRUCT.pack(_MSG_RESULT, req_id & 0xFFFFFFFF, float(value), res.size)
    return b"".join((header, res))


def _encode_error(req_id: int, message: str) -> bytes:
    payload = message.encode("utf-8", errors="replace")
    return _ERROR_STRUCT.pack(_MSG_ERROR, req_id & 0xFFFFFFFF, len(payload)) + payload


def _checkpoint_token(checkpoint_sha):
    return bytes(32) if checkpoint_sha is None else hashlib.sha256(checkpoint_sha.encode("utf-8")).digest()


@dataclass
class _CachedItemEpisode:
    generation: int
    dtype: np.dtype
    cpu_rows: list[bytes] = field(default_factory=list)
    deltas: list[tuple[int, int]] = field(default_factory=list)
    gpu_slots: np.ndarray | None = None
    next_generation: int | None = None
    pinned_count: int = 0
    retired: bool = False

    @property
    def raw_bytes(self):
        return len(self.cpu_rows) * deep._ITEM_DIM * self.dtype.itemsize


def _rollout_context_bytes(options, decisions, hidden, context, state_bytes, compute_bytes):
    """Bound additional storage with one branch's temporaries live at a time."""
    # All branch routing views share a single int64 upload. A mixed-phase
    # option can have both an option gather index and a local decision index.
    routing = 2 * options * 8 + decisions * state_bytes
    gather_down = options * (hidden + context) * (state_bytes + compute_bytes)
    side_projection = options * (
        2 * context * state_bytes + (deep.CONTEXT_DIM + context) * compute_bytes
        + deep.CONTEXT_DIM * state_bytes)
    # The reduction can hold totals and their quotient. Peer projection,
    # broadcast gather and self projection can hold two option-width buffers.
    peer_and_self = context * (
        (2 * options + 2 * decisions) * state_bytes
        + (2 * decisions + 2 * options) * compute_bytes)
    up = options * (hidden + context) * (state_bytes + compute_bytes)
    return routing + max(gather_down, side_projection, peer_and_self, up)


def _rollout_working_set(engine, options, decisions):
    state_bytes = np.dtype(engine.numpy_dtype).itemsize
    working = cuda_budget.CudaMemoryBudget.estimate_working_set(
        engine._width, options, decisions, state_bytes, 16)
    if getattr(engine, "context_branch_count", 0) == 3:
        compute_bytes = 2 if engine.config.dtype in ("bfloat16", "float16") else state_bytes
        working += _rollout_context_bytes(options, min(options, decisions), engine.hidden_size,
                                          engine.context_width, state_bytes, compute_bytes)
    if getattr(engine, "has_critic_card_max", False):
        working += v3.CARD_DIM * state_bytes * max(2 * options, options + 2 * decisions)
    if getattr(engine, "has_critic_features", False):
        compute_bytes = 2 if engine.config.dtype in ("bfloat16", "float16") else state_bytes
        feature_rows = decisions * engine.critic_feature_dim
        critic_rows = decisions * engine.critic_dim
        working += max(2 * feature_rows * state_bytes,
                       feature_rows * (state_bytes + compute_bytes) + critic_rows * (2 * state_bytes + compute_bytes))
    return working


def _item_slab_rows(engine, byte_limit, row_bytes):
    budget = engine._budget
    if budget is not None:
        memory = budget.snapshot()
        working = _rollout_working_set(engine, engine.max_batch_options, engine.config.max_batch_decisions)
        headroom = budget.headroom(budget.target, memory) - working
        byte_limit = min(byte_limit, max(0, headroom))
        if byte_limit >= row_bytes:
            budget.require_capacity(byte_limit + working)
            budget.admit_estimated_options(engine.max_batch_options, engine.max_batch_options,
                                           lambda _: working, byte_limit)
    return byte_limit // row_bytes


class _FixedSlabItemCache:
    """Round-local CPU row backups and one fixed projection slab owned by the executor."""

    # Account for metadata so empty episodes and deltas also consume capacity.
    _ENTRY_BYTES = 512
    _DELTA_BYTES = 128
    _ROW_METADATA_BYTES = 64

    def __init__(self, engine, config):
        self._lock = threading.Lock()
        # One current generation per (round, slot, episode).
        self._episodes = OrderedDict()
        self._cpu_limit = config.item_cpu_cache_mib * cuda_budget.MIB
        self._cpu_used = 0
        self._raw_bytes = 0
        self._hits = self._misses = self._evictions = self._resyncs = 0
        self._peak_occupied = 0
        self._precision = None
        self._slab = None
        self._row_bytes = 0
        capacity = 0
        if engine is not None and engine.vis_item_w is not None:
            width = engine.vis_item_w.shape[1]
            self._row_bytes = width * np.dtype(engine.numpy_dtype).itemsize
            limit = min(config.item_cache_soft_mib, config.item_cache_hard_mib,
                        cuda_budget.ITEM_CACHE_HARD_MAX_MIB) * cuda_budget.MIB
            with engine._cuda_limits():
                capacity = _item_slab_rows(engine, limit, self._row_bytes)
                self._slab = engine.torch.empty((capacity, width), device=engine.device, dtype=engine.state_dtype)
        self._capacity = capacity
        self._free_slots = np.arange(capacity, dtype=np.int64)
        self._free_count = capacity

    def _free_gpu(self, entry):
        if entry.gpu_slots is not None:
            slots = entry.gpu_slots[entry.gpu_slots >= 0]
            end = self._free_count + len(slots)
            self._free_slots[self._free_count:end] = slots
            self._free_count = end
            entry.gpu_slots = None

    def _drop(self, key):
        entry = self._episodes.pop(key)
        self._free_gpu(entry)
        self._raw_bytes -= entry.raw_bytes
        self._cpu_used -= (entry.raw_bytes + self._ENTRY_BYTES + len(entry.deltas) * self._DELTA_BYTES
                           + len(entry.cpu_rows) * self._ROW_METADATA_BYTES)
        entry.cpu_rows.clear()
        entry.deltas.clear()

    def discard(self, *, slot=None, episode_id=None, generation=None):
        with self._lock:
            for key, entry in list(self._episodes.items()):
                if (slot is None or slot == key[1]) and (episode_id is None or episode_id == key[2]) and (
                    generation is None or entry.generation <= generation
                ):
                    if entry.pinned_count:
                        entry.retired = True
                    else:
                        self._drop(key)

    def release(self):
        self.discard()
        with self._lock:
            self._slab = None
            self._free_slots = np.empty(0, dtype=np.int64)
            self._capacity = self._free_count = 0

    @staticmethod
    def _projection_precision(engine):
        return (engine.compute_dtype, engine.allow_tf32)

    def pin(self, keys, engine):
        with self._lock:
            precision = None if engine is None else self._projection_precision(engine)
            if self._precision != precision:
                for entry in self._episodes.values():
                    self._free_gpu(entry)
                self._precision = precision
            for key in keys:
                if key in self._episodes:
                    self._episodes[key].pinned_count += 1

    def unpin(self, keys):
        with self._lock:
            for key in keys:
                entry = self._episodes.get(key)
                if entry is not None:
                    entry.pinned_count -= 1
                    if entry.retired:
                        self._drop(key)

    def _admit_cpu(self, extra_bytes):
        if extra_bytes > self._cpu_limit:
            return False
        while self._cpu_used + extra_bytes > self._cpu_limit:
            victim = next((key for key, entry in self._episodes.items() if not entry.pinned_count), None)
            if victim is None:
                return False
            self._drop(victim)
            self._evictions += 1
        return True

    def _resync(self, req, entry, reason):
        generation = req.item_delta.generation
        if entry is not None:
            generation = max(generation, entry.generation)
            entry.next_generation = generation + 1
        self._resyncs += 1
        detail = reason.encode("utf-8")
        return _RESYNC_STRUCT.pack(_MSG_RESYNC, req.req_id, generation, len(detail)) + detail

    def prepare(self, key, req):
        """Validate and apply one delta while its episode is pinned."""
        delta = req.item_delta
        with self._lock:
            entry = self._episodes.get(key)
            full_table = delta.seq == 0 and delta.base_count == 0
            replacing = entry is not None and delta.generation != entry.generation
            if entry is None and not full_table:
                return self._resync(req, None, "episode table is absent")
            if replacing and (not full_table or delta.generation != entry.next_generation):
                return self._resync(req, entry, "episode table generation mismatch")

            current = None if replacing else entry
            row_count = len(current.cpu_rows) if current is not None else 0
            seq_count = len(current.deltas) if current is not None else 0
            end = delta.base_count + len(delta.new_rows)
            duplicate = delta.seq < seq_count
            if duplicate:
                if (current.dtype != delta.new_rows.dtype or current.deltas[delta.seq] != (delta.base_count, end)
                        or b"".join(current.cpu_rows[delta.base_count:end]) != delta.new_rows.tobytes()):
                    return self._resync(req, entry, "duplicate delta differs from confirmed delta")
            elif (delta.seq != seq_count or delta.base_count != row_count
                  or (current is not None and current.dtype != delta.new_rows.dtype)):
                return self._resync(req, entry, "episode table delta sequence or base count mismatch")
            ids = delta.item_ids
            if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= end):
                return self._resync(req, entry, "item ID is outside the confirmed table")
            try:
                _require_finite(delta.new_rows, "visible_state new item rows")
            except _NumericalError as exc:
                return _encode_error(req.req_id, _NUMERICAL_PREFIX + str(exc))

            if replacing:
                self._drop(key)
            if not duplicate:
                added = (delta.new_rows.nbytes + len(delta.new_rows) * self._ROW_METADATA_BYTES
                         + self._DELTA_BYTES + (self._ENTRY_BYTES if current is None else 0))
                if not self._admit_cpu(added):
                    if full_table:
                        # This complete request is safe to execute without retaining its rows.
                        if req.visible_global is not None:
                            req.visible_items = delta.new_rows[ids]
                        return None
                    return self._resync(req, current, "CPU item table has no room for the delta")
                if current is None:
                    current = _CachedItemEpisode(delta.generation, delta.new_rows.dtype, pinned_count=1)
                    self._episodes[key] = current
                current.cpu_rows.extend(row.tobytes() for row in delta.new_rows)
                current.deltas.append((delta.base_count, end))
                self._cpu_used += added
                self._raw_bytes += delta.new_rows.nbytes
                if current.gpu_slots is not None and len(delta.new_rows):
                    current.gpu_slots = np.pad(current.gpu_slots, (0, len(delta.new_rows)), constant_values=-1)
            self._episodes.move_to_end(key)
            req.item_cache_entry = current
            if req.visible_global is not None:
                raw = b"".join(current.cpu_rows[index] for index in ids)
                req.visible_items = np.frombuffer(raw, dtype=current.dtype).reshape(len(ids), deep._ITEM_DIM)
            return None

    def project(self, engine, gemm, req):
        return self.project_batch(engine, gemm, [req])

    @staticmethod
    def _copy_projection_rows(engine, out, positions, source, indices):
        rows = source.index_select(0, engine._to_i64(indices))
        out.index_copy_(0, engine._to_i64(positions), rows)

    def project_batch(self, engine, gemm, requests):
        """Plan admissions in request order, then project and gather in batch order."""
        with self._lock:
            total = sum(len(req.visible_items) for req in requests)
            if not total:
                return engine.vis_item_w.new_empty((0, engine.vis_item_w.shape[1]), dtype=engine.state_dtype)

            # Nonnegative sources read the old slab. A complemented index reads
            # the batch projection, including hits on slots admitted in this batch.
            sources = np.empty(total, dtype=np.int64)
            ready = self._capacity and self._precision == self._projection_precision(engine)
            free_count = self._free_count
            free_updates = None
            peak = self._peak_occupied
            planned = {}
            evicted = []
            writes = {}
            projected_ids = {}
            rows_to_project = []
            offset = projected_count = 0
            for req in requests:
                items, delta, entry = req.visible_items, req.item_delta, req.item_cache_entry
                count = len(items)
                if not count:
                    continue
                step = sources[offset:offset + count]
                offset += count
                if delta is None or entry is None:
                    # A v3 full-table fallback still counts as a delta cache miss.
                    if delta is not None:
                        self._misses += count
                    step[:] = ~np.arange(projected_count, projected_count + count, dtype=np.int64)
                    rows_to_project.append(items)
                    projected_count += count
                    continue

                key = id(entry)
                ids = delta.item_ids
                if ready:
                    _, slots, reads = planned.get(key, (entry, entry.gpu_slots, entry.gpu_slots))
                    if slots is None:
                        slots = np.full(len(entry.cpu_rows), -1, dtype=np.int64)
                        reads = slots
                        planned[key] = (entry, slots, reads)
                    step[:] = reads[ids]
                    missing = np.flatnonzero((step if reads is slots else slots[ids]) < 0)
                else:
                    missing = np.arange(count, dtype=np.int64)
                self._hits += count - len(missing)
                self._misses += len(missing)
                if not len(missing):
                    continue

                unique, first, inverse = np.unique(ids[missing], return_index=True, return_inverse=True)
                if ready and len(unique) > free_count:
                    for victim in self._episodes.values():
                        if victim.pinned_count:
                            continue
                        victim_key = id(victim)
                        _, released, _ = planned.get(victim_key, (victim, victim.gpu_slots, None))
                        if released is None:
                            continue
                        released = released[released >= 0]
                        if len(released):
                            # Edit only the affected prefix of the free stack.
                            if free_updates is None:
                                free_updates = self._free_slots[:free_count].tolist()
                            end = free_count + len(released)
                            free_updates[free_count:end] = released.tolist()
                            free_count = end
                            for slot in released:
                                writes.pop(slot, None)
                        planned[victim_key] = (victim, None, None)
                        evicted.append(victim)
                        if len(unique) <= free_count:
                            break

                seen = projected_ids.setdefault(key, {})
                rows = np.empty(len(unique), dtype=np.int64)
                new = []
                for i, item_id in enumerate(unique):
                    if item_id not in seen:
                        seen[item_id] = projected_count
                        projected_count += 1
                        new.append(i)
                    rows[i] = seen[item_id]
                if new:
                    rows_to_project.append(items[missing[first[new]]])
                step[missing] = ~rows[inverse]

                admitted = min(len(unique), free_count) if ready else 0
                if admitted:
                    _, slots, reads = planned.get(key, (entry, entry.gpu_slots, None))
                    if slots is None:
                        slots = np.full(len(entry.cpu_rows), -1, dtype=np.int64)
                    elif reads is None:
                        slots = slots.copy()
                    if reads is None or reads is slots:
                        reads = slots.copy()
                    start = free_count - admitted
                    free_slots = self._free_slots if free_updates is None else free_updates
                    allocated = free_slots[start:free_count]
                    slots[unique[:admitted]] = allocated
                    reads[unique[:admitted]] = ~rows[:admitted]
                    planned[key] = (entry, slots, reads)
                    writes.update(zip(allocated, rows[:admitted], strict=True))
                    free_count = start
                    peak = max(peak, self._capacity - start)

            if not rows_to_project:
                return self._slab.index_select(0, engine._to_i64(sources))
            packed_rows = (rows_to_project[0] if len(rows_to_project) == 1 else
                           np.concatenate(rows_to_project, dtype=engine.numpy_dtype))
            projected = engine._project_items(engine._to_f(packed_rows), gemm)

            present = np.flatnonzero(sources >= 0)
            missing = np.flatnonzero(sources < 0)
            out = None
            if writes:
                allocated = np.fromiter(writes, dtype=np.int64)
                # Requests are normally pinned. Preserve earlier reads if a
                # direct caller lets an unpinned hit be evicted later in this batch.
                if evicted and np.isin(sources[present], allocated).any():
                    out = projected.new_empty((total, projected.shape[1]))
                    self._copy_projection_rows(engine, out, present, self._slab, sources[present])
                write_rows = np.fromiter(writes.values(), dtype=np.int64)
                slab_rows = projected.index_select(0, engine._to_i64(write_rows))
                slab_index = engine._to_i64(allocated)
                try:
                    self._slab.index_copy_(0, slab_index, slab_rows)
                except Exception:
                    # A failed write can have overwritten old entries. Remove
                    # those mappings so a retry recomputes them from CPU rows.
                    for victim in evicted:
                        if victim.gpu_slots is not None and np.isin(victim.gpu_slots, allocated).any():
                            self._free_gpu(victim)
                            self._evictions += 1
                    raise
                del slab_rows, slab_index

            for entry, slots, _ in planned.values():
                entry.gpu_slots = slots
            if free_updates is not None:
                self._free_slots[:len(free_updates)] = free_updates
            self._free_count = free_count
            self._peak_occupied = peak
            self._evictions += len(evicted)

            if not len(present):
                return projected.index_select(0, engine._to_i64(~sources))
            if out is None:
                out = projected.new_empty((total, projected.shape[1]))
                self._copy_projection_rows(engine, out, present, self._slab, sources[present])
            self._copy_projection_rows(engine, out, missing, projected, ~sources[missing])
            return out

    def telemetry(self):
        with self._lock:
            accesses = self._hits + self._misses
            occupied = self._capacity - self._free_count
            return dict(item_cache_hits=self._hits, item_cache_misses=self._misses,
                        item_cache_evictions=self._evictions, item_cache_resyncs=self._resyncs,
                        item_cache_hit_rate=self._hits / accesses if accesses else 0.0,
                        item_cache_gpu_bytes=occupied * self._row_bytes, item_cache_cpu_bytes=self._raw_bytes,
                        item_cache_slab_bytes=self._capacity * self._row_bytes, item_cache_gpu_slots=occupied,
                        item_cache_row_bytes=self._row_bytes,
                        peak_item_cache_gpu_bytes=self._peak_occupied * self._row_bytes)


class BatchedTorchEngine:
    """Single-owner frozen Torch inference engine supporting all model layouts."""

    def __init__(self, model, config: RolloutConfig):
        self.torch = _torch()
        self.config = config
        self.device = (
            self.torch.device("cuda", config.index)
            if config.backend == "cuda"
            else self.torch.device("cpu")
        )
        self.dtype = getattr(self.torch, config.dtype)
        self.compute_dtype = self.dtype
        self.state_dtype = self.torch.float64 if config.dtype == "float64" else self.torch.float32
        self.numpy_dtype = np.float64 if config.dtype == "float64" else np.float32
        self.allow_tf32 = config.allow_tf32 and self.device.type == "cuda" and config.dtype != "float64"
        self.architecture = getattr(model, "architecture", "ppo256")
        self.is_deep = isinstance(model, deep.DeepModel)
        self.hidden_size = int(model.hidden_size)
        self.depth = int(getattr(model, "depth", 1))
        self.has_context = self.architecture in deep.CONTEXT_ARCHITECTURES
        self.has_visible = self.architecture in deep.VISIBLE_ARCHITECTURES
        self.split_policy = "critic_global_w" in model.params
        self.has_item_gate = "obs_item_gate_w" in model.params
        self.has_critic_card_max = "critic_card_max_w" in model.params
        self.has_critic_features = "critic_feature_mean_w" in model.params
        self.critic_feature_dim = model.params["critic_feature_mean_w"].shape[0] if self.has_critic_features else 0
        self.critic_dim = model.params["critic_global_w"].shape[1] if self.split_policy else 0
        self._item_width = sum(model.params[name].shape[1] for name in ("obs_item_w", "critic_item_w")
                               if name in model.params)
        self.blend_alpha = config.blend_alpha if getattr(model, "has_bimodal_critic", False) else 0.0
        self.popart_state = config.popart_state
        self.shared_phases = frozenset(deep._shared_phases(model.params)) if self.is_deep else frozenset()
        self.context_branches = deep._context_branch_map(model.params) if self.has_context else {}
        context = model.params.get("ctx_up")
        self.context_branch_count = len(context) if context is not None else 0
        self.context_width = int(context.shape[1]) if context is not None else 0
        self.has_ctx_self = "ctx_self" in model.params
        self.has_critic_residual = "critic_residual_w" in model.params
        self.max_batch_options = config.max_batch_options
        self.item_cache = None
        self._budget = None
        # Preserve independent FP32 biases and readout weights in reduced precision.
        readouts = {"heads", "value_w", "value_bias", *deep._BIMODAL_NAMES}
        sensitive = readouts | {name for name in model.params if "_b" in name or name.endswith("_bias")}
        if self.device.type == "cuda":
            self._budget = cuda_budget.CudaMemoryBudget(self.device, torch=self.torch)
            w_bytes = 2 if config.dtype in ("bfloat16", "float16") else np.dtype(self.numpy_dtype).itemsize
            s_bytes = np.dtype(self.numpy_dtype).itemsize
            resident_bytes = sum(weight.size * (s_bytes if name in sensitive else w_bytes)
                                 for name, weight in model.params.items())
            if self.has_visible and self.split_policy:
                resident_bytes += w_bytes * sum(model.params[name].size for name in
                                                ("obs_global_w", "critic_global_w", "obs_item_w", "critic_item_w"))
            self._width = max(self.hidden_size, int(model.params["token_w"].shape[1]) * v3.MAX_CARDS)
            self._budget.require_capacity(resident_bytes)
            def estimate(options):
                return _rollout_working_set(self, options, min(options, config.max_batch_decisions))

            self.max_batch_options = self._budget.admit_estimated_options(
                config.max_batch_options, 1, estimate, resident_bytes)
            memory = self._budget.snapshot()
            target = self._budget.headroom(self._budget.target, memory) - resident_bytes
            # Keep the full configured decision allowance when sizing to target.
            low, high = 0, self.max_batch_options
            while low < high:
                mid = (low + high + 1) // 2
                if _rollout_working_set(self, mid, config.max_batch_decisions) <= target:
                    low = mid
                else:
                    high = mid - 1
            if low:
                self.max_batch_options = low

        with self.torch.inference_mode(), self._cuda_limits():
            self.params = {
                name: self.torch.tensor(
                    weight, dtype=self.state_dtype if name in sensitive else self.dtype, device="cpu",
                ).to(self.device)
                for name, weight in model.params.items()
            }
            trunk_w = self.params["trunk_w"]
            self.candidate_w = trunk_w[: v3.FEATURE_DIM].contiguous()
            self.card_w = trunk_w[v3.FEATURE_DIM :].contiguous()
            self.candidate_up = self.params.get("candidate_up")
            self.obs_dim = int(self.params["obs_global_w"].shape[1]) if self.has_visible else 0
            if self.has_visible and self.split_policy:
                self.vis_global_w = self.torch.cat(
                    (self.params["obs_global_w"], self.params["critic_global_w"]), dim=1
                ).contiguous()
                self.vis_item_w = self.torch.cat(
                    (self.params["obs_item_w"], self.params["critic_item_w"]), dim=1
                ).contiguous()
            elif self.has_visible:
                self.vis_global_w = self.params["obs_global_w"]
                self.vis_item_w = self.params["obs_item_w"]
            else:
                self.vis_global_w = None
                self.vis_item_w = None

    def _cuda_limits(self):
        if self._budget is None:
            return nullcontext()
        return _cuda_precision(self.torch, self.device, cuda_budget.AmpMode("fp32", self.allow_tf32), self._budget)

    def _gemm(self, left, right):
        return (left.to(self.compute_dtype) @ right.to(self.compute_dtype)).to(self.state_dtype)

    def _project_items(self, items, gemm):
        """Fuse the gates into each item projection during inference."""
        if not self.has_item_gate:
            return self.torch.tanh(gemm(items, self.vis_item_w))
        encoded = gemm(items, self.vis_item_w).tanh_()
        obs_dim = self.params["obs_item_w"].shape[1]
        gate = gemm(items, self.params["obs_item_gate_w"]).tanh_().add_(1.0)
        encoded[:, :obs_dim].mul_(gate)
        del gate
        gate = gemm(items, self.params["critic_item_gate_w"]).tanh_().add_(1.0)
        encoded[:, obs_dim:].mul_(gate)
        del gate
        return encoded

    def close(self) -> None:
        self.params.clear()
        self.candidate_w = None
        self.card_w = None
        self.candidate_up = None
        self.vis_global_w = None
        self.vis_item_w = None
        if self.config.backend == "cuda" and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _to_f(self, array: np.ndarray):
        arr = np.ascontiguousarray(array, dtype=self.numpy_dtype)
        if not arr.flags.writeable:
            arr = arr.copy()
        return self.torch.from_numpy(arr).to(self.device, non_blocking=True)

    def _pack_finite(self, arrays, field):
        with np.errstate(over="ignore", invalid="ignore"):
            packed = (np.ascontiguousarray(arrays[0], dtype=self.numpy_dtype) if len(arrays) == 1
                      else np.concatenate(arrays, dtype=self.numpy_dtype))
        _require_finite(packed, field)
        return packed

    def _to_i64(self, array: np.ndarray):
        arr = np.ascontiguousarray(array, dtype=np.int64)
        if not arr.flags.writeable:
            arr = arr.copy()
        tensor = self.torch.from_numpy(arr)
        if self.device.type == "cuda":
            tensor = tensor.pin_memory()
        return tensor.to(self.device, non_blocking=True)

    def _decision_mean(self, rows, indices, sizes, count):
        if self.config.deterministic:
            # Every row belongs to the one decision. CUDA index_add_ uses
            # atomics whose accumulation order can vary even at batch size 1.
            totals = rows.sum(dim=0, keepdim=True)
        else:
            totals = rows.new_zeros((count, rows.shape[1]))
            totals.index_add_(0, indices, rows)
        return totals / sizes[:, None]

    def _decision_max(self, rows, decision_indices, count):
        if self.config.deterministic:
            return rows.amax(dim=0, keepdim=True)
        out = rows.new_full((count, rows.shape[1]), float("-inf"))
        return out.scatter_reduce_(0, decision_indices[:, None].expand_as(rows), rows,
                                   reduce="amax", include_self=False)

    def _apply_context(self, opt_hidden, indices, ctx_batch, gemm):
        branch, count, full_batch, side_np, sizes_np = ctx_batch
        params = self.params
        option_indices = indices.get(f"context_opt_{branch}")
        decision_indices = indices[f"context_dec_{branch}"]
        rows = opt_hidden if full_batch else opt_hidden.index_select(0, option_indices)
        a = gemm(rows, params["ctx_down"][branch] if self.has_ctx_self else params["ctx_down"])
        del rows
        if side_np is not None:
            side = self._to_f(side_np)
            a.add_(gemm(side, params["ctx_side"][branch] if self.has_ctx_self else params["ctx_side"]))
            del side
        if self.has_ctx_self:
            a.add_(params["ctx_b1"][branch])
        a.tanh_()
        sizes = self._to_f(sizes_np)
        mean_a = self._decision_mean(a, decision_indices, sizes, count)
        del sizes
        peer_w = params["ctx_peer"][branch] if self.has_ctx_self else params["ctx_peer"]
        peer_projection = gemm(mean_a, peer_w)
        del mean_a
        peers = peer_projection.index_select(0, decision_indices)
        del peer_projection
        f = gemm(a, params["ctx_self"][branch]) if self.has_ctx_self else a
        del a
        f.add_(peers)
        del peers
        if self.has_ctx_self:
            f.add_(params["ctx_b2"][branch])
        f.tanh_()
        delta = gemm(f, params["ctx_up"][branch])
        del f
        if full_batch:
            opt_hidden.add_(delta)
        else:
            opt_hidden.index_add_(0, option_indices, delta)

    def infer_batch(self, requests: list[_InferRequest]) -> tuple[list[tuple[np.ndarray, float]], float, float]:
        """Run one fused Torch forward pass across mixed-career, variable-candidate requests.

        Returns ``(outputs, pack_seconds, forward_seconds)`` where ``outputs``
        is a list of ``(residuals_float64_1d, value_float)`` aligned to ``requests``.
        """
        pack_started = perf_counter()
        torch = self.torch
        params = self.params
        batch_size = len(requests)
        if not batch_size:
            return [], 0.0, 0.0
        if self.config.deterministic and batch_size != 1:
            raise _RolloutContractError("deterministic rollout requires exactly one decision per batch")
        for request in requests:
            _check_contract(request, has_context=self.has_context, has_visible=self.has_visible)
        sizes_np = np.array([r.n_opts for r in requests], dtype=np.int64)
        total_opts = int(sizes_np.sum())
        total_cards = sum(r.m_cards for r in requests)
        phases_np = np.array([r.phase for r in requests], dtype=np.int64)
        if self._budget is not None:
            if sum(max(r.n_opts, r.m_cards) for r in requests) > self.max_batch_options:
                raise _RolloutContractError("rollout batch exceeds the admitted option budget")
            item_rows = sum(len(r.visible_items) for r in requests if r.visible_items is not None)
            item_elements = deep._ITEM_DIM + 4 * self._item_width + (4 if self.has_item_gate else 0)
            item_bytes = item_rows * item_elements * np.dtype(self.numpy_dtype).itemsize
            rows = max(total_opts, total_cards)
            self._budget.admit_estimated_options(
                rows, rows, lambda options: _rollout_working_set(self, options, batch_size), item_bytes)

        dense_shapes = _dense_shapes(total_opts, total_cards)
        # One contiguous host buffer serves both the finite check and the upload.
        with np.errstate(over="ignore", invalid="ignore"):
            payload = np.concatenate(
                [field.ravel() for fields in zip(*map(_dense_fields, requests), strict=True) for field in fields],
                dtype=self.numpy_dtype,
            )
        _require_finite(payload, "packed inputs")
        if batch_size == 1:
            joined_ci_np = requests[0].card_indices
        elif any(r.card_indices is not None for r in requests):
            parts = []
            offset = 0
            for r in requests:
                indices = np.arange(r.m_cards, dtype=np.int64) if r.card_indices is None else r.card_indices
                parts.append(indices.astype(np.int64, copy=False) + offset)
                offset += r.m_cards
            joined_ci_np = np.concatenate(parts)
        else:
            joined_ci_np = None

        opt_decision_idx_np = np.repeat(np.arange(batch_size, dtype=np.int64), sizes_np)
        index_arrays = {"opt_decision": opt_decision_idx_np, "phases": phases_np}
        if joined_ci_np is not None:
            index_arrays["card_indices"] = joined_ci_np

        # Shared-state routing metadata
        shared_flags = [r.phase in self.shared_phases for r in requests]
        all_shared = all(shared_flags)
        any_shared = any(shared_flags)
        if not any_shared:
            state_decision_idx_np = opt_decision_idx_np
        elif all_shared:
            state_decision_idx_np = np.arange(batch_size, dtype=np.int64)
        else:
            opt_to_state_parts = []
            state_dec_parts = []
            state_inv_parts = []
            shared_opt_idx_parts = []
            shared_opt_to_state_parts = []
            nonshared_opt_idx_parts = []
            nonshared_state_idx_parts = []
            state_cursor = 0
            opt_cursor = 0
            for d, (r, is_shared) in enumerate(zip(requests, shared_flags)):
                n = r.n_opts
                if is_shared:
                    opt_to_state_parts.append(np.full(n, state_cursor, dtype=np.int64))
                    state_dec_parts.append(np.array([d], dtype=np.int64))
                    state_inv_parts.append(np.array([1.0 / n], dtype=np.float64))
                    shared_opt_idx_parts.append(np.arange(opt_cursor, opt_cursor + n, dtype=np.int64))
                    shared_opt_to_state_parts.append(np.full(n, state_cursor, dtype=np.int64))
                    state_cursor += 1
                else:
                    s_range = np.arange(state_cursor, state_cursor + n, dtype=np.int64)
                    opt_to_state_parts.append(s_range)
                    state_dec_parts.append(np.full(n, d, dtype=np.int64))
                    state_inv_parts.append(np.ones(n, dtype=np.float64))
                    nonshared_opt_idx_parts.append(np.arange(opt_cursor, opt_cursor + n, dtype=np.int64))
                    nonshared_state_idx_parts.append(s_range)
                    state_cursor += n
                opt_cursor += n
            total_states = state_cursor
            index_arrays["opt_to_state"] = np.concatenate(opt_to_state_parts)
            state_decision_idx_np = np.concatenate(state_dec_parts)
            state_inv_count_np = np.concatenate(state_inv_parts)
            index_arrays.update(
                shared_opt=np.concatenate(shared_opt_idx_parts),
                shared_opt_to_state=np.concatenate(shared_opt_to_state_parts),
                nonshared_opt=np.concatenate(nonshared_opt_idx_parts),
                nonshared_state=np.concatenate(nonshared_state_idx_parts),
            )

        # Visible state inputs
        use_item_cache = self.item_cache is not None and any(r.item_delta is not None for r in requests)
        if self.has_visible:
            vis_g_np = self._pack_finite([r.visible_global for r in requests], "visible_state globals")
            item_counts_np = np.array([len(r.visible_items) for r in requests], dtype=np.int64)
            total_items = int(item_counts_np.sum())
            if total_items:
                if use_item_cache:
                    for req in requests:
                        if len(req.visible_items) and not (
                            req.item_cache_entry is not None
                            and np.can_cast(req.item_cache_entry.dtype, self.numpy_dtype, casting="safe")
                        ):
                            self._pack_finite([req.visible_items], "visible_state items")
                else:
                    nonempty_items = [r.visible_items for r in requests if len(r.visible_items)]
                    vis_items_np = self._pack_finite(nonempty_items, "visible_state items")
                index_arrays["item_dec"] = np.repeat(np.arange(batch_size, dtype=np.int64), item_counts_np)
                inv_sqrt_items_np = np.where(
                    item_counts_np > 0, 1.0 / np.sqrt(np.maximum(1, item_counts_np)), 0.0
                )
            else:
                vis_items_np = None
            non_deck_mask = phases_np[state_decision_idx_np] != _DECK_PHASE
            all_non_deck = bool(non_deck_mask.all())
            any_non_deck = bool(non_deck_mask.any())
            if all_non_deck:
                if state_decision_idx_np is not opt_decision_idx_np:
                    index_arrays["state_decision"] = state_decision_idx_np
            elif any_non_deck:
                vis_state_idx_np = np.flatnonzero(non_deck_mask).astype(np.int64, copy=False)
                index_arrays["vis_state"] = vis_state_idx_np
                index_arrays["vis_state_dec"] = state_decision_idx_np[vis_state_idx_np]
        else:
            for r in requests:
                _require_finite(r.visible_global, "visible_state globals")
                _require_finite(r.visible_items, "visible_state items")

        # Context adapter inputs grouped by branch without changing the wire contract.
        ctx_batches = []
        for r in requests:
            if r.phase not in self.context_branches:
                _require_finite(r.side, "decision_features")
        if self.has_context:
            for branch in range(self.context_branch_count):
                b_opt_idx = []
                b_sides = []
                b_local_dec = []
                b_sizes = []
                opt_cursor = 0
                local_d = 0
                for r in requests:
                    if self.context_branches.get(r.phase) == branch:
                        b_opt_idx.append(np.arange(opt_cursor, opt_cursor + r.n_opts, dtype=np.int64))
                        b_sides.append(r.side)
                        b_local_dec.append(np.full(r.n_opts, local_d, dtype=np.int64))
                        b_sizes.append(r.n_opts)
                        local_d += 1
                    opt_cursor += r.n_opts
                if b_sizes:
                    full_batch = sum(b_sizes) == total_opts
                    if not full_batch:
                        index_arrays[f"context_opt_{branch}"] = np.concatenate(b_opt_idx)
                    index_arrays[f"context_dec_{branch}"] = np.concatenate(b_local_dec)
                    side = None
                    if any(block is not None for block in b_sides):
                        side = self._pack_finite([
                            np.zeros((size, deep.CONTEXT_DIM), dtype=self.numpy_dtype) if block is None else block
                            for block, size in zip(b_sides, b_sizes, strict=True)
                        ], "decision_features")
                    ctx_batches.append((branch, local_d, full_batch, side,
                                        np.array(b_sizes, dtype=self.numpy_dtype)))

        same_phase = bool(np.all(phases_np == phases_np[0]))
        if not same_phase:
            index_arrays["opt_phase"] = np.repeat(phases_np, sizes_np)
        index_payload = np.concatenate(list(index_arrays.values()), dtype=np.int64)
        index_sizes = [array.size for array in index_arrays.values()]

        pack_seconds = perf_counter() - pack_started
        forward_started = perf_counter()

        gemm = matmul if self.compute_dtype == self.state_dtype else self._gemm
        with torch.inference_mode(), self._cuda_limits():
            pieces = self._to_f(payload).split([math.prod(shape) for shape in dense_shapes])
            features, cards, peer_weights, pool_weights, occupancy = (
                piece.view(shape) for piece, shape in zip(pieces, dense_shapes, strict=True)
            )
            indices = dict(zip(index_arrays, self._to_i64(index_payload).split(index_sizes), strict=True))
            card_indices_t = indices.get("card_indices")
            opt_decision_idx_t = indices["opt_decision"]
            sizes_t = self._to_f(sizes_np)

            # 1. Card token encoder + interaction + pooling
            encoded = torch.tanh(gemm(cards, params["token_w"]) + params["token_b"])
            peers = gemm(peer_weights, encoded)
            interaction = torch.tanh(
                gemm(encoded, params["self_w"]) + gemm(peers, params["peer_w"]) + params["interaction_b"]
            )
            pooled = gemm(pool_weights, encoded + interaction).reshape(len(cards), -1)

            # 2. First candidate/card projection
            if card_indices_t is not None:
                card_rows = torch.cat((pooled, occupancy), dim=1)
                card_proj = gemm(card_rows, self.card_w)
                projection = gemm(features, self.candidate_w) + card_proj.index_select(0, card_indices_t)
            else:
                projection = gemm(torch.cat((features, pooled, occupancy), dim=1), params["trunk_w"])

            # 3. Shared-state pooling (if active for any phase in batch)
            if not any_shared:
                trunk_projection = projection
            elif all_shared:
                trunk_projection = self._decision_mean(projection, opt_decision_idx_t, sizes_t, batch_size)
            else:
                trunk_projection = torch.zeros(
                    (total_states, projection.shape[1]), device=self.device, dtype=self.state_dtype
                )
                trunk_projection.index_add_(0, indices["opt_to_state"], projection)
                trunk_projection = trunk_projection * self._to_f(state_inv_count_np)[:, None]

            if self.candidate_up is not None:
                trunk_projection = gemm(trunk_projection, self.candidate_up)

            first_hidden = torch.tanh(trunk_projection + params["trunk_b"])
            hidden = first_hidden
            for index in range(1, self.depth):
                projected = gemm(hidden, params[f"residual_{index}_w"])
                right = params.get(f"residual_{index}_right")
                if right is not None:
                    projected = gemm(projected, right)
                hidden = hidden + torch.tanh(projected + params[f"residual_{index}_b"])

            # 4. Visible-state & split-critic context
            critic_ctx = None
            if self.has_visible:
                vis_g = self._to_f(vis_g_np)
                context = gemm(vis_g, self.vis_global_w)
                if total_items:
                    if use_item_cache:
                        enc_items = self.item_cache.project_batch(self, gemm, requests)
                    else:
                        enc_items = self._project_items(self._to_f(vis_items_np), gemm)
                    if batch_size == 1:
                        context = context + enc_items.sum(dim=0, keepdim=True) * float(inv_sqrt_items_np[0])
                    else:
                        pooled_items = torch.zeros(
                            (batch_size, enc_items.shape[1]), device=self.device, dtype=self.state_dtype
                        )
                        pooled_items.index_add_(0, indices["item_dec"], enc_items)
                        context = context + pooled_items * self._to_f(inv_sqrt_items_np)[:, None]
                if self.split_policy:
                    obs_ctx, critic_ctx = torch.split(context, (self.obs_dim, self.critic_dim), dim=1)
                else:
                    obs_ctx = context

                if any_non_deck:
                    if all_non_deck:
                        state_dec_t = indices.get("state_decision", opt_decision_idx_t)
                        branch = torch.tanh(
                            gemm(hidden, params["obs_query"]) + obs_ctx.index_select(0, state_dec_t)
                        )
                        hidden = hidden + gemm(branch, params["obs_up"])
                    else:
                        vis_state_idx_t = indices["vis_state"]
                        vis_state_dec_t = indices["vis_state_dec"]
                        vis_rows = hidden.index_select(0, vis_state_idx_t)
                        branch = torch.tanh(
                            gemm(vis_rows, params["obs_query"]) + obs_ctx.index_select(0, vis_state_dec_t)
                        )
                        hidden = hidden.clone()
                        hidden.index_add_(0, vis_state_idx_t, gemm(branch, params["obs_up"]))

            # 5. Independent split critic (fused across all decisions and phases)
            values_t = None
            if self.split_policy:
                card_means = cards.mean(dim=1)
                if card_indices_t is not None:
                    card_means = card_means.index_select(0, card_indices_t)
                card_state = self._decision_mean(card_means, opt_decision_idx_t, sizes_t, batch_size)
                phase_bias = params["critic_phase_b"].index_select(0, indices["phases"])
                critic_in = gemm(card_state, params["critic_card_w"]) + phase_bias
                if critic_ctx is not None:
                    critic_in = critic_in + critic_ctx
                if self.has_critic_card_max:
                    card_max = torch.amax(cards, dim=1)
                    if card_indices_t is not None:
                        card_max = card_max.index_select(0, card_indices_t)
                    card_max_mean = self._decision_mean(card_max, opt_decision_idx_t, sizes_t, batch_size)
                    del card_max
                    critic_in = critic_in + gemm(card_max_mean, params["critic_card_max_w"])
                    del card_max_mean
                if self.has_critic_features:
                    feature_mean = self._decision_mean(features, opt_decision_idx_t, sizes_t, batch_size)
                    critic_in = critic_in + gemm(feature_mean, params["critic_feature_mean_w"])
                    del feature_mean
                    feature_max = self._decision_max(features, opt_decision_idx_t, batch_size)
                    critic_in = critic_in + gemm(feature_max, params["critic_feature_max_w"])
                    del feature_max
                critic_h = torch.tanh(critic_in)
                if self.has_critic_residual:
                    critic_h = critic_h + torch.tanh(
                        gemm(critic_h, params["critic_residual_w"]) + params["critic_residual_b"]
                    )
                values_t = (critic_h * params["value_w"]).sum(dim=1) + params["value_bias"][0]

            # 6. Expand shared state back to per-option hidden
            if not any_shared:
                opt_hidden = hidden
            elif all_shared:
                correction = hidden - first_hidden
                action_proj = projection if self.candidate_up is None else gemm(projection, self.candidate_up)
                opt_hidden = torch.tanh(
                    action_proj + params["trunk_b"] + correction.index_select(0, opt_decision_idx_t)
                )
            else:
                opt_hidden = torch.empty((total_opts, self.hidden_size), device=self.device, dtype=self.state_dtype)
                nonshared_opt_t = indices["nonshared_opt"]
                nonshared_state_t = indices["nonshared_state"]
                opt_hidden.index_copy_(0, nonshared_opt_t, hidden.index_select(0, nonshared_state_t))
                shared_opt_t = indices["shared_opt"]
                shared_state_t = indices["shared_opt_to_state"]
                correction = (hidden - first_hidden).index_select(0, shared_state_t)
                action_proj = projection.index_select(0, shared_opt_t)
                if self.candidate_up is not None:
                    action_proj = gemm(action_proj, self.candidate_up)
                opt_hidden.index_copy_(0, shared_opt_t, torch.tanh(action_proj + params["trunk_b"] + correction))

            # 7. Option hidden is private to this batch. Apply each disjoint
            # branch in place, with no gather or projection surviving into the next.
            del hidden, first_hidden, trunk_projection, projection
            if any_shared:
                del correction, action_proj
            for ctx_batch in ctx_batches:
                self._apply_context(opt_hidden, indices, ctx_batch, gemm)

            # 8. Actor heads + non-split critic readout
            # Elementwise dot products keep the readouts in IEEE FP32 even
            # while TF32 is enabled for the trunk (FP64 in reference mode).
            head_w = (params["heads"][int(phases_np[0])] if same_phase else
                      params["heads"].index_select(0, indices["opt_phase"]))
            residuals_t = (opt_hidden * head_w).sum(dim=1)

            if values_t is None:
                val_h = self._decision_mean(opt_hidden, opt_decision_idx_t, sizes_t, batch_size)
                values_t = (val_h * params["value_w"]).sum(dim=1) + params["value_bias"][0]
            if self.blend_alpha:
                critic_features = critic_h if self.split_policy else val_h
                fail_logit = (critic_features * params["fail_w"]).sum(dim=1) + params["fail_b"][0]
                p_fail = fail_logit.sigmoid()
                v_ok = (critic_features * params["v_ok_w"]).sum(dim=1) + params["v_ok_b"][0]
                v_fail = (critic_features * params["v_fail_w"]).sum(dim=1) + params["v_fail_b"][0]
                values_t = ((1.0 - self.blend_alpha) * values_t
                            + self.blend_alpha * ((1.0 - p_fail) * v_ok + p_fail * v_fail))
            if self.popart_state is not None:
                values_t = self.popart_state.denormalize(values_t)

            # Single device-to-host readback for the entire batch
            combined = torch.cat((residuals_t, values_t), dim=0).cpu().numpy()

        forward_seconds = perf_counter() - forward_started
        residuals_all = combined[:total_opts]
        values_all = combined[total_opts:]
        _require_finite(combined, "logits or value")

        outputs: list[tuple[np.ndarray, float]] = []
        cursor = 0
        for d, r in enumerate(requests):
            end = cursor + r.n_opts
            outputs.append((np.ascontiguousarray(residuals_all[cursor:end], dtype=np.float64), float(values_all[d])))
            cursor = end
        return outputs, pack_seconds, forward_seconds


def _precision_metrics(dtype):
    return dict(fp64_audit_requests=0, fp32_requests=0, fast_requests=0, fast_dtype=dtype,
                shadow_submitted=0, shadow_requests=0, shadow_pending=0,
                shadow_async_active=False, shadow_async_fallback_reason=None,
                shadow_warnings=0, precision_degraded=False,
                max_abs_residual_error=0.0, max_abs_value_error=0.0,
                shadow_last_sample=None, shadow_last_warning=None,
                audit_tier_events=dict(contract_fatal=0, numerical_rejected=0, precision_warning=0,
                                       precision_degrade=0, precision_fatal=0))


class _CpuReferenceEngine:
    """Use the frozen model's NumPy weights directly for FP64 replay and shadowing."""

    device = "cpu"
    dtype = "float64"

    def __init__(self, model, config=None):
        self.model = model
        self.blend_alpha = 0.0 if config is None else config.blend_alpha
        self.popart_state = None if config is None else config.popart_state
        architecture = getattr(model, "architecture", "ppo256")
        self.has_context = architecture in deep.CONTEXT_ARCHITECTURES
        self.has_visible = architecture in deep.VISIBLE_ARCHITECTURES
        self.context_branches = deep._context_branch_map(model.params) if self.has_context else {}
        self.context_branch_count = len(model.params.get("ctx_up", ()))

    def infer_batch(self, requests):
        packing = forward = 0.0
        outputs = []
        model = self.model
        for req in requests:
            started = perf_counter()
            _check_contract(req, has_context=self.has_context, has_visible=self.has_visible)
            fields = _dense_fields(req)
            _require_finite(np.concatenate([field.ravel() for field in fields]), "packed inputs")
            _require_finite(req.side, "decision_features")
            _require_finite(req.visible_global, "visible_state globals")
            _require_finite(req.visible_items, "visible_state items")
            pack = tuple(np.asarray(field, dtype=np.float64) for field in fields)
            if self.has_context:
                side = (np.zeros((req.n_opts, deep.CONTEXT_DIM)) if req.side is None
                        else np.asarray(req.side, dtype=np.float64))
                pack += (side,)
            if self.has_visible:
                pack += (np.asarray(req.visible_global, dtype=np.float64),
                         np.asarray(req.visible_items, dtype=np.float64),
                         np.array([[len(req.visible_items)]], dtype=np.int64))
            prepared = perf_counter()
            packing += prepared - started
            try:
                if isinstance(model, deep.DeepModel):
                    logits, cache = model._forward_room(model.params, req.phase, pack, card_indices=req.card_indices)
                else:
                    if req.card_indices is not None:
                        pack = (pack[0], *(field[req.card_indices] for field in pack[1:]))
                    logits, cache = v3._forward(model.params, req.phase, pack)
            except ValueError as exc:
                if str(exc).startswith("nonfinite "):
                    raise _NumericalError(str(exc)) from exc
                raise _RolloutContractError(str(exc)) from exc
            if self.popart_state is not None:
                value = float(denormalize_critic_value(model, model.params, cache, self.popart_state)[0])
            elif getattr(model, "has_bimodal_critic", False):
                value = float(model.critic_values(model.params, cache, blend_alpha=self.blend_alpha)[0])
            elif "critic_global_w" in model.params:
                value = float(model.critic_values(model.params, cache)[0])
            else:
                value = float(cache[-1].mean(axis=0) @ model.params["value_w"] + model.params["value_bias"][0])
            _require_finite(logits, "logits")
            if not math.isfinite(value):
                raise _NumericalError("nonfinite CPU reference value")
            outputs.append((logits, value))
            forward += perf_counter() - prepared
        return outputs, packing, forward

    def close(self):
        self.model = None


class _PrecisionDivergence(RuntimeError):
    pass


class _ShadowDrainTimeout(RuntimeError):
    pass


def _blas_threads(controller):
    return {lib["filepath"]: lib["num_threads"] for lib in controller.threadpool_info()
            if lib["user_api"] == "blas"}


@contextmanager
def _single_thread_blas(controller):
    before = _blas_threads(controller)
    if not before:
        raise RuntimeError("threadpoolctl detected no controllable BLAS libraries")
    try:
        with controller.threadpool_limits(limits=1, user_api="blas"):
            if _blas_threads(controller) != dict.fromkeys(before, 1):
                raise RuntimeError("threadpoolctl could not verify single-thread BLAS limits")
            yield
    finally:
        if _blas_threads(controller) != before:
            raise RuntimeError("threadpoolctl could not restore the original BLAS thread limits")


def _probe_threadpoolctl():
    controller = importlib.import_module("threadpoolctl")
    with _single_thread_blas(controller):
        pass
    return controller


@dataclass(frozen=True)
class _ShadowPolicy:
    dtype: str
    warn_tol: float
    degrade_tol: float
    fatal_tol: float
    deterministic: bool
    round_id: int
    checkpoint_sha: str | None
    generation: int


@dataclass(frozen=True)
class _ShadowRequest:
    req_id: int
    episode_id: int
    phase: int
    n_opts: int
    m_cards: int
    features: np.ndarray
    cards: np.ndarray
    peer_weights: np.ndarray
    pool_weights: np.ndarray
    occupancy: np.ndarray
    card_indices: np.ndarray | None
    side: np.ndarray | None
    visible_global: np.ndarray | None
    visible_items: np.ndarray | None
    item_delta = item_cache_entry = None


def _shadow_arrays(req):
    return (*_dense_fields(req), req.card_indices, req.side, req.visible_global, req.visible_items)


def _readonly_copy(array, dtype=None):
    if array is None:
        return None
    result = np.array(array, dtype=dtype, copy=True)
    result.flags.writeable = False
    return result


def _compare_shadow(reference, samples):
    rows, packing, forward = reference.infer_batch(tuple(req for req, *_ in samples))
    errors = tuple(
        (req.req_id, req.episode_id, req.phase, index,
         float(np.max(np.abs(logits - ref_logits))), abs(float(value) - ref_value))
        for (req, index, logits, value), (ref_logits, ref_value) in zip(samples, rows, strict=True)
    )
    return errors, packing, forward


def _run_shadow(reference, reference_lock, controller, policy, samples):
    with reference_lock, _single_thread_blas(controller):
        errors, _, _ = _compare_shadow(reference, samples)
    return policy, errors


def _mark_shadow_completed(ready, notify, _future):
    ready.set()
    if notify is not None:
        notify()


def _notify_shadow_done(cond):
    with cond:
        cond.notify_all()


class AuditedRolloutEngine:
    """Audit designated episodes and sampled fast requests against the CPU FP64 policy."""

    _SHADOW_LIMIT = 64
    _SHADOW_WARMUP = 8
    _SHADOW_STRIDE = 200

    def __init__(self, model, config, *, _async_shadow=False, _on_shadow_done=None):
        self.audit_id = config.audit_episode_id
        self._model = model
        self._fast_config = config
        self._next_shadow_at = 0
        self.metrics = _precision_metrics(config.dtype)
        self._set_thresholds(config.dtype)
        self.fast = BatchedTorchEngine(model, config)
        self.reference = _CpuReferenceEngine(model, config)
        self._reference_lock = threading.Lock()
        self._shadow_executor = None
        self._shadow_futures = deque()
        self._shadow_bytes = 0
        self._shadow_ready = threading.Event()
        self._round_id, self._checkpoint_sha, self._generation = 0, None, 0
        if _async_shadow:
            try:
                with self._reference_lock:
                    self._threadpoolctl = _probe_threadpoolctl()
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                self.metrics["shadow_async_fallback_reason"] = reason
                _LOG.warning("Async rollout shadow unavailable, using synchronous shadow: %s", reason)
            else:
                self._shadow_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jc-shadow")
                self._shadow_done = partial(_mark_shadow_completed, self._shadow_ready, _on_shadow_done)
                self.metrics["shadow_async_active"] = True

    @property
    def max_batch_options(self):
        return self.fast.max_batch_options

    def _set_thresholds(self, dtype):
        mixed = dtype in ("bfloat16", "float16")
        self._warn_tol = _parse_float_env(os.environ, "ROOM256_SHADOW_WARN_TOL", 5e-3 if mixed else 1e-3, 0, math.inf)
        self._degrade_tol = _parse_float_env(os.environ, "ROOM256_SHADOW_DEGRADE_TOL", 2e-2 if mixed else 1e-2, 0, math.inf)
        self._fatal_tol = _parse_float_env(os.environ, "ROOM256_SHADOW_FATAL_TOL", 0.5, 0, math.inf)
        if not self._warn_tol <= self._degrade_tol <= self._fatal_tol:
            raise ValueError("rollout shadow tolerances must be ordered warn <= degrade <= fatal")

    def _promote(self):
        config = self._fast_config
        if config.dtype == "float64" or (config.dtype == "float32" and not config.allow_tf32):
            return False
        if config.dtype == "float32":
            self.fast.allow_tf32 = False
            self._fast_config = replace(config, allow_tf32=False)
        else:
            config = replace(config, dtype="float32", allow_tf32=False)
            # Release the old GPU weights before admitting the promoted engine.
            item_cache = getattr(self.fast, "item_cache", None)
            self.fast.close()
            self.fast = BatchedTorchEngine(self._model, config)
            if item_cache is not None:
                self.fast.item_cache = item_cache
            self._fast_config = config
        self.metrics["fast_dtype"] = "float32"
        self.metrics["precision_degraded"] = True
        self.metrics["audit_tier_events"]["precision_degrade"] += 1
        self._generation += 1
        self._set_thresholds("float32")
        return True

    def infer_batch(self, requests):
        try:
            return self._infer_batch(requests)
        except _RolloutContractError:
            self.metrics["audit_tier_events"]["contract_fatal"] += 1
            raise
        except _NumericalError:
            self.metrics["audit_tier_events"]["numerical_rejected"] += 1
            raise

    def _infer_batch(self, requests):
        audit_indices = [i for i, req in enumerate(requests) if req.episode_id == self.audit_id]
        fast_indices = [i for i, req in enumerate(requests) if req.episode_id != self.audit_id]
        outputs = [None] * len(requests)
        packing = forward = 0.0

        for indices, engine in ((fast_indices, self.fast), (audit_indices, self.reference)):
            if indices:
                lane = [requests[i] for i in indices]
                if engine is self.reference:
                    with self._reference_lock:
                        rows, pack_s, fwd_s = engine.infer_batch(lane)
                else:
                    rows, pack_s, fwd_s = engine.infer_batch(lane)
                for index, row in zip(indices, rows, strict=True):
                    outputs[index] = row
                packing += pack_s
                forward += fwd_s

        sample = []
        next_shadow = self._next_shadow_at
        sample_count = self.metrics["shadow_submitted"]
        fast_start = self.metrics["fast_requests"]
        for offset, index in enumerate(fast_indices):
            fast_index = fast_start + offset
            if sample_count >= self._SHADOW_LIMIT:
                break
            if fast_index == next_shadow:
                sample.append((index, fast_index))
                sample_count += 1
                # Widen the stride in the tail so later decisions remain
                # represented without exceeding the per-round replay budget.
                if sample_count < self._SHADOW_WARMUP:
                    next_shadow = fast_index + 1
                else:
                    stride = self._SHADOW_STRIDE << ((sample_count - self._SHADOW_WARMUP) // 8)
                    next_shadow = stride if sample_count == self._SHADOW_WARMUP else fast_index + stride
        if sample:
            policy = _ShadowPolicy(self._fast_config.dtype, self._warn_tol, self._degrade_tol, self._fatal_tol,
                                   self._fast_config.deterministic, self._round_id, self._checkpoint_sha,
                                   self._generation)
            samples = tuple((requests[i], fast_index, *outputs[i]) for i, fast_index in sample)
            if self._shadow_executor is None:
                with self._reference_lock:
                    errors, pack_s, fwd_s = _compare_shadow(self.reference, samples)
                packing += pack_s
                forward += fwd_s
            self._next_shadow_at = next_shadow
            self.metrics["shadow_submitted"] = sample_count
            self.metrics["shadow_pending"] = sample_count - self.metrics["shadow_requests"]
        self.metrics["fp64_audit_requests"] += len(audit_indices)
        self.metrics["fast_requests"] += len(fast_indices)
        # Existing consumers used this name for the whole fast lane.
        self.metrics["fp32_requests"] = self.metrics["fast_requests"]
        if sample:
            if self._shadow_executor is None:
                self._count_shadow(len(errors))
                self._record_shadow(policy, errors)
            else:
                self._submit_shadow(policy, samples)
        return outputs, packing, forward

    def _submit_shadow(self, policy, samples):
        dtype = np.dtype("float64" if policy.dtype == "float64" else "float32")
        batch_bytes = sum(sum(a.nbytes for a in _shadow_arrays(req) if a is not None)
                          + (logits.size + 1) * dtype.itemsize for req, _, logits, _ in samples)
        self.harvest_shadow()
        while self._shadow_futures and (
            len(self._shadow_futures) >= _SHADOW_MAX_INFLIGHT_BATCHES
            or self._shadow_bytes + batch_bytes > _SHADOW_MAX_INFLIGHT_BYTES
        ):
            self._wait_for_shadow(_SHADOW_DRAIN_TIMEOUT_S)
            self.harvest_shadow()
        snapshots = tuple(
            (_ShadowRequest(req.req_id, req.episode_id, req.phase, req.n_opts, req.m_cards,
                            *(_readonly_copy(a) for a in _shadow_arrays(req))),
             index, _readonly_copy(logits, dtype), _readonly_copy(value, dtype))
            for req, index, logits, value in samples
        )
        future = self._shadow_executor.submit(_run_shadow, self.reference, self._reference_lock,
                                              self._threadpoolctl, policy, snapshots)
        self._shadow_futures.append((future, len(snapshots), batch_bytes))
        self._shadow_bytes += batch_bytes
        future.add_done_callback(self._shadow_done)

    def has_completed_shadow(self):
        return self._shadow_ready.is_set()

    def harvest_shadow(self):
        self._shadow_ready.clear()
        while self._shadow_futures and self._shadow_futures[0][0].done():
            future, count, batch_bytes = self._shadow_futures.popleft()
            self._shadow_bytes -= batch_bytes
            # Reference errors here are round failures. Replies may already have been sent.
            try:
                self._record_shadow(*future.result())
            finally:
                self._count_shadow(count)

    def _count_shadow(self, count):
        self.metrics["shadow_requests"] += count
        self.metrics["shadow_pending"] -= count

    def _record_shadow(self, policy, errors):
        fatal = None
        promote = False
        for req_id, episode_id, phase, fast_index, logit_error, value_error in errors:
            metadata = dict(req_id=req_id, episode_id=episode_id, phase=v3.KINDS[phase], fast_index=fast_index,
                            dtype=policy.dtype, round_id=policy.round_id, checkpoint_sha=policy.checkpoint_sha,
                            generation=policy.generation, logit_error=logit_error, value_error=value_error)
            self.metrics["shadow_last_sample"] = metadata
            self.metrics["max_abs_residual_error"] = max(self.metrics["max_abs_residual_error"], logit_error)
            self.metrics["max_abs_value_error"] = max(self.metrics["max_abs_value_error"], value_error)
            error = max(logit_error, value_error)
            if error > policy.fatal_tol:
                fatal = fatal or f"catastrophic rollout shadow divergence (tol={policy.fatal_tol}): {metadata}"
            elif error > policy.degrade_tol and policy.deterministic:
                fatal = fatal or "deterministic rollout cannot change precision mid-round"
            else:
                if error > policy.warn_tol and (error <= policy.degrade_tol or self._shadow_executor is None):
                    self.metrics["shadow_warnings"] += 1
                    self.metrics["audit_tier_events"]["precision_warning"] += 1
                    self.metrics["shadow_last_warning"] = metadata
                    _LOG.warning("Rollout precision shadow exceeded warning tolerance: %s", metadata,
                                 extra={"rollout_shadow": metadata})
                promote |= error > policy.degrade_tol
        if fatal is not None:
            self.metrics["audit_tier_events"]["precision_fatal"] += 1
            raise _PrecisionDivergence(fatal)
        if promote and policy.generation == self._generation and self._promote():
            _LOG.warning("Rollout precision promoted to IEEE FP32 after shadow divergence")

    def _wait_for_shadow(self, timeout_s):
        done, _ = wait((self._shadow_futures[0][0],), timeout=timeout_s)
        if not done:
            raise _ShadowDrainTimeout("rollout shadow verification did not drain before its deadline")

    def drain_shadow(self, timeout_s=30.0):
        deadline = monotonic() + timeout_s
        while True:
            self.harvest_shadow()
            if not self._shadow_futures:
                return
            self._wait_for_shadow(max(0.0, deadline - monotonic()))

    def close(self):
        try:
            if self._shadow_executor is not None:
                self._shadow_executor.shutdown(wait=not self._shadow_futures)
            if not self._shadow_futures:
                self.reference.close()
        finally:
            try:
                self.fast.close()
            finally:
                self._model = None


@dataclass
class _PendingReply:
    identity: tuple[int, int, int, str | None]
    event: threading.Event = field(default_factory=threading.Event)
    reply: bytes | None = None
    error: Exception | None = None


class _EpisodeItemDeltaTable:
    """An immutable wire-row dictionary for one client episode and checkpoint."""

    def __init__(self, round_id, checkpoint_sha):
        self.policy_version = checkpoint_sha
        self.round_id = round_id
        self.generation = self.seq = self.confirmed_count = 0
        self.rows = []
        self.row_ids = {}
        self.lock = threading.Lock()
        self.in_flight = 0
        self.closing = False

    def build(self, pack, dtype):
        with np.errstate(over="ignore", invalid="ignore"):
            rows = (np.ascontiguousarray(pack[7], dtype=dtype).reshape(-1, deep._ITEM_DIM)
                    if len(pack) == 9 else np.empty((0, deep._ITEM_DIM), dtype=dtype))
        _require_finite(rows, "visible_state items")
        return self._build((row.tobytes() for row in rows), len(rows), dtype)

    def _build(self, raw_rows, count, dtype):
        ids = np.empty(count, dtype="<i4")
        for index, raw in enumerate(raw_rows):
            row_id = self.row_ids.get(raw)
            if row_id is None:
                row_id = len(self.rows)
                self.row_ids[raw] = row_id
                self.rows.append(raw)
            ids[index] = row_id
        raw = b"".join(self.rows[self.confirmed_count:])
        rows = np.frombuffer(raw, dtype=dtype).reshape(-1, deep._ITEM_DIM)
        return _ItemDelta(self.generation, self.seq, self.confirmed_count, rows, ids)

    def resync(self, delta, server_generation):
        generation = max(self.generation, server_generation) + 1
        if generation > 0xFFFFFFFF:
            raise RuntimeError("rollout item table generation space exhausted")
        previous = self.rows
        self.generation = generation
        self.seq = self.confirmed_count = 0
        self.rows = []
        self.row_ids.clear()
        # Compact to the current decision, preserving exact row bytes, order and multiplicity.
        return self._build((previous[index] for index in delta.item_ids), len(delta.item_ids), delta.new_rows.dtype)


class RolloutInferenceClient:
    """Send on one serialized pipe and dispatch replies by request ID."""

    def __init__(self, conn, slot: int, timeout_s: float, checkpoint_sha: str | None = None,
                 *, round_id: int = 0, max_in_flight: int | None = None):
        self._conn = conn
        self._slot = int(slot)
        self._timeout_s = float(timeout_s)
        self.checkpoint_sha = checkpoint_sha
        self.round_id = round_id
        self._req_id = 0
        self._last_sent_id = 0
        self._closed = False
        self._write_lock = threading.Lock()
        self._episode_cond = threading.Condition(self._write_lock)
        self._episode_tables: dict[int, _EpisodeItemDeltaTable] = {}
        self._pending_lock = threading.Lock()
        self._pending: dict[int, _PendingReply] = {}
        self._failure: Exception | None = None
        self._active_episodes = 0
        self._rebinding = False
        self._capacity = threading.BoundedSemaphore(max_in_flight) if max_in_flight is not None else nullcontext()
        self._version = PROTOCOL_VERSION_V1
        self._dtype_code = 0
        self._audit_episode_id = None
        self.requests = 0
        self.ipc_seconds = 0.0
        self._reader_thread = threading.Thread(target=self._read_replies,
                                               name=f"room256-rollout-client-{slot}", daemon=True)
        self._reader_thread.start()

    @classmethod
    def attach(cls, endpoint, *, close_others: bool = True) -> "RolloutInferenceClient":
        """Claim one worker pipe slot from the server endpoint in worker_init."""
        slot_counter, worker_conns, timeout_s, proto_ver, checkpoint_sha, *binding = endpoint
        round_id, max_in_flight = binding if binding else (0, None)
        if proto_ver not in (PROTOCOL_VERSION_V1, PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3):
            raise RuntimeError(f"unsupported rollout inference protocol: {proto_ver}")
        with slot_counter.get_lock():
            slot = int(slot_counter.value)
            slot_counter.value = slot + 1
        if not 0 <= slot < len(worker_conns):
            if close_others:
                for conn in worker_conns:
                    try:
                        conn.close()
                    except OSError:
                        pass
            raise RuntimeError(
                f"rollout inference worker slot {slot} exceeds allocated slots ({len(worker_conns)})"
            )
        my_conn = worker_conns[slot]
        if close_others:
            for idx, conn in enumerate(worker_conns):
                if idx != slot:
                    try:
                        conn.close()
                    except OSError:
                        pass
        hello = _HELLO_STRUCT.pack(_MSG_HELLO, proto_ver, slot, os.getpid())
        if proto_ver != PROTOCOL_VERSION_V1:
            hello += _checkpoint_token(checkpoint_sha)
        my_conn.send_bytes(hello)
        if not my_conn.poll(timeout_s):
            my_conn.close()
            raise TimeoutError(f"rollout inference server handshake timed out after {timeout_s:.1f}s")
        ack = my_conn.recv_bytes()
        dtype_code = 0
        audit_episode_id = -1
        if len(ack) == _ACK_STRUCT.size:
            msg_type, version = _ACK_STRUCT.unpack(ack)
        elif len(ack) == _ACK_STRUCT_V2.size:
            msg_type, version, dtype_code, audit_episode_id = _ACK_STRUCT_V2.unpack(ack)
        else:
            my_conn.close()
            raise RuntimeError("invalid rollout inference handshake response")
        ack_size = _ACK_STRUCT.size if version == PROTOCOL_VERSION_V1 else _ACK_STRUCT_V2.size
        if (msg_type != _MSG_ACK or version not in (PROTOCOL_VERSION_V1, proto_ver)
                or len(ack) != ack_size or dtype_code not in (0, 1) or not -1 <= audit_episode_id <= 0xFFFFFFFF):
            my_conn.close()
            raise RuntimeError("rollout inference server rejected handshake")
        client = cls(my_conn, slot=slot, timeout_s=timeout_s, checkpoint_sha=checkpoint_sha,
                     round_id=round_id, max_in_flight=max_in_flight)
        client._version = version
        client._dtype_code = dtype_code
        client._audit_episode_id = None if audit_episode_id < 0 else audit_episode_id
        atexit.register(client.close)
        return client

    def _fail_pending(self, error):
        with self._pending_lock:
            self._failure = self._failure or error
            for waiter in self._pending.values():
                if not waiter.event.is_set():
                    waiter.error = RuntimeError(str(self._failure))
                    waiter.event.set()

    def _read_replies(self):
        try:
            while not self._closed:
                if not self._conn.poll(0.01):
                    continue
                raw = self._conn.recv_bytes()
                if not raw:
                    raise RuntimeError("empty reply from rollout inference server")
                error = None
                if raw[0] == _MSG_RESULT and len(raw) >= _RESULT_STRUCT.size:
                    _, req_id, _, _ = _RESULT_STRUCT.unpack_from(raw)
                elif self._version == PROTOCOL_VERSION_V3 and raw[0] == _MSG_RESYNC and len(raw) >= _RESYNC_STRUCT.size:
                    _, req_id, _, size = _RESYNC_STRUCT.unpack_from(raw)
                    if len(raw) != _RESYNC_STRUCT.size + size:
                        raise RuntimeError("malformed resync reply from rollout inference server")
                elif raw[0] == _MSG_ACK and len(raw) == _ACK_STRUCT_V2.size + _REBIND_ACK_ID.size:
                    req_id, = _REBIND_ACK_ID.unpack_from(raw, _ACK_STRUCT_V2.size)
                elif raw[0] == _MSG_ERROR and len(raw) >= _ERROR_STRUCT.size:
                    _, req_id, size = _ERROR_STRUCT.unpack_from(raw)
                    if len(raw) != _ERROR_STRUCT.size + size:
                        raise RuntimeError("malformed error reply from rollout inference server")
                    detail = raw[_ERROR_STRUCT.size:].decode("utf-8", errors="replace")
                    error = (_NumericalError(detail) if detail.startswith(_NUMERICAL_PREFIX)
                             else RuntimeError(f"rollout inference server error (req {req_id}): {detail}"))
                    if req_id == 0:
                        self._fail_pending(error)
                        return
                else:
                    raise RuntimeError("malformed reply from rollout inference server")
                with self._pending_lock:
                    if not 1 <= req_id <= self._last_sent_id:
                        raise RuntimeError(f"invalid rollout inference reply request ID {req_id}")
                    waiter = self._pending.get(req_id)
                    if waiter is not None and not waiter.event.is_set():
                        waiter.reply = raw
                        waiter.error = error
                        waiter.event.set()
        except (EOFError, OSError, RuntimeError) as exc:
            self._fail_pending(RuntimeError(f"rollout inference reply reader failed: {exc}"))

    def _next_request_id(self):
        # Never reuse an ID, including after timeout or across policy versions.
        if self._req_id == 0xFFFFFFFF:
            raise RuntimeError("rollout inference request ID space exhausted")
        self._req_id += 1
        return self._req_id

    def _ensure_usable(self):
        if self._closed:
            raise RuntimeError("rollout inference client is closed")
        if self._failure is not None:
            raise RuntimeError(str(self._failure)) from self._failure
        if self._rebinding:
            raise RuntimeError("rollout inference client is rebinding")

    def _send_request(self, waiter, payload):
        req_id = waiter.identity[2]
        with self._pending_lock:
            if self._failure is not None:
                raise RuntimeError(str(self._failure)) from self._failure
            self._pending[req_id] = waiter
            self._last_sent_id = req_id
        try:
            self._conn.send_bytes(payload)
        except (EOFError, OSError) as exc:
            error = RuntimeError(f"rollout inference server disconnected while sending: {exc}")
            self._fail_pending(error)
            with self._pending_lock:
                self._pending.pop(req_id)
            raise error from exc

    def _wait_for_reply(self, waiter):
        req_id = waiter.identity[2]
        ready = waiter.event.wait(self._timeout_s)
        if not ready:
            with self._pending_lock:
                self._pending.pop(req_id)
                waiter.error = TimeoutError(
                    f"rollout inference request {req_id} timed out after {self._timeout_s:.2f}s"
                )
        if waiter.error is not None:
            raise waiter.error
        return waiter.reply

    def set_active(self, active: bool) -> None:
        with self._write_lock:
            if self._closed:
                return
            if active:
                self._ensure_usable()
                self._active_episodes += 1
                if self._active_episodes != 1:
                    return
                flag = _STATE_ACTIVE
            else:
                if self._active_episodes == 0:
                    return
                self._active_episodes -= 1
                if self._active_episodes != 0:
                    return
                flag = _STATE_IDLE
            try:
                self._conn.send_bytes(_STATE_STRUCT.pack(_MSG_STATE, self._version, flag))
            except (EOFError, OSError) as exc:
                self._fail_pending(RuntimeError(f"rollout inference state send failed: {exc}"))

    @contextmanager
    def episode_scope(self, episode_id=0):
        ep_id = int(episode_id) & 0xFFFFFFFF
        token = _ACTIVE_EPISODE_ID.set(ep_id)
        table = None
        active = False
        try:
            if self._version == PROTOCOL_VERSION_V3:
                with self._write_lock:
                    self._ensure_usable()
                    if ep_id in self._episode_tables:
                        raise RuntimeError(f"rollout episode {ep_id} already has an active item table")
                    table = self._episode_tables[ep_id] = _EpisodeItemDeltaTable(self.round_id, self.checkpoint_sha)
            try:
                self.set_active(True)
                active = True
                yield
            finally:
                try:
                    if table is not None:
                        self._end_episode(ep_id, table)
                finally:
                    if active:
                        self.set_active(False)
        finally:
            _ACTIVE_EPISODE_ID.reset(token)

    def _end_episode(self, ep_id, table):
        with self._episode_cond:
            table.closing = True
            self._episode_cond.wait_for(lambda: not table.in_flight)
            del self._episode_tables[ep_id]
            table.rows.clear()
            table.row_ids.clear()
            if not self._closed and self._failure is None:
                try:
                    self._conn.send_bytes(_EP_END_STRUCT.pack(
                        _MSG_EP_END, self._version, table.round_id, ep_id, table.generation,
                    ))
                except (EOFError, OSError) as exc:
                    self._fail_pending(RuntimeError(f"rollout inference episode end send failed: {exc}"))

    def infer(
        self,
        phase: int,
        pack: tuple,
        card_indices: np.ndarray | None = None,
        *,
        episode_id: int | None = None,
    ) -> tuple[np.ndarray, float]:
        ep_id = _ACTIVE_EPISODE_ID.get() if episode_id is None else int(episode_id) & 0xFFFFFFFF
        if self._version == PROTOCOL_VERSION_V3:
            with self._episode_cond:
                self._ensure_usable()
                table = self._episode_tables.get(ep_id)
                if table is not None:
                    if table.closing:
                        raise RuntimeError(f"rollout episode {ep_id} is closing")
                    table.in_flight += 1
            if table is None:
                # Direct calls use an isolated one-decision episode.
                with self.episode_scope(ep_id):
                    return self.infer(phase, pack, card_indices, episode_id=ep_id)
            try:
                with table.lock:
                    return self._infer_delta(ep_id, phase, pack, card_indices, table)
            finally:
                with self._episode_cond:
                    table.in_flight -= 1
                    self._episode_cond.notify_all()
        return self._decode_result(self._exchange_infer(
            ep_id, lambda req_id: _encode_infer_request(req_id, ep_id, phase, pack, card_indices,
                                                       version=self._version, dtype_code=(
                                                           0 if ep_id == self._audit_episode_id else self._dtype_code
                                                       )),
        ), len(pack[0]))

    def _infer_delta(self, ep_id, phase, pack, card_indices, table):
        if (table.round_id, table.policy_version) != (self.round_id, self.checkpoint_sha):
            raise RuntimeError("rollout episode item table has a stale policy binding")
        dtype_code = 0 if ep_id == self._audit_episode_id else self._dtype_code
        delta = table.build(pack, _WIRE_DTYPES[dtype_code])
        payload = b""

        def encode(req_id):
            nonlocal payload
            payload = _encode_infer_request(req_id, ep_id, phase, pack, card_indices,
                                            version=PROTOCOL_VERSION_V3, dtype_code=dtype_code, delta=delta)
            return payload

        reply = self._exchange_infer(ep_id, encode)
        if reply[0] == _MSG_RESYNC:
            _, _, generation, _ = _RESYNC_STRUCT.unpack_from(reply)
            tail_bytes = delta.new_rows.nbytes + delta.item_ids.nbytes
            frame = memoryview(payload)
            dense = frame[_INFER_STRUCT_V3.size:len(frame) - tail_bytes]
            fields = list(_INFER_STRUCT_V3.unpack_from(frame)[3:11])
            delta = table.resync(delta, generation)

            def resend(req_id):
                fields[1] = req_id
                return _encode_v3(fields, dtype_code, (dense,), delta)

            reply = self._exchange_infer(ep_id, resend)
            if reply[0] == _MSG_RESYNC:
                detail = reply[_RESYNC_STRUCT.size:].decode("utf-8", errors="replace")
                raise RuntimeError(f"rollout item table resync retry was rejected: {detail}")
        result = self._decode_result(reply, len(pack[0]))
        table.confirmed_count = max(table.confirmed_count, delta.base_count + len(delta.new_rows))
        table.seq += 1
        return result

    def _exchange_infer(self, ep_id, encode):
        with self._capacity:
            with self._write_lock:
                self._ensure_usable()
                req_id = self._next_request_id()
                payload = encode(req_id)
                waiter = _PendingReply((self.round_id, ep_id, req_id, self.checkpoint_sha))
                started = perf_counter()
                self._send_request(waiter, payload)
            try:
                reply = self._wait_for_reply(waiter)
                if reply[0] != _MSG_RESULT and not (self._version == PROTOCOL_VERSION_V3 and reply[0] == _MSG_RESYNC):
                    raise RuntimeError(f"unexpected rollout inference reply type {reply[0]}")
                return reply
            finally:
                with self._pending_lock:
                    self._pending.pop(req_id, None)
                    if waiter.reply is not None:
                        self.ipc_seconds += perf_counter() - started
                        self.requests += 1

    @staticmethod
    def _decode_result(reply, option_count):
        _, req_id, value, n_opts = _RESULT_STRUCT.unpack_from(reply)
        if n_opts != option_count:
            raise RuntimeError(f"rollout inference option count mismatch for request {req_id}")
        expected_len = _RESULT_STRUCT.size + n_opts * 8
        if len(reply) != expected_len:
            raise RuntimeError(f"rollout inference reply length mismatch: got {len(reply)}, expected {expected_len}")
        residuals = np.frombuffer(reply, dtype="<f8", count=n_opts, offset=_RESULT_STRUCT.size).copy()
        if not np.isfinite(residuals).all() or not math.isfinite(value):
            raise ValueError("nonfinite logits or value returned by rollout inference server")
        return residuals, float(value)

    def rebind(self, round_id, checkpoint_sha, *, audit_episode_id=None):
        with self._write_lock:
            self._ensure_usable()
            with self._pending_lock:
                if self._pending or self._active_episodes or self._episode_tables:
                    raise RuntimeError("rollout client rebind requires no pending requests or active episodes")
            if self._version == PROTOCOL_VERSION_V1:
                raise RuntimeError("rollout client rebind requires protocol v2 or v3")
            req_id = self._next_request_id()
            payload = _REBIND_STRUCT.pack(_MSG_REBIND, self._version, req_id, round_id)
            waiter = _PendingReply((round_id, 0, req_id, checkpoint_sha))
            self._send_request(waiter, payload + _checkpoint_token(checkpoint_sha))
            self._rebinding = True
        try:
            ack = self._wait_for_reply(waiter)
            if ack[0] != _MSG_ACK:
                raise RuntimeError("invalid rollout inference rebind response")
            _, version, dtype_code, audit_id = _ACK_STRUCT_V2.unpack_from(ack)
            if (version != self._version or dtype_code not in (0, 1) or not -1 <= audit_id <= 0xFFFFFFFF
                    or (audit_episode_id is not None and audit_id != audit_episode_id)):
                raise RuntimeError("invalid rollout inference rebind ACK")
            with self._write_lock:
                if self._closed:
                    raise RuntimeError("rollout inference client is closed")
                self.round_id, self.checkpoint_sha = round_id, checkpoint_sha
                self._dtype_code = dtype_code
                self._audit_episode_id = None if audit_id < 0 else audit_id
        except Exception as exc:
            self._fail_pending(exc)
            raise
        finally:
            with self._write_lock, self._pending_lock:
                self._pending.pop(req_id, None)
                self._rebinding = False

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            self._fail_pending(RuntimeError("rollout inference client is closed"))
            try:
                self._conn.send_bytes(_STATE_STRUCT.pack(_MSG_STATE, self._version, _STATE_BYE))
            except (EOFError, OSError):
                pass
            self._reader_thread.join()
            self._conn.close()
            atexit.unregister(self.close)


class BatchedRolloutServer:
    """Single-owner parent-process inference server batching across worker pipes."""

    def __init__(
        self,
        model,
        config: RolloutConfig,
        *,
        max_workers: int,
        checkpoint_sha: str | None = None,
        mp_context=None,
        worker_concurrency: int = 1,
        round_id: int = 0,
        _engine_factory=None,
    ):
        if not config.enabled:
            raise ValueError("BatchedRolloutServer requires an enabled RolloutConfig")
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        self._validate_blend(model, config)
        self._validate_round_settings(round_id, worker_concurrency)
        self.model = model
        self._config = config
        self.max_workers = max_workers
        self.checkpoint_sha = checkpoint_sha
        self._ctx = mp_context if mp_context is not None else multiprocessing.get_context("spawn")
        self._engine_factory = _engine_factory
        self._round_id = round_id
        self.worker_concurrency = worker_concurrency
        self._initial_round = round_id
        self._initial_checkpoint_sha = checkpoint_sha
        self._initial_timeout = config.request_timeout_s
        self._protocol = PROTOCOL_VERSION_V3 if config.item_delta else PROTOCOL_VERSION
        self._architecture = architecture = getattr(model, "architecture", "ppo256")
        self._has_context = architecture in deep.CONTEXT_ARCHITECTURES
        self._has_visible = architecture in deep.VISIBLE_ARCHITECTURES

        pairs = [self._ctx.Pipe(duplex=True) for _ in range(max_workers)]
        self._parent_conns = [p for p, _ in pairs]
        self._worker_conns = [w for _, w in pairs]
        self._slot_counter = self._ctx.Value("i", 0)
        self._send_locks = [threading.Lock() for _ in range(max_workers)]

        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._lifecycle_lock = threading.Lock()
        self._engine_requested = True
        self._engine_active = False
        self._drain_requested = None
        self._queue: deque[_InferRequest] = deque()
        self._connected_slots: set[int] = set()
        self._active_slots: set[int] = set()
        self._slot_round: dict[int, int] = {}
        self._episode_requests: Counter[tuple[int, int]] = Counter()
        self._item_cache = None
        self._in_flight_requests = 0
        self._executing_batch = 0
        self._fatal_error: str | None = None
        self._fatal_reported = False
        self._started = False
        self._closed = False
        self._started_at = 0.0
        self._finished_at = 0.0
        self._ready_event = threading.Event()
        self._init_error: str | None = None

        self._reader_threads: list[threading.Thread] = []
        self._gpu_thread: threading.Thread | None = None

        self._reset_round_metrics()

    def _reset_round_metrics(self):
        self._precision_metrics = {}
        self._item_metrics = {}
        self._ipc_v2_equivalent_bytes = 0
        self._ipc_v3_bytes = 0
        self._admitted_options = self.config.max_batch_options
        self._dtype_code = int(self.config.mode == "cuda" and self.config.dtype != "float64")
        self._peak_in_flight = 0
        self._forward_concurrency = self._peak_forward_concurrency = 0
        self._total_requests = 0
        self._total_batches = 0
        self._total_options = 0
        self._multi_decision_batches = 0
        self._multi_worker_batches = 0
        self._multi_episode_batches = 0
        self._mixed_phase_batches = 0
        self._same_phase_batches = 0
        self._max_batch_decisions = 0
        self._max_batch_options = 0
        self._requests_by_phase: Counter[str] = Counter()
        self._server_pack_seconds = 0.0
        self._server_forward_seconds = 0.0
        self._server_queue_wait_seconds = 0.0
        self._errors = 0
        self._numerical_errors = 0
        self._fatal_tier = None

    @staticmethod
    def _validate_round_settings(round_id, worker_concurrency):
        if type(round_id) is not int or not 0 <= round_id <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("rollout round_id must be an unsigned 64-bit integer")
        if type(worker_concurrency) is not int or not 1 <= worker_concurrency <= 8:
            raise ValueError("rollout worker concurrency must be an integer in 1..8")

    def worker_endpoint(self):
        endpoint = (
            self._slot_counter,
            tuple(self._worker_conns),
            self._initial_timeout,
            self._protocol,
            self._initial_checkpoint_sha,
        )
        if self._initial_round or self.worker_concurrency > 1:
            return (*endpoint, self._initial_round, self.worker_concurrency)
        return endpoint

    def _requests_drained(self):
        return not (self._queue or self._executing_batch or self._active_slots or self._in_flight_requests)

    def _wait_drained(self, timeout_s, *, deadline=None):
        if deadline is None:
            deadline = monotonic() + timeout_s
        while True:
            self._check_running()
            if self._requests_drained():
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError(f"rollout round {self._round_id} did not drain after {timeout_s}s")
            self._cond.wait(remaining)

    def _check_running(self):
        if self._fatal_error is not None:
            self._fatal_reported = True
            error_type = _PrecisionDivergence if self._fatal_tier == "precision_fatal" else RuntimeError
            raise error_type(self._fatal_error)
        if not self._started or self._closed:
            raise RuntimeError("rollout server is not running")

    def drain_round(self, timeout_s=30.0):
        deadline = monotonic() + timeout_s
        with self._lifecycle_lock, self._cond:
            self._wait_drained(timeout_s, deadline=deadline)
            if not self._engine_active or not self._precision_metrics.get("shadow_async_active"):
                if self._item_cache is not None:
                    self._item_cache.discard()
                return self.telemetry()
            # Hold new request admissions until the owner clears the cache
            # after harvesting. Readers still handle episode-end messages.
            self._drain_requested = deadline
            self._cond.notify_all()
            self._cond.wait_for(lambda: self._drain_requested is None or self._fatal_error is not None
                                or self._closed, timeout=max(0.0, deadline - monotonic()))
            self._check_running()
            if self._drain_requested is None:
                return self.telemetry()
            detail = "rollout shadow verification did not drain before its deadline"
            recipients = self._latch_failure(detail, "engine_fatal")
        self._broadcast_failure(detail, recipients)
        self._check_running()

    def release_engine(self):
        with self._lifecycle_lock, self._cond:
            self._wait_drained(_SHADOW_DRAIN_TIMEOUT_S)
            # Close admissions under the same lock as the drain check.
            self._engine_requested = False
            self._cond.notify_all()
            self._cond.wait_for(lambda: not self._engine_active)
            self._check_running()
            self.model = None
            self._finished_at = perf_counter()

    def activate_round(self, model, config, *, checkpoint_sha, round_id, worker_concurrency=None):
        with self._lifecycle_lock, self._cond:
            self._wait_drained(0)
            if self._engine_requested or self._engine_active:
                raise RuntimeError("release the previous rollout engine before activating a round")
            concurrency = self.worker_concurrency if worker_concurrency is None else worker_concurrency
            self._validate_round_settings(round_id, concurrency)
            if round_id <= self._round_id:
                raise ValueError("rollout round_id must increase")
            if (not config.enabled or getattr(model, "architecture", "ppo256") != self._architecture
                    or config.item_delta != (self._protocol == PROTOCOL_VERSION_V3)):
                raise ValueError("incompatible rollout round configuration or model architecture")
            self._validate_blend(model, config)
            self.model = model
            self._config = config
            self.checkpoint_sha = checkpoint_sha
            self._round_id = round_id
            self.worker_concurrency = concurrency
            self._reset_round_metrics()
            self._started_at = perf_counter()
            self._finished_at = 0.0
            self._engine_requested = True
            self._cond.notify_all()
            self._cond.wait_for(lambda: self._engine_active or self._fatal_error is not None or self._closed)
            self._check_running()

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, config):
        with self._lifecycle_lock:
            if (config.blend_alpha != self._config.blend_alpha
                    or config.record_blend_alpha != self._config.record_blend_alpha):
                raise ValueError("rollout blend_alpha can only change when activating a drained round")
            self._config = config

    @staticmethod
    def _validate_blend(model, config):
        if config.blend_alpha and not getattr(model, "has_bimodal_critic", False):
            raise ValueError("rollout blend_alpha > 0 requires bimodal critic heads")

    def start(self) -> "BatchedRolloutServer":
        if self._closed:
            raise RuntimeError("rollout inference server is closed")
        if self._started:
            return self
        self._started = True
        self._started_at = perf_counter()
        self._gpu_thread = threading.Thread(
            target=self._gpu_loop, name="room256-rollout-gpu-owner", daemon=True
        )
        self._gpu_thread.start()
        self._ready_event.wait()
        if self._init_error is not None:
            try:
                self._check_running()
            finally:
                self.close()

        for slot in range(self.max_workers):
            thread = threading.Thread(
                target=self._reader_loop,
                args=(slot,),
                name=f"room256-rollout-reader-{slot}",
                daemon=True,
            )
            thread.start()
            self._reader_threads.append(thread)
        return self

    def __enter__(self) -> "BatchedRolloutServer":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            self.close()
        else:
            with suppress(BaseException):
                self.close()

    def _send_reply(self, slot: int, payload: bytes) -> None:
        with self._send_locks[slot]:
            try:
                self._parent_conns[slot].send_bytes(payload)
            except (BrokenPipeError, EOFError, OSError):
                pass

    def _fail(self, detail, tier, *, slot=None):
        with self._cond:
            recipients = self._latch_failure(detail, tier, slot=slot)
        self._broadcast_failure(detail, recipients)

    def _latch_failure(self, detail, tier, *, slot=None):
        # Called under _cond so a drain deadline closes admissions atomically.
        if self._fatal_error is not None:
            return ()
        self._fatal_error = detail
        self._fatal_tier = tier
        self._errors += 1
        self._finish_requests(self._queue)
        self._queue.clear()
        self._cond.notify_all()
        if self._item_cache is not None:
            self._item_cache.discard()
        return self._connected_slots | ({slot} if slot is not None else set())

    def _broadcast_failure(self, detail, recipients):
        for recipient in recipients:
            self._send_reply(recipient, _encode_error(0, detail))

    def _round_ack(self, version):
        audit_id = self.config.audit_episode_id
        return _ACK_STRUCT_V2.pack(_MSG_ACK, version, self._dtype_code,
                                   -1 if audit_id is None else audit_id)

    def _finish_requests(self, requests):
        self._in_flight_requests -= len(requests)
        for req in requests:
            if req.item_delta is not None:
                key = (req.slot, req.episode_id)
                self._episode_requests[key] -= 1
                if not self._episode_requests[key]:
                    del self._episode_requests[key]

    def _end_worker_episode(self, slot, raw, version):
        if version != PROTOCOL_VERSION_V3 or len(raw) != _EP_END_STRUCT.size:
            raise _RolloutContractError("malformed rollout episode end")
        _, ver, round_id, episode_id, generation = _EP_END_STRUCT.unpack(raw)
        with self._cond:
            if ver != version or round_id != self._slot_round.get(slot):
                raise _RolloutContractError("rollout episode end has a stale round or protocol")
            self._ipc_v3_bytes += len(raw)
            self._cond.wait_for(lambda: not self._episode_requests[slot, episode_id]
                                or self._fatal_error is not None or self._stop_event.is_set())
            if self._item_cache is not None and round_id == self._round_id:
                self._item_cache.discard(slot=slot, episode_id=episode_id, generation=generation)

    def _require_slot_bound(self, slot):
        if (not self._engine_requested or not self._engine_active
                or self._slot_round.get(slot, 0) != self._round_id):
            raise _RolloutContractError("stale round or unbound policy version (or inactive engine)")

    def _reader_loop(self, slot: int) -> None:
        conn = self._parent_conns[slot]
        version = None
        worker = None
        try:
            while not self._stop_event.is_set():
                try:
                    if not conn.poll(0.01):
                        # The parent keeps worker endpoints for spawning. An exited
                        # child can therefore leave a pipe that never reports EOF.
                        if worker is not None and worker.exitcode is not None:
                            break
                        continue
                    raw = conn.recv_bytes()
                except (EOFError, OSError, ValueError):
                    break
                try:
                    if self._stop_event.is_set():
                        break
                    if not raw:
                        raise _RolloutContractError("empty rollout message")
                    msg_type = raw[0]
                    if msg_type == _MSG_HELLO:
                        if version is not None or len(raw) < _HELLO_STRUCT.size:
                            raise _RolloutContractError("malformed or repeated HELLO")
                        _, ver, claimed_slot, pid = _HELLO_STRUCT.unpack_from(raw)
                        if not PROTOCOL_VERSION_V1 <= ver <= self._protocol or claimed_slot != slot:
                            raise _RolloutContractError("protocol or slot mismatch")
                        if ver == PROTOCOL_VERSION_V1:
                            if len(raw) != _HELLO_STRUCT.size:
                                raise _RolloutContractError("malformed v1 HELLO")
                        elif raw[_HELLO_STRUCT.size:] != _checkpoint_token(self._initial_checkpoint_sha):
                            raise _RolloutContractError(f"checkpoint mismatch in v{ver} HELLO")
                        version = ver
                        if ver == PROTOCOL_VERSION_V3 and pid != os.getpid():
                            worker = next((child for child in multiprocessing.active_children() if child.pid == pid), None)
                        with self._cond:
                            fatal = self._fatal_error
                            ack = _ACK_STRUCT.pack(_MSG_ACK, ver) if ver == PROTOCOL_VERSION_V1 else self._round_ack(ver)
                            if fatal is None:
                                self._connected_slots.add(slot)
                                self._slot_round[slot] = self._initial_round
                        self._send_reply(slot, ack if fatal is None else _encode_error(0, fatal))
                    elif msg_type == _MSG_REBIND:
                        if version not in (PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3) or len(raw) != _REBIND_STRUCT.size + 32:
                            raise _RolloutContractError("malformed rollout rebind")
                        _, ver, req_id, round_id = _REBIND_STRUCT.unpack_from(raw)
                        with self._cond:
                            if (ver != version or req_id == 0 or round_id != self._round_id
                                    or raw[_REBIND_STRUCT.size:] != _checkpoint_token(self.checkpoint_sha)
                                    or not self._engine_requested or not self._engine_active
                                    or slot in self._active_slots):
                                raise _RolloutContractError("rollout rebind round, checkpoint or state mismatch")
                            fatal = self._fatal_error
                            if fatal is None:
                                self._slot_round[slot] = round_id
                                ack = self._round_ack(version) + _REBIND_ACK_ID.pack(req_id)
                        self._send_reply(slot, ack if fatal is None else _encode_error(0, fatal))
                    elif msg_type == _MSG_STATE:
                        if len(raw) != _STATE_STRUCT.size:
                            raise _RolloutContractError("malformed rollout worker state")
                        _, ver, flag = _STATE_STRUCT.unpack(raw)
                        if ver != (version or PROTOCOL_VERSION_V1) or flag not in (
                            _STATE_ACTIVE, _STATE_IDLE, _STATE_BYE
                        ):
                            raise _RolloutContractError("invalid protocol version or rollout worker state")
                        with self._cond:
                            if flag == _STATE_ACTIVE:
                                self._cond.wait_for(lambda: self._drain_requested is None
                                                    or self._fatal_error is not None or self._stop_event.is_set())
                                if self._fatal_error is None and not self._stop_event.is_set():
                                    self._require_slot_bound(slot)
                                    self._active_slots.add(slot)
                            else:
                                self._active_slots.discard(slot)
                            self._cond.notify_all()
                        if flag == _STATE_BYE:
                            break
                    elif msg_type == _MSG_EP_END:
                        self._end_worker_episode(slot, raw, version)
                    elif msg_type == _MSG_INFER:
                        with self._cond:
                            fatal = self._fatal_error
                            if fatal is None and not self._stop_event.is_set():
                                self._require_slot_bound(slot)
                        if fatal is not None:
                            self._send_reply(slot, _encode_error(0, fatal))
                            continue
                        if len(raw) < 2 or raw[1] != (version or PROTOCOL_VERSION_V1):
                            raise _RolloutContractError("inference request protocol mismatch")
                        req = _decode_infer_request(raw, slot)
                        _check_contract(req, has_context=self._has_context, has_visible=self._has_visible)
                        with self._cond:
                            # Other readers can fill the queue while this request is decoded.
                            self._cond.wait_for(lambda: (self._drain_requested is None
                                                        and self._in_flight_requests < self.config.max_in_flight)
                                                or self._fatal_error is not None or self._stop_event.is_set())
                            fatal = self._fatal_error
                            if fatal is None and not self._stop_event.is_set():
                                self._require_slot_bound(slot)
                                if version in (PROTOCOL_VERSION_V2, PROTOCOL_VERSION_V3):
                                    dtype_code = 0 if req.episode_id == self.config.audit_episode_id else self._dtype_code
                                    if raw[2] != dtype_code:
                                        raise _RolloutContractError("inference request dtype conflicts with negotiated precision")
                                self._connected_slots.add(slot)
                                req.enqueued_at = perf_counter()
                                self._queue.append(req)
                                self._in_flight_requests += 1
                                if version == PROTOCOL_VERSION_V3:
                                    self._episode_requests[slot, req.episode_id] += 1
                                    self._ipc_v3_bytes += len(raw)
                                self._peak_in_flight = max(self._peak_in_flight, self._in_flight_requests)
                                self._cond.notify_all()
                        if fatal is not None:
                            self._send_reply(slot, _encode_error(0, fatal))
                        del req
                    else:
                        raise _RolloutContractError(f"unknown message type {msg_type}")
                except _RolloutContractError as exc:
                    if not self._stop_event.is_set():
                        self._fail(f"fatal rollout contract error: {exc}", "contract_fatal", slot=slot)
                finally:
                    raw = b""
        finally:
            with self._cond:
                self._active_slots.discard(slot)
                if version == PROTOCOL_VERSION_V3:
                    self._connected_slots.discard(slot)
                    cancelled = [req for req in self._queue if req.slot == slot]
                    if cancelled:
                        self._queue = deque(req for req in self._queue if req.slot != slot)
                        self._finish_requests(cancelled)
                    if self._item_cache is not None:
                        self._item_cache.discard(slot=slot)
                self._cond.notify_all()

    def _next_batch(self, shadow=None) -> list[_InferRequest]:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._queue or not self._engine_requested
                                    or self._stop_event.is_set() or self._fatal_error is not None
                                    or self._drain_requested is not None
                                    or (shadow is not None and shadow.has_completed_shadow()))
                if self._fatal_error is not None or self._stop_event.is_set() or not self._engine_requested:
                    return []
                drain_deadline = self._drain_requested
                if drain_deadline is None and (shadow is None or not shadow.has_completed_shadow()):
                    return self._take_batch()
            # The completion callback takes _cond. Keep it free while waiting or
            # promoting, and never wake the idle owner for an unfinished future.
            if shadow is not None:
                if drain_deadline is None:
                    shadow.harvest_shadow()
                else:
                    shadow.drain_shadow(timeout_s=max(0.0, drain_deadline - monotonic()))
                self._admitted_options = shadow.max_batch_options
            if drain_deadline is not None:
                with self._cond:
                    if self._fatal_error is None and self._item_cache is not None:
                        self._item_cache.discard()
                    self._drain_requested = None
                    self._cond.notify_all()

    def _take_batch(self) -> list[_InferRequest]:
        wait_s = self.config.batch_wait_ms / 1000.0
        max_decisions = 1 if self.config.deterministic else self.config.max_batch_decisions
        self._executing_batch = 1
        first = self._queue.popleft()
        batch = [first]
        delta_episodes = {(first.slot, first.episode_id)} if first.item_delta is not None else set()
        total_opts = max(first.n_opts, first.m_cards)
        deadline = first.enqueued_at + (wait_s if max_decisions > 1 else 0)
        while total_opts < self._admitted_options:
            expected_active = max(1, len(self._active_slots) * self.worker_concurrency)
            target = min(max_decisions, max(expected_active, len(batch) + len(self._queue)))
            now = perf_counter()
            if len(batch) >= target or (wait_s and now >= deadline) or self._fatal_error is not None:
                break
            if self._queue:
                available = self._admitted_options - total_opts
                index = 0
                if self.config.prefer_phase and wait_s:
                    for i, req in enumerate(self._queue):
                        if req.phase == first.phase and max(req.n_opts, req.m_cards) <= available:
                            index = i
                            break
                        if now - req.enqueued_at >= wait_s * 0.75:
                            break
                nxt = self._queue[index]
                if nxt.item_delta is not None:
                    key = (nxt.slot, nxt.episode_id)
                    if key in delta_episodes:
                        break
                    delta_episodes.add(key)
                cost = max(nxt.n_opts, nxt.m_cards)
                if cost > available:
                    break
                del self._queue[index]
                batch.append(nxt)
                total_opts += cost
            elif wait_s and not self._stop_event.is_set():
                self._cond.wait(timeout=deadline - now)
            else:
                break
        return batch

    def _retry_numerical_batch(self, engine, batch):
        """Retry individually to keep healthy requests moving after a numerical failure."""
        rows = []
        for req in batch:
            try:
                outputs, pack_s, fwd_s = engine.infer_batch([req])
                rows.append((outputs[0], pack_s, fwd_s))
            except _NumericalError as exc:
                rows.append(exc)
        return rows

    @staticmethod
    def _projection_engine(engine):
        if isinstance(engine, AuditedRolloutEngine):
            return engine.fast
        return engine if isinstance(engine, BatchedTorchEngine) else None

    def _execute_delta_batch(self, engine, batch, replies):
        cache = self._item_cache
        with self._cond:
            if self._fatal_error is not None:
                return
            keys = {(self._round_id, req.slot, req.episode_id) for req in batch
                    if req.item_delta is not None and req.slot in self._connected_slots}
            cache.pin(keys, self._projection_engine(engine))
        try:
            ready = []
            for req in batch:
                if req.item_delta is None:
                    ready.append(req)
                    continue
                key = (self._round_id, req.slot, req.episode_id)
                with self._cond:
                    if self._fatal_error is not None:
                        return
                    if key not in keys or req.slot not in self._connected_slots:
                        continue
                    reply = cache.prepare(key, req)
                    if reply is not None:
                        if reply[0] == _MSG_RESYNC:
                            self._ipc_v3_bytes += len(reply)
                        else:
                            self._errors += 1
                            self._numerical_errors += 1
                if reply is None:
                    ready.append(req)
                else:
                    replies.append((req, reply))
            if ready:
                self._execute_batch(engine, ready, replies)
        finally:
            cache.unpin(keys)

    def _gpu_loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._engine_requested or self._stop_event.is_set()
                                    or self._fatal_error is not None)
                if self._stop_event.is_set() or self._fatal_error is not None:
                    return
            engine = shadow = None
            initialized = False
            shadow_timed_out = False
            try:
                factory = self._engine_factory
                audited = (self.config.audit_episode_id is not None or
                           (self.config.backend == "cuda" and self.config.dtype != "float64"))
                if factory is None and audited:
                    engine = AuditedRolloutEngine(self.model, self.config, _async_shadow=True,
                                                  _on_shadow_done=partial(_notify_shadow_done, self._cond))
                    engine._round_id, engine._checkpoint_sha = self._round_id, self.checkpoint_sha
                else:
                    engine = (factory or BatchedTorchEngine)(self.model, self.config)
                if isinstance(engine, AuditedRolloutEngine):
                    shadow = engine
                with self._cond:
                    if self.config.item_delta:
                        projection = self._projection_engine(engine)
                        self._item_cache = _FixedSlabItemCache(projection, self.config)
                        if projection is not None:
                            projection.item_cache = self._item_cache
                    self._admitted_options = getattr(engine, "max_batch_options", self.config.max_batch_options)
                    self._precision_metrics = getattr(engine, "metrics", {})
                    self._engine_active = True
                    self._cond.notify_all()
                initialized = True
                self._ready_event.set()
                while batch := self._next_batch(shadow):
                    try:
                        self._run_batch(engine, batch)
                    finally:
                        with self._cond:
                            self._executing_batch = 0
                            self._cond.notify_all()
                        del batch
            except BaseException as exc:
                shadow_timed_out = isinstance(exc, _ShadowDrainTimeout)
                if not initialized:
                    self._init_error = f"failed to initialize rollout inference engine: {type(exc).__name__}: {exc}"
                self._fail_engine(exc, self._init_error)
            finally:
                try:
                    if shadow is not None and not shadow_timed_out:
                        self._drain_engine_shadow(shadow)
                    with self._cond:
                        if self._item_cache is not None:
                            self._item_cache.release()
                            self._item_metrics = self._item_cache.telemetry()
                            self._item_cache = None
                except BaseException as exc:
                    self._fail_engine(exc)
                finally:
                    if engine is not None:
                        try:
                            engine.close()
                        except BaseException as exc:
                            self._fail_engine(exc)
                        self._precision_metrics = dict(getattr(engine, "metrics", {}))
                    engine = shadow = None
                    with self._cond:
                        self._engine_active = False
                        self._cond.notify_all()
                    self._ready_event.set()

    def _fail_engine(self, exc, detail=None):
        tier = ("precision_fatal" if isinstance(exc, _PrecisionDivergence) else
                "contract_fatal" if isinstance(exc, _RolloutContractError) else "engine_fatal")
        self._fail(detail or f"fatal rollout engine error: {type(exc).__name__}: {exc}", tier)

    def _run_batch(self, engine, batch):
        replies = []
        self._forward_concurrency += 1
        self._peak_forward_concurrency = max(self._peak_forward_concurrency, self._forward_concurrency)
        try:
            if self._item_cache is None:
                self._execute_batch(engine, batch, replies)
            else:
                self._execute_delta_batch(engine, batch, replies)
        finally:
            self._forward_concurrency -= 1
            with self._cond:
                # A final reply may wake a caller that immediately closes the
                # server. Unpin the cache and retire its request before sending.
                self._finish_requests(batch)
                self._cond.notify_all()
        for req, result in replies:
            if isinstance(result, bytes):
                self._send_reply(req.slot, result)
            else:
                residuals, value = result
                self._send_result(req, value, residuals)

    def _drain_engine_shadow(self, shadow):
        deadline = self._drain_requested
        if deadline is None:
            deadline = monotonic() + _SHADOW_DRAIN_TIMEOUT_S
        while True:
            pending = shadow.metrics["shadow_pending"]
            try:
                shadow.drain_shadow(timeout_s=max(0.0, deadline - monotonic()))
                return
            except _ShadowDrainTimeout as exc:
                self._fail_engine(exc)
                return
            except BaseException as exc:
                # Each failed completion has been harvested. Latch the first
                # failure and finish the remaining shadows within this deadline.
                self._fail_engine(exc)
                if shadow.metrics["shadow_pending"] >= pending:
                    return

    def _execute_batch(self, engine, batch, replies):
        if max(batch[0].n_opts, batch[0].m_cards) > self._admitted_options:
            raise _RolloutContractError("rollout decision exceeds the admitted option budget")
        dispatched_at = perf_counter()
        queue_wait = sum(max(0.0, dispatched_at - req.enqueued_at) for req in batch)
        try:
            outputs, pack_s, fwd_s = engine.infer_batch(batch)
            rows = None
        except _NumericalError as exc:
            rows = self._retry_numerical_batch(engine, batch) if len(batch) > 1 else [exc]
            if not any(isinstance(row, _NumericalError) for row in rows):
                # The unsafe output only occurs in the fused batch.
                rows = [exc] * len(batch)
        self._admitted_options = getattr(engine, "max_batch_options", self.config.max_batch_options)

        with self._cond:
            if self._fatal_error is not None:
                return
        if rows is None:
            self._record_batch_metrics(batch, pack_s, fwd_s, queue_wait)
            replies.extend(zip(batch, outputs, strict=True))
        else:
            for req, row in zip(batch, rows, strict=True):
                if isinstance(row, _NumericalError):
                    with self._cond:
                        self._errors += 1
                        self._numerical_errors += 1
                    replies.append((req, _encode_error(req.req_id, _NUMERICAL_PREFIX + str(row))))
                else:
                    (residuals, value), pack_s, fwd_s = row
                    self._record_batch_metrics([req], pack_s, fwd_s, dispatched_at - req.enqueued_at)
                    replies.append((req, (residuals, value)))

    def _send_result(self, req, value, residuals):
        if req.item_delta is not None:
            with self._cond:
                if req.slot not in self._connected_slots:
                    return
                self._ipc_v2_equivalent_bytes += req.v2_wire_bytes
        self._send_reply(req.slot, _encode_result(req.req_id, value, residuals))

    def _record_batch_metrics(
        self,
        batch: list[_InferRequest],
        pack_s: float,
        fwd_s: float,
        queue_wait_s: float,
    ) -> None:
        n_dec = len(batch)
        n_opts = sum(r.n_opts for r in batch)
        self._total_batches += 1
        self._total_requests += n_dec
        self._total_options += n_opts
        if n_dec > 1:
            self._multi_decision_batches += 1
        if len({r.slot for r in batch}) > 1:
            self._multi_worker_batches += 1
        if len({r.episode_id for r in batch}) > 1:
            self._multi_episode_batches += 1
        if len({r.phase for r in batch}) > 1:
            self._mixed_phase_batches += 1
        else:
            self._same_phase_batches += 1
        if n_dec > self._max_batch_decisions:
            self._max_batch_decisions = n_dec
        if n_opts > self._max_batch_options:
            self._max_batch_options = n_opts
        for r in batch:
            self._requests_by_phase[v3.KINDS[r.phase]] += 1
        self._server_pack_seconds += pack_s
        self._server_forward_seconds += fwd_s
        self._server_queue_wait_seconds += queue_wait_s

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            interrupted = bool(self._queue or self._in_flight_requests)
            self._stop_event.set()
            self._engine_requested = False
            self._cond.notify_all()

        # Drop the parent's copies of the worker ends. After the executor exits,
        # a late reply must get EOF even if its original caller timed out.
        for conn in self._worker_conns:
            with suppress(OSError):
                conn.close()
        if interrupted:
            self._fail("rollout inference server shutting down", None)

        # Join the threads before closing the handles they can poll or write.
        for thread in self._reader_threads:
            thread.join()
        if self._gpu_thread is not None:
            self._gpu_thread.join()
        with self._cond:
            self._finish_requests(self._queue)
            self._queue.clear()
        self.model = None
        for conn in self._parent_conns:
            with suppress(OSError):
                conn.close()
        self._finished_at = perf_counter()
        if self._fatal_tier in ("precision_fatal", "engine_fatal") and not self._fatal_reported:
            self._check_running()

    def telemetry(self) -> dict[str, Any]:
        wall = (self._finished_at or perf_counter()) - self._started_at if self._started_at else 0.0
        batches = self._total_batches
        precision = _precision_metrics(self.config.dtype)
        precision.update(self._precision_metrics)
        precision["shadow_pending"] = precision["shadow_submitted"] - precision["shadow_requests"]
        if not self._precision_metrics:
            precision.update(fast_requests=self._total_requests, fp32_requests=self._total_requests)
        events = dict(precision["audit_tier_events"])
        events["numerical_rejected"] = self._numerical_errors
        if self._fatal_tier is not None:
            events[self._fatal_tier] = max(1, events.get(self._fatal_tier, 0))
        precision["audit_tier_events"] = events
        item_metrics = {}
        if self.config.item_delta:
            with self._cond:
                item_metrics.update(self._item_metrics if self._item_cache is None else self._item_cache.telemetry())
                item_metrics.update(ipc_v3_bytes=self._ipc_v3_bytes, ipc_v2_equivalent_bytes=self._ipc_v2_equivalent_bytes,
                                    ipc_v3_bytes_saved=self._ipc_v2_equivalent_bytes - self._ipc_v3_bytes)
        return {
            **self.config.info(),
            **precision,
            **item_metrics,
            "max_workers": self.max_workers,
            "worker_concurrency": self.worker_concurrency,
            "round_id": self._round_id,
            "peak_in_flight": self._peak_in_flight,
            "peak_gpu_forward_concurrency": self._peak_forward_concurrency,
            "engine_released": (not self._engine_requested and not self._engine_active),
            "round_drained": (self._requests_drained() and not precision["shadow_pending"]
                              and self._fatal_error is None),
            "connected_workers": len(self._connected_slots),
            "total_requests": self._total_requests,
            "total_batches": batches,
            "total_options": self._total_options,
            "multi_decision_batches": self._multi_decision_batches,
            "multi_worker_batches": self._multi_worker_batches,
            "multi_episode_batches": self._multi_episode_batches,
            "mixed_phase_batches": self._mixed_phase_batches,
            "same_phase_batches": self._same_phase_batches,
            "admitted_batch_options": self._admitted_options,
            "max_batch_decisions": self._max_batch_decisions,
            "mean_batch_decisions": (self._total_requests / batches) if batches else 0.0,
            "max_batch_options": self._max_batch_options,
            "mean_batch_options": (self._total_options / batches) if batches else 0.0,
            "requests_by_phase": dict(sorted(self._requests_by_phase.items())),
            "server_pack_seconds": self._server_pack_seconds,
            "server_forward_seconds": self._server_forward_seconds,
            "server_queue_wait_seconds": self._server_queue_wait_seconds,
            "server_wall_seconds": wall,
            "errors": self._errors,
            "numerical_errors": self._numerical_errors,
            "fatal_error": self._fatal_error if self._fatal_tier is not None else None,
            "fatal_tier": self._fatal_tier,
            "clean_shutdown": self._closed and not precision["shadow_pending"]
            and not (self._fatal_error and self._fatal_tier is None) and (
                self._gpu_thread is None or not self._gpu_thread.is_alive()
            ) and all(not t.is_alive() for t in self._reader_threads),
        }
