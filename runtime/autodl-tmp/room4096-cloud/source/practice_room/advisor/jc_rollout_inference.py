"""Single-owner batched Torch rollout inference spanning CPU worker processes.

Enabled explicitly via environment variable ``ROOM256_GPU_ROLLOUT``:
- unset / ``0`` / ``false`` / ``off``: disabled (standard per-worker CPU NumPy).
- ``1`` / ``true`` / ``on`` / ``cuda`` / ``cuda:N``: Linux/CUDA single-GPU-owner
  batched float64 inference. Never silently falls back to CPU.
- ``cpu-ref`` / ``cpu_ref`` / ``torch-cpu``: explicit Torch CPU float64
  reference mode running the exact same IPC and dynamic batching pipeline for
  offline parity, concurrency, and process-level verification.

Workers pack legal option arrays on CPU, preserve their own per-episode policy
RNG and legality checks, and send packed numeric buffers over dedicated duplex
pipes to one frozen-weight inference owner in the parent process.
"""

from __future__ import annotations

import atexit
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import hashlib
import importlib
import math
import multiprocessing
import os
from pathlib import Path
import re
import struct
import sys
import threading
from time import perf_counter
from typing import Any

import numpy as np

from . import jc_joint_v3_model as v3
from . import jc_ppo_deep as deep


ENV_MODE = "ROOM256_GPU_ROLLOUT"
ENV_DEVICE = "ROOM256_GPU_ROLLOUT_DEVICE"
ENV_MAX_BATCH = "ROOM256_GPU_ROLLOUT_MAX_BATCH"
ENV_MAX_OPTIONS = "ROOM256_GPU_ROLLOUT_MAX_OPTIONS"
ENV_WAIT_MS = "ROOM256_GPU_ROLLOUT_WAIT_MS"
ENV_TIMEOUT_S = "ROOM256_GPU_ROLLOUT_TIMEOUT_S"

PROTOCOL_VERSION = 1

_MSG_HELLO = 1
_MSG_ACK = 2
_MSG_INFER = 3
_MSG_STATE = 4
_MSG_RESULT = 5
_MSG_ERROR = 6

_STATE_IDLE = 0
_STATE_ACTIVE = 1
_STATE_BYE = 2

_HELLO_STRUCT = struct.Struct("<BBII")
_ACK_STRUCT = struct.Struct("<BB")
_STATE_STRUCT = struct.Struct("<BBB")
_INFER_STRUCT = struct.Struct("<BBIIIIIIIIII")
_RESULT_STRUCT = struct.Struct("<BIdI")
_ERROR_STRUCT = struct.Struct("<BII")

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
    dtype: str  # "float64"
    torch_version: str | None
    max_batch_decisions: int
    max_batch_options: int
    batch_wait_ms: float
    request_timeout_s: float
    cpu_fallback: bool = False
    audit_episode_id: int | None = None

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
            "request_timeout_s": self.request_timeout_s,
            "source_sha256": source_sha,
        }
        if self.audit_episode_id is not None:
            data.update(audit_episode_id=self.audit_episode_id, audit_dtype="float64")
        if self.torch_version is not None:
            data["torch_version"] = self.torch_version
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


def _parse_int_env(environ, name: str, default: int, low: int, high: int) -> int:
    raw = environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip()
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer in {low}..{high}, got {raw!r}") from exc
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


def resolve_config(environ=None, *, update_device: str | None = None) -> RolloutConfig:
    """Resolve and strictly validate ROOM256_GPU_ROLLOUT configuration.

    Never falls back to CPU if CUDA rollout was requested.
    """
    env = os.environ if environ is None else environ
    raw_mode = env.get(ENV_MODE)
    normalized = "" if raw_mode is None else str(raw_mode).strip().lower()

    max_batch = _parse_int_env(env, ENV_MAX_BATCH, 32, 1, 256)
    max_options = _parse_int_env(env, ENV_MAX_OPTIONS, 4096, 32, 65536)
    wait_ms = _parse_float_env(env, ENV_WAIT_MS, 1.0, 0.0, 500.0)
    timeout_s = _parse_float_env(env, ENV_TIMEOUT_S, 60.0, 0.1, 3600.0)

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
        _probe_torch_device(torch, native, torch.float64, "torch-cpu")
        return RolloutConfig(
            enabled=True,
            mode="cpu-ref",
            requested=str(raw_mode),
            backend="torch-cpu",
            device="cpu",
            index=0,
            name="Torch CPU (reference)",
            dtype="float64",
            torch_version=str(torch.__version__),
            max_batch_decisions=max_batch,
            max_batch_options=max_options,
            batch_wait_ms=wait_ms,
            request_timeout_s=timeout_s,
            cpu_fallback=False,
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
        _probe_torch_device(torch, native, torch.float64, f"cuda:{index}")
        gpu_name = torch.cuda.get_device_name(index)
        return RolloutConfig(
            enabled=True,
            mode="cuda",
            requested=str(raw_mode),
            backend="cuda",
            device=f"cuda:{index}",
            index=index,
            name=str(gpu_name),
            dtype="float64",
            torch_version=str(torch.__version__),
            max_batch_decisions=max_batch,
            max_batch_options=max_options,
            batch_wait_ms=wait_ms,
            request_timeout_s=timeout_s,
            cpu_fallback=False,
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
    if client is not None:
        client.set_active(True)
    try:
        yield
    finally:
        if client is not None:
            client.set_active(False)
        _ACTIVE_EPISODE_ID.reset(ep_token)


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


def _as_c_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype="<f8")


def _encode_infer_request(
    req_id: int,
    episode_id: int,
    phase: int,
    pack: tuple,
    card_indices: np.ndarray | None,
) -> bytes:
    features = _as_c_f64(pack[0])
    cards = _as_c_f64(pack[1])
    peer_weights = _as_c_f64(pack[2])
    pool_weights = _as_c_f64(pack[3])
    occupancy = _as_c_f64(pack[4])
    n_opts = int(features.shape[0])
    m_cards = int(cards.shape[0])

    has_card_indices = 1 if card_indices is not None else 0
    ci_arr = np.ascontiguousarray(card_indices, dtype="<i4") if has_card_indices else None

    has_side = 0
    side_arr = None
    if len(pack) >= 6 and phase in _CONTEXT_BRANCH:
        has_side = 1
        side_arr = _as_c_f64(pack[5])

    has_visible = 0
    k_items = 0
    vis_g = None
    vis_items = None
    if len(pack) == 9:
        has_visible = 1
        vis_g = _as_c_f64(pack[6]).reshape(1, deep._GLOBAL_DIM)
        vis_items = _as_c_f64(pack[7]).reshape(-1, deep._ITEM_DIM)
        k_items = int(vis_items.shape[0])

    header = _INFER_STRUCT.pack(
        _MSG_INFER,
        PROTOCOL_VERSION,
        phase,
        req_id & 0xFFFFFFFF,
        episode_id & 0xFFFFFFFF,
        n_opts,
        m_cards,
        has_card_indices,
        has_side,
        has_visible,
        k_items,
        0,
    )
    parts = [header]
    for array in (features, cards, peer_weights, pool_weights, occupancy, ci_arr, side_arr):
        if array is not None:
            # The byte cast preserves the existing checks on empty array shapes.
            parts.append(array if array.size else memoryview(array).cast("B"))
    if has_visible:
        parts.append(vis_g)
        if k_items:
            parts.append(vis_items)
    return b"".join(parts)


def _decode_infer_request(raw: bytes, slot: int) -> _InferRequest:
    mv = memoryview(raw)
    if len(mv) < _INFER_STRUCT.size:
        raise ValueError("truncated inference request header")
    (
        msg_type,
        version,
        phase,
        req_id,
        episode_id,
        n_opts,
        m_cards,
        has_card_indices,
        has_side,
        has_visible,
        k_items,
        _reserved,
    ) = _INFER_STRUCT.unpack_from(mv, 0)
    if msg_type != _MSG_INFER or version != PROTOCOL_VERSION:
        raise ValueError("invalid inference request header or protocol version")
    if not (0 <= phase < len(v3.KINDS)) or n_opts < 1 or m_cards < 1:
        raise ValueError("invalid phase, option count, or card count in inference request")

    offset = _INFER_STRUCT.size

    def take(shape, dtype):
        nonlocal offset
        count = math.prod(shape)
        nbytes = count * np.dtype(dtype).itemsize
        end = offset + nbytes
        if end > len(mv):
            raise ValueError("truncated inference request payload")
        arr = np.frombuffer(mv[offset:end], dtype=dtype).reshape(shape)
        offset = end
        return arr

    features = take((n_opts, v3.FEATURE_DIM), "<f8")
    cards = take((m_cards, v3.MAX_CARDS, v3.CARD_DIM), "<f8")
    peer_weights = take((m_cards, v3.MAX_CARDS, v3.MAX_CARDS), "<f8")
    pool_weights = take((m_cards, v3.POOL_COUNT, v3.MAX_CARDS), "<f8")
    occupancy = take((m_cards, v3.POOL_COUNT), "<f8")
    card_indices = take((n_opts,), "<i4") if has_card_indices else None
    side = take((n_opts, deep.CONTEXT_DIM), "<f8") if has_side else None
    visible_global = None
    visible_items = None
    if has_visible:
        visible_global = take((1, deep._GLOBAL_DIM), "<f8")
        visible_items = (
            take((k_items, deep._ITEM_DIM), "<f8")
            if k_items
            else np.empty((0, deep._ITEM_DIM), dtype="<f8")
        )
    if offset != len(mv):
        raise ValueError("trailing bytes in inference request payload")
    if not has_card_indices and m_cards != n_opts:
        raise ValueError("m_cards must equal n_opts when card_indices are omitted")
    if card_indices is not None and (int(card_indices.min()) < 0 or int(card_indices.max()) >= m_cards):
        raise ValueError("card_indices out of bounds in inference request")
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
    )


def _encode_result(req_id: int, value: float, residuals: np.ndarray) -> bytes:
    res = _as_c_f64(residuals)
    header = _RESULT_STRUCT.pack(_MSG_RESULT, req_id & 0xFFFFFFFF, float(value), res.size)
    return b"".join((header, res))


def _encode_error(req_id: int, message: str) -> bytes:
    payload = message.encode("utf-8", errors="replace")
    return _ERROR_STRUCT.pack(_MSG_ERROR, req_id & 0xFFFFFFFF, len(payload)) + payload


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
        self.architecture = getattr(model, "architecture", "ppo256")
        self.is_deep = isinstance(model, deep.DeepModel)
        self.hidden_size = int(model.hidden_size)
        self.depth = int(getattr(model, "depth", 1))
        self.has_context = self.architecture in deep.CONTEXT_ARCHITECTURES
        self.has_visible = self.architecture in deep.VISIBLE_ARCHITECTURES
        self.split_policy = "critic_global_w" in model.params
        self.shared_phases = frozenset(deep._shared_phases(model.params)) if self.is_deep else frozenset()
        self.has_ctx_self = "ctx_self" in model.params
        self.has_critic_residual = "critic_residual_w" in model.params

        with self.torch.inference_mode():
            self.params = {
                name: self.torch.tensor(
                    np.ascontiguousarray(weight, dtype=np.float64),
                    dtype=self.dtype,
                    device=self.device,
                    requires_grad=False,
                )
                for name, weight in model.params.items()
            }
            trunk_w = self.params["trunk_w"]
            self.candidate_w = trunk_w[: v3.FEATURE_DIM].contiguous()
            self.card_w = trunk_w[v3.FEATURE_DIM :].contiguous()
            self.candidate_up = self.params.get("candidate_up")
            self.obs_dim = int(self.params["obs_global_w"].shape[1]) if self.has_visible else 0
            self.critic_dim = int(self.params["critic_global_w"].shape[1]) if self.split_policy else 0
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
        arr = np.ascontiguousarray(array, dtype=self.config.dtype)
        if not arr.flags.writeable:
            arr = arr.copy()
        return self.torch.from_numpy(arr).to(self.device, non_blocking=True)

    def _to_i64(self, array: np.ndarray):
        arr = np.ascontiguousarray(array, dtype=np.int64)
        if not arr.flags.writeable:
            arr = arr.copy()
        return self.torch.from_numpy(arr).to(self.device, non_blocking=True)

    def infer_batch(self, requests: list[_InferRequest]) -> tuple[list[tuple[np.ndarray, float]], float, float]:
        """Run one fused Torch forward pass across mixed-career, variable-candidate requests.

        Returns ``(outputs, pack_seconds, forward_seconds)`` where ``outputs``
        is a list of ``(residuals_float64_1d, value_float)`` aligned to ``requests``.
        """
        pack_started = perf_counter()
        torch = self.torch
        params = self.params
        batch_size = len(requests)
        sizes_np = np.array([r.n_opts for r in requests], dtype=np.int64)
        total_opts = int(sizes_np.sum())
        phases_np = np.array([r.phase for r in requests], dtype=np.int64)

        if batch_size == 1:
            r0 = requests[0]
            features_np = r0.features
            cards_np = r0.cards
            peer_np = r0.peer_weights
            pool_np = r0.pool_weights
            occ_np = r0.occupancy
            joined_ci_np = r0.card_indices.astype(np.int64, copy=False) if r0.card_indices is not None else None
        else:
            features_np = np.concatenate([r.features for r in requests], axis=0)
            cards_np = np.concatenate([r.cards for r in requests], axis=0)
            peer_np = np.concatenate([r.peer_weights for r in requests], axis=0)
            pool_np = np.concatenate([r.pool_weights for r in requests], axis=0)
            occ_np = np.concatenate([r.occupancy for r in requests], axis=0)
            if any(r.card_indices is not None for r in requests):
                parts = []
                offset = 0
                for r in requests:
                    if r.card_indices is None:
                        parts.append(np.arange(r.m_cards, dtype=np.int64) + offset)
                    else:
                        parts.append(r.card_indices.astype(np.int64, copy=False) + offset)
                    offset += r.m_cards
                joined_ci_np = np.concatenate(parts)
            else:
                joined_ci_np = None

        if (
            not np.isfinite(features_np).all()
            or not np.isfinite(cards_np).all()
            or not np.isfinite(peer_np).all()
            or not np.isfinite(pool_np).all()
            or not np.isfinite(occ_np).all()
        ):
            raise ValueError("nonfinite packed inputs in rollout inference request")

        opt_decision_idx_np = np.repeat(np.arange(batch_size, dtype=np.int64), sizes_np)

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
            opt_to_state_np = np.concatenate(opt_to_state_parts)
            state_decision_idx_np = np.concatenate(state_dec_parts)
            state_inv_count_np = np.concatenate(state_inv_parts)
            shared_opt_idx_np = np.concatenate(shared_opt_idx_parts)
            shared_opt_to_state_np = np.concatenate(shared_opt_to_state_parts)
            nonshared_opt_idx_np = np.concatenate(nonshared_opt_idx_parts)
            nonshared_state_idx_np = np.concatenate(nonshared_state_idx_parts)

        # Visible state inputs
        if self.has_visible:
            if any(r.visible_global is None or r.visible_items is None for r in requests):
                raise ValueError(f"{self.architecture} requires visible_state inputs")
            vis_g_np = (
                requests[0].visible_global
                if batch_size == 1
                else np.concatenate([r.visible_global for r in requests], axis=0)
            )
            if not np.isfinite(vis_g_np).all():
                raise ValueError("nonfinite visible_state globals in rollout inference request")
            item_counts_np = np.array([len(r.visible_items) for r in requests], dtype=np.int64)
            total_items = int(item_counts_np.sum())
            if total_items:
                nonempty_items = [r.visible_items for r in requests if len(r.visible_items)]
                vis_items_np = nonempty_items[0] if len(nonempty_items) == 1 else np.concatenate(nonempty_items, axis=0)
                if not np.isfinite(vis_items_np).all():
                    raise ValueError("nonfinite visible_state items in rollout inference request")
                item_dec_idx_np = np.repeat(np.arange(batch_size, dtype=np.int64), item_counts_np)
                inv_sqrt_items_np = np.where(
                    item_counts_np > 0, 1.0 / np.sqrt(np.maximum(1, item_counts_np)), 0.0
                )
            else:
                vis_items_np = None
            non_deck_mask = phases_np[state_decision_idx_np] != _DECK_PHASE
            all_non_deck = bool(non_deck_mask.all())
            any_non_deck = bool(non_deck_mask.any())
            if any_non_deck and not all_non_deck:
                vis_state_idx_np = np.flatnonzero(non_deck_mask).astype(np.int64, copy=False)
                vis_state_dec_idx_np = state_decision_idx_np[vis_state_idx_np]

        # Context adapter inputs per branch (0: event, 1: shop_mid/shop_final)
        ctx_batches = []
        if self.has_context:
            for branch in (0, 1):
                b_opt_idx = []
                b_sides = []
                b_local_dec = []
                b_sizes = []
                opt_cursor = 0
                local_d = 0
                for r in requests:
                    if _CONTEXT_BRANCH.get(r.phase) == branch:
                        if r.side is None:
                            raise ValueError("context phase requires decision_features side input")
                        if not np.isfinite(r.side).all():
                            raise ValueError("nonfinite decision_features in rollout inference request")
                        b_opt_idx.append(np.arange(opt_cursor, opt_cursor + r.n_opts, dtype=np.int64))
                        b_sides.append(r.side)
                        b_local_dec.append(np.full(r.n_opts, local_d, dtype=np.int64))
                        b_sizes.append(r.n_opts)
                        local_d += 1
                    opt_cursor += r.n_opts
                if b_sizes:
                    ctx_batches.append((
                        branch,
                        local_d,
                        np.concatenate(b_opt_idx),
                        b_sides[0] if len(b_sides) == 1 else np.concatenate(b_sides, axis=0),
                        np.concatenate(b_local_dec),
                        np.array(b_sizes, dtype=np.float64),
                    ))

        same_phase = bool(np.all(phases_np == phases_np[0]))
        if not same_phase:
            opt_phase_idx_np = np.repeat(phases_np, sizes_np)

        pack_seconds = perf_counter() - pack_started
        forward_started = perf_counter()

        with torch.inference_mode():
            fields = (features_np, cards_np, peer_np, pool_np, occ_np)
            if self.config.backend == "cuda":
                # Submit the five dense FP64 fields in one host-to-device copy.
                # Views below share that allocation until inference has finished.
                payload = np.concatenate([field.ravel() for field in fields])
                pieces = self._to_f(payload).split([field.size for field in fields])
                features, cards, peer_weights, pool_weights, occupancy = (
                    piece.view(field.shape) for piece, field in zip(pieces, fields, strict=True)
                )
            else:
                features, cards, peer_weights, pool_weights, occupancy = map(self._to_f, fields)
            card_indices_t = self._to_i64(joined_ci_np) if joined_ci_np is not None else None
            opt_decision_idx_t = self._to_i64(opt_decision_idx_np)
            sizes_t = self._to_f(sizes_np.astype(np.float64, copy=False))

            # 1. Card token encoder + interaction + pooling
            encoded = torch.tanh(cards @ params["token_w"] + params["token_b"])
            peers = peer_weights @ encoded
            interaction = torch.tanh(
                encoded @ params["self_w"] + peers @ params["peer_w"] + params["interaction_b"]
            )
            pooled = (pool_weights @ (encoded + interaction)).reshape(len(cards), -1)

            # 2. First candidate/card projection
            if card_indices_t is not None:
                card_rows = torch.cat((pooled, occupancy), dim=1)
                card_proj = card_rows @ self.card_w
                projection = features @ self.candidate_w + card_proj.index_select(0, card_indices_t)
            else:
                projection = torch.cat((features, pooled, occupancy), dim=1) @ params["trunk_w"]

            # 3. Shared-state pooling (if active for any phase in batch)
            if not any_shared:
                trunk_projection = projection
            elif all_shared:
                trunk_projection = torch.zeros(
                    (batch_size, projection.shape[1]), device=self.device, dtype=self.dtype
                )
                trunk_projection.index_add_(0, opt_decision_idx_t, projection)
                trunk_projection = trunk_projection / sizes_t[:, None]
            else:
                trunk_projection = torch.zeros(
                    (total_states, projection.shape[1]), device=self.device, dtype=self.dtype
                )
                trunk_projection.index_add_(0, self._to_i64(opt_to_state_np), projection)
                trunk_projection = trunk_projection * self._to_f(state_inv_count_np)[:, None]

            if self.candidate_up is not None:
                trunk_projection = trunk_projection @ self.candidate_up

            first_hidden = torch.tanh(trunk_projection + params["trunk_b"])
            hidden = first_hidden
            for index in range(1, self.depth):
                projected = hidden @ params[f"residual_{index}_w"]
                right = params.get(f"residual_{index}_right")
                if right is not None:
                    projected = projected @ right
                hidden = hidden + torch.tanh(projected + params[f"residual_{index}_b"])

            # 4. Visible-state & split-critic context
            critic_ctx = None
            if self.has_visible:
                vis_g = self._to_f(vis_g_np)
                context = vis_g @ self.vis_global_w
                if total_items:
                    vis_items = self._to_f(vis_items_np)
                    enc_items = torch.tanh(vis_items @ self.vis_item_w)
                    if batch_size == 1:
                        context = context + enc_items.sum(dim=0, keepdim=True) * float(inv_sqrt_items_np[0])
                    else:
                        pooled_items = torch.zeros(
                            (batch_size, enc_items.shape[1]), device=self.device, dtype=self.dtype
                        )
                        pooled_items.index_add_(0, self._to_i64(item_dec_idx_np), enc_items)
                        context = context + pooled_items * self._to_f(inv_sqrt_items_np)[:, None]
                if self.split_policy:
                    obs_ctx, critic_ctx = torch.split(context, (self.obs_dim, self.critic_dim), dim=1)
                else:
                    obs_ctx = context

                if any_non_deck:
                    if all_non_deck:
                        state_dec_t = self._to_i64(state_decision_idx_np)
                        branch = torch.tanh(
                            hidden @ params["obs_query"] + obs_ctx.index_select(0, state_dec_t)
                        )
                        hidden = hidden + branch @ params["obs_up"]
                    else:
                        vis_state_idx_t = self._to_i64(vis_state_idx_np)
                        vis_state_dec_t = self._to_i64(vis_state_dec_idx_np)
                        vis_rows = hidden.index_select(0, vis_state_idx_t)
                        branch = torch.tanh(
                            vis_rows @ params["obs_query"] + obs_ctx.index_select(0, vis_state_dec_t)
                        )
                        hidden = hidden.clone()
                        hidden.index_add_(0, vis_state_idx_t, branch @ params["obs_up"])

            # 5. Independent split critic (fused across all decisions and phases)
            values_t = None
            if self.split_policy:
                card_means = cards.mean(dim=1)
                if card_indices_t is not None:
                    card_means = card_means.index_select(0, card_indices_t)
                card_state = torch.zeros((batch_size, v3.CARD_DIM), device=self.device, dtype=self.dtype)
                card_state.index_add_(0, opt_decision_idx_t, card_means)
                card_state = card_state / sizes_t[:, None]
                phase_bias = params["critic_phase_b"].index_select(0, self._to_i64(phases_np))
                critic_in = card_state @ params["critic_card_w"] + phase_bias
                if critic_ctx is not None:
                    critic_in = critic_in + critic_ctx
                critic_h = torch.tanh(critic_in)
                if self.has_critic_residual:
                    critic_h = critic_h + torch.tanh(
                        critic_h @ params["critic_residual_w"] + params["critic_residual_b"]
                    )
                values_t = critic_h @ params["value_w"] + params["value_bias"][0]

            # 6. Expand shared state back to per-option hidden
            if not any_shared:
                opt_hidden = hidden
            elif all_shared:
                correction = hidden - first_hidden
                action_proj = projection if self.candidate_up is None else projection @ self.candidate_up
                opt_hidden = torch.tanh(
                    action_proj + params["trunk_b"] + correction.index_select(0, opt_decision_idx_t)
                )
            else:
                opt_hidden = torch.empty((total_opts, self.hidden_size), device=self.device, dtype=self.dtype)
                nonshared_opt_t = self._to_i64(nonshared_opt_idx_np)
                nonshared_state_t = self._to_i64(nonshared_state_idx_np)
                opt_hidden.index_copy_(0, nonshared_opt_t, hidden.index_select(0, nonshared_state_t))
                shared_opt_t = self._to_i64(shared_opt_idx_np)
                shared_state_t = self._to_i64(shared_opt_to_state_np)
                correction = (hidden - first_hidden).index_select(0, shared_state_t)
                action_proj = projection.index_select(0, shared_opt_t)
                if self.candidate_up is not None:
                    action_proj = action_proj @ self.candidate_up
                opt_hidden.index_copy_(0, shared_opt_t, torch.tanh(action_proj + params["trunk_b"] + correction))

            # 7. Decision context adapter (event / shop_mid / shop_final)
            if ctx_batches:
                cloned = False
                for branch, b_count, b_opt_np, b_side_np, b_local_np, b_sizes_np in ctx_batches:
                    full_batch = len(b_opt_np) == total_opts
                    h_b = opt_hidden if full_batch else opt_hidden.index_select(0, self._to_i64(b_opt_np))
                    side_b = self._to_f(b_side_np)
                    b_local_t = self._to_i64(b_local_np)
                    b_sizes_t = self._to_f(b_sizes_np)
                    if self.has_ctx_self:
                        a = torch.tanh(
                            h_b @ params["ctx_down"][branch]
                            + side_b @ params["ctx_side"][branch]
                            + params["ctx_b1"][branch]
                        )
                        mean_a = torch.zeros((b_count, a.shape[1]), device=self.device, dtype=self.dtype)
                        mean_a.index_add_(0, b_local_t, a)
                        mean_a = mean_a / b_sizes_t[:, None]
                        peers_b = (mean_a @ params["ctx_peer"][branch]).index_select(0, b_local_t)
                        f = torch.tanh(
                            a @ params["ctx_self"][branch] + peers_b + params["ctx_b2"][branch]
                        )
                        delta_b = f @ params["ctx_up"][branch]
                    else:
                        a = torch.tanh(h_b @ params["ctx_down"] + side_b @ params["ctx_side"])
                        mean_a = torch.zeros((b_count, a.shape[1]), device=self.device, dtype=self.dtype)
                        mean_a.index_add_(0, b_local_t, a)
                        mean_a = mean_a / b_sizes_t[:, None]
                        peers_b = (mean_a @ params["ctx_peer"]).index_select(0, b_local_t)
                        f = torch.tanh(a + peers_b)
                        delta_b = f @ params["ctx_up"][branch]
                    if full_batch:
                        opt_hidden = opt_hidden + delta_b
                    else:
                        if not cloned:
                            opt_hidden = opt_hidden.clone()
                            cloned = True
                        opt_hidden.index_add_(0, self._to_i64(b_opt_np), delta_b)

            # 8. Actor heads + non-split critic readout
            if same_phase:
                residuals_t = opt_hidden @ params["heads"][int(phases_np[0])]
            else:
                head_w = params["heads"].index_select(0, self._to_i64(opt_phase_idx_np))
                residuals_t = (opt_hidden * head_w).sum(dim=1)

            if values_t is None:
                val_h = torch.zeros((batch_size, self.hidden_size), device=self.device, dtype=self.dtype)
                val_h.index_add_(0, opt_decision_idx_t, opt_hidden)
                val_h = val_h / sizes_t[:, None]
                values_t = val_h @ params["value_w"] + params["value_bias"][0]

            # Single device-to-host readback for the entire batch
            combined = torch.cat((residuals_t, values_t), dim=0).cpu().numpy()

        forward_seconds = perf_counter() - forward_started
        residuals_all = combined[:total_opts]
        values_all = combined[total_opts:]
        if not np.isfinite(residuals_all).all() or not np.isfinite(values_all).all():
            raise ValueError("nonfinite batched rollout inference outputs")

        outputs: list[tuple[np.ndarray, float]] = []
        cursor = 0
        for d, r in enumerate(requests):
            end = cursor + r.n_opts
            outputs.append((np.ascontiguousarray(residuals_all[cursor:end], dtype=np.float64), float(values_all[d])))
            cursor = end
        return outputs, pack_seconds, forward_seconds


class AuditedRolloutEngine:
    """Run the CPU-replayed episode in FP64 and other episodes in FP32."""

    _SHADOW_LIMIT = 64
    _SHADOW_WARMUP = 8
    _SHADOW_STRIDE = 200
    _MAX_ABS_TOL = 1e-3

    def __init__(self, model, config):
        if config.backend != "cuda" or config.dtype != "float32" or config.audit_episode_id is None:
            raise ValueError("Audited rollout needs a CUDA FP32 config and audit seed")
        torch = _torch()
        self._prev_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
        if self._prev_allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        self.audit_id = config.audit_episode_id
        self.fast = BatchedTorchEngine(model, config)
        try:
            self.reference = BatchedTorchEngine(model, replace(config, dtype="float64"))
        except BaseException:
            self.fast.close()
            torch.backends.cuda.matmul.allow_tf32 = self._prev_allow_tf32
            raise
        self.metrics = dict(fp64_audit_requests=0, fp32_requests=0, shadow_requests=0,
                            max_abs_residual_error=0.0, max_abs_value_error=0.0)

    def infer_batch(self, requests):
        fp64 = [i for i, req in enumerate(requests) if req.episode_id == self.audit_id]
        fp32 = [i for i, req in enumerate(requests) if req.episode_id != self.audit_id]
        fp32_start = self.metrics["fp32_requests"]
        outputs = [None] * len(requests)
        packing = forward = 0.0
        for indices, engine, counter in ((fp32, self.fast, "fp32_requests"),
                                         (fp64, self.reference, "fp64_audit_requests")):
            if indices:
                rows, pack_s, fwd_s = engine.infer_batch([requests[i] for i in indices])
                for index, row in zip(indices, rows, strict=True):
                    outputs[index] = row
                packing += pack_s
                forward += fwd_s
                self.metrics[counter] += len(indices)
        remaining = self._SHADOW_LIMIT - self.metrics["shadow_requests"]
        if remaining > 0 and fp32:
            # Sample warmup requests + strided requests across the full round so
            # early deck, mid turn/event, and late shop_final are all covered.
            sample = []
            for offset, req_idx in enumerate(fp32):
                global_idx = fp32_start + offset
                if global_idx < self._SHADOW_WARMUP or (global_idx % self._SHADOW_STRIDE == 0):
                    sample.append(req_idx)
                    if len(sample) >= remaining:
                        break
            if sample:
                rows, pack_s, fwd_s = self.reference.infer_batch([requests[i] for i in sample])
                packing += pack_s
                forward += fwd_s
                for i, (ref_logits, ref_value) in zip(sample, rows, strict=True):
                    logits, value = outputs[i]
                    logit_error = float(np.max(np.abs(logits - ref_logits)))
                    value_error = abs(value - ref_value)
                    if max(logit_error, value_error) > self._MAX_ABS_TOL:
                        raise RuntimeError(
                            f"FP32 shadow comparison diverged (tol={self._MAX_ABS_TOL}): "
                            f"{logit_error=}, {value_error=}"
                        )
                    for key, error in (("max_abs_residual_error", logit_error), ("max_abs_value_error", value_error)):
                        self.metrics[key] = max(self.metrics[key], error)
                self.metrics["shadow_requests"] += len(sample)
        return outputs, packing, forward

    def close(self):
        try:
            self.reference.close()
        finally:
            try:
                self.fast.close()
            finally:
                _torch().backends.cuda.matmul.allow_tf32 = self._prev_allow_tf32


class RolloutInferenceClient:
    """Worker-side pipe client talking to the single parent inference owner."""

    def __init__(self, conn, slot: int, timeout_s: float, checkpoint_sha: str | None = None):
        self._conn = conn
        self._slot = int(slot)
        self._timeout_s = float(timeout_s)
        self.checkpoint_sha = checkpoint_sha
        self._req_id = 0
        self._closed = False
        self._lock = threading.Lock()
        self.requests = 0
        self.ipc_seconds = 0.0

    @classmethod
    def attach(cls, endpoint, *, close_others: bool = True) -> "RolloutInferenceClient":
        """Claim one worker pipe slot from the server endpoint in worker_init."""
        slot_counter, worker_conns, timeout_s, proto_ver, checkpoint_sha = endpoint
        if proto_ver != PROTOCOL_VERSION:
            raise RuntimeError(f"rollout inference protocol mismatch: {proto_ver} != {PROTOCOL_VERSION}")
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
        my_conn.send_bytes(_HELLO_STRUCT.pack(_MSG_HELLO, PROTOCOL_VERSION, slot, os.getpid()))
        if not my_conn.poll(timeout_s):
            my_conn.close()
            raise TimeoutError(f"rollout inference server handshake timed out after {timeout_s:.1f}s")
        ack = my_conn.recv_bytes()
        if len(ack) != _ACK_STRUCT.size:
            my_conn.close()
            raise RuntimeError("invalid rollout inference handshake response")
        msg_type, version = _ACK_STRUCT.unpack(ack)
        if msg_type != _MSG_ACK or version != PROTOCOL_VERSION:
            my_conn.close()
            raise RuntimeError("rollout inference server rejected handshake")
        client = cls(my_conn, slot=slot, timeout_s=timeout_s, checkpoint_sha=checkpoint_sha)
        atexit.register(client.close)
        return client

    def set_active(self, active: bool) -> None:
        if self._closed:
            return
        flag = _STATE_ACTIVE if active else _STATE_IDLE
        with self._lock:
            if self._closed:
                return
            try:
                self._conn.send_bytes(_STATE_STRUCT.pack(_MSG_STATE, PROTOCOL_VERSION, flag))
            except OSError:
                pass

    def infer(
        self,
        phase: int,
        pack: tuple,
        card_indices: np.ndarray | None = None,
        *,
        episode_id: int | None = None,
    ) -> tuple[np.ndarray, float]:
        if self._closed:
            raise RuntimeError("rollout inference client is closed")
        ep_id = _ACTIVE_EPISODE_ID.get() if episode_id is None else int(episode_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("rollout inference client is closed")
            self._req_id += 1
            req_id = self._req_id
            payload = _encode_infer_request(req_id, ep_id, phase, pack, card_indices)
            started = perf_counter()
            try:
                self._conn.send_bytes(payload)
            except (BrokenPipeError, EOFError, OSError) as exc:
                raise RuntimeError(f"rollout inference server disconnected while sending: {exc}") from exc
            if not self._conn.poll(self._timeout_s):
                raise TimeoutError(
                    f"rollout inference request {req_id} timed out after {self._timeout_s:.2f}s"
                )
            try:
                reply = self._conn.recv_bytes()
            except (BrokenPipeError, EOFError, OSError) as exc:
                raise RuntimeError(f"rollout inference server disconnected while waiting: {exc}") from exc
            self.ipc_seconds += perf_counter() - started
            self.requests += 1

        if not reply:
            raise RuntimeError("empty reply from rollout inference server")
        msg_type = reply[0]
        if msg_type == _MSG_ERROR:
            if len(reply) < _ERROR_STRUCT.size:
                raise RuntimeError("malformed error reply from rollout inference server")
            _, err_req_id, msg_len = _ERROR_STRUCT.unpack_from(reply, 0)
            detail = reply[_ERROR_STRUCT.size : _ERROR_STRUCT.size + msg_len].decode("utf-8", errors="replace")
            raise RuntimeError(f"rollout inference server error (req {err_req_id}): {detail}")
        if msg_type != _MSG_RESULT or len(reply) < _RESULT_STRUCT.size:
            raise RuntimeError(f"unexpected reply type {msg_type} from rollout inference server")
        _, rep_req_id, value, n_opts = _RESULT_STRUCT.unpack_from(reply, 0)
        if rep_req_id != (req_id & 0xFFFFFFFF):
            raise RuntimeError(f"rollout inference reply mismatch: got {rep_req_id}, expected {req_id}")
        expected_len = _RESULT_STRUCT.size + n_opts * 8
        if len(reply) != expected_len:
            raise RuntimeError(
                f"rollout inference reply length mismatch: got {len(reply)}, expected {expected_len}"
            )
        residuals = np.frombuffer(reply, dtype="<f8", count=n_opts, offset=_RESULT_STRUCT.size).copy()
        if not np.isfinite(residuals).all() or not math.isfinite(value):
            raise ValueError("nonfinite logits or value returned by rollout inference server")
        return residuals, float(value)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.send_bytes(_STATE_STRUCT.pack(_MSG_STATE, PROTOCOL_VERSION, _STATE_BYE))
            except OSError:
                pass
            try:
                self._conn.close()
            except OSError:
                pass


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
        _engine_factory=None,
    ):
        if not config.enabled:
            raise ValueError("BatchedRolloutServer requires an enabled RolloutConfig")
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        self.model = model
        self.config = config
        self.max_workers = max_workers
        self.checkpoint_sha = checkpoint_sha
        self._ctx = mp_context if mp_context is not None else multiprocessing.get_context("spawn")
        self._engine_factory = _engine_factory or (
            BatchedTorchEngine if config.audit_episode_id is None else AuditedRolloutEngine)
        self._precision_metrics = {}

        pairs = [self._ctx.Pipe(duplex=True) for _ in range(max_workers)]
        self._parent_conns = [p for p, _ in pairs]
        self._worker_conns = [w for _, w in pairs]
        self._slot_counter = self._ctx.Value("i", 0)
        self._send_locks = [threading.Lock() for _ in range(max_workers)]

        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._queue: deque[_InferRequest] = deque()
        self._connected_slots: set[int] = set()
        self._active_slots: set[int] = set()
        self._fatal_error: str | None = None
        self._started = False
        self._closed = False
        self._started_at = 0.0
        self._finished_at = 0.0
        self._ready_event = threading.Event()
        self._init_error: BaseException | None = None

        self._reader_threads: list[threading.Thread] = []
        self._gpu_thread: threading.Thread | None = None

        # Telemetry counters (protected by _cond or mutated only on GPU thread)
        self._total_requests = 0
        self._total_batches = 0
        self._total_options = 0
        self._multi_decision_batches = 0
        self._multi_worker_batches = 0
        self._multi_episode_batches = 0
        self._mixed_phase_batches = 0
        self._max_batch_decisions = 0
        self._max_batch_options = 0
        self._requests_by_phase: Counter[str] = Counter()
        self._server_pack_seconds = 0.0
        self._server_forward_seconds = 0.0
        self._server_queue_wait_seconds = 0.0
        self._errors = 0

    def worker_endpoint(self):
        return (
            self._slot_counter,
            tuple(self._worker_conns),
            self.config.request_timeout_s,
            PROTOCOL_VERSION,
            self.checkpoint_sha,
        )

    def start(self) -> "BatchedRolloutServer":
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
            self.close()
            raise RuntimeError(
                f"failed to initialize rollout inference engine: {type(self._init_error).__name__}: {self._init_error}"
            ) from self._init_error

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
        self.close()

    def _send_reply(self, slot: int, payload: bytes) -> None:
        with self._send_locks[slot]:
            try:
                self._parent_conns[slot].send_bytes(payload)
            except (BrokenPipeError, EOFError, OSError):
                pass

    def _reader_loop(self, slot: int) -> None:
        conn = self._parent_conns[slot]
        try:
            while not self._stop_event.is_set():
                try:
                    if not conn.poll(0.01):
                        continue
                    raw = conn.recv_bytes()
                except (EOFError, BrokenPipeError, OSError):
                    break
                if not raw:
                    continue
                msg_type = raw[0]
                if msg_type == _MSG_HELLO:
                    if len(raw) != _HELLO_STRUCT.size:
                        self._send_reply(slot, _encode_error(0, "malformed HELLO"))
                        break
                    _, ver, claimed_slot, _pid = _HELLO_STRUCT.unpack(raw)
                    if ver != PROTOCOL_VERSION or claimed_slot != slot:
                        self._send_reply(slot, _encode_error(0, "protocol or slot mismatch"))
                        break
                    with self._cond:
                        self._connected_slots.add(slot)
                        self._cond.notify_all()
                    self._send_reply(slot, _ACK_STRUCT.pack(_MSG_ACK, PROTOCOL_VERSION))
                elif msg_type == _MSG_STATE:
                    if len(raw) != _STATE_STRUCT.size:
                        continue
                    _, ver, flag = _STATE_STRUCT.unpack(raw)
                    if ver != PROTOCOL_VERSION:
                        continue
                    with self._cond:
                        if flag == _STATE_ACTIVE:
                            self._active_slots.add(slot)
                        elif flag == _STATE_IDLE:
                            self._active_slots.discard(slot)
                        elif flag == _STATE_BYE:
                            self._active_slots.discard(slot)
                            self._cond.notify_all()
                            break
                        self._cond.notify_all()
                elif msg_type == _MSG_INFER:
                    with self._cond:
                        fatal = self._fatal_error
                    if fatal is not None:
                        req_id = _INFER_STRUCT.unpack_from(raw, 0)[3] if len(raw) >= _INFER_STRUCT.size else 0
                        self._send_reply(slot, _encode_error(req_id, fatal))
                        continue
                    try:
                        req = _decode_infer_request(raw, slot)
                    except Exception as exc:
                        req_id = _INFER_STRUCT.unpack_from(raw, 0)[3] if len(raw) >= _INFER_STRUCT.size else 0
                        with self._cond:
                            self._errors += 1
                        self._send_reply(slot, _encode_error(req_id, f"{type(exc).__name__}: {exc}"))
                        continue
                    with self._cond:
                        if self._fatal_error is not None:
                            self._send_reply(slot, _encode_error(req.req_id, self._fatal_error))
                            continue
                        self._connected_slots.add(slot)
                        self._active_slots.add(slot)
                        self._queue.append(req)
                        self._cond.notify()
                else:
                    with self._cond:
                        self._errors += 1
                    self._send_reply(slot, _encode_error(0, f"unknown message type {msg_type}"))
        finally:
            with self._cond:
                self._active_slots.discard(slot)
                self._cond.notify_all()

    def _next_batch(self) -> list[_InferRequest]:
        wait_s = self.config.batch_wait_ms / 1000.0
        max_decisions = self.config.max_batch_decisions
        max_options = self.config.max_batch_options
        with self._cond:
            while not self._queue and not self._stop_event.is_set():
                self._cond.wait(timeout=0.02)
            if not self._queue:
                return []

            first = self._queue.popleft()
            batch = [first]
            total_opts = first.n_opts
            deadline = perf_counter() + wait_s if wait_s > 0.0 else 0.0

            while len(batch) < max_decisions and total_opts < max_options:
                # Drain any already-queued requests first (respecting option cap)
                while self._queue and len(batch) < max_decisions:
                    nxt = self._queue[0]
                    if total_opts + nxt.n_opts > max_options:
                        break
                    batch.append(self._queue.popleft())
                    total_opts += nxt.n_opts

                if len(batch) >= max_decisions or total_opts >= max_options:
                    break
                if self._queue:
                    # Next queued item would exceed max_options; dispatch current batch now.
                    break

                # Adaptive target: never wait for more workers than are actively deciding.
                active_count = max(1, len(self._active_slots))
                target = min(max_decisions, active_count)
                if len(batch) >= target or wait_s <= 0.0 or self._stop_event.is_set():
                    break

                remaining = deadline - perf_counter()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)
            return batch

    def _gpu_loop(self) -> None:
        engine = None
        try:
            engine = self._engine_factory(self.model, self.config)
        except BaseException as exc:
            self._init_error = exc
            self._ready_event.set()
            return
        self._ready_event.set()

        try:
            while True:
                batch = self._next_batch()
                if not batch:
                    if self._stop_event.is_set():
                        break
                    continue

                dispatched_at = perf_counter()
                queue_wait = sum(max(0.0, dispatched_at - r.enqueued_at) for r in batch)
                try:
                    outputs, pack_s, fwd_s = engine.infer_batch(batch)
                except ValueError as exc:
                    # Likely a single bad/nonfinite request: isolate per request so valid workers succeed.
                    self._errors += 1
                    for req in batch:
                        try:
                            single_out, single_pack, single_fwd = engine.infer_batch([req])
                            residuals, value = single_out[0]
                            self._record_batch_metrics([req], single_pack, single_fwd, 0.0)
                            self._send_reply(req.slot, _encode_result(req.req_id, value, residuals))
                        except Exception as single_exc:
                            self._send_reply(
                                req.slot, _encode_error(req.req_id, f"{type(single_exc).__name__}: {single_exc}")
                            )
                    continue
                except BaseException as exc:
                    fatal = f"fatal rollout engine error: {type(exc).__name__}: {exc}"
                    with self._cond:
                        self._fatal_error = fatal
                        self._errors += 1
                        pending = list(batch)
                        pending.extend(self._queue)
                        self._queue.clear()
                    for req in pending:
                        self._send_reply(req.slot, _encode_error(req.req_id, fatal))
                    break

                self._record_batch_metrics(batch, pack_s, fwd_s, queue_wait)
                for req, (residuals, value) in zip(batch, outputs):
                    self._send_reply(req.slot, _encode_result(req.req_id, value, residuals))
        finally:
            if engine is not None:
                self._precision_metrics = dict(getattr(engine, "metrics", {}))
                try:
                    engine.close()
                except Exception:
                    pass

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
        if self._closed:
            return
        self._closed = True
        with self._cond:
            if self._fatal_error is None:
                self._fatal_error = "rollout inference server shutting down"
            self._stop_event.set()
            self._cond.notify_all()

        # Join all reader threads and GPU thread BEFORE closing pipes to avoid
        # Windows STATUS_INVALID_HANDLE on concurrent PipeConnection.poll().
        for thread in self._reader_threads:
            thread.join(timeout=5.0)
        if self._gpu_thread is not None:
            self._gpu_thread.join(timeout=5.0)

        with self._cond:
            remaining = list(self._queue)
            self._queue.clear()
        for req in remaining:
            self._send_reply(req.slot, _encode_error(req.req_id, "rollout inference server closed"))

        for conn in self._parent_conns:
            try:
                conn.close()
            except OSError:
                pass
        for conn in self._worker_conns:
            try:
                conn.close()
            except OSError:
                pass
        self._finished_at = perf_counter()

    def telemetry(self) -> dict[str, Any]:
        wall = (self._finished_at or perf_counter()) - self._started_at if self._started_at else 0.0
        batches = self._total_batches
        return {
            **self.config.info(),
            **self._precision_metrics,
            "max_workers": self.max_workers,
            "connected_workers": len(self._connected_slots),
            "total_requests": self._total_requests,
            "total_batches": batches,
            "total_options": self._total_options,
            "multi_decision_batches": self._multi_decision_batches,
            "multi_worker_batches": self._multi_worker_batches,
            "multi_episode_batches": self._multi_episode_batches,
            "mixed_phase_batches": self._mixed_phase_batches,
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
            "clean_shutdown": self._closed and (
                self._gpu_thread is None or not self._gpu_thread.is_alive()
            ) and all(not t.is_alive() for t in self._reader_threads),
        }
