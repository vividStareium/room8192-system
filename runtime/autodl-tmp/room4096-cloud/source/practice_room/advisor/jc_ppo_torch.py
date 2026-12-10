"""Optional, offline Torch PPO for DeepModel; importing this module needs no Torch.

Rollout validation/GAE/fork and report semantics belong to jc_ppo256. Archived
inputs run a complete NumPy CPU float64 replay. Live Room256 inputs reuse the
sampled CPU64 policy outputs and retain a full replay on an audit episode.
CUDA can also audit live rollouts, with periodic CPU64 reference replay.
DirectML warnings (including operator CPU fallback) abort the update.
"""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
import importlib
import inspect
from itertools import groupby
import math
import os
import re
from threading import RLock
from time import perf_counter_ns
import warnings

import numpy as np

from . import jc_ppo256 as core
from . import jc_ppo_deep as deep
from . import jc_cuda_budget as cuda_budget
from .jc_popart import PopArtState


_CUDA_POLICY_LOCK = RLock()
_CUDA_AUDIT_CALLS = {}


def _matmul(left, right):
    return left @ right


def _matmul_without_autocast(torch, left, right):
    if left.device.type == "cuda":
        with torch.amp.autocast("cuda", enabled=False):
            return left @ right
    return left @ right


@contextmanager
def _tf32(torch, enabled):
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        previous = matmul.fp32_precision
        matmul.fp32_precision = "tf32" if enabled else "ieee"
        try:
            yield
        finally:
            matmul.fp32_precision = previous
    else:
        previous = matmul.allow_tf32
        matmul.allow_tf32 = enabled
        try:
            yield
        finally:
            matmul.allow_tf32 = previous


@contextmanager
def _cuda_precision(torch, device, amp, budget):
    if device.type != "cuda":
        yield _matmul, nullcontext, nullcontext
        return
    with _CUDA_POLICY_LOCK, _tf32(torch, amp.tf32), torch.amp.autocast("cuda", enabled=False):
        # Bound PyTorch allocator reservations, including allocations the peak
        # estimate misses. Respect an existing, smaller process limit.
        memory = budget.snapshot()
        previous = torch.cuda.get_per_process_memory_fraction(device)
        ceiling = memory.allocated + budget.headroom(budget.absolute, memory)
        limit = min(previous, ceiling / memory.total)
        budget.require_capacity(0)
        if limit <= 0:
            raise MemoryError("CUDA PPO has no allocator capacity")
        if memory.reserved > limit * memory.total:
            torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(limit, device)
        try:
            dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp.mode)

            @contextmanager
            def readout():
                with torch.amp.autocast("cuda", enabled=False), _tf32(torch, False):
                    yield

            @contextmanager
            def gemm_scope():
                if dtype is None:
                    yield
                    return
                try:
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=True, cache_enabled=True):
                        yield
                finally:
                    # The outer disabled context keeps autocast nesting nonzero.
                    clear_cache = getattr(torch, "clear_autocast_cache", None)
                    if clear_cache is not None:
                        clear_cache()

            def gemm(left, right):
                try:
                    active = torch.is_autocast_enabled("cuda")
                except TypeError:
                    active = torch.is_autocast_enabled()
                if active:
                    return (left @ right).float()
                with torch.amp.autocast("cuda", dtype=dtype, enabled=dtype is not None, cache_enabled=False):
                    result = left @ right
                return result.float()

            yield gemm, gemm_scope, readout
        finally:
            torch.cuda.set_per_process_memory_fraction(previous, device)


def _record_phase(timing, key, start):
    end = perf_counter_ns()
    timing[key] += end - start
    return end


@dataclass(frozen=True)
class ResolvedDevice:
    spec: str
    backend: str
    index: int
    name: str
    dtype: str


def _torch():
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError("Torch is required for this optional updater; install it separately") from error


@contextmanager
def _strict_backend(torch, resolved):
    # TORCH_WARN_ONCE must warn even when a caller previously used that operator.
    # Torch's warning switch is process-wide; DML updates must run exclusively.
    if resolved.backend != "dml":
        yield
        return
    previous = torch.is_warn_always_enabled()
    try:
        torch.set_warn_always(True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            yield
    finally:
        torch.set_warn_always(previous)


def _native_device(torch, resolved):
    if resolved.backend == "torch-cpu":
        return torch.device("cpu")
    if resolved.backend == "cuda":
        return torch.device("cuda", resolved.index)
    return importlib.import_module("torch_directml").device(resolved.index)


def resolve_device(spec):
    """Resolve torch-cpu (float64), cuda[:N] or dml[:N] (float32), or fail."""
    if not isinstance(spec, str) or not re.fullmatch(r"torch-cpu|(?:cuda|dml)(?::[0-9]+)?", spec):
        raise ValueError("device must be torch-cpu, cuda[:N], or dml[:N]")
    torch = _torch()
    backend, _, suffix = spec.partition(":")
    index = int(suffix or 0)
    if backend == "torch-cpu":
        name, dtype = "Torch CPU", "float64"
    elif backend == "cuda":
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError(f"requested CUDA device unavailable: {spec}")
        name, dtype = torch.cuda.get_device_name(index), "float32"
    else:
        try:
            dml = importlib.import_module("torch_directml")
        except ImportError as error:
            raise RuntimeError("requested DirectML requires separately installed torch-directml") from error
        if not dml.is_available() or index >= dml.device_count():
            raise RuntimeError(f"requested DirectML device unavailable: {spec}")
        name, dtype = dml.device_name(index).rstrip("\0"), "float32"
    resolved = ResolvedDevice(spec, backend, index, name, dtype)
    # Allocate and read back on the actual adapter; never resolve to CPU on error.
    with _strict_backend(torch, resolved):
        native = _native_device(torch, resolved)
        probe = torch.ones(1, device=native, dtype=getattr(torch, dtype))
        if probe.device != native or float((probe + probe).cpu()[0]) != 2.0:
            raise RuntimeError(f"device allocation/readback failed: {spec}")
    return resolved


def _resolved(device):
    if isinstance(device, str):
        return resolve_device(device)
    if not isinstance(device, ResolvedDevice):
        raise TypeError("device must be returned by resolve_device")
    # Reject manually forged/stale descriptors, rechecking adapter identity.
    if device != resolve_device(device.spec):
        raise ValueError("resolved device no longer matches the available adapter")
    return device


def device_info(resolved):
    """JSON-compatible identity, distinguishing CPU replay from device training."""
    resolved = _resolved(resolved)
    torch = _torch()
    return {"spec": resolved.spec, "backend": resolved.backend, "index": resolved.index,
            "device": str(_native_device(torch, resolved)), "name": resolved.name,
            "dtype": resolved.dtype, "torch_version": str(torch.__version__),
            "replay_device": "cpu", "replay_dtype": "float64",
            "output_dtype": "float64", "cpu_fallback": False}


def _first_projection(torch, params, pack, card_route=None, *, card_idx=None, gemm=_matmul):
    features, cards, peer_weights, pool_weights, occupancy = pack
    encoded = torch.tanh(gemm(cards, params["token_w"]) + params["token_b"])
    peers = gemm(peer_weights, encoded)
    interaction = torch.tanh(gemm(encoded, params["self_w"]) + gemm(peers, params["peer_w"])
                             + params["interaction_b"])
    pooled = _matmul_without_autocast(torch, pool_weights, encoded + interaction)
    pooled = pooled.reshape(len(cards), -1)
    weight = params["trunk_w"]
    candidate_count, card_count = len(features), len(cards)
    card_width, hidden_width = pooled.shape[1] + occupancy.shape[1], weight.shape[1]
    # DirectML index_select backward needs index_add. Keep the existing dense
    # route and share the projection only when it saves more work than routing adds.
    if (card_idx is not None and card_count < candidate_count) or (
            card_route is not None and params["token_w"].shape[1] in deep.ROOM_COMPACT_TOKEN_DIMS
            and (candidate_count - card_count) * card_width * hidden_width
            > candidate_count * card_count * (hidden_width - card_width)):
        candidate_w, card_w = torch.split(weight, (features.shape[1], card_width), dim=0)
        card_projection = gemm(torch.cat((pooled, occupancy), dim=1), card_w)
        routed = (card_projection.index_select(0, card_idx) if card_idx is not None
                  else _matmul_without_autocast(torch, card_route, card_projection))
        projection = gemm(features, candidate_w) + routed
    else:
        if card_idx is not None:
            pooled, occupancy = pooled.index_select(0, card_idx), occupancy.index_select(0, card_idx)
        elif card_route is not None:
            pooled = _matmul_without_autocast(torch, card_route, pooled)
            occupancy = _matmul_without_autocast(torch, card_route, occupancy)
        projection = gemm(torch.cat((features, pooled, occupancy), dim=1), weight)
    return projection


def _residual_weights(params, depth):
    return tuple((params[f"residual_{index}_w"], params.get(f"residual_{index}_right"),
                  params[f"residual_{index}_b"]) for index in range(1, depth))


def _residual_blocks(hidden, *layers, torch, gemm):
    for weight, right, bias in layers:
        projected = gemm(hidden, weight)
        if right is not None:
            projected = gemm(projected, right)
        hidden = hidden + torch.tanh(projected + bias)
    return hidden


def _residual_trunk(torch, params, depth, hidden, gemm=_matmul):
    return _residual_blocks(hidden, *_residual_weights(params, depth), torch=torch, gemm=gemm)


def _critic_mlp(critic_input, residual, bias, *, torch, gemm):
    state = torch.tanh(critic_input)
    if residual is not None:
        state = state + torch.tanh(gemm(state, residual) + bias)
    return state


def _compile_oom(torch, error):
    # BackendCompilerFailed can wrap the allocator's original exception.
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, torch.OutOfMemoryError):
            return error
        seen.add(id(error))
        error = getattr(error, "inner_exception", None) or error.__cause__ or error.__context__
    return None


class _BucketedCompiledRunner:
    """Own the two training-only compile caches for one PPO update."""

    def __init__(self, torch, device, config, budget, gemm=_matmul):
        self.torch = torch
        self.device = device
        self.config = config
        self.budget = budget
        self.functions = {
            "trunk": partial(_residual_blocks, torch=torch, gemm=gemm),
            "critic_mlp": partial(_critic_mlp, torch=torch, gemm=gemm),
        }
        self.wrappers = {}
        self.variants = {name: set() for name in self.functions}
        self.compiled_calls = self.eager_calls = 0
        self.fallback_reason = None
        self.disabled = not config.enabled
        if config.enabled:
            if device.type not in ("cpu", "cuda"):
                self.disable("unsupported_device")
            elif ("cudagraph" in config.backend.lower() or
                  (device.type == "cuda" and config.backend not in ("inductor", "eager", "aot_eager"))):
                self.disable("unsupported_backend")
            elif not callable(getattr(torch, "compile", None)):
                self.disable("compile_unavailable")

    def disable(self, reason):
        self.disabled = True
        self.fallback_reason = reason

    def _compile(self, fn):
        options = {"triton.cudagraphs": False} if self.config.backend == "inductor" else None
        kwargs = dict(mode=self.config.mode, backend=self.config.backend, dynamic=False,
                      options=options, fullgraph=True)
        parameters = inspect.signature(self.torch.compile).parameters
        if "recompile_limit" in parameters:
            kwargs["recompile_limit"] = self.config.max_variants
        if "isolate_recompiles" in parameters:
            kwargs["isolate_recompiles"] = True
        try:
            return self.torch.compile(fn, **kwargs)
        except RuntimeError as error:
            if options is None or "Either mode or options can be specified" not in str(error):
                raise
            # Some releases reject the two kwargs together. Inductor applies
            # its default mode when mode is omitted and options are supplied.
            del kwargs["mode"]
            return self.torch.compile(fn, **kwargs)

    def trunk(self, torch, params, depth, hidden, gemm):
        layers = _residual_weights(params, depth)
        return self.run("trunk", hidden, *layers, width_factor=4 + 8 * len(layers))

    def critic(self, critic_input, residual, bias):
        return self.run("critic_mlp", critic_input, residual, bias, width_factor=12)

    def run(self, name, x, *weights, width_factor, row_inputs=()):
        fn = self.functions[name]
        inputs = (x, *row_inputs)
        rows = x.shape[0]
        if not self.disabled and rows:
            bucket = next((size for size in self.config.buckets if size >= rows), None)
            seen = self.variants[name]
            if bucket is None:
                self.fallback_reason = "bucket_overflow"
            elif bucket not in seen and len(seen) >= self.config.max_variants:
                self.fallback_reason = "variant_budget"
            elif self.budget is not None and not self.budget.compile_has_headroom(
                    width_factor * bucket * sum(t.numel() // rows * t.element_size() for t in inputs)):
                self.fallback_reason = "vram_budget"
            else:
                compiling = name not in self.wrappers
                try:
                    if compiling:
                        self.wrappers[name] = self._compile(fn)
                    compiling = False
                    padded = tuple(self.torch.nn.functional.pad(
                        t, (0, 0) * (t.ndim - 1) + (0, bucket - rows)).contiguous()
                        if bucket > rows else t.contiguous() for t in inputs)
                    output = self.wrappers[name](*padded, *weights)[:rows]
                except Exception as error:
                    oom = _compile_oom(self.torch, error)
                    if oom is not None:
                        if oom is error:
                            raise
                        raise oom from error
                    if isinstance(error, ValueError) and not compiling:
                        raise
                    self.disable(f"compile_error:{type(error).__name__}")
                else:
                    seen.add(bucket)
                    self.compiled_calls += 1
                    return output
        self.eager_calls += 1
        return fn(*inputs, *weights)

    def close(self, *, empty_cache=True):
        if self.wrappers:
            self.wrappers.clear()
            dynamo = getattr(self.torch, "_dynamo", None)
            if dynamo is not None:
                dynamo.reset()
            if empty_cache and self.device.type == "cuda":
                self.torch.cuda.empty_cache()

    def telemetry(self):
        config = self.config
        return dict(enabled=config.enabled, active=bool(self.compiled_calls and not self.disabled),
                    mode=config.mode, cudagraphs_disabled=True, backend=config.backend,
                    buckets=list(config.buckets), max_variants=config.max_variants,
                    compiled_variants={name: len(seen) for name, seen in self.variants.items()},
                    compiled_bucket_sizes={name: sorted(seen) for name, seen in self.variants.items()},
                    compiled_calls=self.compiled_calls, eager_calls=self.eager_calls,
                    fallback_reason=self.fallback_reason)


def _forward(torch, params, depth, pack, card_route=None, *, card_idx=None, gemm=_matmul,
             trunk=_residual_trunk):
    projection = _first_projection(torch, params, pack, card_route, card_idx=card_idx, gemm=gemm)
    if "candidate_up" in params:
        projection = gemm(projection, params["candidate_up"])
    return trunk(torch, params, depth, torch.tanh(projection + params["trunk_b"]), gemm)


def _share_state_projections(torch, projection, chunk, shared_phases):
    if all(phase not in shared_phases for phase, _, _ in chunk):
        return projection
    rows = []
    offset = 0
    for phase, width, group in chunk:
        end = offset + width * len(group)
        block = projection[offset:end]
        if phase in shared_phases:
            block = block.reshape(len(group), width, projection.shape[1]).mean(dim=1)
        rows.append(block)
        offset = end
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)


def _groups(steps, option_batch=None):
    # Preserve the shuffled minibatch membership. Only independent decisions are
    # regrouped; no padded options, no forced actions inserted, no resampling.
    buckets = {}
    for step in steps:
        buckets.setdefault((step.phase, len(step.prior)), []).append(step)
    chunk = []
    count = 0
    for (phase, width), bucket in sorted(buckets.items()):
        if option_batch is None:
            limit = max(core._BATCH_OPTIONS // width, 1)
            for start in range(0, len(bucket), limit):
                yield [(phase, width, bucket[start:start + limit])]
            continue
        if width > option_batch:
            raise ValueError("option_batch must fit every decision's candidate count")
        start = 0
        while start < len(bucket):
            take = min(len(bucket) - start, (option_batch - count) // width)
            if not take:
                yield chunk
                chunk, count = [], 0
                continue
            chunk.append((phase, width, bucket[start:start + take]))
            count += take * width
            start += take
    if chunk:
        yield chunk


def _packed_field(steps, index, tensor, timing=None):
    if timing is not None:
        start = perf_counter_ns()
    if len(steps) == 1:
        packed = tensor(steps[0].pack[index])
    else:
        packed = tensor(np.concatenate([step.pack[index] for step in steps], axis=0))
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", start)
    return packed


@dataclass
class _RoomStagingSlot:
    event: object
    buf: object = None
    pending: bool = False
    record_succeeded: bool = False
    pending_stream: object = None

    def wait(self):
        if not self.pending:
            return
        if self.record_succeeded:
            self.event.synchronize()
        else:
            self.pending_stream.synchronize()
        self.pending = False
        self.record_succeeded = False
        self.pending_stream = None


class _RoomInputs:
    """One typed copy of the rollout fields, reused by each shuffled epoch."""

    def __init__(self, torch, steps, tensor, device, dtype, *, cuda_cache_bytes=None):
        self.torch, self.tensor, self.device = torch, tensor, device
        self.dtype = np.dtype(dtype)
        self._staging = {}
        self.rows = {id(step): i for i, step in enumerate(steps)}
        if device.type == "cuda" and cuda_cache_bytes is None:
            cuda_cache_bytes = cuda_budget.CudaMemoryBudget(device, torch=torch).input_cache_budget_bytes()
        self.remaining = (cuda_cache_bytes if device.type == "cuda"
                          else 64 * 1024 ** 2 if device.type == "privateuseone" else 0)
        self.compact = np.array([step.card_indices is not None for step in steps])
        self.card_indices = None
        if self.compact.any():
            cards = [step.card_indices if step.card_indices is not None else
                     np.arange(len(step.pack[1]), dtype=np.int64) for step in steps]
            self.card_indices = np.concatenate(cards, dtype=np.int64)

        # Keep episode row tables compact. Dense old archives use the same
        # index layout, with their rows appended once instead of per epoch.
        row_tables = []
        table_offsets = {}
        item_indices = []
        item_count = 0
        for step in steps:
            items = step.pack[7]
            if step.item_table is None:
                item_indices.append(np.arange(item_count, item_count + len(items), dtype=np.intp))
                if len(items):
                    row_tables.append(items)
                    item_count += len(items)
            else:
                if np.any(items < 0) or np.any(items >= len(step.item_table)):
                    raise ValueError("Room256 visible item index is outside the episode table")
                offset = table_offsets.get(id(step.item_table))
                if offset is None:
                    offset = table_offsets[id(step.item_table)] = item_count
                    row_tables.append(step.item_table)
                    item_count += len(step.item_table)
                item_indices.append(items + offset)
        self.padding_item = item_count
        row_tables.append(np.zeros((1, deep._ITEM_DIM), dtype=self.dtype))
        rows = np.concatenate(row_tables, axis=0, dtype=self.dtype)
        self.item_rows = self._store(rows)
        self.item_offsets = self._offsets(item_indices)
        self.item_indices = np.concatenate(item_indices) if item_indices else np.empty(0, dtype=np.intp)
        self.counts = np.diff(self.item_offsets)

        self.fields = tuple(self._field([step.pack[j] for step in steps]) for j in range(7)) if steps else ()
        priors = [step.prior for step in steps]
        offsets = self._offsets(priors)
        selected = [step.selected for step in steps]
        if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
               or not 0 <= index < len(prior) for index, prior in zip(selected, priors)):
            raise ValueError("PPO action_index is outside the legal options")
        prior_buf = np.zeros((offsets[-1], 2), dtype=self.dtype)
        if priors:
            np.concatenate(priors, out=prior_buf[:, 0], casting="unsafe")
            prior_buf[offsets[:-1] + np.asarray(selected, dtype=np.intp), 1] = 1.0
        self.policy = self._store(prior_buf), offsets
        loss_rows = np.asarray(
            [(step.target, step.advantage, step.old_log_probs[step.selected], step.old_value,
              step.critic_weight) for step in steps],
            dtype=self.dtype)
        first_aux = next((s.aux_target for s in steps if s.aux_supervise), None)
        if first_aux is not None:
            aux = np.zeros((len(steps), 1 + len(first_aux)), dtype=self.dtype)
            for index, step in enumerate(steps):
                if step.aux_supervise:
                    aux[index, 0] = 1
                    aux[index, 1:] = step.aux_target
            loss_rows = np.concatenate((loss_rows, aux), axis=1)
        self.loss = self._store(loss_rows)

    @staticmethod
    def _offsets(rows):
        return np.cumsum((0, *(len(row) for row in rows)), dtype=np.intp)

    def _store(self, data):
        if data.nbytes and data.nbytes <= self.remaining:
            self.remaining -= data.nbytes
            return self.tensor(data)
        return data

    def _field(self, rows):
        return self._store(np.concatenate(rows, axis=0, dtype=self.dtype)), self._offsets(rows)

    def close(self):
        # Try every slot even if one synchronization fails. Keep the buffers
        # alive on failure so a later close can retry any still-pending copy.
        with ExitStack() as pending:
            for slot in self._staging.values():
                if slot.pending:
                    pending.callback(slot.wait)
        self._staging.clear()
        self.fields = ()
        self.item_rows = self.policy = self.loss = None

    def _take(self, data, indices, *, logical_field):
        if isinstance(data, np.ndarray):
            if self.device.type == "cuda":
                if indices.size and int(indices.min()) < 0:
                    raise IndexError("Room input indices must be nonnegative")
                n, tail_shape = len(indices), data.shape[1:]
                key = (logical_field, data.dtype, tail_shape)
                slot = self._staging.get(key)
                if slot is None:
                    slot = self._staging[key] = _RoomStagingSlot(self.torch.cuda.Event())
                slot.wait()
                if slot.buf is None or slot.buf.shape[0] < n:
                    slot.buf = self.torch.empty((n, *tail_shape),
                                                dtype=self.torch.from_numpy(data).dtype, pin_memory=True)
                view = slot.buf[:n]
                np.take(data, indices, axis=0, out=view.numpy(), mode="raise")
                stream = self.torch.cuda.current_stream(self.device)
                slot.pending = True
                slot.record_succeeded = False
                slot.pending_stream = stream
                try:
                    dst = view.to(self.device, non_blocking=True)
                    slot.event.record(stream)
                    slot.record_succeeded = True
                except Exception as transfer_error:
                    # The event may still refer to an earlier copy.
                    try:
                        stream.synchronize()
                    except Exception as sync_error:
                        raise transfer_error from sync_error
                    slot.pending = False
                    slot.pending_stream = None
                    raise
                return dst
            return self.tensor(data[indices])
        device_indices = self.device_indices(indices) if isinstance(indices, np.ndarray) else indices
        return data.index_select(0, device_indices)

    def device_indices(self, indices):
        host = self.torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))
        if self.device.type == "cuda":
            return host.pin_memory().to(self.device, non_blocking=True)
        return host.to(self.device)

    @staticmethod
    def _indices(offsets, ids):
        starts = offsets[ids]
        lengths = offsets[ids + 1] - starts
        return np.arange(int(lengths.sum()), dtype=np.intp) + np.repeat(
            starts - np.cumsum(lengths) + lengths, lengths)

    def ids(self, steps):
        return np.fromiter((self.rows[id(step)] for step in steps), dtype=np.intp, count=len(steps))

    def gather(self, logical_field, ids):
        data, offsets = self.policy if logical_field == "policy" else self.fields[logical_field]
        return self._take(data, self._indices(offsets, ids), logical_field=logical_field)

    def trunk_inputs(self, ids):
        option_offsets = self.fields[0][1]
        card_offsets = self.fields[1][1]
        options = self._indices(option_offsets, ids)
        cards = self._indices(card_offsets, ids)
        selections = [options, cards, cards, cards, cards]
        compact = None
        if self.card_indices is not None and self.compact[ids].any():
            counts = card_offsets[ids + 1] - card_offsets[ids]
            widths = option_offsets[ids + 1] - option_offsets[ids]
            compact = self.card_indices[options] + np.repeat(np.cumsum(counts) - counts, widths)
        fields = [data for data, _ in self.fields[:5]]
        card_idx = None
        if self.device.type == "cuda":
            # One transfer covers every resident field's gather and routing.
            resident = [not isinstance(data, np.ndarray) for data in fields]
            index_arrays = [indices for indices, used in ((options, resident[0]), (cards, any(resident[1:])))
                            if used]
            if compact is not None:
                index_arrays.append(compact)
            if index_arrays:
                uploaded = self.device_indices(np.concatenate(index_arrays)).split(
                    [len(indices) for indices in index_arrays])
                index_map = {id(indices): device_idx for indices, device_idx in zip(index_arrays, uploaded)}
                selections = [indices if isinstance(data, np.ndarray) else index_map[id(indices)]
                              for data, indices in zip(fields, selections)]
                if compact is not None:
                    card_idx = index_map[id(compact)]
        elif compact is not None and self.device.type != "privateuseone":
            card_idx = self.device_indices(compact)
        return tuple(self._take(data, index, logical_field=field)
                     for field, (data, index) in enumerate(zip(fields, selections))), compact, card_idx

    def items(self, ids, *, pad_to=0):
        indices = self.item_indices[self._indices(self.item_offsets, ids)]
        if pad_to:
            counts = self.counts[ids]
            padded = np.full((len(ids), pad_to), self.padding_item, dtype=np.intp)
            padded[np.arange(pad_to) < counts[:, None]] = indices
            indices = padded.ravel()
        return self._take(self.item_rows, indices, logical_field="items")


def _visible_contexts(torch, params, group, tensor, timing=None, *, fixed=None, ids=None,
                      gemm=_matmul, critic_only=False):
    # Each decision supplies one global row and zero or more item rows. The
    # counts stay on CPU; only the pooled context broadcasts to candidates.
    if fixed is None:
        globals_ = _packed_field(group, 6, tensor, timing)
        counts = [int(step.pack[8][0, 0]) for step in group]
        if any(n != len(step.pack[7]) for n, step in zip(counts, group)):
            raise ValueError("visible item count differs from this decision's item rows")
    else:
        pack_start = perf_counter_ns() if timing is not None else 0
        globals_ = fixed.gather(6, ids)
        counts = fixed.counts[ids].tolist()
        if timing is not None:
            _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    has_critic = not critic_only and "critic_global_w" in params
    prefix = "critic" if critic_only else "obs"
    global_weight = params[prefix + "_global_w"]
    if has_critic:
        global_weight = torch.cat((global_weight, params["critic_global_w"]), dim=1)
    context = gemm(globals_, global_weight)
    if any(counts):
        same_size = all(n == counts[0] for n in counts)
        pad_to = 0
        if fixed is None:
            items = _packed_field(group, 7, tensor, timing)
        else:
            pack_start = perf_counter_ns() if timing is not None else 0
            if fixed.device.type == "privateuseone" and not same_size:
                max_count = max(counts)
                padded_rows = len(group) * max_count
                # A single reduction avoids per-decision DirectML dispatches.
                # Bound extra rows and the largest temporary activation.
                if padded_rows * 4 <= sum(counts) * 5 and padded_rows <= 131_072:
                    pad_to = max_count
            items = fixed.items(ids, pad_to=pad_to)
            if timing is not None:
                _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
        item_weight = params[prefix + "_item_w"]
        if has_critic:
            item_weight = torch.cat((item_weight, params["critic_item_w"]), dim=1)
        encoded = torch.tanh(gemm(items, item_weight))
        gate_w = params.get(prefix + "_item_gate_w")
        if gate_w is not None:
            gate = 1.0 + torch.tanh(gemm(items, gate_w))
            if has_critic:
                obs_dim = params["obs_item_w"].shape[1]
                critic_gate = 1.0 + torch.tanh(gemm(items, params["critic_item_gate_w"]))
                encoded = torch.cat((encoded[:, :obs_dim] * gate, encoded[:, obs_dim:] * critic_gate), dim=1)
            else:
                encoded = encoded * gate
        if same_size:
            pooled = encoded.reshape(len(group), counts[0], -1).sum(dim=1) / math.sqrt(counts[0])
        elif pad_to:
            scales = tensor([math.sqrt(max(1, n)) for n in counts])
            pooled = encoded.reshape(len(group), pad_to, -1).sum(dim=1) / scales[:, None]
        elif encoded.device.type == "cuda":
            lengths = torch.tensor(counts, dtype=torch.int64, device=encoded.device)
            scales = lengths.clamp_min(1).to(dtype=encoded.dtype).sqrt()
            pooled = torch.segment_reduce(encoded, "sum", lengths=lengths, initial=0.0) / scales[:, None]
        else:
            # Explicit slices keep DirectML on supported operators for ragged
            # groups, including empty decisions between nonempty ones.
            rows = []
            start = 0
            for count in counts:
                if count:
                    rows.append(encoded[start:start + count].sum(dim=0, keepdim=True) / math.sqrt(count))
                else:
                    rows.append(encoded.new_zeros((1, encoded.shape[1])))
                start += count
            pooled = torch.cat(rows, dim=0)
        context = context + pooled
    if has_critic:
        return torch.split(context, (params["obs_global_w"].shape[1], params["critic_global_w"].shape[1]), dim=1)
    return (None, context) if critic_only else (context, None)


def _visible_hidden(torch, params, hidden, context, width, gemm=_matmul):
    query = gemm(hidden, params["obs_query"]).reshape(len(context), width, -1)
    branch = torch.tanh(query + context[:, None, :]).reshape(len(hidden), -1)
    return hidden + gemm(branch, params["obs_up"])


def _candidate_mean(torch, rows, mask, sizes):
    if mask is None:
        return rows.mean(dim=1)
    return torch.where(mask[:, :, None] != 0, rows, 0.0).sum(dim=1) / sizes[:, None]


def _candidate_feature_summaries(torch, rows, mask, sizes):
    mean = _candidate_mean(torch, rows, mask, sizes)
    if mask is not None:
        invalid = (mask == 0)[:, :, None]
        rows = rows.masked_fill(invalid, float("-inf"))
    return mean, rows.amax(dim=1)


def _context_hidden(torch, params, hidden, side, branch, decisions, width, *, mask=None, sizes=None,
                    gemm=_matmul):
    if "ctx_self" in params:
        encoded = torch.tanh(gemm(hidden, params["ctx_down"][branch]) + gemm(side, params["ctx_side"][branch])
                             + params["ctx_b1"][branch])
        mean = _candidate_mean(torch, encoded.reshape(decisions, width, -1), mask, sizes)
        peers = gemm(mean, params["ctx_peer"][branch])
        own = gemm(encoded, params["ctx_self"][branch]).reshape(decisions, width, -1)
        fused = torch.tanh(own + peers[:, None, :] + params["ctx_b2"][branch])
        return hidden + gemm(fused.reshape_as(encoded), params["ctx_up"][branch])
    encoded = torch.tanh(gemm(hidden, params["ctx_down"]) + gemm(side, params["ctx_side"]))
    candidates = encoded.reshape(decisions, width, -1)
    peers = gemm(_candidate_mean(torch, candidates, mask, sizes), params["ctx_peer"])
    fused = torch.tanh(candidates + peers[:, None, :]).reshape_as(encoded)
    return hidden + gemm(fused, params["ctx_up"][branch])


def _loss_groups(chunk, batched, option_cap=None, padding_waste=0.35, *, directml=False):
    if not batched:
        for phase, width, group in chunk:
            yield phase, width, ((width, group),)
        return
    if directml:
        def bucket(row):
            return row[0], (row[1] - 1).bit_length()

        for (phase, band), rows in groupby(chunk, key=bucket):
            groups = tuple((width, group) for _, width, group in rows)
            yield phase, groups[0][0] if len(groups) == 1 else 1 << band, groups
        return
    # Process adjacent widths in order and isolate forced decisions.
    for (phase, _), rows in groupby(chunk, key=lambda row: (row[0], row[1] == 1)):
        groups = []
        decisions = valid = width = 0
        for _, actual, group in rows:
            padded = actual * (decisions + len(group))
            real = valid + actual * len(group)
            if groups and ((padded - real) / padded > padding_waste
                           or (option_cap is not None and padded > option_cap)):
                yield phase, width, tuple(groups)
                groups = []
                decisions = valid = 0
            groups.append((actual, group))
            decisions += len(group)
            valid += actual * len(group)
            width = actual
        yield phase, width, tuple(groups)


def _microbatches(steps, option_cap, batched, padding_waste, directml):
    for chunk in _groups(steps, option_cap):
        groups = _loss_groups(chunk, batched, option_cap, padding_waste, directml=directml)
        packed, losses, padded_rows = [], [], 0
        for phase, width, buckets in groups:
            rows = width * sum(len(group) for _, group in buckets)
            if packed and option_cap is not None and not directml and padded_rows + rows > option_cap:
                yield packed, losses
                packed, losses, padded_rows = [], [], 0
            packed.extend((phase, actual, group) for actual, group in buckets)
            losses.append((phase, width, buckets))
            padded_rows += rows
        if packed:
            yield packed, losses


def _padded_candidates(torch, rows, widths, width):
    if len(widths) == 1:
        return rows
    blocks = []
    offset = 0
    for actual, count in widths:
        end = offset + actual * count
        block = rows[offset:end].reshape(count, actual, rows.shape[1])
        if actual != width:
            zeros = rows.new_zeros((count, width - actual, rows.shape[1]))
            block = torch.cat((block, zeros), dim=1)
        blocks.append(block.reshape(-1, rows.shape[1]))
        offset = end
    return torch.cat(blocks, dim=0)


def _route_critic_cards(torch, rows, card_idx, card_route):
    if card_idx is not None:
        return rows.index_select(0, card_idx)
    if card_route is not None:
        return _matmul_without_autocast(torch, card_route, rows)
    return rows


def _chunk_predictions(torch, params, chunk, loss_groups, tensor, depth, timing, fixed, gemm, trunk,
                       compiler=None):
    split_policy = "critic_global_w" in params
    shared_phases = deep._shared_phases(params)
    candidate_up = params.get("candidate_up")
    critic_residual = params.get("critic_residual_w")
    critic_bias = params.get("critic_residual_b")
    critic_card_max_w = params.get("critic_card_max_w")
    critic_features = "critic_feature_mean_w" in params
    if compiler is not None and depth > 1:
        trunk = compiler.trunk
    if timing is not None:
        forward_start = perf_counter_ns()
    all_steps = [step for _, _, group in chunk for step in group]
    card_route = card_idx = None
    if fixed is None:
        pack = tuple(_packed_field(all_steps, i, tensor) for i in range(5))
        compact = core._joined_card_indices(all_steps)
        if compact is not None and pack[1].device.type != "privateuseone":
            card_idx = torch.as_tensor(compact, dtype=torch.int64, device=pack[1].device)
    else:
        ids = fixed.ids(all_steps)
        pack, compact, card_idx = fixed.trunk_inputs(ids)
    if compact is not None and card_idx is None:
        route = np.zeros((len(compact), len(pack[1])), dtype=np.float32 if fixed is None else fixed.dtype)
        route[np.arange(len(compact)), compact] = 1
        card_route = tensor(route)
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", forward_start)
    if split_policy:
        projection = _first_projection(torch, params, pack, card_route, card_idx=card_idx, gemm=gemm)
        shared_projection = _share_state_projections(torch, projection, chunk, shared_phases)
        if candidate_up is not None:
            shared_projection = gemm(shared_projection, candidate_up)
        first_hidden = torch.tanh(shared_projection + params["trunk_b"])
        hidden = trunk(torch, params, depth, first_hidden, gemm)
        critic_cards = _route_critic_cards(torch, pack[1].mean(dim=1), card_idx, card_route)
        if critic_card_max_w is not None:
            critic_card_max = _route_critic_cards(torch, torch.amax(pack[1], dim=1), card_idx, card_route)
    else:
        hidden = _forward(torch, params, depth, pack, card_route, card_idx=card_idx, gemm=gemm, trunk=trunk)
    # One side-input transfer per chunk, containing only rows that use it.
    side = None
    context_branches = deep._context_branch_map(params)
    if "ctx_up" in params:
        specialized = [step for phase, _, group in chunk if phase in context_branches
                       for step in group]
        if specialized:
            if fixed is None:
                side = _packed_field(specialized, 5, tensor, timing)
            else:
                pack_start = perf_counter_ns() if timing is not None else 0
                side = fixed.gather(5, fixed.ids(specialized))
                if timing is not None:
                    _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    offset = state_offset = side_offset = 0
    for phase, width, groups in loss_groups:
        widths = tuple((actual, len(bucket)) for actual, bucket in groups)
        rows = sum(actual * count for actual, count in widths)
        group = groups[0][1] if len(groups) == 1 else [
            step for _, bucket in groups for step in bucket]
        shared_state = phase in shared_phases
        state_count = len(group) if shared_state else rows
        states = hidden[state_offset:state_offset + state_count]
        if not shared_state:
            states = _padded_candidates(torch, states, widths, width)
        ids = None if fixed is None else fixed.ids(group)
        mask = sizes = None
        if len(groups) > 1:
            lengths = np.repeat([actual for actual, _ in widths], [count for _, count in widths])
            mask = tensor(np.arange(width) < lengths[:, None])
            sizes = tensor(lengths)
        critic_context = None
        if "obs_up" in params and phase != core._DECK_PHASE:
            visible_context, critic_context = _visible_contexts(
                torch, params, group, tensor, timing, fixed=fixed, ids=ids, gemm=gemm)
            states = _visible_hidden(torch, params, states, visible_context, 1 if shared_state else width, gemm)
        if shared_state:
            correction = states - first_hidden[state_offset:state_offset + state_count]
            actions = _padded_candidates(torch, projection[offset:offset + rows], widths, width)
            if candidate_up is not None:
                actions = gemm(actions, candidate_up)
            actions = (actions + params["trunk_b"]).reshape(len(group), width, -1)
            states = torch.tanh(actions + correction[:, None, :]).reshape(len(group) * width, -1)
        value_state = None
        if split_policy:
            cards = _padded_candidates(torch, critic_cards[offset:offset + rows], widths, width)
            cards = _candidate_mean(torch, cards.reshape(len(group), width, -1), mask, sizes)
            critic_input = gemm(cards, params["critic_card_w"]) + params["critic_phase_b"][phase]
            if critic_context is not None:
                critic_input = critic_input + critic_context
            if critic_card_max_w is not None:
                maxima = _padded_candidates(torch, critic_card_max[offset:offset + rows], widths, width)
                card_max_mean = _candidate_mean(torch, maxima.reshape(len(group), width, -1), mask, sizes)
                critic_input = critic_input + gemm(card_max_mean, critic_card_max_w)
            if critic_features:
                feature_rows = _padded_candidates(torch, pack[0][offset:offset + rows], widths, width)
                feature_mean, feature_max = _candidate_feature_summaries(
                    torch, feature_rows.reshape(len(group), width, -1), mask, sizes)
                del feature_rows
                critic_input = critic_input + gemm(feature_mean, params["critic_feature_mean_w"])
                critic_input = critic_input + gemm(feature_max, params["critic_feature_max_w"])
                del feature_mean, feature_max
            if compiler is None:
                value_state = _critic_mlp(critic_input, critic_residual, critic_bias, torch=torch, gemm=gemm)
            else:
                value_state = compiler.critic(critic_input, critic_residual, critic_bias)
        if side is not None and phase in context_branches:
            side_rows = _padded_candidates(torch, side[side_offset:side_offset + rows], widths, width)
            states = _context_hidden(torch, params, states, side_rows, context_branches[phase],
                                     len(group), width, mask=mask, sizes=sizes, gemm=gemm)
            side_offset += rows
        yield phase, width, group, states, ids, mask, sizes, value_state, widths
        offset += rows
        state_offset += state_count


def _chunk_loss(torch, params, chunk, loss_groups, tensor, settings, depth, timing, fixed, gemm,
                trunk, readout, step_count, actor_total, activity, ratios, loss_parts, critic_count, kl_rows,
                compiler=None, dual_rows=None):
    loss = None
    for phase, width, group, states, ids, mask, sizes, value_state, widths in _chunk_predictions(
            torch, params, chunk, loss_groups, tensor, depth, timing, fixed, gemm, trunk, compiler):
        with readout():
            # DML supports matrix-matrix multiplication; avoid addmv.
            residual = (states @ params["heads"][phase][:, None]).squeeze(1)
            part = _group_loss(torch, params, group, width, phase, states, residual,
                               tensor, settings, step_count, actor_total, activity, timing,
                               fixed=fixed, ids=ids, mask=mask, sizes=sizes, value_state=value_state,
                               widths=widths, ratios=ratios, critic_count=critic_count, kl_rows=kl_rows,
                               dual_rows=dual_rows)
        loss = part if loss is None else loss + part
    if loss_parts is not None:
        loss_parts.append(loss.detach())
    return loss


class _CompiledBackwardError(RuntimeError):
    pass


@dataclass
class _FP16LossScaler:
    # Adam consumes unscaled gradients directly and only changes the loss
    # scale on overflow. Keeping it on the host avoids GradScaler.get_scale's sync.
    value: float = 65536.0

    def get_scale(self):
        return self.value

    def scale(self, loss):
        return loss * self.value

    def backoff(self):
        self.value = max(1.0, 0.5 * self.value)


def _gradient_attempt(torch, params, steps, tensor, settings, depth, option_batch, timing, fixed,
                      gemm, trunk, readout, batched_loss, padding_waste, ratios, scaler, loss_parts,
                      kl_rows=None, compiler=None, attempt_dual_rows=None):
    actor_total = max(sum(len(step.prior) > 1 for step in steps), 1)
    critic_count = core._critic_count(steps)
    bimodal = settings.get("bimodal")
    if bimodal is not None and (bimodal.fail_head_coef or bimodal.cond_value_coef):
        settings = dict(settings, critic_subset_counts=core._critic_subset_counts(steps))
    activity = [[] for _ in core.KINDS]
    finite = []
    directml = next(iter(params.values())).device.type == "privateuseone"
    for chunk, loss_groups in _microbatches(steps, option_batch, batched_loss, padding_waste, directml):
        forward_start = perf_counter_ns() if timing is not None else 0
        compiled_before = compiler.compiled_calls if compiler is not None else 0
        dual_rows = [] if attempt_dual_rows is not None else None
        loss = _chunk_loss(torch, params, chunk, loss_groups, tensor, settings, depth, timing, fixed,
                           gemm, trunk, readout, len(steps), actor_total, activity, ratios, loss_parts,
                           critic_count, kl_rows, compiler, dual_rows)
        finite.append(torch.isfinite(loss.detach()).to(dtype=loss.dtype))
        if timing is not None:
            backward_start = _record_phase(timing, "forward_loss_host_ns", forward_start)
        # Backprop uses saved AMP operands for wide GEMMs. Keep FP32 readout
        # derivatives on IEEE math as well.
        with readout():
            try:
                (loss if scaler is None else scaler.scale(loss)).backward()
            except (RuntimeError, ImportError, OSError, TypeError) as error:
                if compiler is None or compiler.compiled_calls == compiled_before:
                    raise
                oom = _compile_oom(torch, error)
                if oom is error:
                    raise
                if oom is not None:
                    raise oom from error
                raise _CompiledBackwardError(type(error).__name__) from error
        del loss
        if timing is not None:
            _record_phase(timing, "backward_host_ns", backward_start)
            timing["candidate_chunks"] += 1
            timing["candidate_groups"] += len(loss_groups)
            timing["candidate_rows"] += sum(width * len(group) for _, width, group in chunk)
        if dual_rows:
            rows = dual_rows[0] if len(dual_rows) == 1 else torch.cat(dual_rows, dim=0)
            attempt_dual_rows.append(rows.detach().contiguous().clone())
            del rows, dual_rows
    return activity, finite


def _option_budget(budget, params, steps, depth, option_batch, extra_bytes,
                   batched_loss=False, padding_waste=0.35, amp_active=False):
    requested = option_batch or budget.default_options
    if not steps:
        return requested
    hidden = params["trunk_b"].numel()
    token = params["token_w"].shape[1]
    card_tokens = max(step.pack[1].shape[1] for step in steps)
    item_width = sum(params[name].shape[1] for name in ("obs_item_w", "critic_item_w") if name in params)
    shared_phases = deep._shared_phases(params)
    widths = [len(step.prior) for step in steps]
    context = params.get("ctx_up")
    turn_context = context is not None and len(context) == 3
    context_width = int(context.shape[1]) if context is not None else 0
    critic_card_max = "critic_card_max_w" in params
    feature_mean_w = params.get("critic_feature_mean_w")
    feature_budget = {}
    if feature_mean_w is not None:
        state_bytes = feature_mean_w.element_size()
        feature_width, critic_width = feature_mean_w.shape
        feature_budget = dict(critic_features=True, feature_width=feature_width, critic_width=critic_width,
                              dtype_bytes=state_bytes, compute_bytes=2 if amp_active else state_bytes)

    def estimate(options):
        peak = 0
        for chunk, losses in _microbatches(steps, options, batched_loss, padding_waste, False):
            trunk_rows = sum(len(group) * (1 if phase in shared_phases else width)
                             for phase, width, group in chunk)
            padded_rows = sum(width * len(group) for _, width, buckets in losses for _, group in buckets)
            card_rows = sum(len(step.pack[1]) for _, _, group in chunk for step in group)
            item_rows = sum(len(step.pack[7]) for phase, _, group in chunk if phase != core._DECK_PHASE
                            for step in group) if item_width else 0
            peak = max(peak, budget.estimate_row_working_set(
                trunk_rows=trunk_rows, padded_option_rows=padded_rows, card_rows=card_rows,
                card_tokens=card_tokens, visible_item_rows=item_rows, hidden=hidden, token=token,
                item_width=item_width, depth=depth, turn_context=turn_context, context_width=context_width,
                item_gate="obs_item_gate_w" in params, critic_card_max=critic_card_max,
                decision_rows=sum(len(group) for _, _, group in chunk), **feature_budget))
        return peak

    return budget.admit_estimated_options(min(requested, sum(widths)), max(widths), estimate, extra_bytes)


def _gradients(torch, params, steps, tensor, settings, depth, option_batch, timing=None, *,
               fixed=None, budget=None, extra_bytes=0, gemm=_matmul, trunk=_residual_trunk,
               gemm_scope=nullcontext, readout=nullcontext, batched_loss=None, padding_waste=0.35, ratio_report=None,
               scaler=None, loss_parts=None, kl=None, compiler=None, dual_report=None, dual_device_rows=None,
               grad_norm=None, amp_active=False):
    """Accumulate the entire logical minibatch before advancing any Adam clock."""
    sample = next(iter(params.values()))
    device = sample.device
    if batched_loss is None:
        batched_loss = (device.type == "cuda" or (fixed is not None and device.type == "privateuseone")
                        or os.environ.get("UMA_PPO_BATCHED_LOSS") == "1")
    for weight in params.values():
        weight.grad = None
    working_options = option_batch
    if budget is not None:
        working_options = _option_budget(
            budget, params, steps, depth, option_batch, extra_bytes, batched_loss, padding_waste, amp_active)
    isolated = core._isolated_readouts(settings)
    full_precision = sample.dtype == torch.float64 and settings.get("aux_fp64")
    ratio_metrics = None
    while True:
        ratios = [] if ratio_report is not None and ratio_metrics is None else None
        kl_rows = [] if kl is not None else None
        attempt_losses = [] if loss_parts is not None else None
        attempt_dual_rows = [] if dual_device_rows is not None or dual_report is not None else None
        attempt_timing = timing.copy() if timing is not None else None
        activity = finite = None
        smaller = working_options
        release_compile = False
        clear_cache = budget is not None
        try:
            with gemm_scope():
                activity, finite = _gradient_attempt(
                    torch, params, steps, tensor, settings, depth, working_options, attempt_timing, fixed,
                    gemm, trunk, readout, batched_loss, padding_waste, ratios, scaler, attempt_losses, kl_rows,
                    compiler, attempt_dual_rows)
            if ratios is not None:
                ratio_metrics = _ratio_metrics(torch, ratios)
            active, finite_gradients, global_norm, kl_sum = _gradient_status(
                torch, params, tensor, activity, finite, kl_rows, attempt_timing, scaler,
                compute_grad_norm=grad_norm is not None, isolated=isolated, full_precision=full_precision)
        except torch.OutOfMemoryError:
            ratio_metrics = None
            if attempt_dual_rows is not None:
                attempt_dual_rows.clear()
            release_compile = compiler is not None and (not compiler.disabled or bool(compiler.wrappers))
            if budget is not None or release_compile:
                current = working_options or sum(len(step.prior) for step in steps)
                shrink = (budget if budget is not None else cuda_budget.CudaMemoryBudget).shrink_on_oom
                smaller = shrink(current, max(len(step.prior) for step in steps))
                if working_options is None and smaller == current:
                    smaller = None
            if smaller == working_options and not release_compile:
                raise
            if release_compile:
                compiler.disable("oom")
            clear_cache |= device.type == "cuda"
        except _CompiledBackwardError as error:
            ratio_metrics = None
            if attempt_dual_rows is not None:
                attempt_dual_rows.clear()
            compiler.disable(f"compile_error:{error}")
            release_compile = True
            clear_cache |= device.type == "cuda"
        else:
            if finite_gradients:
                break
            if attempt_dual_rows is not None:
                attempt_dual_rows.clear()
            if scaler is None or scaler.get_scale() <= 1:
                raise ValueError("nonfinite Torch PPO gradient")
            scaler.backoff()
            smaller = working_options
        # The failed attempt's traceback and graph have left scope.
        for weight in params.values():
            weight.grad = None
        del ratios, attempt_losses, kl_rows, activity, finite, attempt_dual_rows
        if release_compile:
            compiler.close(empty_cache=False)
        if clear_cache:
            torch.cuda.empty_cache()
        working_options = smaller
    if timing is not None:
        timing.update(attempt_timing)
        timing["minibatches"] += 1
    if loss_parts is not None:
        loss_parts.extend(attempt_losses)
    if ratio_report is not None:
        ratio_report.update(ratio_metrics)
    if kl_rows:
        count = sum(len(step.prior) > 1 for step in steps)
        kl[:] = (kl_sum * count, count)
    if grad_norm is not None:
        grad_norm[:] = (global_norm,)
    if attempt_dual_rows:
        if dual_device_rows is not None:
            dual_device_rows.extend(attempt_dual_rows)
        else:
            dual_report.extend(torch.cat(attempt_dual_rows, dim=0).cpu().numpy())
    return active


def _gradient_status(torch, params, tensor, activity, finite, kl_rows, timing, scaler, *,
                     compute_grad_norm, isolated=(), full_precision=False):
    scale = scaler.get_scale() if scaler is not None else None
    all_grads = {}
    for name, weight in params.items():
        if weight.grad is None:
            weight.grad = torch.zeros_like(weight)
        elif scale is not None:
            weight.grad.div_(scale)
        all_grads[name] = weight.grad
    sample = next(iter(params.values()), None)
    zero = tensor(0.0) if sample is None else sample.new_zeros(())
    dtype = torch.float64 if full_precision else torch.float32
    if zero.device.type == "privateuseone":
        zero = zero.to(dtype)
        grad_finite, global_norm = _directml_gradient_stats(
            torch, all_grads, zero, compute_grad_norm, isolated)
    else:
        groups = {}
        for name, grad in all_grads.items():
            if grad.numel():
                groups.setdefault((grad.device, grad.dtype), []).append((name, grad))
        norms, clip_norms = [], []
        for (_, grad_dtype), group in groups.items():
            names, grads = zip(*group)
            # FP32/BF16 values can overflow the squared sum even when their
            # L2 norm fits. Request wide accumulation in the foreach kernel.
            norm_dtype = torch.float32 if grad_dtype == torch.float16 else torch.float64
            group_norms = torch._foreach_norm(grads, 2.0, dtype=norm_dtype)
            norms.extend(group_norms)
            if compute_grad_norm:
                clip_norms.extend(norm for name, norm in zip(names, group_norms) if name not in isolated)
        if any(norm.dtype == torch.float64 for norm in norms):
            dtype = torch.float64
        zero = zero.to(dtype)
        norm_vec = torch.stack([norm.to(device=zero.device, dtype=dtype) for norm in norms]) if norms else None
        grad_finite = torch.isfinite(norm_vec).all() if norm_vec is not None else zero + 1
        global_norm = zero
        if clip_norms:
            clip_norm_vec = norm_vec if len(clip_norms) == len(norms) else torch.stack(
                [norm.to(device=zero.device, dtype=dtype) for norm in clip_norms])
            global_norm = torch.linalg.vector_norm(clip_norm_vec)

    flags = [torch.stack(rows).sum().to(dtype) if rows else zero for rows in activity]
    loss_finite = torch.stack(finite).eq(1).all() if finite else zero + 1
    kl_sum = torch.stack(kl_rows).sum(dtype=dtype) if kl_rows else zero
    packed = torch.stack([*flags, loss_finite.to(dtype), grad_finite.to(dtype), global_norm, kl_sum])
    if timing is not None:
        sync_start = perf_counter_ns()
    check = packed.detach().cpu().numpy()
    if timing is not None:
        _record_phase(timing, "finite_activity_sync_host_ns", sync_start)
    loss_finite, grad_finite, global_norm, kl_sum = check[len(core.KINDS):]
    if loss_finite != 1:
        raise ValueError("nonfinite Torch PPO loss")
    return check[:len(core.KINDS)] > 0, grad_finite == 1, float(global_norm), float(kl_sum)


def _directml_gradient_stats(torch, grads, zero, compute_grad_norm, isolated):
    # Keep DirectML on its supported operators and bound intermediate allocations.
    finite = []
    squared = zero.clone()
    for name, grad in grads.items():
        clip = compute_grad_norm and name not in isolated
        for block in grad.view(-1).split((1 if clip else 4) * 1024 ** 2):
            finite.append(torch.isfinite(block).all())
            if clip:
                squared.add_(block.to(zero.dtype).square().sum())
    return torch.stack(finite).all() if finite else zero + 1, squared.sqrt()


def _policy_predictions(torch, group, width, residual, tensor, fixed, ids, mask, widths):
    logits = residual.reshape(len(group), width)
    if fixed is None:
        prior = tensor(np.concatenate([s.prior for s in group]))[:, None]
        prior = _padded_candidates(torch, prior, widths, width).reshape(len(group), width)
        policy_rows = None
    else:
        policy_rows = _padded_candidates(
            torch, fixed.gather("policy", ids), widths, width).reshape(len(group), width, 2)
        prior = policy_rows[:, :, 0]
    logits = logits + prior
    valid = None if mask is None else mask != 0
    if valid is not None:
        logits = torch.where(valid, logits, torch.full_like(logits, -1e30))
        # Exclude invalid slots even if a legal score is smaller than the
        # archived sentinel. Keep the sentinel on returned logits and logs.
        normalized_logits = torch.where(valid, logits, torch.full_like(logits, -math.inf))
    else:
        normalized_logits = logits
    if logits.device.type == "privateuseone":
        # DirectML does not require a fused log-softmax backward operator.
        shifted = normalized_logits - normalized_logits.detach().max(dim=1, keepdim=True).values
        log_probs = shifted - shifted.exp().sum(dim=1, keepdim=True).log()
    else:
        log_probs = torch.nn.functional.log_softmax(normalized_logits, dim=1)
    if valid is not None:
        log_probs = torch.where(valid, log_probs, logits)
    return logits, log_probs, policy_rows, valid


def _critic_values(torch, params, group, width, hidden, mask, sizes, value_state):
    if value_state is None:
        value_state = _candidate_mean(torch, hidden.reshape(len(group), width, -1), mask, sizes)
    return (value_state @ params["value_w"][:, None]).squeeze(1) + params["value_bias"][0], value_state


def _critic_readout(params, features, prefix):
    return (features @ params[prefix + "_w"][:, None]).squeeze(1) + params[prefix + "_b"][0]


def _split_critic_features(torch, params, phase, width, group, tensor, fixed, gemm):
    ids = None if fixed is None else fixed.ids(group)
    cards = (_packed_field(group, 1, tensor) if fixed is None else fixed.gather(1, ids))
    index = route = None
    compact = core._joined_card_indices(group)
    if compact is not None:
        if cards.device.type == "privateuseone":
            route = tensor(compact[:, None] == np.arange(len(cards)))
        else:
            index = (torch.as_tensor(compact, dtype=torch.int64, device=cards.device)
                     if fixed is None else fixed.device_indices(compact))
    card_rows = _route_critic_cards(torch, cards.mean(dim=1), index, route)
    card_state = card_rows.reshape(len(group), width, -1).mean(dim=1)
    critic_input = gemm(card_state, params["critic_card_w"]) + params["critic_phase_b"][phase]
    if phase != core._DECK_PHASE:
        _, context = _visible_contexts(torch, params, group, tensor, fixed=fixed, ids=ids,
                                       gemm=gemm, critic_only=True)
        critic_input = critic_input + context
    if "critic_card_max_w" in params:
        card_max = _route_critic_cards(torch, torch.amax(cards, dim=1), index, route)
        card_max_mean = card_max.reshape(len(group), width, -1).mean(dim=1)
        critic_input = critic_input + gemm(card_max_mean, params["critic_card_max_w"])
    if "critic_feature_mean_w" in params:
        features = _packed_field(group, 0, tensor) if fixed is None else fixed.gather(0, ids)
        feature_mean, feature_max = _candidate_feature_summaries(
            torch, features.reshape(len(group), width, -1), None, None)
        del features
        critic_input = critic_input + gemm(feature_mean, params["critic_feature_mean_w"])
        critic_input = critic_input + gemm(feature_max, params["critic_feature_max_w"])
    return _critic_mlp(critic_input, params.get("critic_residual_w"), params.get("critic_residual_b"),
                       torch=torch, gemm=gemm)


def _critic_chunk_features(torch, params, chunk, tensor, depth, fixed, gemm):
    if "critic_global_w" in params:
        for phase, width, group in chunk:
            yield group, _split_critic_features(torch, params, phase, width, group, tensor, fixed, gemm)
        return
    for _, width, group, states, *_ in _chunk_predictions(
            torch, params, chunk, _loss_groups(chunk, False), tensor, depth, None, fixed, gemm, _residual_trunk):
        yield group, states.reshape(len(group), width, -1).mean(dim=1)


def _post_update_critic_metrics(torch, params, steps, tensor, settings, depth, option_batch, *,
                                fixed=None, budget=None, readout=nullcontext):
    """Reduce critic readouts in bounded chunks, keeping only totals on device."""
    bimodal, popart = settings.get("bimodal"), settings.get("popart_state")
    report = (core._BimodalReport(bimodal, steps, settings["value_loss_type"], settings["huber_delta"])
              if bimodal is not None else None)
    critic_count = core._critic_count(steps)
    steps = [step for step in steps if step.critic_weight and (popart is not None or step.bimodal_supervise)]
    if budget is not None and steps:
        option_batch = _option_budget(budget, params, steps, depth, option_batch, 0)
    raw_abs = 0.0
    sums = None
    with torch.no_grad(), readout():
        if report is not None:
            bins = tensor(range(10))
        for chunk in _groups(steps, option_batch):
            for group, features in _critic_chunk_features(torch, params, chunk, tensor, depth, fixed, _matmul):
                v_old = (features @ params["value_w"][:, None]).squeeze(1) + params["value_bias"][0]
                target = tensor([step.target for step in group])
                weight = tensor([step.critic_weight for step in group])
                raw_old = popart.denormalize(v_old) if popart is not None else v_old
                if popart is not None:
                    raw_abs = raw_abs + (weight * (raw_old - target).abs()).sum()
                if report is None:
                    continue
                fail_logit = _critic_readout(params, features, "fail")
                p_fail = fail_logit.sigmoid()
                v_ok = _critic_readout(params, features, "v_ok")
                v_fail = _critic_readout(params, features, "v_fail")
                mixture = (1.0 - p_fail) * v_ok + p_fail * v_fail
                y = tensor([step.real_failure for step in group])
                supervised = tensor([step.bimodal_supervise for step in group])
                ok, fail = supervised * (1.0 - y), supervised * y
                signed = (1.0 - 2.0 * y) * fail_logit
                bce = signed.clamp_min(0) + (-signed.abs()).exp().log1p()
                error = p_fail - y
                old_error, mix_error = raw_old - target, mixture - target
                totals = dict(bce=(supervised * weight * bce).sum(),
                              brier=(supervised * weight * error.square()).sum(),
                              p_fail=(supervised * weight * p_fail).sum(),
                              old_abs=(supervised * old_error.abs()).sum(),
                              old_bias=(supervised * old_error).sum(),
                              old_ok_abs=(ok * old_error.abs()).sum(),
                              mixture_abs=(supervised * mix_error.abs()).sum(),
                              mixture_bias=(supervised * mix_error).sum(),
                              ok_abs=(ok * (v_ok - target).abs()).sum(),
                              fail_abs=(fail * (v_fail - target).abs()).sum())
                bin_ids = (p_fail * 10).floor().clamp_max(9)
                calibration = ((bin_ids[:, None] == bins) * (supervised * error)[:, None]).sum(dim=0)
                packed = torch.cat((torch.stack(tuple(totals.values())), calibration))
                sums = packed if sums is None else sums + packed
    metrics = {}
    if report is not None:
        if sums is not None:
            packed = sums.tolist()
            for name, value in zip(totals, packed):
                setattr(report, name, value)
            report.calibration_error = packed[len(totals):]
        metrics["bimodal_critic"] = report.metrics()
    if popart is not None:
        metrics["raw_value_mae"] = float(raw_abs) / critic_count
    return metrics


def _blend_critic(params, features, v_old, bimodal, *, truncated=None):
    # The caller disables autocast/TF32 for readouts. CUDA uses FP32 features
    # and weights here. The CPU adapter keeps the full FP64 path.
    if bimodal is None or not bimodal.alpha:
        return v_old
    if features.device.type == "cuda":
        features = features.float()
    p_fail = _critic_readout(params, features, "fail").sigmoid()
    v_ok = _critic_readout(params, features, "v_ok")
    v_fail = _critic_readout(params, features, "v_fail")
    mixture = (1.0 - p_fail) * v_ok + p_fail * v_fail
    if truncated is not None:
        mixture = mixture.where(~truncated, mixture.detach())
    return (1.0 - bimodal.alpha) * v_old + bimodal.alpha * mixture


def _bimodal_aux_loss(torch, params, features, group, targets, tensor, settings):
    bimodal = settings["bimodal"]
    features = features.detach() if bimodal.detach_trunk else features
    if features.device.type == "cuda":
        features = features.float()
    weights = tensor([step.critic_weight if step.bimodal_supervise else 0.0 for step in group])
    failed = tensor([step.real_failure for step in group]) > 0
    supervised = weights > 0
    counts = settings.get("critic_subset_counts")
    if counts is None:
        counts = core._critic_subset_counts(group)
    loss = 0.0
    if bimodal.fail_head_coef:
        logits = _critic_readout(params, features, "fail")
        signed = torch.where(failed, -logits, logits)
        signed = torch.where(supervised, signed, 0.0)
        errors = torch.nn.functional.softplus(signed, threshold=40.0)
        loss = bimodal.fail_head_coef * (errors * weights).sum() / max(sum(counts), 1)
    if bimodal.cond_value_coef:
        for prefix, mask, count in zip(("v_ok", "v_fail"), (~failed, failed), counts):
            readout = _critic_readout(params, features, prefix)
            mask = mask & supervised
            label = torch.where(mask, targets, readout.detach())
            errors = _value_losses(torch, readout, label, settings["value_loss_type"],
                                   settings["huber_delta"], full_precision=True)
            loss = loss + bimodal.cond_value_coef * errors.sum() / max(count, 1)
    return loss


def _value_losses(torch, values, targets, loss_type, delta, *, full_precision=False):
    if loss_type == "huber":
        if not full_precision:
            values, targets = values.float(), targets.float()
        if values.device.type != "privateuseone":
            return torch.nn.functional.huber_loss(values, targets, reduction="none", delta=delta)
        # DirectML uses the same objective through elementary operators.
        error = (values - targets).abs()
        quadratic = error.clamp(max=delta)
        return 0.5 * quadratic.square() + delta * (error - quadratic)
    return 0.5 * (values - targets).square()


def _aux_loss(torch, params, group, actor_state, value_state, tensor, settings,
              step_count, critic_count, critic_weights, fixed_loss):
    if fixed_loss is None:
        aux_mask = tensor([s.aux_supervise for s in group])[:, None]
        zeros = np.zeros(params["aux_w"].shape[1])
        aux_y = tensor(np.stack([s.aux_target if s.aux_supervise else zeros for s in group]))
    else:
        aux_mask, aux_y = fixed_loss[:, 5:6], fixed_loss[:, 6:]
    aux_dtype = torch.float32 if settings.get("aux_fp32") else actor_state.dtype
    amp_off = (torch.autocast(actor_state.device.type, enabled=False)
               if actor_state.device.type in ("cpu", "cuda") else nullcontext())
    with amp_off:
        aux_y, supervised = aux_y.to(aux_dtype), aux_mask != 0
        actor_aux = actor_state.to(aux_dtype) @ params["aux_w"].to(aux_dtype) + params["aux_b"].to(aux_dtype)
        critic_aux = value_state.to(aux_dtype) @ params["critic_aux_w"].to(aux_dtype) + params["critic_aux_b"].to(aux_dtype)
        actor_error = torch.where(supervised, actor_aux - aux_y, 0.0).square().mean(dim=1).sum()
        critic_errors = torch.where(supervised, critic_aux - aux_y, 0.0).square().mean(dim=1)
    coef = settings.get("aux_coef", 0.1)
    if critic_weights is None and critic_count == step_count:
        return coef * 0.5 * (actor_error + critic_errors.sum()) / step_count
    if critic_weights is not None:
        critic_errors = critic_errors * critic_weights.to(aux_dtype)
    return coef * 0.5 * (actor_error / step_count + critic_errors.sum() / critic_count)


def _collected_aux_loss(torch, params, steps, tensor, settings, depth, option_batch, fixed, budget,
                        gemm, readout, padding_waste, amp_active=False):
    # Collected behavior carries policy/value outputs, but no auxiliary predictions.
    supervised = [step for step in steps if step.aux_supervise]
    step_count, critic_count = len(steps), core._critic_count(steps)
    directml = next(iter(params.values())).device.type == "privateuseone"
    if budget is not None:
        option_batch = _option_budget(budget, params, supervised, depth, option_batch, 0, True, padding_waste, amp_active)
    with torch.no_grad():
        loss = tensor(0.0)
        for chunk, groups in _microbatches(supervised, option_batch, True, padding_waste, directml):
            for _, width, group, hidden, ids, mask, sizes, value_state, _ in _chunk_predictions(
                    torch, params, chunk, groups, tensor, depth, None, fixed, gemm, _residual_trunk):
                with readout():
                    actor_state = _candidate_mean(torch, hidden.reshape(len(group), width, -1), mask, sizes)
                    rows = fixed._take(fixed.loss, ids, logical_field="loss")
                    weights = rows[:, 4] if any(step.critic_weight != 1.0 for step in group) else None
                    loss += _aux_loss(torch, params, group, actor_state,
                                      actor_state if value_state is None else value_state,
                                      tensor, settings, step_count, critic_count, weights, rows)
        return float(loss.item())


def _policy_surrogate(torch, log_ratio, advantages, clip, dual_clip):
    if dual_clip is not None and log_ratio.dtype != torch.float64:
        log_ratio, advantages = log_ratio.float(), advantages.float()
    negative = advantages < 0
    clipped = ((advantages > 0) & (log_ratio > math.log1p(clip))) | (
        negative & (log_ratio < math.log1p(-clip)))
    dual_clipped = negative & (log_ratio > math.log(dual_clip)) if dual_clip is not None else None
    # Mask before exp so the stopped branches have finite forward and backward.
    stopped = clipped | (advantages == 0)
    if dual_clipped is not None:
        stopped = stopped | dual_clipped
    safe_ratio = torch.where(stopped, torch.zeros_like(log_ratio), log_ratio).exp()
    if dual_clipped is None:
        bound = torch.where(advantages > 0, 1 + clip, 1 - clip)
        return torch.where(clipped, -bound * advantages, -safe_ratio * advantages), stopped, None
    clipped_loss = torch.where(negative, -(1 - clip) * advantages, -(1 + clip) * advantages)
    policy = torch.where(clipped, clipped_loss, -safe_ratio * advantages)
    return torch.where(dual_clipped, -dual_clip * advantages, policy), stopped, dual_clipped


def _group_loss(torch, params, group, width, phase, hidden, residual, tensor,
                settings, step_count, actor_total, activity, timing=None, *, fixed=None, ids=None,
                mask=None, sizes=None, value_state=None, widths=None, ratios=None, critic_count=None,
                kl_rows=None, dual_rows=None):
    if widths is None:
        widths = ((width, len(group)),)
    if timing is not None:
        pack_start = perf_counter_ns()
    logits, log_probs, policy_rows, valid = _policy_predictions(
        torch, group, width, residual, tensor, fixed, ids, mask, widths)
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    values, value_state = _critic_values(torch, params, group, width, hidden, mask, sizes, value_state)
    bimodal = settings.get("bimodal")
    truncated = (tensor([step.truncated for step in group]) > 0
                 if bimodal is not None and bimodal.alpha and any(step.truncated for step in group) else None)
    values = _blend_critic(params, value_state, values, bimodal, truncated=truncated)
    if timing is not None:
        pack_start = perf_counter_ns()
    fixed_loss = None
    if fixed is None:
        targets = tensor([s.target for s in group])
    else:
        fixed_loss = fixed._take(fixed.loss, ids, logical_field="loss")
        targets = fixed_loss[:, 0]
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    if critic_count is None:
        critic_count = core._critic_count(group) if len(group) == step_count else step_count
    raw_targets = targets
    critic_weights = None
    popart_state = settings.get("popart_state")
    if popart_state is not None:
        targets = popart_state.normalize(targets)
    if any(s.critic_weight != 1.0 for s in group):
        critic_weights = (tensor([s.critic_weight for s in group]) if fixed is None else fixed_loss[:, 4])
        # Mask supervised rows before evaluating either value objective.
        targets = torch.where(critic_weights != 0, targets, values.detach())
    value_type = settings.get("value_loss_type", "mse")
    value_clip = settings.get("value_clip")
    exact_aux = values.dtype == torch.float64 and settings.get("aux_fp64")
    full_precision = exact_aux or popart_state is not None or (bimodal is not None and bimodal.alpha > 0.0)
    if value_type == "mse" and value_clip is None and critic_weights is None:
        loss = settings["value_coef"] * 0.5 * ((values - targets) ** 2).sum() / critic_count
    else:
        old_values = None
        if value_clip is not None:
            old_values = (tensor([s.old_value for s in group]) if fixed is None else fixed_loss[:, 3])
            if popart_state is not None:
                old_values = popart_state.normalize(old_values)
                value_clip /= popart_state.sigma
            if critic_weights is not None:
                old_values = torch.where(critic_weights != 0, old_values, values.detach())
        if value_type == "huber" and not full_precision:
            values, targets = values.float(), targets.float()
            if old_values is not None:
                old_values = old_values.float()
        delta = settings.get("huber_delta", 1.0)
        value_losses = _value_losses(torch, values, targets, value_type, delta, full_precision=full_precision)
        if old_values is not None:
            clipped_values = old_values + (values - old_values).clamp(-value_clip, value_clip)
            clipped_losses = _value_losses(torch, clipped_values, targets, value_type, delta,
                                           full_precision=full_precision)
            value_losses = torch.maximum(value_losses, clipped_losses)
        if critic_weights is not None:
            value_losses = value_losses * critic_weights.to(value_losses.dtype)
        loss = settings["value_coef"] * value_losses.sum() / critic_count
    if bimodal is not None and (bimodal.fail_head_coef or bimodal.cond_value_coef):
        loss = loss + _bimodal_aux_loss(torch, params, value_state, group, raw_targets, tensor, settings)
    if settings.get("aux_coef", 0.1) and "aux_w" in params and any(s.aux_supervise for s in group):
        actor_state = _candidate_mean(torch, hidden.reshape(len(group), width, -1), mask, sizes)
        loss = loss + _aux_loss(torch, params, group, actor_state, value_state, tensor, settings,
                                step_count, critic_count, critic_weights, fixed_loss)
    if width > 1 or ratios is not None:
        actor_mask = None if sizes is None else sizes > 1
        probs = log_probs.exp()
        if valid is not None:
            probs = torch.where(valid, probs, torch.zeros_like(probs))
            log_probs = torch.where(valid, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * log_probs).sum(dim=1)
        if actor_mask is not None:
            entropy = torch.where(actor_mask, entropy, 0.0)
        if timing is not None:
            pack_start = perf_counter_ns()
        if fixed is None:
            mask = np.zeros((len(group), width))
            mask[np.arange(len(group)), [s.selected for s in group]] = 1
            selected = tensor(mask)
            advantages = tensor([s.advantage for s in group])
            old_logp = tensor([s.old_log_probs[s.selected] for s in group])
        else:
            selected = policy_rows[:, :, 1]
            advantages, old_logp = fixed_loss[:, 1], fixed_loss[:, 2]
        if timing is not None:
            _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
        log_ratio = (log_probs * selected).sum(dim=1) - old_logp
        if kl_rows is not None and width > 1:
            with torch.no_grad():
                # Saturate only extreme positive ratios to keep FP32 telemetry
                # finite even when a clipped actor would tolerate the ratio.
                log_delta = log_ratio.detach()
                if not exact_aux:
                    log_delta = log_delta.float()
                log_delta = log_delta.clamp(max=core._KL_LOG_RATIO_LIMIT)
                if log_delta.device.type == "privateuseone":
                    kl = log_delta.exp() - 1.0 - log_delta
                else:
                    kl = torch.expm1(log_delta) - log_delta
                kl = kl.clamp_min(0.0)
                if actor_mask is not None:
                    kl = torch.where(actor_mask, kl, 0.0)
                kl_rows.append((kl / actor_total).sum())
        if ratios is not None:
            with torch.no_grad():
                action = tensor([step.selected for step in group])
                expected = tensor(np.arange(width)) == action[:, None]
                invalid = ((selected != expected).any(dim=1) | (selected.sum(dim=1) != 1))
                if valid is not None:
                    lengths = tensor([len(step.prior) for step in group])
                    invalid = invalid | (valid != (tensor(np.arange(width)) < lengths[:, None])).any(dim=1)
                    invalid = invalid | (expected & ~valid).any(dim=1)
                nonfinite = ~torch.isfinite(values) | ~torch.isfinite(logits).all(dim=1)
                nonfinite = nonfinite | ~torch.isfinite(log_probs).all(dim=1)
                ratios.append(torch.stack((log_ratio.detach(), invalid.to(values.dtype),
                                           nonfinite.to(values.dtype)), dim=1))
    if width > 1:
        clip = settings["clip"]
        phase_ent = settings.get("phase_ent")
        phase_coef = settings["entropy_coef"] if phase_ent is None else phase_ent[phase]
        dual_clip = settings.get("dual_clip")
        if dual_clip is not None and actor_mask is not None:
            advantages = torch.where(actor_mask, advantages, 0.0)
        policy, stopped, dual_clipped = _policy_surrogate(torch, log_ratio, advantages, clip, dual_clip)
        if actor_mask is not None:
            policy = torch.where(actor_mask, policy, 0.0)
        loss = loss + (policy - phase_coef * entropy).sum() / actor_total
        # Match core._batch's actual derivative activity, even if individual
        # decisions cancel, have zero advantages, or every sample is clipped.
        with torch.no_grad():
            slope = torch.where(stopped, torch.zeros_like(policy), policy)
            derivative = (-slope[:, None] * probs + slope[:, None] * selected
                          + phase_coef * probs * (log_probs + entropy[:, None]))
            if actor_mask is not None:
                derivative = torch.where(actor_mask[:, None], derivative, 0.0)
            activity[phase].append((derivative.abs().sum() > 0).to(dtype=loss.dtype))
            if dual_rows is not None:
                start = 0
                for actual, count in widths:
                    span = slice(start, start + count)
                    if actual > 1:
                        log_delta = log_ratio[span].detach()
                        negative = (advantages[span] < 0).to(log_delta.dtype)
                        clipped = (torch.zeros_like(log_delta) if dual_clipped is None
                                   else dual_clipped[span].to(log_delta.dtype))
                        dual_rows.append(torch.stack((log_delta, negative, clipped), dim=1))
                    start += count
    return loss


def _ratio_metrics(torch, rows):
    if not rows:
        return dict(nonfinite_count=0, mean_ratio=1.0, p99_abs_log_ratio=0.0, approx_kl=0.0, samples=0)
    log_ratio, invalid, nonfinite = torch.cat(rows).detach().cpu().numpy().T
    if invalid.any():
        raise ValueError("PPO action_index does not match the valid-option mask")
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = np.exp(log_ratio)
        kl = np.expm1(log_ratio) - log_ratio
    count = int(np.count_nonzero(~np.isfinite(ratio) | ~np.isfinite(kl) | (nonfinite != 0)))
    if count:
        raise ValueError(f"nonfinite Torch PPO pre-update ratio check: {count} decisions")
    return dict(nonfinite_count=count, mean_ratio=float((ratio.astype(np.float64) / len(ratio)).sum()),
                p99_abs_log_ratio=float(np.quantile(np.abs(log_ratio), 0.99)),
                approx_kl=float((kl.astype(np.float64) / len(kl)).sum()), samples=len(log_ratio))


def _audit_mode(device, reused_steps):
    mode = os.environ.get("UMA_PPO_AUDIT_MODE")
    if mode is not None and mode not in {"strict_cpu64", "legacy", "gpu", "hybrid"}:
        raise ValueError("UMA_PPO_AUDIT_MODE must be strict_cpu64, legacy, gpu, or hybrid")
    if mode in {"strict_cpu64", "legacy"}:
        return mode
    if device != "cuda" or not reused_steps:
        return "strict_cpu64"
    return mode or "hybrid"


def _gpu_audit(torch, params, steps, tensor, depth, option_batch, fixed, budget, gemm, trunk,
               readout, amp, padding_waste, *, bimodal=None, popart_state=None):
    # Use the same forward as training. Compare only legal options.
    maxima = dict(log_probs=0.0, value=0.0, logits=0.0)
    nonfinite = 0
    with torch.no_grad():
        options = _option_budget(budget, params, steps, depth, option_batch, 0, True, padding_waste,
                                 amp.mode in ("bf16", "fp16"))
        for chunk, groups in _microbatches(steps, options, True, padding_waste, False):
            outputs = []
            for phase, width, group, states, ids, mask, sizes, value_state, widths in _chunk_predictions(
                    torch, params, chunk, groups, tensor, depth, None, fixed, gemm, trunk):
                with readout():
                    residual = (states @ params["heads"][phase][:, None]).squeeze(1)
                    logits, logs, _, _ = _policy_predictions(
                        torch, group, width, residual, tensor, fixed, ids, mask, widths)
                    values, value_state = _critic_values(torch, params, group, width, states, mask, sizes, value_state)
                    values = _blend_critic(params, value_state, values, bimodal)
                    if popart_state is not None:
                        values = popart_state.denormalize(values)
                outputs.append((group, width, torch.cat((values[:, None], logits, logs), dim=1).flatten()))
            predictions = torch.cat([v for _, _, v in outputs]).cpu().numpy()
            offset = 0
            for group, width, packed in outputs:
                rows = predictions[offset:offset + packed.numel()].reshape(len(group), 1 + 2 * width)
                offset += packed.numel()
                for step, row in zip(group, rows):
                    size = len(step.prior)
                    logits = row[1:1 + size]
                    logs = row[1 + width:1 + width + size]
                    if not np.isfinite(row[0]) or not np.isfinite(logits).all() or not np.isfinite(logs).all():
                        nonfinite += 1
                        continue
                    maxima["value"] = max(maxima["value"], abs(float(row[0]) - step.old_value))
                    maxima["log_probs"] = max(maxima["log_probs"], float(
                        np.max(np.abs(logs - step.old_log_probs))))
                    if step.network_logits is not None:
                        maxima["logits"] = max(maxima["logits"], float(
                            np.max(np.abs(logits - step.network_logits))))
    tolerance = float(os.environ.get("UMA_PPO_GPU_AUDIT_ATOL",
                                     {"bf16": 0.02, "fp16": 0.005}.get(amp.mode, 0.001)))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("UMA_PPO_GPU_AUDIT_ATOL must be finite and positive")
    return dict(max_abs_error=maxima, tolerance=tolerance, nonfinite_count=nonfinite,
                passed=not nonfinite and max(maxima.values()) <= tolerance)


def _adam_change(weight, grad, first, second, scratch, rate, time, chunk_size):
    bc1, bc2 = 1 - 0.9 ** time, 1 - 0.999 ** time
    directml = weight.device.type == "privateuseone"
    blocks = zip(*(array.view(-1).split(chunk_size) for array in (weight, grad, first, second)))
    for param, g, m, v in blocks:
        if directml:
            # Preserve the DirectML arithmetic and supported operator set.
            m.copy_(0.9 * m + 0.1 * g)
            v.copy_(0.999 * v + 0.001 * g ** 2)
            param.sub_(rate * (m / bc1) / ((v / bc2).sqrt() + 1e-8))
        else:
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            denom = scratch[:v.numel()]
            denom.copy_(v).div_(bc2).sqrt_().add_(1e-8)
            param.addcdiv_(m, denom, value=-rate / bc1)


def _foreach_adam_block(torch, block, rate, bc1, bc2):
    ws, gs, ms, vs, denoms = zip(*block)
    torch._foreach_mul_(ms, 0.9)
    torch._foreach_add_(ms, gs, alpha=0.1)
    torch._foreach_mul_(vs, 0.999)
    torch._foreach_addcmul_(vs, gs, gs, value=0.001)
    copy = getattr(torch, "_foreach_copy_", None)
    if copy is None:
        for denom, v in zip(denoms, vs):
            denom.copy_(v)
    else:
        copy(denoms, vs)
    torch._foreach_div_(denoms, bc2)
    torch._foreach_sqrt_(denoms)
    torch._foreach_add_(denoms, 1e-8)
    torch._foreach_addcdiv_(ws, ms, denoms, value=-rate / bc1)


def _adam_change_foreach(torch, items, scratch, rate, scratch_elements):
    groups = {}
    for weight, grad, first, second, time in items:
        key = time, weight.dtype, weight.device
        groups.setdefault(key, []).append((weight, grad, first, second))

    for (time, _, _), group in groups.items():
        bc1, bc2 = 1 - 0.9 ** time, 1 - 0.999 ** time
        block = []
        offset = 0
        for arrays in group:
            flats = tuple(array.view(-1) for array in arrays)
            start, size = 0, flats[0].numel()
            while start < size:
                count = min(size - start, scratch_elements - offset)
                end = start + count
                block.append((*[flat[start:end] for flat in flats], scratch[offset:offset + count]))
                start = end
                offset += count
                if offset == scratch_elements:
                    _foreach_adam_block(torch, block, rate, bc1, bc2)
                    block.clear()
                    offset = 0
        if block:
            _foreach_adam_block(torch, block, rate, bc1, bc2)


def _adam_scratch_elements(params):
    weight = next(iter(params.values()))
    cap = min(cuda_budget.ADAM_SCRATCH_MAX_MIB, cuda_budget._env_int(
        "UMA_CUDA_ADAM_SCRATCH_MAX_MIB", cuda_budget.ADAM_SCRATCH_MAX_MIB))
    return min(max(p.numel() for p in params.values()), cap * cuda_budget.MIB // weight.element_size())


def _clip_grad_norm(torch, params, scale, isolated=()):
    clip_grads = [weight.grad for name, weight in params.items() if name not in isolated and weight.grad is not None]
    if clip_grads:
        if clip_grads[0].device.type == "privateuseone":
            for grad in clip_grads:
                grad.mul_(scale)
        else:
            torch._foreach_mul_(clip_grads, scale)


def _adam(torch, params, steps, tensor, *, seed, rate, epochs, batch_size, settings, depth,
          option_batch, timing=None, persist_adam=False, adam_state=None, fixed=None,
          budget=None, gemm=_matmul, trunk=_residual_trunk, gemm_scope=nullcontext, readout=nullcontext, scaler=None,
          amp_active=False, padding_waste=0.35, ratio_report=None, stability=None, parameter_tensor=None,
          compiler=None, optimizer_step_seconds=None, dual_report=None):
    # Explicit Torch Adam keeps core's 0.1/0.001 arithmetic, epsilon outside
    # sqrt(bias-corrected variance), and independent *active* head clocks.
    # A shared torch.optim.Adam head parameter would advance inactive rows.
    sample = next(iter(params.values()))
    scratch_elements = _adam_scratch_elements(params)
    weight_bytes = sum(p.numel() * p.element_size() for p in params.values())
    if budget is not None:
        budget.require_capacity(3 * weight_bytes + scratch_elements * sample.element_size())
    if adam_state is None:
        first = {name: torch.zeros_like(weight) for name, weight in params.items()}
        second = {name: torch.zeros_like(weight) for name, weight in params.items()}
        times = np.zeros(len(core.KINDS), dtype=np.int64 if persist_adam else int)
        branch_times = [0] * len(params.get("ctx_up", (0, 0)))
        obs_times = {}
        iteration = 0
    else:
        iteration = adam_state["adam_iteration"].item()
        times = adam_state["adam_head_times"].copy()
        branch_times = adam_state["adam_branch_times"].tolist()
        obs_names = deep._room_adam_observations("obs_item_gate_w" in params)
        obs_times = dict(zip(obs_names, adam_state["adam_obs_times"].tolist()))
        upload = tensor if parameter_tensor is None else parameter_tensor
        first = {name: upload(adam_state[f"adam_first_{name}"]) for name in params}
        second = {name: upload(adam_state[f"adam_second_{name}"]) for name in params}
    if persist_adam:
        minibatches = epochs * ((len(steps) + batch_size - 1) // batch_size)
        if iteration + minibatches > np.iinfo(np.int64).max:
            raise ValueError("Room256 Adam clocks would overflow")
    starting_head_times = times.copy()
    rng = np.random.default_rng(seed)
    scratch = (sample.new_empty(scratch_elements)
               if steps and sample.device.type != "privateuseone" else None)
    foreach_adam = (sample.device.type != "privateuseone" and
                    os.environ.get("UMA_PPO_FOREACH_ADAM", "0").strip().lower() in ("1", "true", "on"))
    items = []
    dual_device_rows = [] if dual_report is not None else None
    isolated = core._isolated_readouts(settings)
    grad_norm = [] if stability is not None and stability.max_grad_norm is not None else None

    def change(name, row, time):
        views = (params[name][row], params[name].grad[row], first[name][row], second[name][row])
        if foreach_adam:
            items.append((*views, time))
        else:
            _adam_change(*views, scratch, rate, time, scratch_elements)

    for _ in range(epochs):
        order = rng.permutation(len(steps))
        for start in range(0, len(steps), batch_size):
            selection = [steps[index] for index in order[start:start + batch_size]]
            if not core._has_training_signal(selection):
                continue
            if optimizer_step_seconds is not None:
                if sample.device.type == "cuda":
                    torch.cuda.synchronize(sample.device)
                step_started = perf_counter_ns()
            kl = [0.0, 0] if stability is not None and stability.target_kl is not None else None
            active = _gradients(
                torch, params, selection, tensor, settings, depth, option_batch, timing, fixed=fixed,
                budget=budget, extra_bytes=weight_bytes * (1 + amp_active), gemm=gemm, trunk=trunk,
                gemm_scope=gemm_scope, readout=readout, padding_waste=padding_waste,
                scaler=scaler, ratio_report=ratio_report, kl=kl,
                compiler=compiler, dual_device_rows=dual_device_rows, grad_norm=grad_norm, amp_active=amp_active)
            ratio_report = None
            # KL describes the policy before this Adam step. Skip the step
            # and its clocks once earlier steps have moved it too far.
            if kl is not None and stability.minibatch_kl(*kl):
                if timing is not None:
                    timing["minibatches"] -= 1
                break
            if grad_norm is not None:
                scale = stability.gradient_scale(grad_norm[0])
                if scale < 1.0:
                    _clip_grad_norm(torch, params, scale, isolated)
            if timing is not None:
                adam_start = perf_counter_ns()
            iteration += 1
            times[active] += 1
            branches = core._context_branches(selection, params) if "ctx_self" in params else []
            for branch in branches:
                branch_times[branch] += 1
            observations = core._observation_params(selection, params) if "obs_up" in params else ()
            for name in observations:
                obs_times[name] = obs_times.get(name, 0) + 1
            with torch.no_grad():
                skipped = core._inactive_readouts(params, selection, settings)
                for name in params:
                    if name in skipped:
                        continue
                    if name == "heads":
                        for phase in np.flatnonzero(active):
                            change(name, int(phase), int(times[phase]))
                    elif "ctx_self" in params and name.startswith("ctx_"):
                        for branch in branches:
                            change(name, branch, branch_times[branch])
                    elif name.startswith("obs_"):
                        if name in observations:
                            change(name, slice(None), obs_times[name])
                    else:
                        change(name, slice(None), iteration)
                if foreach_adam:
                    _adam_change_foreach(torch, items, scratch, rate, scratch_elements)
                    items.clear()
            if timing is not None:
                _record_phase(timing, "adam_host_dispatch_ns", adam_start)
            if stability is not None:
                stability.minibatches += 1
            if optimizer_step_seconds is not None:
                if sample.device.type == "cuda":
                    torch.cuda.synchronize(sample.device)
                optimizer_step_seconds.append((perf_counter_ns() - step_started) / 1e9)
        if stability is not None and stability.finish_epoch():
            break
    if dual_device_rows:
        packed = torch.cat(dual_device_rows, dim=0).cpu().numpy()
        dual_device_rows.clear()
        dual_report.extend(packed)
    # Cumulative clocks can be nonzero for heads that had no update here.
    updated_heads = times > starting_head_times
    if not persist_adam:
        return updated_heads
    clocks = deep._adam_clocks(iteration, times, branch_times, obs_times, item_gate="obs_item_gate_w" in params)
    return updated_heads, first, second, clocks


def _readback(tensors, dtype, *, copy=False, transfers=None):
    for name in tuple(tensors):
        weight = tensors.pop(name)
        if transfers is not None:
            array = transfers.download(weight, dtype)
            del weight
            yield name, array
            continue
        host = weight.detach().to("cpu", non_blocking=False)
        del weight
        array = host.numpy()
        yield name, array.astype(dtype, copy=copy or array.dtype != dtype)


@contextmanager
def _pinned_transfers(torch, native):
    config = cuda_budget.resolve_pinned_transfer_config()
    if not config.enabled or native.type != "cuda":
        yield None
        return
    # Serialize pinned pool lifetimes, including export after CUDA optimization.
    with _CUDA_POLICY_LOCK, cuda_budget.PinnedTransferPool(
            torch, native, chunk_bytes=config.chunk_bytes, max_bytes=config.max_bytes) as transfers:
        yield transfers


def update(model, episodes, *, device, gamma=1.0, gae_lambda=0.95, clip=0.2,
           entropy_coef=0.01, value_coef=0.5, learning_rate=3e-4, epochs=4,
           batch_size=32, seed=0, option_batch=None, phase_timing=None, phase_progress=None,
           replay_after=True, persist_adam=False, adam_state=None,
           normalize_advantages: bool | None = None, advantage_clip: float | None = None,
           max_grad_norm: float | None = None, value_loss_type: str | None = None,
           huber_delta: float | None = None, value_clip: float | None = None, target_kl: float | None = None,
           aux_coef: float | None = None, dual_clip: float | None = None,
           pbrs_mode: str | None = None, pbrs_beta: float | None = None,
           pbrs_phase_gate: bool | None = None, phase_entropy_coefs: dict[str, float] | None = None,
           fail_head_coef: float | None = None, cond_value_coef: float | None = None,
           bimodal_blend_alpha: float | None = None, bimodal_detach_trunk: bool | None = None,
           popart: bool | None = None, popart_state: PopArtState | None = None,
           optimizer_step_seconds=None):
    """Return (new frozen DeepModel, core-compatible PPO report).

    Room callers can opt into a third result, the updated Adam state. Pass
    the previous state with adam_state, or omit it to start at zero.
    Record raw behavior values with the current blend or PopArt state.

    All arguments and rollout contracts have core.update semantics. Devices are
    explicit; CUDA/DirectML optimize float32 and return the original float64
    schema. That conversion does not recover lost float32 precision. When
    replay_after is disabled, post-update critic metrics use device readouts.
    device_info is separate from the PPO report.
    CUDA admits an option cap against the memory budget and can reduce it after
    a forward/backward OOM. With no explicit cap, CUDA requests 2048 options
    by default and other backends retain the per-phase/width grouping. An
    explicit cap must accommodate every decision's complete set of candidates.

    UMA_PPO_RL_STABILITY=1 defaults to actor whitening, global-norm clipping,
    a Huber critic and a KL stop. Explicit arguments override the individual
    UMA_PPO settings. A zero clip or KL threshold disables that option.

    The report includes a pre-update parity sample from the first logical
    minibatch. Live CUDA hybrid audit runs CPU64 replay on the first call per
    device in this process, at the configured interval, and when GPU drift
    exceeds tolerance. A fresh persistent Adam state also triggers replay.

    On success, phase_timing (an optional dict) receives per-update integer
    nanoseconds from the host's perf_counter_ns and integer optimizer counts.
    update_total_host_ns includes the top-level phases. old_cpu64_replay_ns includes chunk packing,
    CPU64 model forward, and per-decision checks/metrics and final aggregation.
    optimizer_total_host_ns
    includes forward_loss_host_ns, backward_host_ns, finite_activity_sync_host_ns,
    adam_host_dispatch_ns, post-update device critic metrics, and untimed bookkeeping.
    forward_loss_host_ns includes minibatch_pack_upload_host_ns (forward/loss
    inputs). Readback/export includes float64 conversion and model construction.
    CPU64 post metrics include report construction. Device setup includes existing
    adapter validation. Dispatch timings can include blocking, and an existing
    readback may wait for earlier device work. No GPU kernel time is measured.
    Counts accumulate across epochs. A chunk shares a trunk forward, and a
    candidate group within a chunk shares a phase and candidate width.

    If supplied, phase_progress(phase, seconds) reports completed phases in host
    seconds. Replay and optimizer subphases are aggregates emitted when their
    parent phase finishes. Optimizer subphases can overlap. Progress callbacks
    are excluded from the reported timings.

    Supply optimizer_step_seconds to capture completed minibatch wall times,
    including compilation and CUDA synchronization when applicable.
    """
    timing = None
    if phase_timing is not None or phase_progress is not None:
        timing = dict.fromkeys((
            "update_total_host_ns", "preparation_cpu_ns", "old_cpu64_replay_ns",
            "old_cpu64_pack_ns", "old_cpu64_forward_ns", "old_cpu64_check_ns",
            "device_setup_host_ns", "parameter_upload_host_ns", "optimizer_total_host_ns",
            "minibatch_pack_upload_host_ns", "forward_loss_host_ns", "backward_host_ns",
            "finite_activity_sync_host_ns", "adam_host_dispatch_ns", "readback_export_host_ns",
            "cpu64_post_metrics_ns", "minibatches", "candidate_chunks", "candidate_groups",
            "candidate_rows",
        ), 0)
        update_start = phase_start = perf_counter_ns()
        progress_ns = 0

        def finish_phase(key, phase, aggregates=()):
            nonlocal phase_start, progress_ns
            end = _record_phase(timing, key, phase_start)
            phase_start = end
            if phase_progress is not None:
                phase_progress(phase, timing[key] / 1_000_000_000)
                for aggregate, counter in aggregates:
                    phase_progress(aggregate, timing[counter] / 1_000_000_000)
                phase_start = perf_counter_ns()
                progress_ns += phase_start - end

    deep._validate_model(model)
    if persist_adam:
        if model.architecture not in deep.ROOM_ARCHITECTURES:
            raise ValueError("persistent Adam requires Room256")
        if adam_state is not None:
            deep._validate_adam_state(adam_state, **model._layout())
    elif adam_state is not None:
        raise ValueError("adam_state requires persist_adam=True")
    bimodal_blend_alpha = core._blend_alpha(bimodal_blend_alpha)
    bimodal, popart_state = core._critic_options(
        model, fail_head_coef=fail_head_coef, cond_value_coef=cond_value_coef,
        bimodal_blend_alpha=bimodal_blend_alpha, bimodal_detach_trunk=bimodal_detach_trunk,
        popart=popart, popart_state=popart_state)
    gamma = core._unit_interval(gamma, "gamma")
    gae_lambda = core._unit_interval(gae_lambda, "gae_lambda")
    clip = core._unit_interval(clip, "clip")
    entropy_coef = core.v3._number(entropy_coef, "entropy_coef")
    value_coef = core.v3._number(value_coef, "value_coef")
    learning_rate = core.v3._number(learning_rate, "learning_rate", positive=True)
    epochs = core._integer(epochs, "epochs")
    batch_size = core._integer(batch_size, "batch_size")
    if option_batch is not None:
        option_batch = core._integer(option_batch, "option_batch")
    if not 0 < clip < 1 or min(entropy_coef, value_coef) < 0:
        raise ValueError("clip must be in (0, 1) and loss coefficients must be nonnegative")
    episodes = list(episodes)
    resolved_aux = core._resolve_aux_coef(aux_coef)
    config = core.jc_pbrs.resolve_pbrs_config(pbrs_mode=pbrs_mode, pbrs_beta=pbrs_beta,
                                              pbrs_phase_gate=pbrs_phase_gate)
    phase_ent = core._phase_entropy_vector(entropy_coef, phase_entropy_coefs)
    steps, forks, deck_credits, failures, openings, pbrs = core._prepare(
        model, episodes, gamma, gae_lambda, pbrs_config=config, rollout_blend_alpha=bimodal_blend_alpha,
        legacy_pbrs_diagnostics=bimodal is None, include_aux=bool(resolved_aux and model.has_aux))
    supervised_steps = sum(step.aux_supervise for step in steps)
    options = core._stability_options(normalize_advantages=normalize_advantages, advantage_clip=advantage_clip,
                                      max_grad_norm=max_grad_norm, value_loss_type=value_loss_type,
                                      huber_delta=huber_delta, value_clip=value_clip, target_kl=target_kl,
                                      dual_clip=dual_clip)
    advantage_stats = core._normalize_advantages(steps, options["normalize_advantages"], options["advantage_clip"])
    stability = core._StabilityReport(options["max_grad_norm"], options["target_kl"])
    dual_report = core._DualClipReport(options.get("dual_clip"))
    aux_setting = os.environ.get("UMA_PPO_AUX_COEF") if aux_coef is None else aux_coef
    aux_fp32 = (model.architecture != deep.ROOM8192_ARCHITECTURE or aux_setting is not None
                or os.environ.get("UMA_PPO_RL_STABILITY") == "1"
                or options["normalize_advantages"] or options["value_loss_type"] == "huber"
                or any(options[key] is not None for key in ("max_grad_norm", "value_clip", "target_kl")))
    if option_batch is not None and any(len(step.prior) > option_batch for step in steps):
        raise ValueError("option_batch must fit every decision's candidate count")
    if any(isinstance(step.selected, (bool, np.bool_))
           or not isinstance(step.selected, (int, np.integer))
           or not 0 <= step.selected < len(step.prior) for step in steps):
        raise ValueError("PPO action_index is outside the legal options")
    settings = dict(clip=clip, entropy_coef=entropy_coef, phase_ent=phase_ent, value_coef=value_coef,
                    aux_coef=resolved_aux, dual_clip=dual_report.coef,
                    **{k: options[k] for k in ("value_loss_type", "huber_delta", "value_clip")})
    rescale = None
    if bimodal is not None:
        settings["bimodal"] = bimodal
    if popart_state is not None:
        model, adam_state, rescale = core._rescale_popart(model, steps, popart_state, adam_state)
        settings["popart_state"] = popart_state
    if timing is not None:
        finish_phase("preparation_cpu_ns", "ppo_prepare")
    reused_steps = sum(step.collected for step in steps)
    device_spec = device if isinstance(device, str) else getattr(device, "spec", "")
    audit_mode = _audit_mode(device_spec.split(":")[0], reused_steps)
    gpu_audit = None
    cpu64_audit = audit_mode in ("strict_cpu64", "legacy")
    if reused_steps:
        audit = [step for step in steps if not step.collected]
        if not audit:
            raise ValueError("Live Room256 inputs require an independent CPU64 replay sample")
        if cpu64_audit:
            core._batch(model, audit, replay=True, replay_timing=timing, **settings)
        before, counts = core._collected_before(steps, phase_entropy=True, **settings)
    else:
        before, counts, _ = core._batch(model, steps, replay=True, replay_timing=timing, phase_entropy=True, **settings)
    if timing is not None:
        finish_phase("old_cpu64_replay_ns", "old_cpu64", (
            ("old_cpu64_pack", "old_cpu64_pack_ns"),
            ("old_cpu64_forward", "old_cpu64_forward_ns"),
            ("old_cpu64_check", "old_cpu64_check_ns"),
        ))
    resolved = _resolved(device)
    if reused_steps and resolved.dtype != "float32":
        raise ValueError("Live Room256 inputs are packed for the float32 accelerator")
    compile_config = cuda_budget.resolve_compile_config()
    torch = _torch()
    with _strict_backend(torch, resolved), torch.enable_grad(), ExitStack() as resources:
        native = _native_device(torch, resolved)
        transfers = resources.enter_context(_pinned_transfers(torch, native))
        dtype = getattr(torch, resolved.dtype)
        budget = cuda_budget.CudaMemoryBudget(native, torch=torch) if native.type == "cuda" else None
        amp = cuda_budget.resolve_amp_mode(native, os.environ.get("UMA_PPO_AMP", "auto"), torch=torch)
        amp_active = amp.mode in ("bf16", "fp16")
        padding_waste = float(os.environ.get("UMA_PPO_PADDING_WASTE", "0.35"))
        if not 0 <= padding_waste < 1:
            raise ValueError("UMA_PPO_PADDING_WASTE must be in [0, 1)")

        def tensor(array):
            return torch.tensor(np.asarray(array), dtype=dtype, device=native)

        parameter_tensor = tensor if transfers is None else lambda array: transfers.upload(array, dtype)

        if timing is not None:
            finish_phase("device_setup_host_ns", "device_setup")
        ratio_report = {}
        metrics, after = {}, {"replayed": False}
        with (
            _cuda_precision(torch, native, amp, budget) as (gemm, gemm_scope, readout),
            ExitStack() as compile_resources,
        ):
            amp_cache_peak_allocated_bytes = amp_cache_peak_reserved_bytes = 0
            compiler = _BucketedCompiledRunner(torch, native, compile_config, budget, gemm)
            if not compiler.disabled:
                compile_resources.enter_context(_CUDA_POLICY_LOCK)
                compile_resources.callback(compiler.close)
            weight_bytes = sum(weight.size * np.dtype(resolved.dtype).itemsize for weight in model.params.values())
            # Input-cache budgeting and _adam's admission estimate each already
            # reserve an extra FP32 weight copy under AMP to cover this cache.
            amp_cache_bytes = (weight_bytes // 2) if amp_active else 0
            if budget is not None:
                torch.cuda.reset_peak_memory_stats(native)
                budget.require_capacity(4 * weight_bytes)
            params = {name: parameter_tensor(weight).requires_grad_() for name, weight in model.params.items()}
            if timing is not None:
                finish_phase("parameter_upload_host_ns", "parameter_upload")
            # Drop the input cleanup callback and resident tables before readback.
            with ExitStack() as input_resources:
                fixed = None
                if steps and model.architecture in deep.ROOM_ARCHITECTURES:
                    pack_start = perf_counter_ns() if timing is not None else 0
                    cache_bytes = 0
                    if budget is not None:
                        scratch_bytes = _adam_scratch_elements(params) * 4
                        cache_bytes = budget.input_cache_budget_bytes(
                            reserved_for_training=(3 + amp_active) * weight_bytes + scratch_bytes)
                    fixed = _RoomInputs(torch, steps, tensor, native, resolved.dtype, cuda_cache_bytes=cache_bytes)
                    input_resources.callback(fixed.close)
                    if timing is not None:
                        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
                audit_call = None
                if audit_mode in ("hybrid", "gpu"):
                    critic_audit_settings = {name: settings[name] for name in ("bimodal", "popart_state")
                                             if name in settings}
                    gpu_audit = _gpu_audit(torch, params, audit, tensor, model.depth, option_batch,
                                           fixed, budget, gemm, _residual_trunk, readout, amp, padding_waste,
                                           **critic_audit_settings)
                    if audit_mode == "gpu":
                        if not gpu_audit["passed"]:
                            raise ValueError(f"CUDA PPO audit drift: {gpu_audit}")
                    else:
                        interval = cuda_budget._env_int("UMA_PPO_CPU64_AUDIT_INTERVAL", 20)
                        audit_call = _CUDA_AUDIT_CALLS.get(native, 0) + 1
                        fresh_adam = adam_state is None or adam_state["adam_iteration"].item() == 0
                        cpu64_audit = (audit_call == 1 or audit_call % interval == 0
                                       or (persist_adam and fresh_adam) or not gpu_audit["passed"])
                        if cpu64_audit:
                            audit_start = perf_counter_ns() if timing is not None else 0
                            core._batch(model, audit, replay=True, replay_timing=timing, **settings)
                            if timing is not None:
                                audit_end = _record_phase(timing, "old_cpu64_replay_ns", audit_start)
                                phase_start += audit_end - audit_start
                        if gpu_audit["nonfinite_count"]:
                            raise ValueError(f"CUDA PPO audit has nonfinite predictions: {gpu_audit}")
                optimizer_settings = dict(settings, aux_fp32=aux_fp32 and dtype != torch.float64,
                                          aux_fp64=bool(supervised_steps))
                if reused_steps and supervised_steps:
                    before["aux_loss"] = _collected_aux_loss(
                        torch, params, steps, tensor, optimizer_settings, model.depth, option_batch,
                        fixed, budget, gemm, readout, padding_waste, amp_active)
                    before["loss"] += before["aux_loss"]
                scaler = _FP16LossScaler() if amp.mode == "fp16" else None
                adam_result = _adam(
                    torch, params, steps, tensor, seed=seed, rate=learning_rate, epochs=epochs,
                    batch_size=batch_size, settings=optimizer_settings,
                    depth=model.depth, option_batch=option_batch,
                    timing=timing, persist_adam=persist_adam, adam_state=adam_state, fixed=fixed, budget=budget,
                    gemm=gemm, gemm_scope=gemm_scope, readout=readout, scaler=scaler, amp_active=amp_active,
                    padding_waste=padding_waste, ratio_report=ratio_report, stability=stability,
                    parameter_tensor=parameter_tensor, compiler=compiler if compile_config.enabled else None,
                    optimizer_step_seconds=optimizer_step_seconds, dual_report=dual_report)
                for name in params:
                    params[name].grad = None
                if not replay_after and (bimodal is not None or popart_state is not None):
                    # With zero Adam steps, these are still the uploaded parameters of
                    # the model we return. Restored inactive float32 rows likewise
                    # equal their original checkpoint values rounded to device dtype.
                    metrics = _post_update_critic_metrics(
                        torch, params, steps, tensor, settings, model.depth, option_batch,
                        fixed=fixed, budget=budget, readout=readout)
                if budget is not None:
                    amp_cache_peak_allocated_bytes = int(torch.cuda.max_memory_allocated(native))
                    amp_cache_peak_reserved_bytes = int(torch.cuda.max_memory_reserved(native))
                if audit_call is not None:
                    _CUDA_AUDIT_CALLS[native] = audit_call
            del fixed
            del scaler
        if timing is not None:
            finish_phase("optimizer_total_host_ns", "dml_optimize", (
                ("pack_upload", "minibatch_pack_upload_host_ns"),
                ("forward_loss", "forward_loss_host_ns"),
                ("backward", "backward_host_ns"),
                ("device_sync", "finite_activity_sync_host_ns"),
                ("adam", "adam_host_dispatch_ns"),
            ))
        if persist_adam:
            updated_heads, first, second, adam_state = adam_result
            for moment, tensors in (("first", first), ("second", second)):
                adam_state.update((f"adam_{moment}_{name}", array)
                                  for name, array in _readback(tensors, np.dtype("<f4"), transfers=transfers))
            del first, second, tensors, adam_result
            deep._validate_adam_state(adam_state, **model._layout())
        else:
            updated_heads = adam_result
        output = dict(_readback(params, np.dtype(np.float64), copy=True, transfers=transfers))
        del params
    # No actor update means no change to that head, including float32 upload
    # rounding. Empty failed rollouts likewise preserve every original byte.
    output["heads"][~updated_heads] = model.params["heads"][~updated_heads]
    if resolved.dtype == "float32":
        for name in core._inactive_readouts(output, steps, settings):
            output[name] = model.params[name]
    if "obs_up" in output and resolved.dtype == "float32":
        observations = core._observation_params(steps, output)
        for name in output:
            if name.startswith("obs_") and name not in observations:
                output[name] = model.params[name]
    if "ctx_self" in output and resolved.dtype == "float32":
        # Adam skips unsupported rows. Carry their original CPU64 bytes across
        # the device conversion, including the two bias tensors.
        unused = set(range(len(output["ctx_up"]))).difference(core._context_branches(steps, output))
        for name, weight in output.items():
            if name.startswith("ctx_"):
                for branch in unused:
                    weight[branch] = model.params[name][branch]
    elif "ctx_up" in output and resolved.dtype == "float32":
        used = core._context_branches(steps, output)
        for branch in range(len(output["ctx_up"])):
            if branch not in used:
                output["ctx_up"][branch] = model.params["ctx_up"][branch]
        if not used:
            for name in ("ctx_down", "ctx_side", "ctx_peer"):
                output[name] = model.params[name]
    trained = model.with_params(output) if stability.minibatches else model
    if timing is not None:
        finish_phase("readback_export_host_ns", "readback_export")
    if replay_after:
        metrics, _, _ = core._batch(trained, steps, phase_entropy=True, **settings)
        after = metrics
    delta = trained.params["heads"] - model.params["heads"]
    critic_report = core._critic_metrics(before, after, metrics, popart_state, rescale)
    report = {
        "episodes": len(episodes), "failed_episodes": failures, "steps": len(steps),
        "actor_samples": dict(zip(core.KINDS, counts.tolist())),
        "actor_head_delta": dict(zip(core.KINDS, np.linalg.norm(delta, axis=1).tolist())),
        "deck_steps": sum(opening["step_count"] for opening in openings),
        "open_episodes_with_deck": len(openings), "deck_openings": openings,
        "deck_credit_count": deck_credits,
        "fork_baseline_count": len(forks), "fork_override_count": sum(row["applied"] for row in forks),
        "fork_overrides": forks, "before": before, "after": after,
        "pbrs": pbrs, "phase_entropy": {"before": before.pop("phase_entropy"), "after": after.pop("phase_entropy", None)},
        "old_policy_replay_steps": len(steps) - reused_steps,
        "old_policy_reused_steps": reused_steps,
        "audit_mode": audit_mode, "audit_cpu64_replayed": cpu64_audit, "audit_gpu": gpu_audit,
        "pre_update_ratio_check": ratio_report or _ratio_metrics(torch, []),
        "torch_compile": compiler.telemetry(),
        "amp_cache_estimated_bytes": int(amp_cache_bytes),
        "amp_cache_peak_allocated_bytes": amp_cache_peak_allocated_bytes,
        "amp_cache_peak_reserved_bytes": amp_cache_peak_reserved_bytes,
        "advantage_stats": advantage_stats, "dual_clip": dual_report.metrics(), **stability.metrics(),
        "value_loss_type": options["value_loss_type"], "huber_delta": options["huber_delta"],
        "value_clip": options["value_clip"],
        **core._aux_metrics(before, metrics, resolved_aux, supervised_steps),
        **critic_report,
    }
    if timing is not None:
        finish_phase("cpu64_post_metrics_ns", "new_cpu64")
        timing["update_total_host_ns"] = phase_start - update_start - progress_ns
        if phase_progress is not None:
            phase_progress("ppo_total", timing["update_total_host_ns"] / 1_000_000_000)
        if phase_timing is not None:
            phase_timing.update(timing)
    return (trained, report, adam_state) if persist_adam else (trained, report)
