"""Optional, offline Torch PPO for DeepModel; importing this module needs no Torch.

Rollout validation/GAE/fork and report semantics belong to jc_ppo256. Archived
inputs run a complete NumPy CPU float64 replay. Live Room256 inputs reuse the
sampled CPU64 policy outputs and retain a full replay on an audit episode.
Only optimization runs on the requested device. No installation or CPU retry is
performed. DirectML warnings (including operator CPU fallback) abort the update.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
from itertools import groupby
import math
import re
from time import perf_counter_ns
import warnings

import numpy as np

from . import jc_ppo256 as core
from . import jc_ppo_deep as deep


_CONTEXT_BRANCH = core._CONTEXT_BRANCH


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


def _first_projection(torch, params, pack, card_route):
    features, cards, peer_weights, pool_weights, occupancy = pack
    encoded = torch.tanh(cards @ params["token_w"] + params["token_b"])
    peers = peer_weights @ encoded
    interaction = torch.tanh(encoded @ params["self_w"] + peers @ params["peer_w"]
                             + params["interaction_b"])
    pooled = pool_weights @ (encoded + interaction)
    pooled = pooled.reshape(len(cards), -1)
    weight = params["trunk_w"]
    candidate_count, card_count = len(features), len(cards)
    card_width, hidden_width = pooled.shape[1] + occupancy.shape[1], weight.shape[1]
    # DirectML index_select backward needs index_add. Keep the existing dense
    # route and share the projection only when it saves more work than routing adds.
    if (card_route is not None and params["token_w"].shape[1] in deep.ROOM_COMPACT_TOKEN_DIMS
            and (candidate_count - card_count) * card_width * hidden_width
            > candidate_count * card_count * (hidden_width - card_width)):
        candidate_w, card_w = torch.split(weight, (features.shape[1], card_width), dim=0)
        card_projection = torch.cat((pooled, occupancy), dim=1) @ card_w
        projection = features @ candidate_w + card_route @ card_projection
    else:
        if card_route is not None:
            pooled, occupancy = card_route @ pooled, card_route @ occupancy
        projection = torch.cat((features, pooled, occupancy), dim=1) @ weight
    return projection


def _residual_trunk(torch, params, depth, hidden):
    for index in range(1, depth):
        projected = hidden @ params[f"residual_{index}_w"]
        right = params.get(f"residual_{index}_right")
        if right is not None:
            projected = projected @ right
        hidden = hidden + torch.tanh(projected + params[f"residual_{index}_b"])
    return hidden


def _forward(torch, params, depth, pack, card_route=None):
    projection = _first_projection(torch, params, pack, card_route)
    if "candidate_up" in params:
        projection = projection @ params["candidate_up"]
    return _residual_trunk(torch, params, depth, torch.tanh(projection + params["trunk_b"]))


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


class _RoomInputs:
    """One typed copy of the rollout fields, reused by each shuffled epoch."""

    # Keep the resident copy bounded independently of round size.
    _DEVICE_BUDGET = 64 * 1024 * 1024

    def __init__(self, torch, steps, tensor, device, dtype):
        self.torch, self.tensor, self.device = torch, tensor, device
        self.dtype = np.dtype(dtype)
        self.rows = {id(step): i for i, step in enumerate(steps)}
        self.remaining = self._DEVICE_BUDGET if device.type != "cpu" else 0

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
                offset = table_offsets.get(id(step.item_table))
                if offset is None:
                    offset = table_offsets[id(step.item_table)] = item_count
                    row_tables.append(step.item_table)
                    item_count += len(step.item_table)
                item_indices.append(items + offset)
        rows = (np.concatenate(row_tables, axis=0, dtype=self.dtype) if row_tables else
                np.empty((0, deep._ITEM_DIM), dtype=self.dtype))
        self.padding_item = len(rows)
        rows = np.concatenate((rows, np.zeros((1, rows.shape[1]), dtype=self.dtype)), axis=0)
        self.item_rows = self._store(rows)
        self.item_offsets = self._offsets(item_indices)
        self.item_indices = np.concatenate(item_indices)
        self.counts = np.diff(self.item_offsets)

        self.fields = tuple(self._field([step.pack[j] for step in steps]) for j in range(7))
        priors = []
        for step in steps:
            prior = np.zeros((len(step.prior), 2), dtype=self.dtype)
            prior[:, 0] = step.prior
            prior[step.selected, 1] = 1
            priors.append(prior)
        self.policy = self._field(priors)
        loss_rows = np.asarray(
            [(step.target, step.advantage, step.old_log_probs[step.selected]) for step in steps],
            dtype=self.dtype)
        first_aux = next((s.aux_target for s in steps if s.aux_target is not None), None)
        if first_aux is not None:
            aux = np.zeros((len(steps), 1 + len(first_aux)), dtype=self.dtype)
            for index, step in enumerate(steps):
                if step.aux_target is not None:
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

    def _take(self, data, indices):
        if isinstance(data, np.ndarray):
            return self.tensor(data[indices])
        device_indices = self.torch.tensor(indices, dtype=self.torch.int64, device=self.device)
        return data.index_select(0, device_indices)

    @staticmethod
    def _indices(offsets, ids):
        starts = offsets[ids]
        lengths = offsets[ids + 1] - starts
        return np.arange(int(lengths.sum()), dtype=np.intp) + np.repeat(
            starts - np.cumsum(lengths) + lengths, lengths)

    def ids(self, steps):
        return np.fromiter((self.rows[id(step)] for step in steps), dtype=np.intp, count=len(steps))

    def gather(self, field, ids):
        data, offsets = field
        return self._take(data, self._indices(offsets, ids))

    def items(self, ids, *, pad_to=0):
        indices = self.item_indices[self._indices(self.item_offsets, ids)]
        if pad_to:
            counts = self.counts[ids]
            padded = np.full((len(ids), pad_to), self.padding_item, dtype=np.intp)
            padded[np.arange(pad_to) < counts[:, None]] = indices
            indices = padded.ravel()
        return self._take(self.item_rows, indices)


def _visible_contexts(torch, params, group, tensor, timing=None, *, fixed=None, ids=None):
    # Each decision supplies one global row and zero or more item rows. The
    # counts stay on CPU; only the pooled context broadcasts to candidates.
    if fixed is None:
        globals_ = _packed_field(group, 6, tensor, timing)
        counts = [int(step.pack[8][0, 0]) for step in group]
        if any(n != len(step.pack[7]) for n, step in zip(counts, group)):
            raise ValueError("visible item count differs from this decision's item rows")
    else:
        pack_start = perf_counter_ns() if timing is not None else 0
        globals_ = fixed.gather(fixed.fields[6], ids)
        counts = fixed.counts[ids].tolist()
        if timing is not None:
            _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    has_critic = "critic_global_w" in params
    global_weight = params["obs_global_w"]
    if has_critic:
        global_weight = torch.cat((global_weight, params["critic_global_w"]), dim=1)
    context = globals_ @ global_weight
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
        item_weight = params["obs_item_w"]
        if has_critic:
            item_weight = torch.cat((item_weight, params["critic_item_w"]), dim=1)
        encoded = torch.tanh(items @ item_weight)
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
    return context, None


def _visible_hidden(torch, params, hidden, context, width):
    query = (hidden @ params["obs_query"]).reshape(len(context), width, -1)
    branch = torch.tanh(query + context[:, None, :]).reshape(len(hidden), -1)
    return hidden + branch @ params["obs_up"]


def _candidate_mean(rows, mask, sizes):
    if mask is None:
        return rows.mean(dim=1)
    return (rows * mask[:, :, None]).sum(dim=1) / sizes[:, None]


def _context_hidden(torch, params, hidden, side, branch, decisions, width, *, mask=None, sizes=None):
    if "ctx_self" in params:
        encoded = torch.tanh(hidden @ params["ctx_down"][branch] + side @ params["ctx_side"][branch]
                             + params["ctx_b1"][branch])
        mean = _candidate_mean(encoded.reshape(decisions, width, -1), mask, sizes)
        peers = mean @ params["ctx_peer"][branch]
        own = (encoded @ params["ctx_self"][branch]).reshape(decisions, width, -1)
        fused = torch.tanh(own + peers[:, None, :] + params["ctx_b2"][branch])
        return hidden + fused.reshape_as(encoded) @ params["ctx_up"][branch]
    encoded = torch.tanh(hidden @ params["ctx_down"] + side @ params["ctx_side"])
    candidates = encoded.reshape(decisions, width, -1)
    peers = _candidate_mean(candidates, mask, sizes) @ params["ctx_peer"]
    fused = torch.tanh(candidates + peers[:, None, :]).reshape_as(encoded)
    return hidden + fused @ params["ctx_up"][branch]


def _loss_groups(chunk, batched):
    if not batched:
        for phase, width, group in chunk:
            yield phase, width, ((width, group),)
        return
    # A forced decision stays separate from the actor loss. Chunk boundaries and
    # shuffled minibatch membership still count only real candidates.
    def bucket(row):
        return row[0], (row[1] - 1).bit_length()

    for (phase, band), rows in groupby(chunk, key=bucket):
        groups = tuple((width, group) for _, width, group in rows)
        yield phase, groups[0][0] if len(groups) == 1 else 1 << band, groups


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


def _gradients(torch, params, steps, tensor, settings, depth, option_batch, timing=None, *, fixed=None):
    """Autograd loss, with one device-to-host activity/finite check per minibatch."""
    for weight in params.values():
        weight.grad = None
    actor_total = max(sum(len(step.prior) > 1 for step in steps), 1)
    activity = [[] for _ in core.KINDS]
    finite = []
    if timing is not None:
        timing["minibatches"] += 1
    batched_loss = fixed is not None and fixed.device.type == "privateuseone"
    split_policy = "critic_global_w" in params
    shared_phases = deep._shared_phases(params)
    candidate_up = params.get("candidate_up")
    critic_residual = params.get("critic_residual_w")
    # Room8192 activation working set on 12 GiB CUDA adapters. Preserve the
    # PPO minibatch and accumulate every subset before the same Adam step.
    working_options = option_batch
    if (fixed is not None and fixed.device.type == "cuda"
            and params["trunk_b"].numel() >= 8192
            and torch.cuda.get_device_properties(fixed.device).total_memory <= 13 * 1024**3
            and option_batch is not None):
        largest_decision = max(len(step.prior) for step in steps)
        working_options = min(option_batch, max(128, largest_decision))
    for chunk in _groups(steps, working_options):
        if timing is not None:
            forward_start = perf_counter_ns()
        all_steps = [step for _, _, group in chunk for step in group]
        card_route = None
        if fixed is None:
            pack = tuple(_packed_field(all_steps, i, tensor) for i in range(5))
        else:
            ids = fixed.ids(all_steps)
            pack = tuple(fixed.gather(field, ids) for field in fixed.fields[:5])
            compact = core._joined_card_indices(all_steps)
            if compact is not None:
                route = np.zeros((len(compact), len(pack[1])), dtype=fixed.dtype)
                route[np.arange(len(compact)), compact] = 1
                card_route = tensor(route)
        if timing is not None:
            _record_phase(timing, "minibatch_pack_upload_host_ns", forward_start)
        if split_policy:
            projection = _first_projection(torch, params, pack, card_route)
            shared_projection = _share_state_projections(torch, projection, chunk, shared_phases)
            if candidate_up is not None:
                shared_projection = shared_projection @ candidate_up
            first_hidden = torch.tanh(shared_projection + params["trunk_b"])
            hidden = _residual_trunk(torch, params, depth, first_hidden)
            critic_cards = pack[1].mean(dim=1)
            if card_route is not None:
                critic_cards = card_route @ critic_cards
        else:
            hidden = _forward(torch, params, depth, pack, card_route)
        # One side-input transfer per chunk, containing only rows that use it.
        side = None
        if "ctx_up" in params:
            specialized = [step for phase, _, group in chunk if phase in _CONTEXT_BRANCH
                           for step in group]
            if specialized:
                if fixed is None:
                    side = _packed_field(specialized, 5, tensor, timing)
                else:
                    pack_start = perf_counter_ns() if timing is not None else 0
                    side = fixed.gather(fixed.fields[5], fixed.ids(specialized))
                    if timing is not None:
                        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
        loss = None
        offset = state_offset = side_offset = 0
        loss_groups = tuple(_loss_groups(chunk, batched_loss))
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
                    torch, params, group, tensor, timing, fixed=fixed, ids=ids)
                states = _visible_hidden(torch, params, states, visible_context, 1 if shared_state else width)
            if shared_state:
                correction = states - first_hidden[state_offset:state_offset + state_count]
                actions = _padded_candidates(torch, projection[offset:offset + rows], widths, width)
                if candidate_up is not None:
                    actions = actions @ candidate_up
                actions = (actions + params["trunk_b"]).reshape(len(group), width, -1)
                states = torch.tanh(actions + correction[:, None, :]).reshape(len(group) * width, -1)
            value_state = None
            if split_policy:
                cards = _padded_candidates(torch, critic_cards[offset:offset + rows], widths, width)
                cards = _candidate_mean(cards.reshape(len(group), width, -1), mask, sizes)
                critic_input = cards @ params["critic_card_w"] + params["critic_phase_b"][phase]
                if critic_context is not None:
                    critic_input = critic_input + critic_context
                value_state = torch.tanh(critic_input)
                if critic_residual is not None:
                    value_state = value_state + torch.tanh(value_state @ critic_residual + params["critic_residual_b"])
            if side is not None and phase in _CONTEXT_BRANCH:
                side_rows = _padded_candidates(torch, side[side_offset:side_offset + rows], widths, width)
                states = _context_hidden(torch, params, states, side_rows, _CONTEXT_BRANCH[phase],
                                         len(group), width, mask=mask, sizes=sizes)
                side_offset += rows
            # DML supports matrix-matrix multiplication; avoid addmv.
            residual = (states @ params["heads"][phase][:, None]).squeeze(1)
            part = _group_loss(torch, params, group, width, phase, states, residual,
                               tensor, settings, len(steps), actor_total, activity, timing,
                               fixed=fixed, ids=ids, mask=mask, sizes=sizes, value_state=value_state)
            loss = part if loss is None else loss + part
            offset += rows
            state_offset += state_count
        finite.append(torch.isfinite(loss.detach()).to(dtype=loss.dtype))
        if timing is not None:
            backward_start = _record_phase(timing, "forward_loss_host_ns", forward_start)
        loss.backward()
        if timing is not None:
            _record_phase(timing, "backward_host_ns", backward_start)
            timing["candidate_chunks"] += 1
            timing["candidate_groups"] += len(loss_groups)
            timing["candidate_rows"] += offset
    for name, weight in params.items():
        if weight.grad is None:
            weight.grad = torch.zeros_like(weight)
        finite.append(torch.isfinite(weight.grad).all().to(dtype=weight.dtype))
    zero = tensor(0.0)
    flags = [sum(rows, zero) for rows in activity]
    if timing is not None:
        sync_start = perf_counter_ns()
    check = torch.stack(flags + finite).detach().cpu().numpy()
    if timing is not None:
        _record_phase(timing, "finite_activity_sync_host_ns", sync_start)
    if not np.all(check[len(core.KINDS):] == 1):
        raise ValueError("nonfinite Torch PPO loss or gradient")
    return check[:len(core.KINDS)] > 0


def _group_loss(torch, params, group, width, phase, hidden, residual, tensor,
                settings, step_count, actor_total, activity, timing=None, *, fixed=None, ids=None,
                mask=None, sizes=None, value_state=None):
    logits = residual.reshape(len(group), width)
    if timing is not None:
        pack_start = perf_counter_ns()
    valid = None
    if mask is not None:
        policy = np.zeros((len(group), width, 2), dtype=fixed.dtype)
        for row, step in enumerate(group):
            policy[row, :len(step.prior), 0] = step.prior
            policy[row, step.selected, 1] = 1
        policy_rows = tensor(policy)
        prior = policy_rows[:, :, 0]
        valid = mask != 0
    elif fixed is None:
        prior = tensor(np.stack([s.prior for s in group]))
    else:
        policy_rows = fixed.gather(fixed.policy, ids).reshape(len(group), width, 2)
        prior = policy_rows[:, :, 0]
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    logits = logits + prior
    if valid is not None:
        logits = torch.where(valid, logits, torch.full_like(logits, -1e30))
    del prior
    # Elementary operators avoid fused log_softmax/gather backward coverage
    # requirements on DirectML. The detached shift has zero net derivative.
    shifted = logits - logits.detach().max(dim=1, keepdim=True).values
    log_probs = shifted - shifted.exp().sum(dim=1, keepdim=True).log()
    if value_state is None:
        value_state = _candidate_mean(hidden.reshape(len(group), width, -1), mask, sizes)
    values = (value_state @ params["value_w"][:, None]).squeeze(1)
    values = values + params["value_bias"][0]
    if timing is not None:
        pack_start = perf_counter_ns()
    if fixed is None:
        targets = tensor([s.target for s in group])
    else:
        fixed_loss = fixed._take(fixed.loss, ids)
        targets = fixed_loss[:, 0]
    if timing is not None:
        _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
    errors = values - targets
    del targets
    loss = settings["value_coef"] * 0.5 * (errors ** 2).sum() / step_count
    if "aux_w" in params and "critic_aux_w" in params:
        if any(s.aux_target is not None for s in group):
            if fixed is None:
                aux_rows = [s.aux_target for s in group]
                aux_dim = int(params["aux_w"].shape[1])
                aux_mask = tensor([1.0 if row is not None else 0.0 for row in aux_rows])[:, None]
                aux_y = tensor(np.stack([row if row is not None else np.zeros(aux_dim) for row in aux_rows]))
            else:
                aux_mask, aux_y = fixed_loss[:, 3:4], fixed_loss[:, 4:]
            actor_state = _candidate_mean(hidden.reshape(len(group), width, -1), mask, sizes)
            actor_aux_err = (actor_state @ params["aux_w"] + params["aux_b"] - aux_y) * aux_mask
            critic_aux_err = (value_state @ params["critic_aux_w"] + params["critic_aux_b"] - aux_y) * aux_mask
            aux_coef = float(settings.get("aux_coef", 0.1))
            loss = loss + aux_coef * 0.5 * ((actor_aux_err ** 2).mean(dim=1).sum() + (critic_aux_err ** 2).mean(dim=1).sum()) / step_count
    if width > 1:
        probs = log_probs.exp()
        if valid is not None:
            probs = torch.where(valid, probs, torch.zeros_like(probs))
            log_probs = torch.where(valid, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * log_probs).sum(dim=1)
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
        clip = settings["clip"]
        clipped = ((advantages > 0) & (log_ratio > math.log1p(clip))) | (
            (advantages < 0) & (log_ratio < math.log1p(-clip)))
        # Do not exponentiate an irrelevant clipped/zero-advantage branch.
        stopped = clipped | (advantages == 0)
        safe_ratio = torch.where(stopped, torch.zeros_like(log_ratio), log_ratio).exp()
        bound = torch.where(advantages > 0, 1 + clip, 1 - clip)
        policy = torch.where(clipped, -bound * advantages, -safe_ratio * advantages)
        loss = loss + (policy - settings["entropy_coef"] * entropy).sum() / actor_total
        # Match core._batch's actual derivative activity, even if individual
        # decisions cancel, have zero advantages, or every sample is clipped.
        with torch.no_grad():
            slope = torch.where(stopped, torch.zeros_like(policy), policy)
            derivative = (-slope[:, None] * probs + slope[:, None] * selected
                          + settings["entropy_coef"] * probs * (log_probs + entropy[:, None]))
            activity[phase].append((derivative.abs().sum() > 0).to(dtype=loss.dtype))
    return loss


def _adam(torch, params, steps, tensor, *, seed, rate, epochs, batch_size, settings, depth,
          option_batch, timing=None, persist_adam=False, adam_state=None, fixed=None):
    # Explicit Torch Adam keeps core's 0.1/0.001 arithmetic, epsilon outside
    # sqrt(bias-corrected variance), and independent *active* head clocks.
    # A shared torch.optim.Adam head parameter would advance inactive rows.
    if adam_state is None:
        first = {name: torch.zeros_like(weight) for name, weight in params.items()}
        second = {name: torch.zeros_like(weight) for name, weight in params.items()}
        times = np.zeros(len(core.KINDS), dtype=np.int64 if persist_adam else int)
        branch_times = [0, 0]
        obs_times = {}
        iteration = 0
    else:
        iteration = adam_state["adam_iteration"].item()
        times = adam_state["adam_head_times"].copy()
        branch_times = adam_state["adam_branch_times"].tolist()
        obs_times = dict(zip(deep._ROOM_ADAM_OBSERVATIONS, adam_state["adam_obs_times"].tolist()))
        first = {name: tensor(adam_state[f"adam_first_{name}"]) for name in params}
        second = {name: tensor(adam_state[f"adam_second_{name}"]) for name in params}
    if persist_adam:
        minibatches = epochs * ((len(steps) + batch_size - 1) // batch_size)
        if iteration + minibatches > np.iinfo(np.int64).max:
            raise ValueError("Room256 Adam clocks would overflow")
    starting_head_times = times.copy()
    rng = np.random.default_rng(seed)

    def change(name, row, time):
        grad = params[name].grad[row]
        first[name][row] = 0.9 * first[name][row] + 0.1 * grad
        second[name][row] = 0.999 * second[name][row] + 0.001 * grad ** 2
        mean = first[name][row] / (1 - 0.9 ** time)
        variance = second[name][row] / (1 - 0.999 ** time)
        params[name][row] -= rate * mean / (variance.sqrt() + 1e-8)

    for _ in range(epochs):
        order = rng.permutation(len(steps))
        for start in range(0, len(steps), batch_size):
            selection = [steps[index] for index in order[start:start + batch_size]]
            active = _gradients(torch, params, selection, tensor, settings, depth, option_batch, timing,
                                fixed=fixed)
            if timing is not None:
                adam_start = perf_counter_ns()
            iteration += 1
            times[active] += 1
            branches = core._context_branches(selection) if "ctx_self" in params else []
            for branch in branches:
                branch_times[branch] += 1
            observations = core._observation_params(selection) if "obs_up" in params else ()
            for name in observations:
                obs_times[name] = obs_times.get(name, 0) + 1
            with torch.no_grad():
                for name in params:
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
            if timing is not None:
                _record_phase(timing, "adam_host_dispatch_ns", adam_start)
    # Cumulative clocks can be nonzero for heads that had no update here.
    updated_heads = times > starting_head_times
    if not persist_adam:
        return updated_heads
    clocks = {
        "adam_version": np.array(deep._ROOM_ADAM_VERSION, dtype="u1"),
        "adam_iteration": np.array(iteration, dtype="<i8"),
        "adam_head_times": times.astype("<i8", copy=False),
        "adam_branch_times": np.array(branch_times, dtype="<i8"),
        "adam_obs_times": np.array([obs_times.get(name, 0) for name in deep._ROOM_ADAM_OBSERVATIONS], dtype="<i8"),
    }
    return updated_heads, first, second, clocks


def update(model, episodes, *, device, gamma=1.0, gae_lambda=0.95, clip=0.2,
           entropy_coef=0.01, value_coef=0.5, learning_rate=3e-4, epochs=4,
           batch_size=32, seed=0, option_batch=None, phase_timing=None, phase_progress=None,
           replay_after=True, persist_adam=False, adam_state=None):
    """Return (new frozen DeepModel, core-compatible PPO report).

    Room256 float32 GPU callers can opt into a third result, the updated Adam
    state. Pass the previous state with adam_state, or omit it to start at zero.

    All arguments and rollout contracts have core.update semantics. Devices are
    explicit; CUDA/DirectML optimize float32 and return the original float64
    schema. That conversion does not recover lost float32 precision. Reporting
    uses core's CPU64 metrics; device_info is separate from the PPO report.
    option_batch=None preserves the original per-phase/width grouping. A
    positive option_batch limits total candidates in a shared trunk forward;
    it must accommodate every decision's complete set of candidates.

    On success, phase_timing (an optional dict) receives per-update integer
    nanoseconds from the host's perf_counter_ns and integer optimizer counts.
    update_total_host_ns includes the top-level phases. old_cpu64_replay_ns includes chunk packing,
    CPU64 model forward, and per-decision checks/metrics and final aggregation.
    optimizer_total_host_ns
    includes forward_loss_host_ns, backward_host_ns, finite_activity_sync_host_ns,
    adam_host_dispatch_ns, and untimed bookkeeping such as grouping and shuffling.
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
    """
    timing = None
    if phase_timing is not None or phase_progress is not None:
        timing = dict.fromkeys((
            "update_total_host_ns", "preparation_cpu_ns", "old_cpu64_replay_ns",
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
            deep._validate_adam_state(adam_state, model.token_dim, model.visible_dim,
                                      model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth)
    elif adam_state is not None:
        raise ValueError("adam_state requires persist_adam=True")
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
    if not episodes:
        raise ValueError("PPO needs at least one episode")
    steps, forks, deck_credits, failures, openings = core._prepare(model, episodes, gamma, gae_lambda)
    if option_batch is not None and any(len(step.prior) > option_batch for step in steps):
        raise ValueError("option_batch must fit every decision's candidate count")
    settings = dict(clip=clip, entropy_coef=entropy_coef, value_coef=value_coef)
    if timing is not None:
        finish_phase("preparation_cpu_ns", "ppo_prepare")
    reused_steps = sum(step.collected for step in steps)
    if reused_steps:
        audit = [step for step in steps if not step.collected]
        if not audit:
            raise ValueError("Live Room256 inputs require an independent CPU64 replay sample")
        core._batch(model, audit, replay=True, replay_timing=timing, **settings)
        before, counts = core._collected_before(steps, **settings)
    else:
        before, counts, _ = core._batch(model, steps, replay=True, replay_timing=timing, **settings)
    if timing is not None:
        finish_phase("old_cpu64_replay_ns", "old_cpu64", (
            ("old_cpu64_pack", "old_cpu64_pack_ns"),
            ("old_cpu64_forward", "old_cpu64_forward_ns"),
            ("old_cpu64_check", "old_cpu64_check_ns"),
        ))
    resolved = _resolved(device)
    if reused_steps and resolved.dtype != "float32":
        raise ValueError("Live Room256 inputs are packed for the float32 accelerator")
    if persist_adam and (resolved.backend not in ("dml", "cuda") or resolved.dtype != "float32"):
        raise ValueError("persistent Room256 Adam requires a float32 GPU updater")
    torch = _torch()
    with _strict_backend(torch, resolved), torch.enable_grad():
        native = _native_device(torch, resolved)
        dtype = getattr(torch, resolved.dtype)

        def tensor(array):
            return torch.tensor(np.asarray(array), dtype=dtype, device=native)

        if timing is not None:
            finish_phase("device_setup_host_ns", "device_setup")
        params = {name: tensor(weight).requires_grad_() for name, weight in model.params.items()}
        if timing is not None:
            finish_phase("parameter_upload_host_ns", "parameter_upload")
        fixed = None
        if steps and model.architecture in deep.ROOM_ARCHITECTURES:
            pack_start = perf_counter_ns() if timing is not None else 0
            fixed = _RoomInputs(torch, steps, tensor, native, resolved.dtype)
            if timing is not None:
                _record_phase(timing, "minibatch_pack_upload_host_ns", pack_start)
        adam_result = _adam(torch, params, steps, tensor, seed=seed, rate=learning_rate, epochs=epochs,
                            batch_size=batch_size, settings=settings, depth=model.depth,
                            option_batch=option_batch, timing=timing,
                            persist_adam=persist_adam, adam_state=adam_state, fixed=fixed)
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
            adam_state.update({f"adam_{moment}_{name}": moment_tensor.detach().cpu().numpy()
                               for moment, tensors in (("first", first), ("second", second))
                               for name, moment_tensor in tensors.items()})
            del first, second, adam_result
            deep._validate_adam_state(adam_state, model.token_dim, model.visible_dim,
                                      model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth)
        else:
            updated_heads = adam_result
        output = {name: weight.detach().cpu().numpy().astype(np.float64, copy=True)
                  for name, weight in params.items()}
    # No actor update means no change to that head, including float32 upload
    # rounding. Empty failed rollouts likewise preserve every original byte.
    output["heads"][~updated_heads] = model.params["heads"][~updated_heads]
    if "obs_up" in output and resolved.dtype == "float32":
        observations = core._observation_params(steps)
        for name in output:
            if name.startswith("obs_") and name not in observations:
                output[name] = model.params[name]
    if "ctx_self" in output and resolved.dtype == "float32":
        # Adam skips unsupported rows. Carry their original CPU64 bytes across
        # the device conversion, including the two bias tensors.
        unused = set(range(2)).difference(core._context_branches(steps))
        for name, weight in output.items():
            if name.startswith("ctx_"):
                for branch in unused:
                    weight[branch] = model.params[name][branch]
    elif "ctx_up" in output and resolved.dtype == "float32":
        used = {_CONTEXT_BRANCH[s.phase] for s in steps if s.phase in _CONTEXT_BRANCH}
        for branch in range(len(output["ctx_up"])):
            if branch not in used:
                output["ctx_up"][branch] = model.params["ctx_up"][branch]
        if not used:
            for name in ("ctx_down", "ctx_side", "ctx_peer"):
                output[name] = model.params[name]
    trained = model.with_params(output) if steps else model
    if timing is not None:
        finish_phase("readback_export_host_ns", "readback_export")
    if replay_after:
        after, _, _ = core._batch(trained, steps, **settings)
    else:
        # The gradient does not use this second float64 pass. Training skips it.
        after = {"replayed": False}
    delta = trained.params["heads"] - model.params["heads"]
    report = {
        "episodes": len(episodes), "failed_episodes": failures, "steps": len(steps),
        "actor_samples": dict(zip(core.KINDS, counts.tolist())),
        "actor_head_delta": dict(zip(core.KINDS, np.linalg.norm(delta, axis=1).tolist())),
        "deck_steps": sum(opening["step_count"] for opening in openings),
        "open_episodes_with_deck": len(openings), "deck_openings": openings,
        "deck_credit_count": deck_credits,
        "fork_baseline_count": len(forks), "fork_override_count": sum(row["applied"] for row in forks),
        "fork_overrides": forks, "before": before, "after": after,
        "old_policy_replay_steps": len(steps) - reused_steps,
        "old_policy_reused_steps": reused_steps,
    }
    if timing is not None:
        finish_phase("cpu64_post_metrics_ns", "new_cpu64")
        timing["update_total_host_ns"] = phase_start - update_start - progress_ns
        if phase_progress is not None:
            phase_progress("ppo_total", timing["update_total_host_ns"] / 1_000_000_000)
        if phase_timing is not None:
            phase_timing.update(timing)
    return (trained, report, adam_state) if persist_adam else (trained, report)
