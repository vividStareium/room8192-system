"""CPU checks for batched v3 item projection and slab publication."""

from contextlib import nullcontext
import threading
import weakref

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from practice_room.advisor import jc_rollout_inference as ri
from test_phase_b_rollout_opt import decision, ipc_context, request_for, torch_threads
from test_r2_phase_b_concurrent_workers import eventually
from test_r4_phase_a_delta_ipc import config


@pytest.fixture(scope="module")
def compact_model():
    deep = ri.deep
    layout = dict(architecture=deep.ROOM_ARCHITECTURE, token_dim=deep.ROOM_COMPACT_TOKEN_DIM,
                  visible_dim=4, split_policy=False)
    rng = np.random.default_rng(92)
    return deep._model({name: rng.normal(0, 0.02, shape)
                       for name, shape in deep._shapes(**layout).items()}, **layout)


def make_cache(monkeypatch, engine, capacity):
    monkeypatch.setattr(ri, "_item_slab_rows", lambda *_: capacity)
    cache = ri._FixedSlabItemCache(engine, engine.config)
    cache.pin((), engine)
    return cache


def delta_request(cache, episode, ids, *, rows=None, dtype_code=0):
    key = (0, 0, episode)
    phase, pack, cards = decision("event", n_items=5, width=4, compact=True)
    dtype = np.dtype("<f4" if dtype_code else "<f8")
    entry = cache._episodes.get(key)
    if entry is None:
        seq = base = 0
        new_rows = (pack[7] + 0.1 * episode if rows is None else rows).astype(dtype)
    else:
        seq, base = len(entry.deltas), len(entry.cpu_rows)
        new_rows = np.empty((0, ri.deep._ITEM_DIM), dtype=dtype)
    delta = ri._ItemDelta(0, seq, base, new_rows, np.array(ids, dtype="<i4"))
    req = ri._decode_infer_request(ri._encode_infer_request(
        seq + 1, episode, phase, pack, cards, version=3, dtype_code=dtype_code, delta=delta), 0)
    assert cache.prepare(key, req) is None
    return req


def legacy_project(cache, engine, req):
    """Independently replay the old per-request metadata and projection rules."""
    delta, entry, items = req.item_delta, req.item_cache_entry, req.visible_items
    expected = torch.tanh(engine._gemm(engine._to_f(items), engine.vis_item_w))
    if delta is None:
        return expected
    ids = delta.item_ids
    if entry is None or cache._capacity == 0 or cache._precision != (engine.compute_dtype, engine.allow_tf32):
        cache._misses += len(ids)
        return expected
    if entry.gpu_slots is None:
        entry.gpu_slots = np.full(len(entry.cpu_rows), -1, dtype=np.int64)
    missing = ids[entry.gpu_slots[ids] < 0]
    cache._hits += len(ids) - len(missing)
    cache._misses += len(missing)
    unique = sorted(set(missing))
    if len(unique) > cache._free_count:
        for victim in cache._episodes.values():
            if not victim.pinned_count and victim.gpu_slots is not None:
                cache._free_gpu(victim)
                cache._evictions += 1
                if len(unique) <= cache._free_count:
                    break
    admitted = min(len(unique), cache._free_count)
    if admitted:
        start = cache._free_count - admitted
        entry.gpu_slots[unique[:admitted]] = cache._free_slots[start:cache._free_count]
        cache._free_count = start
        cache._peak_occupied = max(cache._peak_occupied, cache._capacity - start)
    return expected


def assert_consistent(cache):
    used = [slot for entry in cache._episodes.values() if entry.gpu_slots is not None
            for slot in entry.gpu_slots if slot >= 0]
    assert cache.telemetry()["item_cache_gpu_slots"] == len(used)
    assert sorted([*used, *cache._free_slots[:cache._free_count]]) == list(range(cache._capacity))


@pytest.mark.parametrize("dtype,atol", [("float64", 1e-12), ("float32", 1e-6)])
@pytest.mark.parametrize("fallback", [None, "zero", "compute_dtype", "tf32"])
def test_occurrence_stats_and_ascending_admission_parity(compact_model, monkeypatch, dtype, atol, fallback):
    engine = ri.BatchedTorchEngine(compact_model, config(dtype=dtype))
    wire = int(dtype == "float32")
    try:
        cold = make_cache(monkeypatch, engine, 1)
        req = delta_request(cold, 1, [1, 1, 0], dtype_code=wire)
        cold.project_batch(engine, engine._gemm, [req])
        assert (cold._hits, cold._misses) == (0, 3)
        np.testing.assert_array_equal(req.item_cache_entry.gpu_slots, [0, -1, -1, -1, -1])
        overflow = delta_request(cold, 1, [1, 1], dtype_code=wire)
        cold.project(engine, engine._gemm, overflow)
        assert (cold._hits, cold._misses) == (0, 5)
        np.testing.assert_array_equal(req.item_cache_entry.gpu_slots, [0, -1, -1, -1, -1])

        cache, oracle = (make_cache(monkeypatch, engine, 0 if fallback == "zero" else 4) for _ in range(2))

        def setup(target, project):
            warm = [delta_request(target, ep, ids, dtype_code=wire)
                    for ep, ids in ((1, [0, 1]), (2, [3]), (3, [2]))]
            # Projection order must not reorder prepare's LRU.
            for index in (1, 2, 0):
                project(target, warm[index])
            target.unpin([(0, 0, 1), (0, 0, 2)])
            full_table = make_cache(monkeypatch, engine, 0)
            full_table._cpu_limit = 0
            legacy, _ = request_for(width=3, n_items=2, compact=True)
            requests = [warm[0], delta_request(target, 3, [2], dtype_code=wire),
                        delta_request(target, 4, [4, 2, 2, 0, 1, 3], dtype_code=wire), legacy,
                        delta_request(target, 4, [0, 4, 4, 1, 4], dtype_code=wire),
                        delta_request(full_table, 5, [1, 1, 0], dtype_code=wire)]
            assert requests[-1].item_cache_entry is None
            if fallback == "compute_dtype":
                target._precision = (torch.bfloat16, engine.allow_tf32)
            if fallback == "tf32":
                target._precision = (engine.compute_dtype, not engine.allow_tf32)
            return requests

        requests = setup(cache, lambda target, req: target.project_batch(engine, engine._gemm, [req]))
        expected_reqs = setup(oracle, lambda target, req: legacy_project(target, engine, req))
        expected = torch.cat([legacy_project(oracle, engine, req) for req in expected_reqs])
        gemm_sizes = []

        def gemm(left, right):
            gemm_sizes.append(len(left))
            return engine._gemm(left, right)

        actual = cache.project_batch(engine, gemm, requests)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
        assert gemm_sizes == [10 if fallback is None else 13]
        assert cache.telemetry() == oracle.telemetry()
        assert list(cache._episodes) == list(oracle._episodes)
        np.testing.assert_array_equal(cache._free_slots, oracle._free_slots)
        for key, entry in cache._episodes.items():
            np.testing.assert_array_equal(entry.gpu_slots, oracle._episodes[key].gpu_slots)
        assert_consistent(cache)
        if fallback is None:
            assert (cache._hits, cache._misses, cache._evictions) == (5, 16, 2)
            assert cache._episodes[0, 0, 4].gpu_slots[4] == -1
            resident = delta_request(cache, 4, [2, 0, 1, 0], dtype_code=wire)
            expected_resident = torch.tanh(engine._gemm(engine._to_f(resident.visible_items), engine.vis_item_w))
            torch.testing.assert_close(cache.project_batch(engine, gemm, [resident]), expected_resident,
                                       atol=atol, rtol=0)
            assert gemm_sizes == [10]
    finally:
        engine.close()


@pytest.mark.parametrize("dtype,wire,overflow", [("float32", 1, False), ("float64", 0, False),
                                                ("float32", 0, True), ("bfloat16", 0, True)])
def test_safe_cast_skip_and_narrowing_overflow_rejection(compact_model, monkeypatch, dtype, wire, overflow):
    engine = ri.BatchedTorchEngine(compact_model, config(dtype=dtype))
    engine.item_cache = cache = make_cache(monkeypatch, engine, 2)
    scans = []
    pack_finite = engine._pack_finite

    def observe(arrays, field):
        try:
            return pack_finite(arrays, field)
        finally:
            scans.append(field)

    monkeypatch.setattr(engine, "_pack_finite", observe)
    try:
        rows = np.full((1, ri.deep._ITEM_DIM), 1e100 if overflow else 0.1)
        req = delta_request(cache, 6, [0], rows=rows, dtype_code=wire)
        assert not req.visible_items.flags.writeable and np.isfinite(req.visible_items).all()
        if overflow:
            with pytest.raises(ri._NumericalError, match="nonfinite visible_state items"):
                engine.infer_batch([req])
        else:
            assert len(engine.infer_batch([req])[0]) == 1
        assert scans.count("visible_state items") == int(overflow)
        if overflow:
            assert cache._misses == 0 and req.item_cache_entry.gpu_slots is None

        for bad in (np.nan, np.inf):
            noncached, _ = request_for(width=3, n_items=1, compact=True)
            noncached.visible_items = np.full_like(noncached.visible_items, bad)
            assert noncached.item_cache_entry is None
            # Keep the delta path active while placing the non-cached row first.
            scans.clear()
            with pytest.raises(ri._NumericalError, match="nonfinite visible_state items"):
                engine.infer_batch([noncached, req])
            assert scans.count("visible_state items") == 1
    finally:
        engine.close()


@pytest.mark.parametrize("failure", ["projection", "slab-write"])
@pytest.mark.parametrize("warm", [False, True])
def test_atomic_slot_publish_on_projection_or_slab_write_failure(compact_model, monkeypatch, failure, warm):
    engine = ri.BatchedTorchEngine(compact_model, config())
    cache = make_cache(monkeypatch, engine, 2)
    try:
        old_entry = None
        if warm:
            old = delta_request(cache, 1, [0])
            cache.project(engine, engine._gemm, old)
            old_entry = old.item_cache_entry
            cache.unpin([(0, 0, 1)])
        req = delta_request(cache, 2, [1, 0, 1])
        entry = req.item_cache_entry
        free_before = cache._free_slots.copy()
        occupied_before = cache._capacity - cache._free_count
        index_copy = torch.Tensor.index_copy_

        def assert_unpublished():
            assert entry.gpu_slots is None
            assert cache._capacity - cache._free_count == occupied_before
            np.testing.assert_array_equal(cache._free_slots, free_before)
            if warm:
                np.testing.assert_array_equal(old_entry.gpu_slots, [1, -1, -1, -1, -1])

        def broken_write(tensor, dim, index, src):
            if tensor is cache._slab:
                assert_unpublished()
                # Simulate a kernel that overwrites a slot before failing.
                index_copy(tensor, dim, index[-1:], src[-1:])
                raise RuntimeError("injected slab-write failure")
            return index_copy(tensor, dim, index, src)

        def gemm(left, right):
            assert_unpublished()
            if failure == "projection":
                raise RuntimeError("injected projection failure")
            return engine._gemm(left, right)

        with monkeypatch.context() as patch:
            if failure == "slab-write":
                patch.setattr(torch.Tensor, "index_copy_", broken_write)
            with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
                cache.project_batch(engine, gemm, [req])
        if failure == "projection" or not warm:
            assert_unpublished()
        else:
            assert entry.gpu_slots is old_entry.gpu_slots is None
            assert cache._free_count == cache._capacity
        assert_consistent(cache)
        hits, misses = cache._hits, cache._misses
        expected = torch.tanh(engine._gemm(engine._to_f(req.visible_items), engine.vis_item_w))
        torch.testing.assert_close(cache.project_batch(engine, engine._gemm, [req]), expected, atol=1e-12, rtol=0)
        assert (cache._hits, cache._misses) == (hits, misses + 3)
        assert_consistent(cache)
        cache.project_batch(engine, engine._gemm, [req])
        assert (cache._hits, cache._misses) == (hits + 3, misses + 3)
    finally:
        engine.close()


class ProjectionLifetime(TorchDispatchMode):
    """Track CPU tensor lifetimes at the same operator boundaries as CUDA."""

    def __init__(self, cache, item_count):
        self.cache = cache
        self.item_indices_bytes = item_count * np.dtype(np.int64).itemsize
        self.refs = []
        self.peak = 0
        self.copies = []

    def track(self, tensor, kind):
        self.refs.append((weakref.ref(tensor), kind, tensor.numel() * tensor.element_size()))
        self.measure()
        return tensor

    def live(self, kind):
        return sum(ref() is not None for ref, tag, _ in self.refs if tag == kind)

    def measure(self):
        self.peak = max(self.peak, self.item_indices_bytes +
                        sum(size for ref, _, size in self.refs if ref() is not None))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        ops = torch.ops.aten
        if func == ops.index_select.default:
            assert self.live("input") == self.live("conversion") == self.live("gather") == 0
            assert self.live("index") == 1
        if func == ops.index_copy_.default:
            assert self.live("input") == self.live("conversion") == 0
            assert self.live("gather") == self.live("index") == 1
            self.copies.append("slab" if args[0] is self.cache._slab else "assembly")
        self.measure()
        result = func(*args, **(kwargs or {}))
        if func == ops.index_select.default:
            return self.track(result, "gather")
        if func in (ops._to_copy.default, ops.mm.default):
            return self.track(result, "conversion")
        if func in (ops.tanh.default, ops.new_empty.default):
            return self.track(result, "projection")
        return result


def test_small_w4_mixed_precision_budget_and_r8_1_shadow_compat(compact_model, ipc_context, monkeypatch):
    cfg = config(dtype="bfloat16", audit_episode_id=900, request_timeout_s=5)
    engine = ri.BatchedTorchEngine(compact_model, cfg)
    cache = make_cache(monkeypatch, engine, 2)
    to_f, to_i64 = engine._to_f, engine._to_i64

    def check_budget(requests, expected_copies, projected_count):
        items = np.concatenate([req.visible_items for req in requests])
        expected = torch.tanh(engine._gemm(to_f(items), engine.vis_item_w))
        tracker = ProjectionLifetime(cache, len(items))
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_to_f", lambda array: tracker.track(to_f(array), "input"))
            patch.setattr(engine, "_to_i64", lambda array: tracker.track(to_i64(array), "index"))
            with torch.inference_mode(), tracker:
                actual = cache.project_batch(engine, engine._gemm, requests)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
        assert tracker.copies == expected_copies
        state_bytes = np.dtype(engine.numpy_dtype).itemsize
        assert [size for _, tag, size in tracker.refs if tag == "input"] == [projected_count * 24 * state_bytes]
        assert tracker.peak <= len(items) * (24 + 4 * 4) * state_bytes
        assert_consistent(cache)

    try:
        assert engine.vis_item_w.shape == (24, 4)
        assert engine.compute_dtype == torch.bfloat16 and engine.state_dtype == torch.float32
        cache.project(engine, engine._gemm, delta_request(cache, 1, [0], dtype_code=1))
        legacy, _ = request_for(width=3, n_items=2, compact=True)
        requests = [delta_request(cache, 1, [4, 0, 2, 4, 1, 3], dtype_code=1), legacy,
                    delta_request(cache, 1, [0, 4, 1, 4], dtype_code=1)]
        check_budget(requests, ["slab", "assembly", "assembly"], 6)
        # A full pinned slab and entirely new rows maximize GEMM input bytes.
        check_budget([delta_request(cache, 2, [4, 3, 2, 1, 0], dtype_code=1), legacy], [], 7)
    finally:
        engine.close()

    entered, unblock = threading.Event(), threading.Event()
    phase, pack, cards = decision("event", width=4, n_items=5, compact=True)
    run_shadow = ri._run_shadow
    monkeypatch.setattr(ri, "_probe_threadpoolctl", lambda: None)
    monkeypatch.setattr(ri, "_single_thread_blas", lambda _: nullcontext())
    prepared = []
    prepare = ri._FixedSlabItemCache.prepare

    def observe_prepare(cache, key, req):
        result = prepare(cache, key, req)
        prepared.append(req)
        return result

    def inspect_shadow(reference, lock, controller, policy, samples):
        [(req, _, logits, value)] = samples
        assert req.item_cache_entry is req.item_delta is None
        assert len(prepared) == 1
        actual_fields = ri._shadow_arrays(req)
        for snapshot, original in zip(actual_fields, ri._shadow_arrays(prepared[0]), strict=True):
            assert snapshot.flags.owndata and not snapshot.flags.writeable
            assert not np.shares_memory(snapshot, original)
            np.testing.assert_array_equal(snapshot, original)
        assert not logits.flags.writeable and not value.flags.writeable
        entered.set()
        assert unblock.wait(5)
        np.testing.assert_array_equal(req.visible_items, pack[7])
        return run_shadow(reference, lock, controller, policy, samples)

    monkeypatch.setattr(ri, "_run_shadow", inspect_shadow)
    monkeypatch.setattr(ri._FixedSlabItemCache, "prepare", observe_prepare)
    with ri.BatchedRolloutServer(compact_model, cfg, max_workers=1, mp_context=ipc_context) as server:
        client = ri.RolloutInferenceClient.attach(server.worker_endpoint(), close_others=False)
        try:
            with client.episode_scope(7):
                client.infer(phase, pack, cards)
                assert entered.wait(5)
                assert server.telemetry()["item_cache_gpu_slots"] == 2
            eventually(lambda: server.telemetry()["item_cache_cpu_bytes"] == 0)
            metrics = server.telemetry()
            assert metrics["shadow_pending"] == 1 and metrics["item_cache_gpu_slots"] == 0
            assert not prepared[0].item_cache_entry.cpu_rows
        finally:
            unblock.set()
            client.close()
        metrics = server.drain_round()
        assert metrics["shadow_async_active"]
        assert metrics["shadow_requests"] == metrics["shadow_submitted"] == 1
