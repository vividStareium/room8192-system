"""Round 4A delta IPC, cache lifetime, precision and wire-size regressions."""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import random
import threading
from time import perf_counter
from timeit import repeat
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_rollout_inference as ri
from practice_room.advisor import jc_visible_cache as visible
from test_phase_a_ppo_opt import model, torch_threads
from test_phase_b_rollout_opt import decision, ipc_context
from test_r2_phase_b_concurrent_workers import eventually


def config(enabled=True, dtype="float64", **changes):
    env = {ri.ENV_MODE: "cpu-ref", ri.ENV_DTYPE: dtype, ri.ENV_ITEM_DELTA: str(int(enabled))}
    return replace(ri.resolve_config(env), item_cache_soft_mib=2, **changes)


def attach(server, stack, version=None):
    endpoint = list(server.worker_endpoint())
    if version is not None:
        endpoint[3] = version
    client = ri.RolloutInferenceClient.attach(endpoint, close_others=False)
    stack.callback(client.close)
    return client


def with_rows(pack, rows):
    return (*pack[:7], rows, np.array([[len(rows)]], dtype=np.int64))


def assert_output(got, expected, atol=1e-12):
    np.testing.assert_allclose(got[0], expected[0], atol=atol, rtol=0)
    assert abs(got[1] - expected[1]) <= atol


def policy_kl(expected, actual):
    log_p = expected - np.logaddexp.reduce(expected)
    log_q = actual - np.logaddexp.reduce(actual)
    return max(0.0, float(np.sum(np.exp(log_p) * (log_p - log_q))))


@pytest.mark.parametrize(("dtype", "atol", "slab_dtype"), [
    ("float64", 1e-12, torch.float64),
    ("float32", 1e-6, torch.float32),
    ("bfloat16", None, torch.float32),
])
def test_multistep_parity_hits_and_wire_savings(model, ipc_context, dtype, atol, slab_dtype):
    rng = np.random.default_rng(602)
    pool = rng.normal(0, 0.2, (440, ri.deep._ITEM_DIM))
    decisions = []
    for turn in range(25):
        phase, pack, indices = decision(("event", "turn", "shop_final")[turn % 3], width=3, compact=turn % 2 == 0)
        order = rng.permutation(200 + 10 * turn)
        order[-1] = order[0]  # Multiplicity and nonsequential row IDs matter to the reduction.
        decisions.append((phase, with_rows(pack, pool[order]), indices))

    results = []
    elapsed = []
    for enabled in (False, True):
        cfg = config(enabled, dtype, deterministic=True)
        with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
            client = attach(server, stack)
            assert client._version == (ri.PROTOCOL_VERSION_V3 if enabled else ri.PROTOCOL_VERSION_V2)
            started = perf_counter()
            with ri.use_client(client), ri.episode_scope(23):
                results.append([client.infer(*step) for step in decisions])
                if enabled:
                    assert server._item_cache._slab.dtype == slab_dtype
            elapsed.append(perf_counter() - started)
            server.drain_round()
            metrics = server.telemetry()

    kls = []
    for expected, actual in zip(*results, strict=True):
        if atol is not None:
            assert_output(actual, expected, atol)
        else:
            assert abs(actual[1] - expected[1]) <= 1e-6
        kls.append(policy_kl(expected[0], actual[0]))
    assert max(kls) < 1e-7
    v2_bytes = sum(len(ri._encode_infer_request(i, 23, phase, pack, ids, version=2))
                   for i, (phase, pack, ids) in enumerate(decisions, 1))
    v3_bytes = metrics["ipc_v3_bytes"]
    assert metrics["ipc_v2_equivalent_bytes"] == v2_bytes
    assert metrics["ipc_v3_bytes_saved"] == v2_bytes - v3_bytes > v2_bytes * 0.5
    assert metrics["item_cache_hit_rate"] > 0.80
    assert metrics["item_cache_resyncs"] == metrics["item_cache_cpu_bytes"] == metrics["item_cache_gpu_slots"] == 0
    print(f"{dtype}: v2 {v2_bytes:,} B, v3 {v3_bytes:,} B ({v2_bytes / v3_bytes:.2f}x wire ratio), "
          f"{elapsed[0] / elapsed[1]:.2f}x wall speed, max KL {max(kls):.3g}, "
          f"hit rate {metrics['item_cache_hit_rate']:.2%}")


def test_raw_byte_mutation_and_fixed_slab_for_100_requests(model, ipc_context):
    phase, pack, ids = decision("event", n_items=8, width=3, compact=True)
    rows = pack[7]
    cfg = config(deterministic=True)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        legacy = ri.BatchedTorchEngine(model, replace(cfg, item_delta=False))
        stack.callback(legacy.close)
        cache = server._item_cache
        pointer = cache._slab.data_ptr()
        with client.episode_scope(5):
            table = client._episode_tables[5]
            for step in range(100):
                raw_before = rows[0].tobytes()
                rows[0, 0] += 0.125
                actual = client.infer(phase, pack, ids)
                assert table.row_ids[rows[0].tobytes()] == (0 if not step else step + 7)
                if step:
                    assert table.row_ids[raw_before] != table.row_ids[rows[0].tobytes()]
                baseline = ri._decode_infer_request(ri._encode_infer_request(1, 5, phase, pack, ids), 0)
                assert_output(actual, legacy.infer_batch([baseline])[0][0])
                assert cache._slab.data_ptr() == pointer
                assert cache._slab.dtype == torch.float64
            assert table.confirmed_count == 107
            assert server.telemetry()["item_cache_gpu_slots"] == 107
            assert server.telemetry()["item_cache_cpu_bytes"] == 107 * 24 * 8
            cached = cache._episodes[0, 0, 5]
        eventually(lambda: server.telemetry()["item_cache_cpu_bytes"] == 0)
        assert not table.rows and not table.row_ids
        assert not cached.cpu_rows and not cached.deltas
        assert server.telemetry()["item_cache_gpu_slots"] == 0


def exchange_delta(client, episode_id, phase, pack, ids, delta, dtype_code=0):
    return client._exchange_infer(episode_id, lambda request_id: ri._encode_infer_request(
        request_id, episode_id, phase, pack, ids, version=3, dtype_code=dtype_code, delta=delta,
    ))


def test_v3_framing_sequence_idempotency_and_per_request_resync(model, ipc_context):
    phase, pack, cards = decision("event", width=7, n_items=5, compact=True)
    delta = ri._ItemDelta(0, 0, 0, pack[7].astype("<f4"), np.array([4, 1, 4, 2], dtype="<i4"))
    cfg = config(dtype="float32", deterministic=True)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
        # Exercise the CUDA wire dtype on a CPU-only host.
        server._dtype_code = 1
        client = attach(server, stack)
        v3 = ri._encode_infer_request(3, 7, phase, pack, cards, version=3, dtype_code=1, delta=delta)
        req = ri._decode_infer_request(v3, 0)
        assert req.visible_items is None
        assert req.item_delta.new_rows.dtype == np.dtype("<f4")
        np.testing.assert_array_equal(req.card_indices, cards)
        np.testing.assert_array_equal(req.side, pack[5].astype("<f4"))
        np.testing.assert_array_equal(req.item_delta.item_ids, delta.item_ids)
        for invalid in (v3[:ri._INFER_STRUCT_V3.size - 1], v3[:-1], v3 + b"x"):
            with pytest.raises(ri._RolloutContractError, match="truncated|payload_length"):
                ri._decode_infer_request(invalid, 0)
        empty = delta.new_rows[:0]

        def exchange(item_delta):
            return exchange_delta(client, 7, phase, pack, cards, item_delta, dtype_code=1)

        def rejected(item_delta, reason):
            reply = exchange(item_delta)
            assert reply[0] == ri._MSG_RESYNC
            assert reason in reply[ri._RESYNC_STRUCT.size:].decode()

        rejected(replace(delta, seq=1), "absent")
        original = client._decode_result(exchange(delta), len(pack[0]))
        next_delta = replace(delta, seq=1, base_count=5, new_rows=empty)
        assert_output(client._decode_result(exchange(next_delta), len(pack[0])), original)
        assert_output(client._decode_result(exchange(delta), len(pack[0])), original)
        assert server.telemetry()["item_cache_cpu_bytes"] == 5 * 24 * 4
        rejected(replace(next_delta, seq=3), "sequence or base count")
        rejected(replace(next_delta, seq=2, base_count=4), "sequence or base count")
        rejected(replace(next_delta, seq=2, item_ids=np.array([5], dtype="<i4")), "outside")
        rejected(replace(next_delta, seq=2, item_ids=np.array([-1], dtype="<i4")), "outside")
        rejected(replace(delta, new_rows=delta.new_rows + 1), "duplicate delta differs")
        rejected(replace(delta, generation=2), "generation mismatch")
        assert_output(client._decode_result(exchange(replace(delta, generation=3)), len(pack[0])), original)
        assert server.telemetry()["item_cache_resyncs"] == 7
        assert server.telemetry()["fatal_error"] is None


def test_pinned_batches_with_tiny_cache_and_full_resync(model, ipc_context, monkeypatch):
    # One GPU episode, two CPU episodes, and four concurrent decisions.
    monkeypatch.setattr(ri, "_item_slab_rows", lambda *_: 8)
    phase, pack, ids = decision("turn", n_items=8, width=3)
    cfg = config(batch_wait_ms=100, max_batch_decisions=4)
    barrier = threading.Barrier(4, timeout=10)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, worker_concurrency=4,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        cache = server._item_cache
        cache._cpu_limit = 2 * (cache._ENTRY_BYTES + 8 * (24 * 8 + cache._ROW_METADATA_BYTES)
                                + 2 * cache._DELTA_BYTES)
        client = attach(server, stack)
        legacy = ri.BatchedTorchEngine(model, config(False, deterministic=True))
        stack.callback(legacy.close)
        expected = {}
        for ep in range(4):
            step = with_rows(pack, pack[7] + 0.01 * ep)
            req = ri._decode_infer_request(ri._encode_infer_request(1, ep, phase, step, ids), 0)
            expected[ep] = (step, legacy.infer_batch([req])[0][0])
        project_batch = cache.project_batch
        free_gpu = cache._free_gpu
        pinned_batches = []
        overflow_batches = []
        projecting = False

        def check_free(entry):
            if projecting:
                assert not entry.pinned_count
            free_gpu(entry)

        def check_pins(engine, gemm, requests):
            nonlocal projecting
            active = {id(req.item_cache_entry) for req in requests}
            with cache._lock:
                protected = []
                for entry in cache._episodes.values():
                    if entry.pinned_count:
                        slots = None if entry.gpu_slots is None else entry.gpu_slots.copy()
                        rows = None if slots is None else cache._slab[slots[slots >= 0]].clone()
                        protected.append((entry, slots, rows))
            pinned_batches.append(len(protected))
            projecting = True
            try:
                result = project_batch(engine, gemm, requests)
            finally:
                projecting = False
            with cache._lock:
                for entry, slots, rows in protected:
                    assert entry.pinned_count
                    if slots is not None:
                        present = slots >= 0
                        np.testing.assert_array_equal(entry.gpu_slots[present], slots[present])
                        torch.testing.assert_close(cache._slab[slots[present]], rows, atol=0, rtol=0)
                        if id(entry) not in active:
                            np.testing.assert_array_equal(entry.gpu_slots, slots)
                assert 0 <= cache._free_count <= cache._capacity
                assert cache._cpu_used <= cache._cpu_limit
                occupied = [slot for entry in cache._episodes.values() if entry.gpu_slots is not None
                            for slot in entry.gpu_slots if slot >= 0]
                assert sorted([*occupied, *cache._free_slots[:cache._free_count]]) == list(range(cache._capacity))
                overflow_batches.append(any(req.item_cache_entry is not None and
                                            np.any(req.item_cache_entry.gpu_slots[req.item_delta.item_ids] < 0)
                                            for req in requests if len(req.visible_items)))
            return result

        monkeypatch.setattr(cache, "_free_gpu", check_free)
        monkeypatch.setattr(cache, "project_batch", check_pins)

        def episode(ep):
            rng = random.Random(ep)
            reference_rng = random.Random(ep)
            step, output = expected[ep]
            with client.episode_scope(ep):
                for _ in range(5):
                    barrier.wait()
                    before = rng.getstate()
                    assert_output(client.infer(phase, step, ids), output)
                    assert rng.getstate() == before
                    assert rng.random() == reference_rng.random()
                barrier.wait()

        with ThreadPoolExecutor(4) as threads:
            list(threads.map(episode, range(4)))
        server.drain_round()
        metrics = server.telemetry()
        assert max(pinned_batches) > 1
        assert any(overflow_batches)
        assert metrics["multi_episode_batches"] and metrics["item_cache_resyncs"] > 0
        assert metrics["item_cache_gpu_slots"] == metrics["item_cache_cpu_bytes"] == 0
        assert metrics["total_requests"] == 20
        assert client.requests == 20 + metrics["item_cache_resyncs"]


def test_gpu_eviction_recomputes_from_cpu_without_resync(model, ipc_context, monkeypatch):
    monkeypatch.setattr(ri, "_item_slab_rows", lambda *_: 8)
    phase, pack, ids = decision("event", n_items=8, width=3)
    with ri.BatchedRolloutServer(model, config(deterministic=True), max_workers=1,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        with client.episode_scope(11):
            expected = client.infer(phase, pack, ids)
            with client.episode_scope(12):
                client.infer(phase, with_rows(pack, pack[7] + 1), ids)
                assert server._item_cache._episodes[0, 0, 11].gpu_slots is None
                assert_output(client.infer(phase, pack, ids, episode_id=11), expected)
                assert server._item_cache._episodes[0, 0, 12].gpu_slots is None
                assert server.telemetry()["item_cache_cpu_bytes"] == 2 * 8 * 24 * 8
        server.drain_round()
        assert server.telemetry()["item_cache_evictions"] == 2
        assert server.telemetry()["item_cache_resyncs"] == 0


def test_resync_reuses_wire_snapshot_and_retries_at_most_once(model, ipc_context, monkeypatch):
    phase, pack, cards = decision("event", n_items=8, width=3)
    baseline = ri.BatchedTorchEngine(model, config(False, deterministic=True))
    try:
        req = ri._decode_infer_request(ri._encode_infer_request(1, 25, phase, pack, cards), 0)
        expected = baseline.infer_batch([req])[0][0]
    finally:
        baseline.close()
    with ri.BatchedRolloutServer(model, config(deterministic=True), max_workers=1,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        cache = server._item_cache
        prepare = cache.prepare
        requests = []

        def inject(key, req):
            requests.append(req)
            if len(requests) == 1:
                pack[0].fill(10)
                pack[7].fill(20)
            if len(requests) != 2:
                return ri._RESYNC_STRUCT.pack(ri._MSG_RESYNC, req.req_id, req.item_delta.generation, 0)
            return prepare(key, req)

        monkeypatch.setattr(cache, "prepare", inject)
        with client.episode_scope(25):
            assert_output(client.infer(phase, pack, cards), expected)
            with pytest.raises(RuntimeError, match="resync retry was rejected"):
                client.infer(phase, pack, cards)
        assert [req.item_delta.generation for req in requests] == [0, 1, 1, 2]
        assert [req.item_delta.seq for req in requests] == [0, 0, 1, 0]
        assert [req.item_delta.base_count for req in requests] == [0, 0, 8, 0]


def test_zero_capacity_resync_and_legacy_audit_lanes(model, ipc_context):
    phase, pack, ids = decision("event", n_items=8, width=4)
    cfg = replace(config(dtype="bfloat16", audit_episode_id=17), item_cache_soft_mib=0, item_cpu_cache_mib=0)
    with ri.BatchedRolloutServer(model, cfg, max_workers=3, mp_context=ipc_context) as server, ExitStack() as stack:
        delta_client, v1, v2 = (attach(server, stack, version) for version in (3, 1, 2))
        v2_audit = v2.infer(phase, pack, ids, episode_id=17)
        v1_fast = v1.infer(phase, pack, ids, episode_id=18)
        with delta_client.episode_scope(17):
            for _ in range(3):
                assert_output(delta_client.infer(phase, pack, ids), v2_audit)
        with delta_client.episode_scope(18):
            for _ in range(3):
                assert_output(delta_client.infer(phase, pack, ids), v1_fast)
        server.drain_round()
        metrics = server.telemetry()
        assert metrics["item_cache_resyncs"] == 4
        assert metrics["item_cache_slab_bytes"] == metrics["item_cache_cpu_bytes"] == 0
        assert metrics["fp64_audit_requests"] == 4
        assert metrics["shadow_requests"] == 4


def test_scope_exit_waits_for_in_flight_and_disconnect_discards(model, ipc_context, monkeypatch):
    phase, pack, ids = decision("turn", n_items=8, width=3)
    entered = threading.Event()
    unblock = threading.Event()
    exiting = threading.Event()
    original = ri.BatchedTorchEngine.infer_batch

    def blocked(self, requests):
        if requests[0].episode_id == 41:
            entered.set()
            assert unblock.wait(10)
        return original(self, requests)

    monkeypatch.setattr(ri.BatchedTorchEngine, "infer_batch", blocked)
    with ri.BatchedRolloutServer(model, config(), max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        with ThreadPoolExecutor(2) as pool:
            def scoped():
                with client.episode_scope(41):
                    request = pool.submit(client.infer, phase, pack, ids, episode_id=41)
                    assert entered.wait(5)
                    exiting.set()
                return request.result()

            finished = pool.submit(scoped)
            try:
                assert exiting.wait(5)
                eventually(lambda: client._episode_tables[41].closing)
                assert not finished.done()
                assert server._item_cache._episodes[0, 0, 41].pinned_count == 1
            finally:
                unblock.set()
            finished.result(timeout=5)
        eventually(lambda: server.telemetry()["item_cache_cpu_bytes"] == 0)
        assert server.telemetry()["item_cache_gpu_slots"] == 0
        with client.episode_scope(42):
            client.infer(phase, pack, ids)
            assert server.telemetry()["item_cache_gpu_slots"] == 8
            client._conn.close()  # EOF without EP_END or BYE.
            eventually(lambda: server.telemetry()["connected_workers"] == 0)
            assert server.telemetry()["item_cache_cpu_bytes"] == server.telemetry()["item_cache_gpu_slots"] == 0


def test_worker_exit_releases_cache_even_if_pipe_is_still_open(model, ipc_context, monkeypatch):
    phase, pack, ids = decision("turn", n_items=8, width=3)
    worker = SimpleNamespace(pid=os.getpid() + 1, exitcode=None)
    monkeypatch.setattr(ri.multiprocessing, "active_children", lambda: [worker])
    with ri.BatchedRolloutServer(model, config(), max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
        conn = server.worker_endpoint()[1][0]
        conn.send_bytes(ri._HELLO_STRUCT.pack(ri._MSG_HELLO, 3, 0, worker.pid) + ri._checkpoint_token(None))
        assert conn.poll(5) and conn.recv_bytes()[0] == ri._MSG_ACK
        client = ri.RolloutInferenceClient(conn, slot=0, timeout_s=5)
        client._version = ri.PROTOCOL_VERSION_V3
        stack.callback(client.close)
        delta = ri._EpisodeItemDeltaTable(0, None).build(pack, np.dtype("<f8"))
        assert exchange_delta(client, 42, phase, pack, ids, delta)[0] == ri._MSG_RESULT
        assert server.telemetry()["item_cache_gpu_slots"] == 8
        worker.exitcode = 1
        eventually(lambda: server.telemetry()["connected_workers"] == 0)
        assert not conn.closed
        assert server.telemetry()["item_cache_cpu_bytes"] == server.telemetry()["item_cache_gpu_slots"] == 0


def test_round_drain_release_rebind_and_fatal_cleanup(model, ipc_context):
    phase, pack, ids = decision("event", n_items=8, width=3)
    cfg = config(deterministic=True)
    delta = ri._EpisodeItemDeltaTable(1, "first").build(pack, np.dtype("<f8"))
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context,
                                 checkpoint_sha="first", round_id=1) as server, ExitStack() as stack:
        client = attach(server, stack)
        assert exchange_delta(client, 21, phase, pack, ids, delta)[0] == ri._MSG_RESULT
        assert server.telemetry()["item_cache_gpu_slots"] == 8
        server.drain_round()
        assert server.telemetry()["item_cache_cpu_bytes"] == server.telemetry()["item_cache_gpu_slots"] == 0
        assert server.telemetry()["item_cache_slab_bytes"] > 0
        assert exchange_delta(client, 21, phase, pack, ids, delta)[0] == ri._MSG_RESULT
        server.release_engine()
        assert server.telemetry()["item_cache_cpu_bytes"] == server.telemetry()["item_cache_slab_bytes"] == 0
        server.activate_round(model, cfg, checkpoint_sha="second", round_id=2)
        client.rebind(2, "second")
        with client.episode_scope(21):
            client.infer(phase, pack, ids)
            table = client._episode_tables[21]
            assert (table.round_id, table.policy_version, table.generation, table.confirmed_count) == (2, "second", 0, 8)
            with client._write_lock:
                client._conn.send_bytes(b"\xff")
            eventually(lambda: server.telemetry()["fatal_error"] is not None)
            eventually(lambda: server.telemetry()["item_cache_slab_bytes"] == 0)
            assert server.telemetry()["item_cache_cpu_bytes"] == server.telemetry()["item_cache_gpu_slots"] == 0


def test_config_and_decimal_vram_budget():
    default = ri.resolve_config({})
    assert not default.item_delta and "item_delta" not in default.info()
    assert (default.item_cache_soft_mib, default.item_cache_hard_mib, default.item_cpu_cache_mib) == (128, 256, 64)
    for value in ("1", "true", "on"):
        assert ri.resolve_config({ri.ENV_ITEM_DELTA: value}).item_delta
    with pytest.raises(ValueError, match="soft MiB"):
        ri.resolve_config({ri.ENV_ITEM_DELTA: "1", ri.ENV_ITEM_CACHE_SOFT_MIB: "129",
                           ri.ENV_ITEM_CACHE_HARD_MIB: "128"})
    with pytest.raises(ValueError, match="hard MiB"):
        replace(default, item_cache_hard_mib=257)
    assert replace(default, backend="cuda", item_cache_hard_mib=512).item_cache_hard_mib == 512
    budget = cuda.CudaMemoryBudget(total_bytes=24_000_000_000, allocated_bytes=19_999_500_000,
                                   free_bytes=4_000_500_000)
    assert (budget.target, budget.admission, budget.absolute) == (20_000_000_000, 22_000_000_000, 24_000_000_000)
    engine = SimpleNamespace(_budget=budget, _width=64, max_batch_options=64,
                             config=SimpleNamespace(max_batch_decisions=2), numpy_dtype=np.float32)
    working = budget.estimate_working_set(64, 64, 2, 4, 16)
    assert ri._item_slab_rows(engine, 512 * cuda.MIB, 512) == (500_000 - working) // 512
    engine._width = 4096
    assert ri._item_slab_rows(engine, 128 * cuda.MIB, 512) == 0


def test_sorted_keys_equivalence_and_history_microbenchmark(monkeypatch):
    def legacy(value):
        return sorted(value, key=lambda key: (type(key).__name__, key))

    class ReverseStr(str):
        def __lt__(self, other):
            return str.__gt__(self, other)

    for mapping in ({}, {"z": 1, "a": 2}, {2: 1, -1: 2}, {"1": 1, 1: 2, "a": 3, -5: 4},
                    {-5: 1, True: 2, "a": 3}, {False: 1, True: 2}, {2.5: 1, "str": 2, 1: 3},
                    {ReverseStr("a"): 1, "z": 2}):
        assert visible._sorted_keys(mapping) == legacy(mapping)
    with pytest.raises(visible._UnsupportedFingerprint):
        visible._fingerprint({True: "bool is not an accepted fact key"})
    history = [{f"property_{column:02d}": {"after": column, "before": turn, "type": "delta"}
                for column in range(23, -1, -1)} for turn in range(100)]
    fast = visible._sorted_keys

    def run(sort_keys):
        monkeypatch.setattr(visible, "_sorted_keys", sort_keys)
        fingerprint = visible._fingerprint(history)
        timing = min(repeat(lambda: visible._fingerprint(history), number=20, repeat=3)) / 20
        return fingerprint, timing

    expected, before = run(legacy)
    actual, after = run(fast)
    assert actual == expected
    print(f"100-turn history fingerprint: legacy {before * 1e3:.3f} ms, "
          f"fast {after * 1e3:.3f} ms, {before / after:.2f}x")


def test_pinned_legacy_shas_and_trainer_asts():
    source = Path(__file__).resolve().parent
    expected_shas = {
        "train_jc_joint_v3.py": "f9f941684c1ce5d4bf1ec22d67ab6da766ca25419aef817dba271cea1d494983",
        "serve.py": "ca41d66fdc50959d7e874fc7a7f86126c97b02cecd79a5159bf1a0a04b75fb57",
        "practice_room/japan_cup/timing.py": "1935b2539f695bb0d79489e9e0a8d2e1a8dd17baad927ec35c6e5419b7572c4c",
    }
    for path, expected in expected_shas.items():
        assert sha256((source / path).read_bytes()).hexdigest() == expected
    expected_asts = {
        "rng_sha": "c1b4e57a59f36403b03bee807f99e8c7053bc0b704d23f04ee0be9537f60d6fd",
        "reward": "18c704973b5add2cdfd5343b65f1e1056f0a7fa44e8b27c15753896cbe5ce169",
        "finish": "63af7f38627383e744496fcf87da06af576ce5d0233b712c40e8bef97d7cf12a",
        "strict_baseline": "f8f289cd302c02d3005e7227b61e4e758823556b0bf7b4b7140e35d3dd96d244",
        "make_jobs": "05313f8711948372d58fc946034d7ebf64ceeb6bb46f85ea18edf208513f7c4f",
    }
    nodes = ast.parse((source / "train_jc_ppo256.py").read_bytes()).body
    assert {node.name: sha256(ast.dump(node).encode()).hexdigest() for node in nodes
            if isinstance(node, ast.FunctionDef) and node.name in expected_asts} == expected_asts
