"""Round 2 interleaving, policy-version barriers, and bounded rollout stress."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import gzip
import json
import multiprocessing
import multiprocessing.connection as mp_connection
from multiprocessing.context import get_spawning_popen
import os
import random
import socket
import struct
import threading
import time

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as fine
import train_jc_ppo256 as train
from practice_room.advisor import jc_ppo256 as core
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_rollout_inference as ri
from practice_room.advisor import jc_room_policy, jc_visible_cache, jc_visible_room
from practice_room.events import legacy_dispatch
from test_phase_a_ppo_opt import model, options, torch_threads
from test_phase_b_rollout_opt import config, decision, ipc_context


ARCH = deep.ROOM_ARCHITECTURE
WORKER_INIT = fine.worker_init


def eventually(predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "condition did not become true"
        time.sleep(0.005)


def attach(server, stack):
    client = ri.RolloutInferenceClient.attach(server.worker_endpoint(), close_others=False)
    stack.callback(client.close)
    return client


def test_opt_in_configuration_and_engine_precision(model, ipc_context, monkeypatch):
    assert fine.resolve_worker_concurrency({}) == 1
    assert not fine.persistent_workers_enabled({})
    for enabled in ("1", "TRUE", " on "):
        assert fine.persistent_workers_enabled({fine.PERSISTENT_WORKERS_ENV: enabled})
    assert fine.resolve_worker_concurrency({fine.WORKER_CONCURRENCY_ENV: "8"}) == 8
    for invalid in ("0", "9", "two"):
        with pytest.raises(ValueError, match="1..8"):
            fine.resolve_worker_concurrency({fine.WORKER_CONCURRENCY_ENV: invalid})
    assert ri.resolve_config({}).max_in_flight == 64
    assert not ri.resolve_config({}).deterministic
    for raw, expected in (("-9", 1), ("150", 128)):
        cfg = ri.resolve_config({ri.ENV_MAX_IN_FLIGHT: raw, ri.ENV_DETERMINISTIC: "1"})
        assert cfg.info()["max_in_flight"] == expected and cfg.info()["deterministic"]
        assert cfg.max_batch_decisions == 1
    with pytest.raises(ValueError, match=ri.ENV_DETERMINISTIC):
        ri.resolve_config({ri.ENV_DETERMINISTIC: "2"})

    def reject_atomic_reduction(*_args, **_kwargs):
        pytest.fail("deterministic rollout used index_add_")

    monkeypatch.setattr(torch.Tensor, "index_add_", reject_atomic_reduction)
    cfg = config("bfloat16", deterministic=True, audit_episode_id=42, batch_wait_ms=250)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        phase, pack, indices = decision("event", n_items=2, compact=True)
        outputs = []
        for width in (1, 2, 4):
            with ThreadPoolExecutor(width) as threads:
                outputs.extend(threads.map(lambda ep: client.infer(phase, pack, indices, episode_id=ep), range(8)))
        assert all((row.tobytes(), struct.pack("<d", value)) ==
                   (outputs[0][0].tobytes(), struct.pack("<d", outputs[0][1])) for row, value in outputs)
        assert server.telemetry()["max_batch_decisions"] == 1


def test_multiplexed_same_pipe_exact_reply_and_active_refcount(model, ipc_context):
    cfg = config(deterministic=False, batch_wait_ms=40, max_in_flight=8)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, worker_concurrency=8,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        entered = threading.Barrier(9, timeout=5)
        leave = [threading.Event() for _ in range(8)]
        sent = []
        sent_lock = threading.Lock()
        phase = ri.v3.KINDS.index("event")

        def play(ep_id):
            with ri.use_client(client), ri.episode_scope(ep_id):
                entered.wait()
                _, pack, indices = decision("event", width=4 + ep_id, n_items=2, compact=True)
                features = pack[0] + ep_id
                result = client.infer(phase, (features, *pack[1:]), indices)
                np.testing.assert_allclose(result[0], expected[ep_id][0], rtol=0, atol=1e-12)
                assert result[1] == pytest.approx(expected[ep_id][1], abs=1e-12)
                with sent_lock:
                    sent.append(ep_id)
                assert leave[ep_id].wait(5)

        engine = ri.BatchedTorchEngine(model, replace(cfg, deterministic=True))
        expected = []
        try:
            for ep_id in range(8):
                _, pack, idx = decision("event", width=4 + ep_id, n_items=2, compact=True)
                raw = ri._encode_infer_request(ep_id + 1, ep_id, phase, (pack[0] + ep_id, *pack[1:]), idx)
                [output], *_ = engine.infer_batch([ri._decode_infer_request(raw, 0)])
                expected.append(output)
        finally:
            engine.close()
        with ThreadPoolExecutor(8) as threads:
            results = [threads.submit(play, ep) for ep in range(8)]
            try:
                entered.wait()
                eventually(lambda: len(sent) == 8)
                assert server._active_slots == {0}
                assert client._active_episodes == 8
                leave[0].set()
                results[0].result(timeout=3)
                assert client._active_episodes == 7 and server._active_slots == {0}
                with pytest.raises(RuntimeError, match="did not drain"):
                    server.drain_round(timeout_s=0.01)
                with pytest.raises(RuntimeError, match="active episodes"):
                    client.rebind(0, None)
            finally:
                for event in leave:
                    event.set()
            for result in results:
                result.result(timeout=5)
        server.drain_round()
        assert not server._active_slots and not client._pending
        t = server.telemetry()
        assert t["max_batch_decisions"] > 1 and t["multi_episode_batches"] > 0
        assert t["total_requests"] == 8 and 0 < t["peak_in_flight"] <= cfg.max_in_flight
    assert not client._reader_thread.is_alive()


class EchoEngine:
    def __init__(self, model, cfg):
        self.max_batch_options = cfg.max_batch_options

    def infer_batch(self, requests):
        return [(np.full(req.n_opts, req.req_id, dtype=np.float64), float(req.episode_id))
                for req in requests], 0., 0.

    def close(self):
        pass


def test_timeout_is_not_retried_and_late_reply_is_discarded(model, ipc_context):
    running = threading.Event()
    unblock = threading.Event()
    history = []

    class SlowEngine(EchoEngine):
        def infer_batch(self, requests):
            history.extend((req.req_id, req.episode_id) for req in requests)
            if requests[0].episode_id == 100:
                running.set()
                assert unblock.wait(5)
            return super().infer_batch(requests)

    cfg = config(deterministic=True, batch_wait_ms=0, request_timeout_s=0.2)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, mp_context=ipc_context,
                                 _engine_factory=SlowEngine) as server, ExitStack() as stack:
        client = attach(server, stack)
        phase, pack, indices = decision("turn", n_items=1)
        bad_rng, good_rng = random.Random(100), random.Random(101)
        before = bad_rng.getstate()

        def sample(episode, rng):
            client.infer(phase, pack, indices, episode_id=episode)
            return rng.random()

        with ThreadPoolExecutor(2) as threads:
            slow = threads.submit(sample, 100, bad_rng)
            try:
                assert running.wait(3)
                with pytest.raises(TimeoutError, match="request 1 timed out"):
                    slow.result(timeout=2)
                assert bad_rng.getstate() == before
                sibling = threads.submit(sample, 101, good_rng)
                eventually(lambda: server._in_flight_requests == 2)
            finally:
                unblock.set()
            assert sibling.result(timeout=2) == random.Random(101).random()
        residuals, value = client.infer(phase, pack, indices, episode_id=102)
        np.testing.assert_array_equal(residuals, np.full(len(pack[0]), 3.))
        assert value == 102 and history == [(1, 100), (2, 101), (3, 102)]
        assert not client._pending


def test_tier_two_error_only_fails_matching_request_on_same_pipe(model, ipc_context):
    cfg = config(max_in_flight=8, batch_wait_ms=200)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, worker_concurrency=4,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        phase, pack, indices = decision("event", n_items=2, compact=True)
        corrupt = pack[0].copy()
        corrupt[0, 0] = np.inf
        ready = threading.Barrier(4, timeout=5)

        def play(ep):
            with ri.use_client(client), ri.episode_scope(ep):
                ready.wait()
                if ep == 1:
                    with pytest.raises(ri._NumericalError, match="nonfinite packed inputs"):
                        client.infer(phase, (corrupt, *pack[1:]), indices)
                    return None
                return client.infer(phase, pack, indices)

        with ThreadPoolExecutor(4) as threads:
            replies = list(threads.map(play, range(4)))
        assert replies[1] is None
        for ep in (0, 2, 3):
            np.testing.assert_array_equal(replies[ep][0], replies[0][0])
            assert replies[ep][1] == replies[0][1]
        assert server.telemetry()["numerical_errors"] == 1
        assert server.telemetry()["total_requests"] == 3


@pytest.mark.parametrize("closing", (False, True), ids=("fatal_broadcast", "client_close"))
def test_fatal_or_close_wakes_every_pending_waiter(model, ipc_context, closing):
    underway, unblock = threading.Event(), threading.Event()

    class BlockedEngine(EchoEngine):
        def infer_batch(self, requests):
            underway.set()
            assert unblock.wait(5)
            return super().infer_batch(requests)

    cfg = config(deterministic=True, max_in_flight=8, request_timeout_s=10)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, worker_concurrency=4,
                                 mp_context=ipc_context, _engine_factory=BlockedEngine) as server, ExitStack() as stack:
        client = attach(server, stack)
        phase, pack, indices = decision("turn", n_items=1)
        with ThreadPoolExecutor(4) as threads:
            living = [threads.submit(client.infer, phase, pack, indices) for _ in range(4)]
            try:
                assert underway.wait(3)
                eventually(lambda: server._in_flight_requests == 4)
                if closing:
                    client.close()
                    match = "client is closed"
                else:
                    # Use the same pipe to trigger a malformed contract while four writes are awaiting replies.
                    with client._write_lock:
                        client._conn.send_bytes(b"\xff")
                    match = "fatal rollout contract error"
                for future in living:
                    with pytest.raises(RuntimeError, match=match):
                        future.result(timeout=2)
            finally:
                unblock.set()
        assert not client._pending


def test_max_width_burst_has_bounded_admission_and_one_forward_owner(model, ipc_context, monkeypatch):
    for key in ("TARGET", "ADMISSION", "ABSOLUTE"):
        monkeypatch.delenv(f"UMA_CUDA_{key}_BYTES", raising=False)
    budget = ri.cuda_budget.CudaMemoryBudget(total_bytes=24_000_000_000, allocated_bytes=21_850_000_000,
                                            free_bytes=2_150_000_000)
    assert (budget.target, budget.admission, budget.absolute) == (20_000_000_000, 22_000_000_000, 24_000_000_000)
    width = 4096
    admitted = budget.admit_option_budget(32 * width, width, hidden_size=256, decision_rows=32, dtype_bytes=4)
    assert width <= admitted < 32 * width
    active, peak, batch_options = 0, 0, []
    owner_ids = set()

    class InstrumentedEngine(EchoEngine):
        def __init__(self, model, cfg):
            self.max_batch_options = admitted
            owner_ids.add(threading.get_ident())

        def infer_batch(self, requests):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            owner_ids.add(threading.get_ident())
            try:
                count = sum(max(req.n_opts, req.m_cards) for req in requests)
                assert count <= self.max_batch_options
                assert len(requests) <= 32
                batch_options.append(count)
                time.sleep(0.04)
                return super().infer_batch(requests)
            finally:
                active -= 1

        def close(self):
            owner_ids.add(threading.get_ident())

    cfg = config(max_batch_options=32 * width, max_in_flight=5, batch_wait_ms=30, request_timeout_s=15)
    with ri.BatchedRolloutServer(model, cfg, max_workers=4, worker_concurrency=4,
                                 mp_context=ipc_context, _engine_factory=InstrumentedEngine) as server, ExitStack() as stack:
        clients = [attach(server, stack) for _ in range(4)]
        phase, pack, indices = decision("turn", width=width, n_items=1, compact=True)
        barrier = threading.Barrier(16, timeout=5)

        def burst(ep):
            client = clients[ep // 4]
            with ri.use_client(client), ri.episode_scope(ep):
                barrier.wait()
                logits, value = client.infer(phase, pack, indices)
                assert logits.shape == (width,) and value == ep
                return client._slot, int(logits[0])

        with ThreadPoolExecutor(16) as threads:
            assert len(set(threads.map(burst, range(16)))) == 16
        server.drain_round()
        t = server.telemetry()
        assert t["total_requests"] == 16 and t["peak_in_flight"] == cfg.max_in_flight
        assert max(batch_options) <= t["admitted_batch_options"] == admitted
    assert len(owner_ids) == peak == 1 and active == 0



class SocketConnection(mp_connection.Connection):
    """Socket-backed Connection tested when Windows denies local named pipes."""

    def __reduce__(self):
        sock = socket.socket(fileno=self.fileno())
        try:
            share = sock.share(get_spawning_popen().pid)
        finally:
            sock.detach()
        return restore_socket_connection, (share, self.readable, self.writable)


def restore_socket_connection(share, readable, writable):
    return SocketConnection(socket.fromshare(share).detach(), readable, writable)


@pytest.fixture
def spawn_transport(monkeypatch):
    ctx = multiprocessing.get_context("spawn")
    try:
        left, right = ctx.Pipe()
    except PermissionError:
        def socket_pipe(duplex=True):
            left, right = socket.socketpair()
            return (SocketConnection(left.detach(), writable=duplex),
                    SocketConnection(right.detach(), readable=duplex))

        # Keep real spawned processes and the standard executor and queue.
        # Serialize Windows result-queue writes because sockets are streams.
        executor = fine.ProcessPoolExecutor

        class SocketProcessPool(executor):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._result_queue._wlock = ctx.Lock()

        monkeypatch.setattr(mp_connection, "Pipe", socket_pipe)
        monkeypatch.setattr(fine, "ProcessPoolExecutor", SocketProcessPool)
    else:
        left.close()
        right.close()
    return ctx


class CacheOwner:
    pass


CACHE_OWNER = CacheOwner()


def simulated_play(seed, encoder, _space, *, policy_seed, checkpoint_sha, **_kw):
    assert type(encoder) is deep.RoomInputEncoder
    rng = random.Random(policy_seed)
    game_rng = random.Random(seed)
    feature_rng = np.random.default_rng(seed)
    expected_rng = random.Random(policy_seed)
    global_rng = random.getstate()
    deck = [["test-card", 50]]
    trace, packed, rewards = [], [], []
    captured = core._room256_input_capture.get()
    assert captured is None or not captured
    assert jc_visible_cache.visible_cache_namespace.get() is None
    with ri.episode_scope(seed), jc_visible_cache.episode_cache_namespace(object()), jc_room_policy.rollout_caches():
        for index, kind in enumerate(("turn", "event", "facility", "shop_final")):
            assert ri._ACTIVE_EPISODE_ID.get() == seed
            score = jc_visible_room._rollout_score.get()
            explanations = legacy_dispatch._rollout_explanations.get()
            assert len(score) == len(explanations) == index
            score[index] = explanations[index] = seed
            assert set(score.values()) == set(explanations.values()) == {seed}

            width = 3 + index % 2
            choices = options(core.KINDS.index(kind), width, feature_rng)
            before = train._rng_state_sha256(game_rng.getstate())
            facts = {"log": [str(seed), str(index)], "value": game_rng.random()}
            choices[0]["visible_state"]["items"] = [
                list(row) for row in jc_visible_cache.split_fact_rows(CACHE_OWNER, "history", facts)
            ]
            pack, indices = encoder._pack_room(choices, kind, generated=True)
            packed.append([array.tobytes().hex() for array in (*pack, indices)])
            row = core._decide_room(encoder, kind, choices, rng=rng)
            assert row["draw"] == expected_rng.random()
            if captured is not None:
                assert len(captured) == index + 1
                assert captured[-1].pack[0].tobytes() == pack[0].astype(np.float32).tobytes()
            reward = float(row["selected"]) + game_rng.random()
            rewards.append(reward)
            row.update(step_index=index, reward=reward, rng_before_sha256=before,
                       rng_after_sha256=train._rng_state_sha256(game_rng.getstate()), executed={})
            trace.append(row)
    assert random.getstate() == global_rng and rng.getstate() == expected_rng.getstate()
    assert not torch.cuda.is_initialized()
    return dict(seed=seed, deck=deck, opening=dict(seed=seed, deck=deck),
                terminal=dict(status="ok"), player_seconds=0., pid=os.getpid(),
                checkpoint_sha256=checkpoint_sha, policy_seed=policy_seed, terminal_reward=sum(rewards),
                trace=trace, packed=packed, values=[row["value"] for row in trace], cuda_initialized=False)


def simulated_worker_init(*args):
    # Exercise production policy binding and encoder setup without requiring
    # the platform's game data or native terminal timing binary.
    fine.spaces = lambda *_: (None, None)
    WORKER_INIT(*args)
    slot_counter, workers, *_ = args[-1]
    eventually(lambda: slot_counter.value == len(workers), seconds=15)
    fine.train._play = simulated_play


def frozen_setup():
    return dict(sources={}, snapshot=dict(revision=1, settings=[]), new_card=None,
                spaces_sha256="test-spaces", architecture=ARCH)


def collect_simulated(tmp_path, name, model, rollout_config, *, concurrency, persistent_pool, archive=None):
    output = tmp_path / name
    output.mkdir()
    jobs = [dict(seed=100 + i, group="OPEN", policy_seed=200 + i) for i in range(12)]
    rows, manifest = fine.collect(jobs, tmp_path / "unused.npz", frozen_setup(), 2, output,
                                  _rollout_config=rollout_config, _rollout_model=model,
                                  _resident_parameter_sha=name, _reuse_room256_inputs=True,
                                  _worker_concurrency=concurrency, _persistent_pool=persistent_pool,
                                  _async_archive=archive)
    assert [row["job"] for row in rows] == jobs
    assert [entry["job"] for entry in manifest["episodes"]] == jobs
    assert all(not row["cuda_initialized"] for row in rows)
    assert len({row["pid"] for row in rows}) == 2
    assert all(row["checkpoint_sha256"] == name for row in rows)
    assert all(isinstance(row["trace"], core._Room256Collected) for row in rows[1:])
    assert json.loads((output / "manifest.json").read_bytes())["episodes"] == manifest["episodes"]

    traces = []
    for index, entry in enumerate(manifest["episodes"]):
        raw = (output / entry["path"]).read_bytes()
        assert train.digest(raw) == entry["sha256"]
        assert entry["path"] == f"episode-{index:04d}.json.gz"
        row = json.loads(gzip.decompress(raw))
        fine._restore_room256_trace(row["trace"])
        assert row["packed"] == rows[index]["packed"]
        assert [step["step_index"] for step in row["trace"]] == list(range(4))
        traces.append(train.wire((row["packed"], row["trace"], row["terminal_reward"])))
    return rows, manifest["rollout_inference"], traces


def test_deterministic_episodes_have_bit_exact_archives_and_ppo_inputs(
        model, tmp_path, spawn_transport, monkeypatch):
    monkeypatch.setattr(fine, "worker_init", simulated_worker_init)
    rng_before = random.getstate()
    seen = []
    for concurrency in (1, 2, 4):
        cfg = config(deterministic=True, request_timeout_s=15)
        rows, receipt, traces = collect_simulated(tmp_path, f"fixed-{concurrency}", model, cfg,
                                                   concurrency=concurrency, persistent_pool=None)
        assert receipt["clean_shutdown"] and receipt["max_batch_decisions"] == 1
        assert receipt["total_requests"] == len(rows) * 4
        step_arrays = [
            [(tuple(array.tobytes() for array in step.pack), step.old_log_probs.tobytes(),
              struct.pack("<d", step.old_value), step.selected) for step in row["trace"].steps]
            for row in rows[1:]
        ]
        seen.append((traces, step_arrays))
    assert seen[0] == seen[1] == seen[2]
    assert random.getstate() == rng_before


def test_persistent_workers_switch_versions_and_drain_archive_backlog(
        model, tmp_path, spawn_transport, monkeypatch):
    monkeypatch.setattr(fine, "worker_init", simulated_worker_init)
    orig_write = fine.AsyncArchiveWriter._write
    orig_manifest = fine.write_json
    backlog = []

    def slow_write(self, *args):
        # Let two submissions fill the queue before writing, on every round.
        with self._condition:
            self._condition.wait_for(lambda: self._pending_count == 2 or self._closing, timeout=0.05)
            backlog.append(self._pending_count)
        time.sleep(0.02)
        return orig_write(self, *args)

    def write_manifest(path, data):
        assert all(train.digest((path.parent / entry["path"]).read_bytes()) == entry["sha256"]
                   for entry in data["episodes"])
        return orig_manifest(path, data)

    monkeypatch.setattr(fine.AsyncArchiveWriter, "_write", slow_write)
    monkeypatch.setattr(fine, "write_json", write_manifest)
    archive = fine.AsyncArchiveConfig(enabled=True, max_workers=1, max_queue=2, compress=True)
    architecture_params = {**model.params, "value_bias": model.params["value_bias"] + 3.0}
    next_model = replace(model, params=architecture_params)
    pids = []
    cfg = config(deterministic=True, request_timeout_s=15)
    with fine.PersistentRolloutPool() as pool:
        for number, weights in enumerate((model, next_model, model, next_model), 1):
            rows, receipt, traces = collect_simulated(tmp_path, f"policy-v{number}", weights, cfg,
                                                       concurrency=2, persistent_pool=pool, archive=archive)
            pids.append({row["pid"] for row in rows})
            assert receipt["round_id"] == number and receipt["engine_released"] and receipt["round_drained"]
            assert not receipt["clean_shutdown"] and receipt["total_requests"] == 48
            assert pool.server.model is None and pool.server._in_flight_requests == pool.server._executing_batch == 0
            assert pool.server._gpu_thread.is_alive() and all(t.is_alive() for t in pool.server._reader_threads)
            if number == 1:
                processes = list(pool.executor._processes.values())
                baseline = rows
            else:
                for original, changed in zip(baseline, rows, strict=True):
                    delta = 3.0 if number % 2 == 0 else 0.
                    np.testing.assert_allclose(changed["values"], np.array(original["values"]) + delta,
                                               rtol=0, atol=1e-14)
            assert len(traces) == len(rows)
    assert pids[0] == pids[1] == pids[2] == pids[3]
    assert max(backlog) == 2 and min(backlog) >= 1
    assert pool.server.telemetry()["clean_shutdown"]
    assert all(not p.is_alive() and p.exitcode == 0 for p in processes)
    assert all(not thread.name.startswith(("rollout-archive-", "room256-rollout-")) for thread in threading.enumerate())


@pytest.mark.parametrize("failure", ("released", "stale", "checkpoint", "round"))
def test_server_rejects_stale_or_mismatched_policy_requests(model, ipc_context, failure):
    cfg = config(request_timeout_s=5)
    with ri.BatchedRolloutServer(model, cfg, max_workers=1, round_id=1, checkpoint_sha="v1",
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        server.release_engine()
        if failure != "released":
            server.activate_round(model, cfg, checkpoint_sha="v2", round_id=2)
        phase, pack, indices = decision("turn", n_items=2)
        with pytest.raises(RuntimeError, match="fatal rollout contract error"):
            if failure == "checkpoint":
                client.rebind(2, "v1")
            elif failure == "round":
                client.rebind(1, "v2")
            else:
                client.infer(phase, pack, indices)
        assert server.telemetry()["total_requests"] == 0
        with pytest.raises(RuntimeError, match="fatal rollout contract error"):
            server.drain_round()


def test_rebind_updates_precision_and_initial_checkpoint_binding(model, ipc_context):
    cfg = config(request_timeout_s=5)
    with ri.BatchedRolloutServer(model, cfg, max_workers=2, checkpoint_sha="v1", round_id=1,
                                 mp_context=ipc_context) as server, ExitStack() as stack:
        client = attach(server, stack)
        assert client.round_id == 1 and client.checkpoint_sha == "v1"
        server.release_engine()
        with pytest.raises(ValueError, match="must increase"):
            server.activate_round(model, cfg, checkpoint_sha="v1", round_id=1)
        next_cfg = replace(cfg, mode="cuda", dtype="float32", audit_episode_id=23)
        server.activate_round(model, next_cfg, checkpoint_sha="v2", round_id=2)
        # A delayed initializer attaches with the original policy and must
        # explicitly rebind before it can submit work on a reused slot.
        late = attach(server, stack)
        assert late.round_id == client.round_id == 1
        for peer in (client, late):
            peer.rebind(2, "v2", audit_episode_id=23)
            assert (peer.round_id, peer.checkpoint_sha, peer._dtype_code, peer._audit_episode_id) == (2, "v2", 1, 23)
            phase, pack, indices = decision("turn", n_items=2)
            values = [peer.infer(phase, pack, indices, episode_id=ep) for ep in (23, 24)]
            assert all(np.isfinite(value) for _, value in values)
        server.release_engine()
        t = server.telemetry()
        assert t["fp64_audit_requests"] == t["fast_requests"] == 2 and t["total_requests"] == 4


def test_mean_batch_scales_with_two_workers(model, tmp_path, spawn_transport, monkeypatch):
    monkeypatch.setattr(fine, "worker_init", simulated_worker_init)
    metrics = []
    for concurrency in (1, 4):
        cfg = config(batch_wait_ms=40, request_timeout_s=15)
        _, receipt, _ = collect_simulated(tmp_path, f"batch-scale-{concurrency}", model, cfg,
                                          concurrency=concurrency, persistent_pool=None)
        metrics.append((receipt["mean_batch_decisions"], receipt["multi_episode_batches"]))
        print(f"2 workers, concurrency={concurrency}: "
              f"mean_batch_decisions={metrics[-1][0]:.3f}, multi_episode_batches={metrics[-1][1]}")
    assert metrics[0][0] <= 2 < metrics[1][0]
    assert metrics[1][1] > 0



def test_archive_failure_invalidates_and_shuts_down_live_pool(model, tmp_path, spawn_transport, monkeypatch):
    monkeypatch.setattr(fine, "worker_init", simulated_worker_init)
    pool = fine.PersistentRolloutPool()
    cfg = config(deterministic=True, request_timeout_s=15)
    try:
        collect_simulated(tmp_path, "good-round", model, cfg, concurrency=2, persistent_pool=pool)
        processes = list(pool.executor._processes.values())

        def disk_error(*_args):
            raise OSError("simulated archive write failure")

        monkeypatch.setattr(fine.AsyncArchiveWriter, "_write", disk_error)
        with pytest.raises(OSError, match="simulated archive write failure"):
            collect_simulated(tmp_path, "failed-round", model, cfg, concurrency=2, persistent_pool=pool,
                              archive=fine.AsyncArchiveConfig(enabled=True, max_workers=1, max_queue=2))
        assert not pool.healthy and pool.server.telemetry()["clean_shutdown"]
        assert not (tmp_path / "failed-round" / "manifest.json").exists()
        assert all(not process.is_alive() for process in processes)
        with pytest.raises(RuntimeError, match="healthy"):
            pool.begin_round(model, cfg, checkpoint_sha="retry", round_id=3)
    finally:
        pool.close()


def test_resident_coordinator_closes_pool_on_exception(monkeypatch):
    import train_jc_room_auto as auto

    observed = []

    def run(*_args, persistent_pool=None):
        observed.append(persistent_pool)
        if persistent_pool is not None:
            raise RuntimeError("coordinator failed")
        return "ready"

    monkeypatch.setattr(auto, "_run_resident_rounds", run)
    monkeypatch.setenv(fine.PERSISTENT_WORKERS_ENV, "0")
    assert auto.run_resident_rounds(None, {}, 1, 1) == "ready"
    assert observed == [None]
    monkeypatch.setenv(fine.PERSISTENT_WORKERS_ENV, "on")
    with pytest.raises(RuntimeError, match="coordinator failed"):
        auto.run_resident_rounds(None, {}, 1, 1)
    assert observed[-1]._closed and not observed[-1].healthy
