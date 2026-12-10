"""CPU-only tests of the rollout owner's asynchronous precision barrier."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from practice_room.advisor import jc_rollout_inference as ri
from test_phase_b_rollout_opt import config, decision, ipc_context, request_for


AUDIT = 900
TIMEOUT = 5
PROBE_THREADPOOLCTL = ri._probe_threadpoolctl


def wait(event):
    assert event.wait(TIMEOUT)


def wait_server(server, predicate):
    with server._cond:
        assert server._cond.wait_for(predicate, timeout=TIMEOUT)


@pytest.fixture
def mocked(monkeypatch, ipc_context):
    state = SimpleNamespace(model=SimpleNamespace(), shadow=lambda _: 0.0,
                            audit=lambda _: 0.0, fast=lambda _: 0.0,
                            closed=lambda: None, engines=[], samples=[], threads=4)

    @contextmanager
    def limits(*, limits, user_api):
        assert (limits, user_api, state.threads) == (1, "blas", 4)
        state.threads = limits
        try:
            yield
        finally:
            state.threads = 4

    controller = SimpleNamespace(
        threadpool_info=lambda: [dict(filepath="mock-blas", user_api="blas", num_threads=state.threads)],
        threadpool_limits=limits,
    )
    state.controller = controller
    monkeypatch.setattr(ri, "_probe_threadpoolctl", lambda: controller)

    class Fast:
        vis_item_w = None

        def __init__(self, model, cfg):
            if state.engines:
                assert state.engines[-1].closed
            self.owner = threading.get_ident()
            self.closed = False
            self.config = cfg
            self.compute_dtype = cfg.dtype
            self.allow_tf32 = cfg.allow_tf32
            self.max_batch_options = cfg.max_batch_options
            state.engines.append(self)

        def infer_batch(self, requests):
            return [(np.full(req.n_opts, state.fast(req)), 0.0) for req in requests], 0.0, 0.0

        def close(self):
            assert threading.get_ident() == self.owner
            self.closed = True
            state.closed()

    class Reference:
        def __init__(self, model, cfg):
            pass

        def infer_batch(self, requests):
            if threading.current_thread().name.startswith("jc-shadow"):
                assert state.threads == 1
                state.samples.extend(req.req_id for req in requests)
                result = state.shadow
            else:
                assert state.threads == 4
                result = state.audit
            return [(np.full(req.n_opts, result(req)), 0.0) for req in requests], 0.0, 0.0

        def close(self):
            pass

    monkeypatch.setattr(ri, "BatchedTorchEngine", Fast)
    monkeypatch.setattr(ri, "_CpuReferenceEngine", Reference)

    def rollout_config(**changes):
        return replace(config("bfloat16", audit_episode_id=AUDIT, max_batch_decisions=1,
                              request_timeout_s=TIMEOUT), **changes)

    def server(**changes):
        return ri.BatchedRolloutServer(state.model, rollout_config(**changes), max_workers=1,
                                       checkpoint_sha="frozen-policy", round_id=4, mp_context=ipc_context)

    state.server = server
    state.config = rollout_config
    return state


@contextmanager
def attached(server):
    client = ri.RolloutInferenceClient.attach(server.worker_endpoint(), close_others=False)
    try:
        yield client
    finally:
        client.close()


def infer(client, episode=7):
    phase, pack, cards = decision("event", width=3, n_items=2, compact=True)
    return client.infer(phase, pack, cards, episode_id=episode)


def block(event, entered, error=0.0):
    def reference(_req):
        entered.set()
        wait(event)
        return error

    return reference


def test_direct_engine_remains_sync(mocked, monkeypatch):
    def unexpected_probe():
        pytest.fail("a direct engine must not probe or create a shadow executor")

    monkeypatch.setattr(ri, "_probe_threadpoolctl", unexpected_probe)
    req, _ = request_for(width=2, n_items=1)
    modeled = mocked.config()
    mocked.fast = lambda _: 0.03 if len(mocked.engines) == 1 else 0.0
    engine = ri.AuditedRolloutEngine(mocked.model, modeled)
    try:
        engine.infer_batch([req] * 8)
        assert engine.metrics["shadow_submitted"] == engine.metrics["shadow_requests"] == 8
        assert engine.metrics["shadow_pending"] == 0
        assert engine.metrics["precision_degraded"] and engine.metrics["fast_dtype"] == "float32"
        assert mocked.engines[0].closed
        outputs, _, _ = engine.infer_batch([replace(req, req_id=i) for i in range(8, 201)])
        np.testing.assert_array_equal(outputs[0][0], 0.0)
        assert engine.metrics["shadow_requests"] == 9
        assert engine.metrics["shadow_last_sample"]["req_id"] == 200
    finally:
        engine.close()

    mocked.fast = lambda _: 0.75
    engine = ri.AuditedRolloutEngine(mocked.model, modeled)
    try:
        with pytest.raises(ri._PrecisionDivergence, match="catastrophic"):
            engine.infer_batch([req])
        assert engine.metrics["shadow_requests"] == 1
        assert engine.metrics["audit_tier_events"]["precision_fatal"] == 1
    finally:
        engine.close()


@pytest.mark.parametrize("gate", ("batch-count", "bytes", "oversized"))
def test_server_async_shadow_nonblocking_audit_sync_and_backpressure(mocked, monkeypatch, gate):
    assert ri._SHADOW_MAX_INFLIGHT_BATCHES == 8
    assert ri._SHADOW_MAX_INFLIGHT_BYTES == 64 * 1024 * 1024
    req, _ = request_for(width=3, n_items=2, compact=True)
    arrays = (*ri._dense_fields(req), req.card_indices, req.side, req.visible_global, req.visible_items)
    snapshot_bytes = sum(a.nbytes for a in arrays if a is not None) + (req.n_opts + 1) * 4
    if gate != "batch-count":
        # Exercise the exact boundary with small real arrays and the same admission logic.
        budget = 2 * snapshot_bytes if gate == "bytes" else snapshot_bytes - 1
        monkeypatch.setattr(ri, "_SHADOW_MAX_INFLIGHT_BYTES", budget)
    admitted = {"batch-count": 8, "bytes": 2, "oversized": 1}[gate]
    unblock, entered, throttled = (threading.Event() for _ in range(3))
    audit_unblock, audit_entered = threading.Event(), threading.Event()
    mocked.shadow = block(unblock, entered)
    mocked.audit = block(audit_unblock, audit_entered, 0.125)
    wait_for_shadow = ri.AuditedRolloutEngine._wait_for_shadow
    observed_bytes = []

    def observe_wait(engine, timeout_s):
        if not unblock.is_set():
            observed_bytes.append(engine._shadow_bytes)
            throttled.set()
        return wait_for_shadow(engine, timeout_s)

    monkeypatch.setattr(ri.AuditedRolloutEngine, "_wait_for_shadow", observe_wait)
    with mocked.server() as server, attached(server) as client, ThreadPoolExecutor(1) as callers:
        try:
            for _ in range(admitted):
                np.testing.assert_array_equal(infer(client)[0], 0.0)
            wait(entered)
            metrics = server.telemetry()
            assert metrics["shadow_async_active"]
            assert metrics["shadow_submitted"] == metrics["shadow_pending"] == admitted
            assert metrics["shadow_requests"] == 0
            assert not metrics["round_drained"]

            # Warmup samples 0..7 are followed by fast index 200.
            if gate == "batch-count":
                for _ in range(8, 200):
                    infer(client)
                assert server.telemetry()["shadow_submitted"] == 8
            blocked = callers.submit(infer, client)
            wait(throttled)
            assert not blocked.done()
            assert observed_bytes[-1] == snapshot_bytes * admitted
            assert server.telemetry()["shadow_submitted"] == admitted + 1
        finally:
            unblock.set()
        blocked.result(TIMEOUT)
        audit = callers.submit(infer, client, AUDIT)
        try:
            wait(audit_entered)
            assert not audit.done()
        finally:
            audit_unblock.set()
        np.testing.assert_array_equal(audit.result(TIMEOUT)[0], 0.125)
        metrics = server.drain_round()
        assert metrics["fp64_audit_requests"] == 1
        assert metrics["shadow_submitted"] == metrics["shadow_requests"] == admitted + 1
        assert metrics["shadow_pending"] == 0
        if gate != "batch-count":
            return

        expected = [*range(8), 200]
        for count in range(9, 64):
            expected.append(expected[-1] + 200 * 2 ** ((count - 8) // 8))
        assert metrics["shadow_last_sample"]["fast_index"] == expected[8]
        # Skip the unsampled stretches while the owner is idle and exercise
        # both sides of every remaining exact sampling boundary.
        for sampled, index in enumerate(expected[9:], start=9):
            server._precision_metrics["fast_requests"] = index - 1
            infer(client)
            assert server.telemetry()["shadow_submitted"] == sampled
            infer(client)
            assert server.telemetry()["shadow_submitted"] == sampled + 1
        for _ in range(4):
            infer(client)
        metrics = server.drain_round()
        assert metrics["shadow_submitted"] == metrics["shadow_requests"] == len(mocked.samples) == 64
        assert metrics["shadow_last_sample"]["fast_index"] == expected[-1]


@pytest.mark.parametrize("deterministic", (False, True))
def test_idle_owner_harvests_shadow_and_preserves_precision_fatal_tier(mocked, deterministic):
    unblock, entered = threading.Event(), threading.Event()
    mocked.shadow = block(unblock, entered, 0.75)

    def bad_cleanup():
        raise OSError("later cleanup failure")

    mocked.closed = bad_cleanup
    with mocked.server(deterministic=deterministic) as server, attached(server) as client:
        try:
            infer(client)
            wait(entered)
            wait_server(server, server._requests_drained)
        finally:
            unblock.set()
        wait_server(server, lambda: not server._engine_active)
        assert server.telemetry()["fatal_tier"] == "precision_fatal"
        assert server.telemetry()["shadow_requests"] == 1
        with pytest.raises(ri._PrecisionDivergence, match="catastrophic") as error:
            server.drain_round()
        assert "later cleanup failure" not in str(error.value)


@pytest.mark.parametrize("deterministic", (False, True))
def test_three_tier_and_late_catastrophic_after_promote(mocked, monkeypatch, deterministic):
    first, first_entered, late, late_entered = (threading.Event() for _ in range(4))
    promoted, warned = threading.Event(), threading.Event()
    shadow_threads = []
    original_record = ri.AuditedRolloutEngine._record_shadow
    original_promote = ri.AuditedRolloutEngine._promote
    promotion_threads = []

    def shadow(req):
        shadow_threads.append(threading.get_ident())
        if req.req_id == 1:
            return 0.01
        if req.req_id == 2:
            return block(first, first_entered, 0.03)(req)
        return block(late, late_entered, 0.75)(req)

    def record(engine, policy, errors):
        original_record(engine, policy, errors)
        if engine.metrics["shadow_warnings"]:
            warned.set()

    def promote(engine):
        promotion_threads.append(threading.get_ident())
        result = original_promote(engine)
        promoted.set()
        return result

    mocked.shadow = shadow
    monkeypatch.setattr(ri.AuditedRolloutEngine, "_record_shadow", record)
    monkeypatch.setattr(ri.AuditedRolloutEngine, "_promote", promote)
    with mocked.server(deterministic=deterministic) as server, attached(server) as client:
        try:
            infer(client)
            wait(warned)
            infer(client)
            wait(first_entered)
            if not deterministic:
                infer(client)
            first.set()
            if not deterministic:
                wait(late_entered)
                wait(promoted)
                assert server.telemetry()["fast_dtype"] == "float32"
                assert promotion_threads == [server._gpu_thread.ident]
                assert set(promotion_threads).isdisjoint(shadow_threads)
        finally:
            first.set()
            late.set()
        wait_server(server, lambda: server._fatal_error is not None)
        with pytest.raises(ri._PrecisionDivergence, match="deterministic" if deterministic else "catastrophic"):
            server.drain_round()
        metrics = server.telemetry()
        assert metrics["shadow_warnings"] == 1
        assert metrics["audit_tier_events"]["precision_degrade"] == int(not deterministic)
        assert metrics["audit_tier_events"]["precision_fatal"] == 1
        assert metrics["shadow_last_sample"]["dtype"] == "bfloat16"
        assert metrics["shadow_last_sample"]["generation"] == 0
        assert metrics["shadow_last_sample"]["round_id"] == 4
        assert metrics["shadow_last_sample"]["checkpoint_sha"] == "frozen-policy"
        if deterministic:
            assert not promotion_threads


@pytest.mark.parametrize("fatal", (False, True))
def test_drain_round_waits_for_blocked_shadow_and_propagates_fatal(mocked, fatal):
    unblock, entered = threading.Event(), threading.Event()
    mocked.shadow = block(unblock, entered, 0.75 if fatal else 0.0)
    with mocked.server() as server, attached(server) as client, ThreadPoolExecutor(1) as callers:
        try:
            infer(client)
            wait(entered)
            drained = callers.submit(server.drain_round)
            wait_server(server, lambda: server._drain_requested is not None)
            assert not drained.done() and not server.telemetry()["round_drained"]
        finally:
            unblock.set()
        if fatal:
            with pytest.raises(ri._PrecisionDivergence, match="catastrophic"):
                drained.result(TIMEOUT)
        else:
            metrics = drained.result(TIMEOUT)
            assert metrics["shadow_requests"] == 1 and metrics["shadow_pending"] == 0
            assert metrics["round_drained"] and not metrics["engine_released"]
            assert server._engine_active
            infer(client)


@pytest.mark.parametrize("exit_path", ("release", "close", "body-error", "release-timeout", "close-timeout",
                                      "drain-timeout"))
def test_late_fatal_blocks_release_engine_and_non_persistent_close(mocked, monkeypatch, exit_path):
    unblock, entered = threading.Event(), threading.Event()
    timed_out = exit_path.endswith("timeout")
    mocked.shadow = block(unblock, entered, 0.75)
    if timed_out:
        monkeypatch.setattr(ri, "_SHADOW_DRAIN_TIMEOUT_S", 0.1)

    class BodyError(Exception):
        pass

    server = mocked.server()

    def fill(client):
        infer(client)
        wait(entered)
        wait_server(server, server._requests_drained)

    def unblock_on_close():
        try:
            wait_server(server, lambda: not server._engine_requested)
        finally:
            unblock.set()

    error_type = RuntimeError if timed_out else ri._PrecisionDivergence
    match = "did not drain" if timed_out else "catastrophic"
    try:
        with ThreadPoolExecutor(1) as callers:
            if exit_path.startswith(("release", "drain")):
                with server, attached(server) as client:
                    fill(client)
                    if exit_path == "release":
                        finish = callers.submit(unblock_on_close)
                    with pytest.raises(error_type, match=match):
                        if exit_path == "drain-timeout":
                            server.drain_round(timeout_s=0.1)
                        else:
                            server.release_engine()
                    if exit_path == "release":
                        finish.result(TIMEOUT)
                    with pytest.raises(error_type, match=match):
                        server.activate_round(mocked.model, mocked.config(), checkpoint_sha="new", round_id=5)
            else:
                expected = BodyError if exit_path == "body-error" else error_type
                with pytest.raises(expected, match="body marker" if expected is BodyError else match):
                    with server, attached(server) as client:
                        fill(client)
                        if not timed_out:
                            finish = callers.submit(unblock_on_close)
                        if expected is BodyError:
                            raise BodyError("body marker")
                if not timed_out:
                    finish.result(TIMEOUT)
    finally:
        unblock.set()
        server.close()
    assert server.telemetry()["fatal_tier"] == ("engine_fatal" if timed_out else "precision_fatal")
    assert not server.telemetry()["round_drained"]
    if timed_out:
        assert not server.telemetry()["clean_shutdown"]


@pytest.mark.parametrize("probe", ("works", "missing", "raises", "no-blas", "ignored", "not-restored"))
def test_ep_end_immediate_cache_discard_and_threadpoolctl_fallback(mocked, monkeypatch, caplog, probe):
    monkeypatch.setattr(ri, "_probe_threadpoolctl", PROBE_THREADPOOLCTL)
    import_module = ri.importlib.import_module

    def import_controller(name, *args, **kwargs):
        if name != "threadpoolctl":
            return import_module(name, *args, **kwargs)
        if probe == "missing":
            raise ModuleNotFoundError("mock missing threadpoolctl")
        return mocked.controller

    monkeypatch.setattr(ri.importlib, "import_module", import_controller)
    if probe == "no-blas":
        mocked.controller.threadpool_info = lambda: []
    if probe in ("raises", "ignored", "not-restored"):
        @contextmanager
        def broken_limits(**_options):
            if probe == "raises":
                raise OSError("mock BLAS limit failure")
            if probe == "not-restored":
                mocked.threads = 1
            yield

        mocked.controller.threadpool_limits = broken_limits

    if probe != "works":
        # A mocked restoration failure leaves only the fake controller changed.
        # The fallback reference must still run synchronously on the owner.
        owner = []

        def synchronous(_):
            owner.append(threading.get_ident())
            return 0.0

        mocked.audit = synchronous
        with mocked.server() as server, attached(server) as client:
            mocked.threads = 4
            infer(client)
            metrics = server.telemetry()
            assert not metrics["shadow_async_active"]
            assert metrics["shadow_async_fallback_reason"]
            assert metrics["shadow_submitted"] == metrics["shadow_requests"] == 1
            assert owner == [server._gpu_thread.ident]
        assert sum("using synchronous shadow" in rec.message for rec in caplog.records) == 1
        return

    entered, unblock, discarded = (threading.Event() for _ in range(3))
    phase, pack, cards = decision("event", width=5, n_items=8, compact=True)
    run_shadow = ri._run_shadow
    discard = ri._FixedSlabItemCache.discard

    def inspect_snapshot(reference, lock, controller, policy, samples):
        [(req, _, logits, value)] = samples
        assert req.item_delta is req.item_cache_entry is None
        with pytest.raises(FrozenInstanceError):
            req.episode_id = 0
        with pytest.raises(FrozenInstanceError):
            policy.dtype = "float64"
        inputs = (*ri._dense_fields(req), req.side, req.visible_global, req.visible_items)
        for array in (*inputs, req.card_indices, logits, value):
            assert isinstance(array, np.ndarray) and array.flags.owndata and not array.flags.writeable
        assert logits.dtype == value.dtype == np.float32
        entered.set()
        wait(unblock)
        assert discarded.is_set()
        for actual, expected in zip(inputs, pack[:-1], strict=True):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(req.card_indices, cards)
        return run_shadow(reference, lock, controller, policy, samples)

    def observe_discard(cache, **keys):
        discard(cache, **keys)
        if keys.get("episode_id") == 7:
            discarded.set()

    monkeypatch.setattr(ri, "_run_shadow", inspect_snapshot)
    monkeypatch.setattr(ri._FixedSlabItemCache, "discard", observe_discard)
    with mocked.server(item_delta=True) as server, attached(server) as client:
        try:
            with client.episode_scope(7):
                client.infer(phase, pack, cards)
                wait(entered)
                assert server.telemetry()["item_cache_cpu_bytes"] > 0
            wait(discarded)
            metrics = server.telemetry()
            assert metrics["item_cache_cpu_bytes"] == 0 and metrics["shadow_pending"] == 1
        finally:
            unblock.set()
        metrics = server.drain_round()
        assert metrics["shadow_requests"] == 1 and mocked.threads == 4


def test_audit_reference_waits_for_restored_blas(mocked, monkeypatch):
    shadow_release, shadow_entered, audit_dispatch = (threading.Event() for _ in range(3))
    audit_release, audit_entered = threading.Event(), threading.Event()
    mocked.shadow = block(shadow_release, shadow_entered)
    mocked.audit = block(audit_release, audit_entered, 0.125)
    execute = ri.BatchedRolloutServer._execute_batch

    def observe_audit(server, engine, batch, replies):
        if batch[0].episode_id == AUDIT:
            audit_dispatch.set()
        execute(server, engine, batch, replies)

    monkeypatch.setattr(ri.BatchedRolloutServer, "_execute_batch", observe_audit)
    with mocked.server() as server, attached(server) as client, ThreadPoolExecutor(1) as callers:
        try:
            infer(client)
            wait(shadow_entered)
            audit = callers.submit(infer, client, AUDIT)
            wait(audit_dispatch)
            assert mocked.threads == 1 and not audit_entered.is_set()
            shadow_release.set()
            wait(audit_entered)
            assert mocked.threads == 4 and not audit.done()
        finally:
            shadow_release.set()
            audit_release.set()
        np.testing.assert_array_equal(audit.result(TIMEOUT)[0], 0.125)


def test_close_aborts_unfinished_requests(mocked):
    unblock, entered = threading.Event(), threading.Event()
    mocked.fast = block(unblock, entered)
    with mocked.server() as server, attached(server) as client, ThreadPoolExecutor(2) as callers:
        request = callers.submit(infer, client)
        try:
            wait(entered)
            closing = callers.submit(server.close)
            wait_server(server, lambda: server._fatal_error is not None)
            assert not closing.done()
        finally:
            unblock.set()
        closing.result(TIMEOUT)
        with pytest.raises(RuntimeError):
            request.result(TIMEOUT)
        assert server._in_flight_requests == server._executing_batch == 0
        assert not server.telemetry()["round_drained"]
        assert not server.telemetry()["clean_shutdown"]
