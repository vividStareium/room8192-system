"""Phase B rollout checks against the migrated Room256 seed and real pipes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import struct
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_rollout_inference as ri


SEED_PATH = (Path.home() / ".gemini/antigravity/brain/3630ca16-0946-478a-8289-3f3f95416825"
             / "scratch/room256-v2-factored.npz")
KINDS = ("deck", "turn", "event", "facility", "shop_final")
DTYPES = {"float64": 1e-11, "float32": 1e-5, "bfloat16": 5e-3, "float16": 1e-3}
AUDIT_ID = 0xFFFFFFFF


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def seed_model():
    if not SEED_PATH.is_file():
        pytest.skip(f"V2 seed checkpoint unavailable at {SEED_PATH}")
    return deep.load_model(SEED_PATH)


@pytest.fixture(scope="module")
def ipc_context():
    context = multiprocessing.get_context("spawn")
    try:
        a, b = context.Pipe(duplex=True)
    except PermissionError:
        # Windows restricted tokens can deny named pipes. Exercise the same
        # Connection framing and concurrent I/O with connected OS sockets.
        def socket_pipe(*, duplex):
            assert duplex
            a, b = socket.socketpair()
            return Connection(a.detach()), Connection(b.detach())

        return SimpleNamespace(Pipe=socket_pipe, Value=context.Value)
    a.close()
    b.close()
    return context


def config(dtype="float64", **changes):
    return replace(ri.resolve_config({ri.ENV_MODE: "cpu-ref", ri.ENV_DTYPE: dtype}), **changes)


def decision(kind, *, width=12, n_items=140, compact=False):
    phase = ri.v3.KINDS.index(kind)
    rng = np.random.default_rng(301 + phase)
    cards = min(4, width) if compact else width
    features, tokens, peers, pool, occupancy = (
        rng.normal(0, 0.2, shape) for shape in ri._dense_shapes(width, cards)
    )
    side = rng.normal(0, 0.2, (width, deep.CONTEXT_DIM))
    if kind == "deck":
        n_items = 0
        global_row = np.zeros((1, deep._GLOBAL_DIM))
    else:
        global_row = rng.normal(0, 0.2, (1, deep._GLOBAL_DIM))
    items = rng.normal(0, 0.2, (n_items, deep._ITEM_DIM))
    pack = (features, tokens, peers, pool, occupancy, side, global_row, items,
            np.array([[n_items]], dtype=np.int64))
    indices = np.arange(width, dtype=np.int64) % cards if compact else None
    return phase, pack, indices


def request_for(kind="event", *, episode=4, **options):
    phase, pack, indices = decision(kind, **options)
    request = ri._decode_infer_request(ri._encode_infer_request(1, episode, phase, pack, indices), 0)
    return request, pack


def cpu_reference(model, request, pack):
    logits, cache = model._forward_room(model.params, request.phase, pack, card_indices=request.card_indices)
    return logits, float(model.critic_values(model.params, cache)[0])


@pytest.mark.parametrize(("capability", "requested", "dtype", "tf32"), [
    ((8, 9), "auto", "bfloat16", True),
    ((8, 0), "auto", "bfloat16", True),
    ((7, 5), "auto", "float32", False),
    ((7, 5), "fp16", "float16", False),
    ((8, 9), "fp32", "float32", False),
    ((8, 9), "fp64", "float64", False),
])
def test_resolves_cuda_dtype(capability, requested, dtype, tf32, monkeypatch):
    monkeypatch.setenv("UMA_PPO_TF32", "1")
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda _: capability))
    assert ri._resolve_dtype({ri.ENV_DTYPE: requested}, torch.device("cuda:0"), fake_torch) == (dtype, tf32)


def test_ipc_v1_bytes_v2_float32_and_length_checks():
    phase, pack, ci = decision("event", compact=True)
    v1 = ri._encode_infer_request(17, 3, phase, pack, ci, version=1)
    expected = (struct.pack("<BBIIIIIIIIII", 3, 1, phase, 17, 3, 12, 4, 1, 1, 1, 140, 0)
                + b"".join(array.astype("<f8").tobytes() for array in pack[:5])
                + ci.astype("<i4").tobytes()
                + b"".join(array.astype("<f8").tobytes() for array in pack[5:8]))
    assert v1 == expected
    v2 = ri._encode_infer_request(17, 3, phase, pack, ci, version=2, dtype_code=1)
    assert len(v2) / len(v1) == pytest.approx(0.5, abs=0.002)
    decoded_v1 = ri._decode_infer_request(v1, 0)
    decoded_v2 = ri._decode_infer_request(v2, 0)
    for field in ("features", "cards", "peer_weights", "pool_weights", "occupancy", "side",
                  "visible_global", "visible_items"):
        source = getattr(decoded_v1, field)
        assert source.dtype == np.dtype("<f8")
        observed = getattr(decoded_v2, field)
        assert observed.dtype == np.dtype("<f4")
        np.testing.assert_array_equal(observed, source.astype("<f4"))
    np.testing.assert_array_equal(decoded_v2.card_indices, ci)
    exact_v2 = ri._encode_infer_request(17, 3, phase, pack, ci, version=2)
    np.testing.assert_array_equal(ri._decode_infer_request(exact_v2, 0).features, pack[0])
    wrong_length = bytearray(v2)
    struct.pack_into("<I", wrong_length, ri._INFER_STRUCT_V2.size - 4, len(v2))
    for invalid in (v2[:ri._INFER_STRUCT_V2.size - 1], v2[:-1], v2 + b"x", wrong_length):
        with pytest.raises(ValueError, match="truncated|payload_length"):
            ri._decode_infer_request(invalid, 0)


@pytest.mark.parametrize("field", [
    "features", "cards", "peer_weights", "pool_weights", "occupancy", "visible_global", "visible_items", "side",
])
@pytest.mark.parametrize("nonfinite", [np.inf, -np.inf, np.nan])
def test_nonfinite_input_rejected_before_tanh(seed_model, field, nonfinite):
    req, _ = request_for(n_items=2)
    values = getattr(req, field).copy()
    values.flat[0] = nonfinite
    req = replace(req, **{field: values})
    engine = ri.BatchedTorchEngine(seed_model, config("bfloat16"))
    try:
        with pytest.raises(ValueError, match="nonfinite"):
            engine.infer_batch([req])
    finally:
        engine.close()


def test_nonfinite_output_and_float32_cast_overflow(seed_model):
    req, _ = request_for(n_items=2)
    engine = ri.BatchedTorchEngine(seed_model, config("float32"))
    try:
        features = req.features.copy()
        features.flat[0] = np.finfo(np.float64).max
        with pytest.raises(ValueError, match="nonfinite packed inputs"):
            engine.infer_batch([replace(req, features=features)])
        with torch.inference_mode():
            engine.params["value_bias"][0] = np.nan
        with pytest.raises(ValueError, match="nonfinite logits or value"):
            engine.infer_batch([req])
    finally:
        engine.close()


@pytest.mark.parametrize(("dtype", "tol"), list(DTYPES.items()))
def test_mixed_phase_forward_and_single_index_transfer(seed_model, dtype, tol):
    pairs = [request_for(kind, width=4 + i, n_items=i * 2, compact=i % 3 != 0)
             for i, kind in enumerate(KINDS)]
    engine = ri.BatchedTorchEngine(seed_model, config(dtype))
    try:
        with patch.object(engine, "_to_i64", wraps=engine._to_i64) as transfer:
            outputs, _, _ = engine.infer_batch([req for req, _ in pairs])
        transfer.assert_called_once()
        routing = transfer.call_args.args[0]
        assert routing.dtype == np.int64 and routing.ndim == 1 and routing.flags.c_contiguous
        assert engine.params["heads"].dtype == engine.params["value_w"].dtype == engine.state_dtype
        assert engine.params["token_w"].dtype == engine.compute_dtype == getattr(torch, dtype)
        for (req, pack), (logits, value) in zip(pairs, outputs, strict=True):
            expected_logits, expected_value = cpu_reference(seed_model, req, pack)
            assert np.max(np.abs(logits - expected_logits)) < tol
            assert abs(value - expected_value) < tol
    finally:
        engine.close()


@pytest.mark.parametrize(("dtype", "error", "outcome"), [
    ("float32", 0.0035, "warning"), ("bfloat16", 0.004, "within_tolerance"),
    ("bfloat16", 0.03, "degrade"), ("float32", 0.51, "fatal"),
])
def test_audit_precision_tiers_and_cpu_reference(seed_model, dtype, error, outcome, caplog):
    req, pack = request_for("turn", n_items=2)
    logits, value = cpu_reference(seed_model, req, pack)
    seen = []

    class FastEngine:
        def __init__(self, model, cfg):
            seen.append(self)
            self.config = cfg
            self.closed = False
            if len(seen) > 1:
                assert seen[-2].closed

        def infer_batch(self, requests):
            shift = error if self is seen[0] else 0.0
            return [(logits + shift, value + 4e-7) for _ in requests], 0.0, 0.0

        def close(self):
            self.closed = True

    cfg = config(dtype, backend="cuda", device="cuda:0", audit_episode_id=AUDIT_ID, allow_tf32=True)
    with patch.object(ri, "BatchedTorchEngine", FastEngine):
        engine = ri.AuditedRolloutEngine(seed_model, cfg)
        try:
            assert engine.reference.device == "cpu"
            assert engine.reference.model.params is seed_model.params
            assert [fast.config.dtype for fast in seen] == [dtype]
            if outcome == "fatal":
                with pytest.raises(RuntimeError, match="catastrophic rollout shadow divergence"):
                    engine.infer_batch([req])
                assert engine.metrics["audit_tier_events"]["precision_fatal"] == 1
            else:
                outputs, _, _ = engine.infer_batch([req, replace(req, episode_id=AUDIT_ID)])
                np.testing.assert_allclose(outputs[1][0], logits, atol=1e-11, rtol=0)
                assert outputs[1][1] == pytest.approx(value, abs=1e-11)
                assert engine.metrics["fp64_audit_requests"] == engine.metrics["fast_requests"] == 1
                assert engine.metrics["max_abs_residual_error"] == pytest.approx(error)
                assert engine.metrics["max_abs_value_error"] == pytest.approx(4e-7)
                assert engine.metrics["shadow_warnings"] == (outcome != "within_tolerance")
                assert engine.metrics["precision_degraded"] == (outcome == "degrade")
                if outcome == "degrade":
                    assert engine.metrics["fast_dtype"] == "float32"
                    assert engine.fast.config.allow_tf32 is False
                    np.testing.assert_allclose(engine.infer_batch([req])[0][0][0], logits)
                if outcome != "within_tolerance":
                    assert any(getattr(record, "rollout_shadow", {}).get("phase") == "turn"
                               for record in caplog.records)
        finally:
            engine.close()


def test_shadow_stride_beyond_warmup_and_contract_error(seed_model):
    req, _ = request_for("event", width=1, n_items=0)
    engine = ri.AuditedRolloutEngine(seed_model, config("float32", audit_episode_id=AUDIT_ID))
    try:
        engine.infer_batch([req] * 8)
        assert engine.metrics["shadow_requests"] == 8
        samples = [replace(req, req_id=i) for i in range(8, 201)]
        engine.infer_batch(samples)
        assert engine.metrics["shadow_requests"] == 9
        assert engine.metrics["shadow_last_sample"]["req_id"] == 200
        with pytest.raises(ValueError, match="requires decision_features"):
            engine.infer_batch([replace(req, side=None)])
        assert engine.metrics["audit_tier_events"]["contract_fatal"] == 1
        cards = req.cards.copy()
        cards.flat[0] = np.inf
        with pytest.raises(ValueError, match="nonfinite packed inputs"):
            engine.infer_batch([replace(req, episode_id=AUDIT_ID, cards=cards)])
        assert engine.metrics["audit_tier_events"]["numerical_rejected"] == 1
    finally:
        engine.close()


def test_batch_preference_yields_to_old_head(seed_model, monkeypatch, ipc_context):
    server = ri.BatchedRolloutServer(seed_model, config(max_batch_decisions=2, batch_wait_ms=100),
                                    max_workers=3, mp_context=ipc_context)
    turn, _ = request_for("turn")
    event, _ = request_for("event")
    clock = SimpleNamespace(now=80.0)
    monkeypatch.setattr(ri, "perf_counter", lambda: clock.now)
    try:
        first = replace(turn, enqueued_at=79.96)
        other = replace(event, enqueued_at=79.97)
        match = replace(turn, enqueued_at=79.99)
        server._queue.extend((first, other, match))
        assert [id(r) for r in server._next_batch()] == [id(first), id(match)]
        clock.now = 80.08
        server._queue.append(match)
        assert [id(r) for r in server._next_batch()] == [id(other)]

        clock.now = 80.0
        first = replace(turn, enqueued_at=79.91)
        other = replace(event, enqueued_at=79.92)
        server._queue.clear()
        server._queue.extend((first, other, match))
        assert [id(r) for r in server._next_batch()] == [id(first), id(other)]
        server.config = replace(server.config, prefer_phase=False)
        other = replace(event, enqueued_at=79.97)
        server._queue.clear()
        server._queue.extend((first, other, match))
        assert [id(r) for r in server._next_batch()] == [id(first), id(other)]
    finally:
        server.close()


@pytest.mark.parametrize("dtype", ("float32", "bfloat16", "float16"))
def test_concurrent_pipes_v1_v2_and_ppo_telemetry(seed_model, dtype, ipc_context):
    barrier = threading.Barrier(5, timeout=10)
    # Select the CUDA wire policy while exercising real mixed-precision
    # Torch GEMMs against the CPU reference on this CPU-only test runner.
    cfg = config(dtype, mode="cuda", audit_episode_id=AUDIT_ID, batch_wait_ms=15, request_timeout_s=10)
    with ri.BatchedRolloutServer(seed_model, cfg, max_workers=5,
                                 checkpoint_sha="test-weights", mp_context=ipc_context) as server:
        endpoint = server.worker_endpoint()
        legacy = (*endpoint[:3], ri.PROTOCOL_VERSION_V1, endpoint[4])

        def worker(i):
            client = ri.RolloutInferenceClient.attach(legacy if i == 4 else endpoint, close_others=False)
            try:
                assert client._version == (1 if i == 4 else 2)
                assert client._dtype_code == (0 if i == 4 else 1)
                with ri.use_client(client), ri.episode_scope(AUDIT_ID if i == 0 else i):
                    for j in range(4):
                        kind = KINDS[(i + j) % 5]
                        phase, pack, indices = decision(kind, n_items=j, compact=i % 2 == 0)
                        barrier.wait()
                        logits, value = client.infer(phase, pack, indices)
                        assert logits.shape == (12,) and np.isfinite(logits).all() and np.isfinite(value)
                        if i == 0:
                            req, _ = request_for(kind, n_items=j, compact=True)
                            ref_logits, ref_value = cpu_reference(seed_model, req, pack)
                            np.testing.assert_array_equal(logits, ref_logits)
                            assert value == ref_value
            finally:
                client.close()

        with ThreadPoolExecutor(max_workers=5) as workers:
            list(workers.map(worker, range(5)))

    t = server.telemetry()
    assert t["cpu_fallback"] is False and t["clean_shutdown"] is True
    assert t["errors"] == t["numerical_errors"] == 0 and t["fatal_error"] is None
    assert t["fp64_audit_requests"] == 4 and t["fast_requests"] == t["fp32_requests"] == 16
    assert t["fast_dtype"] == dtype
    assert t["total_requests"] == t["fp64_audit_requests"] + t["fast_requests"] == 20
    assert 1 <= t["shadow_requests"] <= min(64, t["fast_requests"])
    assert t["multi_worker_batches"] >= 1 and t["max_batch_decisions"] >= 2
    assert t["same_phase_batches"] + t["mixed_phase_batches"] == t["total_batches"]
    assert t["mean_batch_decisions"] == t["total_requests"] / t["total_batches"]


def test_pipe_isolates_numerical_errors_then_stops_on_contract(seed_model, ipc_context):
    cfg = config("float32", audit_episode_id=AUDIT_ID, batch_wait_ms=40, request_timeout_s=5)
    with ri.BatchedRolloutServer(seed_model, cfg, max_workers=2, mp_context=ipc_context) as server:
        endpoint = server.worker_endpoint()
        bad, good = [ri.RolloutInferenceClient.attach(endpoint, close_others=False) for _ in range(2)]
        assert bad._dtype_code == good._dtype_code == 0
        bad.set_active(True)
        good.set_active(True)
        phase, pack, _ = decision("event", n_items=2)
        malformed = pack[0].copy()
        malformed.flat[0] = np.inf

        def reject():
            with pytest.raises(ValueError, match="nonfinite packed inputs"):
                bad.infer(phase, (malformed, *pack[1:]))

        with ThreadPoolExecutor(max_workers=2) as workers:
            rejected = workers.submit(reject)
            healthy = workers.submit(good.infer, phase, pack)
            rejected.result(timeout=5)
            assert np.isfinite(healthy.result(timeout=5)[0]).all()
        assert np.isfinite(bad.infer(phase, pack)[0]).all()
        with pytest.raises(RuntimeError, match="fatal rollout contract error"):
            bad.infer(phase, pack[:5])
        with pytest.raises(RuntimeError, match="fatal rollout contract error"):
            good.infer(phase, pack)
        bad.close()
        good.close()
    t = server.telemetry()
    assert t["errors"] == 2 and t["numerical_errors"] == 1 and t["total_requests"] == 2
    assert t["audit_tier_events"]["contract_fatal"] == t["audit_tier_events"]["numerical_rejected"] == 1
    assert t["clean_shutdown"]


def test_checkpoint_mismatch_is_fatal(seed_model, ipc_context):
    with ri.BatchedRolloutServer(seed_model, config(), max_workers=2,
                                 checkpoint_sha="expected", mp_context=ipc_context) as server:
        endpoint = server.worker_endpoint()
        client = ri.RolloutInferenceClient.attach(endpoint, close_others=False)
        try:
            with pytest.raises(RuntimeError, match="handshake"):
                ri.RolloutInferenceClient.attach((*endpoint[:4], "wrong"), close_others=False)
            phase, pack, indices = decision("turn")
            with pytest.raises(RuntimeError, match="checkpoint mismatch"):
                client.infer(phase, pack, indices)
        finally:
            client.close()
    assert server.telemetry()["audit_tier_events"]["contract_fatal"] == 1
