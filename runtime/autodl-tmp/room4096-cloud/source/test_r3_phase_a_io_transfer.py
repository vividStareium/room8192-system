"""Round 3A checkpoint I/O, transactional writer and CUDA transfer contracts."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from dataclasses import replace
import errno
import hashlib
import os
from pathlib import Path
from threading import Event
import tracemalloc
from types import MappingProxyType
import weakref
import zipfile

import numpy as np
import pytest
import torch

import finetune_jc_ppo256 as fine
import train_jc_room_auto as room
from practice_room.advisor import jc_cuda_budget as cuda
from practice_room.advisor import jc_ppo_deep as deep
from practice_room.advisor import jc_ppo_torch as ppo
from test_phase_a_ppo_opt import episode


def checkpoint_inputs(*, compact=True):
    layout = dict(architecture=deep.ROOM_ARCHITECTURE)
    if compact:
        layout.update(token_dim=64, visible_dim=64, split_policy=True, residual_rank=64,
                      candidate_dim=64, critic_depth=2)
    rng = np.random.default_rng(39)
    model = deep._model({name: rng.normal(0, 0.03, shape)
                         for name, shape in deep._shapes(**layout).items()}, **layout)
    adam = {name: np.zeros(shape, dtype=dtype)
            for name, (shape, dtype) in deep._room_adam_layout(**model._layout()).items()}
    adam["adam_version"][...] = 1
    adam["adam_iteration"][...] = 3
    adam["adam_head_times"][:] = 2
    for name, array in adam.items():
        if name.startswith(("adam_first_", "adam_second_")):
            array.fill(0.125 if name.startswith("adam_second_") else -0.25)
            array.flat[0] = -0.0
    return model, adam


@pytest.fixture
def inputs():
    return checkpoint_inputs()


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def assert_checkpoint(path, sha, model, adam):
    restored, state = deep.load_model(path, with_adam=True)
    assert file_digest(path) == sha
    assert deep.parameter_sha(restored) == deep.parameter_sha(model)
    for name, expected in adam.items():
        assert memoryview(state[name]).cast("B") == memoryview(expected).cast("B")


@pytest.mark.parametrize("force_zip64", [False, True])
def test_single_pass_npz_bytes_and_bounded_verification(tmp_path, monkeypatch, force_zip64):
    model, adam = checkpoint_inputs(compact=force_zip64)
    if force_zip64:
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 32 * 1024)
        # Exercise a strided C-order member and physical order different from the SHA order.
        weights = dict(reversed(tuple(model.params.items())))
        weights["heads"] = weights["heads"][:, ::-1]
        model = replace(model, params=MappingProxyType(weights))
    metadata = deep._metadata_bytes(model.architecture, model.token_dim, model.visible_dim,
                                   model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth)
    reference = tmp_path / "reference.npz"
    np.savez(reference, metadata=np.frombuffer(metadata, dtype=np.uint8), **model.params, **adam)
    output = tmp_path / "model.npz"
    actual_open = Path.open
    actual_verify = deep._verify_saved_npz
    actual_fsync = os.fsync
    reads, opens, seals, verification = [], [], [], []

    class SequentialFile:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def fileno(self):
            return self.file.fileno()

        def read(self, size):
            assert 0 < size <= deep._IO_CHUNK
            offset = self.file.tell()
            data = self.file.read(size)
            reads.append((offset, len(data)))
            return data

    def open_file(path, mode="r", *args, **kwargs):
        result = actual_open(path, mode, *args, **kwargs)
        if mode == "rb" and path.name.startswith(".checkpoint-"):
            assert seals
            opens.append(path)
            return SequentialFile(result)
        return result

    def fsync(fd):
        actual_fsync(fd)
        seals.append(fd)

    def verify(*args):
        tracemalloc.start()
        try:
            result = actual_verify(*args)
            verification.append((result, tracemalloc.get_traced_memory()[1]))
            return result
        finally:
            tracemalloc.stop()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        patch.setattr(deep.os, "fsync", fsync)
        patch.setattr(deep, "_verify_saved_npz", verify)
        sha = deep.save_model(model, output, adam_state=adam)
    assert len(opens) == 1
    offset = 0
    for start, size in reads:
        assert start == offset
        offset += size
    assert offset == output.stat().st_size
    assert output.read_bytes() == reference.read_bytes()
    assert_checkpoint(output, sha, model, adam)
    [(digests, peak)] = verification
    assert digests == (file_digest(reference), deep.parameter_sha(model))
    assert peak < 3 * deep._IO_CHUNK
    if not force_zip64:
        assert peak < sum(value.nbytes for value in adam.values())


@pytest.mark.parametrize("damage", ["payload", "directory", "already_verified"])
def test_corrupted_temporary_is_never_published(tmp_path, monkeypatch, inputs, damage):
    model, adam = inputs
    target = tmp_path / "model.npz"
    verify = deep._verify_saved_npz

    def corrupt(source, length, *args):
        result = verify(source, length, *args) if damage == "already_verified" else None
        temporary, = tmp_path.glob(".checkpoint-*.tmp")
        with temporary.open("r+b") as edit:
            edit.seek(length - 10 if damage == "directory" else 1024)
            offset = edit.tell()
            original = edit.read(1)
            edit.seek(offset)
            edit.write(bytes([original[0] ^ 1]))
        if damage == "already_verified":
            stat = temporary.stat()
            os.utime(temporary, ns=(stat.st_atime_ns, stat.st_mtime_ns - 1_000_000_000))
            return result
        return verify(source, length, *args)

    monkeypatch.setattr(deep, "_verify_saved_npz", corrupt)
    with pytest.raises(ValueError, match="read-back"):
        deep.save_model(model, target, adam_state=adam)
    assert list(tmp_path.iterdir()) == []


def test_no_replace_fallback_is_atomic(tmp_path, monkeypatch, inputs):
    model, adam = inputs
    path = tmp_path / "model.npz"

    def unsupported(*args):
        raise OSError(errno.EXDEV, "injected hard-link failure")

    monkeypatch.setattr(deep.os, "link", unsupported)
    assert_checkpoint(path, deep.save_model(model, path, adam_state=adam), model, adam)
    original = path.read_bytes()
    race = tmp_path / "race.npz"

    def appears_during_publication(source, target):
        target.write_bytes(original)
        unsupported()

    monkeypatch.setattr(deep.os, "link", appears_during_publication)
    with pytest.raises(FileExistsError):
        deep.save_model(model, race, adam_state=adam)
    assert race.read_bytes() == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ["model.npz", "race.npz"]


def test_snapshot_is_readonly_and_drain_returns_verified_receipt(tmp_path, monkeypatch, inputs):
    model, adam = inputs
    path = tmp_path / "async.npz"
    expected = deep.parameter_sha(model)
    expected_adam = {name: array.copy() for name, array in adam.items()}
    entered, resume = Event(), Event()
    save = fine.save_checkpoint
    observed = []

    def paused(path, snapshot, architecture, *, adam_state):
        assert all(not arr.flags.writeable for arr in (*snapshot.params.values(), *adam_state.values()))
        assert all(not np.shares_memory(arr, model.params[name]) for name, arr in snapshot.params.items())
        observed.append(weakref.ref(snapshot.params["heads"]))
        entered.set()
        assert resume.wait(10)
        return save(path, snapshot, architecture, adam_state=adam_state)

    monkeypatch.setattr(fine, "save_checkpoint", paused)
    commits = []
    with fine.AsyncCheckpointWriter() as writer:
        size = writer.submit(path, model, model.architecture, adam_state=adam, post_publish=commits.append)
        try:
            assert entered.wait(10)
            model.params["heads"].flags.writeable = True
            model.params["heads"][:] = 42
            adam["adam_first_heads"][:] = 27
            assert not path.exists() and not commits
        finally:
            resume.set()
        receipt = writer.drain()
        assert writer.drain() == receipt
        assert observed[0]() is None
    assert commits == [receipt]
    assert receipt.path == path
    assert receipt.snapshot_bytes == size == sum(a.nbytes for a in (*model.params.values(), *adam.values()))
    restored, moments = deep.load_model(path, with_adam=True)
    assert deep.parameter_sha(restored) == expected
    assert receipt.sha256 == file_digest(path)
    for name, value in moments.items():
        assert value.tobytes() == expected_adam[name].tobytes()


def test_backpressure_blocks_before_second_snapshot(tmp_path, monkeypatch, inputs):
    model, adam = inputs
    entered, resume, submitting = Event(), Event(), Event()
    save = fine.save_checkpoint
    writes, snapshots, active = [], [], []
    freeze = fine.AsyncCheckpointWriter._freeze_arrays

    def track_snapshot(arrays):
        assert not active
        snapshots.append(arrays)
        return freeze(arrays)

    def paused(path, *args, **kwargs):
        assert not active
        active.append(path)
        try:
            if path.name == "first.npz":
                entered.set()
                assert resume.wait(10)
            writes.append(path.name)
            return save(path, *args, **kwargs)
        finally:
            active.pop()

    def submit_second(writer):
        submitting.set()
        return writer.submit(tmp_path / "second.npz", model, model.architecture, adam_state=adam)

    monkeypatch.setattr(fine, "save_checkpoint", paused)
    monkeypatch.setattr(fine.AsyncCheckpointWriter, "_freeze_arrays", staticmethod(track_snapshot))
    with fine.AsyncCheckpointWriter() as writer, ThreadPoolExecutor(1) as callers:
        writer.submit(tmp_path / "first.npz", model, model.architecture, adam_state=adam)
        try:
            assert entered.wait(10)
            future = callers.submit(submit_second, writer)
            assert submitting.wait(10)
            with pytest.raises(TimeoutError):
                future.result(timeout=0.1)
            assert len(snapshots) == 2
        finally:
            resume.set()
        assert future.result(timeout=10) > 0
        assert writer.drain().path.name == "second.npz"
    assert writes == ["first.npz", "second.npz"]


def test_writer_disk_full_failure_and_restart(tmp_path, monkeypatch, inputs):
    model, adam = inputs
    previous = tmp_path / "previous.npz"
    previous_sha = deep.save_model(model, previous, adam_state=adam)
    candidate = tmp_path / "candidate.npz"
    manifest = tmp_path / "manifest.json"
    room.atomic_json(manifest, {"sha256": previous_sha})
    original_manifest = manifest.read_bytes()

    def commit(receipt):
        assert file_digest(receipt.path) == receipt.sha256
        room.atomic_json(manifest, {"sha256": receipt.sha256})

    def disk_full(output, **arrays):
        output.write(b"partial checkpoint")
        raise OSError(errno.ENOSPC, "injected disk full")

    with monkeypatch.context() as patch:
        patch.setattr(deep.np, "savez", disk_full)
        with pytest.raises(OSError, match="injected disk full"), fine.AsyncCheckpointWriter() as writer:
            writer.submit(candidate, model, model.architecture, adam_state=adam, post_publish=commit)
            with pytest.raises(OSError) as failure:
                writer.drain()
            assert failure.value.errno == errno.ENOSPC
            with pytest.raises(OSError, match="injected disk full"):
                writer.submit(candidate, model, model.architecture, adam_state=adam)
    assert set(tmp_path.iterdir()) == {previous, manifest}
    assert manifest.read_bytes() == original_manifest
    assert_checkpoint(previous, previous_sha, model, adam)

    orphan = tmp_path / ".checkpoint-interrupted.tmp"
    orphan.write_bytes(b"interrupted")
    adam["adam_iteration"][...] += 1
    with fine.AsyncCheckpointWriter() as writer:
        writer.submit(candidate, model, model.architecture, adam_state=adam, post_publish=commit)
    receipt = writer.drain()
    assert_checkpoint(candidate, receipt.sha256, model, adam)
    assert room.read_json(manifest) == {"sha256": receipt.sha256}
    assert file_digest(previous) == previous_sha
    assert orphan.read_bytes() == b"interrupted"


def test_config_defaults_and_snapshot_budget(tmp_path, inputs):
    assert fine.resolve_async_checkpoint_config({}) == fine.AsyncCheckpointConfig(False, 8 * 1024**3)
    config = fine.resolve_async_checkpoint_config({"UMA_ASYNC_CHECKPOINT": "True",
                                                   "UMA_ASYNC_CHECKPOINT_MAX_BYTES": "31"})
    assert (config.enabled, config.max_bytes) == (True, 31)
    model, adam = inputs
    with fine.AsyncCheckpointWriter(config.max_bytes) as writer:
        with pytest.raises(MemoryError, match="budget is 31"):
            writer.submit(tmp_path / "never.npz", model, model.architecture, adam_state=adam)
        assert writer.drain() is None
    assert list(tmp_path.iterdir()) == []


def test_resident_seal_waits_before_receipts(tmp_path, monkeypatch, inputs):
    model, adam = inputs
    folder = tmp_path / "batch-0001"
    folder.mkdir()
    child_path = folder / "checkpoint.npz"
    report = dict(architecture=model.architecture, batches=[dict(phase_timing={})], args={}, wall_seconds=0)
    batch = fine.ResidentBatch(tmp_path, model, model, adam, report, {}, None)
    original = fine.save_checkpoint
    entered, resume = Event(), Event()

    def paused(path, *args, **kwargs):
        if path == child_path:
            entered.set()
            assert resume.wait(10)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(fine, "save_checkpoint", paused)
    with fine.AsyncCheckpointWriter() as writer, ThreadPoolExecutor(1) as caller:
        future = caller.submit(batch.seal, _async_checkpoint=writer)
        try:
            assert entered.wait(10)
            assert not (tmp_path / "checkpoint.npz").exists()
            assert not (tmp_path / "report.json").exists()
            assert not (folder / "update.json").exists()
        finally:
            resume.set()
        parent_path, parent_sha = future.result(timeout=10)
        receipt = writer.drain()
    assert file_digest(parent_path) == parent_sha
    assert os.path.samefile(tmp_path / "checkpoint.npz", child_path)
    assert room.read_json(folder / "update.json")["checkpoint_sha256"] == receipt.sha256
    assert room.read_json(tmp_path / "report.json")["checkpoint_sha256"] == receipt.sha256
    assert_checkpoint(child_path, receipt.sha256, model, adam)


class DelayedCopies:
    """A simulated copy engine that touches staging memory only at event sync."""

    def __init__(self, monkeypatch):
        self.pending = {}
        self.log = []
        self.unrecorded = None
        self.slots = set()
        self.next_slot = 0
        copy = torch.Tensor.copy_
        numpy = torch.Tensor.numpy

        def checked_copy(dst, src, non_blocking=False):
            if not non_blocking:
                return copy(dst, src)
            assert self.unrecorded is None
            self.unrecorded = lambda: copy(dst, src)
            self.log.append("copy")
            return dst

        def checked_numpy(tensor, *args, **kwargs):
            if tensor.data_ptr() in self.slots:
                slot = self.slot_addresses.index(tensor.data_ptr())
                assert slot not in self.pending
                self.log.append(("host", slot))
            return numpy(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", checked_copy)
        monkeypatch.setattr(torch.Tensor, "numpy", checked_numpy)

    def pool(self, *, chunk_bytes=64 * 1024, max_bytes=256 * 1024):
        pool = cuda.PinnedTransferPool(torch, "cpu", chunk_bytes=chunk_bytes, max_bytes=max_bytes,
                                       stream=self, event_factory=self.event)
        self.slot_addresses = [slot.data_ptr() for slot in pool._slots]
        self.slots = set(self.slot_addresses)
        return pool

    def event(self):
        slot = self.next_slot
        self.next_slot += 1
        stream = self

        class CopyEvent:
            def record(self, owner):
                assert owner is stream and slot not in stream.pending and stream.unrecorded is not None
                stream.pending[slot], stream.unrecorded = stream.unrecorded, None
                stream.log.append(("record", slot))

            def synchronize(self):
                stream.pending.pop(slot)()
                stream.log.append(("sync", slot))

        return CopyEvent()

    def synchronize(self):
        raise AssertionError("Successful copies must use individual events")


@pytest.mark.parametrize("size", [32 * 1024, 64 * 1024, 300 * 1024])
def test_pinned_transfer_double_buffering(size, monkeypatch):
    stream = DelayedCopies(monkeypatch)
    values = np.random.default_rng(200).integers(0, 2**32, size=size // 4, dtype=np.uint32).view(np.float32)
    with stream.pool() as pool:
        assert pool.allocated_bytes == 128 * 1024
        tensor = pool.upload(values, torch.float32)
        uploaded = stream.log[:]
        stream.log.clear()
        restored = pool.download(tensor, np.float32)
        assert not stream.pending
    assert pool.allocated_bytes == 0
    assert restored.tobytes() == values.tobytes()
    count = (size + 65535) // 65536
    for log in (uploaded, stream.log):
        assert [slot for kind, slot in (entry for entry in log if isinstance(entry, tuple))
                if kind == "record"] == [i % 2 for i in range(count)]
        if count > 1:
            assert log.index(("record", 1)) < log.index(("sync", 0))


def test_pinned_cap_and_opt_in_config(monkeypatch):
    config = cuda.resolve_pinned_transfer_config({})
    assert config == cuda.PinnedTransferConfig(False, 128 * cuda.MIB, 512 * cuda.MIB)
    config = cuda.resolve_pinned_transfer_config({"UMA_PPO_PINNED_TRANSFER": "on",
                                                  "UMA_PPO_PINNED_TRANSFER_MAX_MIB": "4096"})
    assert config.enabled and config.max_bytes == 512 * cuda.MIB
    stream = DelayedCopies(monkeypatch)
    with stream.pool(chunk_bytes=256 * 1024, max_bytes=256 * 1024) as pool:
        assert pool.chunk_bytes == 128 * 1024 and pool.allocated_bytes <= 256 * 1024


@pytest.mark.parametrize("mock_cuda", [True, False], ids=["cpu-event-mock", "native-cuda"])
def test_update_pinned_parity(inputs, monkeypatch, mock_cuda):
    if not mock_cuda and not torch.cuda.is_available():
        pytest.skip("native CUDA parity requires a CUDA device")
    model, adam = inputs
    if mock_cuda:
        events = DelayedCopies(monkeypatch)
        monkeypatch.setattr(ppo, "_native_device", lambda *_: torch.device("cpu"))

        @contextmanager
        def transfer_context(*_):
            if cuda.resolve_pinned_transfer_config().enabled:
                with events.pool() as transfers:
                    yield transfers
            else:
                yield None

        monkeypatch.setattr(ppo, "_pinned_transfers", transfer_context)
        device = ppo.ResolvedDevice("cuda", "cuda", 0, "simulated CPU", "float32")
        monkeypatch.setattr(ppo, "resolve_device", lambda _: device)
    else:
        device = "cuda"
    monkeypatch.setenv("UMA_PPO_AMP", "off")
    data = [episode(model, ((2, 3), (3, 4), (4, 5)))]
    options = dict(device=device, epochs=1, persist_adam=True, adam_state=adam, replay_after=False)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        monkeypatch.setenv("UMA_PPO_PINNED_TRANSFER", "0")
        expected, expected_report, expected_adam = ppo.update(model, data, **options)
        monkeypatch.setenv("UMA_PPO_PINNED_TRANSFER", "1")
        actual, report, actual_adam = ppo.update(model, data, **options)
    finally:
        torch.set_num_threads(previous_threads)
    assert actual.params.keys() == expected.params.keys()
    assert deep.parameter_sha(actual) == deep.parameter_sha(expected)
    assert report == expected_report
    for name, value in actual_adam.items():
        assert value.tobytes() == expected_adam[name].tobytes()
    if mock_cuda:
        assert ("record", 1) in events.log and not events.pending
