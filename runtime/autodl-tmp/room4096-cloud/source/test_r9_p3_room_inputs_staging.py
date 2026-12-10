"""CPU and delayed-DMA regression tests for PPO room input staging."""

from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch

from practice_room.advisor import jc_ppo256 as core, jc_ppo_deep as deep, jc_ppo_torch as ppo
from test_phase_a_ppo_opt import CPU, model, tensor_factory, torch_threads
from test_r5_phase_c1_aux_parity import _career
from test_r7_p3_amp_minibatch_cache import CUDA, MockCudaTorch


def _step(prior, selected):
    return SimpleNamespace(
        prior=prior, selected=selected, old_log_probs=np.zeros(len(prior)), old_value=0.0,
        target=0.0, advantage=0.0, critic_weight=1.0, aux_supervise=False, card_indices=None,
        item_table=None, pack=(np.zeros((1, 1)),) * 7 + (np.empty((0, deep._ITEM_DIM)),),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_vectorized_priors_exact_parity_and_selected_bounds(dtype):
    steps = [
        _step(np.array([0.25, -0.0, np.nextafter(1.0, 2.0)]), 2),
        _step(np.array([0.5], dtype=np.float32), np.int64(0)),
        _step(np.array([-1, 2, 4], dtype=np.int16), 1),
    ]
    reference = []
    for step in steps:
        row = np.zeros((len(step.prior), 2), dtype=dtype)
        row[:, 0] = step.prior
        row[step.selected, 1] = 1
        reference.append(row)
    expected = np.concatenate(reference)
    tensor = tensor_factory(torch.from_numpy(expected).dtype)
    fixed = ppo._RoomInputs(torch, steps, tensor, CPU, dtype)
    actual, offsets = fixed.policy
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()  # Includes the sign bit on zero.
    assert len(offsets) == len(steps) + 1
    np.testing.assert_array_equal(offsets, [0, 3, 4, 7])
    np.testing.assert_array_equal(fixed.gather("policy", np.array([2, 0])).numpy(),
                                  np.concatenate([reference[2], reference[0]]))

    empty, empty_offsets = ppo._RoomInputs(torch, [], tensor, CPU, dtype).policy
    assert empty.shape == (0, 2) and empty.dtype == expected.dtype
    np.testing.assert_array_equal(empty_offsets, [0])
    for invalid in (-1, len(steps[1].prior)):
        # Both global indices are in range but belong to a different step.
        assert 0 <= offsets[1] + invalid < offsets[-1]
        with pytest.raises(ValueError, match="outside the legal options"):
            ppo._RoomInputs(torch, [steps[0], _step(steps[1].prior, invalid), steps[2]], tensor, CPU, dtype)


class DelayedStream:
    def __init__(self, log):
        self.log = log
        self.copies = []
        self.completed = 0
        self.fail_sync = False

    def enqueue(self, source):
        dst = SimpleNamespace(value=None)
        self.copies.append((source, source.copy(), dst))
        return dst

    def complete(self, through):
        for source, expected, dst in self.copies[self.completed:through]:
            np.testing.assert_array_equal(source, expected, err_msg="pinned buffer overwritten before DMA")
            dst.value = source.copy()
        self.completed = max(self.completed, through)

    def synchronize(self):
        self.log.append(("stream_wait", self))
        if self.fail_sync:
            raise RuntimeError("stream sync failed")
        self.complete(len(self.copies))


class DelayedEvent:
    def __init__(self, log):
        self.log = log
        self.marker = None
        self.fail_record = False
        self.fail_sync = False

    def record(self, stream):
        self.log.append(("record", self))
        if self.fail_record:
            raise RuntimeError("event record failed")
        self.marker = (stream, len(stream.copies))

    def synchronize(self):
        self.log.append(("event_wait", self))
        assert self.marker is not None, "waited on an unrecorded event"
        if self.fail_sync:
            raise RuntimeError("event sync failed")
        stream, through = self.marker
        stream.complete(through)


class PinnedView:
    def __init__(self, runtime, array):
        self.runtime, self.array = runtime, array
        self.shape = array.shape

    def __getitem__(self, index):
        return PinnedView(self.runtime, self.array[index])

    def numpy(self):
        return self.array

    def to(self, device, *, non_blocking):
        assert device == CUDA and non_blocking
        self.runtime.log.append(("copy", self.shape))
        dst = self.runtime.stream.enqueue(self.array)
        if self.runtime.fail_copy:
            raise RuntimeError("copy failed after enqueue")
        return dst


class DelayedCudaTorch:
    from_numpy = staticmethod(torch.from_numpy)

    def __init__(self):
        self.log = []
        self.stream = DelayedStream(self.log)
        self.fail_copy = False
        self.cuda = SimpleNamespace(Event=self.event, current_stream=self.current_stream)

    def event(self):
        event = DelayedEvent(self.log)
        self.log.append(("event", event))
        return event

    def current_stream(self, device):
        assert device == CUDA
        return self.stream

    def empty(self, shape, *, dtype, pin_memory):
        assert pin_memory
        self.log.append(("allocate", shape))
        return PinnedView(self, torch.empty(shape, dtype=dtype).numpy())

    def inputs(self, device=CUDA):
        return ppo._RoomInputs(self, [], tensor_factory(torch.float64), device, np.float64,
                               cuda_cache_bytes=0)


@pytest.mark.parametrize("index", [-1, 4])
def test_take_rejects_negative_and_out_of_bounds_indices(index):
    mock = DelayedCudaTorch()
    fixed = mock.inputs()
    with pytest.raises((ValueError, IndexError)):
        fixed._take(np.arange(4.0), np.array([index]), logical_field="loss")
    fixed.close()
    assert not fixed._staging
    assert not mock.stream.copies


def test_mock_cuda_staging_delayed_dma_slot_isolation_resize_and_event_reuse():
    mock = DelayedCudaTorch()
    fixed = mock.inputs()
    data = np.arange(16.0).reshape(8, 2)
    other_dtype = data.astype(np.float32)

    def take(field, indices, array=data):
        return fixed._take(array, np.array(indices, dtype=np.intp), logical_field=field)

    first = take(0, [3, 2])
    slot = fixed._staging[(0, data.dtype, (2,))]
    event, buf = slot.event, slot.buf
    assert mock.log == [("event", event), ("allocate", (2, 2)), ("copy", (2, 2)), ("record", event)]
    assert first.value is None and slot.pending and slot.record_succeeded

    mark = len(mock.log)
    second = take(0, [0])
    assert mock.log[mark:] == [("event_wait", event), ("copy", (1, 2)), ("record", event)]
    assert slot.event is event and slot.buf is buf
    assert second is not first and second.value is None
    np.testing.assert_array_equal(first.value, data[[3, 2]])

    mark = len(mock.log)
    other_field = take("policy", [4])
    other_tail = take(0, [5], data[:, :1])
    other_type = take(0, [6], other_dtype)
    assert len(fixed._staging) == 4
    assert not any(action.endswith("_wait") for action, _ in mock.log[mark:])
    assert all(dst.value is None for dst in (second, other_field, other_tail, other_type))

    mark = len(mock.log)
    event.fail_sync = True
    with pytest.raises(RuntimeError, match="event sync failed"):
        take(0, [2, 1, 0])
    assert mock.log[mark:] == [("event_wait", event)]
    assert slot.buf is buf and slot.pending and slot.record_succeeded
    event.fail_sync = False

    mark = len(mock.log)
    grown = take(0, [2, 1, 0])
    assert mock.log[mark:] == [
        ("event_wait", event), ("allocate", (3, 2)), ("copy", (3, 2)), ("record", event),
    ]
    assert slot.buf is not buf and slot.event is event
    np.testing.assert_array_equal(second.value, data[[0]])
    assert all(dst.value is None for dst in (grown, other_field, other_tail, other_type))

    # Leave a completed record on the event from a different stream.
    previous_stream = mock.stream
    new_stream = mock.stream = DelayedStream(mock.log)
    event.fail_record = new_stream.fail_sync = True
    mark = len(mock.log)
    with pytest.raises(RuntimeError, match="event record failed") as error:
        take(0, [7])
    assert str(error.value.__cause__) == "stream sync failed"
    assert mock.log[mark:] == [
        ("event_wait", event), ("copy", (1, 2)), ("record", event), ("stream_wait", new_stream),
    ]
    assert event.marker[0] is previous_stream and previous_stream.completed == len(previous_stream.copies)
    assert slot.pending and not slot.record_succeeded and slot.pending_stream is new_stream
    np.testing.assert_array_equal(grown.value, data[[2, 1, 0]])
    np.testing.assert_array_equal(other_field.value, data[[4]])
    np.testing.assert_array_equal(other_tail.value, data[[5], :1])
    np.testing.assert_array_equal(other_type.value, other_dtype[[6]])
    assert fixed.remaining == 0

    # close must use the captured stream, even with a different current stream.
    mock.stream = previous_stream
    sibling = take("policy", [1])
    mark = len(mock.log)
    with pytest.raises(RuntimeError, match="stream sync failed"):
        fixed.close()
    waits = mock.log[mark:]
    assert ("event_wait", event) not in waits
    assert ("stream_wait", new_stream) in waits
    assert slot.pending and not slot.record_succeeded and slot.pending_stream is new_stream
    assert fixed._staging and new_stream.copies[0][2].value is None
    np.testing.assert_array_equal(sibling.value, data[[1]])

    new_stream.fail_sync = False
    mark = len(mock.log)
    fixed.close()
    fixed.close()
    assert mock.log[mark:] == [("stream_wait", new_stream)]
    assert not fixed._staging and not slot.pending and slot.pending_stream is None
    np.testing.assert_array_equal(new_stream.copies[0][2].value, data[[7]])
    np.testing.assert_array_equal(first.value, data[[3, 2]])

    mark = len(mock.log)
    for device in (CPU, torch.device("privateuseone:0")):
        non_cuda = mock.inputs(device)
        np.testing.assert_array_equal(non_cuda._take(data, np.array([1, 2]), logical_field=0).numpy(),
                                      data[[1, 2]])
        non_cuda.close()
        assert not non_cuda._staging and len(mock.log) == mark


def test_copy_error_after_enqueue_drains_stream_before_reuse():
    mock = DelayedCudaTorch()
    fixed = mock.inputs()
    data = np.arange(4.0)
    mock.fail_copy = True
    with pytest.raises(RuntimeError, match="copy failed after enqueue"):
        fixed._take(data, np.array([2]), logical_field="loss")
    slot = fixed._staging[("loss", data.dtype, ())]
    assert not slot.pending and not slot.record_succeeded and slot.pending_stream is None
    assert mock.stream.completed == 1 and slot.event.marker is None
    mark = len(mock.log)
    fixed.close()
    assert not fixed._staging and len(mock.log) == mark


@pytest.mark.parametrize("optimizer_fails", [False, True])
def test_fixed_released_before_parameter_and_adam_readback(model, monkeypatch, optimizer_fails):
    mock = MockCudaTorch()
    room_inputs = ppo._RoomInputs
    mock.install_update(monkeypatch)
    refs, closed, readbacks = [], [], []

    class ObservedInputs(room_inputs):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            resident = self.policy[0]
            assert self.device == CUDA and isinstance(resident, torch.Tensor)
            refs.extend((weakref.ref(self), weakref.ref(resident)))

        def device_indices(self, indices):
            # Resident CUDA tables and indices are both backed by CPU tensors in this mock.
            return torch.from_numpy(np.ascontiguousarray(indices, dtype=np.int64))

        def close(self):
            super().close()
            assert not self._staging and refs[1]() is None
            closed.append(True)

    readback = ppo._readback

    def checked_readback(tensors, dtype, *, copy=False, transfers=None):
        assert closed == [True] and len(refs) == 2 and all(ref() is None for ref in refs)
        readbacks.append((dtype, copy))
        return readback(tensors, dtype, copy=copy, transfers=transfers)

    monkeypatch.setattr(ppo, "_RoomInputs", ObservedInputs)
    monkeypatch.setattr(ppo, "_readback", checked_readback)
    episodes = [_career(model, np.random.default_rng(121), (2, 3))]
    if optimizer_fails:
        delayed = DelayedCudaTorch()

        def failed_adam(*args, **kwargs):
            fixed = kwargs["fixed"]
            assert fixed is refs[0]()
            fixed.torch = delayed
            dst = fixed._take(np.arange(4.0), np.array([2]), logical_field="loss")
            assert dst.value is None
            raise RuntimeError("optimizer failed")

        monkeypatch.setattr(ppo, "_adam", failed_adam)
        with pytest.raises(RuntimeError, match="optimizer failed"):
            ppo.update(model, episodes, device="cuda", epochs=1, persist_adam=True)
        assert closed == [True] and not readbacks
        np.testing.assert_array_equal(delayed.stream.copies[0][2].value, [2.0])
    else:
        ppo.update(model, episodes, device="cuda", epochs=1, persist_adam=True)
        assert readbacks == [(np.dtype("<f4"), False)] * 2 + [(np.dtype(np.float64), True)]


def test_numpy_torch_update_parity_with_r9_3(model):
    rng = np.random.default_rng(903)
    episodes = [_career(model, rng, (3, 1, 2)), _career(model, rng, (4, 2), kind="event", reward=1.1)]
    options = dict(epochs=2, batch_size=3, seed=9)
    expected, numpy_report = core.update(model, episodes, **options)
    actual, torch_report = ppo.update(model, episodes, device="torch-cpu", **options)
    assert actual.params.keys() == expected.params.keys()
    for name, weights in actual.params.items():
        reference = expected.params[name]
        assert weights.dtype == reference.dtype == np.float64
        assert np.isfinite(weights).all() and np.isfinite(reference).all(), name
        assert np.max(np.abs(weights - reference), initial=0.0) < 1e-12, name
    for stage in ("before", "after"):
        for metric in ("loss", "policy_loss", "value_loss", "entropy"):
            value, reference = torch_report[stage][metric], numpy_report[stage][metric]
            assert np.isfinite(value) and np.isfinite(reference)
            assert abs(value - reference) < 1e-12, (stage, metric)
