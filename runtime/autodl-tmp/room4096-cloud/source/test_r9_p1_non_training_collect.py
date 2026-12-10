"""Checkpoint loading and SHA bindings for training and validation collection."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

import finetune_jc_ppo256 as fine
from practice_room.advisor import jc_ppo_deep as deep, jc_rollout_inference as rollout
from test_r3_phase_a_io_transfer import checkpoint_inputs


@pytest.fixture
def collection(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint.npz'
    output = tmp_path / 'rollout'
    job = dict(seed=1, policy_seed=51, group='OPEN')
    frozen = dict(sources={}, snapshot={}, new_card=None, spaces_sha256='test', architecture=deep.ROOM_ARCHITECTURE)
    # Capture worker initialization arguments without running the worker's own checkpoint load.
    executor = Mock(side_effect=lambda **_: ThreadPoolExecutor(max_workers=1))
    worker = Mock(return_value=dict(job=job, terminal=dict(status='ok'), player_seconds=0., trace=[]))
    monkeypatch.setattr(fine, 'ProcessPoolExecutor', executor)
    monkeypatch.setattr(fine, 'worker_play', worker)

    def collect(**kwargs):
        return fine.collect([job], checkpoint, frozen, 1, output,
                            _worker_concurrency=1, _async_archive=False, **kwargs)

    return SimpleNamespace(checkpoint=checkpoint, manifest_path=output / 'manifest.json', collect=collect,
                           worker=worker, executor=executor)


@pytest.fixture
def saved_model(collection):
    model, _ = checkpoint_inputs()
    deep.save_model(model, collection.checkpoint)
    return model


@pytest.mark.parametrize('changed', [False, True], ids=['frozen', 'changed-during-rollout'])
def test_non_training_cpu_collect_skips_main_process_load(collection, monkeypatch, changed):
    checkpoint_bytes = b'worker-only checkpoint'
    collection.checkpoint.write_bytes(checkpoint_bytes)
    file_sha = sha256(checkpoint_bytes).hexdigest()
    load = Mock(side_effect=AssertionError('Unexpected main process checkpoint load'))
    monkeypatch.setattr(fine, 'load_checkpoint', load)

    if changed:
        def change_checkpoint(*_args, **_kwargs):
            collection.checkpoint.write_bytes(b'changed checkpoint')
            return collection.worker.return_value

        collection.worker.side_effect = change_checkpoint
        with pytest.raises(ValueError, match='Checkpoint changed during rollout'):
            collection.collect(_training_round_id=None, _allow_batched_rollout=False)
        assert not collection.manifest_path.exists()
    else:
        _, manifest = collection.collect(_training_round_id=None, _allow_batched_rollout=False)
        stored = json.loads(collection.manifest_path.read_bytes())
        assert stored['checkpoint_parameter_sha256'] is manifest['checkpoint_parameter_sha256'] is None
        assert stored['checkpoint_sha256'] == stored['checkpoint_file_sha256'] == file_sha
        assert 'training_round_id' not in stored

    load.assert_not_called()
    assert collection.executor.call_args.kwargs['initargs'][3:5] == (collection.checkpoint, file_sha)


def test_training_cpu_collect_loads_and_hashes_parameters(collection, saved_model, monkeypatch):
    load = Mock(wraps=fine.load_checkpoint)
    monkeypatch.setattr(fine, 'load_checkpoint', load)

    _, manifest = collection.collect(_training_round_id=1, _allow_batched_rollout=False,
                                     _checkpoint_parameter_sha256=None)

    load.assert_called_once_with(collection.checkpoint, saved_model.architecture)
    assert manifest['training_round_id'] == 1
    assert manifest['checkpoint_parameter_sha256'] == deep.parameter_sha(saved_model)


def test_non_training_batched_collect_loads_and_uses_model(collection, saved_model, monkeypatch):
    load = Mock(wraps=fine.load_checkpoint)
    monkeypatch.setattr(fine, 'load_checkpoint', load)
    config = SimpleNamespace(enabled=True, record_blend_alpha=False, blend_alpha=0., audit_episode_id=None,
                             collection_device_label=lambda: 'cpu')
    endpoint = object()
    server = MagicMock()
    server.__enter__.return_value = server
    server.worker_endpoint.return_value = endpoint
    server.telemetry.return_value = dict(clean_shutdown=True, cpu_fallback=False, errors=0, device='cpu',
                                         dtype='float64', total_requests=0, total_batches=0,
                                         mean_batch_decisions=0., max_batch_decisions=0, max_batch_options=0,
                                         multi_episode_batches=0, server_forward_seconds=0.)
    start_server = Mock(return_value=server)
    monkeypatch.setattr(rollout, 'BatchedRolloutServer', start_server)

    _, manifest = collection.collect(_training_round_id=None, _allow_batched_rollout=True, _rollout_config=config)

    load.assert_called_once_with(collection.checkpoint, saved_model.architecture)
    start_server.assert_called_once()
    server_model, server_config = start_server.call_args.args
    assert server_config is config
    assert start_server.call_args.kwargs['checkpoint_sha'] == manifest['checkpoint_file_sha256']
    assert collection.executor.call_args.kwargs['initargs'][-1] is endpoint
    assert manifest['checkpoint_parameter_sha256'] == deep.parameter_sha(server_model) == deep.parameter_sha(saved_model)
