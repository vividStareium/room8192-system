"""Continue PPO weights on a read-only snapshot of today's card pool.

Each batch samples the current frozen checkpoint before calling the existing PPO
update. OLD/FORCED are assigned decks and receive career-only policy credit;
OPEN samples five deck picks from the network. Held-out model pairs share policy seeds.
Room256 float32 Torch updates carry Adam state in their batch checkpoints.
Use a new output directory on every invocation, including continuation runs.
JSON defaults to ppo256; NPZ detects its stored deep architecture without migration.
Explicit deep1536 migrates old JSON; deep4096 migrates PPO256 or deep1536 once,
using --seed. Both context variants extend a deep4096 parent with a zero-output
event/shop adapter. deep4096_context256 has two independent 256-wide branches.
deep4096_visible256 extends a trained deep4096_context256 NPZ with a zero-output
visible-state adapter on all career decisions. deep256_room256_trial migrates a visible256
parent with the same tensors. OPEN samples all five unlocked slots; controlled fixed decks
remain supported. Deep NPZs resume directly.
--update-device selects only the optimizer backend; rollout/validation stay on
CPU. --overlap-validation overlaps the final GPU update with the independent
held-out evaluation of the start checkpoint, never with another training batch.
--race-objective can select best-of-three independent OPEN careers for room256.
"""

import argparse
import atexit
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from contextlib import contextmanager, nullcontext
from contextvars import Context
from dataclasses import dataclass, replace
from functools import partial
import gzip
import hashlib
from inspect import Parameter, signature
from itertools import count
import json
import math
from math import isfinite
import multiprocessing
from multiprocessing.util import Finalize
import os
import re
from pathlib import Path
from random import Random
from statistics import fmean
import struct
import sys
from tempfile import NamedTemporaryFile
from threading import Condition, Lock, Thread
from time import perf_counter
from types import MappingProxyType

sys.dont_write_bytecode = True
UPDATE_BLAS_ENV = 'UMA_PPO_UPDATE_BLAS_THREADS'
WORKER_CONCURRENCY_ENV = 'ROOM256_WORKER_CONCURRENCY'
PERSISTENT_WORKERS_ENV = 'UMA_PERSISTENT_WORKERS'
BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
SPAWN_ENV_LOCK = Lock()


def positive_threads(value):
    try:
        threads = int(value)
        if threads > 0:
            return threads
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected a positive BLAS thread count')


# This must precede the imports that load NumPy. Launchers with earlier NumPy
# imports must set the standard variables alongside UPDATE_BLAS_ENV at launch.
_inherited_threads = os.environ.get(UPDATE_BLAS_ENV)
UPDATE_BLAS_THREADS = positive_threads(_inherited_threads if _inherited_threads is not None else '1')
INHERITED_BLAS_ENV = {name: os.environ.get(name) for name in BLAS_ENV}
NUMPY_PRELOADED = 'numpy' in sys.modules
os.environ.update(dict.fromkeys(BLAS_ENV, str(UPDATE_BLAS_THREADS)))

# train_jc_joint_v2, imported by train, sets its own legacy thread defaults.
# Initialize NumPy first and restore the trainer environment for later imports.
import numpy as np
import train_jc_ppo256 as train
from practice_room.advisor import jc_expanded_pool as pool, jc_ppo256 as core
from practice_room.advisor import jc_bimodal_schedule
from practice_room.advisor.jc_joint_actions import LOCKED_CARD
from practice_room.advisor.jc_popart import (
    PopArtState, build_rl_state, popart_state_sha256, resolve_popart_config, rl_state_digest, validate_rl_state,
)
from train_jc_room_auto import atomic_json_fsync, _fsync_directory

os.environ.update(dict.fromkeys(BLAS_ENV, str(UPDATE_BLAS_THREADS)))

ROOT = Path(__file__).resolve().parent
WORKER_HEAD_TO_HEAD_RELEASE = None
_COLLECTION_ROUND_IDS = count(1)
_ROOM256_ITEM_ROWS = '_room256_item_rows_v1'
_ROOM256_WORKER_PROFILE = {
    'rollout_worker_simulation': 'engine_progression',
    'rollout_worker_features': 'candidate_features',
    'rollout_worker_inference': 'network_inference',
    'rollout_worker_terminal': 'terminal_timing',
}
_ROOM256_ROLLOUT_TIMINGS = (
    *_ROOM256_WORKER_PROFILE, 'rollout_worker_encode', 'rollout_tail_wait', 'rollout_archive',
    'rollout_server_forward', 'rollout_server_pack', 'rollout_server_queue_wait',
)
LEGACY_RACE_OBJECTIVE = 'japan_cup_36_mean_raw_seconds'
BEST_OF_THREE_RACE_OBJECTIVE = 'jc_best_of_three_careers_v1'
RACE_OBJECTIVES = (LEGACY_RACE_OBJECTIVE, BEST_OF_THREE_RACE_OBJECTIVE)
BEST_OF_THREE_CENTER = -3.0
BEST_OF_THREE_TIE_BREAK = 0.001
OPTIMIZER = dict(train.OPTIMIZER, learning_rate=0.00005, epochs=2)
LARGE_ARCHITECTURES = ('deep4096', *train.CONTEXT_ARCHITECTURES)
ROOM256_GPU_OPTION_BATCH_MAX = 8192
OTHER_GPU_OPTION_BATCH_MAX = 384
CONTEXT256_SHAPES = {
    'ctx_down': (2, 4096, 256), 'ctx_side': (2, 32, 256), 'ctx_b1': (2, 256),
    'ctx_self': (2, 256, 256), 'ctx_peer': (2, 256, 256), 'ctx_b2': (2, 256),
    'ctx_up': (2, 256, 4096),
}
VISIBLE256_SHAPES = {
    'obs_item_w': (24, 64), 'obs_global_w': (94, 64),
    'obs_query': (4096, 64), 'obs_up': (64, 4096),
}
DEEP_ARCHITECTURES = ('deep1536', *LARGE_ARCHITECTURES)


def parse_card(text):
    try:
        card_id, level = text.rsplit('@', 1)
        if not card_id or not level.isascii() or not level.isdecimal() or not 1 <= int(level) <= 50:
            raise ValueError()
        return card_id, int(level)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected registered CARD_ID@LEVEL (level 1..50)') from exc


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-output-dir', type=Path,
                        help='write start, batch, and final checkpoints under a separate local directory')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/island-jc-ppo256.json')
    parser.add_argument('--rl-state', type=Path, help='committed rl_state.json bound to --checkpoint')
    parser.add_argument('--init-rl-state', action='store_true', help='explicitly initialize legacy RL state')
    parser.add_argument('--architecture', choices=('ppo256', *DEEP_ARCHITECTURES),
                        help='NPZ auto-detects architecture; deep256_room256_trial migrates from deep4096_visible256')
    parser.add_argument('--update-device', type=parse_update_device, default='numpy',
                        help='numpy (default), torch-cpu, cuda[:N], dml[:N]; explicit torch devices require a deep model')
    parser.add_argument('--weights-only-adam', action='store_true',
                        help='start fresh Adam moments per batch on Room256 float32 Torch for an ablation')
    parser.add_argument('--update-blas-threads', type=positive_threads,
                        help=f'confirm the trainer startup setting {UPDATE_BLAS_ENV} (default: 1)')
    parser.add_argument('--gpu-option-batch', type=int,
                        help='GPU option chunk size: 32..8192 for Room256, 32..384 otherwise; default automatic for Room256, 128 for other 4096 variants')
    parser.add_argument('--overlap-validation', action='store_true',
                        help='overlap final GPU update with CPU holdout of the start checkpoint')
    parser.add_argument('--race-objective', choices=RACE_OBJECTIVES, default=LEGACY_RACE_OBJECTIVE,
                        help='PPO terminal reward objective (default: %(default)s)')
    parser.add_argument('--new-card', type=parse_card)
    parser.add_argument('--batches', type=int, default=1)
    parser.add_argument('--episodes-per-batch', type=int, default=6)
    parser.add_argument('--validation-seeds', type=int, default=2)
    parser.add_argument('--workers', type=int,
                        help='CPU rollout workers; default: all 4096 variants=1, other models=min(4, cpu_count)')
    parser.add_argument('--seed', type=int, default=1128001)
    parser.add_argument('--training-head-to-head', action='store_true',
                        help='race each finished training career against the fixed reference horse')
    args = parser.parse_args(argv)
    args.workers_explicit = args.workers is not None
    if args.workers is None:
        args.workers = min(4, os.cpu_count() or 1)
    if not (1 <= args.batches <= 10000 and 1 <= args.episodes_per_batch <= 10000
            and 0 <= args.validation_seeds <= 1000 and 1 <= args.workers <= 61
            and 0 <= args.seed < 2**32):
        parser.error('batches/episodes: 1..10000; validation: 0..1000; workers: 1..61; seed: uint32')
    if args.new_card and args.episodes_per_batch < 3:
        parser.error('--new-card requires --episodes-per-batch >= 3 (OLD/FORCED/OPEN)')
    if args.race_objective == BEST_OF_THREE_RACE_OBJECTIVE and (
            args.architecture not in (None, *train.ROOM_ARCHITECTURES)
            or args.new_card or args.episodes_per_batch < 3):
        parser.error('Best-of-three requires room256 and at least three OPEN careers without --new-card')
    if args.overlap_validation and (args.update_device.split(':')[0] not in ('cuda', 'dml')
                                    or not args.validation_seeds):
        parser.error('--overlap-validation requires cuda[:N]/dml[:N] and --validation-seeds > 0')
    option_max = (ROOM256_GPU_OPTION_BATCH_MAX if args.architecture in (None, *train.ROOM_ARCHITECTURES)
                  else OTHER_GPU_OPTION_BATCH_MAX)
    if args.gpu_option_batch is not None and (not 32 <= args.gpu_option_batch <= option_max
                                              or args.update_device.split(':')[0] not in ('cuda', 'dml')):
        parser.error(f'--gpu-option-batch requires cuda[:N]/dml[:N] and an integer in 32..{option_max}')
    return args


def parse_update_device(spec):
    if not isinstance(spec, str) or re.fullmatch(r'numpy|torch-cpu|(?:cuda|dml)(?::[0-9]+)?', spec) is None:
        raise argparse.ArgumentTypeError('expected numpy, torch-cpu, cuda[:N], or dml[:N] (N >= 0)')
    return spec


def update_blas_configuration(args):
    explicit = getattr(args, 'update_blas_threads', None)
    train.require(explicit is None or (type(explicit) is int and explicit == UPDATE_BLAS_THREADS),
                  f'--update-blas-threads must match {UPDATE_BLAS_ENV} set before trainer import (default: 1)')
    if NUMPY_PRELOADED and _inherited_threads is not None:
        train.require(all(value == str(UPDATE_BLAS_THREADS) for value in INHERITED_BLAS_ENV.values()),
                      f'NumPy was already imported; set {UPDATE_BLAS_ENV} and {", ".join(BLAS_ENV)} '
                      'to the same value before launching Python')
    return dict(requested_threads=UPDATE_BLAS_THREADS, configured_threads=UPDATE_BLAS_THREADS,
                collection_threads=1, inherited_request=_inherited_threads,
                inherited_environment=INHERITED_BLAS_ENV, numpy_preloaded=NUMPY_PRELOADED)


@contextmanager
def single_thread_spawn_environment():
    # Windows spawn imports the entry point before the pool initializer runs.
    # The marker must also become 1 so the trainer's import cannot undo it.
    # Lock the eager submission window across collections. The overlap thread
    # launches its pool here while the trainer uses already-initialized NumPy
    # and Torch. An embedding process must serialize unrelated child launches.
    with SPAWN_ENV_LOCK:
        prior = {name: os.environ.get(name) for name in (UPDATE_BLAS_ENV, *BLAS_ENV)}
        try:
            os.environ.update(dict.fromkeys(prior, '1'))
            yield
        finally:
            for name, value in prior.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def accepts_timing_keyword(function, name):
    # Only opt in when explicit, including for mocks that forward to older functions.
    try:
        parameter = signature(function).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)


def emit_phase_timing(phase, seconds):
    if (not isinstance(phase, str) or not phase or type(seconds) not in (float, int)
            or not isfinite(seconds) or seconds < 0):
        return False
    event = json.dumps(dict(phase=phase, seconds=seconds), separators=(',', ':'), allow_nan=False)
    print(f'ROOM_TIMING_V1 {event}', flush=True)
    return True


def resolve_update(args, architecture):
    """Preflight before migration/freeze/output creation; explicit devices never fall back."""
    spec = parse_update_device(getattr(args, 'update_device', 'numpy'))
    overlap = getattr(args, 'overlap_validation', False)
    option_batch = getattr(args, 'gpu_option_batch', None)
    option_max = (ROOM256_GPU_OPTION_BATCH_MAX if architecture in train.ROOM_ARCHITECTURES
                  else OTHER_GPU_OPTION_BATCH_MAX)
    train.require(option_batch is None or (type(option_batch) is int and 32 <= option_batch <= option_max
                                           and spec.split(':')[0] in ('cuda', 'dml')),
                  f'--gpu-option-batch requires a GPU device and an integer in 32..{option_max}')
    train.require(not overlap or (spec.split(':')[0] in ('cuda', 'dml') and args.validation_seeds > 0),
                  '--overlap-validation requires a GPU update and nonempty held-out validation')
    if spec == 'numpy':
        return None, None, dict(requested=spec, backend='numpy', device='cpu')
    train.require(architecture in DEEP_ARCHITECTURES,
                  f'--update-device {spec} requires a deep architecture or a deep NPZ')
    try:
        from practice_room.advisor import jc_ppo_torch as backend
        source_sha = train.file_sha(Path(backend.__file__))
        device = backend.resolve_device(spec)
        info = backend.device_info(device)
        train.require(isinstance(info, dict) and bool(info.get('device')) and bool(info.get('dtype')),
                      'device_info must report the actual device and update dtype')
    except Exception as exc:
        raise RuntimeError(f'--update-device {spec} unavailable: {type(exc).__name__}: {exc}') from exc
    return backend, device, dict(info, requested=spec, implementation='torch', source_sha256=source_sha)


def rollout_inference_api():
    from practice_room.advisor import jc_rollout_inference
    return jc_rollout_inference


def resolve_rollout_inference(update_info):
    """Preflight optional batched rollout inference; never silently falls back."""
    api = rollout_inference_api()
    requested_update = update_info.get('requested') if isinstance(update_info, dict) else None
    config = api.resolve_config(update_device=requested_update)
    return config, config.info()


def resolve_worker_concurrency(environ=None):
    env = os.environ if environ is None else environ
    raw = str(env.get(WORKER_CONCURRENCY_ENV, '1')).strip()
    try:
        value = int(raw or '1')
    except ValueError as exc:
        raise ValueError(f'{WORKER_CONCURRENCY_ENV} must be an integer in 1..8') from exc
    if not 1 <= value <= 8:
        raise ValueError(f'{WORKER_CONCURRENCY_ENV} must be an integer in 1..8')
    return value


def persistent_workers_enabled(environ=None):
    env = os.environ if environ is None else environ
    return str(env.get(PERSISTENT_WORKERS_ENV, '0')).strip().lower() in ('1', 'true', 'on')


def collect_timed(jobs, checkpoint, frozen, workers, output, timing, origin, *, rollout_config=None):
    """The thread only orchestrates independent spawned CPU rollout workers."""
    timing['validation_started_seconds'] = perf_counter() - origin
    try:
        if accepts_timing_keyword(collect, '_allow_batched_rollout'):
            options = {'_rollout_config': rollout_config} if rollout_config is not None else {}
            return collect(jobs, checkpoint, frozen, workers, output, _allow_batched_rollout=False, **options)
        return collect(jobs, checkpoint, frozen, workers, output)
    finally:
        timing['validation_finished_seconds'] = perf_counter() - origin


def write_json(path, data):
    """Publish through the existing fsync/rename/readback seal; refuse reuse."""
    train.require(not path.exists(), f'Output file already exists: {path}')
    return train.seal(path, train.wire(data))


def deep_api():
    # Keep the legacy CLI (including --help) independent of the optional deep module.
    from practice_room.advisor import jc_ppo_deep as deep
    train.require(deep.ARCHITECTURE == 'deep1536', 'Unexpected deep architecture contract')
    return deep


def decision_context_contract(architecture, token_dim=None, *, model=None):
    if architecture not in train.CONTEXT_ARCHITECTURES:
        return None
    from practice_room.advisor import jc_decision_features as features
    train.require(features.ARCHITECTURE == train.CONTEXT_ARCHITECTURE and features.SCHEMA == 'jc-decision-observations/v1'
                  and features.FEATURE_DIM == 32, 'Unexpected context observation contract')
    path = Path(features.__file__).resolve()
    contract = dict(schema=features.SCHEMA, feature_dim=features.FEATURE_DIM, dtype='float64',
                    heads=['event', 'shop_mid', 'shop_final'], source=str(path.relative_to(ROOT)),
                    source_sha256=train.file_sha(path))
    if architecture in train.WIDE_CONTEXT_ARCHITECTURES:
        shapes = (deep_api()._shapes(architecture, token_dim) if model is None
                  else {name: weight.shape for name, weight in model.params.items() if name.startswith('ctx_')})
        contract.update(adapter_hidden_size=shapes['ctx_b1'][1], adapter_layers=2,
                        adapter_parameter_count=sum(math.prod(shape) for name, shape in shapes.items()
                                                    if name.startswith('ctx_')),
                        branch_by_head={deep_api().v3.KINDS[phase]: branch for phase, branch in
                                        deep_api()._context_branch_map(None if model is None else model.params).items()})
    return contract


def visible_state_contract(architecture, token_dim=None, visible_dim=None):
    if architecture not in (train.VISIBLE256_ARCHITECTURE, *train.ROOM_ARCHITECTURES):
        return None
    state, room, panels = train.visible_state_modules()
    from practice_room.advisor.jc_feature_expansion import NEW_GLOBAL_DIM
    train.require((state.SCHEMA, state.GLOBAL_DIM, state.ITEM_DIM) == ('jc-visible-state/v1', NEW_GLOBAL_DIM, 24),
                  'Unexpected visible state observation contract')
    paths = [Path(module.__file__).resolve() for module in (state, room, panels)]
    paths.extend(ROOT / name for name in (
        'data.py', 'optional_races.py', 'evolution_facts.py', 'evolution_rules.py', 'skill_prices.py',
        'practice_room/core/__init__.py', 'practice_room/core/runtime.py',
        'practice_room/training/__init__.py', 'practice_room/skills/evolution.py',
        'practice_room/presentation/event_display.py', 'practice_room/presentation/event_display_text.py',
    ))
    return dict(schema=state.SCHEMA, global_dim=state.GLOBAL_DIM, item_dim=state.ITEM_DIM,
                hidden_size=deep_api()._visible_width(architecture, token_dim, visible_dim),
                heads=['turn', 'event', 'facility', 'shop_mid', 'shop_final'],
                sources={path.relative_to(ROOT).as_posix(): train.file_sha(path) for path in paths})


def room_action_contract(architecture, deep):
    if architecture not in train.ROOM_ARCHITECTURES:
        return None
    from practice_room.advisor import jc_room_facility

    policy = train.room_policy_api()
    train.require(deep.ROOM_ACTION_SCHEMA == policy.ROOM_ACTION_SCHEMA == train.ROOM_ACTION_SCHEMA,
                  'Room policy and NPZ codec need the same room action schema')
    paths = [ROOT / 'practice_room/advisor' / f'jc_room_{module}.py'
             for module in ('policy', 'turn', 'skills', 'facility')]
    facility_stage = dict(schema=jc_room_facility.ONE_SHOT_SCHEMA, decisions_per_stage=1,
                          actions=list(jc_room_facility.ONE_SHOT_ACTIONS))
    return dict(schema=train.ROOM_ACTION_SCHEMA, facility_stage=facility_stage,
                episode_decision_budget=train.ROOM_EPISODE_DECISION_BUDGET,
                deck_pool='active_team_space', locked_card=LOCKED_CARD,
                sources={path.relative_to(ROOT).as_posix(): train.file_sha(path) for path in paths})


def checked_model(model, architecture):
    if architecture in DEEP_ARCHITECTURES:
        dimensions = deep_api()._config(architecture, model.token_dim)[:3]
        train.require(getattr(model, 'architecture', None) == architecture
                      and (model.hidden_size, model.depth, model.token_dim) == dimensions,
                      f'{architecture} checkpoint architecture/dimensions do not match {dimensions}')
    else:
        train.require(model.hidden_size == 256, 'ppo256 cannot load a deep checkpoint')
    if architecture in train.WIDE_CONTEXT_ARCHITECTURES:
        expected = deep_api()._shapes(architecture, model.token_dim, model.visible_dim,
                                      model.split_policy, model.residual_rank, model.candidate_dim, model.critic_depth,
                                      has_aux=model.has_aux, has_bimodal_critic=model.has_bimodal_critic,
                                      turn_context=model.turn_context, item_gate=model.item_gate,
                                      critic_card_max=model.critic_card_max, critic_features=model.critic_features)
        train.require({name: weight.shape for name, weight in model.params.items()} == expected,
                      f'Unexpected {architecture} parameter layout')
    return model


def load_checkpoint(path, architecture):
    if architecture in DEEP_ARCHITECTURES or Path(path).suffix.lower() == '.npz':
        train.require(architecture != 'ppo256', 'ppo256 cannot load a deep NPZ checkpoint')
        model = deep_api().load_model(path)
        architecture = architecture or model.architecture
    else:
        train.require(Path(path).suffix.lower() != '.npz', 'ppo256 cannot load a deep NPZ checkpoint')
        model = train.load_model(path)
        architecture = architecture or 'ppo256'
    return checked_model(model, architecture)


def checkpoint_sha(path):
    """Hash NPZ incrementally instead of allocating a full checkpoint bytes object."""
    if Path(path).suffix.lower() != '.npz':
        return train.file_sha(path)
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def parameter_sha(model, architecture):
    # Never feed the deep network through train.model_sha/core.serialize (giant JSON).
    return deep_api().parameter_sha(model) if architecture in DEEP_ARCHITECTURES else train.model_sha(model)


def tensor_l2(after, before=None):
    """Bound diagnostic scratch space, including noncontiguous migration overlaps."""
    import math

    if before is after:
        return 0.0
    arrays = [after] if before is None else [after, before]
    total = 0.0
    with np.nditer(arrays, flags=['external_loop', 'buffered', 'zerosize_ok'],
                   op_flags=[['readonly']] * len(arrays), buffersize=65536) as chunks:
        for values in chunks:
            delta = values if before is None else values[0] - values[1]
            total += float(np.dot(delta, delta))
    return math.sqrt(total)


def model_structure(model, architecture):
    structure = dict(architecture=architecture, hidden_size=model.hidden_size,
                depth=getattr(model, 'depth', None), token_dim=getattr(model, 'token_dim', None),
                parameter_count=sum(value.size for value in model.params.values()),
                parameters={key: dict(shape=list(value.shape), dtype=str(value.dtype), count=value.size)
                            for key, value in model.params.items()})
    if getattr(model, 'split_policy', False):
        codec = deep_api()
        layout = codec.ROOM_FACTORED_POLICY if model.residual_rank is not None else codec.ROOM_SPLIT_POLICY
        structure.update(room_policy_layout=layout, critic_hidden_dim=model.params['value_w'].size,
                         critic_depth=model.critic_depth)
        if model.residual_rank is not None:
            structure['residual_rank'] = model.residual_rank
        if model.candidate_dim is not None:
            structure['candidate_hidden_dim'] = model.candidate_dim
    return structure


def migration_deltas(old, new):
    """Describe every tensor, including newly initialized layers and copied overlaps."""
    changes = {}
    for key in sorted(old.params.keys() | new.params.keys()):
        before, after = old.params.get(key), new.params.get(key)
        row = dict(old_shape=None if before is None else list(before.shape),
                   new_shape=None if after is None else list(after.shape))
        if before is None:
            row.update(change='initialized', initialized_l2=tensor_l2(after))
        elif after is None:
            row['change'] = 'removed'
        elif before.shape == after.shape:
            row.update(change='same_shape', delta_l2=tensor_l2(after, before))
        elif before.ndim == after.ndim:
            overlap = tuple(slice(0, min(a, b)) for a, b in zip(before.shape, after.shape, strict=True))
            row.update(change='resized', overlap_shape=[part.stop for part in overlap],
                       overlap_delta_l2=tensor_l2(after[overlap], before[overlap]),
                       new_tensor_l2=tensor_l2(after))
        else:
            row.update(change='reshaped', new_tensor_l2=tensor_l2(after))
        changes[key] = row
    return changes


def parameter_deltas(old, new, architecture):
    if architecture == 'ppo256':
        return train.parameter_deltas(old, new)
    train.require(old.params.keys() == new.params.keys(), 'Deep parameter keys changed during training')
    train.require(all(old.params[key].shape == new.params[key].shape for key in old.params),
                  'Deep parameter shapes changed during training')
    return dict(by_parameter={key: tensor_l2(new.params[key], value)
                              for key, value in old.params.items()})


def save_checkpoint(path, model, architecture, *, phase_timing=None, phase_progress=None, adam_state=None,
                    expected_parameter_sha256=None):
    train.require(not path.exists(), f'Output file already exists: {path}')
    checked_model(model, architecture)
    if expected_parameter_sha256 is not None:
        train.require(parameter_sha(model, architecture) == expected_parameter_sha256,
                      'Checkpoint model differs from the expected parameter SHA')
    started = perf_counter()
    if architecture in DEEP_ARCHITECTURES:
        save = deep_api().save_model
        checksum = save(model, path) if adam_state is None else save(model, path, adam_state=adam_state)
    else:
        train.require(adam_state is None, 'Adam state requires a Room256 NPZ checkpoint')
        checksum = write_json(path, core.serialize(model))
    sealed = perf_counter()
    verifying = sealed
    if phase_progress is not None:
        phase_progress('checkpoint_serialize', sealed - started)
        verifying = perf_counter()
    hashed = verified = verifying
    if architecture not in LARGE_ARCHITECTURES:
        train.require(checkpoint_sha(path) == checksum, 'Checkpoint bytes failed readback')
        hashed = perf_counter()
        reloaded = load_checkpoint(path, architecture)
        train.require(parameter_sha(reloaded, architecture) == parameter_sha(model, architecture),
                      'Checkpoint failed loader round-trip')
        verified = perf_counter()
    # The deep codec already decoded every weight, checked the original
    # parameter digest, compared Adam arrays, and hashed the sealed archive.
    if phase_timing is not None:
        phase_timing.update(serialize_and_seal_seconds=sealed - started,
                            file_readback_seconds=hashed - verifying,
                            loader_roundtrip_seconds=verified - hashed)
    if phase_progress is not None:
        phase_progress('checkpoint_verify', verified - verifying)
    return checksum


@dataclass(frozen=True)
class AsyncCheckpointConfig:
    enabled: bool
    max_bytes: int


_DEFAULT_CHECKPOINT_SNAPSHOT_BYTES = 8 * 1024**3


def resolve_async_checkpoint_config(environ=None):
    env = os.environ if environ is None else environ
    enabled = env.get('UMA_ASYNC_CHECKPOINT', '0').strip().lower() in ('1', 'true', 'on')
    max_bytes = int(env.get('UMA_ASYNC_CHECKPOINT_MAX_BYTES', _DEFAULT_CHECKPOINT_SNAPSHOT_BYTES)
                    if enabled else _DEFAULT_CHECKPOINT_SNAPSHOT_BYTES)
    if max_bytes < 1:
        raise ValueError('UMA_ASYNC_CHECKPOINT_MAX_BYTES must be positive')
    return AsyncCheckpointConfig(enabled, max_bytes)


@dataclass(frozen=True)
class CheckpointReceipt:
    path: Path
    sha256: str
    snapshot_bytes: int


class AsyncCheckpointWriter:
    """Write one isolated NPZ snapshot, with a barrier before allocating the next."""

    def __init__(self, max_bytes=_DEFAULT_CHECKPOINT_SNAPSHOT_BYTES):
        if max_bytes < 1:
            raise ValueError('Checkpoint snapshot budget must be positive')
        self.max_bytes = max_bytes
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint')
        self._lock = Lock()
        self._future = None
        self._receipt = None
        self._error = None
        self._closed = False

    @staticmethod
    def _freeze_arrays(arrays):
        frozen = {}
        for name, array in arrays.items():
            copy = array.copy(order='K' if array.flags.f_contiguous else 'C')
            copy.flags.writeable = False
            frozen[name] = copy
        return MappingProxyType(frozen)

    @staticmethod
    def _write(path, arrays, architecture, snapshot_bytes, post_publish, options):
        # Empty the work item's container before the Future wakes another submitter.
        model, adam_state = arrays.pop()
        try:
            sha256 = save_checkpoint(path, model, architecture, adam_state=adam_state, **options)
            receipt = CheckpointReceipt(path, sha256, snapshot_bytes)
            if post_publish is not None:
                post_publish(receipt)
            return receipt, None
        except BaseException as error:
            # A failed Future must not retain the snapshot through a writer traceback.
            return None, error.with_traceback(None)

    def submit(self, path, model, architecture, *, adam_state=None, post_publish=None, **options):
        """Return host snapshot bytes. The optional callback commits after NPZ publication."""
        with self._lock:
            self._drain_locked()
            if self._closed:
                raise RuntimeError('Checkpoint writer is closed')
            if architecture not in DEEP_ARCHITECTURES:
                raise ValueError('Async checkpoints require a deep NPZ model')
            snapshot_bytes = sum(array.nbytes for array in model.params.values())
            if adam_state is not None:
                if any(not array.flags.c_contiguous for array in adam_state.values()):
                    raise ValueError('Async checkpoint Adam arrays must be C-contiguous')
                snapshot_bytes += sum(array.nbytes for array in adam_state.values())
            if snapshot_bytes > self.max_bytes:
                raise MemoryError(f'Checkpoint snapshot needs {snapshot_bytes} bytes, budget is {self.max_bytes}')
            snapshot = replace(model, params=self._freeze_arrays(model.params))
            adam_snapshot = None if adam_state is None else self._freeze_arrays(adam_state)
            self._future = self._executor.submit(self._write, Path(path), [(snapshot, adam_snapshot)],
                                                 architecture, snapshot_bytes, post_publish, options)
            del snapshot, adam_snapshot
            return snapshot_bytes

    def _drain_locked(self):
        if self._future is not None:
            self._receipt, self._error = self._future.result()
            self._future = None
        if self._error is not None:
            raise self._error.with_traceback(None)
        return self._receipt

    def drain(self):
        with self._lock:
            return self._drain_locked()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._lock:
            self._closed = True
            try:
                self._drain_locked()
            finally:
                self._executor.shutdown(wait=True)


def publish_large_checkpoint(parent, final_path, expected_sha):
    """Publish the batch by hard link after one independent file read."""
    train.require(not final_path.exists(), f'Output file already exists: {final_path}')
    identity = deep_api().checkpoint_file_identity
    verified_file = identity(parent)
    changed_at = parent.stat().st_ctime_ns
    train.require(checkpoint_sha(parent) == expected_sha, 'Batch changed before final publication')
    train.require(identity(parent) == verified_file and parent.stat().st_ctime_ns == changed_at,
                  'Batch changed during final verification')
    os.link(parent, final_path)
    train.require(identity(parent) == identity(final_path) == verified_file,
                  'Final hardlink differs from verified batch checkpoint')


def snapshot_data(snapshot):
    return dict(revision=snapshot.revision, settings=[
        [card, level, enabled, archived]
        for (card, level), (enabled, archived) in sorted(snapshot.settings.items())])


def restore_snapshot(data):
    return pool.PoolSnapshot(data['revision'], {
        (card, level): (enabled, archived) for card, level, enabled, archived in data['settings']})


def space_rows(space):
    return [
        [list(key), owner, kind, list(features), sorted(hints)]
        for key, (owner, kind, features, hints) in sorted(space.cards.items())]


def space_sha(space):
    return train.digest(train.wire(space_rows(space)))


def spaces(snapshot, new_card):
    current = pool.active_team_space(snapshot)
    train.require(LOCKED_CARD in current.cards, 'Current pool must enable Tucker Lv50')
    old = current
    if new_card is not None:
        train.require(new_card in current.cards and new_card != LOCKED_CARD
                      and current.cards[new_card][0] != current.cards[LOCKED_CARD][0],
                      '--new-card must be enabled, unarchived, eligible and distinct from Tucker')
        settings = dict(snapshot.settings)
        settings[new_card] = (False, False)
        old = pool.active_team_space(pool.PoolSnapshot(snapshot.revision, settings))
    return current, old


def assigned_deck(space, *, seed, required=None):
    """External experimental assignment, never presented as a PPO deck draw."""
    prefix = (LOCKED_CARD,) if required is None else (LOCKED_CARD, required)
    rng = Random(seed)
    while len(prefix) < 6:
        legal = sorted(pair for pair in space.legal(prefix) if space.cards[pair][0] != 'chrono-genesis')
        train.require(bool(legal), 'Assigned deck has no eligible next card')
        choice = rng.choice(legal)
        prefix = (*prefix, choice)
    deck = train.deck_api().final_slots(prefix)
    train.v3.check_deck(deck, space)
    return deck


def fixed_play(job, model, space, checkpoint_sha):
    if getattr(model, 'architecture', None) in train.ROOM_ARCHITECTURES:
        return train._play(job['seed'], model, space, deck_mode='fixed', fixed_deck=job['deck'],
                           policy_seed=job['policy_seed'], checkpoint_sha=checkpoint_sha)
    stats = dict(train.v3.profile(), fork_evaluation=0.0)
    started = perf_counter()
    train.require(type(job['policy_seed']) is int, 'Fixed career requires an integer policy seed')
    deck = tuple(tuple(pair) for pair in job['deck'])
    train.v3.check_deck(deck, space)
    game = train.measured(stats, 'engine_progression', train.v3.new_game, job['seed'], deck)
    opening = dict(seed=job['seed'], deck=deck, rng_sha256=train.rng_sha(game),
                   stats=game.display_stats, aptitudes=dict(game.aptitudes), hp=game.hp)
    ep = train.measured(stats, 'engine_progression', train.runner.resume_episode, game, pool=True)
    rng = Random(job['policy_seed'])
    rollout_mod = sys.modules.get('practice_room.advisor.jc_rollout_inference')
    scope = (rollout_mod.episode_scope(job['seed'])
             if rollout_mod is not None and rollout_mod.active_client() is not None
             else nullcontext())
    with scope:
        trace, counts, _ = train.run_career(ep, model, space, stats, rng)
    terminal, native = train.finish(ep, stats)
    train.record_skill_coverage(terminal, native)
    train.record_cultivation_score(terminal, game)
    train.require(train.runner.require_pool_coach(game) == deck, 'Assigned deck changed')
    return dict(seed=job['seed'], deck=deck, deck_mode='fixed', opening=opening,
                terminal=terminal, terminal_reward=train.reward(terminal), failed=game.failed,
                trace=trace, decision_counts=dict(counts), checkpoint_sha256=checkpoint_sha,
                model_sha256=checkpoint_sha, policy_seed=job['policy_seed'],
                action_selection='sample', policy_mode=train.POLICY_MODE,
                profile=stats, player_seconds=perf_counter() - started, pid=os.getpid())


def worker_init(snapshot, new_card, expected_spaces, checkpoint, checksum, training_release=None,
                sources=None, architecture=None, head_to_head=False, release_binding=None,
                rollout_endpoint=None):
    global WORKER, WORKER_HEAD_TO_HEAD_RELEASE
    # The parent freezes the explicit release; every spawned worker rechecks it.
    from practice_room.japan_cup import jc_training_release
    installed = jc_training_release.install_worker(train, training_release, supplied=release_binding)
    current, old = spaces(restore_snapshot(snapshot), new_card)
    if rollout_endpoint is not None:
        ri = rollout_inference_api()
        client = ri.RolloutInferenceClient.attach(rollout_endpoint)
        train.require(client.checkpoint_sha == checksum, 'Rollout server checkpoint does not match this batch')
        ri.set_worker_client(client)
        # ProcessPoolExecutor children can exit through multiprocessing finalization.
        Finalize(client, client.close, exitpriority=10)
    else:
        ri = sys.modules.get('practice_room.advisor.jc_rollout_inference')
        if ri is not None:
            ri.set_worker_client(None)
    if rollout_endpoint is not None and architecture in train.ROOM_ARCHITECTURES:
        model = deep_api().RoomInputEncoder(architecture)
    else:
        train.require(checkpoint_sha(checkpoint) == checksum, 'Frozen checkpoint bytes changed')
        model = load_checkpoint(checkpoint, architecture)
        train.require(checkpoint_sha(checkpoint) == checksum, 'Frozen checkpoint changed during loading')
    if head_to_head:
        train.require(getattr(model, 'architecture', None) in train.ROOM_ARCHITECTURES and installed is not None,
                      'Head-to-head collection requires a room checkpoint and an explicit native release')
    WORKER = current, old, model, checksum
    WORKER_HEAD_TO_HEAD_RELEASE = installed if head_to_head else None


def _head_to_head(row, release, verification_epoch=None):
    # Include the game only long enough to retrieve the already calculated native input.
    row.pop('game', None)
    timing_result = row.pop('timing', None)
    terminal = row['terminal']
    if terminal['status'] != 'ok':
        return
    train.require(timing_result is not None and timing_result['status'] == 'ok',
                  'Finished head-to-head career lacks its verified timing result')
    export = timing_result['export']
    player_input = export['native_input']
    train.require(train.digest(train.timing._json(player_input)) == export['native_input_sha256']
                  == terminal['native_input_sha256'], 'Head-to-head input differs from the terminal native input')
    for key in ('descriptor_sha256', 'native_sha256', 'candidate_manifest_sha256', 'native_profile', 'data_sha256'):
        train.require(terminal['release'][key] == timing_result['engine'][key] == release[key],
                      f'Head-to-head timing release differs from the worker binding: {key}')
    from practice_room.advisor.jc_auto_reference import measure_head_to_head

    receipt = measure_head_to_head(player_input=player_input,
                                   player_input_sha256=terminal['native_input_sha256'],
                                   descriptor_path=release['descriptor_path'],
                                   descriptor_sha256=release['descriptor_sha256'],
                                   verification_epoch=verification_epoch)
    train.require(receipt.get('status') == 'ok' and receipt.get('player_input_sha256') == terminal['native_input_sha256']
                  and all(receipt.get(key) == release[key] for key in terminal['release'].keys()
                          | {'native_catalog_sha256', 'engine_revision'}),
                  'Head-to-head receipt differs from the verified worker binding or input')
    row['head_to_head'] = receipt


def _room256_visible_states(trace):
    for step in trace:
        for option in step['options']:
            if 'visible_state' in option:
                yield option['visible_state']


def _episode_skill_purchases(row):
    """Count executed receipts as dashboard.episode_purchases does; incomplete traces are unknown."""
    trace, expected = row.get('trace'), row.get('decision_counts')
    if (not isinstance(trace, (list, tuple)) or not 0 < len(trace) <= 10000
            or not isinstance(expected, dict)
            or any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in expected.items())):
        return None
    observed, purchases = Counter(), Counter()
    for step in trace:
        if not isinstance(step, dict) or 'executed' not in step:
            return None
        kind = step.get('kind')
        if (not isinstance(kind, str) or ('final_deck' in step and
                (kind != 'deck' or not isinstance(step['final_deck'], (tuple, list))))):
            return None
        observed[kind] += 1
        receipt = step['executed']
        shop = kind in ('shop_mid', 'shop_final')
        room = receipt.get('room_action') if isinstance(receipt, dict) else None
        if not isinstance(receipt, dict) or 'purchased' not in receipt:
            if shop or room in ('buy_skill', 'evolve_skill'):
                return None
            continue
        names = receipt['purchased']
        if not isinstance(names, (list, tuple)):
            return None
        if not names:
            if room == 'buy_skill' or (room is None and shop and receipt.get('left') is not True):
                return None
            continue
        before, after = receipt.get('points_before'), receipt.get('points_after')
        if (len(names) != 1 or not isinstance(names[0], str) or not names[0].strip()
                or type(before) is not int or type(after) is not int or not 0 <= after < before
                or (room is None and (not shop or receipt.get('left') is not False))
                or (room is not None and (room != 'buy_skill' or not (shop or kind in ('turn', 'facility'))))):
            return None
        purchases[names[0]] += 1
    return dict(purchases) if observed == Counter(expected) else None


def _compact_room256_trace(trace):
    if not trace:
        return
    train.require(_ROOM256_ITEM_ROWS not in trace[-1], 'Room256 item row table already exists')
    table = []
    ids_by_bits = {}
    ids_by_identity = {}
    for state in _room256_visible_states(trace):
        row_ids = []
        for values in state['items']:
            identity = id(values)
            cached = ids_by_identity.get(identity)
            if cached is None:
                # IEEE bytes distinguish signed zero. Keep the original row alive
                # so replacing its matrix cannot free its ID for reuse.
                bits = struct.pack('<24d', *values)
                row_id = ids_by_bits.get(bits)
                if row_id is None:
                    row_id = len(table)
                    ids_by_bits[bits] = row_id
                    table.append(values)
                ids_by_identity[identity] = (values, row_id)
            else:
                _, row_id = cached
            row_ids.append(row_id)
        state['items'] = row_ids
    # Sorting puts this before the receipt fields and keeps trace last at the root.
    trace[-1][_ROOM256_ITEM_ROWS] = table


def _restore_room256_trace(trace):
    if not trace or _ROOM256_ITEM_ROWS not in trace[-1]:
        return
    table = trace[-1].pop(_ROOM256_ITEM_ROWS)
    for state in _room256_visible_states(trace):
        state['items'] = [table[row_id] for row_id in state['items']]


def _generated_room256_item_table(rows):
    # These rows came from this episode's _pack_visible(generated=True).
    try:
        table = np.asarray(rows, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError('visible_state values must fit float64') from exc
    if table.shape == (0,):
        return np.empty((0, 24), dtype=np.float32)
    if table.ndim != 2 or table.shape[1] != 24:
        raise ValueError('invalid generated Room256 item table shape')
    if not np.isfinite(table).all():
        raise ValueError('nonfinite visible_state')
    return table.astype(np.float32)


@dataclass(frozen=True)
class AsyncArchiveConfig:
    enabled: bool = False
    max_workers: int = 2
    max_queue: int = 16
    max_bytes: int = 256 * 1024 * 1024
    compress: bool = False


def resolve_async_archive_config(environ=None):
    env = os.environ if environ is None else environ

    def enabled(name):
        return env.get(name, '').strip().lower() in ('1', 'true', 'on')

    def limit(name, default, minimum, maximum=None):
        try:
            value = int(env.get(name, default))
        except (TypeError, ValueError):
            value = default
        value = max(minimum, value)
        return value if maximum is None else min(maximum, value)

    active = enabled('UMA_ROLLOUT_ASYNC_ARCHIVE')
    return AsyncArchiveConfig(
        enabled=active,
        max_workers=limit('UMA_ROLLOUT_ASYNC_ARCHIVE_WORKERS', 2, 1, 4),
        max_queue=limit('UMA_ROLLOUT_ASYNC_ARCHIVE_QUEUE_MAX', 16, 1, 64),
        max_bytes=limit('UMA_ROLLOUT_ASYNC_ARCHIVE_MAX_BYTES', 256 * 1024 * 1024, 1024 * 1024),
        compress=active and enabled('UMA_ROLLOUT_ASYNC_COMPRESS'),
    )


class AsyncArchiveWriter:
    """Seal immutable payloads with bounded queued and in-flight work."""

    _publish_lock = Lock()

    def __init__(self, max_workers=2, max_queue=16, max_bytes=256 * 1024 * 1024):
        self.max_queue = min(64, max(1, max_queue))
        self.max_bytes = max(1024 * 1024, max_bytes)
        self._condition = Condition()
        self._tasks = deque()
        self._threads = []
        self._indices = set()
        self._results = {}
        self._pending_count = self._pending_bytes = 0
        self._closing = False
        self._error = None
        try:
            for index in range(min(4, max(1, max_workers))):
                thread = Thread(target=self._run, name=f'rollout-archive-{index}')
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self.drain()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.drain()

    def submit(self, index, path, data, *, already_compressed=True, compress_level=1):
        with self._condition:
            if self._error is not None:
                raise self._error
            if self._closing:
                raise RuntimeError('Archive writer is closed')
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError('Archive data must be bytes, bytearray, or memoryview')
            data = data if type(data) is bytes else bytes(data)
            size = len(data)
            self._condition.wait_for(lambda: (
                self._error is not None or self._closing
                or (self._pending_count < self.max_queue
                    and (self._pending_bytes + size <= self.max_bytes or self._pending_count == 0))
            ))
            if self._error is not None:
                raise self._error
            if self._closing:
                raise RuntimeError('Archive writer is closed')
            if index in self._indices:
                raise ValueError(f'Archive index already submitted: {index}')
            path = Path(path)
            self._indices.add(index)
            self._tasks.append((index, path, data, already_compressed, compress_level))
            self._pending_count += 1
            self._pending_bytes += size
            self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._tasks or self._closing)
                if not self._tasks:
                    return
                index, path, data, already_compressed, compress_level = self._tasks.popleft()
            size = len(data)
            try:
                result = self._write(path, data, already_compressed, compress_level)
                with self._condition:
                    self._results[index] = result
            except BaseException as exc:
                with self._condition:
                    if self._error is None:
                        self._error = exc.with_traceback(None)
                    self._condition.notify_all()
            finally:
                del data
                with self._condition:
                    self._pending_count -= 1
                    self._pending_bytes -= size
                    self._condition.notify_all()

    def _write(self, path, data, already_compressed, compress_level):
        started = perf_counter()
        if os.path.lexists(path):
            raise RuntimeError(f'Rollout file already exists: {path}')
        archive = data if already_compressed else gzip.compress(data, compresslevel=compress_level, mtime=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.tmp.', delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(archive)
                stream.flush()
                os.fsync(stream.fileno())
            if temporary.read_bytes() != archive:
                raise RuntimeError(f'Sealed bytes differ: {path}')
            archive_sha = train.digest(archive)
            with self._publish_lock:
                if os.path.lexists(path):
                    raise RuntimeError(f'Rollout file already exists: {path}')
                os.replace(temporary, path)
                temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return archive_sha, len(archive), perf_counter() - started

    def drain(self):
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()
        with self._condition:
            if self._error is not None:
                raise self._error
            return dict(sorted(self._results.items()))


def worker_play(job, *, archive_timing=False, prepare_ppo=False, archive_raw=False,
                rollout_blend_alpha=None, rollout_popart_state=None, verification_epoch=None):
    inputs = [] if prepare_ppo else None
    token = core._room256_input_capture.set(inputs)
    blend_token = core._rollout_blend_alpha.set(rollout_blend_alpha)
    popart_token = core._rollout_popart_state.set(rollout_popart_state)
    try:
        return _worker_play(job, archive_timing=archive_timing, inputs=inputs, archive_raw=archive_raw,
                            verification_epoch=verification_epoch)
    finally:
        core._rollout_popart_state.reset(popart_token)
        core._rollout_blend_alpha.reset(blend_token)
        core._room256_input_capture.reset(token)


def _worker_play(job, *, archive_timing, inputs=None, archive_raw=False, verification_epoch=None):
    current, old, model, checksum = WORKER
    alpha = core._rollout_blend_alpha.get()
    if alpha and core._rollout_client() is None:
        train.require(getattr(model, 'has_bimodal_critic', False), 'blend_alpha > 0 requires bimodal critic heads')
    space = old if job['group'] == 'OLD' else current
    if WORKER_HEAD_TO_HEAD_RELEASE is not None:
        is_open = job['group'] == 'OPEN'
        row = train._play(job['seed'], model, current, deck_mode='open' if is_open else 'fixed',
                          fixed_deck=None if is_open else job['deck'], include_game=True,
                          policy_seed=job['policy_seed'], checkpoint_sha=checksum)
        _head_to_head(row, WORKER_HEAD_TO_HEAD_RELEASE, verification_epoch=verification_epoch)
    elif job['group'] == 'OPEN':
        row = train._play(job['seed'], model, current, deck_mode='open',
                          policy_seed=job['policy_seed'], checkpoint_sha=checksum)
    else:
        row = fixed_play(job, model, space, checksum)
    row['job'] = job
    if alpha is not None:
        row['blend_alpha'] = alpha
    if getattr(model, 'architecture', None) in train.ROOM_ARCHITECTURES:
        if archive_timing:
            encode_started = perf_counter()
        _compact_room256_trace(row['trace'])
        encoded = train.wire(row)
        # Keep this ceiling aligned with the dashboard's episode metadata reader.
        prefix_limit = 2 * 1024 * 1024
        train.require(encoded.find(b',"trace":[', 0, prefix_limit) >= 0 and encoded.endswith(b']}'),
                      f'Room256 trace is outside the dashboard archive layout (seed {job["seed"]}, '
                      f'metadata limit {prefix_limit} bytes)')
        archive = encoded if archive_raw else gzip.compress(encoded, compresslevel=1, mtime=0)
        if inputs is not None:
            trace = row['trace']
            train.require(len(inputs) == len(trace), 'Room256 PPO inputs differ from the executed trace')
            item_table = _generated_room256_item_table(trace[-1][_ROOM256_ITEM_ROWS]) if trace else None
            for step, record in zip(inputs, trace, strict=True):
                train.require(record['sampled'] is True and record['policy_mode'] == train.POLICY_MODE
                              and 'fork_baseline' not in record and step.phase == core.KINDS.index(record['kind'])
                              and step.selected == record['selected']
                              and len(step.prior) == len(record['options'])
                              and step.old_log_probs[step.selected] == record['logp']
                              and step.old_value == record['value'],
                              'Room256 PPO input does not match its sampled action')
                visible = next(_room256_visible_states((record,)), None)
                indices = np.asarray(visible['items'] if visible is not None else (), dtype=np.intp)
                train.require(len(indices) == step.pack[8][0, 0], 'Room256 PPO visible item count changed')
                step.pack = (*step.pack[:7], indices, step.pack[8])
                step.item_table = item_table
            # The archive is sealed separately. Carry only the counts across PPO trace replacement.
            row['skill_purchases'] = _episode_skill_purchases(row)
            row['trace'] = core._Room256Collected(inputs)
            return archive, row, perf_counter() - encode_started if archive_timing else None
        return (archive, perf_counter() - encode_started) if archive_timing else archive
    return row


def worker_play_group(indexed_jobs, *, concurrency=1, expected_round_id=None, expected_checkpoint_sha=None,
                      verification_epoch=None):
    global WORKER
    rollout = sys.modules.get('practice_room.advisor.jc_rollout_inference')
    client = rollout.active_client() if rollout is not None else None
    if expected_checkpoint_sha is not None or expected_round_id is not None:
        current, old, encoder, checksum = WORKER
        train.require(client is not None and isinstance(encoder, deep_api().RoomInputEncoder)
                      and encoder.architecture in train.ROOM_ARCHITECTURES,
                      'Persistent rollout requires a compatible Room input encoder and pipe client')
        round_id = client.round_id if expected_round_id is None else expected_round_id
        checkpoint = checksum if expected_checkpoint_sha is None else expected_checkpoint_sha
        if (client.round_id, client.checkpoint_sha) != (round_id, checkpoint):
            client.rebind(round_id, checkpoint)
        WORKER = current, old, encoder, checkpoint

    def play(item):
        index, job, options = item
        with rollout.use_client(client) if client is not None else nullcontext():
            return index, worker_play(job, verification_epoch=verification_epoch, **options)

    if concurrency <= 1 or len(indexed_jobs) <= 1:
        results = [Context().run(play, item) for item in indexed_jobs]
    else:
        with ThreadPoolExecutor(max_workers=min(concurrency, len(indexed_jobs))) as threads:
            futures = [threads.submit(Context().run, play, item) for item in indexed_jobs]
            results = [future.result() for future in futures]
    return sorted(results, key=lambda item: item[0])


class PersistentRolloutPool:
    """Keep CPU workers attached while swapping the owner's rollout engine."""

    def __init__(self):
        self.server = None
        self.executor = None
        self._signature = None
        self._setup = None
        self._round_id = 0
        self._round_open = False
        self._closed = False
        self.healthy = True
        atexit.register(self.close)

    def configure(self, initargs, *, worker_count, worker_concurrency, mp_context):
        # Checkpoint paths and hashes change each round. Everything the worker
        # loads into its read-only environment must retain the same identity.
        snapshot, new_card, spaces_sha256, _, _, release, sources, architecture, head_to_head, _ = initargs
        key = train.digest(train.wire((architecture, snapshot, new_card, spaces_sha256, release,
                                       sorted(sources.items()), head_to_head,
                                       worker_count, worker_concurrency)))
        if self._signature is not None and key != self._signature:
            raise RuntimeError('Incompatible persistent rollout worker configuration')
        if self._signature is None:
            self._signature = key
            self._setup = (initargs, worker_count, worker_concurrency, mp_context)

    @property
    def next_round_id(self):
        return self._round_id + 1

    def begin_round(self, model, rollout_config, *, checkpoint_sha, round_id):
        try:
            if self._closed or not self.healthy or self._round_open or self._setup is None:
                raise RuntimeError('Persistent rollout pool must be configured, healthy and between rounds')
            train.require(round_id > self._round_id, 'Persistent rollout round_id must increase')
            initargs, workers, concurrency, mp_context = self._setup
            if self.server is None:
                train.require(checkpoint_sha == initargs[4], 'Persistent rollout initializer checkpoint mismatch')
                self.server = rollout_inference_api().BatchedRolloutServer(
                    model, rollout_config, max_workers=workers, checkpoint_sha=checkpoint_sha, mp_context=mp_context,
                    worker_concurrency=concurrency, round_id=round_id)
                self.server.start()
                self.executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp_context,
                                                    initializer=worker_init,
                                                    initargs=(*initargs, self.server.worker_endpoint()))
            else:
                self.server.activate_round(model, rollout_config, checkpoint_sha=checkpoint_sha, round_id=round_id)
            self._round_id = round_id
            self._round_open = True
            return self.server, self.executor, round_id
        except BaseException:
            self.abort()
            raise

    def end_round(self):
        if not self._round_open:
            return
        try:
            self.server.release_engine()
            self._round_open = False
        except BaseException:
            self.abort()
            raise

    def abort(self):
        self.healthy = False
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        try:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if self.server is not None:
                self.server.close()
            self._round_open = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_exc):
        if exc_type is not None:
            self.abort()
        else:
            self.close()


def _grouped_rollout_results(executor, indexed_jobs, *, workers, concurrency, binding, on_complete):
    # Keep enough waves queued to refill a worker, while putting a bound on
    # completed archive payloads waiting behind a slow writer.
    width = min(concurrency, max(1, len(indexed_jobs) // workers))
    groups = iter(indexed_jobs[i:i + width] for i in range(0, len(indexed_jobs), width))
    pending = set()

    def submit_one():
        group = next(groups, None)
        if group is not None:
            future = executor.submit(worker_play_group, group, concurrency=concurrency, **binding)
            if on_complete is not None:
                future.add_done_callback(partial(on_complete, count=len(group)))
            pending.add(future)

    with single_thread_spawn_environment():
        for _ in range(2 * workers):
            submit_one()
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        while done:
            yield from done.pop().result()
            submit_one()


def collect(jobs, checkpoint, frozen, workers, output, *, head_to_head=False, phase_timing=None,
            _keep_room256_indices=False, _reuse_room256_inputs=False,
            _rollout_config=None, _rollout_model=None, _allow_batched_rollout=True,
            _resident_parameter_sha=None, _async_archive=None,
            _worker_concurrency: int | None = None, _persistent_pool=None,
            _training_round_id=None, _checkpoint_parameter_sha256=None, _input_checkpoint_file_sha256=None):
    try:
        concurrency = resolve_worker_concurrency() if _worker_concurrency is None else _worker_concurrency
        if type(concurrency) is not int or not 1 <= concurrency <= 8:
            raise ValueError('Worker concurrency must be an integer in 1..8')
        return _collect(jobs, checkpoint, frozen, workers, output, concurrency=concurrency,
                        persistent_pool=_persistent_pool, head_to_head=head_to_head, phase_timing=phase_timing,
                        keep_room256_indices=_keep_room256_indices, reuse_room256_inputs=_reuse_room256_inputs,
                        rollout_config=_rollout_config, rollout_model=_rollout_model,
                        allow_batched_rollout=_allow_batched_rollout, resident_parameter_sha=_resident_parameter_sha,
                        async_archive=_async_archive, training_round_id=_training_round_id,
                        checkpoint_parameter_sha256=_checkpoint_parameter_sha256,
                        input_checkpoint_file_sha256=_input_checkpoint_file_sha256)
    except BaseException:
        if _persistent_pool is not None:
            _persistent_pool.abort()
        raise


def _collect(jobs, checkpoint, frozen, workers, output, *, concurrency, persistent_pool,
             head_to_head, phase_timing, keep_room256_indices, reuse_room256_inputs,
             rollout_config, rollout_model, allow_batched_rollout, resident_parameter_sha, async_archive,
             training_round_id, checkpoint_parameter_sha256, input_checkpoint_file_sha256):
    from practice_room.japan_cup import jc_training_release
    release = frozen.get('training_release')
    release_binding = jc_training_release.worker_binding(release)
    sources = frozen['sources']
    if release is not None:
        from practice_room.advisor import jc_auto_reference
    if head_to_head:
        train.require(frozen.get('architecture') in train.ROOM_ARCHITECTURES and release is not None
                      and all(job['group'] in ('FIXED', 'OPEN') for job in jobs),
                      'Head-to-head collection is reserved for room FIXED/OPEN holdout jobs and an explicit release')
        source = Path(jc_auto_reference.__file__).resolve()
        name = source.relative_to(ROOT).as_posix()
        # Honor a caller's source pin and otherwise freeze the exact helper loaded for this collection.
        sources = {name: train.file_sha(source), **sources}
    file_sha = checkpoint_sha(checkpoint) if resident_parameter_sha is None else None
    rollout_parameter_sha = resident_parameter_sha or (
        frozen.get('rollout_parameter_sha256') if training_round_id is not None else None)
    checksum = rollout_parameter_sha or file_sha
    started = perf_counter()
    architecture = frozen.get('architecture')
    worker_count = min(workers, len(jobs))
    mp_ctx = multiprocessing.get_context('spawn')

    if rollout_config is None and jobs and allow_batched_rollout:
        update_spec = (frozen.get('update_device') or {}).get('requested')
        rollout_config = rollout_inference_api().resolve_config(update_device=update_spec)
    active_rollout = (rollout_config if allow_batched_rollout and jobs
                      and rollout_config is not None and rollout_config.enabled else None)
    rollout_popart = getattr(rollout_config, 'popart_state', None)
    blend_alpha = (rollout_config.blend_alpha if rollout_config is not None
                   and (rollout_config.record_blend_alpha or rollout_config.blend_alpha) else None)
    if rollout_config is None and 'UMA_PPO_BIMODAL_BLEND_ALPHA' in os.environ:
        blend_alpha = core._blend_alpha(None)

    if rollout_parameter_sha is not None:
        train.require(active_rollout is not None and rollout_model is not None
                      and architecture in train.ROOM_ARCHITECTURES,
                      'Resident rollout requires the Room model and GPU inference')
    rollout_server = None
    persistent_executor = None
    binding = {}
    initargs = (frozen['snapshot'], frozen['new_card'], frozen['spaces_sha256'], checkpoint,
                checksum, release, sources, architecture, head_to_head, release_binding)
    if persistent_pool is not None:
        train.require(active_rollout is not None and architecture in train.ROOM_ARCHITECTURES,
                      'Persistent workers require batched Room rollout')
    if active_rollout is not None or (
            training_round_id is not None
            and checkpoint_parameter_sha256 is None
            and resident_parameter_sha is None):
        if rollout_model is None:
            rollout_model = load_checkpoint(checkpoint, architecture)
        # Unbound collection can use an input encoder without model parameters.
        if checkpoint_parameter_sha256 is None and (
                training_round_id is not None or hasattr(rollout_model, 'params')):
            model_architecture = getattr(rollout_model, 'architecture', None) or architecture or 'ppo256'
            checkpoint_parameter_sha256 = parameter_sha(rollout_model, model_architecture)
    if active_rollout is not None:
        server_model = rollout_model
        if architecture in train.ROOM_ARCHITECTURES:
            train.require(server_model.architecture == architecture, 'Rollout server architecture mismatch')
        if file_sha is not None:
            train.require(checkpoint_sha(checkpoint) == file_sha, 'Frozen checkpoint changed before rollout server start')
        if persistent_pool is None:
            rollout_server = rollout_inference_api().BatchedRolloutServer(
                server_model, active_rollout, max_workers=worker_count,
                checkpoint_sha=checksum, mp_context=mp_ctx, worker_concurrency=concurrency)
        else:
            persistent_pool.configure(initargs, worker_count=worker_count, worker_concurrency=concurrency,
                                      mp_context=mp_ctx)
            rollout_server, persistent_executor, pool_round_id = persistent_pool.begin_round(
                server_model, active_rollout, checkpoint_sha=checksum, round_id=persistent_pool.next_round_id)
            binding = dict(expected_round_id=pool_round_id, expected_checkpoint_sha=checksum)

    release_verify = None
    if release is not None:
        epoch_round = pool_round_id if persistent_pool is not None else next(_COLLECTION_ROUND_IDS)
        verification_epoch = f"{epoch_round}:{release_binding.assets.release_id}:{release['descriptor_sha256']}"
        release_verify = jc_auto_reference._release_verify_telemetry(verification_epoch)

    archive_seconds = 0.0
    archive_bytes = 0
    # An unlabelled NPZ can discover Room256 when the worker loads it.
    completion_order = (architecture in train.ROOM_ARCHITECTURES
                        or (architecture is None and Path(checkpoint).suffix.lower() == '.npz'))
    timed_rollout = completion_order and phase_timing is not None
    encode_times = []
    completion_times = []
    if isinstance(async_archive, AsyncArchiveConfig):
        archive_config = async_archive
    else:
        archive_config = resolve_async_archive_config()
        if async_archive is not None:
            archive_config = replace(archive_config, enabled=bool(async_archive))
    archive_raw = archive_config.enabled and archive_config.compress

    def record_completion(_future, *, count=1):
        completion_times.extend([perf_counter()] * count)

    entries = [None] * len(jobs)
    rows = [None] * len(jobs)
    server_ctx = rollout_server if rollout_server is not None and persistent_pool is None else nullcontext()
    archive_ctx = (AsyncArchiveWriter(archive_config.max_workers, archive_config.max_queue, archive_config.max_bytes)
                   if archive_config.enabled else nullcontext())
    with archive_ctx as archive_writer, server_ctx as active_server:
        pool_initargs = (*initargs, active_server.worker_endpoint()) if active_server is not None else initargs
        executor_ctx = (nullcontext(persistent_executor) if persistent_executor is not None else
                        ProcessPoolExecutor(max_workers=worker_count, mp_context=mp_ctx,
                                            initializer=worker_init, initargs=pool_initargs))
        with executor_ctx as executor:
            worker_options = {'archive_timing': True} if timed_rollout else {}
            if archive_raw:
                worker_options['archive_raw'] = True
            if blend_alpha is not None:
                worker_options['rollout_blend_alpha'] = blend_alpha
            if active_rollout is None and rollout_popart is not None:
                worker_options['rollout_popart_state'] = rollout_popart
            grouped_workers = concurrency > 1 or persistent_executor is not None
            if release_verify is not None:
                (binding if grouped_workers else worker_options)['verification_epoch'] = verification_epoch
            if grouped_workers:
                indexed = [(index, job, dict(worker_options, prepare_ppo=True)
                            if reuse_room256_inputs and index != 0 else worker_options)
                           for index, job in enumerate(jobs)]
                results = _grouped_rollout_results(executor, indexed, workers=worker_count, concurrency=concurrency,
                                                   binding=binding,
                                                   on_complete=record_completion if timed_rollout else None)
            elif completion_order:
                pending = {}
                with single_thread_spawn_environment():
                    for index, job in enumerate(jobs):
                        options = (dict(worker_options, prepare_ppo=True)
                                   if reuse_room256_inputs and index != 0 else worker_options)
                        future = executor.submit(worker_play, job, **options)
                        if timed_rollout:
                            future.add_done_callback(record_completion)
                        pending[future] = index
                # Drop completed futures so their result bytes do not accumulate in the parent.
                results = ((pending.pop(future), future.result()) for future in as_completed(pending))
            else:
                play = partial(worker_play, **worker_options) if worker_options else worker_play
                with single_thread_spawn_environment():
                    results = enumerate(executor.map(play, jobs))
            for completed, (index, payload) in enumerate(results, 1):
                archive_started = perf_counter()
                path = output / f'episode-{index:04d}.json.gz'
                if archive_writer is None:
                    train.require(not path.exists(), f'Rollout file already exists: {path}')
                prepared_row = None
                if type(payload) is tuple:
                    if len(payload) == 3:
                        payload, prepared_row, encode_seconds = payload
                    else:
                        payload, encode_seconds = payload
                    if timed_rollout:
                        encode_times.append(encode_seconds)
                room_archive = type(payload) is bytes
                if room_archive:
                    archive = payload
                    row = (prepared_row if prepared_row is not None else
                           json.loads(archive if archive_raw else gzip.decompress(archive)))
                    job = jobs[index]
                    train.require(train.wire(row['job']) == train.wire(job)
                                  and row['seed'] == row['opening']['seed'] == job['seed']
                                  and row['policy_seed'] == job['policy_seed']
                                  and row['checkpoint_sha256'] == checksum,
                                  'Room256 archive differs from its submitted job or checkpoint')
                    row['job'] = job
                    row['deck'] = tuple(tuple(pair) for pair in row['deck'])
                    row['opening']['deck'] = tuple(tuple(pair) for pair in row['opening']['deck'])
                else:
                    row = payload
                    archive = train.wire(row)
                entry = dict(path=path.name, job=row['job'])
                if blend_alpha is not None:
                    train.require(row.get('blend_alpha') == blend_alpha, 'Frozen rollout blend_alpha changed')
                    entry['blend_alpha'] = blend_alpha
                if archive_writer is None:
                    if not room_archive:
                        archive = gzip.compress(archive, compresslevel=3, mtime=0)
                    entry['sha256'] = train.seal(path, archive)
                    archive_bytes += len(archive)
                else:
                    archive_writer.submit(index, path, archive,
                                          already_compressed=room_archive and not archive_raw,
                                          compress_level=1 if room_archive else 3)
                purchases = (prepared_row.pop('skill_purchases', None) if prepared_row is not None
                             else _episode_skill_purchases(row))
                if purchases is not None:
                    entry['skill_purchases'] = purchases
                if head_to_head and row['terminal']['status'] == 'ok':
                    receipt = row.get('head_to_head')
                    player = receipt.get('player_mean_raw_seconds') if isinstance(receipt, dict) else None
                    rival = receipt.get('rival_mean_raw_seconds') if isinstance(receipt, dict) else None
                    train.require(isinstance(receipt, dict) and receipt.get('status') == 'ok'
                                  and receipt.get('sample_count') == 36
                                  and isinstance(player, (int, float)) and isinstance(rival, (int, float))
                                  and isfinite(player) and isfinite(rival) and player > 0 and rival > 0,
                                  'Finished training career lacks verified same-race means')
                    telemetry = receipt.get('release_verify_telemetry', {})
                    train.require(telemetry.get('release_verify_epoch') == verification_epoch,
                                  'Head-to-head verification epoch differs from the collection round')
                    for field in release_verify:
                        if field != 'release_verify_epoch':
                            release_verify[field] += telemetry[field]
                    entry.update(player_mean_raw_seconds=float(player), rival_mean_raw_seconds=float(rival))
                entries[index] = entry
                del archive, payload
                if archive_writer is None:
                    archive_seconds += perf_counter() - archive_started
                trace = row['trace']
                if prepared_row is None:
                    if room_archive and keep_room256_indices and trace and _ROOM256_ITEM_ROWS in trace[-1]:
                        row['trace'] = core._Room256Trace(trace, trace[-1].pop(_ROOM256_ITEM_ROWS))
                    else:
                        _restore_room256_trace(trace)
                rows[index] = row
                print(f'{output.name}: {completed}/{len(jobs)} {row["job"]["group"]} '
                      f'{row["terminal"]["status"]} {row["player_seconds"]:.1f}s', flush=True)
        if persistent_pool is not None:
            persistent_pool.end_round()
        if archive_writer is not None:
            for index, (sha, size, seconds) in archive_writer.drain().items():
                entries[index].update(sha256=sha, archive_bytes=size, archive_seconds=seconds)
                archive_bytes += size
                archive_seconds += seconds
    rollout_telemetry = None
    if rollout_server is not None:
        rollout_telemetry = rollout_server.telemetry()
        finished = (rollout_telemetry['round_drained'] and rollout_telemetry['engine_released']
                    if persistent_pool is not None else rollout_telemetry['clean_shutdown'])
        train.require(rollout_telemetry['cpu_fallback'] is False and finished,
                      'Batched rollout inference did not complete cleanly on its resolved device')
        train.require(rollout_telemetry['errors'] == 0,
                      'Batched rollout inference rejected one or more requests')
        if active_rollout.audit_episode_id is not None:
            t = rollout_telemetry
            train.require(t['fp64_audit_requests'] > 0 and t['fast_requests'] > 0 and
                          t['fp64_audit_requests'] + t['fast_requests'] == t['total_requests'] and
                          1 <= t['shadow_requests'] <= min(64, t['fast_requests']), 'Incomplete mixed-precision rollout')
            print('Rollout precision audit:', {k: t[k] for k in ('fp64_audit_requests', 'fast_requests', 'fast_dtype',
                  'shadow_requests', 'shadow_warnings', 'precision_degraded',
                  'max_abs_residual_error', 'max_abs_value_error')}, flush=True)
        print(f'{output.name} rollout inference ({rollout_telemetry["device"]} {rollout_telemetry["dtype"]}): '
              f'{rollout_telemetry["total_requests"]} reqs in {rollout_telemetry["total_batches"]} batches '
              f'(mean {rollout_telemetry["mean_batch_decisions"]:.2f}, '
              f'max {rollout_telemetry["max_batch_decisions"]} dec / {rollout_telemetry["max_batch_options"]} opts, '
              f'multi_ep={rollout_telemetry["multi_episode_batches"]}, '
              f'fwd={rollout_telemetry["server_forward_seconds"]:.3f}s)', flush=True)
    if file_sha is not None:
        train.require(checkpoint_sha(checkpoint) == file_sha, 'Checkpoint changed during rollout')
    manifest = dict(directory=output.name, checkpoint_sha256=checksum, episodes=entries,
                    checkpoint_parameter_sha256=resident_parameter_sha or checkpoint_parameter_sha256,
                    checkpoint_file_sha256=input_checkpoint_file_sha256 or file_sha, workers=worker_count,
                    wall_seconds=perf_counter() - started)
    if training_round_id is not None:
        manifest['training_round_id'] = training_round_id
    if head_to_head:
        manifest['head_to_head'] = True
        manifest['head_to_head_source_sha256'] = sources[name]
    if release_verify is not None:
        manifest['release_verify'] = release_verify
    if blend_alpha is not None:
        manifest['blend_alpha'] = blend_alpha
    if rollout_telemetry is not None:
        manifest['collection_device'] = active_rollout.collection_device_label()
        manifest['rollout_inference'] = rollout_telemetry
    manifest.setdefault('rollout_inference', {})['popart_state_sha256'] = popart_state_sha256(rollout_popart)
    manifest['manifest_sha256'] = write_json(output / 'manifest.json', manifest)
    if phase_timing is not None:
        phase_timing.update(rollout_archive_seconds=archive_seconds, rollout_archive_files=len(entries),
                            rollout_archive_bytes=archive_bytes)
        if release_verify is not None:
            phase_timing.update(
                release_verify_full_seconds=release_verify['release_verify_full_seconds'],
                release_verify_cached_seconds=release_verify['release_verify_cached_seconds'],
            )
        if rollout_telemetry is not None:
            phase_timing.update(
                rollout_inference=rollout_telemetry,
                rollout_server_forward_seconds=rollout_telemetry['server_forward_seconds'],
                rollout_server_pack_seconds=rollout_telemetry['server_pack_seconds'],
                rollout_server_queue_wait_seconds=rollout_telemetry['server_queue_wait_seconds'],
            )
    if timed_rollout and len(encode_times) == len(jobs):
        for phase, component in _ROOM256_WORKER_PROFILE.items():
            phase_timing[f'{phase}_seconds'] = math.fsum(row['profile'][component] for row in rows)
        phase_timing['rollout_worker_encode_seconds'] = math.fsum(encode_times)
        if len(completion_times) > 3:
            # Parent notification of the fourth-last result through the last result.
            # This includes worker-to-parent transfer, regardless of archive loop order.
            completion_times.sort()
            phase_timing['rollout_tail_wait_seconds'] = completion_times[-1] - completion_times[-4]
    return rows, manifest


def training_jobs(args, batch, current, old):
    jobs = []
    for index in range(args.episodes_per_batch):
        serial = batch * args.episodes_per_batch + index
        seed = args.seed + serial
        group = ('OLD', 'FORCED', 'OPEN')[index % 3] if args.new_card else 'OPEN'
        job = dict(seed=seed, group=group, policy_seed=train.policy_seed_for(seed))
        if group != 'OPEN':
            job['deck'] = assigned_deck(old if group == 'OLD' else current,
                                        required=args.new_card if group == 'FORCED' else None,
                                        seed=seed)
        jobs.append(job)
    return jobs


def best_of_three_rewards(rows):
    count = len(rows)
    train.require(count >= 3, 'Best-of-three requires at least three independent OPEN careers')
    seeds, policy_seeds, raw_rewards = set(), set(), []
    for row in rows:
        job = row['job']
        seed, policy_seed = job['seed'], job['policy_seed']
        train.require(job['group'] == 'OPEN' and row['deck_mode'] == 'open'
                      and type(seed) is int and row['seed'] == seed and seed not in seeds
                      and type(policy_seed) is int and row['policy_seed'] == policy_seed
                      and policy_seed not in policy_seeds,
                      'Best-of-three requires independent OPEN careers with distinct game and policy seeds')
        seeds.add(seed)
        policy_seeds.add(policy_seed)
        terminal, raw_reward, failed = row['terminal'], row['terminal_reward'], row['failed']
        train.require(type(failed) is bool and failed == (terminal['status'] != 'ok')
                      and type(raw_reward) in (int, float) and isfinite(raw_reward)
                      and raw_reward == train.reward(terminal),
                      'Best-of-three requires a verified raw terminal reward for each career')
        raw_rewards.append(raw_reward)

    pair_count = (count - 1) * (count - 2) // 2
    shaped = [0.0] * count
    gain_sum = 0.0
    previous = min(raw_rewards)
    for rank, index in enumerate(sorted(range(count), key=raw_rewards.__getitem__)):
        reward = raw_rewards[index]
        # Every pair below this rank gains the difference between successive rewards.
        # Pairs containing an equal or higher reward contribute zero.
        gain_sum += (rank * (rank - 1) // 2) * (reward - previous)
        target = (BEST_OF_THREE_CENTER + 3 * (gain_sum / pair_count)
                  + BEST_OF_THREE_TIE_BREAK * (reward - train.FAILURE_REWARD))
        train.require(isfinite(target) and (target == BEST_OF_THREE_CENTER if rows[index]['failed']
                                            else target > BEST_OF_THREE_CENTER),
                      'Best-of-three targets must be finite and failures must score below every success')
        shaped[index] = target
        previous = reward
    return shaped


def ppo_episodes(rows, race_objective=LEGACY_RACE_OBJECTIVE):
    train.require(race_objective in RACE_OBJECTIVES, 'Unknown race objective')
    rewards = (best_of_three_rewards(rows) if race_objective == BEST_OF_THREE_RACE_OBJECTIVE
               else [row['terminal_reward'] for row in rows])
    episodes = []
    for row, reward in zip(rows, rewards, strict=True):
        trace = row['trace']
        collected = type(trace) is core._Room256Collected
        if collected:
            step_count = len(trace.steps)
            deck_count = sum(step.phase == core._DECK_PHASE for step in trace.steps)
        else:
            train.require(all(step['sampled'] is True and step['policy_mode'] == train.POLICY_MODE
                              for step in trace), 'Training requires actual sampled decisions')
            step_count = len(trace)
            deck_count = sum(step['kind'] == 'deck' for step in trace)
        train.require(row['action_selection'] == 'sample' and row['policy_mode'] == train.POLICY_MODE
                      and step_count == sum(row['decision_counts'].values()),
                      'Training requires every actual sampled decision from the frozen policy')
        truncated = core._is_truncated(row)
        open_steps = 5 if row['job']['group'] == 'OPEN' and (step_count or not truncated) else 0
        train.require(deck_count == open_steps,
                      'Assigned decks must never receive PPO deck credit')
        aux_targets = None
        if not row['failed'] and not truncated and isinstance(row.get('terminal'), dict):
            try:
                from practice_room.advisor import jc_aux_heads as _aux_heads
                aux_targets = _aux_heads.extract_aux_targets(row['terminal'])
            except (ValueError, KeyError, TypeError):
                aux_targets = None
        episode = dict(steps=trace, deck_mode=row['deck_mode'], terminal_reward=reward,
                       failed=row['failed'], aux_targets=aux_targets)
        for key in ('blend_alpha', 'bootstrap_value', 'terminal_phi'):
            if key in row:
                episode[key] = row[key]
        if truncated:
            episode['truncated'] = True
        if row.get('technical_truncated') is not None:
            episode['technical_truncated'] = core._is_technical_truncated(row)
        elif truncated and isinstance(row.get('terminal'), dict) and row['terminal'].get('status') == 'truncated':
            episode['technical_truncated'] = True
        if reward != row['terminal_reward']:
            episode['raw_terminal_reward'] = row['terminal_reward']
        episodes.append(episode)
        for grpo_ep in row.get('shop_grpo_episodes') or ():
            branch = dict(grpo_ep, aux_targets=None)
            if collected:
                # This branch used the same rollout backend as its career.
                # Keep its recorded behavior distribution for the live PPO audit.
                branch['grpo_collected_behavior'] = True
            if 'blend_alpha' in episode:
                branch['blend_alpha'] = episode['blend_alpha']
            episodes.append(branch)
    return episodes


def shop_grpo_batch_diagnostics(rows):
    total = kept = dropped = 0
    for row in rows:
        group = row.get('shop_grpo_summary')
        has_episodes = bool(row.get('shop_grpo_episodes'))
        if group is None and not has_episodes:
            continue
        total += 1
        kept += has_episodes
        dropped += group is not None and group.get('dropped') is True
    if not total:
        return {}
    return dict(effective_group_ratio=kept / total, dropped_zero_spread_groups=dropped,
                total_grpo_groups=total)


def summary(rows, new_card):
    groups = {}
    for group in sorted({row['job']['group'] for row in rows}):
        subset = [row for row in rows if row['job']['group'] == group]
        finished = [row for row in subset if not row['failed'] and not core._is_truncated(row)]
        groups[group] = dict(episodes=len(subset),
                            failures=sum(row['failed'] and not core._is_truncated(row) for row in subset),
                            status_counts=dict(Counter(row['terminal']['status'] for row in subset)),
                            decisions=dict(sum((Counter(row['decision_counts']) for row in subset), Counter())),
                            mean_finished_seconds=fmean(row['terminal']['mean_raw_seconds']
                                                        for row in finished) if finished else None,
                            mean_reward=fmean(row['terminal_reward'] for row in subset),
                            native_samples=sum(len(row['terminal']['samples']) for row in subset),
                            new_card_appearances=sum(new_card in row['deck'] for row in subset),
                            free_sampled_new_card_appearances=sum(
                                group == 'OPEN' and row['policy_seed'] is not None
                                and new_card in row['deck'] for row in subset),
                            distinct_decks=len({tuple(row['deck']) for row in subset}),
                            player_seconds=sum(row['player_seconds'] for row in subset))
    return groups


def validation_jobs(args, current, old, *, seed_offset=0):
    jobs = []
    # Disjoint from every requested training opening; identical jobs for both models.
    start = args.seed + args.batches * args.episodes_per_batch + 100000 + seed_offset
    groups = ('OLD', 'FORCED', 'OPEN') if args.new_card else ('OLD', 'OPEN')
    for index in range(args.validation_seeds):
        for group in groups:
            seed = start + index
            job = dict(seed=seed, group=group, policy_seed=train.policy_seed_for(seed))
            if group != 'OPEN':
                job['deck'] = assigned_deck(old if group == 'OLD' else current,
                                            required=args.new_card if group == 'FORCED' else None,
                                            seed=seed)
            jobs.append(job)
    return jobs


def bimodal_calibration_metrics(model, training, evaluation, reference, *, alpha):
    """Calibrate on independent paired careers with observed outcomes."""
    train_count = train_failures = 0
    for episode in training:
        if core._is_truncated(episode) or episode.get('grpo_actor_only'):
            continue
        trace = episode['steps']
        count = len(trace.steps if type(trace) is core._Room256Collected else trace)
        train_count += count
        if episode['failed']:
            train_failures += count
    p_train = train_failures / train_count if train_count else None
    pairs = [(ep, ref) for ep, ref in zip(evaluation, reference, strict=True)
             if not (core._is_truncated(ep) or core._is_truncated(ref))]
    missing = float('nan')
    metrics = dict(train_failure_base_rate=p_train, training_supervised_steps=train_count,
                   paired_careers=len(pairs), excluded_truncated_pairs=len(evaluation) - len(pairs),
                   eval_supervised_steps=0, eval_raw_reward=missing, ref_raw_reward=missing,
                   eval_failure_rate=missing, ref_failure_rate=missing, fail_brier=missing,
                   base_rate_brier=missing, v_mixture_mae=missing, v_old_mae=missing,
                   v_mixture_mean_bias=missing, v_old_mean_bias=missing, calibration_ece=missing)
    if not pairs:
        return metrics
    cohort, control = zip(*pairs)
    metrics.update(eval_raw_reward=fmean(ep['terminal_reward'] for ep in cohort),
                   ref_raw_reward=fmean(ep['terminal_reward'] for ep in control),
                   eval_failure_rate=fmean(ep['failed'] for ep in cohort),
                   ref_failure_rate=fmean(ep['failed'] for ep in control))
    # Undiscounted terminal reward is the regression label on every decision.
    # A shaped/clipped PPO target would measure a different kind of bias.
    steps = core._prepare(model, cohort, 1.0, 1.0, rollout_blend_alpha=alpha)[0]
    labels = [step.real_failure for step in steps if step.bimodal_supervise]
    if not labels:
        return metrics
    config = core._BimodalConfig(0.0, 0.0, alpha, True)
    stats = core._batch(model, steps, clip=0.2, entropy_coef=0.0, value_coef=0.0,
                        bimodal=config)[0]['bimodal_critic']
    for key in ('fail_brier', 'v_mixture_mae', 'v_old_mae', 'v_mixture_mean_bias', 'v_old_mean_bias'):
        metrics[key] = stats[key]
    metrics.update(eval_supervised_steps=len(labels), calibration_ece=stats['fail_calibration_ece'])
    if p_train is not None:
        metrics['base_rate_brier'] = jc_bimodal_schedule.base_rate_brier(labels, p_train)
    return metrics


def compare_validation(before, after):
    pairs = []
    for old, new in zip(before, after, strict=True):
        job = old['job']
        train.require(job == new['job'] and type(job['policy_seed']) is int
                      and all(row['seed'] == row['opening']['seed'] == job['seed']
                              and row['policy_seed'] == job['policy_seed']
                              and row['action_selection'] == 'sample' and row['policy_mode'] == train.POLICY_MODE
                              for row in (old, new)), 'Validation jobs, seeds or policy modes differ')
        if old['job']['group'] != 'OPEN':
            train.require(old['opening'] == new['opening'], 'Fixed validation opening differs')
        old_truncated, new_truncated = core._is_truncated(old), core._is_truncated(new)
        for row, truncated in ((old, old_truncated), (new, new_truncated)):
            if not row['failed'] and not truncated:
                train.require(row['terminal']['gates_sha256'] == train.timing.GATE_SHA
                              and [r['seed'] for r in row['terminal']['samples']] == list(train.timing.SEEDS),
                              'Validation race panel differs')
        both = not (old['failed'] or new['failed'] or old_truncated or new_truncated)
        if both:
            train.require([(r['seed'], r['gate']) for r in old['terminal']['samples']] ==
                          [(r['seed'], r['gate']) for r in new['terminal']['samples']],
                          'Paired race gates differ')
        pairs.append(dict(seed=job['seed'], group=job['group'], policy_seed=job['policy_seed'],
                          action_selection='sample', policy_mode=train.POLICY_MODE,
                          old_failed=old['failed'] and not old_truncated, new_failed=new['failed'] and not new_truncated,
                          same_opening=old['opening'] == new['opening'],
                          old_deck=old['deck'], new_deck=new['deck'],
                          old_seconds=old['terminal']['mean_raw_seconds'],
                          new_seconds=new['terminal']['mean_raw_seconds'],
                          seconds_delta_new_minus_old=(new['terminal']['mean_raw_seconds'] -
                                                      old['terminal']['mean_raw_seconds']) if both else None,
                          reward_delta=new['terminal_reward'] - old['terminal_reward']))
        if old_truncated or new_truncated:
            pairs[-1].update(old_truncated=old_truncated, new_truncated=new_truncated)
    return pairs


def record_training_release(report, frozen, binding):
    """Record only an explicitly selected version, leaving legacy keys unchanged."""
    if binding is not None:
        frozen['training_release'] = binding
        report['training_release'] = binding


def effective_gpu_option_batch(args, architecture, update_info):
    explicit = getattr(args, 'gpu_option_batch', None)
    if explicit is not None or architecture in train.ROOM_ARCHITECTURES:
        return explicit
    if architecture in LARGE_ARCHITECTURES and update_info['requested'].split(':')[0] in ('cuda', 'dml'):
        return 128
    return None


def room_option_width(episodes, limit):
    widths = (len(step.prior) if isinstance(step, core._Step) else len(step['options'])
              for episode in episodes for step in (
                  episode['steps'].steps if type(episode['steps']) is core._Room256Collected
                  else episode['steps']))
    width = max(widths, default=0)
    train.require(limit is None or width <= limit,
                  f'--gpu-option-batch {limit} cannot fit a {width}-option room decision')
    return width


def verify_rollout_rl_binding(manifest, *, training_round_id, popart_sha, parameter_sha, file_sha, incoming):
    inference = manifest.get('rollout_inference')
    train.require(type(manifest.get('training_round_id')) is int
                  and manifest['training_round_id'] == training_round_id, 'Rollout training_round_id mismatch')
    train.require(isinstance(inference, dict) and 'popart_state_sha256' in inference
                  and inference['popart_state_sha256'] == popart_sha, 'Rollout popart_state_sha256 mismatch')
    train.require(manifest.get('checkpoint_parameter_sha256') == parameter_sha
                  and (incoming is None or incoming['source_parameter_sha256'] == parameter_sha),
                  'Rollout checkpoint_parameter_sha256 mismatch')
    train.require('checkpoint_file_sha256' in manifest and manifest['checkpoint_file_sha256'] == file_sha
                  and (incoming is None or incoming['source_checkpoint_file_sha256'] == file_sha),
                  'Rollout checkpoint_file_sha256 mismatch')


class ResidentBatch:
    """One completed PPO update whose parent and child have not been serialized."""

    def __init__(self, output, parent, child, adam, report, frozen, preferred, checkpoint_output=None, *, rl_state=None):
        self.output = output
        self.checkpoint_output = checkpoint_output or output
        self.parent = parent
        self.child = child
        self.adam = adam
        self.report = report
        self.frozen = frozen
        self.preferred = preferred
        self.rl_state = rl_state

    def seal(self, *, _async_checkpoint=None):
        """Write the normal round artifacts at a recovery boundary."""
        output, report, frozen = self.output, self.report, self.frozen
        architecture = report['architecture']
        batch = report['batches'][0]
        child_options, parent_options = {}, {}
        if self.rl_state is not None:
            training_round_id = report['training_round_id']
            child_param_sha = batch['checkpoint_parameter_sha256']
            iteration = self.adam['adam_iteration'].item()
            validate_rl_state(self.rl_state, require_committed=False, expected_round_id=training_round_id,
                              expected_parameter_sha256=child_param_sha, expected_adam_iteration=iteration,
                              expected_objective_version=report['race_objective'])
            train.require(self.rl_state['source_checkpoint_file_sha256'] is None,
                          'Unsealed resident rl_state must have a null source_checkpoint_file_sha256')
            train.require(batch['adam_persistence']['output_iteration'] == iteration,
                          'Resident child Adam binding changed before sealing')
            rollout_binding = frozen['rl_state']
            incoming = rollout_binding['incoming']
            input_file_sha = report['input_checkpoint_file_sha256']
            validate_rl_state(incoming, require_committed=input_file_sha is not None,
                              expected_round_id=training_round_id - 1, expected_file_sha256=input_file_sha,
                              expected_parameter_sha256=report['input_parameter_sha256'],
                              expected_adam_iteration=batch['adam_persistence']['input_iteration'],
                              expected_objective_version=report['race_objective'])
            verify_rollout_rl_binding(batch['rollout'], training_round_id=training_round_id,
                                      popart_sha=rollout_binding['popart_state_sha256'],
                                      parameter_sha=report['input_parameter_sha256'], file_sha=input_file_sha,
                                      incoming=incoming)
            parent_options['expected_parameter_sha256'] = report['input_parameter_sha256']
            child_options['expected_parameter_sha256'] = child_param_sha
        checkpoint_output = self.checkpoint_output
        batch_checkpoint_dir = checkpoint_output / 'batch-0001'
        batch_checkpoint_dir.mkdir(exist_ok=True)
        parent_path = checkpoint_output / 'start-checkpoint.npz'
        child_path = batch_checkpoint_dir / 'checkpoint.npz'
        final = checkpoint_output / 'checkpoint.npz'
        started = perf_counter()
        parent_sha = save_checkpoint(parent_path, self.parent, architecture, **parent_options)
        if _async_checkpoint is None:
            child_sha = save_checkpoint(child_path, self.child, architecture, adam_state=self.adam,
                                        phase_progress=emit_phase_timing, **child_options)
        else:
            checkpoint_timing = batch['phase_timing'].setdefault('checkpoint', {})
            checkpoint_timing['snapshot_bytes'] = _async_checkpoint.submit(
                child_path, self.child, architecture, adam_state=self.adam, phase_timing=checkpoint_timing,
                phase_progress=emit_phase_timing, **child_options)
            delta = parameter_deltas(self.parent, self.child, architecture)
            child_sha = _async_checkpoint.drain().sha256
        publish_large_checkpoint(child_path, final, child_sha)
        _fsync_directory(checkpoint_output)
        if self.rl_state is not None:
            committed = dict(self.rl_state, source_checkpoint_file_sha256=child_sha)
            committed['state_sha256'] = rl_state_digest(committed)
            validate_rl_state(committed, expected_file_sha256=child_sha, expected_parameter_sha256=child_param_sha,
                              expected_round_id=training_round_id, expected_adam_iteration=iteration)
            atomic_json_fsync(output / 'rl_state.json', committed)
            frozen['rollout_rl_state'] = rollout_binding
            for receipt in (frozen, batch, report):
                receipt.update(checkpoint_sha256=child_sha, checkpoint_parameter_sha256=child_param_sha,
                               rl_state=committed, rl_state_sha256=committed['state_sha256'],
                               source_adam_iteration=iteration)
        elapsed = perf_counter() - started
        emit_phase_timing('checkpoint', elapsed)
        batch['phase_timing']['checkpoint_seconds'] = elapsed
        if _async_checkpoint is None:
            delta = parameter_deltas(self.parent, self.child, architecture)
        batch.update(parent_weight_sha256=parent_sha, checkpoint_sha256=child_sha,
                     checkpoint_readback_sha256=child_sha, parameter_delta=delta)
        frozen.update(input_weight_sha256=parent_sha, start_checkpoint_sha256=parent_sha)
        report['args'].update(checkpoint=str(parent_path), output_dir=str(output),
                              checkpoint_output_dir=str(checkpoint_output))
        report.update(status='completed', start_checkpoint=str(parent_path), start_weight_sha256=parent_sha,
                      start_weight_readback_sha256=parent_sha, start_checkpoint_sha256=parent_sha,
                      checkpoint_sha256=child_sha, checkpoint_readback_sha256=child_sha,
                      total_parameter_delta=delta, checkpoint_publication=dict(
                          method='same-volume exclusive hardlink', source=str(child_path), source_sha256=child_sha),
                      wall_seconds=report['wall_seconds'] + elapsed)
        atomic_json_fsync(output / 'freeze.json', frozen)
        atomic_json_fsync(output / 'batch-0001/update.json', batch)
        atomic_json_fsync(output / 'report.json', report)
        return parent_path, parent_sha


def _apply_trainer_opt_profile(args):
    from practice_room.advisor import jc_opt_profiles

    if jc_opt_profiles.PRESET_ENV not in os.environ:
        return None
    env = os.environ.copy()
    profile = jc_opt_profiles.resolve_opt_profile(environ=env)
    update_spec = args.update_device
    rollout_mode = env.get('ROOM256_GPU_ROLLOUT', profile.env['ROOM256_GPU_ROLLOUT']).strip().lower()
    devices = {update_spec} if update_spec.startswith('cuda') else set()
    if rollout_mode.startswith('cuda'):
        devices.add(rollout_mode)
    elif rollout_mode in ('1', 'true', 'on', 'yes'):
        devices.add(env.get('ROOM256_GPU_ROLLOUT_DEVICE', '').strip() or
                    (update_spec if devices else 'cuda:0'))
    hardware = {}
    if devices:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('Optimization preset requested CUDA, but CUDA is unavailable')
        properties = [torch.cuda.get_device_properties(int(spec.partition(':')[2] or 0))
                      for spec in sorted(devices)]
        capabilities = {(props.major, props.minor) for props in properties}
        hardware = dict(device_capability=(7, 5) if (7, 5) in capabilities else min(capabilities),
                        device_total_bytes=min(props.total_memory for props in properties))
    return jc_opt_profiles.apply_opt_profile(environ=env, **hardware)


def run(args, *, resident=None, score_resident_rollout=None, persistent_pool=None, _async_checkpoint=None,
        incoming_rl_state=None, init_rl_state=False, training_round_id=None, parent_checkpoint_sha256=None):
    from practice_room.advisor.jc_opt_profiles import scoped_opt_environment

    profile = _apply_trainer_opt_profile(args)
    options = dict(resident=resident, score_resident_rollout=score_resident_rollout,
                   persistent_pool=persistent_pool)
    if incoming_rl_state is not None:
        options['incoming_rl_state'] = incoming_rl_state
    if init_rl_state:
        options['init_rl_state'] = init_rl_state
    if training_round_id is not None:
        options['training_round_id'] = training_round_id
    if parent_checkpoint_sha256 is not None:
        options['parent_checkpoint_sha256'] = parent_checkpoint_sha256
    with scoped_opt_environment(profile.env) if profile is not None else nullcontext():
        if profile is not None:
            options['opt_profile'] = profile
        config = resolve_async_checkpoint_config()
        if resident is None and _async_checkpoint is None and config.enabled:
            with AsyncCheckpointWriter(config.max_bytes) as writer:
                return _run(args, _async_checkpoint=writer, **options)
        return _run(args, _async_checkpoint=_async_checkpoint, **options)


def _run(args, *, resident, score_resident_rollout, persistent_pool, _async_checkpoint, opt_profile=None,
         incoming_rl_state=None, init_rl_state=False, training_round_id=None, parent_checkpoint_sha256=None):
    preflight_started = perf_counter()
    update_blas = update_blas_configuration(args)
    # Preflight before reading weights or creating a run. Missing both means old v2.
    from practice_room.japan_cup import jc_training_release
    training_release = jc_training_release.prepare()
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output_dir.resolve()
    train.require(not output.exists(), 'Output directory must be new, even if it is empty')
    train.require(output.parent.is_dir(), 'Output parent directory must already exist')
    checkpoint_output = output
    if getattr(args, 'checkpoint_output_dir', None) is not None:
        from train_jc_room_auto import local_path
        checkpoint_output = local_path(args.checkpoint_output_dir)
        train.require(output != checkpoint_output and output not in checkpoint_output.parents and
                      checkpoint_output not in output.parents, 'Use separate checkpoint and training directories')
        train.require(checkpoint_output.parent.is_dir(), 'Checkpoint output parent directory must already exist')
        checkpoint_output.mkdir(exist_ok=True)
        train.require(not any(checkpoint_output.iterdir()), 'Checkpoint output directory must be empty')
        args.checkpoint_output_dir = checkpoint_output
    resident_input = resident is not None and resident[0] is not None
    rl_state_file = getattr(args, 'rl_state', None)
    if rl_state_file is not None:
        train.require(incoming_rl_state is None, 'Supply incoming rl_state through only one input')
        incoming_rl_state = validate_rl_state(json.loads(rl_state_file.read_text(encoding='utf-8')))
    if resident is not None and len(resident) == 4 and resident[3] is not None:
        train.require(incoming_rl_state is None, 'Supply incoming rl_state through only one input')
        incoming_rl_state = resident[3]
    if incoming_rl_state is not None:
        validate_rl_state(incoming_rl_state, require_committed=not resident_input)
    if training_round_id is None:
        training_round_id = 1 if incoming_rl_state is None else incoming_rl_state['round_id'] + 1
    train.require(type(training_round_id) is int and training_round_id > 0, 'Invalid training_round_id')
    input_sha = None if resident_input else checkpoint_sha(checkpoint)
    if parent_checkpoint_sha256 is not None:
        train.require(input_sha == parent_checkpoint_sha256, 'Input checkpoint differs from the committed parent file SHA')
    is_npz = checkpoint.suffix.lower() == '.npz'
    requested_architecture = getattr(args, 'architecture', None)
    train.require(requested_architecture in (None, 'ppo256', *DEEP_ARCHITECTURES), 'Unknown architecture')
    train.require(not (is_npz and requested_architecture == 'ppo256'), 'ppo256 cannot load a deep NPZ checkpoint')
    # Device preflight precedes a potentially large load/migration. NPZ is always
    # deep; the target is inferred from the decoded model below, without migration.
    backend, update_device, update_info = resolve_update(
        args, requested_architecture or ('deep1536' if is_npz else 'ppo256'))
    rollout_config, rollout_info = resolve_rollout_inference(update_info)
    schedule = jc_bimodal_schedule.resolve_bimodal_schedule_config()
    popart_config = resolve_popart_config()
    init_rl_state = init_rl_state or getattr(args, 'init_rl_state', False)
    migrate_rl_state = incoming_rl_state is None and not resident_input and init_rl_state
    if (resident is not None and not resident_input and incoming_rl_state is None
            and (popart_config.enabled or schedule) and not migrate_rl_state):
        raise RuntimeError('Legacy state lacks rl_state. Pass --init-rl-state for explicit migration.')
    resident_schedule = None
    if resident is not None and schedule is not None:
        # Resident rounds carry the schedule snapshot. Calibration advances it in the held-out batch path.
        resident_schedule, schedule = schedule.to_dict(), None
    explicit_alpha = ('UMA_PPO_BIMODAL_BLEND_ALPHA' in
                      (os.environ if opt_profile is None else opt_profile.overrides))
    bind_alpha = schedule is not None or explicit_alpha
    if bind_alpha or rollout_config.record_blend_alpha:
        rollout_config = replace(rollout_config, record_blend_alpha=bind_alpha,
                                 blend_alpha=rollout_config.blend_alpha if schedule is None else schedule.alpha)
        rollout_info = rollout_config.info()
    collection_device_label = rollout_config.collection_device_label()
    deep = deep_api() if is_npz or requested_architecture in DEEP_ARCHITECTURES else None
    deep_source_sha = train.file_sha(Path(deep.__file__)) if deep is not None else None
    if requested_architecture in LARGE_ARCHITECTURES:
        train.require(requested_architecture in getattr(deep, 'DEEP_ARCHITECTURES', ()),
                      f'Installed deep codec does not support {requested_architecture}')
    adam_capable = (backend is not None and update_info['backend'] in ('dml', 'cuda')
                    and update_info['dtype'] == 'float32')
    weights_only_adam = getattr(args, 'weights_only_adam', False)
    adam_state = None
    if resident_input:
        original, adam_state, _ = resident[:3]
    elif is_npz and adam_capable and not weights_only_adam and requested_architecture in (
            None, *train.ROOM_ARCHITECTURES):
        # Restore once from the direct parent; the rollout start copy is weights-only.
        original, adam_state = deep.load_model(checkpoint, with_adam=True)
        original = checked_model(original, original.architecture)
    else:
        original = load_checkpoint(checkpoint, None if is_npz else 'ppo256')
    input_architecture = original.architecture if is_npz else 'ppo256'
    architecture = requested_architecture or input_architecture
    room = architecture in train.ROOM_ARCHITECTURES
    original_parameter_sha = resident[2] if resident_input else parameter_sha(original, input_architecture)
    input_iteration = None if adam_state is None else adam_state['adam_iteration'].item()
    race_objective = getattr(args, 'race_objective', LEGACY_RACE_OBJECTIVE)
    train.require(race_objective in RACE_OBJECTIVES, 'Unknown race objective')
    if incoming_rl_state is None and (resident is not None or migrate_rl_state):
        incoming_rl_state = build_rl_state(
            round_id=training_round_id - 1, objective_version=race_objective,
            popart_state=PopArtState() if migrate_rl_state else None,
            bimodal_schedule=resident_schedule, aux_weight_schedule=None, source_parameter_sha256=original_parameter_sha,
            source_checkpoint_file_sha256=input_sha, source_adam_iteration=input_iteration)
    if incoming_rl_state is not None:
        train.require(input_iteration is not None, 'Incoming rl_state requires the checkpoint Adam iteration')
        validate_rl_state(incoming_rl_state, require_committed=not resident_input,
                          expected_round_id=training_round_id - 1, expected_parameter_sha256=original_parameter_sha,
                          expected_file_sha256=input_sha, expected_adam_iteration=input_iteration,
                          expected_objective_version=race_objective)
        train.require(incoming_rl_state['source_checkpoint_file_sha256'] == input_sha,
                      'Incoming rl_state source_checkpoint_file_sha256 differs from the rollout input')
        if resident is None and schedule is not None and incoming_rl_state['bimodal_schedule'] is not None:
            schedule = jc_bimodal_schedule.BimodalAlphaSchedule.from_dict(incoming_rl_state['bimodal_schedule'])
            rollout_config = replace(rollout_config, blend_alpha=schedule.alpha)
    update_popart_state = None
    if popart_config.enabled:
        stored_popart = incoming_rl_state['popart_state'] if incoming_rl_state is not None else None
        update_popart_state = (PopArtState.from_dict(stored_popart) if stored_popart is not None else
                               PopArtState(beta=popart_config.beta, min_sigma=popart_config.min_sigma,
                                           max_sigma=popart_config.max_sigma))
        rollout_config = replace(rollout_config, popart_state=update_popart_state)
        rollout_info = rollout_config.info()
    schedule_update = {}
    if schedule is not None:
        train.require(room and resident is None and args.validation_seeds > 0,
                      'Bimodal alpha scheduling requires Room batch training with held-out validation seeds')
        train.require(not explicit_alpha or core._blend_alpha(None) == 0.0,
                      'Bimodal alpha scheduling and a nonzero fixed blend_alpha are mutually exclusive')
        train.require(not popart_config.enabled,
                      'Bimodal alpha scheduling requires PopArt off')
        # Warmup trains the auxiliary heads while the scalar value path stays at alpha=0.
        explicit = os.environ if opt_profile is None else opt_profile.overrides
        for key, default in (('fail_head_coef', 0.25), ('cond_value_coef', 0.5)):
            env_key = 'UMA_PPO_' + key.upper()
            value = float(os.environ.get(env_key, '0'))
            schedule_update[key] = value if value or env_key in explicit else default
    persist_adam = room and adam_capable and not weights_only_adam
    best_of_three = race_objective == BEST_OF_THREE_RACE_OBJECTIVE
    train.require(not best_of_three or (room and not args.new_card and args.episodes_per_batch >= 3),
                  'Best-of-three requires room256 and at least three OPEN careers without --new-card')
    room_actions = room_action_contract(architecture, deep)
    workers = (1 if architecture in LARGE_ARCHITECTURES and not getattr(args, 'workers_explicit', True)
               else args.workers)
    if resident is not None:
        train.require(callable(score_resident_rollout) and room and persist_adam
                      and adam_state is not None and rollout_config.enabled
                      and input_architecture == architecture and args.batches == 1
                      and args.validation_seeds == 0 and not args.overlap_validation
                      and not args.new_card and args.training_head_to_head,
                      'Resident training needs GPU rollout, persisted Adam and one same-race Room batch')
    if resident is not None and architecture == 'deep8192_room8192_trial' and args.episodes_per_batch > 1:
        rollout_config = replace(rollout_config, audit_episode_id=args.seed & 0xffffffff)
        rollout_info = rollout_config.info()
    migration = dict(applied=False)
    if architecture != input_architecture:
        train.require((architecture == 'deep1536' and input_architecture == 'ppo256')
                      or (architecture == 'deep4096' and input_architecture in ('ppo256', 'deep1536'))
                      or (architecture in (train.CONTEXT_ARCHITECTURE, train.CONTEXT256_ARCHITECTURE)
                          and input_architecture == 'deep4096')
                      or (architecture == train.VISIBLE256_ARCHITECTURE
                          and input_architecture == train.CONTEXT256_ARCHITECTURE)
                      or (room and input_architecture == train.VISIBLE256_ARCHITECTURE),
                      f'Unsupported migration: {input_architecture} -> {architecture}')
        # Keep the old migrate call signature for legacy deep1536 integrations.
        migration_options = {'architecture': architecture} if architecture in LARGE_ARCHITECTURES else {}
        initial = checked_model(deep.migrate(original, seed=args.seed, **migration_options), architecture)
        train.require(parameter_sha(original, input_architecture) == original_parameter_sha,
                      'Migration changed the original checkpoint parameters')
        changes = migration_deltas(original, initial)
        if room:
            train.require(initial.params.keys() == original.params.keys()
                          and all(row['change'] == 'same_shape' and row['delta_l2'] == 0
                                  for row in changes.values()),
                          'Room migration must preserve every parent tensor')
        elif architecture in train.CONTEXT_ARCHITECTURES:
            if architecture == train.VISIBLE256_ARCHITECTURE:
                expected = VISIBLE256_SHAPES
                zeros = ('obs_up',)
            elif architecture == train.CONTEXT256_ARCHITECTURE:
                expected = CONTEXT256_SHAPES
                zeros = ('ctx_up', 'ctx_b1', 'ctx_b2')
            else:
                expected = {'ctx_down': (4096, 32), 'ctx_side': (32, 32), 'ctx_peer': (32, 32),
                            'ctx_up': (2, 32, 4096)}
                zeros = ('ctx_up',)
            train.require(initial.params.keys() == original.params.keys() | expected.keys()
                          and all(changes[k]['change'] == 'same_shape' and changes[k]['delta_l2'] == 0
                                  for k in original.params)
                          and all(changes[k]['change'] == 'initialized' and changes[k]['new_shape'] == list(shape)
                                  for k, shape in expected.items())
                          and all(not initial.params[k].any() for k in zeros),
                          'Context migration must preserve the parent and start with zero adapter output')
        migration = dict(applied=True, seed=args.seed, input_weight_sha256=input_sha,
                         input_architecture=input_architecture, target_architecture=architecture,
                         input_parameter_sha256=original_parameter_sha,
                         start_parameter_sha256=parameter_sha(initial, architecture),
                         original_structure=model_structure(original, input_architecture),
                         parameter_changes=changes)
    else:
        initial = checked_model(original, architecture)
    del original
    profile_bimodal = opt_profile is not None and any(
        float(opt_profile.env[key]) > 0 for key in ('UMA_PPO_FAIL_HEAD_COEF', 'UMA_PPO_COND_VALUE_COEF'))
    if (room and resident is None and not initial.has_bimodal_critic
            and (schedule is not None or rollout_config.blend_alpha or profile_bimodal)):
        if adam_state is None:
            initial = deep.add_bimodal_critic_heads(initial)
        else:
            initial, adam_state = deep.add_bimodal_critic_heads(initial, adam_state)
        migration['bimodal_heads_added'] = True
    if rollout_config.blend_alpha:
        train.require(getattr(initial, 'has_bimodal_critic', False), 'blend_alpha > 0 requires bimodal critic heads')
    token_dim = getattr(initial, 'token_dim', None) if architecture in DEEP_ARCHITECTURES else None
    context = decision_context_contract(architecture, token_dim, model=initial)
    visible = visible_state_contract(architecture, token_dim, getattr(initial, 'visible_dim', None))
    gpu_option_batch = effective_gpu_option_batch(args, architecture, update_info)
    update_options = dict(OPTIMIZER)
    if gpu_option_batch is not None:
        update_options['option_batch'] = gpu_option_batch
    timed_backend = (getattr(backend, '__name__', None) == 'practice_room.advisor.jc_ppo_torch'
                     and accepts_timing_keyword(backend.update, 'phase_timing'))
    progressive_backend = backend is not None and accepts_timing_keyword(backend.update, 'phase_progress')
    timed_collection = accepts_timing_keyword(collect, 'phase_timing')
    if not resident_input:
        train.require(checkpoint_sha(checkpoint) == input_sha, 'Input checkpoint changed during loading')
    structure = model_structure(initial, architecture)
    if backend is None:
        update_info['dtype'] = sorted({row['dtype'] for row in structure['parameters'].values()})
    preferences = pool.PoolPreferences()
    snapshot = preferences.read()  # Read only; no historic revision/card-count checks.
    current, old = spaces(snapshot, args.new_card)
    started = perf_counter()
    run_timing = dict(preflight_seconds=started - preflight_started, batch_receipt_write_seconds=0.0)
    report = dict(schema='jc-ppo256-finetune/v2', status='running', policy_mode=train.POLICY_MODE,
                  action_selection='sample',
                  args={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                  race_objective=race_objective, training_round_id=training_round_id,
                  input_checkpoint_file_sha256=input_sha,
                  start_checkpoint=str(checkpoint), start_weight_sha256=input_sha,
                  input_parameter_sha256=original_parameter_sha,
                  start_parameter_sha256=(original_parameter_sha if resident is not None
                                          else parameter_sha(initial, architecture)), batches=[],
                  architecture=architecture, model_structure=structure,
                  input_architecture=input_architecture, gpu_option_batch=gpu_option_batch,
                  collection_workers=workers,
                  update_device=update_info, collection_device=collection_device_label,
                  update_blas=update_blas, phase_timing=run_timing,
                  validation_overlap=dict(enabled=getattr(args, 'overlap_validation', False),
                                          timing_origin='seconds since run start'),
                  migration=migration,
                  optimizer=update_options,
                  optimizer_state=('persistent Adam moments and clocks' if persist_adam
                                   else 'fresh Adam moments per batch; weights-only continuation'),
                  scope='offline source simulator; smoke is not evidence of real benefit',
                  race_seeds=list(train.timing.SEEDS), gate_sha256=train.timing.GATE_SHA,
                  validation=None)
    report['args']['race_objective'] = race_objective
    if migrate_rl_state:
        report['rl_state_migration'] = dict(reason='explicit legacy initialization', parent_rl_state=incoming_rl_state)
    if opt_profile is not None:
        report['opt_profile'] = opt_profile.to_dict()
    if persist_adam:
        report['adam_persistence'] = dict(status='initialized' if adam_state is None else 'resumed',
                                          input_iteration=0 if adam_state is None else adam_state['adam_iteration'].item())
    frozen = dict(policy_mode=train.POLICY_MODE, action_selection='sample', race_objective=race_objective,
                  policy_seed_rule='seed * 1009 + 256001', snapshot=snapshot_data(snapshot), public=snapshot.public(), new_card=args.new_card,
                  spaces_sha256=[space_sha(current), space_sha(old)],
                  active_card_features=space_rows(current),
                  active_profiles=sorted(current.cards), old_active_profiles=sorted(old.cards),
                  preferences_path=str(preferences.path),
                  preferences_sha256=train.file_sha(preferences.path) if preferences.path.exists() else None,
                  # Capture the actual launch sources; no historic freeze guard is invoked.
                  sources={str(path.relative_to(ROOT)): train.file_sha(path) for path in [
                      Path(__file__), Path(train.__file__), Path(core.__file__), Path(pool.__file__),
                      Path(train.v3.__file__), Path(train.timing.__file__), Path(train.runner.__file__),
                      Path(train.deck_api().__file__), Path(core.v3.__file__),
                      *(Path(module.__file__) for module in train.v3.interfaces()),
                      *(ROOT / 'practice_room/advisor' / f'{name}.py' for name in (
                          'jc_joint_actions', 'jc_deck_policy', 'jc_coach', 'features', 'event_features',
                          'event_policy', 'facility_planner', 'planning_runner', 'event_runner')),
                      ROOT / 'practice_room/skills/catalog.py', ROOT / 'practice_room/japan_cup/skills.py',
                      ROOT / 'practice_room/japan_cup/jc_training_release.py',
                      ROOT / 'practice_room/japan_cup/jc_candidate_bridge.py',
                      ROOT / 'practice_room/japan_cup/jc_release_assets.py',
                      ROOT / 'evaluate_event_advisor.py', ROOT / 'engine.py',
                      ROOT / 'practice_room/scoring/__init__.py',
                      ROOT / 'practice_room/content/user_island_expanded_cards.json']})
    # Snapshot-local dependencies also bind the dataset/panel freeze; never read a live checkout.
    for directory in ('shared-project', 'content', 'content-card-effects', 'content-island-rules', 'content-unified', 'models'):
        frozen['sources'].update({path.relative_to(ROOT).as_posix(): train.file_sha(path)
                                  for path in (ROOT / directory).rglob('*') if path.is_file()
                                  and path.suffix in ('.py', '.json', '.txt') and '__pycache__' not in path.parts})
    if context is not None:
        frozen['sources'][context['source']] = context['source_sha256']
        report['decision_context'] = frozen['decision_context'] = context
    if visible is not None:
        frozen['sources'].update(visible['sources'])
        report['visible_state'] = frozen['visible_state'] = visible
    if room_actions is not None:
        frozen['sources'].update(room_actions['sources'])
        report['room_actions'] = frozen['room_actions'] = room_actions
        report['room_action_schema'] = frozen['room_action_schema'] = room_actions['schema']
    # Every child independently verifies the exact same optional binding.
    record_training_release(report, frozen, training_release)
    report['pool_snapshot'] = frozen
    if deep is not None:
        frozen['sources'][str(Path(deep.__file__).resolve().relative_to(ROOT))] = deep_source_sha
    if backend is not None:
        frozen['sources'][str(Path(backend.__file__).resolve().relative_to(ROOT))] = update_info['source_sha256']
    if rollout_config.enabled:
        frozen['sources'][str(Path(rollout_inference_api().__file__).resolve().relative_to(ROOT))] = rollout_info['source_sha256']
        report['rollout_inference'] = frozen['rollout_inference'] = rollout_info
    if schedule is not None:
        source = Path(jc_bimodal_schedule.__file__).resolve()
        frozen['sources'][source.relative_to(ROOT).as_posix()] = train.file_sha(source)
        frozen['bimodal_alpha_schedule'] = dict(state=schedule.to_dict(), auxiliary_coefficients=schedule_update)
        report['bimodal_alpha_schedule'] = schedule.to_dict()
    frozen.update(architecture=architecture, model_structure=report['model_structure'],
                  input_architecture=input_architecture, gpu_option_batch=gpu_option_batch,
                  collection_workers=report['collection_workers'],
                  input_weight_sha256=input_sha, input_parameter_sha256=original_parameter_sha,
                  start_parameter_sha256=report['start_parameter_sha256'], migration=migration,
                  update_device=update_info, collection_device=collection_device_label)
    if incoming_rl_state is not None or popart_config.enabled:
        frozen['rl_state'] = dict(incoming=incoming_rl_state,
                                  popart_state_sha256=popart_state_sha256(rollout_config.popart_state))
    # Recheck after preflight/migration before creating any run artifacts.
    train.require(not output.exists(), 'Output directory must be new, even if it is empty')
    train.require(output.parent.is_dir(), 'Output parent directory must already exist')
    output.mkdir(exist_ok=False)
    extension = '.npz' if deep is not None else '.json'
    start_path = checkpoint_output / f'start-checkpoint{extension}'
    print(f'BLAS threads configured: trainer={update_blas["configured_threads"]} '
          f'spawn={update_blas["collection_threads"]} '
          f'NumPy preloaded={update_blas["numpy_preloaded"]}', flush=True)
    if rollout_config.enabled:
        print(f'Batched rollout inference: mode={rollout_info["mode"]} '
              f'device={rollout_info["device"]} ({rollout_info["name"]}) '
              f'dtype={rollout_info["dtype"]} max_batch={rollout_info["max_batch_decisions"]} '
              f'max_options={rollout_info["max_batch_options"]} '
              f'wait_ms={rollout_info["batch_wait_ms"]}', flush=True)
    run_timing.update(start_checkpoint_seconds=0.0, start_checkpoint={})
    run_timing['freeze_write_seconds'] = 0.0
    if resident is None:
        report['start_checkpoint_sha256'] = train.v3.measured(
            run_timing, 'start_checkpoint_seconds', save_checkpoint, start_path, initial, architecture,
            phase_timing=run_timing['start_checkpoint'])
        emit_phase_timing('initial_checkpoint', run_timing['start_checkpoint_seconds'])
        frozen['start_checkpoint_sha256'] = report['start_checkpoint_sha256']
        train.v3.measured(run_timing, 'freeze_write_seconds', write_json, output / 'freeze.json', frozen)
    else:
        report['rollout_parameter_sha256'] = frozen['rollout_parameter_sha256'] = original_parameter_sha
    emit_phase_timing('preflight', perf_counter() - preflight_started)
    emit_phase_timing('freeze_write', run_timing['freeze_write_seconds'])
    if resident is None:
        print(f'start checkpoint: {run_timing["start_checkpoint_seconds"]:.1f}s including verification', flush=True)
    parent = checkpoint if resident is not None else start_path
    resident_result = None
    score_executor = None
    validation_executor = validation_future = None
    owns_pool = persistent_pool is None and room and rollout_config.enabled and persistent_workers_enabled()
    if owns_pool:
        persistent_pool = PersistentRolloutPool()
    try:
        for batch in range(args.batches):
            folder = output / f'batch-{batch + 1:04d}'
            folder.mkdir()
            load_started = perf_counter()
            model = initial if (resident is not None or
                                (architecture in LARGE_ARCHITECTURES and batch == 0)) else load_checkpoint(parent, architecture)
            batch_timing = dict(parent_checkpoint_load_seconds=perf_counter() - load_started)
            jobs = training_jobs(args, batch, current, old)
            round_id = training_round_id + batch
            round_rollout = (replace(rollout_config, popart_state=update_popart_state)
                             if batch and popart_config.enabled else rollout_config)
            round_update = dict(schedule_update)
            if bind_alpha:
                alpha = rollout_config.blend_alpha if schedule is None else schedule.alpha_for_round(round_id)
                round_rollout = replace(round_rollout, blend_alpha=alpha)
                round_update['bimodal_blend_alpha'] = alpha
            collect_options = {'phase_timing': batch_timing} if timed_collection else {}
            parent_parameter_sha = (report['batches'][-1]['checkpoint_parameter_sha256']
                                    if batch else original_parameter_sha)
            parent_file_sha = report['batches'][-1]['checkpoint_sha256'] if batch else input_sha
            collect_options.update(_training_round_id=round_id, _checkpoint_parameter_sha256=parent_parameter_sha)
            if not batch and resident is None:
                # The standalone start copy preserves the legacy rollout identity.
                collect_options['_input_checkpoint_file_sha256'] = input_sha
            if accepts_timing_keyword(collect, '_rollout_config'):
                collect_options['_rollout_config'] = round_rollout
                collect_options['_rollout_model'] = model
            if persistent_pool is not None:
                collect_options['_persistent_pool'] = persistent_pool
            if resident_input:
                collect_options['_resident_parameter_sha'] = original_parameter_sha
            if room:
                collect_options['_keep_room256_indices'] = True
                if adam_capable:
                    collect_options['_reuse_room256_inputs'] = True
            if args.training_head_to_head:
                train.require(all(job['group'] in ('FIXED', 'OPEN') for job in jobs)
                              and frozen.get('architecture') in train.ROOM_ARCHITECTURES,
                              'Training head-to-head requires room OPEN or FIXED careers')
                collect_options['head_to_head'] = True
            collection_started = perf_counter()
            rows, manifest = collect(jobs, parent, frozen, workers, folder, **collect_options)
            if incoming_rl_state is not None or popart_config.enabled:
                verify_rollout_rl_binding(manifest, training_round_id=round_id,
                                          popart_sha=popart_state_sha256(update_popart_state),
                                          parameter_sha=parent_parameter_sha, file_sha=parent_file_sha,
                                          incoming=incoming_rl_state if not batch else None)
            collection_finished = perf_counter()
            batch_timing.update(collection_seconds=collection_finished - collection_started,
                                collection_episodes=len(rows))
            # Collection wall time includes the host time spent archiving returned episodes.
            emit_phase_timing('rollout', batch_timing['collection_seconds'])
            for phase in _ROOM256_ROLLOUT_TIMINGS:
                if (seconds := batch_timing.get(f'{phase}_seconds')) is not None:
                    emit_phase_timing(phase, seconds)
            prepare_started = perf_counter()
            if best_of_three:
                train.require(len(rows) == args.episodes_per_batch,
                              'Best-of-three requires every collected career in the batch')
                episodes = ppo_episodes(rows, race_objective)
            else:
                episodes = ppo_episodes(rows)
            if room:
                if resident is not None and architecture == 'deep8192_room8192_trial':
                    careers = [ep for ep in episodes if not ep['failed'] and not core._is_truncated(ep)
                               and not ep.get('grpo_actor_only')]
                    supervised = sum(ep.get('aux_targets') is not None for ep in careers)
                    train.require(supervised == len(careers), 'Missing auxiliary targets in a completed Room8192 episode')
                    batch_timing['aux_supervised_episodes'] = supervised
                    print(f'Auxiliary targets: {supervised}/{len(careers)} finished episodes', flush=True)
                max_options = room_option_width(episodes, gpu_option_batch)
            batch_timing['prepare_seconds'] = perf_counter() - prepare_started
            emit_phase_timing('trajectory_prepare', batch_timing['prepare_seconds'])
            if resident is not None:
                score_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='resident-race-score')
                score = score_executor.submit(score_resident_rollout,
                                              dict(report=dict(path=str(output / 'report.json'))),
                                              dict(batches=[dict(rollout=manifest)]))
            if report['validation_overlap']['enabled'] and batch == args.batches - 1:
                jobs = validation_jobs(args, current, old)
                validation_folder = output / 'validation-old'
                validation_folder.mkdir()
                overlap = report['validation_overlap']
                overlap.update(batch=batch + 1, validation_device='cpu',
                               validation_checkpoint=str(start_path),
                               validation_checkpoint_sha256=report['start_checkpoint_sha256'],
                               validation_parameter_sha256=report['start_parameter_sha256'],
                               update_checkpoint=str(parent), update_checkpoint_sha256=checkpoint_sha(parent),
                               update_parameter_sha256=parameter_sha(model, architecture),
                               validation_jobs_sha256=train.digest(train.wire(jobs)))
                validation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cpu-start-holdout')
                validation_future = validation_executor.submit(collect_timed, jobs, start_path, frozen,
                                                                workers, validation_folder, overlap, started,
                                                                rollout_config=rollout_config if popart_config.enabled else None)
            backend_reported_total = False

            def update_progress(phase, seconds):
                nonlocal backend_reported_total
                if emit_phase_timing(phase, seconds) and phase == 'ppo_total':
                    backend_reported_total = True

            update_started = perf_counter()
            if persist_adam:
                batch_adam = dict(status='initialized' if adam_state is None else 'resumed',
                                  input_iteration=0 if adam_state is None else adam_state['adam_iteration'].item())
            if validation_future is not None and batch == args.batches - 1:
                overlap['update_started_seconds'] = update_started - started
            try:
                if update_popart_state is not None:
                    round_update['popart_state'] = update_popart_state
                if backend is None:
                    cpu_options = dict(OPTIMIZER)
                    if accepts_timing_keyword(core.update, 'replay_after'):
                        cpu_options['replay_after'] = False
                    trained, ppo = core.update(model, episodes, seed=args.seed + batch, **cpu_options, **round_update)
                else:
                    timing_option = {'phase_timing': {}} if timed_backend else {}
                    if progressive_backend:
                        timing_option['phase_progress'] = update_progress
                    if accepts_timing_keyword(backend.update, 'replay_after'):
                        timing_option['replay_after'] = False
                    if persist_adam:
                        trained, ppo, adam_state = backend.update(
                            model, episodes, device=update_device, seed=args.seed + batch,
                            persist_adam=True, adam_state=adam_state, **update_options, **timing_option, **round_update)
                        batch_adam['output_iteration'] = adam_state['adam_iteration'].item()
                    else:
                        trained, ppo = backend.update(model, episodes, device=update_device,
                                                      seed=args.seed + batch, **update_options, **timing_option,
                                                      **round_update)
                    if timed_backend:
                        batch_timing['ppo_backend'] = timing_option['phase_timing']
            finally:
                update_finished = perf_counter()
                if validation_future is not None and batch == args.batches - 1:
                    overlap['update_finished_seconds'] = update_finished - started
            if schedule is not None:
                schedule.mark_round_finished(round_id)
            if popart_config.enabled:
                update_popart_state = PopArtState.from_dict(ppo['popart']['state'])
            update_seconds = update_finished - update_started
            ppo.update(shop_grpo_batch_diagnostics(rows))
            batch_timing.update(ppo_seconds=update_seconds, ppo_steps=ppo['steps'])
            if not backend_reported_total:
                emit_phase_timing('ppo_total', update_seconds)
            actual_update_info = update_info if backend is None else dict(
                backend.device_info(update_device), requested=update_info['requested'], implementation='torch',
                source_sha256=update_info['source_sha256'])
            train.require(actual_update_info == update_info, 'Update device/dtype changed after preflight')
            if resident is not None:
                jc_training_release.validate_expected(training_release)
                report['preferences_readback_sha256'] = (train.file_sha(preferences.path)
                                                        if preferences.path.exists() else None)
                report['validation'] = dict(skipped=True, reason='Resident same-race training without an exam')
                child_parameter_sha = parameter_sha(trained, architecture)
                train.require(batch_adam['output_iteration'] > batch_adam['input_iteration'],
                              'Resident update did not advance Adam')
                outgoing_rl_state = build_rl_state(
                    round_id=round_id, objective_version=race_objective,
                    popart_state=(update_popart_state if popart_config.enabled else incoming_rl_state['popart_state']),
                    bimodal_schedule=incoming_rl_state['bimodal_schedule'],
                    aux_weight_schedule=incoming_rl_state['aux_weight_schedule'],
                    source_parameter_sha256=child_parameter_sha, source_checkpoint_file_sha256=None,
                    source_adam_iteration=batch_adam['output_iteration'])
                report['batches'].append(dict(
                    batch=1, rollout=manifest, ppo=ppo, groups=summary(rows, args.new_card),
                    checkpoint_parameter_sha256=child_parameter_sha,
                    update_device=actual_update_info, collection_device=collection_device_label,
                    gpu_option_batch=gpu_option_batch, update_seconds=update_seconds, phase_timing=batch_timing,
                    race_objective=race_objective, adam_persistence=batch_adam, max_decision_options=max_options,
                    rollout_inference=manifest.get('rollout_inference')))
                waiting = perf_counter()
                preferred = score.result()
                batch_timing['race_score_wait_seconds'] = perf_counter() - waiting
                report.update(status='memory_only', wall_seconds=perf_counter() - started)
                resident_result = ResidentBatch(output, model, trained, adam_state, report, frozen, preferred,
                                                checkpoint_output, rl_state=outgoing_rl_state)
                return resident_result
            checkpoint_folder = checkpoint_output / folder.name
            if checkpoint_folder != folder:
                checkpoint_folder.mkdir(exist_ok=False)
            next_path = checkpoint_folder / f'checkpoint{extension}'
            batch_timing.update(checkpoint_seconds=0.0, checkpoint={})
            adam_option = {'adam_state': adam_state} if persist_adam else {}
            async_batch = _async_checkpoint is not None and architecture in DEEP_ARCHITECTURES
            if async_batch:
                checkpoint_started = perf_counter()
                checkpoint_timing = batch_timing['checkpoint']
                checkpoint_timing['snapshot_bytes'] = _async_checkpoint.submit(
                    next_path, trained, architecture, phase_timing=checkpoint_timing,
                    phase_progress=emit_phase_timing, **adam_option)
                if architecture in LARGE_ARCHITECTURES:
                    delta = parameter_deltas(model, trained, architecture)
                checksum = _async_checkpoint.drain().sha256
                batch_timing['checkpoint_seconds'] = perf_counter() - checkpoint_started
            else:
                checksum = train.v3.measured(batch_timing, 'checkpoint_seconds', save_checkpoint,
                                             next_path, trained, architecture, phase_timing=batch_timing['checkpoint'],
                                             phase_progress=emit_phase_timing, **adam_option)
            del adam_option
            emit_phase_timing('checkpoint', batch_timing['checkpoint_seconds'])
            diagnostics_started = perf_counter()
            if architecture in LARGE_ARCHITECTURES:
                verified_model, checkpoint_readback = trained, checksum
            else:
                verified_model = load_checkpoint(next_path, architecture)
                checkpoint_readback = checkpoint_sha(next_path)
            del trained
            if not async_batch or architecture not in LARGE_ARCHITECTURES:
                delta = parameter_deltas(model, verified_model, architecture)
            receipt = dict(batch=batch + 1, parent_weight_sha256=checkpoint_sha(parent),
                           rollout=manifest, ppo=ppo, groups=summary(rows, args.new_card),
                           parameter_delta=delta,
                           checkpoint_sha256=checksum, checkpoint_readback_sha256=checkpoint_readback,
                           checkpoint_parameter_sha256=parameter_sha(verified_model, architecture),
                           update_device=actual_update_info, collection_device=collection_device_label,
                           gpu_option_batch=gpu_option_batch,
                           update_seconds=update_seconds, phase_timing=batch_timing)
            if rollout_config.enabled and 'rollout_inference' in manifest:
                receipt['rollout_inference'] = manifest['rollout_inference']
            receipt['race_objective'] = race_objective
            if persist_adam:
                receipt['adam_persistence'] = batch_adam
            if best_of_three:
                targets = [episode['terminal_reward'] for episode in episodes]
                receipt['ppo_terminal_reward'] = dict(
                    episodes=len(targets), mean=fmean(targets), minimum=min(targets), maximum=max(targets),
                    careers_per_draw=3, pairs_per_career=(len(targets) - 1) * (len(targets) - 2) // 2,
                    center=BEST_OF_THREE_CENTER, raw_quality_tie_break_weight=BEST_OF_THREE_TIE_BREAK)
            if room:
                receipt['max_decision_options'] = max_options
            if schedule is not None:
                holdout_jobs = validation_jobs(args, current, old, seed_offset=round_id * args.validation_seeds)
                holdout_config = replace(round_rollout, audit_episode_id=None)
                holdouts = {}
                holdout_manifests = {}
                for label, path, policy in (('reference', parent, model), ('evaluation', next_path, verified_model)):
                    holdout_folder = folder / f'calibration-{label}'
                    holdout_folder.mkdir()
                    held_out, holdout_manifests[label] = collect(
                        holdout_jobs, path, frozen, workers, holdout_folder,
                        _rollout_config=holdout_config, _rollout_model=policy, _keep_room256_indices=True)
                    holdouts[label] = [ep for ep in ppo_episodes(held_out) if not ep.get('grpo_actor_only')]
                metrics = bimodal_calibration_metrics(verified_model, episodes, holdouts['evaluation'],
                                                      holdouts['reference'], alpha=alpha)
                decision = schedule.step_after_round(metrics, round_id=round_id)
                receipt['bimodal_alpha_schedule'] = dict(
                    decision=decision, state=schedule.to_dict(), cohorts=holdout_manifests,
                    metrics={k: None if isinstance(v, float) and not math.isfinite(v) else v
                             for k, v in metrics.items()})
                report['bimodal_alpha_schedule'] = schedule.to_dict()
            batch_timing['diagnostics_seconds'] = perf_counter() - diagnostics_started
            emit_phase_timing('diagnostics', batch_timing['diagnostics_seconds'])
            receipt_write_before = run_timing['batch_receipt_write_seconds']
            train.v3.measured(run_timing, 'batch_receipt_write_seconds', write_json, folder / 'update.json', receipt)
            emit_phase_timing('batch_receipt', run_timing['batch_receipt_write_seconds'] - receipt_write_before)
            report['batches'].append(receipt)
            parent = next_path
            print(f'batch {batch + 1}: {ppo["steps"]} steps; head deltas {ppo["actor_head_delta"]}; '
                  f'update {update_seconds:.1f}s', flush=True)
            archive_log = ''
            if 'rollout_archive_seconds' in batch_timing:
                archive_log = (f' (archive {batch_timing["rollout_archive_seconds"]:.1f}s, '
                               f'{batch_timing["rollout_archive_bytes"]} bytes)')
            print(f'batch {batch + 1} timings: collect {batch_timing["collection_seconds"]:.1f}s '
                  f'for {len(rows)} episodes{archive_log}; prepare {batch_timing["prepare_seconds"]:.1f}s; '
                  f'PPO {update_seconds:.1f}s; checkpoint {batch_timing["checkpoint_seconds"]:.1f}s; '
                  f'diagnostics {batch_timing["diagnostics_seconds"]:.1f}s', flush=True)
            del model, verified_model, rows, episodes
        validation_started = perf_counter()
        jobs = validation_jobs(args, current, old)
        if jobs:
            validation = {}
            validation_rows = []
            for name, path in (('old', start_path), ('new', parent)):
                if name == 'old' and validation_future is not None:
                    rows, manifest = validation_future.result()
                    train.require(manifest['checkpoint_sha256'] == report['start_checkpoint_sha256'],
                                  'Overlapped validation used a different start checkpoint')
                else:
                    folder = output / f'validation-{name}'
                    folder.mkdir()
                    validation_config = (replace(rollout_config, popart_state=update_popart_state)
                                         if name == 'new' and popart_config.enabled else rollout_config)
                    val_options = ({'_rollout_config': validation_config}
                                   if accepts_timing_keyword(collect, '_rollout_config') else {})
                    rows, manifest = collect(jobs, path, frozen, workers, folder, **val_options)
                validation[name] = dict(manifest=manifest, groups=summary(rows, args.new_card))
                validation_rows.append(rows)
            validation['pairs'] = compare_validation(*validation_rows)
            validation['race_objective'] = LEGACY_RACE_OBJECTIVE
            validation['method'] = ('Both checkpoints sample the network with the same held-out game and policy '
                                    'seeds and native race seeds/gates. OLD/FORCED share exact assigned decks. '
                                    'OPEN samples its deck. Divergent actions can change later draw counts.')
            validation['evidence'] = 'small holdout diagnostic only; no demonstrated benefit claim'
            report['validation'] = validation
        else:
            report['validation'] = dict(skipped=True, reason='--validation-seeds 0: smoke only, no benefit evidence')
        run_timing['validation_after_updates_seconds'] = perf_counter() - validation_started
        if jobs:
            emit_phase_timing('trainer_validation', run_timing['validation_after_updates_seconds'])
        # Prevent a changed binding from being published as the frozen run.
        jc_training_release.validate_expected(training_release)
        report['start_weight_readback_sha256'] = checkpoint_sha(checkpoint)
        train.require(report['start_weight_readback_sha256'] == input_sha, 'Input checkpoint changed')
        report['preferences_readback_sha256'] = (train.file_sha(preferences.path)
                                                if preferences.path.exists() else None)
        final_validation_started = perf_counter()
        last_batch = report['batches'][-1]
        if architecture in LARGE_ARCHITECTURES and args.batches == 1:
            # The only update is also the total. The same batch bytes are
            # independently verified immediately before publication below.
            total_delta = last_batch['parameter_delta']
        else:
            candidate = load_checkpoint(parent, architecture)
            train.require(checkpoint_sha(parent) == last_batch['checkpoint_sha256']
                          and parameter_sha(candidate, architecture) == last_batch['checkpoint_parameter_sha256'],
                          'Validated batch checkpoint changed')
            total_delta = parameter_deltas(initial, candidate, architecture)
        publication_started = perf_counter()
        run_timing['final_checkpoint_validation_seconds'] = publication_started - final_validation_started
        emit_phase_timing('final_checkpoint_validation', run_timing['final_checkpoint_validation_seconds'])
        publication_started = perf_counter()
        # Publish only after held-out validation and every input/source/readback guard.
        # write_json's seal verifies the published bytes before returning their SHA.
        final_path = checkpoint_output / f'checkpoint{extension}'
        if architecture in LARGE_ARCHITECTURES:
            # Reuse the exact validated batch inode on the same volume. link()
            # atomically refuses an existing destination; no copy/codec retry.
            expected_sha = last_batch['checkpoint_sha256']
            publish_large_checkpoint(parent, final_path, expected_sha)
            final_sha = expected_sha
            report['checkpoint_publication'] = dict(method='same-volume exclusive hardlink',
                                                     source=str(parent), source_sha256=expected_sha)
        else:
            run_timing['final_checkpoint'] = {}
            final_sha = save_checkpoint(final_path, candidate, architecture, phase_timing=run_timing['final_checkpoint'])
        run_timing['final_checkpoint_publication_seconds'] = perf_counter() - publication_started
        emit_phase_timing('final_checkpoint_publication', run_timing['final_checkpoint_publication_seconds'])
        report.update(checkpoint_sha256=final_sha, checkpoint_readback_sha256=final_sha,
                      total_parameter_delta=total_delta)
        if incoming_rl_state is not None:
            report['rl_state'] = build_rl_state(
                round_id=round_id, objective_version=race_objective,
                popart_state=update_popart_state if popart_config.enabled else incoming_rl_state['popart_state'],
                bimodal_schedule=schedule.to_dict() if schedule is not None else incoming_rl_state['bimodal_schedule'],
                aux_weight_schedule=incoming_rl_state['aux_weight_schedule'],
                source_parameter_sha256=last_batch['checkpoint_parameter_sha256'],
                source_checkpoint_file_sha256=final_sha,
                source_adam_iteration=last_batch['adam_persistence']['output_iteration'])
        report['status'] = 'completed'
    except BaseException as exc:
        if persistent_pool is not None:
            persistent_pool.abort()
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                      continuation='Use the last completed batch checkpoint as --checkpoint in a NEW output directory; '
                                   'failed rollout logs are diagnostic, not reusable on-policy samples.')
        raise
    finally:
        if owns_pool:
            persistent_pool.close()
        if score_executor is not None:
            score_executor.shutdown(wait=True, cancel_futures=True)
        if validation_executor is not None:
            # Join even on optimizer/validation failure before sealing a failed report.
            validation_executor.shutdown(wait=True, cancel_futures=True)
            overlap = report['validation_overlap']
            if 'validation_finished_seconds' in overlap:
                overlap['validation_seconds'] = (overlap['validation_finished_seconds']
                                                 - overlap['validation_started_seconds'])
                if 'update_finished_seconds' in overlap:
                    overlap['overlap_seconds'] = max(0.0,
                        min(overlap['validation_finished_seconds'], overlap['update_finished_seconds'])
                        - max(overlap['validation_started_seconds'], overlap['update_started_seconds']))
        report['wall_seconds'] = perf_counter() - started
        if resident_result is None:
            write_json(output / 'report.json', report)
    print(f'final checkpoint: verify {run_timing["final_checkpoint_validation_seconds"]:.1f}s; '
          f'publish {run_timing["final_checkpoint_publication_seconds"]:.1f}s', flush=True)
    print(f'completed: {output} ({report["wall_seconds"]:.1f}s)', flush=True)
    return report


if __name__ == '__main__':
    run(arguments())
