"""Loopback dashboard for the audited, offline room-auto training launcher."""

import argparse
import ast
import codecs
import csv
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
from statistics import fmean
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import zlib
import zipfile


HERE = Path(__file__).absolute().parent
WORK_BASE = HERE.parent
from room_tuning import ROOT as DEFAULT_ROOT, control_command, resume_problem
REPO = HERE.parent / 'source'
TRIAL_SEED_SHA = '10bf7a8cd64c87fe86b8c9912eea64b1311f56de7e1a71f0b1e74ee9ed252f19'
LAUNCHER = REPO / 'train_jc_room_auto.py'
RUNTIME = Path(sys.executable).resolve()
RUNTIME_SHA = None
SCHEMA = 'jc-room-auto-training/v1'
BEST_OF_THREE_FAILURE_RAW_SECONDS = 136.0
TRIAL_OBJECTIVE = 'jc_best_of_three_careers_v1'
JSON_LIMIT = 32 * 1024**2
TAIL_LIMIT = 16 * 1024
BODY_LIMIT = 4096
EPISODE_LIMIT = 32 * 1024**2
TRAINING_BATCH_LIMIT = 192
TERMINAL_PREFIX_LIMIT = 256 * 1024
EPISODE_METADATA_LIMIT = 2 * 1024**2
PURCHASE_INFLATED_LIMIT = 128 * 1024**2
DIMENSIONS = ('speed', 'stamina', 'power', 'guts', 'wisdom')
TIMED_GROUPS = frozenset(('train', 'holdout_baseline', 'holdout_previous', 'holdout_prior-best',
                          'holdout_current', 'skill_maintenance'))
TIMING_PREFIX = b'ROOM_TIMING_V1 '
TIMING_EVALUATION_RESET = b'ROOM_TIMING_RESET_V1 evaluation'
TIMING_LOG_LIMIT = 64 * 1024
TIMING_LINE_LIMIT = 256
RUN_TIMINGS = {
    'preflight': 'preflight_seconds',
    'initial_checkpoint': 'start_checkpoint_seconds',
    'freeze_write': 'freeze_write_seconds',
    'batch_receipt': 'batch_receipt_write_seconds',
    'trainer_validation': 'validation_after_updates_seconds',
    'final_checkpoint_validation': 'final_checkpoint_validation_seconds',
    'final_checkpoint_publication': 'final_checkpoint_publication_seconds',
}
BATCH_TIMINGS = {
    'rollout': 'collection_seconds',
    'rollout_archive': 'rollout_archive_seconds',
    'rollout_worker_simulation': 'rollout_worker_simulation_seconds',
    'rollout_worker_features': 'rollout_worker_features_seconds',
    'rollout_worker_inference': 'rollout_worker_inference_seconds',
    'rollout_worker_terminal': 'rollout_worker_terminal_seconds',
    'rollout_worker_encode': 'rollout_worker_encode_seconds',
    'rollout_tail_wait': 'rollout_tail_wait_seconds',
    'trajectory_prepare': 'prepare_seconds',
    'ppo_total': 'ppo_seconds',
    'checkpoint': 'checkpoint_seconds',
    'diagnostics': 'diagnostics_seconds',
}
BACKEND_TIMINGS = {
    'ppo_prepare': 'preparation_cpu_ns',
    'old_cpu64': 'old_cpu64_replay_ns',
    'old_cpu64_pack': 'old_cpu64_pack_ns',
    'old_cpu64_forward': 'old_cpu64_forward_ns',
    'old_cpu64_check': 'old_cpu64_check_ns',
    'device_setup': 'device_setup_host_ns',
    'parameter_upload': 'parameter_upload_host_ns',
    'dml_optimize': 'optimizer_total_host_ns',
    'pack_upload': 'minibatch_pack_upload_host_ns',
    'forward_loss': 'forward_loss_host_ns',
    'backward': 'backward_host_ns',
    'device_sync': 'finite_activity_sync_host_ns',
    'adam': 'adam_host_dispatch_ns',
    'readback_export': 'readback_export_host_ns',
    'new_cpu64': 'cpu64_post_metrics_ns',
    'ppo_total': 'update_total_host_ns',
}
TRAINER_PHASES = frozenset((*RUN_TIMINGS, *BATCH_TIMINGS, *BACKEND_TIMINGS,
                            'checkpoint_serialize', 'checkpoint_verify'))
COORDINATOR_PHASES = frozenset(('round_total', *(group.replace('-', '_') for group in TIMED_GROUPS
                                                if group != 'train')))
JSON_SPACE = re.compile(r'[ \t\r\n]*')
PAUSE_MARKERS = ('STOP', 'PAUSE')
PREFERRED_STATS_ERRORS = (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError,
                          EOFError, OverflowError, RecursionError, zlib.error)
OPTIONS = {
    'workers': ('--workers', 1, 61),
    'episodes_per_batch': ('--episodes-per-batch', 1, TRAINING_BATCH_LIMIT),
    'update_blas_threads': ('--update-blas-threads', 1, 32),
    'gpu_option_batch': ('--gpu-option-batch', 32, 8192),
    'ppo_batch_size': ('--ppo-batch-size', 1, 8192),
    'ppo_epochs': ('--ppo-epochs', 1, 64),
}
SAMPLE_LINE = re.compile(r'batch-0001: (\d+)/(\d+) OPEN \S+ .+s')
UPDATE_LINE = re.compile(r'batch 1: \d+ steps; .*; update [0-9.]+s')
ASSETS = {
    '/': ('index.html', 'text/html'),
    '/style.css': ('style.css', 'text/css'),
    '/app.js': ('app.js', 'text/javascript'),
}


def local_path(path):
    """Check lexical locality before any stat or open, without resolving links."""
    path = Path(path)
    if (not path.is_absolute() or str(path).startswith('\\\\') or
            any(part == '..' or ':' in part or part.endswith(('.', ' ')) for part in path.parts[1:]) or
            (os.name == 'nt' and path.is_reserved())):
        raise ValueError('Expected an ordinary absolute local path')
    return path


def ordinary(path, *, directory=False):
    path = local_path(path)
    for item in (*reversed(path.parents), path):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Reparse point in a dashboard path')
        expected = stat.S_ISDIR if item != path or directory else stat.S_ISREG
        if not expected(info.st_mode):
            raise ValueError('Unexpected dashboard path type')
    return info


def bounded_bytes(path, limit):
    if ordinary(path).st_size > limit:
        raise ValueError(f'{path.name} exceeds the read limit')
    with path.open('rb') as stream:
        content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError(f'{path.name} exceeds the read limit')
    return content


def object_json(content):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('Duplicate JSON keys')
        return result

    def number(spelling):
        value = float(spelling)
        if not math.isfinite(value):
            raise ValueError('Non-finite JSON number')
        return value

    value = json.loads(content, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def read_json(path):
    return object_json(bounded_bytes(path, JSON_LIMIT))


def optional_json(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def tail(path):
    try:
        ordinary(path)
        with path.open('rb') as stream:
            start = max(0, stream.seek(0, os.SEEK_END) - TAIL_LIMIT)
            stream.seek(start)
            data = stream.read(TAIL_LIMIT)
    except FileNotFoundError:
        return []
    lines = data.decode('utf-8', errors='replace').splitlines()
    # A tail taken in the middle of a line can contain an incomplete prefix.
    prefix = TIMING_PREFIX.decode('ascii')
    reset = TIMING_EVALUATION_RESET.decode('ascii')
    return [line[:800] for line in lines[bool(start):] if line != reset and not line.startswith(prefix)][-48:]


@lru_cache(maxsize=8)
def timing_log(path, phases, _key, *, require_reset=False):
    # Read only complete records in a bounded suffix, including during a flushed append.
    with path.open('rb') as stream:
        end = stream.seek(0, os.SEEK_END)
        start = max(0, end - TIMING_LOG_LIMIT)
        if start:
            stream.seek(start - 1)
            starts_on_line = stream.read(1) == b'\n'
        else:
            stream.seek(0)
            starts_on_line = True
        lines = stream.read(TIMING_LOG_LIMIT).split(b'\n')
    values = {}
    reset_seen = False
    for raw in lines[not starts_on_line:-1]:
        if phases == COORDINATOR_PHASES and raw.removesuffix(b'\r') == TIMING_EVALUATION_RESET:
            reset_seen = True
            values = {phase: seconds for phase, seconds in values.items()
                      if not phase.startswith('holdout_') and phase != 'round_total'}
            continue
        if len(raw) > TIMING_LINE_LIMIT or not raw.startswith(TIMING_PREFIX):
            continue
        try:
            event = object_json(raw[len(TIMING_PREFIX):].decode('utf-8'))
            if event.keys() == {'phase', 'seconds'}:
                phase, seconds = event['phase'], event['seconds']
                if isinstance(phase, str) and phase in phases and (seconds := timing_seconds(seconds)) is not None:
                    values[phase] = seconds
        except (ValueError, RecursionError):
            continue
    return values if reset_seen or not require_reset else {}


@lru_cache(maxsize=32)
def checkpoint_width(path, key):
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo('metadata.npy')
        if info.file_size > 8192:
            raise ValueError('Invalid model metadata')
        raw = archive.read(info)
    offset = 10 + int.from_bytes(raw[8:10], 'little')
    return json.loads(raw[offset:])['hidden_size']


@lru_cache(maxsize=16)
def linux_birth_time(path, inode):
    result = subprocess.run(['stat', '-c', '%W', '--', str(path)], capture_output=True, text=True)
    value = result.stdout.strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def creation_time(info):
    if hasattr(info, 'st_birthtime'):
        return timing_seconds(info.st_birthtime)
    return timing_seconds(info.st_ctime) if os.name == 'nt' else None


def attempt_timing(attempt, state_info, *, owns_resume):
    values = {}
    for name, phases in (('trainer.log', TRAINER_PHASES), ('coordinator-timing.log', COORDINATOR_PHASES)):
        path = attempt / name
        try:
            info = ordinary(path)
            if info.st_nlink != 1:
                continue
            require_reset = False
            if phases == COORDINATOR_PHASES and not owns_resume:
                # Across reattachments, wait for this coordinator to write.
                # A reused sidecar starts the evaluation again with a reset.
                if info.st_mtime_ns < state_info.st_mtime_ns:
                    continue
                born = creation_time(info)
                require_reset = born is None or born < state_info.st_mtime
            values.update(timing_log(path, phases, file_key(info), require_reset=require_reset))
        except (OSError, ValueError):
            continue
    return values


def file_key(info):
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@lru_cache(maxsize=4)
def cli_flags(path, _key):
    """Read the canonical argparse definitions without executing either launcher."""
    tree = ast.parse(bounded_bytes(path, 512 * 1024))
    arguments = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == 'arguments'), None)
    if arguments is None:
        return frozenset()
    return frozenset(arg.value for node in ast.walk(arguments) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                     for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))


@lru_cache(maxsize=4)
def runtime_digest(path, _key):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def count(value, maximum):
    return type(value) is int and 1 <= value <= maximum


def sampling(attempt, pending, total, device, phase):
    lines = tail(attempt / 'trainer.log')
    progress = [int(match[1]) for line in lines if (match := SAMPLE_LINE.fullmatch(line))
                and int(match[2]) == total and 1 <= int(match[1]) <= total]
    sampled = max(progress, default=0)
    batch = attempt / 'train' / 'batch-0001'
    manifest = optional_json(batch / 'manifest.json')
    episodes = manifest.get('episodes')
    if manifest.get('directory') == batch.name and isinstance(episodes, list) and len(episodes) == total:
        start = pending.get('seed_start')
        jobs = [entry.get('job') for entry in episodes if isinstance(entry, dict)]
        if type(start) is int and len(jobs) == total and all(
            isinstance(job, dict) and job.get('seed') == start + index and job.get('group') == 'OPEN'
            for index, job in enumerate(jobs)
        ):
            sampled = total
    if phase != 'training':
        return phase, None, sampled, lines
    if any(UPDATE_LINE.fullmatch(line) for line in lines):
        return 'training_finalize', 'PPO update finished. Trainer results are being finalized.', sampled, lines
    if sampled == total:
        gpu = device.split(':', 1)[0] in ('dml', 'cuda')
        return ('gpu_update' if gpu else 'ppo_update',
                'CPU sampling is complete. PPO preparation or update is next or underway.', sampled, lines)
    return 'cpu_sampling', None, sampled, lines


def verified_bytes(path, digest, limit, *, compatible_digests=()):
    if not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest):
        raise ValueError(f'Invalid SHA-256 for {path.name}')
    content = bounded_bytes(path, limit)
    if hashlib.sha256(content).hexdigest() not in (digest, *compatible_digests):
        raise ValueError(f'{path.name} differs from its pinned SHA-256')
    return content


def canonical_digest(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def read_round_report(path, digest, completed):
    report = object_json(verified_bytes(path, digest, JSON_LIMIT))
    if (report.get('schema') != 'jc-auto-training-round/v1' or type(report.get('round')) is not int or
            report['round'] != completed):
        raise ValueError('Round report does not match the committed round')
    return report


def imported_boundary(root, state):
    """The r620 import is a separate receipt type. Later publications use normal round reports."""
    if state['rounds_completed'] != 620:
        return None
    record = state['report']
    path = root / 'import/session-import-r620.json'
    if record != state.get('crash_recovery_import') or record['path'] != str(path):
        raise ValueError('Unexpected round-620 import pointer')
    row = object_json(verified_bytes(path, record['sha256'], JSON_LIMIT))
    if (row.get('schema') != 'jc-room-crash-recovery-import/v1' or row['round'] != 620
            or row['origin_published_round'] != 604 or row['next_seed'] != state['next_seed']
            or row['next_seed'] != 1800063933 or row['checkpoint'] != {
                k: state['current'][k] for k in ('path', 'sha256')}):
        raise ValueError('Invalid round-620 recovery import')
    return row


def committed_report_pointer(root, record):
    path = local_path(record['path'])
    digest = record['sha256']
    if (path.name != 'round-report.json' or not isinstance(digest, str)
            or not re.fullmatch(r'[a-f0-9]{64}', digest)):
        raise ValueError('Invalid committed round-report pointer')
    try:
        work = root / 'work'
        if path.parent.parent.resolve() != work.resolve():
            raise ValueError('Invalid committed round-report pointer')
        work.resolve(strict=True)
        path.parent.parent.resolve(strict=True)
    except FileNotFoundError:
        raise
    except (OSError, RuntimeError) as exc:
        raise ValueError('Committed round-report work directory is unavailable') from exc
    return path, digest


@lru_cache(maxsize=4)
def cached_round_report(path, digest, _key, completed):
    return read_round_report(path, digest, completed)


def expected_best_of_three(samples):
    if not samples:
        return None
    outcomes = len(samples) ** 3
    # Count ordered draws by their smallest sorted index, including ties and repeats.
    return math.fsum(
        seconds * ((remaining ** 3 - (remaining - 1) ** 3) / outcomes)
        for remaining, seconds in enumerate(sorted(samples, reverse=True), start=1)
    )


def career_best_of_three(episodes):
    samples = []
    for episode in episodes:
        if not isinstance(episode, dict):
            return None
        status = episode.get('status')
        mean = episode.get('mean_raw_seconds')
        if status == 'ok' and score_number(mean) and mean > 0:
            samples.append(mean)
        elif status in ('truncated', 'eliminated') and mean is None:
            samples.append(BEST_OF_THREE_FAILURE_RAW_SECONDS)
        else:
            return None
    return expected_best_of_three(samples)


def head_to_head_best_of_three(episodes):
    player, rival = [], []
    for episode in episodes:
        match = episode.get('head_to_head') if isinstance(episode, dict) and episode.get('status') == 'ok' else None
        if not isinstance(match, dict) or match.get('status') != 'ok':
            continue
        player_mean, rival_mean = (match.get(key) for key in ('player_mean_raw_seconds', 'rival_mean_raw_seconds'))
        if all(score_number(mean) and mean > 0 for mean in (player_mean, rival_mean)):
            player.append(player_mean)
            rival.append(rival_mean)
    player_expected, rival_expected = expected_best_of_three(player), expected_best_of_three(rival)
    return dict(
        player_expected_best_of_three_raw_seconds=player_expected,
        rival_expected_best_of_three_raw_seconds=rival_expected,
        expected_best_of_three_gap_seconds=player_expected - rival_expected if player else None,
        scored_careers=len(player),
    )


def preferred_score(value):
    if not isinstance(value, dict):
        return False
    head, summary = value.get('head_to_head'), value.get('summary')
    return (value.get('score_source') == 'train_preferred_third' or
            isinstance(head, dict) and head.get('source') == 'training_preferred_same_race' or
            isinstance(summary, dict) and isinstance(summary.get('train_preferred'), dict))


def without_expected_best_of_three(value):
    """Preferred-third means are not an expected minimum of three careers."""
    if not isinstance(value, dict):
        return value
    return {key: item for key, item in value.items() if 'expected_best_of_three' not in key}


@lru_cache(maxsize=4)
def published_report(path, digest, key, completed):
    report = cached_round_report(path, digest, key, completed)
    # Keep the summary and paired comparisons. The full report contains per-race data.
    summary = {key: report.get(key) for key in ('schema', 'round', 'objective', 'comparisons',
                                                'orchestrator_wall_seconds')}
    summary.update({key: report[key] for key in ('score_source', 'score_subject', 'score_contract') if key in report})
    for role in ('current', 'previous', 'best', 'baseline'):
        entry = report.get(role)
        if not isinstance(entry, dict):
            summary[role] = None
            continue
        published = {key: entry.get(key) for key in ('summary', 'head_to_head')}
        published.update({key: entry[key] for key in ('score_source', 'score_subject', 'score_contract',
                                                     'checkpoint', 'checkpoint_sha256') if key in entry})
        summary[role] = published
        if preferred_score(entry) or (role == 'current' and report.get('score_source') == 'train_preferred_third'):
            published['summary'] = without_expected_best_of_three(published['summary'])
            published['head_to_head'] = without_expected_best_of_three(published['head_to_head'])
            continue
        episodes = entry.get('episodes')
        if not isinstance(episodes, list):
            continue
        expected = career_best_of_three(episodes)
        if expected is not None:
            published['summary'] = dict(published['summary'] or {}, expected_best_of_three_raw_seconds=expected)
        if role == 'current' and isinstance(published['head_to_head'], dict):
            published['head_to_head'] = dict(published['head_to_head'], **head_to_head_best_of_three(episodes))
    training = report.get('training') or {}
    summary['training'] = {key: training.get(key) for key in ('wall_seconds', 'collect_seconds', 'ppo_seconds')}
    summary['group_time'] = []
    receipts = report.get('group_time')
    if isinstance(receipts, list):
        for receipt in receipts:
            if not isinstance(receipt, dict) or receipt.get('cached') is True:
                continue
            group, seconds = receipt.get('group'), receipt.get('wall_seconds')
            if isinstance(group, str) and group in TIMED_GROUPS and score_number(seconds):
                summary['group_time'].append(dict(group=group, wall_seconds=seconds))
    if type(report.get('resumed')) is bool:
        summary['resumed'] = report['resumed']
    return summary


def episode_fields(content):
    """Read terminal and, when it precedes terminal, deck and head_to_head from the episode prefix."""
    with gzip.GzipFile(fileobj=BytesIO(content)) as stream:
        prefix = stream.read(TERMINAL_PREFIX_LIMIT)
        try:
            return _episode_prefix_fields(prefix, final=len(prefix) < TERMINAL_PREFIX_LIMIT)
        except ValueError:
            if len(prefix) < TERMINAL_PREFIX_LIMIT:
                raise
        prefix += stream.read(EPISODE_METADATA_LIMIT - len(prefix))
    return _episode_prefix_fields(prefix, final=len(prefix) < EPISODE_METADATA_LIMIT)


def _episode_prefix_fields(prefix, *, final):
    # The byte ceiling can fall inside a UTF-8 character in the following trace.
    text = codecs.getincrementaldecoder('utf-8')().decode(prefix, final=final)
    decoder = json.JSONDecoder()
    pos = JSON_SPACE.match(text).end()
    if text[pos:pos + 1] != '{':
        raise ValueError('Expected an episode JSON object')
    pos += 1
    found = {}
    while pos < len(text):
        key, end = decoder.raw_decode(text, JSON_SPACE.match(text, pos).end())
        separator = JSON_SPACE.match(text, end).end()
        if not isinstance(key, str) or text[separator:separator + 1] != ':':
            break
        value, end = decoder.raw_decode(text, JSON_SPACE.match(text, separator + 1).end())
        pos = JSON_SPACE.match(text, end).end()
        delimiter = text[pos:pos + 1]
        if key in ('terminal', 'head_to_head') and isinstance(value, dict) and delimiter in (',', '}'):
            found[key] = value
        elif key == 'deck' and isinstance(value, list) and delimiter in (',', '}'):
            found[key] = value
        if key == 'terminal' and 'terminal' in found:
            return found
        if delimiter != ',':
            break
        pos += 1
    raise ValueError('Top-level terminal is missing or exceeds the episode prefix limit')


def episode_terminal(content):
    return episode_fields(content)['terminal']


class _PurchaseHashReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size=-1):
        data = self.stream.read(min(size, 64 * 1024) if size >= 0 else 64 * 1024)
        self.size += len(data)
        if self.size > EPISODE_LIMIT:
            raise ValueError('Purchase archive exceeds the compressed limit')
        self.digest.update(data)
        return data


def episode_purchases(path, digest):
    """Project physical receipts from the compact, sorted train.wire archive.

    train_jc_joint_v3.apply_step / jc_room_policy.execute put executed immediately
    before kind (the last deck row also has final_deck); candidates do not emit executed. Every trace row must match the
    saved decision_counts, including deck and non-shop kinds. This deliberately
    supports that producer layout only; unsupported/incomplete history is unknown.
    Terminal score/native exports describe acquisitions, not purchase receipts.
    """
    info = ordinary(path)
    if (info.st_size > EPISODE_LIMIT or not isinstance(digest, str) or
            not re.fullmatch(r'[a-f0-9]{64}', digest)):
        raise ValueError('Invalid purchase archive size or digest')
    purchases, observed = Counter(), Counter()
    with path.open('rb') as raw:
        source = _PurchaseHashReader(raw)
        with gzip.GzipFile(fileobj=source) as stream:
            utf8 = codecs.getincrementaldecoder('utf-8')()
            total, ending, eof = 0, '', False

            def block(size=64 * 1024):
                nonlocal total, ending, eof
                data = stream.read(size)
                total += len(data)
                if total > PURCHASE_INFLATED_LIMIT:
                    raise ValueError('Purchase archive exceeds the inflated limit')
                eof = not data
                text = utf8.decode(data, final=eof)
                ending = (ending + text)[-2:]
                return text

            text = block(TERMINAL_PREFIX_LIMIT)
            trace = text.find(',"trace":[')
            if trace < 0 and not eof:
                text += block(EPISODE_METADATA_LIMIT - total)
                trace = text.find(',"trace":[')
            if trace < 0:
                raise ValueError('Unsupported purchase archive prefix')
            metadata = object_json(text[:trace] + '}')
            expected = metadata.get('decision_counts')
            if (not isinstance(expected, dict) or not expected or
                    any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in expected.items()) or
                    not 0 < sum(expected.values()) <= 10000):
                raise ValueError('Missing complete trace decision counts')
            text = text[trace + len(',"trace":['):]
            decoder = json.JSONDecoder()
            marker = ',"executed":'
            while True:
                start = text.find(marker)
                if start < 0:
                    if eof:
                        break
                    text = text[-(len(marker) - 1):] + block()
                    continue
                text = text[start + len(marker):]
                while True:
                    try:
                        receipt, end = decoder.raw_decode(text)
                        final_deck = False
                        if text[end:end + 14] == ',"final_deck":':
                            deck, end = decoder.raw_decode(text, end + 14)
                            if not isinstance(deck, list):
                                raise ValueError('Malformed final deck')
                            final_deck = True
                        if text[end:end + 8] != ',"kind":':
                            raise ValueError('Unsupported receipt field order')
                        kind, stop = decoder.raw_decode(text, end + 8)
                        if final_deck and kind != 'deck':
                            raise ValueError('Unexpected final deck field')
                        if not isinstance(kind, str) or text[stop:stop + 1] != ',':
                            raise ValueError('Incomplete receipt kind')
                        break
                    except ValueError:
                        if eof or len(text) >= TERMINAL_PREFIX_LIMIT:
                            raise ValueError('Malformed or unsupported physical receipt')
                        text += block()
                observed[kind] += 1
                if observed[kind] > expected.get(kind, 0):
                    raise ValueError('Unexpected or duplicate physical receipt')
                if isinstance(receipt, dict) and 'purchased' in receipt:
                    names = receipt['purchased']
                    if (not isinstance(names, list) or
                            any(not isinstance(name, str) or not name.strip() for name in names)):
                        raise ValueError('Malformed purchase names')
                    if not names and (receipt.get('room_action') == 'buy_skill' or
                                      receipt.get('room_action') is None and
                                      kind in ('shop_mid', 'shop_final') and receipt.get('left') is not True):
                        raise ValueError('Empty receipt does not confirm a shop exit or evolution')
                    if names:
                        before, after = receipt.get('points_before'), receipt.get('points_after')
                        room = receipt.get('room_action')
                        if (len(names) != 1 or type(before) is not int or type(after) is not int or
                                not 0 <= after < before or
                                (room is not None and (room != 'buy_skill' or
                                 kind not in ('turn', 'facility', 'shop_mid', 'shop_final'))) or
                                (room is None and (kind not in ('shop_mid', 'shop_final') or
                                                   receipt.get('left') is not False))):
                            raise ValueError('Purchase receipt lacks a committed points debit')
                        purchases.update(names)
                elif (kind in ('shop_mid', 'shop_final') or
                      isinstance(receipt, dict) and receipt.get('room_action') in ('buy_skill', 'evolve_skill')):
                    raise ValueError('Missing physical purchase evidence')
                text = text[stop:]
            if ending != ']}' or observed != Counter(expected):
                raise ValueError('Incomplete purchase trace')
        if source.digest.hexdigest() != digest or file_key(info) != file_key(ordinary(path)):
            raise ValueError('Purchase archive changed or differs from its committed hash')
    return purchases


EVALUATE_DIR = re.compile(r'round-(\d{6})-evaluate-[A-Za-z0-9_-]+\Z')
_preferred_lock = threading.Lock()
_preferred_cache = None
RACE_CACHE_SCHEMA = 'jc-room256-race-history/v1'
RACE_CACHE_FILE = 'race-history-cache.json'
CHART_FILE = 'Room4096-chart-history.csv'
CHART_COUNTS = ('wins', 'ties', 'losses', 'sample_count')
CHART_COLUMNS = ('round', 'source', 'trained_seconds', 'reference_seconds',
                 'selected_count', 'eligible_count', *CHART_COUNTS, 'report_sha256')


# A standalone continuation relocated paths inside the r292 report. The two
# archived reports identify the same chart measurement only if its data also agree.
R292_REPORTS = frozenset(('9e0d4943f2ff6745d46b1d6cbc9bd3b53adf153cc9f2c35e659fa583929f72e4',
                          '931d3068128e56b0a7e3c304b3ea1b0405287d85e2a2bac2ada6897c270c6ce4'))


def valid_chart_outcomes(counts, selected):
    return (isinstance(counts, dict) and type(selected) is int and selected > 0 and
            all(type(counts.get(k)) is int and counts[k] >= 0 for k in CHART_COUNTS) and
            counts['wins'] + counts['ties'] + counts['losses'] == counts['sample_count'] == 36 * selected)


def chart_seed(path):
    try:
        content = bounded_bytes(path, 8 * 1024**2)
    except FileNotFoundError:
        return {}
    rows = csv.reader(content.decode('utf-8').splitlines(), strict=True)
    if tuple(next(rows, ())) != CHART_COLUMNS:
        raise ValueError('Invalid chart history CSV header')
    points = {}
    for row in rows:
        if len(row) != len(CHART_COLUMNS):
            raise ValueError('Invalid chart history CSV row')
        number, source, trained, reference, selected, eligible, *counts, digest = row
        number, selected, eligible = map(int, (number, selected, eligible))
        trained, reference = map(float, (trained, reference))
        if (number < 1 or number in points or not 0 < selected <= eligible or
                not all(math.isfinite(v) and v > 0 for v in (trained, reference)) or
                source not in ('same_race', 'training_match', 'holdout_exam') or
                not re.fullmatch('[0-9a-f]{64}', digest)):
            raise ValueError(f'Invalid chart history for round {number}')
        point = dict(round=number, source=source, trained_seconds=trained, reference_seconds=reference,
                     selected_count=selected, eligible_count=eligible, report_sha256=digest)
        if any(counts):
            values = list(map(int, counts))
            if min(values) < 0 or sum(values[:3]) != values[3] or values[3] != selected * 36:
                raise ValueError(f'Invalid chart outcomes for round {number}')
            point['outcomes'] = dict(zip(CHART_COUNTS, values))
        points[number] = point
    return points


def with_chart_history(stats, seed_path):
    try:
        points = chart_seed(seed_path)
    except (OSError, ValueError, csv.Error) as exc:
        return dict(stats, chart_error=f'{CHART_FILE}: {exc}')
    if not points:
        return stats
    conflicts = {}
    for live in stats.get('race_history', ()):
        number = live['round']
        saved = points.get(number)
        if saved is None:
            points[number] = live
            continue
        reports = saved['report_sha256'], live.get('report_sha256')
        relocated = (number == 292 and set(reports) == R292_REPORTS and
                     saved['source'] == 'training_match' and 'outcomes' in saved and
                     saved['outcomes'] == live.get('outcomes'))
        if (any(saved[k] != live.get(k, 'same_race' if k == 'source' else None)
                for k in ('source', 'trained_seconds', 'reference_seconds', 'selected_count', 'eligible_count')) or
                (reports[0] != reports[1] and not relocated) or
                ('outcomes' in saved and 'outcomes' in live and saved['outcomes'] != live['outcomes'])):
            del points[number]
            conflicts[number] = dict(csv=saved, reported=live)
        else:
            points[number] = dict(live, **saved)
            if relocated:
                points[number]['report_sha256s'] = list(reports)
    result = dict(stats, race_history=[points[n] for n in sorted(points)])
    if conflicts:
        result['chart_error'] = 'Conflicting chart data for round(s) ' + ', '.join(map(str, conflicts))
        result['chart_conflicts'] = conflicts
    return result


def empty_selected_cohorts():
    cohorts = dict(train=cohort_stats(0), evaluation=cohort_stats(0))
    for cohort in cohorts.values():
        cohort['selection'] = dict(scope='fastest_third', selected_count=0, eligible_count=0)
        cohort['skill_score']['selected_count'] = 0
    return cohorts


def verified_match_means(head):
    """Return player and rival means only when both match the saved 36-race samples."""
    if not isinstance(head, dict) or head.get('status') != 'ok' or head.get('cached') is True:
        return None
    samples = head.get('samples')
    if head.get('sample_count') != 36 or not isinstance(samples, list) or len(samples) != 36:
        return None
    player, rival = [], []
    for sample in samples:
        if not isinstance(sample, dict):
            return None
        player_row, rival_row = sample.get('player'), sample.get('rival')
        if not isinstance(player_row, dict) or not isinstance(rival_row, dict):
            return None
        player_seconds, rival_seconds = player_row.get('raw_seconds'), rival_row.get('raw_seconds')
        if (not score_number(player_seconds) or player_seconds == 0 or
                not score_number(rival_seconds) or rival_seconds == 0):
            return None
        player.append(player_seconds)
        rival.append(rival_seconds)
    player_mean, rival_mean = fmean(player), fmean(rival)
    saved_player, saved_rival = head.get('player_mean_raw_seconds'), head.get('rival_mean_raw_seconds')
    if (not score_number(saved_player) or not score_number(saved_rival) or
            not math.isclose(player_mean, saved_player, rel_tol=0, abs_tol=1e-6) or
            not math.isclose(rival_mean, saved_rival, rel_tol=0, abs_tol=1e-6)):
        return None
    return player_mean, rival_mean


def verified_training_pair(entry, head):
    match = verified_match_means(head)
    pair = entry.get('player_mean_raw_seconds'), entry.get('rival_mean_raw_seconds')
    if (match is None or any(not score_number(value) or value == 0 for value in pair) or
            any(not math.isclose(saved, observed, rel_tol=0, abs_tol=1e-6)
                for saved, observed in zip(pair, match))):
        raise ValueError(f'Unverified same-race manifest pair for {entry.get("path")}')
    return tuple(float(value) for value in pair)


def selected_match_outcomes(heads):
    """Complete per-heat coverage for exactly the selected, verified paired group."""
    result = dict(wins=0, ties=0, losses=0, sample_count=0)
    for head in heads:
        if verified_match_means(head) is None:
            return None
        seeds = set()
        for sample in head['samples']:
            seed = sample.get('seed')
            if type(seed) is not int or not 0 <= seed < 2**32 or seed in seeds:
                return None
            seeds.add(seed)
            player, rival = sample['player'], sample['rival']
            if any(row.get('cached') is True for row in (sample, player, rival)):
                return None
            gap = player['raw_seconds'] - rival['raw_seconds']
            saved_gap = sample.get('gap_seconds')
            outcome = 'tie' if gap == 0 else 'win' if gap < 0 else 'loss'
            if (type(saved_gap) not in (int, float) or not math.isfinite(saved_gap) or
                    not math.isclose(gap, saved_gap, rel_tol=0, abs_tol=1e-6) or sample.get('outcome') != outcome):
                return None
            result[{'win': 'wins', 'tie': 'ties', 'loss': 'losses'}[outcome]] += 1
            result['sample_count'] += 1
    return result if result['sample_count'] else None


def preferred_match_point(directory, collection, limit):
    """Average same-race times for the fastest third, selected by verified career means."""
    episodes = collection['episodes']
    if collection.get('directory') != directory.name or not isinstance(episodes, list) or len(episodes) > limit:
        raise ValueError(f'Invalid committed {directory.name} collection')
    eligible = []
    for index, entry in enumerate(episodes):
        name = f'episode-{index:04d}.json.gz'
        if entry['path'] != name:
            raise ValueError(f'Invalid episode path in {directory.name}')
        fields = episode_fields(verified_bytes(directory / name, entry['sha256'], EPISODE_LIMIT))
        terminal, head = fields['terminal'], fields.get('head_to_head')
        if terminal.get('status') != 'ok':
            continue
        if any(row.get('cached') is True for row in (collection, entry, terminal) if isinstance(row, dict)):
            continue
        mean = finished_career_mean(terminal)
        if mean is None:
            continue
        eligible.append((mean, verified_match_means(head), head))
    if not eligible:
        return None
    selected_count = (len(eligible) + 2) // 3
    eligible.sort(key=lambda career: career[0])
    selected = eligible[:selected_count]
    if not selected or any(match is None for _, match, _ in selected):
        return None
    point = dict(selected_count=selected_count, eligible_count=len(eligible),
                 trained_seconds=fmean(match[0] for _, match, _ in selected),
                 reference_seconds=fmean(match[1] for _, match, _ in selected))
    outcomes = selected_match_outcomes([head for _, _, head in selected])
    if outcomes is not None:
        point['outcomes'] = outcomes
    return point


def training_preferred_point(report):
    """Fastest-third mean of the committed training careers, not the holdout exam."""
    record = report.get('trainer_success')
    if not isinstance(record, dict):
        return None
    success_path = local_path(record['path'])
    success = object_json(verified_bytes(success_path, record['sha256'], JSON_LIMIT))
    trainer_ref = success.get('report')
    if success.get('exit_code') != 0 or not isinstance(trainer_ref, dict):
        return None
    trainer_path = success_path.parent / 'train' / 'report.json'
    if local_path(trainer_ref['path']) != trainer_path:
        return None
    trainer = object_json(verified_bytes(trainer_path, trainer_ref['sha256'], JSON_LIMIT))
    batches = trainer.get('batches')
    rollout = batches[0].get('rollout') if isinstance(batches, list) and batches and isinstance(batches[0], dict) else None
    episodes = rollout.get('episodes') if isinstance(rollout, dict) else None
    if (not isinstance(episodes, list) or not episodes or len(episodes) > TRAINING_BATCH_LIMIT or
            rollout.get('directory') != 'batch-0001'):
        return None
    directory = trainer_path.parent / 'batch-0001'
    means = []
    for index, entry in enumerate(episodes):
        if not isinstance(entry, dict) or entry.get('path') != f'episode-{index:04d}.json.gz':
            return None
        if entry.get('cached') is True or rollout.get('cached') is True:
            continue
        terminal = episode_terminal(verified_bytes(directory / entry['path'], entry['sha256'], EPISODE_LIMIT))
        if terminal.get('cached') is True or terminal.get('status') != 'ok':
            continue
        mean = finished_career_mean(terminal)
        if mean is not None:
            means.append(mean)
    if not means:
        return None
    selected_count = (len(means) + 2) // 3
    selected = sorted(means)[:selected_count]
    return dict(selected_count=selected_count, eligible_count=len(means),
                trained_seconds=fmean(selected))



def holdout_match_point(path, report):
    current = report.get("current") if isinstance(report, dict) else None
    collection = current.get("collection") if isinstance(current, dict) else None
    if not isinstance(collection, dict):
        return None
    return preferred_match_point(path.parent / "current", collection, 2000)


def training_match_point(report, *, work=None):
    """Preferred-third means for training careers paired with the reference horse."""
    record = report.get("trainer_success")
    if not isinstance(record, dict):
        return None
    success_path = local_path(record["path"])
    if success_path.name != 'trainer-success.json' or (work is not None and success_path.parent.parent != work):
        raise ValueError('Invalid trainer-success pointer')
    success = object_json(verified_bytes(success_path, record["sha256"], JSON_LIMIT))
    trainer_ref = success.get("report")
    if type(success.get("exit_code")) is not int or success["exit_code"] != 0 or not isinstance(trainer_ref, dict):
        raise ValueError('Invalid successful trainer report pointer')
    trainer_path = success_path.parent / "train" / "report.json"
    if local_path(trainer_ref["path"]) != trainer_path:
        raise ValueError('Invalid successful trainer report pointer')
    trainer = object_json(verified_bytes(trainer_path, trainer_ref["sha256"], JSON_LIMIT))
    batches = trainer.get("batches")
    rollout = batches[0].get("rollout") if isinstance(batches, list) and batches and isinstance(batches[0], dict) else None
    episodes = rollout.get("episodes") if isinstance(rollout, dict) else None
    if not isinstance(episodes, list) or not episodes or rollout.get("head_to_head") is not True:
        return None
    if (len(episodes) > TRAINING_BATCH_LIMIT or rollout.get('directory') != 'batch-0001' or
            rollout.get('cached') is True):
        raise ValueError('Invalid same-race training collection')
    directory = trainer_path.parent / 'batch-0001'
    summary = reported_training_point(report)
    eligible = []
    for index, entry in enumerate(episodes):
        if not isinstance(entry, dict) or entry.get('path') != f'episode-{index:04d}.json.gz':
            raise ValueError('Invalid same-race training episode path')
        if entry.get('cached') is True:
            continue
        if summary is not None:
            # The sealed score already checked eligibility against each no-rival
            # terminal. Rank the pinned manifest, then read only the selected receipts.
            pair = entry.get('player_mean_raw_seconds'), entry.get('rival_mean_raw_seconds')
            if pair == (None, None):
                continue
            if any(not score_number(t) or t <= 0 for t in pair):
                raise ValueError('Invalid paired clocks in the training manifest')
            eligible.append((pair, entry))
            continue
        fields = episode_fields(verified_bytes(directory / entry['path'], entry['sha256'], EPISODE_LIMIT))
        terminal, head = fields['terminal'], fields.get('head_to_head')
        if terminal.get('status') != 'ok' or terminal.get('cached') is True or finished_career_mean(terminal) is None:
            continue
        eligible.append((verified_training_pair(entry, head), head))
    if not eligible:
        return None
    selected_count = (len(eligible) + 2) // 3
    selected = sorted(eligible, key=lambda item: item[0])[:selected_count]
    point = dict(selected_count=selected_count, eligible_count=len(eligible),
                 trained_seconds=fmean(pair[0] for pair, _ in selected),
                 reference_seconds=fmean(pair[1] for pair, _ in selected), source='training_match')
    if summary is not None:
        if not same_training_group(summary, point):
            raise ValueError('Selected manifest group differs from the committed training score')
        heads = []
        for _, entry in selected:
            fields = episode_fields(verified_bytes(directory / entry['path'], entry['sha256'], EPISODE_LIMIT))
            head = fields.get('head_to_head')
            terminal = fields['terminal']
            if terminal.get('status') != 'ok' or terminal.get('cached') is True or finished_career_mean(terminal) is None:
                raise ValueError('Selected training terminal is incomplete')
            verified_training_pair(entry, head)
            heads.append(head)
    else:
        heads = [head for _, head in selected]
    outcomes = selected_match_outcomes(heads)
    if outcomes is not None:
        point['outcomes'] = outcomes
    return point


def same_training_group(left, right):
    # The coordinator's sum and the dashboard's fmean can differ by a few ulps.
    return (all(left.get(k) == right.get(k) for k in ('source', 'selected_count', 'eligible_count')) and
            all(math.isclose(left[k], right[k], rel_tol=0, abs_tol=1e-10)
                for k in ('trained_seconds', 'reference_seconds')))


def reported_training_point(report):
    """A sealed training-preferred summary can survive retention of the episode files."""
    score = report.get('train_preferred')
    if (report.get('score_source') != 'train_preferred_third' or not isinstance(score, dict) or
            score.get('scope') != 'fastest_third' or score.get('same_race') is not True):
        return None
    selected, eligible = score.get('selected_count'), score.get('eligible_count')
    clocks = score.get('mean_raw_seconds'), score.get('reference_mean_raw_seconds')
    if (type(eligible) is not int or not 1 <= eligible <= TRAINING_BATCH_LIMIT or
            type(selected) is not int or selected != (eligible + 2) // 3 or
            any(not score_number(t) or t <= 0 for t in clocks)):
        return None
    point = dict(source='training_match', selected_count=selected, eligible_count=eligible,
                 trained_seconds=clocks[0], reference_seconds=clocks[1])
    if valid_chart_outcomes(score.get('outcomes'), selected):
        point['outcomes'] = score['outcomes']
    return point


def _race_point_for_report(path, digest, expected_round, *, errors=None):
    summary = None
    try:
        report = read_round_report(path, digest, expected_round)
        summary = reported_training_point(report)
        if summary is not None and 'outcomes' in summary:
            return dict(summary, round=expected_round)
        point = training_match_point(report, work=path.parent.parent)
        if point is None and summary is None:
            point = holdout_match_point(path, report)
            if point is not None:
                point = dict(point, source='holdout_exam')
    except PREFERRED_STATS_ERRORS as exc:
        if errors is not None:
            errors.append(f'Round {expected_round} race point: {exc}')
        point = None
    point = point or summary
    return dict(point, round=expected_round) if point is not None else None


def read_race_cache(path, root):
    try:
        cache = object_json(bounded_bytes(path, 2 * 1024**2))
        if cache.get('schema') == RACE_CACHE_SCHEMA and cache.get('root') == str(root):
            entries = cache.get('entries')
            if isinstance(entries, dict):
                return entries
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def write_race_cache(path, root, entries):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump(dict(schema=RACE_CACHE_SCHEMA, root=str(root), entries=entries), output,
                      ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        os.replace(temporary, path)
    except OSError:
        # A cache write failure must not suppress verified chart data.
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def resident_curve_points(rows, first, last):
    if not isinstance(rows, list):
        raise ValueError('Invalid resident race history')
    points = []
    for row in rows:
        number = row['round']
        if (type(number) is not int or not first <= number <= last or
                (points and points[-1]['round'] >= number) or row['source'] != 'training_match' or
                any(type(row[k]) is not int for k in ('selected_count', 'eligible_count')) or
                not 0 < row['selected_count'] <= row['eligible_count'] or
                any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) or row[k] <= 0
                    for k in ('trained_seconds', 'reference_seconds'))):
            raise ValueError('Invalid resident race point')
        point = {k: row[k] for k in ('round', 'source', 'selected_count', 'eligible_count',
                                     'trained_seconds', 'reference_seconds')}
        if type(row.get('seed')) is int:
            point['seed'] = row['seed']
        if isinstance(row.get('manifest_sha256'), str) and re.fullmatch('[0-9a-f]{64}', row['manifest_sha256']):
            point['manifest_sha256'] = row['manifest_sha256']
        if valid_chart_outcomes(row.get('outcomes'), row['selected_count']):
            point['outcomes'] = row['outcomes']
        points.append(point)
    return points


def valid_train_cohort(train, point):
    if not isinstance(train, dict) or not isinstance(point, dict):
        return False
    selected, eligible = point['selected_count'], point['eligible_count']
    if train.get('selection') != dict(scope='fastest_third', selected_count=selected, eligible_count=eligible):
        return False
    total = train.get('total')
    if type(total) is not int or not eligible <= total <= TRAINING_BATCH_LIMIT:
        return False
    def count(value, limit):
        return type(value) is int and 0 <= value <= limit
    stats, chosen = train.get('count'), train.get('selected_attribute_count')
    averages, skill, purchases = (train.get(k) for k in ('averages', 'skill_score', 'skill_purchases'))
    if not (count(stats, total) and count(chosen, min(selected, stats)) and isinstance(averages, dict) and
            all(k in averages and (score_number(averages[k]) if chosen else averages[k] is None) for k in DIMENSIONS)
            and isinstance(skill, dict) and isinstance(purchases, dict)):
        return False
    cards = train.get('card_selections')
    if cards is not None:
        if not isinstance(cards, dict):
            return False
        c_obs, c_items = cards.get('observed_count'), cards.get('items')
        if not (count(c_obs, selected) and isinstance(c_items, list) and (c_obs > 0 or not c_items) and
                all(isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip() and
                    type(item.get('count')) is int and item['count'] > 0 for item in c_items)):
            return False
    scored, scored_selected = skill.get('count'), skill.get('selected_count')
    observed, items = purchases.get('observed_count'), purchases.get('items')
    return (count(scored, total) and count(scored_selected, min(scored, selected)) and
            count(skill.get('partial_count'), scored) and
            (score_number(skill.get('mean')) if scored_selected else skill.get('mean') is None) and
            count(observed, selected) and isinstance(items, list) and (observed > 0 or not items) and
            all(isinstance(item, dict) and isinstance(item.get('name'), str) and item['name'].strip() and
                type(item.get('count')) is int and item['count'] > 0 for item in items))


def resident_progress(root, state, *, details=None):
    if state['status'] != 'running' or state['pending'] is not None or not state.get('report'):
        return None, []
    try:
        progress = object_json(bounded_bytes(root / 'resident-progress.json', JSON_LIMIT))
        base = state['rounds_completed']
        if progress['base_round'] != base or progress['base_report_sha256'] != state['report']['sha256']:
            return None, []
        latest = base + len(progress['points'])
        points = resident_curve_points(progress['points'], base + 1, latest)
        collecting = progress.get('collecting_round')
        if collecting is not None and collecting != latest + 1:
            raise ValueError('Resident progress is not contiguous')
        if details is not None and points:
            last = points[-1]
            cohort = progress.get('latest_cohort')
            if (isinstance(cohort, dict) and cohort.get('round') == latest and
                    'seed' in last and cohort.get('seed') == last['seed'] and
                    'manifest_sha256' in last and cohort.get('manifest_sha256') == last['manifest_sha256'] and
                    valid_train_cohort(cohort.get('train'), last)):
                details['train'] = cohort['train']
            rows = progress['points'][-5:]
            clocks = ('train_wall_seconds', 'rollout_seconds', 'ppo_seconds')
            if all(timing_seconds(row.get(k)) is not None for row in rows for k in clocks):
                details['timing_window'] = dict(first=rows[0]['round'], last=latest, count=len(rows),
                    includes_commit=False, wall_mean=fmean(row[clocks[0]] for row in rows),
                    rollout_mean=fmean(row[clocks[1]] for row in rows), ppo_mean=fmean(row[clocks[2]] for row in rows))
        return collecting, [dict(point, provisional=True) for point in points]
    except PREFERRED_STATS_ERRORS:
        return None, []


def resident_sampling(number, total, workers, log=None):
    """Read only the current resident round from its coordinator's live stdout."""
    try:
        if log is None:
            logs = WORK_BASE / 'session-logs'
            pid = int(bounded_bytes(logs / 'sparse.pid', 32))
            log = Path(os.readlink(f'/proc/{pid}/fd/1'))
            if log.parent != logs or not re.fullmatch(r'sparse-\d{8}-\d{6}\.log', log.name):
                return {}
        ordinary(log)
        with log.open('rb') as stream:
            stream.seek(max(0, stream.seek(0, os.SEEK_END) - TIMING_LOG_LIMIT))
            lines = stream.read(TIMING_LOG_LIMIT).decode('utf-8', errors='replace').splitlines()
    except (OSError, ValueError):
        return {}
    marker = f'Round {number}: collecting {total} OPEN careers with {workers} rollout workers (resident CUDA)'
    if marker not in lines:
        return {}
    lines = lines[len(lines) - lines[::-1].index(marker):]
    if any(line.startswith('Round ') for line in lines):
        return {}
    counts = [int(m[1]) for line in lines if (m := SAMPLE_LINE.fullmatch(line))
              and int(m[2]) == total and 1 <= int(m[1]) <= total]
    sampled = max(counts, default=0)
    phase = 'gpu_update' if sampled == total else 'cpu_sampling'
    durations = {}
    for line in lines:
        if line.startswith('ROOM_TIMING_V1 '):
            try:
                item = json.loads(line[len('ROOM_TIMING_V1 '):])
                seconds = timing_seconds(item['seconds'])
                if item['phase'] in TRAINER_PHASES and seconds is not None:
                    durations[item['phase']] = seconds
            except (ValueError, TypeError, KeyError):
                continue
    return dict(phase=phase, sampled=sampled, log_lines=[line[:800] for line in lines[-48:]],
                live_timing=dict(round=number, phase_seconds=durations, source='resident', completed=False))


@lru_cache(maxsize=32)
def resident_window(log, path, report_key, number):
    """Wall time between receipts in one continuous launcher invocation."""
    text = bounded_bytes(log, 4 * 1024**2).decode('utf-8', errors='replace')
    lines = [line.strip() for line in text.splitlines()]
    if str(path) not in lines:
        raise ValueError('Current commit has not been logged')
    end = ordinary(path).st_mtime
    lines = lines[:lines.index(str(path))]
    previous = next((i for i in range(len(lines) - 1, -1, -1)
                     if lines[i].endswith('/round-report.json')), None)
    if previous is None:
        info = ordinary(log)
        start = creation_time(info) or linux_birth_time(log, info.st_ino)
    else:
        prior = Path(lines[previous])
        if prior.parent.parent != path.parent.parent:
            raise ValueError('Previous commit belongs to a different run')
        start = ordinary(prior).st_mtime
        lines = lines[previous + 1:]
    numbers = [int(m[1]) for line in lines if (m := re.fullmatch(
        r'Round (\d+): collecting \d+ OPEN careers with \d+ rollout workers \(resident CUDA\)', line))]
    if not start or start >= end or not numbers or numbers != list(range(numbers[0], number + 1)):
        raise ValueError('Incomplete resident timing window')
    return dict(first=numbers[0], last=number, count=len(numbers), wall_mean=(end-start)/len(numbers))


def preferred_race_history(root, completed, latest_path=None, latest_digest=None, *, errors=None,
                           on_latest=None, cache_path=None):
    """Preferred-third mean of each committed training batch. Missing rounds stay absent."""
    root = local_path(root)
    if type(completed) is not int or completed < 1:
        raise ValueError('Invalid preferred race history request')
    points = []
    cached = read_race_cache(cache_path, root) if cache_path is not None else {}
    entries = {}

    def point_for(path, digest, number, *, report_content=None, point_errors=None):
        key = str(number)
        entry = cached.get(key)
        previous = None
        if (isinstance(entry, dict) and entry.get('report') == path.parent.name and
                entry.get('sha256') == digest and isinstance(entry.get('point'), dict) and
                entry['point'].get('round') == number):
            previous = entry['point']
            if report_content is None:
                verified_bytes(path, digest, JSON_LIMIT)
            # Old time-only points may now have recoverable selected receipts.
            if (valid_chart_outcomes(previous.get('outcomes'), previous.get('selected_count')) or
                    previous.get('source') != 'training_match'):
                entries[key] = entry
                return dict(entry['point'], report_sha256=digest)
        point = _race_point_for_report(path, digest, number, errors=point_errors)
        if previous is not None:
            if (point and same_training_group(previous, point) and
                    valid_chart_outcomes(point.get('outcomes'), previous['selected_count'])):
                point = dict(previous, outcomes=point['outcomes'])
            else:
                point = previous
        if point is not None:
            entries[key] = dict(report=path.parent.name, sha256=digest, point=point)
        if point is not None and cache_path is not None:
            return dict(point, report_sha256=digest)
        return point

    resident = {}
    if latest_path is not None:
        latest_path = local_path(latest_path)
        if latest_path.parent.parent.resolve(strict=True) != (root / 'work').resolve(strict=True) or latest_path.name != 'round-report.json':
            raise ValueError('Invalid preferred race history request')
        try:
            report = read_round_report(latest_path, latest_digest, completed)
            for point in resident_curve_points(report.get('resident_curve', []), 1, completed - 1):
                key = str(point['round'])
                # Keep the original time-point identity used by historical CSVs.
                times = {k: point[k] for k in ('round', 'source', 'trained_seconds', 'reference_seconds',
                                               'selected_count', 'eligible_count')}
                digest = hashlib.sha256(json.dumps(times, sort_keys=True).encode('utf-8')).hexdigest()
                old = cached.get(key, {})
                previous = old.get('point', {}) if isinstance(old, dict) else {}
                if 'outcomes' in point:
                    point['outcome_report_sha256'] = latest_digest
                if ('outcomes' not in point and isinstance(old, dict) and old.get('sha256') == digest and
                        isinstance(previous, dict) and all(previous.get(k) == v for k, v in times.items()) and
                        all(k not in previous or k not in point or previous[k] == point[k]
                            for k in ('seed', 'manifest_sha256')) and
                        valid_chart_outcomes(previous.get('outcomes'), point['selected_count'])):
                    point = dict(previous, **point)
                entries[key] = dict(report=latest_path.parent.name, sha256=digest, point=point)
                resident[point['round']] = dict(point, report_sha256=digest)
            latest = point_for(latest_path, latest_digest, completed, report_content=report, point_errors=errors)
        except PREFERRED_STATS_ERRORS as exc:
            if errors is not None:
                errors.append(f'Round {completed} race point: {exc}')
            latest = None
        if latest is not None:
            points.append(latest)
    if on_latest is not None:
        on_latest([*points, *resident.values()])
    found = {}
    work = (root / 'work').resolve(strict=True)
    ordinary(work, directory=True)
    for directory in work.iterdir():
        match = EVALUATE_DIR.fullmatch(directory.name)
        if match is None:
            continue
        number = int(match.group(1))
        if number < 1 or number >= completed or 'outcomes' in resident.get(number, {}):
            continue
        try:
            ordinary(directory, directory=True)
        except (OSError, ValueError):
            continue
        report_path = directory / 'round-report.json'
        try:
            ordinary(report_path)
        except (OSError, ValueError):
            continue
        found.setdefault(number, []).append(directory)
    # A migrated instance may later release old report directories. Retain points
    # previously verified in this root; a present report must pass the normal scan.
    for key, entry in cached.items():
        if not key.isascii() or not key.isdecimal() or len(key) > 6 or not isinstance(entry, dict):
            continue
        number = int(key)
        point, digest = entry.get('point'), entry.get('sha256')
        match = EVALUATE_DIR.fullmatch(str(entry.get('report', '')))
        if (not 0 < number < completed or number in found or number in resident or str(number) != key or
                not match or int(match[1]) != number or not isinstance(digest, str) or
                not re.fullmatch('[0-9a-f]{64}', digest) or not isinstance(point, dict) or
                type(point.get('round')) is not int or point['round'] != number):
            continue
        points.append(dict(point, report_sha256=digest))
        entries[key] = entry
    for number, directories in sorted(found.items()):
        if len(directories) != 1:
            continue
        path = directories[0] / 'round-report.json'
        try:
            content = bounded_bytes(path, JSON_LIMIT)
            digest = hashlib.sha256(content).hexdigest()
            if number in resident:
                # A retained standalone report may fill a historical resident gap.
                recovered = _race_point_for_report(path, digest, number)
                row = resident[number]
                if (recovered and valid_chart_outcomes(recovered.get('outcomes'), row['selected_count']) and
                        same_training_group(row, recovered)):
                    details = dict(outcomes=recovered['outcomes'], outcome_report_sha256=digest)
                    entries[str(number)]['point'].update(details)
                    row.update(details)
                continue
            point = point_for(path, digest, number, report_content=content)
        except (OSError, ValueError):
            continue
        if point is not None:
            points.append(point)
    points.extend(resident.values())
    if cache_path is not None and entries != cached:
        write_race_cache(cache_path, root, entries)
    points.sort(key=lambda point: point['round'])
    return points


def preferred_snapshot(root, *, state=None, publish_preview=None, history_cache=None):
    """Preferred-horse table and holdout race history for one committed trial root."""
    global _preferred_cache
    root = local_path(root)
    with _preferred_lock:
        if state is None:
            state = read_json(root / 'state.json')
        completed = state['rounds_completed']
        if state.get('schema') != SCHEMA or type(completed) is not int or completed < 0:
            raise ValueError('Invalid committed training state')
        if completed == 0:
            if state['report'] is not None:
                raise ValueError('Unexpected report before the first committed round')
            pending = state.get('pending')
            return dict(status='pending', round=1 if isinstance(pending, dict) and pending.get('round') == 1 else None,
                        cohorts=empty_selected_cohorts(), race_history=[])
        path = digest = None
        key = None
        cohorts = None
        errors = []
        missing_report = False
        try:
            path, digest = committed_report_pointer(root, state['report'])
            key = root, path, digest, file_key(ordinary(path)), completed, history_cache
            if _preferred_cache is not None and _preferred_cache[0] == key:
                return _preferred_cache[1]
            cohorts = committed_cohorts(root, path, digest, completed, fastest_third=True)
        except FileNotFoundError:
            if key is None:
                path = digest = None
            missing_report = True
        except PREFERRED_STATS_ERRORS as exc:
            errors.append(f'Round {completed} cohorts: {exc}')

        history = []
        try:
            def on_latest(points):
                if cohorts is not None or points:
                    publish_preview(dict(status='loading', round=completed,
                                         cohorts=cohorts or empty_selected_cohorts(), race_history=points))

            history = preferred_race_history(root, completed, path, digest, errors=errors,
                                             on_latest=on_latest if publish_preview is not None else None,
                                             cache_path=history_cache)
        except FileNotFoundError as exc:
            if not missing_report:
                errors.append(f'Race history: {exc}')
        except PREFERRED_STATS_ERRORS as exc:
            errors.append(f'Race history: {exc}')

        if errors:
            return dict(status='partial' if cohorts is not None or history else 'unavailable',
                        round=completed, cohorts=cohorts or empty_selected_cohorts(),
                        race_history=history, error=' | '.join(errors))
        if missing_report:
            return dict(status='unavailable', round=completed, cohorts=empty_selected_cohorts(),
                        race_history=history)
        snapshot = dict(status='ok', round=completed, cohorts=cohorts, race_history=history)
        _preferred_cache = key, snapshot
        return snapshot


_CARD_TYPE_LABELS = {
    'speed': '速',
    'stamina': '耐',
    'power': '力',
    'guts': '毅',
    'wisdom': '智',
    'friend': '友',
    'group': '团',
}


@lru_cache(maxsize=1)
def _card_label_map():
    """Map card_id -> (display_name, short_type_tag) from local card catalogs."""
    labels = {}
    for rel in (
        'content-unified/cards.json',
        'practice_room/content/user_island_cards.json',
        'practice_room/content/user_island_expanded_cards.json',
    ):
        path = REPO / rel
        if not path.is_file():
            continue
        try:
            rows = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            cid = row.get('card_id')
            name = row.get('name')
            ctype = row.get('type')
            if isinstance(cid, str) and cid.strip() and isinstance(name, str) and name.strip():
                tag = _CARD_TYPE_LABELS.get(str(ctype or '').lower(), '')
                labels[cid] = (name.strip(), tag)
    return labels


_POOL_DEFAULT_DISABLED = frozenset((
    ('kitasan-black-passion', 50), ('tosen-jordan-in-my-way', 50),
    ('narita-brian-arrow', 50), ('sirius-symboli-first-star', 45),
    ('fine-motion-gratitude', 50),
))
_POOL_LOCKED = ('tucker-bryne-instinct', 50)
_POOL_FILES = (
    'content-unified/cards.json',
    'practice_room/content/user_island_cards.json',
    'practice_room/content/user_island_expanded_cards.json',
)


def card_pool(root):
    """Every registered (card, level) profile with its trainer pool status."""
    profiles = {}
    revision = 0
    path = local_path(root) / 'profile' / 'chrono-genesis-island-preferences' / 'jc-expanded-pool-v1.json'
    try:
        saved = object_json(bounded_bytes(path, 16 * 1024))
    except FileNotFoundError:
        pass
    else:
        if (set(saved) != {'revision', 'profiles'} or type(saved['revision']) is not int
                or saved['revision'] < 1 or not isinstance(saved['profiles'], dict)):
            raise ValueError('Invalid card pool preferences')
        revision, profiles = saved['revision'], saved['profiles']
    rows = {}
    for rel in _POOL_FILES:
        file = REPO / rel
        if not file.is_file():
            continue
        try:
            cards = json.loads(file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(cards, list):
            continue
        for card in cards:
            if not isinstance(card, dict) or not isinstance(card.get('card_id'), str):
                continue
            for profile in card.get('profiles') or ():
                level = profile.get('level') if isinstance(profile, dict) else None
                if type(level) is not int:
                    continue
                pair = card['card_id'], level
                flags = profiles.get(f'{pair[0]}@{level}', [pair not in _POOL_DEFAULT_DISABLED, False])
                if not isinstance(flags, list) or len(flags) != 2 or any(type(flag) is not bool for flag in flags):
                    raise ValueError(f'Invalid card pool flags for {pair[0]}@{level}')
                enabled, archived = flags
                if pair == _POOL_LOCKED and (not enabled or archived):
                    raise ValueError('Locked card profile changed')
                ctype = str(card.get('type') or '').lower()
                rows[pair] = dict(
                    card_id=pair[0], level=level, name=str(card.get('name') or pair[0]),
                    title=str(card.get('title') or ''), type=ctype, type_label=_CARD_TYPE_LABELS.get(ctype, ''),
                    rarity=str(card.get('rarity') or ''), locked=pair == _POOL_LOCKED,
                    status='active' if enabled and not archived else 'archived' if archived else 'disabled')
    order = {k: i for i, k in enumerate(('speed', 'stamina', 'power', 'guts', 'wisdom', 'friend', 'group'))}
    cards = sorted(rows.values(), key=lambda r: (r['status'] != 'active', order.get(r['type'], 99), r['name'], -r['level']))
    return dict(revision=revision, total=len(cards),
                active_count=sum(r['status'] == 'active' for r in cards), cards=cards)


def _format_card_label(card_id, level):
    info = _card_label_map().get(card_id)
    if info is None:
        return f'{card_id} Lv{level}'
    name, tag = info
    return f'{name} [{tag}] Lv{level}' if tag else f'{name} Lv{level}'


def selected_card_selections(decks):
    observed, counts = 0, Counter()
    for deck in decks:
        if not isinstance(deck, list) or not deck:
            continue
        pairs = set()
        valid = True
        for slot in deck:
            if (not isinstance(slot, (list, tuple)) or len(slot) != 2 or
                    not isinstance(slot[0], str) or not slot[0].strip() or
                    type(slot[1]) is not int or slot[1] <= 0):
                valid = False
                break
            pairs.add((slot[0].strip(), slot[1]))
        if not valid or not pairs:
            continue
        observed += 1
        counts.update(pairs)
    return dict(
        observed_count=observed,
        items=[
            dict(name=_format_card_label(cid, lv), card_id=cid, level=lv, count=cnt)
            for (cid, lv), cnt in sorted(counts.items(), key=lambda kv: (-kv[1], _format_card_label(*kv[0])))
        ],
    )


def _norm_skill_key(name):
    return unicodedata.normalize('NFKC', name).replace('◯', '○').strip()


@lru_cache(maxsize=1)
def _skill_zh_map():
    """Return (name_map, canonical_fn) prioritizing official Taiwan (台服) skill names."""
    mapping = {}
    override = os.environ.get('UMA_TW_ROOT')
    roots = (Path(override),) if override else REPO.parents
    for root in roots:
        skills_path = root / 'data' / 'skills.json'
        if not skills_path.is_file():
            continue
        for row in json.loads(skills_path.read_text(encoding='utf-8')):
            name = row.get('name_zh_tw')
            if type(row.get('id')) is int and isinstance(name, str) and name.strip():
                mapping[str(row['id'])] = name.strip()
        break
    canonical_fn = lambda s: s
    prices_path = REPO / 'skill_prices.py'
    if prices_path.is_file():
        try:
            spec = importlib.util.spec_from_file_location('_dashboard_skill_prices', prices_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                canonical_fn = getattr(mod, 'canonical_skill_name', canonical_fn)

                def _register(alias, target):
                    if not isinstance(alias, str) or not alias.strip():
                        return
                    mapping.setdefault(alias, target)
                    mapping.setdefault(_norm_skill_key(alias), target)
                    canon = canonical_fn(alias)
                    if isinstance(canon, str) and canon.strip():
                        mapping.setdefault(canon, target)
                        mapping.setdefault(_norm_skill_key(canon), target)

                for row in getattr(mod, 'BWIKI_ROWS', ()):
                    if len(row) < 4:
                        continue
                    tw, simp = row[2], row[3]
                    if not isinstance(tw, str) or not tw.strip():
                        continue
                    tw = tw.strip()
                    for alias in (tw, simp):
                        _register(alias, tw)
                for _, jp, tw in getattr(mod, 'BWIKI_JP_ROWS', ()):
                    if not isinstance(tw, str) or not tw.strip():
                        continue
                    tw = tw.strip()
                    for alias in (jp, tw):
                        _register(alias, tw)
        except Exception:
            pass

    zh_path = REPO / 'practice_room' / 'presentation' / 'zh_cn.json'
    if zh_path.is_file():
        try:
            zh_data = json.loads(zh_path.read_text(encoding='utf-8'))
            skill_kinds = frozenset(('skill_content', 'skill_numeric', 'skill_numeric_source_name', 'skill_source_key'))
            for row in zh_data.get('entries', ()):
                if not isinstance(row, dict) or row.get('kind') not in skill_kinds:
                    continue
                orig, tr = row.get('original'), row.get('zh_cn')
                if isinstance(orig, str) and orig.strip() and isinstance(tr, str) and tr.strip():
                    mapping.setdefault(orig, tr)
                    mapping.setdefault(_norm_skill_key(orig), tr)
        except (OSError, ValueError, TypeError):
            pass
    return mapping, canonical_fn


def _translate_skill_name(name):
    if not isinstance(name, str) or not name.strip():
        return name
    mapping, canonical_fn = _skill_zh_map()
    candidates = [name, _norm_skill_key(name)]
    try:
        canon = canonical_fn(name)
        if isinstance(canon, str) and canon:
            candidates.append(canon)
            candidates.append(_norm_skill_key(canon))
    except Exception:
        pass
    if '（' in name:
        head = name.split('（', 1)[0].strip()
        if head:
            candidates.append(head)
            candidates.append(_norm_skill_key(head))
    for key in candidates:
        hit = mapping.get(key)
        if hit:
            return hit
    return name


def _localize_skill_purchases(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('items'), list):
        return payload
    counts = Counter()
    for item in payload['items']:
        if not isinstance(item, dict):
            continue
        nm, cnt = item.get('name'), item.get('count')
        if isinstance(nm, str) and nm.strip() and type(cnt) is int and cnt > 0:
            counts[_translate_skill_name(nm)] += cnt
    return dict(
        payload,
        items=[dict(name=nm, count=cnt) for nm, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))],
    )


def _localize_cohort(cohort):
    if isinstance(cohort, dict) and isinstance(cohort.get('skill_purchases'), dict):
        return dict(cohort, skill_purchases=_localize_skill_purchases(cohort['skill_purchases']))
    return cohort


def selected_purchases(entries):
    observed, purchases = 0, Counter()
    for path, digest in entries:
        try:
            names = episode_purchases(path, digest)
        except (OSError, ValueError, TypeError, EOFError, OverflowError, RecursionError, zlib.error):
            # Unknown history is excluded; a verified empty trace still counts.
            continue
        observed += 1
        purchases.update(_translate_skill_name(name) for name in names)
    return dict(observed_count=observed,
                items=[dict(name=name, count=count) for name, count in
                       sorted(purchases.items(), key=lambda item: (-item[1], item[0]))])


def cohort_stats(total, attributes=(), skills=(), partial=0):
    return dict(count=len(attributes), total=total,
                skill_purchases=dict(observed_count=0, items=[]),
                card_selections=dict(observed_count=0, items=[]),
                averages={key: fmean(values) for key, values in zip(DIMENSIONS, zip(*attributes))}
                if attributes else dict.fromkeys(DIMENSIONS),
                skill_score=dict(count=len(skills), mean=fmean(skills) if skills else None, partial_count=partial))


def score_number(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def finished_career_mean(terminal):
    mean = terminal.get('mean_raw_seconds')
    samples = terminal.get('samples')
    if not score_number(mean) or mean == 0 or not isinstance(samples, list) or len(samples) != 36:
        return None
    times = [sample.get('raw_seconds') if isinstance(sample, dict) else None for sample in samples]
    if any(not score_number(seconds) or seconds == 0 for seconds in times):
        return None
    if math.isclose(fmean(times), mean, rel_tol=0, abs_tol=1e-8):
        return mean
    return None


def collection_stats(directory, collection, limit, *, fastest_third=False, training_same_race=False, include_purchases=True):
    episodes = collection['episodes']
    if collection.get('directory') != directory.name or not isinstance(episodes, list) or len(episodes) > limit:
        raise ValueError(f'Invalid committed {directory.name} collection')
    attributes, skills, eligible = [], [], []
    same_race = fastest_third and training_same_race
    if same_race and (directory.name != 'batch-0001' or collection.get('head_to_head') is not True):
        raise ValueError('Preferred training requires the batch-0001 same-race collection')
    partial = 0
    for index, entry in enumerate(episodes):
        name = f'episode-{index:04d}.json.gz'
        if entry['path'] != name:
            raise ValueError(f'Invalid episode path in {directory.name}')
        content = verified_bytes(directory / name, entry['sha256'], EPISODE_LIMIT)
        fields = episode_fields(content)
        terminal = fields['terminal']
        deck = fields.get('deck')
        if terminal.get('status') != 'ok':
            continue
        history = directory / name, entry['sha256']
        stats = skill = None
        display = terminal.get('display_stats')
        if isinstance(display, dict) and all(score_number(display.get(key)) for key in DIMENSIONS):
            stats = tuple(display[key] for key in DIMENSIONS)
            attributes.append(stats)
        evidence = terminal.get('cultivation_score_evidence')
        if isinstance(evidence, dict) and evidence.get('status') == 'exported' and score_number(evidence.get('known_skill')):
            skill = evidence['known_skill']
            skills.append(skill)
            partial += evidence.get('score_unknown') is True or terminal.get('score_unknown') is True
        if fastest_third and not any(row.get('cached') is True for row in (collection, entry, terminal)):
            mean = finished_career_mean(terminal)
            if mean is not None:
                rank = mean
                if same_race:
                    # Use saved player then rival, exactly as the training score;
                    # verified no-rival terminal means remain an eligibility gate.
                    rank = verified_training_pair(entry, fields.get('head_to_head'))
                eligible.append((rank, stats, skill, history, deck))

    if not fastest_third:
        return cohort_stats(len(episodes), attributes, skills, partial)
    selected_count = (len(eligible) + 2) // 3
    # Stable manifest order breaks exact ties, including equal same-race pairs.
    eligible.sort(key=lambda career: career[0])
    selected = eligible[:selected_count]
    selected_attributes = [stats for _, stats, _, _, _ in selected if stats is not None]
    selected_skills = [skill for _, _, skill, _, _ in selected if skill is not None]
    result = cohort_stats(len(episodes), selected_attributes, selected_skills, partial)
    if include_purchases:
        result['skill_purchases'] = selected_purchases([history for _, _, _, history, _ in selected])
    result['card_selections'] = selected_card_selections([deck for _, _, _, _, deck in selected])
    result['count'] = len(attributes)
    result['skill_score'].update(count=len(skills), selected_count=len(selected_skills))
    result['selection'] = dict(scope='fastest_third', selected_count=selected_count, eligible_count=len(eligible))
    return result


def timing_seconds(value):
    if type(value) not in (int, float):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if 0 <= seconds < math.inf else None


def projected_seconds(source, fields, *, scale=1):
    if not isinstance(source, dict):
        return {}
    return {phase: seconds / scale for phase, key in fields.items()
            if (seconds := timing_seconds(source.get(key))) is not None}


@lru_cache(maxsize=4)
def timing_receipt(path, digest, _key):
    return object_json(verified_bytes(path, digest, JSON_LIMIT))


@lru_cache(maxsize=4)
def trainer_receipt_timing(path, digest, _key):
    trainer = object_json(verified_bytes(path, digest, JSON_LIMIT))
    if trainer.get('schema') != 'jc-ppo256-finetune/v2' or trainer.get('status') != 'completed':
        raise ValueError('Timing requires a completed trainer report')
    values = projected_seconds(trainer.get('phase_timing'), RUN_TIMINGS)
    batches = trainer.get('batches')
    if isinstance(batches, list) and len(batches) == 1 and isinstance(batches[0], dict):
        batch = batches[0].get('phase_timing')
        if isinstance(batch, dict):
            values.update(projected_seconds(batch, BATCH_TIMINGS))
            values.update(projected_seconds(batch.get('ppo_backend'), BACKEND_TIMINGS, scale=10**9))
            checkpoint = batch.get('checkpoint')
            if isinstance(checkpoint, dict):
                values.update(projected_seconds(checkpoint, {'checkpoint_serialize': 'serialize_and_seal_seconds'}))
                readback = timing_seconds(checkpoint.get('file_readback_seconds'))
                roundtrip = timing_seconds(checkpoint.get('loader_roundtrip_seconds'))
                if readback is not None and roundtrip is not None and math.isfinite(readback + roundtrip):
                    values['checkpoint_verify'] = readback + roundtrip
    return values


def timing_file_key(path):
    info = ordinary(path)
    if info.st_nlink != 1:
        raise ValueError('Committed timing requires an unshared receipt file')
    return file_key(info)


def committed_timing(root, path, digest, key, completed):
    if timing_file_key(path) != key:
        raise ValueError('Round report changed during the timing read')
    report = cached_round_report(path, digest, key, completed)
    if 'trainer_success' not in report:
        return {}
    record = report['trainer_success']
    success_path = local_path(record['path'])
    if (success_path.parent.parent.resolve(strict=True) != (root / 'work').resolve(strict=True) or success_path.name != 'trainer-success.json' or
            not success_path.parent.name.startswith(f'round-{completed:06d}-train-') or
            not path.parent.name.startswith(f'round-{completed:06d}-evaluate-')):
        raise ValueError('Invalid committed timing trainer-success pointer')
    success = timing_receipt(success_path, record['sha256'], timing_file_key(success_path))
    trainer_ref = success['report']
    trainer_path = success_path.parent / 'train' / 'report.json'
    if type(success.get('exit_code')) is not int or success['exit_code'] != 0 or local_path(trainer_ref['path']) != trainer_path:
        raise ValueError('Invalid committed timing trainer report pointer')
    values = dict(trainer_receipt_timing(trainer_path, trainer_ref['sha256'], timing_file_key(trainer_path)))
    # Older receipts retain their existing group timings even when no detailed trainer timings were written.
    receipts = report.get('group_time')
    if isinstance(receipts, list):
        for receipt in receipts:
            if not isinstance(receipt, dict) or receipt.get('cached') is True:
                continue
            group, seconds = receipt.get('group'), timing_seconds(receipt.get('wall_seconds'))
            if isinstance(group, str) and group in TIMED_GROUPS and group != 'train' and seconds is not None:
                values[group.replace('-', '_')] = seconds
    values.update(projected_seconds(report, {'round_total': 'orchestrator_wall_seconds'}))
    return values


def _trainer_rollout(root, report):
    success_ref = report['trainer_success']
    success_path = local_path(success_ref['path'])
    if success_path.parent.parent.resolve(strict=True) != (root / 'work').resolve(strict=True) or success_path.name != 'trainer-success.json':
        raise ValueError('Invalid trainer-success pointer')
    success = object_json(verified_bytes(success_path, success_ref['sha256'], JSON_LIMIT))
    trainer_ref = success['report']
    trainer_path = success_path.parent / 'train' / 'report.json'
    if type(success.get('exit_code')) is not int or success['exit_code'] != 0 or local_path(trainer_ref['path']) != trainer_path:
        raise ValueError('Invalid successful trainer report pointer')
    trainer = object_json(verified_bytes(trainer_path, trainer_ref['sha256'], JSON_LIMIT))
    if trainer.get('schema') != 'jc-ppo256-finetune/v2' or trainer.get('status') != 'completed':
        raise ValueError('Trainer report does not record a completed training batch')
    return trainer_path.parent / 'batch-0001', trainer['batches'][0]['rollout']


def _report_card_selections(root, report):
    batch_dir, rollout = _trainer_rollout(root, report)
    if not (batch_dir / 'episode-0000.json.gz').is_file():
        return None
    stats = collection_stats(batch_dir, rollout, TRAINING_BATCH_LIMIT, fastest_third=True,
                             training_same_race=report.get('score_source') == 'train_preferred_third',
                             include_purchases=False)
    return stats.get('card_selections')


def committed_cohorts(root, path, digest, completed, *, fastest_third=False):
    report = read_round_report(path, digest, completed)
    if (fastest_third and report.get('current') is None and
            valid_train_cohort(report.get('train_cohort'), reported_training_point(report))):
        train = _localize_cohort(dict(report['train_cohort']))
        if not train.get('card_selections'):
            try:
                cards = _report_card_selections(root, report)
            except PREFERRED_STATS_ERRORS:
                cards = None
            if cards and cards.get('observed_count', 0) > 0:
                train['card_selections'] = cards
        return dict(train=train, evaluation=empty_selected_cohorts()['evaluation'])
    batch_dir, rollout = _trainer_rollout(root, report)
    train = collection_stats(batch_dir, rollout,
                             TRAINING_BATCH_LIMIT, fastest_third=fastest_third,
                             training_same_race=report.get('score_source') == 'train_preferred_third')
    current = report['current']
    if (report.get('score_source') == 'train_preferred_third' and
            (current is None or isinstance(current, dict) and current.get('collection', 'missing') is None)):
        # This report deliberately ran no holdout. Preserve the training cohort
        # and history; an absent exam is not a failed preferred-data snapshot.
        evaluation = empty_selected_cohorts()['evaluation'] if fastest_third else cohort_stats(0)
    else:
        if not isinstance(current, dict) or not isinstance(current.get('collection'), dict):
            raise ValueError('Missing evaluation collection without an explicit training-preferred no-holdout report')
        evaluation = collection_stats(path.parent / 'current', current['collection'],
                                      2000, fastest_third=fastest_third)
    return dict(train=train, evaluation=evaluation)


class Dashboard:
    def __init__(self, root, assets=HERE, *, work_base=WORK_BASE, launcher=LAUNCHER, runtime=RUNTIME,
                 runtime_sha=RUNTIME_SHA):
        self.root = local_path(root)
        if resume_problem(self.root):
            raise ValueError(resume_problem(self.root))
        ordinary(self.root, directory=True)
        self.assets = local_path(assets)
        self.launcher = local_path(launcher)
        self.runtime = local_path(runtime)
        self.runtime_sha = runtime_sha or runtime_digest(self.runtime, file_key(ordinary(self.runtime)))
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.stats_cache = None
        self.stats_worker = None
        self.children = {}
        self.latest_log = None
        self.launch_error = None

    def capabilities(self, config):
        try:
            if Path(config.get('runtime', self.runtime)).resolve() != self.runtime:
                raise ValueError('Configured runtime differs from the canonical runtime')
            pin = config.get('runtime_sha256', self.runtime_sha)
            if pin != self.runtime_sha or runtime_digest(self.runtime, file_key(ordinary(self.runtime))) != pin:
                raise ValueError('Canonical runtime SHA-256 is unavailable or differs')
            flags = cli_flags(self.launcher, file_key(ordinary(self.launcher)))
            return flags, None
        except (OSError, SyntaxError, TypeError, ValueError) as exc:
            return frozenset(), f'Launcher unavailable: {exc}'

    def performance_profile(self, state, content, markers, flags, report, *, report_missing=False):
        try:
            config = state['config']
            if config.get('race_objective') != TRIAL_OBJECTIVE:
                raise ValueError('Unexpected training objective')
            if Path(config['runtime']).resolve() != self.runtime or config['runtime_sha256'] != self.runtime_sha:
                raise ValueError('Runtime differs from the pinned training interpreter')
            if not re.fullmatch(r'cuda(?::[0-9]+)?|torch-cpu', config['update_device']):
                raise ValueError('Unexpected accelerator')
            for key in ('update_blas_threads', 'gpu_option_batch'):
                _, minimum, maximum = OPTIONS[key]
                value = config.get(key)
                if type(value) is not int or not minimum <= value <= maximum:
                    raise ValueError(f'Trial {key} must be an integer in {minimum}..{maximum}')
            optimizer = config.get('optimizer_overrides')
            if not isinstance(optimizer, dict):
                raise ValueError('Trial optimizer_overrides must be an object')
            for key in ('ppo_batch_size', 'ppo_epochs'):
                _, minimum, maximum = OPTIONS[key]
                value = optimizer.get(key.removeprefix('ppo_'))
                if type(value) is not int or not minimum <= value <= maximum:
                    raise ValueError(f'Trial {key} must be an integer in {minimum}..{maximum}')
            if config['episodes_per_batch'] < 3:
                raise ValueError('Trial best-of-three requires at least three careers')
            completed = state['rounds_completed']
            if completed == 0:
                pending = state.get('pending')
                status = state.get('status')
                if state.get('report') is not None:
                    raise ValueError('Round-zero trial must not have a committed report')
                if status in ('ready', 'paused') and pending is None:
                    pass
                elif status in ('ready', 'idle', 'paused', 'failed') and pending is not None:
                    self.validate_trained_resume(state)
                elif (status == 'running' and isinstance(pending, dict) and
                      type(pending.get('round')) is int and pending.get('round') == 1 and
                      isinstance(pending.get('phase'), str)):
                    pass
                else:
                    raise ValueError('Round-zero trial must be ready/paused or running with a valid pending round')
            elif report is None:
                if (not report_missing or self.launcher != self.root.parent / 'dashboard-system.py'
                        or state.get('pending') is not None or config.get('train_preferred_score') is not True):
                    raise ValueError('Committed trial round is missing its verified report')
                parent = state['current']
                if not re.fullmatch(r'[a-f0-9]{64}', parent['sha256']):
                    raise ValueError('Invalid current checkpoint digest')
                ordinary(local_path(parent['path']))
            detail = ('第 620 轮来自现场模型和 Adam 的恢复导入，第 621 轮将从该状态开始。'
                      if completed == 620 else '训练配置可用，已核对运行时摘要。')
            return dict(status='active', continuous=True, detail=detail)
        except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
            return dict(status='unavailable', detail=f'训练配置不可用： {exc}')

    def validate_trained_resume(self, state):
        """Admit only a sealed completed attempt; launcher verifies its full contents.

        In particular, never admit the launcher's fallback to a new training attempt
        when the success receipt is absent. Keep this check bounded for status polls.
        """
        pending, config = state['pending'], state['config']
        if not isinstance(pending, dict) or pending.get('phase') != 'trained':
            raise ValueError('Resume requires a committed boundary or a verified trained pending round')
        start, end = pending.get('seed_start'), pending.get('seed_end')
        reserved_start, reserved_end = config.get('train_seed_start'), config.get('train_seed_end')
        if (type(pending.get('round')) is not int or pending['round'] != state['rounds_completed'] + 1 or
                type(start) is not int or type(end) is not int or
                type(reserved_start) is not int or type(reserved_end) is not int or
                not 0 <= reserved_start <= start < end <= reserved_end <= 2**32 or
                start != state['next_seed'] or end != start + config['episodes_per_batch']):
            raise ValueError('Trained pending round or seed range differs from the saved state')
        if not isinstance(pending.get('parent'), dict) or pending['parent'] != state.get('current'):
            raise ValueError('Trained pending parent differs from the committed current model')
        if not isinstance(pending.get('release'), dict) or pending['release'] != state.get('release'):
            raise ValueError('Trained pending release differs from the committed trial release')
        release = pending['release']
        if (not isinstance(release.get('descriptor_path'), str) or
                not isinstance(release.get('descriptor_sha256'), str) or
                not re.fullmatch(r'[a-f0-9]{64}', release['descriptor_sha256'])):
            raise ValueError('Trained pending release requires a descriptor path and valid SHA-256 pin')
        ordinary(local_path(release['descriptor_path']))
        attempt = local_path(pending.get('attempt'))
        if (attempt.parent != self.root / 'work' or
                not attempt.name.startswith(f'round-{pending["round"]:06d}-train-')):
            raise ValueError('Trained pending attempt is outside its round training directory')
        ordinary(attempt, directory=True)

        def record_path(record, expected=None):
            if (not isinstance(record, dict) or not isinstance(record.get('path'), str) or
                    not isinstance(record.get('sha256'), str) or
                    not re.fullmatch(r'[a-f0-9]{64}', record['sha256'])):
                raise ValueError('Trained recovery requires artifact paths and valid SHA-256 pins')
            path = local_path(record['path'])
            if expected is not None and path != expected:
                raise ValueError('Trained recovery artifact path differs from its saved attempt')
            ordinary(path)
            return path

        parent = record_path(pending['parent'])
        if parent == REPO / 'seed' / 'room256-seed.npz':
            if (state['rounds_completed'] != 0 or pending['parent']['sha256'] != TRIAL_SEED_SHA or
                    runtime_digest(parent, file_key(ordinary(parent))) != TRIAL_SEED_SHA):
                raise ValueError('The fixed trial seed parent requires round zero and its pinned SHA-256')
        elif parent.parent.parent.parent != self.root / 'work' or parent.name != 'checkpoint.npz':
            raise ValueError('Trained pending parent is outside the committed work directory')
        trained = pending.get('trained')
        success = record_path(trained, attempt / 'trainer-success.json')
        sealed = object_json(verified_bytes(success, trained['sha256'], 64 * 1024))
        if type(sealed.get('exit_code')) is not int or sealed['exit_code'] != 0:
            raise ValueError('Trained recovery requires a successful trainer exit receipt')
        for key, name in (('checkpoint', 'checkpoint.npz'), ('report', 'report.json'), ('freeze', 'freeze.json')):
            record_path(sealed.get(key), attempt / 'train' / name)
        # The training launcher verifies the saved artifacts before reuse.

    def collect_children(self):
        for command, (child, log) in list(self.children.items()):
            code = child.poll()
            if code is None:
                continue
            del self.children[command]
            if code:
                self.launch_error = f'{command} launcher exited {code}'
                try:
                    lines = tail(log)
                    if lines:
                        self.launch_error += f': {lines[-1]}'
                except (OSError, ValueError):
                    pass

    def card_pool_response(self):
        try:
            return 200, card_pool(self.root)
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            return 503, {'ok': False, 'error': str(exc)}

    def status(self):
        with self.lock:
            return self.snapshot()[0]

    def stats(self, *, state=None, publish_preview=None):
        try:
            if state is None:
                state = read_json(self.root / 'state.json')
            imported = imported_boundary(self.root, state)
            if imported is not None:
                history = resident_curve_points(imported['resident_curve'], 1, 620)
                cohorts = empty_selected_cohorts()
                pinned = imported['resident_progress']
                if pinned['path'] != str(self.root / 'import/resident-progress-through-r620.json'):
                    raise ValueError('Unexpected resident progress path')
                progress = object_json(verified_bytes(Path(pinned['path']), pinned['sha256'], JSON_LIMIT))
                cohort = progress['latest_cohort']
                if (cohort['round'] != 620 or history[-1]['round'] != 620 or
                        not valid_train_cohort(cohort['train'], history[-1])):
                    raise ValueError('Invalid imported resident cohort')
                cohorts['train'] = _localize_cohort(cohort['train'])
                return dict(status='ok', round=620, cohorts=cohorts, race_history=history)
            history_cache = self.assets / RACE_CACHE_FILE if publish_preview is not None else None
            return preferred_snapshot(self.root, state=state, publish_preview=publish_preview,
                                      history_cache=history_cache)
        except PREFERRED_STATS_ERRORS as exc:
            return dict(status='unavailable', round=None, cohorts=empty_selected_cohorts(),
                        race_history=[], error=str(exc))

    def _collect_stats(self, key, state):
        def publish(result):
            with self.stats_lock:
                self.stats_cache = key, result, time.monotonic()

        try:
            publish(self.stats(state=state, publish_preview=publish))
        finally:
            with self.stats_lock:
                self.stats_worker = None

    def poll_stats(self):
        stats = with_chart_history(self._poll_stats(), self.assets.parent / CHART_FILE)
        try:
            state = read_json(self.root / 'state.json')
            if stats.get('round') == state['rounds_completed']:
                committed = state['rounds_completed']
                selection = (stats.get('cohorts') or {}).get('train', {}).get('selection', {})
                stats = dict(stats, committed_round=committed,
                             cohort_round=committed if selection.get('selected_count') else None)
                committed_cards = (stats.get('cohorts') or {}).get('train', {}).get('card_selections')
                details = {}
                _, points = resident_progress(self.root, state, details=details)
                if points:
                    latest = points[-1]['round']
                    train = _localize_cohort(details.get('train'))
                    if (isinstance(train, dict) and not train.get('card_selections') and
                            isinstance(committed_cards, dict) and committed_cards.get('observed_count', 0) > 0):
                        train = dict(train, card_selections=dict(committed_cards, source_round=committed))
                    stats = dict(stats, round=latest, committed_round=state['rounds_completed'],
                                 cohort_round=latest if train is not None else None, provisional=True,
                                 cohorts=dict(train=train, evaluation=empty_selected_cohorts()['evaluation']),
                                 race_history=[*stats.get('race_history', []), *points])
                    if train is None:
                        stats.update(status='partial', error=f'第 {latest} 轮没有留存优选马匹统计')
                    elif stats.get('status') == 'unavailable':
                        stats['status'] = 'partial'
        except PREFERRED_STATS_ERRORS:
            pass
        return stats

    def _poll_stats(self):
        # Keep the cold history scan alive across HTTP requests.
        try:
            state = read_json(self.root / 'state.json')
            completed = state['rounds_completed']
            if state.get('schema') != SCHEMA or type(completed) is not int or completed < 0:
                raise ValueError('Invalid committed training state')
            if completed == 0:
                return self.stats(state=state)
            key = completed, state['report']
        except PREFERRED_STATS_ERRORS as exc:
            return dict(status='unavailable', round=None, cohorts=empty_selected_cohorts(),
                        race_history=[], error=str(exc))

        with self.stats_lock:
            cached = None
            if self.stats_cache is not None and self.stats_cache[0] == key:
                _, cached, timestamp = self.stats_cache
                if (cached['status'] == 'ok' or self.stats_worker is not None or
                        cached['status'] != 'loading' and time.monotonic() - timestamp < 15):
                    return cached
            if self.stats_worker is None:
                worker = threading.Thread(target=self._collect_stats, args=(key, state),
                                          name='dashboard-stats', daemon=True)
                worker.start()
                self.stats_worker = worker
        return cached if cached is not None else dict(status='loading', round=completed)

    def snapshot(self):
        self.collect_children()
        canonical_root = True
        view = dict(status='unavailable', phase='unavailable', phase_detail=None, round=None,
                    rounds_completed=None, next_seed=None, workers=None, episodes_per_batch=None,
                    update_device=None, update_blas_threads=None, gpu_option_batch=None,
                    ppo_batch_size=None, ppo_epochs=None,
                    race_objective=None, pause_requested=False, sampled=None, total=None,
                    log_lines=[],
                    report=None, head_to_head=None, last_error=self.launch_error, live_timing=None, committed_timing=None,
                    controls={'pause': False, 'resume': False, 'resume_settings': False}, control_reason=None,
                    performance_profile=dict(status='unavailable') if canonical_root else None)
        flags = frozenset()
        try:
            state_file = self.root / 'state.json'
            state_info = ordinary(state_file)
            content = bounded_bytes(state_file, JSON_LIMIT)
            state = object_json(content)
            if state.get('schema') != SCHEMA:
                raise ValueError('Unexpected training state schema')
            config = state['config']
            if config.get('trial_root') != str(self.root):
                raise ValueError('Run room.py prepare for this session first')
            status, completed, next_seed = (state[key] for key in ('status', 'rounds_completed', 'next_seed'))
            workers, total, device = (config[key] for key in ('workers', 'episodes_per_batch', 'update_device'))
            if (not isinstance(status, str) or type(completed) is not int or completed < 0 or
                    type(next_seed) is not int or not count(workers, OPTIONS["workers"][2]) or not count(total, TRAINING_BATCH_LIMIT) or workers > total or
                    not isinstance(device, str)):
                raise ValueError('Invalid training-state counters or configuration')
            pending = state['pending']
            phase = status
            if pending is not None:
                if (not isinstance(pending, dict) or type(pending.get('round')) is not int or
                        pending['round'] != completed + 1 or
                        not isinstance(pending.get('phase'), str)):
                    raise ValueError('Invalid pending round')
                phase = pending['phase']
                view['live_timing'] = dict(round=pending['round'], phase_seconds={}, source='attempt', completed=False)
            view.update(status=status, phase=phase, round=pending['round'] if pending else completed,
                        rounds_completed=completed, next_seed=next_seed, workers=workers, episodes_per_batch=total,
                        update_device=device, update_blas_threads=config.get('update_blas_threads'),
                        gpu_option_batch=config.get('gpu_option_batch'), sampled=0 if pending else None, total=total,
                        last_error=self.launch_error or state.get('last_error'))
            progress_details = {}
            collecting, points = resident_progress(self.root, state, details=progress_details)
            if points:
                view['latest_preferred'] = points[-1]
            if points or collecting is not None:
                view['resident_completed'] = completed + len(points)
                view['round'] = collecting if collecting is not None else view['resident_completed']
                if collecting is not None:
                    view.update(resident_sampling(collecting, total, workers, self.latest_log))
                    if view.get('live_timing'):
                        elapsed = time.time() - ordinary(self.root / 'resident-progress.json').st_mtime
                        if elapsed >= 0:
                            view['live_timing']['elapsed_seconds'] = elapsed
                else:
                    view.update(phase='training_finalize', sampled=total)
            optimizer = config.get('optimizer_overrides')
            if isinstance(optimizer, dict):
                view.update(ppo_batch_size=optimizer.get('batch_size'), ppo_epochs=optimizer.get('epochs'))
            objective = config.get('race_objective')
            if isinstance(objective, str):
                view['race_objective'] = objective
            markers = set()
            for marker in PAUSE_MARKERS:
                try:
                    info = ordinary(self.root / marker)
                except FileNotFoundError:
                    continue
                markers.add(marker)
                if marker == 'PAUSE' and info.st_size:
                    raise ValueError('PAUSE must be an empty regular file')
            view['pause_requested'] = bool(markers) or state.get('pause_requested') is True or 'pause' in self.children
            if pending and pending.get('attempt') is not None:
                attempt = local_path(pending['attempt'])
                if attempt.parent != self.root / 'work':
                    raise ValueError('Pending attempt is outside the training work directory')
                attempt_info = ordinary(attempt, directory=True)
                if (attempt.name.startswith(f'round-{pending["round"]:06d}-train-') and
                        file_key(state_info) == file_key(ordinary(state_file))):
                    view['live_timing']['phase_seconds'] = attempt_timing(
                        attempt, state_info, owns_resume='resume' in self.children)
                    born = creation_time(attempt_info)
                    if born is None and sys.platform.startswith('linux'):
                        born = linux_birth_time(attempt, attempt_info.st_ino)
                    if status == 'running' and born is not None:
                        elapsed = timing_seconds(time.time() - born)
                        if elapsed is not None:
                            view['live_timing']['elapsed_seconds'] = elapsed
                            view['round_elapsed_seconds'] = elapsed
                observed_phase = phase if status == 'running' else status
                phase, detail, sampled, lines = sampling(attempt, pending, total, device, observed_phase)
                view.update(phase=phase, phase_detail=detail, sampled=sampled, log_lines=lines)

            parent = (pending or {}).get('parent') or state['current']
            if pending is None and state.get('compact_transition') is not None:
                migration = state['compact_transition']
                parent = object_json(verified_bytes(local_path(migration['path']), migration['sha256'],
                                                    JSON_LIMIT))['checkpoint']
            parent_path = local_path(parent['path'])
            flags, reason = self.capabilities(config)
            pause_cli = {'--root', '--pause'} <= flags
            resume_cli = {'--root', '--run', '--resume', '--continuous'} <= flags
            view['controls']['pause'] = status == 'running' and not view['pause_requested'] and pause_cli
            recovery = False
            recovery_reason = None
            if pending is not None and status in ('paused', 'ready', 'idle', 'failed'):
                try:
                    self.validate_trained_resume(state)
                    recovery = True
                except (OSError, TypeError, KeyError, ValueError, RecursionError) as exc:
                    recovery_reason = f'Trained pending recovery unavailable: {exc}'
            # STOP is permanent. PAUSE may be cleared by the launcher only on an
            # explicit Resume, including a failed but sealed completed attempt.
            boundary = status in ('paused', 'ready', 'idle', 'failed') and pending is None
            low_disk_boundary = status == 'low_disk' and pending is None
            resume_boundary = boundary or low_disk_boundary
            view['controls']['resume'] = ((resume_boundary or recovery)
                                          and 'STOP' not in markers and not self.children and resume_cli
                                          and (recovery or status == 'paused' or not view['pause_requested']))
            if view['controls']['resume']:
                reason = resume_problem(self.root)
                if reason:
                    view['controls']['resume'] = False
            view['controls']['resume_settings'] = boundary and view['controls']['resume']
            view['control_reason'] = ('The existing STOP marker is permanent under the launcher contract.'
                                      if 'STOP' in markers else reason) or (
                'The canonical launcher does not expose the requested pause/resume interface.'
                if not (pause_cli and resume_cli) else None)
            if not view['controls']['resume']:
                view['control_reason'] = view['control_reason'] or (
                    'A dashboard launcher child is still active; wait for it to exit.' if self.children else
                    recovery_reason or
                    ('Resume requires a committed boundary or a verified trained pending round.' if pending is not None else
                     'A pause request must reach a paused boundary before Resume.' if view['pause_requested'] else
                     f'Resume is unavailable while training status is {status}.'))
        except (OSError, TypeError, KeyError, ValueError, RecursionError) as exc:
            view['last_error'] = f'Training state: {exc}'
            if canonical_root:
                view['performance_profile']['detail'] = view['last_error']
                view['control_reason'] = view['last_error']
            return view, flags

        try:
            view['policy_width'] = checkpoint_width(parent_path, file_key(ordinary(parent_path)))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            pass
        view['head_to_head'] = state.get('head_to_head')
        if (isinstance(view['head_to_head'], dict) and
                view['head_to_head'].get('source') == 'training_preferred_same_race'):
            view['head_to_head'] = without_expected_best_of_three(view['head_to_head'])
        report_missing = False
        if completed == 620:
            view['head_to_head'] = None
            try:
                imported = imported_boundary(self.root, state)
                view['report'] = dict(schema=imported['schema'], round=620, origin_published_round=604)
                view.setdefault('latest_preferred', resident_curve_points(imported['resident_curve'][-1:], 620, 620)[0])
            except PREFERRED_STATS_ERRORS as exc:
                view['last_error'] = view['last_error'] or f'Recovery import: {exc}'
        elif state.get('report') is not None:
            try:
                path, digest = committed_report_pointer(self.root, state['report'])
                key = file_key(ordinary(path))
                view['report'] = published_report(path, digest, key, completed)
                if view['report'].get('score_source') == 'train_preferred_third':
                    view['head_to_head'] = without_expected_best_of_three(view['head_to_head'])
                current = view['report']['current'] or {}
                match = current.get('head_to_head')
                if not view['head_to_head']:
                    view['head_to_head'] = match
                elif isinstance(view['head_to_head'], dict) and isinstance(match, dict):
                    projected = {key: match[key] for key in (
                        'player_expected_best_of_three_raw_seconds', 'rival_expected_best_of_three_raw_seconds',
                        'expected_best_of_three_gap_seconds', 'scored_careers',
                    ) if key in match}
                    view['head_to_head'] = dict(view['head_to_head'], **projected)
            except FileNotFoundError:
                report_missing = True
            except (OSError, KeyError, AttributeError, TypeError, ValueError, RecursionError) as exc:
                view['last_error'] = view['last_error'] or f'Round report: {exc}'
        if completed != 620 and view['report'] is not None:
            try:
                saved = cached_round_report(path, digest, key, completed)
                if not points and (preferred := reported_training_point(saved)):
                    view['latest_preferred'] = dict(preferred, round=completed)
                values = committed_timing(self.root, path, digest, key, completed)
                if 'resident_curve' in saved:
                    view['resident_timing'] = True
                    values.pop('round_total', None)
                    logs = WORK_BASE / 'session-logs'
                    for log in sorted(logs.glob('sparse-*.log'), reverse=True)[:3]:
                        try:
                            window = resident_window(log, path, key, completed)
                            rows = [r for r in saved['resident_curve'] if window['first'] <= r['round'] < completed]
                            if len(rows) + 1 == window['count']:
                                n = window['count']
                                view['timing_window'] = dict(window, includes_commit=True,
                                    rollout_mean=(sum(r['rollout_seconds'] for r in rows) + values['rollout']) / n,
                                    ppo_mean=(sum(r['ppo_seconds'] for r in rows) + values['ppo_total']) / n)
                            break
                        except PREFERRED_STATS_ERRORS:
                            continue
                if values:
                    view['committed_timing'] = dict(round=completed, phase_seconds=values, source='committed',
                                                    completed=True)
                    if pending is None and not view.get('resident_completed'):
                        view['live_timing'] = view['committed_timing']
            except (OSError, KeyError, AttributeError, TypeError, ValueError, RecursionError) as exc:
                view['timing_error'] = f'Committed timing: {exc}'
        if progress_details.get('timing_window'):
            view['timing_window'] = progress_details['timing_window']
        if canonical_root:
            profile = self.performance_profile(state, content, markers, flags, view['report'],
                                               report_missing=report_missing)
            view['performance_profile'] = profile
            if profile['status'] == 'unavailable':
                view['controls']['resume'] = False
                view['controls']['resume_settings'] = False
                view['control_reason'] = view['control_reason'] or profile['detail']
        if self.latest_log:
            try:
                view['log_lines'] = (view['log_lines'] + tail(self.latest_log)[-10:])[-48:]
            except (OSError, ValueError) as exc:
                view['last_error'] = view['last_error'] or f'Dashboard launcher log: {exc}'
        return view, flags

    def action(self, payload):
        command = payload.get('command')
        if command not in ('pause', 'resume') or payload.keys() - {'command', *OPTIONS}:
            return 400, {'ok': False, 'error': 'Expected pause or resume and supported fields only'}
        options = {key: payload[key] for key in OPTIONS if key in payload}
        if command == 'pause' and options:
            return 400, {'ok': False, 'error': 'Pause does not accept resume settings'}
        for key, value in options.items():
            _, minimum, maximum = OPTIONS[key]
            if type(value) is not int or not minimum <= value <= maximum:
                return 400, {'ok': False, 'error': f'{key} must be an integer in {minimum}..{maximum}'}
        if 'episodes_per_batch' in options and options['episodes_per_batch'] < 3:
            return 400, {'ok': False, 'error': 'Trial best-of-three requires at least three careers'}
        with self.lock:
            view, flags = self.snapshot()
            if ('workers' in options or 'episodes_per_batch' in options) and (
                    view['workers'] is not None and view['episodes_per_batch'] is not None and
                    options.get('workers', view['workers']) > options.get('episodes_per_batch', view['episodes_per_batch'])):
                return 400, {'ok': False, 'error': 'Workers cannot exceed episodes per batch'}
            if not view['controls'][command]:
                return 409, {'ok': False, 'error': view['control_reason'] or f'{command} is unavailable in this state'}
            if options and not view['controls']['resume_settings']:
                return 409, {'ok': False, 'error': 'Changing training settings requires a committed round boundary'}
            if not all(OPTIONS[key][0] in flags for key in options):
                return 409, {'ok': False, 'error': 'Trial launcher lacks this setting'}
            # Preserve the configured venv path. Its resolved binary was checked in capabilities().
            config = read_json(self.root / 'state.json')['config']
            if config.get('trial_root') != str(self.root) or Path(config['runtime']).resolve() != self.runtime:
                return 409, {'ok': False, 'error': 'Session root or configured runtime changed'}
            args = control_command(self.root, command, config['runtime'])
            for key, value in options.items():
                args.extend([OPTIONS[key][0], str(value)])
            try:
                ordinary(self.assets, directory=True)
                log = self.assets / f'dashboard-launcher-{command}-{secrets.token_hex(8)}.log'
                with log.open('xb') as output:
                    child = subprocess.Popen(args, cwd=Path(args[3]).parent, stdin=subprocess.DEVNULL,
                                             stdout=output, stderr=subprocess.STDOUT, shell=False,
                                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.launch_error = f'{command} launcher could not start: {exc}'
                return 503, {'ok': False, 'error': self.launch_error}
            self.children[command] = child, log
            self.latest_log = log
            self.launch_error = None
            return 202, {'ok': True, 'command': command}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, format, *args):
        pass

    def reply(self, status, data, media='application/json'):
        if media == 'application/json':
            data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', media + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {'ok': False, 'error': message})

    def local_host(self):
        if (self.client_address[0] == '127.0.0.1' and
                self.headers.get_all('Host') == [self.server.host]):
            return True
        self.error(403, 'Loopback Host required')
        return False

    def do_GET(self):
        if not self.local_host():
            return
        dashboard = self.server.dashboard
        if self.path == '/api/status':
            self.reply(200, dashboard.status())
            return
        if self.path == '/api/stats':
            self.reply(200, dashboard.poll_stats())
            return
        if self.path == '/api/card-pool':
            self.reply(*dashboard.card_pool_response())
            return
        if self.path not in ASSETS:
            self.error(404, 'Unknown route')
            return
        name, media = ASSETS[self.path]
        try:
            content = bounded_bytes(dashboard.assets / name, 2 * 1024**2)
            if self.path == '/':
                content = content.replace(b'__TRAINING_TOKEN__', dashboard.token.encode('ascii'))
        except (OSError, ValueError):
            self.error(404, 'Dashboard asset unavailable')
            return
        self.reply(200, content, media)

    def do_POST(self):
        if not self.local_host():
            return
        if self.path != '/api/action':
            self.error(404, 'Unknown route')
            return
        dashboard = self.server.dashboard
        tokens = self.headers.get_all('X-Training-Token', [])
        if (self.headers.get_all('Origin') != [f'http://{self.server.host}'] or len(tokens) != 1 or
                not secrets.compare_digest(tokens[0].encode('latin-1'), dashboard.token.encode('ascii'))):
            self.error(403, 'Same-origin request and training token required')
            return
        lengths = self.headers.get_all('Content-Length', [])
        if self.headers.get('Transfer-Encoding') is not None or len(lengths) != 1 or not re.fullmatch(r'[0-9]+', lengths[0]):
            self.error(400, 'Expected a single Content-Length')
            return
        if len(lengths[0]) > 10 or int(lengths[0]) > BODY_LIMIT:
            self.error(413, 'Request body too large')
            return
        types = self.headers.get_all('Content-Type', [])
        if len(types) != 1 or self.headers.get_content_type() != 'application/json':
            self.error(415, 'Expected application/json')
            return
        try:
            payload = object_json(self.rfile.read(int(lengths[0])).decode('utf-8'))
        except (OSError, ValueError, RecursionError):
            self.error(400, 'Invalid JSON action')
            return
        self.reply(*dashboard.action(payload))


def make_server(dashboard, port=8769):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.host = f'127.0.0.1:{server.server_port}'
    server.dashboard = dashboard
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT, help='fixed 256-dimensional trial root')
    parser.add_argument('--port', type=int, default=8769)
    args = parser.parse_args()
    try:
        with make_server(Dashboard(args.root), args.port) as server:
            print(f'http://{server.host}/', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
