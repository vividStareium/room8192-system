"""Room rollout CPU optimizations preserve observable facts and episode archives."""

import ast
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import gzip
from itertools import combinations
import json
from pathlib import Path
from random import Random
import shutil
import struct
import subprocess
from threading import Event
from timeit import repeat
from types import MappingProxyType, SimpleNamespace
import weakref

import pytest

import finetune_jc_ppo256 as finetune
import train_jc_ppo256 as train
from practice_room.advisor import jc_visible_cache as cache
from practice_room.advisor import jc_visible_room as room


class Owner:
    pass


def bits(rows):
    return [struct.pack('<24d', *row) for row in rows]


def history_event(i):
    return {'turn': i, 'name': f'イベント {i}', 'effect': {'hp': i - 10, 'stats': [0, i, 3]}}


def histories(turns):
    events, log = [], []
    for i in range(turns):
        events.append(history_event(i))
        log.append(f'第 {i + 1} 回')
        yield {'events': events, 'log': log[-80:]}


def test_history_grows_and_log_slides():
    owner = Owner()
    for value in histories(120):
        actual = cache.split_fact_rows(owner, 'history', value)
        assert bits(actual) == bits(room.fact_rows('history', value))
        assert bits(cache.fact_rows_cached(owner, 'history', value)) == bits(actual)


@pytest.mark.parametrize(('section', 'value'), [
    ('races', {'goals': [{'turn': 10, 'wins': True}], 'results': [{'win': False}],
               'endings': [{'reward': 24}]}),
    ('board', {'cards': [{'name': 'カード', 'guests': (1, 5)}, {'name': '二', 'bond': -0.0}]}),
    ('previews', {'normal': [{'action': 0, 'gains': [2, 1]}], 'island': None}),
    ('shop', [{'name': '先行', 'price': 180}, {'name': '追込', 'price': 200}]),
    ('conditions', ['夜ふかし気味', '切れ者', '切れ者']),
    ('inheritance', [{'skills': ['A'], 'nested': [[[[{'numbers': [0., -0., 2.]}]]]]}]),
    ('parents', (MappingProxyType({1: 'int key', '1': 'string key'}), None)),
    ('recent_steps', (True, 1, 1., None, (), [], {})),
    ('numeric', list(range(1, 21))),
    ('numeric', {'whole': list(range(1, 21)), 'empty': []}),
    ('numeric', [2**256, -(2**18), 2**18 - 1, 13]),
    ('zero', [-0.0, +0.0, 0]),
    ('empty', {}),
    ('empty', ()),
    ('empty', []),
    ('empty', None),
])
def test_visible_panels_bit_exact(section, value):
    expected = bits(room.fact_rows(section, value))
    owner = Owner()
    for _ in range(2):
        assert bits(cache.split_fact_rows(owner, section, value)) == expected
        assert bits(cache.fact_rows_cached(owner, section, value)) == expected


def test_structural_types_and_signed_zero_are_distinct():
    owner = Owner()
    values = (None, True, 1, 1.0, -0.0, +0.0, '1', [1], (1,), {'1': 1})
    identities = []
    for value in values:
        data = {'events': [value, 'keep the surrounding list heterogeneous']}
        rows = cache.split_fact_rows(owner, 'history', data)
        assert bits(rows) == bits(room.fact_rows('history', data))
        identities.append(rows[0])
    assert all(a is not b for a, b in combinations(identities, 2))
    # The all-string case bypasses the owner cache entirely.
    assert cache.cache_stats(owner)['entries'] == len(values)
    # Find a positive-polarity position where the encoder retains signed zero.
    position = next(i for i in range(80) if not room._fact_prefix('zero', (None,), (i,))[2])
    negative = [None] * position + [-0.]
    positive = [None] * position + [0.]
    if not position:
        negative.append(None)
        positive.append(None)
    assert bits(cache.split_fact_rows(owner, 'zero', negative)) != bits(
        cache.split_fact_rows(owner, 'zero', positive))


@pytest.mark.parametrize('value', [float('inf'), float('nan'), object(), {False: 1}])
def test_uncacheable_facts_preserve_encoder_errors(value):
    data = {'events': [None, value]}
    with pytest.raises((TypeError, ValueError)) as error:
        room.fact_rows('history', data)
    for encode in (cache.split_fact_rows, cache.fact_rows_cached):
        with pytest.raises(type(error.value)) as actual:
            encode(Owner(), 'history', data)
        assert str(actual.value) == str(error.value)


def test_in_place_mutation_reuses_only_unchanged_rows():
    owner = Owner()
    events = [history_event(i) for i in range(8)]
    value = {'events': events}
    before = cache.split_fact_rows(owner, 'history', value)
    again = cache.split_fact_rows(owner, 'history', value)
    assert again is not before and all(a is b for a, b in zip(before, again, strict=True))
    old_bits = bits(before)
    events[3]['effect']['stats'][1] = 125
    after = cache.split_fact_rows(owner, 'history', value)
    assert bits(after) == bits(room.fact_rows('history', value))
    assert bits(before) == old_bits and bits(after) != old_bits
    changed = set(map(id, cache.split_fact_rows(owner, 'history', {'events': events[:3]})))
    assert changed and changed <= set(map(id, before)) & set(map(id, after))
    assert after[-1] is before[-1]


def test_namespace_clear_and_owner_gc():
    owner, other = Owner(), Owner()
    owner_ref = weakref.ref(owner)
    data = {'events': [history_event(3)]}
    default = cache.split_fact_rows(owner, 'history', data)
    with cache.episode_cache_namespace('episode-a'):
        a = cache.split_fact_rows(owner, 'history', data)
        a_list = cache.list_cached(owner, 'rows', (1,), lambda: [[1.]])
        with cache.episode_cache_namespace('episode-b'):
            b = cache.split_fact_rows(owner, 'history', data)
            assert cache.list_cached(owner, 'rows', (1,), lambda: [[2.]]) == [[2.]]
        assert cache.list_cached(owner, 'rows', (1,), lambda: [[3.]])[0] is a_list[0]
        assert cache.split_fact_rows(owner, 'history', data)[0] is a[0]
        assert cache.split_fact_rows(other, 'history', data)[0] is not a[0]
    assert all(x[0] is not y[0] for x, y in combinations((default, a, b), 2))
    assert cache.visible_cache_namespace.get() is None
    assert cache.split_fact_rows(owner, 'history', data)[0] is default[0]
    cache.clear_owner_cache(owner)
    assert cache.cache_stats(owner)['entries'] == 0
    assert cache.split_fact_rows(owner, 'history', data)[0] is not default[0]
    owner_cache = weakref.ref(cache._CACHES[owner])
    del owner
    gc.collect()
    assert owner_ref() is None and owner_cache() is None


@pytest.mark.parametrize(('entries', 'budget'), [('2', '100000'), ('90000', '6000')])
def test_cache_caps_and_lru(monkeypatch, entries, budget):
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_ENTRIES', entries)
    monkeypatch.setenv('UMA_VISIBLE_CACHE_MAX_BYTES', budget)
    owner = Owner()
    first = cache.fact_rows_cached(owner, 'panel', 'first')
    for i in range(20):
        value = {'events': [history_event(i)]}
        assert bits(cache.split_fact_rows(owner, 'panel', value)) == bits(room.fact_rows('panel', value))
        stats = cache.cache_stats(owner)
        assert stats['entries'] <= min(int(entries), 65536) == stats['max_entries']
        assert 0 < stats['bytes'] <= int(budget) == stats['max_bytes']
        assert stats['bytes'] == sum(size for _, size in cache._CACHES[owner].entries.values())
    assert cache.fact_rows_cached(owner, 'panel', 'first')[0] is not first[0]
    assert bits(cache.fact_rows_cached(owner, 'panel', 'x' * 100001)) == bits(
        room.fact_rows('panel', 'x' * 100001))
    assert cache.cache_stats(owner)['bytes'] <= int(budget)
    assert room._identity.cache_info().maxsize == room._fact_prefix.cache_info().maxsize == 65536


def test_rng_hash_matches_legacy():
    game = SimpleNamespace(rng=Random(973))
    for i in range(50):
        game.rng.gauss(0, 1) if i % 2 == 0 else game.rng.random()
        state = game.rng.getstate()
        assert train._rng_state_sha256(state) == train.rng_sha(game)
    for state in ([3, [1, 2], None], (3, (1, True), None), (3, (3,), -0.0)):
        assert train._rng_state_sha256(state) == train.digest(train.wire(state))


def test_strict_baseline_functions_match_git_head():
    names = {'strict_baseline', 'finish', 'reward', 'rng_sha', 'make_jobs'}
    path = Path(train.__file__)

    def functions(source):
        return {node.name: ast.dump(node) for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name in names}

    current = functions(path.read_bytes())
    assert current['rng_sha'] == functions('def rng_sha(game): return digest(wire(game.rng.getstate()))')['rng_sha']
    if shutil.which('git') is None:
        pytest.skip('git is unavailable')
    base = subprocess.check_output(['git', '-C', str(path.parent), 'show', f'HEAD:./{path.name}'])
    assert current.keys() == names and current == functions(base)


def stub_career(monkeypatch, mutate=None):
    game = SimpleNamespace(rng=Random(331), failed=True)
    ep = SimpleNamespace(game=game, pending=None)
    before, after = [], []
    stops = iter([SimpleNamespace(kind='turn', changes_rng=change) for change in (False, True, False, True)]
                 + [SimpleNamespace(kind='done')])

    def next_stop(ep):
        ep.pending = next(stops)
        return ep.pending

    def options(ep, *_args, **_kw):
        before.append(train.rng_sha(ep.game))
        if mutate == 'options':
            ep.game.rng.random()
        return []

    def decide(*_args, **_kw):
        if mutate == 'decision':
            ep.game.rng.random()
        return {}

    def execute(ep, stop, *_args):
        if stop.changes_rng:
            ep.game.rng.gauss(0, 1)
        after.append(train.rng_sha(ep.game))
        return {'kind': stop.kind}

    monkeypatch.setattr(train.runner, 'next_stop', next_stop)
    monkeypatch.setattr(train, 'measured', lambda stats, phase, fn, *args, **kw: fn(*args, **kw))
    monkeypatch.setattr(train, 'career_options', options)
    monkeypatch.setattr(train, 'decide_neural', decide)
    monkeypatch.setattr(train.v3, 'execute', execute)
    return ep, before, after


@pytest.mark.parametrize('include_trace', [True, False])
@pytest.mark.parametrize('mutate', ['options', 'decision'])
def test_career_guards_rng_mutation(monkeypatch, include_trace, mutate):
    ep, _, after = stub_career(monkeypatch, mutate=mutate)
    with pytest.raises(RuntimeError, match='Neural decision changed the pending stop or Practice RNG'):
        train.run_career(ep, object(), None, {}, Random(4), include_trace=include_trace)
    assert after == []


@pytest.mark.parametrize('include_trace', [True, False])
def test_career_hashes_only_when_needed(monkeypatch, include_trace):
    ep, before, after = stub_career(monkeypatch)
    states_hashed = []
    hash_state = train._rng_state_sha256

    def record(state):
        states_hashed.append(state)
        return hash_state(state)

    monkeypatch.setattr(train, '_rng_state_sha256', record)
    trace, counts, _ = train.run_career(ep, object(), None, {}, Random(4), include_trace=include_trace)
    assert counts == {'turn': 4}
    if include_trace:
        assert [row['rng_before_sha256'] for row in trace] == before
        assert [row['rng_after_sha256'] for row in trace] == after
        assert len(states_hashed) == 3
    else:
        assert trace == states_hashed == []


def test_async_archive_config():
    assert finetune.resolve_async_archive_config({}) == finetune.AsyncArchiveConfig()
    assert finetune.resolve_async_archive_config({
        'UMA_ROLLOUT_ASYNC_ARCHIVE': ' TRUE ',
        'UMA_ROLLOUT_ASYNC_ARCHIVE_WORKERS': '12',
        'UMA_ROLLOUT_ASYNC_ARCHIVE_QUEUE_MAX': '0',
        'UMA_ROLLOUT_ASYNC_ARCHIVE_MAX_BYTES': '-1',
        'UMA_ROLLOUT_ASYNC_COMPRESS': 'on',
    }) == finetune.AsyncArchiveConfig(True, 4, 1, 1024 * 1024, True)
    assert not finetune.resolve_async_archive_config({'UMA_ROLLOUT_ASYNC_COMPRESS': '1'}).compress


def test_async_archive_bytes_snapshot_and_drain(tmp_path):
    raw = train.wire({'seed': 123, 'trace': ['あいう'] * 100})
    payload = bytearray(raw)
    compressed = gzip.compress(raw, compresslevel=1, mtime=0)
    sha = train.seal(tmp_path / 'sync.json.gz', compressed)
    path = lambda i: tmp_path / f'episode-{i}.json.gz'
    with finetune.AsyncArchiveWriter() as writer:
        writer.submit(2, path(2), compressed)
        writer.submit(1, path(1), payload, already_compressed=False)
        writer.submit(0, path(0), memoryview(payload), already_compressed=False)
        payload[:] = b'changed'
        with pytest.raises(TypeError):
            writer.submit(3, path(3), {'data': raw})
        results = writer.drain()
        assert list(results) == [0, 1, 2]
        for i, (digest, size, seconds) in results.items():
            written = path(i).read_bytes()
            assert written == compressed and digest == sha == train.digest(written)
            assert size == len(written) and seconds >= 0
        assert not any(thread.is_alive() for thread in writer._threads)
        assert not list(tmp_path.glob('.*.tmp.*'))


@pytest.mark.parametrize(('queue', 'first_size', 'second_size'), [
    (1, 64, 64), (4, 700_000, 700_000), (4, 1_200_000, 1),
])
def test_async_archive_backpressure(monkeypatch, tmp_path, queue, first_size, second_size):
    started, release, waiting = Event(), Event(), Event()
    first_path, second_path = tmp_path / 'first', tmp_path / 'second'
    with finetune.AsyncArchiveWriter(1, queue, 1024 * 1024) as writer:
        write = writer._write
        wait_for = writer._condition.wait_for

        def gated(path, *args):
            if path == first_path:
                started.set()
                assert release.wait(5)
            return write(path, *args)

        def observe_wait(predicate):
            if not predicate() and started.is_set():
                waiting.set()
            return wait_for(predicate)

        monkeypatch.setattr(writer, '_write', gated)
        monkeypatch.setattr(writer._condition, 'wait_for', observe_wait)
        writer.submit(0, first_path, b'a' * first_size)
        try:
            assert started.wait(5)
            with ThreadPoolExecutor(1) as producer:
                future = producer.submit(writer.submit, 1, second_path, b'b' * second_size)
                try:
                    assert waiting.wait(5)
                    assert not future.done()
                    assert writer._pending_count == 1 and writer._pending_bytes == first_size
                finally:
                    release.set()
                future.result(timeout=5)
        finally:
            release.set()
        assert list(writer.drain()) == [0, 1]
        assert first_path.stat().st_size == first_size
        assert second_path.stat().st_size == second_size


@pytest.mark.parametrize('failure', ['existing', 'not_dir', 'readback', 'replace'])
def test_async_archive_failure_propagates_and_cleans(monkeypatch, tmp_path, failure):
    path = tmp_path / 'archive'
    error = OSError
    if failure == 'existing':
        path.write_bytes(b'original')
        error = RuntimeError
    elif failure == 'not_dir':
        path.write_bytes(b'original')
        path = path / 'child'
    elif failure == 'readback':
        read_bytes = Path.read_bytes
        monkeypatch.setattr(Path, 'read_bytes', lambda p: b'corrupt' if '.tmp.' in p.name else read_bytes(p))
        error = RuntimeError
    else:
        def fail(*_args):
            raise OSError('injected replace failure')
        monkeypatch.setattr(finetune.os, 'replace', fail)

    with pytest.raises(error):
        with finetune.AsyncArchiveWriter() as writer:
            writer.submit(0, path, b'data')
    assert not any(thread.is_alive() for thread in writer._threads)
    with pytest.raises(error):
        writer.submit(1, tmp_path / 'later', b'other')
    with pytest.raises(error):
        writer.drain()
    assert not list(tmp_path.rglob('.*.tmp.*'))
    if failure == 'existing':
        assert path.read_bytes() == b'original'
    else:
        assert not path.exists()


def test_async_archive_joins_on_body_exception(tmp_path):
    path = tmp_path / 'archive'
    with pytest.raises(ValueError, match='from collection'):
        with finetune.AsyncArchiveWriter() as writer:
            writer.submit(0, path, b'bytes')
            raise ValueError('from collection')
    assert path.read_bytes() == b'bytes'
    assert not any(thread.is_alive() for thread in writer._threads)


def test_async_duplicate_paths_do_not_clobber(tmp_path):
    path = tmp_path / 'archive'
    with pytest.raises(RuntimeError, match='Rollout file already exists'):
        with finetune.AsyncArchiveWriter() as writer:
            writer.submit(0, path, b'first')
            writer.submit(1, path, b'second')
    assert path.read_bytes() in (b'first', b'second')
    assert not list(tmp_path.glob('.*.tmp.*'))


def test_collect_archives_match_sync_and_manifest_waits(monkeypatch, tmp_path):
    checksum = 'checkpoint'
    jobs = [dict(seed=i, group='OPEN', policy_seed=50 + i) for i in range(3)]
    monkeypatch.setattr(finetune, 'checkpoint_sha', lambda _: checksum)
    write_json = finetune.write_json

    def check_manifest(path, data):
        for entry in data['episodes']:
            archive = path.with_name(entry['path']).read_bytes()
            assert train.digest(archive) == entry['sha256']
            if 'archive_bytes' in entry:
                assert len(archive) == entry['archive_bytes'] and entry['archive_seconds'] >= 0
        return write_json(path, data)

    class InlinePool:
        def __init__(self, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        def map(self, fn, items):
            return map(fn, items)

        def submit(self, fn, *args, **kwargs):
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

    def play(seed, _model, _space, **kw):
        deck = [['card', 50]]
        return dict(seed=seed, opening=dict(seed=seed, deck=deck), deck=deck,
                    policy_seed=kw['policy_seed'], checkpoint_sha256=kw['checkpoint_sha'],
                    terminal={'status': 'ok'}, player_seconds=115., trace=[])

    monkeypatch.setattr(finetune, 'write_json', check_manifest)
    monkeypatch.setattr(finetune, 'ProcessPoolExecutor', InlinePool)
    monkeypatch.setattr(finetune, 'as_completed', lambda pending: reversed(tuple(pending)))
    monkeypatch.setattr(train, '_play', play)
    for architecture in ('ppo256', train.ROOM256_ARCHITECTURE):
        monkeypatch.setattr(finetune, 'WORKER', (None, None, SimpleNamespace(architecture=architecture), checksum),
                            raising=False)
        frozen = dict(sources={}, snapshot={}, new_card=None, spaces_sha256='spaces', architecture=architecture)
        copies = []
        for enabled, compress in [(False, False), (True, False), (True, True)]:
            monkeypatch.setenv('UMA_ROLLOUT_ASYNC_ARCHIVE', str(int(enabled)))
            monkeypatch.setenv('UMA_ROLLOUT_ASYNC_COMPRESS', str(int(compress)))
            dest = tmp_path / f'{architecture}-{enabled}-{compress}'
            rows, manifest = finetune.collect(jobs, Path('checkpoint.npz'), frozen, 2, dest,
                                              _allow_batched_rollout=False)
            assert [row['seed'] for row in rows] == [job['seed'] for job in jobs]
            entries = manifest['episodes']
            assert [entry['job'] for entry in entries] == jobs
            assert all(('archive_bytes' in entry) == enabled for entry in entries)
            copies.append([(dest / entry['path']).read_bytes() for entry in entries])
            assert json.loads((dest / 'manifest.json').read_bytes())['episodes'] == entries
        assert copies[0] == copies[1] == copies[2]

    def fail(*_args):
        raise OSError('archive rejected')

    monkeypatch.setattr(finetune.AsyncArchiveWriter, '_write', fail)
    dest = tmp_path / 'failed'
    with pytest.raises(OSError, match='archive rejected'):
        finetune.collect(jobs, Path('checkpoint.npz'), frozen, 2, dest,
                         _allow_batched_rollout=False, _async_archive=True)
    assert not (dest / 'manifest.json').exists()


def test_cpu_microbenchmarks(capsys):
    def encode_history(encode):
        owner = Owner()
        for value in histories(100):
            encode(owner, 'history', value)

    uncached = min(repeat(lambda: encode_history(lambda _, s, v: room.fact_rows(s, v)), number=1, repeat=5))
    incremental = min(repeat(lambda: encode_history(cache.split_fact_rows), number=1, repeat=5))
    game = SimpleNamespace(rng=Random(2026))
    state = game.rng.getstate()
    loops = 5000
    legacy = min(repeat(lambda: train.rng_sha(game), number=loops, repeat=5)) / loops
    fast = min(repeat(lambda: train._rng_state_sha256(state), number=loops, repeat=5)) / loops
    guard = min(repeat(lambda: game.rng.getstate() == state, number=loops, repeat=5)) / loops
    with capsys.disabled():
        print(f'\nCPU microbenchmarks (best of 5): history 100 turns uncached {uncached * 1e3:.2f} ms, '
              f'incremental {incremental * 1e3:.2f} ms ({uncached / incremental:.2f}x); '
              f'RNG legacy getstate+hash {legacy * 1e6:.2f} us, fast hash {fast * 1e6:.2f} us, '
              f'getstate+equality guard {guard * 1e6:.2f} us.')
