"""Two finished local continuations for a VinePPO-inspired state baseline."""

from copy import deepcopy
from hashlib import sha256
from itertools import islice
from math import isfinite
from re import fullmatch
from statistics import fmean

from practice_room.japan_cup import timing
from practice_room.journal.codec import canonical_value_bytes

from . import jc_coach_runner as runner


def _digest(value):
    return sha256(canonical_value_bytes(value)).hexdigest()


def _fingerprint(episode, context):
    game = episode.game
    stop = episode.pending
    return _digest(dict(
        state=game.serialize_state(), runtime=game.runtime_config_snapshot(),
        rng=game.rng.getstate(), pending=(stop.kind, stop.turn, stop.serial) if stop else None,
        serial=episode.serial, handled_mid=episode.handled_mid, pool=episode.pool, context=context,
    ))


def _checked_receipt(branch, previous_serial, receipt):
    game = branch.game
    if (branch.serial <= previous_serial
            or (branch.pending is not None and branch.pending.kind != 'done')
            or not timing.is_finished_product(game)):
        raise ValueError('Fork continuation did not settle a finished product')

    try:
        terminal = receipt['terminal']
        rows = terminal['samples']
        gates = [row['gate'] for row in rows]
        seconds = [row['raw_seconds'] for row in rows]
        reward = receipt['reward']
        if (terminal['status'] != 'ok' or type(terminal['native_calls']) is not int
                or terminal['native_calls'] != 1 or terminal['native_sha256'] != runner.NATIVE_SHA256
                or tuple(row['seed'] for row in rows) != timing.SEEDS
                or not all(type(row['seed']) is int for row in rows)
                or _digest(gates) != timing.GATE_SHA or terminal['gates_sha256'] != timing.GATE_SHA
                or not fullmatch(r'[0-9a-f]{64}', terminal['opponents_sha256'])
                or not all(type(t) in (int, float) and isfinite(t) and t > 0 for t in seconds)
                or not all(type(row['rank']) is int and 1 <= row['rank'] <= 18 for row in rows)
                or fmean(seconds) != terminal['mean_raw_seconds']
                or type(reward) not in (int, float) or reward != -terminal['mean_raw_seconds']):
            raise ValueError('Fork reward does not match the fixed native 36-race panel')

        product = timing._export(game)
        request = timing._request(product, {'skills': terminal['native_skills'], 'rows': []})
        actual_input_sha = sha256(timing._json(request)).hexdigest()
        if (terminal['native_input_sha256'] != actual_input_sha
                or any(terminal[key] != product[key]
                       for key in ('display_stats', 'learned_skills', 'aptitudes'))
                or terminal['points_remaining'] != game.skill_pt):
            raise ValueError('Fork timing receipt belongs to a different finished product')
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Fork continuation did not supply complete native timing evidence') from exc
    return deepcopy(receipt)


def estimate(ep, *, seeds, continuation, context=None):
    """Run exactly two continuations from a pending stop without reseeding Practice.

    ``continuation(cloned_episode, independent_seed, context_snapshot)`` must sample
    its first and later actions from the caller's frozen policy using its own RNG.
    It returns ``{'reward': -mean_raw_seconds, 'terminal': panel}``, with the compact
    terminal panel from the career runner plus the measured ``native_sha256``.
    Extra receipt fields are retained. The caller bounds the career decision loop.
    Context uses the journal's snapshot value types and is copied for each branch.
    Both branches must finish with valid timing evidence to produce a baseline.
    """
    policy_seeds = tuple(islice(seeds, 3))
    if (len(policy_seeds) != 2 or any(type(seed) is not int or seed < 0 for seed in policy_seeds)
            or policy_seeds[0] == policy_seeds[1]):
        raise ValueError('Fork baseline requires two distinct nonnegative policy seeds')

    stop, game, ledger = ep.pending, ep.game, ep.handled_mid
    engine_rng = game.rng
    serial = ep.serial
    runner._require_current(ep, stop)
    before = _fingerprint(ep, context)
    rng_sha = _digest(engine_rng.getstate())
    branches = []
    try:
        for seed in policy_seeds:
            branch = runner.fork_episode(ep)
            snapshot = deepcopy(context)
            branch_game = branch.game
            if (branch_game is game or branch_game.rng is engine_rng or branch.handled_mid is ledger
                    or branch.pending is not stop
                    or _fingerprint(branch, snapshot) != before):
                raise ValueError('Fork did not preserve the checkpoint in independent storage')
            evidence = continuation(branch, seed, snapshot)
            if branch.game is not branch_game:
                raise ValueError('Fork continuation replaced its Practice instance')
            receipt = _checked_receipt(branch, serial, evidence)
            if (branches and receipt['terminal']['opponents_sha256']
                    != branches[0]['receipt']['terminal']['opponents_sha256']):
                raise ValueError('Fork continuations used different race opponents')
            branches.append(dict(policy_seed=seed, pre_fork_sha256=before, receipt=receipt,
                                 terminal_sha256=_fingerprint(branch, None)))
    finally:
        after = _fingerprint(ep, context)
        if (ep.game is not game or game.rng is not engine_rng or ep.pending is not stop
                or ep.handled_mid is not ledger or after != before):
            raise ValueError('Fork continuation mutated the source episode or context')

    return dict(pre_fork_sha256=before, post_fork_sha256=after, engine_rng_sha256=rng_sha,
                main_unchanged=True, branches=branches,
                mean_reward=fmean(branch['receipt']['reward'] for branch in branches))
