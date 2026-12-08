"""Offline in-memory race session; no Practice settlement or persistence.

One session is bound to a stable nonempty game_id for an entire episode. Every
command supplies both game_id and race_id; a stale or cross-game command is
rejected. Retry and accept require the latest attempt number as an optimistic
version; stale versions are rejected under the lock. Initial attempts are free; up to five rematches per game are allowed
only while the latest result is rank 2. The goal controls succeeded only.

A per-instance lock serializes state checks, simulation, RNG commits, clocks,
history, acceptance, and snapshots. The supplied RNG must be dedicated to the
session or every external access to it must be serialized by the caller with
session operations; the lock cannot protect uncooperative external consumers.
Simulator failure or invalid result commits nothing. The simulator is an
uncalibrated two-runner approximation.

Deepcopy takes an atomic session snapshot, preserving RNG aliases through the
copy memo and creating a new lock. If an enclosing object graph also contains
the RNG, it may be copied before the session lock is acquired: Practice must
hold Room.lock for the entire graph copy and all live mutations of that graph.
Copies are independent branches, not shared transactions: Practice must hold
Room.lock across candidate creation, selection and commit. Do not concurrently publish multiple copies
or treat a copied acceptance as a unique settlement. Practice must atomically
check a (game_id, race_id) ledger and apply bonus and qualification exactly
once with candidate publication. No settlement, cross-process coordination,
or durable persistence is implemented here; durable exactly-once behavior
would additionally require an atomic durable transaction.

export_state/from_state are bounded, versioned JSON-compatible snapshots, not
storage or authentication. A restore creates a fresh RNG; the owner must bind
its game RNG to restored.rng and hold Room.lock for the entire graph operation.
Every result model and the snapshot header must match this runtime's MODEL.
Different-model history needs a separate explicit migration; v1 does not migrate.
A matching identifier does not prove identical simulator code or accuracy.
These checks do not authenticate snapshots or prevent replay: Practice must
restore only private server-side state and enforce same-game version and ledger
checks under Room.lock.
"""
from dataclasses import asdict, dataclass
import copy
import random
from math import isfinite
import threading

from race_simulation import MODEL, RaceResult, Runner, RunnerResult, Skill, simulate_race

MAX_FREE_CLOCKS = 5
MAX_ACCEPTED_RACES = 512


def _identity(value, name):
    try:
        _string(value, 512)
    except ValueError as exc:
        raise ValueError(f'invalid {name}') from exc


@dataclass(frozen=True)
class Attempt:
    number: int
    result: RaceResult
    succeeded: bool
    rank_scope: str = 'two_runner_approximation'


@dataclass(frozen=True)
class RaceView:
    game_id: str
    race_id: str
    distance: float
    player: Runner
    opponent: Runner
    goal_max_rank: int | None
    attempts: tuple[Attempt, ...]
    accepted: bool


@dataclass(frozen=True)
class Acceptance:
    game_id: str
    race_id: str
    attempt: Attempt
    goal_max_rank: int | None
    rank_scope: str = 'two_runner_approximation'
    note: str = 'No reward or qualification applied; not a real-game result.'


class RaceSession:
    """One per game; independent deepcopy snapshots require external coordination."""

    def __init__(self, game_id, rng):
        _identity(game_id, 'game_id')
        if type(rng) is not random.Random:
            raise ValueError('a dedicated random.Random instance is required')
        _restore_rng(_json_lists(rng.getstate()))
        self._game_id = game_id
        self._rng = rng
        self._lock = threading.RLock()
        self._clocks_used = 0
        self._races = ()
        self._current = None

    def __deepcopy__(self, memo):
        with self._lock:
            existing = memo.get(id(self))
            if existing is not None:
                return existing
            clone = type(self).__new__(type(self))
            memo[id(self)] = clone
            clone._lock = threading.RLock()
            clone._game_id = self._game_id
            clone._rng = copy.deepcopy(self._rng, memo)
            clone._clocks_used = self._clocks_used
            clone._races = copy.deepcopy(self._races, memo)
            clone._current = copy.deepcopy(self._current, memo)
            return clone

    @property
    def game_id(self):
        return self._game_id

    @property
    def rng(self):
        """RNG for rebinding an owner graph; external access requires Room.lock."""
        return self._rng

    def export_state(self):
        """Return a detached, bounded JSON-value snapshot under the session lock."""
        with self._lock:
            version, words, gaussian = self._rng.getstate()
            state = {
                'schema_version': 1,
                'simulation_model': MODEL,
                'game_id': self._game_id,
                'clocks_used': self._clocks_used,
                'clocks_remaining': MAX_FREE_CLOCKS - self._clocks_used,
                'rng_state': [version, list(words), gaussian],
                'accepted_races': [asdict(race) for race in self._races],
                'current_race': None if self._current is None else asdict(self._current),
            }
            # asdict retains tuples; the wire representation contains lists only.
            state = _json_lists(state)
            # Never export an incomplete or un-restorable session as a valid snapshot.
            type(self).from_state(state)
            return state

    @classmethod
    def from_state(cls, state):
        """Validate a snapshot fully and construct a new independent session."""
        _keys(state, {'schema_version', 'simulation_model', 'game_id', 'clocks_used',
                      'clocks_remaining', 'rng_state', 'accepted_races', 'current_race'})
        _integer(state['schema_version'], 1, 1)
        if _string(state['simulation_model'], 512) != MODEL:
            raise ValueError('unsupported simulation model')
        game_id = _string(state['game_id'], 512)
        _integer(state['clocks_used'], 0, MAX_FREE_CLOCKS)
        _integer(state['clocks_remaining'], 0, MAX_FREE_CLOCKS)
        if state['clocks_used'] + state['clocks_remaining'] != MAX_FREE_CLOCKS:
            raise ValueError('inconsistent clock budget')
        rng = _restore_rng(state['rng_state'])
        accepted = _array(state['accepted_races'], MAX_ACCEPTED_RACES)
        races = tuple(_read_race(item, game_id, True) for item in accepted)
        current = (None if state['current_race'] is None
                   else _read_race(state['current_race'], game_id, False))
        if current is not None and len(races) >= MAX_ACCEPTED_RACES:
            raise ValueError('no capacity to accept the current race')
        all_races = races + (() if current is None else (current,))
        if len({race.race_id for race in all_races}) != len(all_races):
            raise ValueError('duplicate race_id')
        if sum(len(race.attempts) - 1 for race in all_races) != state['clocks_used']:
            raise ValueError('clock usage does not match attempts')
        session = cls(game_id, rng)
        session._clocks_used = state['clocks_used']
        session._races = races
        session._current = current
        return session

    @property
    def clocks_used(self):
        with self._lock:
            return self._clocks_used

    @property
    def clocks_remaining(self):
        with self._lock:
            return MAX_FREE_CLOCKS - self._clocks_used

    @property
    def races(self):
        """Accepted histories in race order, followed by current race if any."""
        with self._lock:
            return self._races + (() if self._current is None else (self._current,))

    @property
    def current(self):
        with self._lock:
            return self._current

    @property
    def can_retry(self):
        with self._lock:
            return (self._current is not None
                    and self._current.attempts[-1].result.rank == 2
                    and self._clocks_used < MAX_FREE_CLOCKS)

    def _check_game(self, game_id):
        _identity(game_id, 'game_id')
        if game_id != self._game_id:
            raise ValueError('game_id does not match this session')

    def _pending(self, game_id, race_id, expected_attempt_version):
        self._check_game(game_id)
        _identity(race_id, 'race_id')
        if self._current is None or self._current.race_id != race_id:
            raise ValueError('no pending race matching game_id and race_id')
        if type(expected_attempt_version) is not int or expected_attempt_version < 1:
            raise ValueError('expected_attempt_version must be a positive integer')
        if self._current.attempts[-1].number != expected_attempt_version:
            raise ValueError('stale attempt version')
        return self._current

    def _simulate(self, distance, player, opponent, goal_max_rank, number):
        trial = _restore_rng(_json_lists(self._rng.getstate()))
        result = simulate_race(distance, player, opponent, trial)
        _validate_runtime_result(result, player, opponent)
        _restore_rng(_json_lists(trial.getstate()))
        succeeded = goal_max_rank is None or result.rank <= goal_max_rank
        return Attempt(number, result, succeeded), trial.getstate()

    def start_race(self, game_id, race_id, distance, player, opponent, *, goal_max_rank):
        """Draw an initial result without spending a clock."""
        with self._lock:
            self._check_game(game_id)
            _identity(race_id, 'race_id')
            if self._current is not None:
                raise ValueError('accept the current race before starting another')
            if len(self._races) >= MAX_ACCEPTED_RACES:
                raise ValueError('accepted race history is full')
            if any(race.race_id == race_id for race in self._races):
                raise ValueError('race_id has already been used in this game')
            if goal_max_rank is not None:
                _integer(goal_max_rank, 1, 2**31 - 1)
            _number(distance, 800, 4000)
            _validate_runtime_runner(player)
            _validate_runtime_runner(opponent)
            attempt, rng_state = self._simulate(distance, player, opponent, goal_max_rank, 1)
            view = RaceView(self._game_id, race_id, distance, player, opponent,
                            goal_max_rank, (attempt,), False)
            self._rng.setstate(rng_state)
            self._current = view
            return view

    def retry(self, game_id, race_id, *, expected_attempt_version):
        """Spend one shared clock to pursue first place from rank 2."""
        with self._lock:
            old = self._pending(game_id, race_id, expected_attempt_version)
            if old.attempts[-1].result.rank != 2 or self._clocks_used >= MAX_FREE_CLOCKS:
                raise ValueError('latest result is first or no free clocks remain')
            attempt, rng_state = self._simulate(old.distance, old.player, old.opponent,
                                                old.goal_max_rank, len(old.attempts) + 1)
            new = RaceView(old.game_id, old.race_id, old.distance, old.player, old.opponent,
                           old.goal_max_rank, old.attempts + (attempt,), False)
            self._rng.setstate(rng_state)
            self._current = new
            self._clocks_used += 1
            return new

    def accept(self, game_id, race_id, *, expected_attempt_version):
        """Accept the latest result once within this session; issue no reward."""
        with self._lock:
            old = self._pending(game_id, race_id, expected_attempt_version)
            final = RaceView(old.game_id, old.race_id, old.distance, old.player, old.opponent,
                             old.goal_max_rank, old.attempts, True)
            receipt = Acceptance(old.game_id, old.race_id, old.attempts[-1], old.goal_max_rank)
            self._races = self._races + (final,)
            self._current = None
            return receipt

# The v1 wire schema is deliberately closed and bounded. It preserves every
# field of the current simulator's frozen records without importing its private
# validation helpers; model/schema changes require an explicit migration.
def _keys(value, names):
    if type(value) is not dict or set(value) != names:
        raise ValueError('invalid object fields')


def _array(value, limit, minimum=0):
    if type(value) is not list or not minimum <= len(value) <= limit:
        raise ValueError('invalid array length or type')
    return value


def _string(value, limit, *, nonempty=True):
    if type(value) is not str or len(value) > limit or (nonempty and not value.strip()):
        raise ValueError('invalid string')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise ValueError('invalid Unicode') from exc
    return value


def _integer(value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError('invalid integer')
    return value


def _number(value, lo, hi):
    if type(value) not in (int, float) or not lo <= value <= hi or not isfinite(value):
        raise ValueError('invalid finite number')
    return value


def _boolean(value):
    if type(value) is not bool:
        raise ValueError('invalid boolean')
    return value


def _json_lists(value):
    if isinstance(value, (list, tuple)):
        return [_json_lists(item) for item in value]
    if type(value) is dict:
        return {key: _json_lists(item) for key, item in value.items()}
    return value


def _restore_rng(value):
    _array(value, 3, 3)
    _integer(value[0], 3, 3)
    words = _array(value[1], 625, 625)
    for word in words[:-1]:
        _integer(word, 0, 2**32 - 1)
    _integer(words[-1], 0, 624)
    gaussian = value[2]
    if gaussian is not None:
        _number(gaussian, -1e308, 1e308)
    rng = random.Random()
    try:
        rng.setstate((value[0], tuple(words), gaussian))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid RNG state') from exc
    return rng


def _read_skill(item):
    _keys(item, {'name', 'kind', 'magnitude', 'start_fraction', 'end_fraction', 'duration_seconds'})
    name = _string(item['name'], 512)
    kind = _string(item['kind'], 32)
    if kind not in ('speed', 'acceleration', 'recovery'):
        raise ValueError('unsupported skill kind')
    magnitude = _number(item['magnitude'], 0, 1)
    start = _number(item['start_fraction'], 0, 1)
    end = _number(item['end_fraction'], 0, 1)
    duration = _number(item['duration_seconds'], 0, 120)
    if start > end or start == 1 or (kind == 'recovery' and duration != 0) or (
            kind != 'recovery' and duration < 1e-9):
        raise ValueError('invalid skill')
    return Skill(name, kind, magnitude, start, end, duration)


def _read_runner(item):
    _keys(item, {'name', 'speed', 'stamina', 'power', 'guts', 'wisdom', 'style',
                 'surface_accel', 'distance_speed', 'distance_accel', 'skills'})
    name = _string(item['name'], 512)
    stats = [_number(item[key], 1, 10000) for key in ('speed', 'stamina', 'power', 'guts', 'wisdom')]
    style = _string(item['style'], 32)
    if style not in ('front', 'pace', 'late', 'end'):
        raise ValueError('invalid running style')
    aptitudes = [_number(item[key], .1, 1.5) for key in ('surface_accel', 'distance_speed', 'distance_accel')]
    skills = tuple(_read_skill(skill) for skill in _array(item['skills'], 256))
    if len({skill.name for skill in skills}) != len(skills):
        raise ValueError('duplicate skill name')
    return Runner(name, *stats, style, *aptitudes, skills)


def _validate_runtime_runner(runner):
    # Preserve the immutability and bounds required by the wire schema before
    # any simulation, including nested skills and caller-owned collections.
    if (type(runner) is not Runner or type(runner.skills) is not tuple
            or len(runner.skills) > 256 or any(type(skill) is not Skill for skill in runner.skills)):
        raise ValueError('runner and skills must be immutable simulator records')
    _read_runner(_json_lists(asdict(runner)))


def _validate_runtime_result(result, player, opponent):
    if type(result) is not RaceResult:
        raise ValueError('simulator must return a RaceResult')
    for value in (result.player, result.opponent):
        if (type(value) is not RunnerResult or type(value.skills_activated) is not tuple
                or len(value.skills_activated) > 256):
            raise ValueError('simulator must return immutable runner results')
    _read_result(_json_lists(asdict(result)), player, opponent)


def _read_runner_result(item, runner):
    _keys(item, {'name', 'seconds', 'hp_remaining', 'exhausted', 'skills_activated'})
    name = _string(item['name'], 512)
    if name != runner.name:
        raise ValueError('result runner mismatch')
    seconds = _number(item['seconds'], 1e-300, 10000)
    hp = _number(item['hp_remaining'], 0, 1e9)
    exhausted = _boolean(item['exhausted'])
    activated = tuple(_string(name, 512) for name in _array(item['skills_activated'], 256))
    if len(set(activated)) != len(activated) or not set(activated).issubset({s.name for s in runner.skills}):
        raise ValueError('invalid activated skills')
    return RunnerResult(name, seconds, hp, exhausted, activated)


def _read_result(item, player, opponent):
    _keys(item, {'rank', 'player', 'opponent', 'model', 'evidence_status', 'note'})
    rank = _integer(item['rank'], 1, 2)
    p = _read_runner_result(item['player'], player)
    o = _read_runner_result(item['opponent'], opponent)
    if (p.seconds < o.seconds and rank != 1) or (p.seconds > o.seconds and rank != 2):
        raise ValueError('rank does not match times')
    model = _string(item['model'], 512)
    if model != MODEL:
        raise ValueError('result model does not match current simulation model')
    evidence = _string(item['evidence_status'], 512)
    note = _string(item['note'], 4096)
    return RaceResult(rank, p, o, model, evidence, note)


def _read_race(item, game_id, accepted):
    _keys(item, {'game_id', 'race_id', 'distance', 'player', 'opponent',
                 'goal_max_rank', 'attempts', 'accepted'})
    if _string(item['game_id'], 512) != game_id:
        raise ValueError('race game_id mismatch')
    race_id = _string(item['race_id'], 512)
    distance = _number(item['distance'], 800, 4000)
    player = _read_runner(item['player'])
    opponent = _read_runner(item['opponent'])
    goal = item['goal_max_rank']
    if goal is not None:
        _integer(goal, 1, 2**31 - 1)
    if _boolean(item['accepted']) is not accepted:
        raise ValueError('race acceptance state mismatch')
    attempts = []
    for index, attempt in enumerate(_array(item['attempts'], MAX_FREE_CLOCKS + 1, 1), 1):
        _keys(attempt, {'number', 'result', 'succeeded', 'rank_scope'})
        if _integer(attempt['number'], 1, MAX_FREE_CLOCKS + 1) != index:
            raise ValueError('attempt versions must be consecutive')
        if attempts and attempts[-1].result.rank != 2:
            raise ValueError('retry after first place')
        result = _read_result(attempt['result'], player, opponent)
        succeeded = _boolean(attempt['succeeded'])
        if succeeded != (goal is None or result.rank <= goal):
            raise ValueError('goal result mismatch')
        scope = _string(attempt['rank_scope'], 512)
        if scope != 'two_runner_approximation':
            raise ValueError('unsupported rank scope')
        attempts.append(Attempt(index, result, succeeded, scope))
    return RaceView(game_id, race_id, distance, player, opponent, goal, tuple(attempts), accepted)
