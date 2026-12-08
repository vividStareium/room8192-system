"""Offline, uncalibrated one-opponent race candidate for explicit inputs only.

This is a stand-alone experiment, not an engine integration or a prediction of
actual rank/win probability. A second-place result means second of TWO only.
A caller must provide every profile and choose an opponent; this module does not
turn the research leads in race_opponents into fabricated stats or skills.

References (community models, not official Taiwan verification):
https://uma.guide/guides/target-speed
https://uma.guide/guides/race-mechanics
https://uma-reference.b-cdn.net/guide/stats/hp
https://uma-reference.b-cdn.net/guide/stats
https://umamusumeschool.com/running_speed/
https://umamusumeschool.com/acceleration_start_dash/

The candidate uses at most 0.2 s steps, split at skill activation, expiry,
section/phase boundary, exhaustion, target-speed attainment and finish.
Phases are 0..1/6, 1/6..2/3, 2/3..1.
Flat track, neutral mood, no start delay, no blocking, no position keeping,
no slopes, no stamina-preserving spurt decision, no crowd/rank conditions,
no true stat conversion; inputs are already effective race values. Initial
speed is 0.85*base (an approximate start dash); the last third uses a full
spurt until exhaustion. Base = 20-(distance-2000)/1000, per-phase style speed
coefficients, late speed sqrt(500*speed)*distance aptitude*0.002 and full
spurt approximation follow published references. Acceleration uses power,
surface and low-distance aptitude coefficients. HP and skill probability use
community formulas. Exhaustion target = 0.8*base is a deliberately uncalibrated
approximation. Each 1/24 track section gets independent uniform [-0.003,0.003]
target-speed noise: this distribution is invented for experimentation.

Skill is an explicit generic one-shot approximation: each gets an independent
pre-race wisdom roll max(.2,1-90/wisdom); an independent uniform trigger point
in its caller-specified distance-fraction interval; at that point it adds speed
or acceleration for caller-specified seconds, or restores a fraction of max HP.
No rank/track conditions, exact game skills or guessed effects are supplied.
Durations are absolute seconds (minimum 1e-9 for non-recovery), with no distance
scaling. Failed skill rolls are not retried. Each call takes two random() draws
from the caller's stream to derive a race seed. SHA-256 domain separation derives
stable per-role section, per-role/per-name skill, and tie streams. Skill names
must be unique within each runner, and are the stable identity (UTF-8 exact,
case-sensitive); changing skill order or adding a zero-effect skill does not
alter other draws. If floating-point rounding would put a sampled trigger at
the finish, clamp it to the nearest representable location before the finish;
this also applies to zero-effect skills. Roles are player/opponent, not names. Reusing the caller's
RNG obtains a new race seed for each rematch; restoring the seed/state repeats
the sequence. v2 intentionally does not reproduce v1 seeds/results. Zero-effect
skills may be recorded as activated but have no numerical effect.

Exhausted means race HP reached zero at any point through the finish, including
exactly on the finish, even if later recovered. Piecewise constant targets,
analytic acceleration/distance and HP integral with event splitting remain a
numerical model, not observed game behavior. No global RNG is used.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, nextafter, sqrt
import random

MODEL = 'one_opponent_uncalibrated_v2'
_MAX_STEP = .2
_STYLE_SPEED = {'front': (1.0, 0.98, 0.962), 'pace': (0.978, 0.991, 0.975),
                'late': (0.938, 0.998, 0.994), 'end': (0.931, 1.0, 1.0)}
_STYLE_ACCEL = {'front': (1., 1., .996), 'pace': (.985, 1., .996),
                'late': (.975, 1., 1.), 'end': (.945, 1., .997)}
_STYLE_HP = {'front': .95, 'pace': .89, 'late': 1., 'end': .995}

@dataclass(frozen=True)
class Skill:
    name: str
    kind: str                 # speed (m/s), acceleration (m/s²), recovery (fraction of max HP)
    magnitude: float
    start_fraction: float     # uniformly sampled trigger interval, inclusive endpoints
    end_fraction: float
    duration_seconds: float   # ignored for recovery, must be 0 for recovery

@dataclass(frozen=True)
class Runner:
    name: str
    speed: float
    stamina: float
    power: float
    guts: float
    wisdom: float             # base wisdom for skill roll; remaining stats are effective
    style: str                # front, pace, late, end
    surface_accel: float      # caller-supplied acceleration multiplier
    distance_speed: float     # caller-supplied late speed multiplier
    distance_accel: float     # caller-supplied acceleration multiplier
    skills: tuple[Skill, ...] # explicit empty tuple means assumed no skills

@dataclass(frozen=True)
class RunnerResult:
    name: str
    seconds: float
    hp_remaining: float
    exhausted: bool
    skills_activated: tuple[str, ...]

@dataclass(frozen=True)
class RaceResult:
    rank: int                 # player rank within TWO competitors
    player: RunnerResult
    opponent: RunnerResult
    model: str = MODEL
    evidence_status: str = 'synthetic_or_caller_supplied_inputs_unverified'
    note: str = ('Uncalibrated two-runner experiment; neither full-field placing nor '
                 'real-game odds; opponent selection and inputs are caller assumptions.')


def _num(value, lo, hi):
    return type(value) in (int, float) and lo <= value <= hi and isfinite(value)


def _validate(runner):
    if not isinstance(runner, Runner) or not isinstance(runner.name, str) or not runner.name.strip():
        raise ValueError('runner and nonempty name required')
    if any(not _num(v, 1, 10000) for v in (runner.speed, runner.stamina, runner.power, runner.guts, runner.wisdom)):
        raise ValueError('five positive finite stats required (1..10000)')
    if type(runner.style) is not str or runner.style not in _STYLE_SPEED:
        raise ValueError('unknown running style')
    if any(not _num(v, .1, 1.5) for v in (runner.surface_accel, runner.distance_speed, runner.distance_accel)):
        raise ValueError('all three aptitude multipliers required (.1..1.5)')
    if not isinstance(runner.skills, tuple):
        raise ValueError('explicit skills tuple required')
    names = set()
    for skill in runner.skills:
        if not isinstance(skill, Skill) or not isinstance(skill.name, str) or not skill.name.strip():
            raise ValueError('invalid skill')
        try:
            skill.name.encode('utf-8')
        except UnicodeEncodeError as exc:
            raise ValueError('skill name must be valid UTF-8') from exc
        if skill.name in names:
            raise ValueError('skill names must be unique within each runner')
        names.add(skill.name)
        if type(skill.kind) is not str or skill.kind not in ('speed', 'acceleration', 'recovery'):
            raise ValueError('unsupported skill kind')
        if (not _num(skill.start_fraction, 0, 1) or not _num(skill.end_fraction, 0, 1)
                or skill.start_fraction > skill.end_fraction or skill.start_fraction == 1):
            raise ValueError('invalid trigger interval')
        if (not _num(skill.magnitude, 0, 1) or not _num(skill.duration_seconds, 0, 120)
                or (skill.kind == 'recovery' and skill.duration_seconds != 0)
                or (skill.kind != 'recovery' and skill.duration_seconds < 1e-9)):
            raise ValueError('invalid skill magnitude/duration')


def _child(seed, role, kind, identity=''):
    """Length-prefixed UTF-8 labels avoid ambiguous identity concatenations."""
    labels = (role, kind, identity)
    material = b'race_simulation_v2\0' + seed
    for label in labels:
        encoded = label.encode('utf-8')
        material += len(encoded).to_bytes(4, 'big') + encoded
    return random.Random(int.from_bytes(sha256(material).digest(), 'big'))


def _hp_used(speed, acceleration, duration, base, multiplier):
    """Integral of 20*(v-base+12)^2/144, v linear on this interval."""
    k = speed - base + 12
    return (20 / 144 * multiplier *
            (k*k*duration + k*acceleration*duration**2 +
             acceleration*acceleration*duration**3/3))


def _time_to_distance(speed, acceleration, delta):
    # Rationalized root avoids cancellation for tiny delta.
    if acceleration == 0:
        return delta / speed
    return 2*delta / (speed + sqrt(max(0., speed*speed + 2*acceleration*delta)))


def _run(distance, runner, seed, role):
    base = 20 - (distance - 2000) / 1000
    hp_max = distance + .8 * _STYLE_HP[runner.style] * runner.stamina
    hp = hp_max
    noise_rng = _child(seed, role, 'sections')
    noise = [.997 + .006*noise_rng.random() for _ in range(24)]
    plans = []
    activated = []
    for skill in runner.skills:
        skill_rng = _child(seed, role, 'skill', skill.name)
        passed = skill_rng.random() < max(.2, 1 - 90 / runner.wisdom)
        fraction = skill.start_fraction + (skill.end_fraction-skill.start_fraction)*skill_rng.random()
        # An endpoint of 1 is allowed, but the random draw is mathematically
        # below it. Both interpolation and conversion to metres can round up
        # to the finish; keep *all* skill types on the same half-open track.
        fraction = min(fraction, nextafter(1.0, 0.0))
        location = min(fraction * distance, nextafter(float(distance), 0.0))
        # Zero effect is never a physics event. Still record the successful
        # activation since every valid trigger is strictly before the finish.
        if passed and skill.magnitude == 0:
            activated.append((location, skill.name))
        elif passed:
            plans.append((location, skill))
    plans.sort(key=lambda plan: (plan[0], plan[1].name))
    next_skill = 0
    active = []  # (skill, absolute expiration time)
    x, speed, elapsed = 0., .85*base, 0.
    exhausted = False
    section = 0
    while x < distance:
        while section < 23 and x >= distance*(section+1)/24:
            section += 1
        while next_skill < len(plans) and x >= plans[next_skill][0]:
            location, skill = plans[next_skill]
            next_skill += 1
            activated.append((location, skill.name))
            if skill.kind == 'recovery':
                hp = min(hp_max, hp + skill.magnitude*hp_max)
            else:
                active.append((skill, elapsed + skill.duration_seconds))
        active = [(s, expiry) for s, expiry in active if expiry > elapsed]
        phase = 0 if section < 4 else 1 if section < 16 else 2
        target = base * _STYLE_SPEED[runner.style][phase] * noise[section]
        if phase == 2:
            late = target + sqrt(500*runner.speed)*runner.distance_speed*.002
            target = (late + .01*base)*1.05 + sqrt(500*runner.speed)*runner.distance_speed*.002
        target += sum(s.magnitude for s, _ in active if s.kind == 'speed')
        if hp <= 0:
            target = .8*base
        rate = (.0006 * sqrt(500*runner.power) * _STYLE_ACCEL[runner.style][phase]
                * runner.surface_accel * runner.distance_accel
                + sum(s.magnitude for s, _ in active if s.kind == 'acceleration'))
        acceleration = rate if speed < target else -1.0 if speed > target else 0.
        duration = _MAX_STEP
        if acceleration:
            duration = min(duration, abs((target-speed)/acceleration))
        if active:
            duration = min(duration, min(end-elapsed for _, end in active))
        boundary = distance*(section+1)/24 if section < 23 else distance
        if next_skill < len(plans):
            boundary = min(boundary, plans[next_skill][0])
        # Limit to the next spatial event, if reached during this interval.
        distance_step = speed*duration + .5*acceleration*duration*duration
        reaches_boundary = distance_step >= boundary-x
        if reaches_boundary:
            duration = _time_to_distance(speed, acceleration, boundary-x)
        hp_multiplier = 1+200/sqrt(600*runner.guts) if phase == 2 else 1.
        loss = _hp_used(speed, acceleration, duration, base, hp_multiplier)
        hp_ends = hp > 0 and loss >= hp
        if hp_ends:
            # Locate the zero crossing so any remaining distance uses the
            # exhausted target. Fixed bisection is deterministic and monotonic.
            lo, hi = 0., duration
            for _ in range(55):
                mid = (lo + hi)/2
                if _hp_used(speed, acceleration, mid, base, hp_multiplier) < hp:
                    lo = mid
                else:
                    hi = mid
            duration = hi
            reaches_boundary = reaches_boundary and duration >= _time_to_distance(speed, acceleration, boundary-x)
            exhausted = True
        dx = speed*duration + .5*acceleration*duration*duration
        x = boundary if reaches_boundary else x + dx
        speed += acceleration*duration
        elapsed += duration
        hp = 0. if hp_ends else max(0., hp-loss)
        if elapsed > 10000:
            raise RuntimeError('race did not finish')
    activated.sort(key=lambda entry: (entry[0], entry[1]))
    return RunnerResult(runner.name, elapsed, hp, exhausted, tuple(name for _, name in activated))


def simulate_race(distance, player, opponent, rng):
    """Run once; validate before RNG draws. Rank is strictly two-runner only.

    Each call consumes two random() draws for its race seed. Child streams are
    derived deterministically; successive calls from one RNG are rematches.
    Caller handles eligibility, rewards, qualification, retries and persistence.
    """
    if not _num(distance, 800, 4000):
        raise ValueError('distance must be finite 800..4000 m')
    _validate(player)
    _validate(opponent)
    if not callable(getattr(rng, 'random', None)):
        raise ValueError('rng.random() is required')
    seed = b''.join(int(rng.random() * (1 << 53)).to_bytes(7, 'big') for _ in range(2))
    p = _run(distance, player, seed, 'player')
    o = _run(distance, opponent, seed, 'opponent')
    rank = (1 if p.seconds < o.seconds else 2 if p.seconds > o.seconds
            else (1 if _child(seed, 'race', 'tie').random() < .5 else 2))
    return RaceResult(rank, p, o)
