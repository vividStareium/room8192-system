"""Full-field offline career race simulation for the Practice Room.

Models 12-18 runner Umamusume career races (goal races, URA stages, and
optional G1/G2/G3 races) with:
- Character-specific verified story schedules and named story rivals
  (currently Chrono Genesis / 时代创世: all 9 career goal races verified
  against GameTora/GameWith, plus URA stages).
- Turn-scaled NPC opponent stat curves calibrated to career progression.
- Umamusume-grounded physics: distance base speed, mood multiplier,
  surface/distance/style aptitude multipliers, stamina HP drain with
  late-race exhaustion penalty, learned skill & recovery bonuses, and
  controlled seeded per-runner variance.
- Scaled non-1st-place rewards and fan estimates so 2nd-5th passing finishes
  continue the career naturally instead of returning unknown/zero.

Note: This is an offline practice-room approximation, not an official server
replay. All randomness derives from the caller's deterministic RNG stream.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import random


_MOOD_MULT = {1: 0.96, 2: 0.98, 3: 1.00, 4: 1.02, 5: 1.04}
_DIST_APT_SPEED = {'S': 1.05, 'A': 1.00, 'B': 0.90, 'C': 0.80, 'D': 0.60, 'E': 0.40, 'F': 0.20, 'G': 0.10}
_SURF_APT_ACCEL = {'S': 1.05, 'A': 1.00, 'B': 0.90, 'C': 0.80, 'D': 0.70, 'E': 0.50, 'F': 0.30, 'G': 0.10}
_STYLE_APT_WIS = {'S': 1.10, 'A': 1.00, 'B': 0.85, 'C': 0.75, 'D': 0.60, 'E': 0.40, 'F': 0.20, 'G': 0.10}

_RECOVERY_KEYWORDS = ('回復', '回复', 'マエストロ', '円弧', '好転', '潜伏', 'クールダウン', '呼吸', '深呼吸', '休息', '栄養')

# Fan share multipliers by finishing rank (1-indexed)
_FAN_SHARE = {1: 1.00, 2: 0.60, 3: 0.40, 4: 0.25, 5: 0.18}
# Stat/SP reward scale by finishing rank for non-1st finishes
_REWARD_SHARE = {1: 1.00, 2: 0.80, 3: 0.65, 4: 0.50, 5: 0.45}


@dataclass(frozen=True)
class StoryRivalSpec:
    name: str
    # Offsets relative to the race's base NPC stat level: (spd, sta, pow, gut, wis)
    stat_delta: tuple[int, int, int, int, int]
    skill_count: int = 3
    recovery_count: int = 0
    style: str = '前列'


@dataclass(frozen=True)
class StoryRaceSpec:
    key: str
    turn: int
    name: str
    distance_m: int
    surface: str        # '草地' or '沙地'
    distance_type: str  # '短距离', '一哩', '中距离', '长距离'
    grade: str          # 'Debut', 'G1', 'G2', 'G3', 'URA'
    field_size: int
    base_stat: int      # typical NPC average stat at this career point
    rivals: tuple[StoryRivalSpec, ...] = ()


# Verified Chrono Genesis (クロノジェネシス / 时代创世) career schedule & story rivals
# Sources: GameTora & GameWith (turns 12,23,31,34,44,54,60,68,72 + URA 74,76,78)
CHRONO_GENESIS_RACES: dict[str, StoryRaceSpec] = {
    'debut': StoryRaceSpec(
        'debut', 12, '闪耀出道战', 1800, '草地', '一哩', 'Debut', 10, 175, (),
    ),
    'hanshin_jf': StoryRaceSpec(
        'hanshin_jf', 23, '阪神新手级赛马娘赛', 1600, '草地', '一哩', 'G1', 18, 290, (
            StoryRivalSpec('ダノンファンタジー(近似)', (35, 10, 25, 10, 20), skill_count=3),
        ),
    ),
    'oka_sho': StoryRaceSpec(
        'oka_sho', 31, '樱花赏', 1600, '草地', '一哩', 'G1', 18, 370, (
            StoryRivalSpec('グランアレグリア', (85, 15, 65, 25, 45), skill_count=5),
        ),
    ),
    'oaks': StoryRaceSpec(
        'oaks', 34, '奥克斯', 2400, '草地', '中距离', 'G1', 18, 400, (
            StoryRivalSpec('ラヴズオンリーユー', (95, 75, 55, 35, 50), skill_count=5, recovery_count=1),
            StoryRivalSpec('カレンブーケドール', (55, 65, 45, 35, 40), skill_count=4, recovery_count=1),
        ),
    ),
    'shuka_sho': StoryRaceSpec(
        'shuka_sho', 44, '秋华赏', 2000, '草地', '中距离', 'G1', 18, 470, (
            StoryRivalSpec('カレンブーケドール', (65, 55, 50, 35, 45), skill_count=5, recovery_count=1),
        ),
    ),
    'osaka_hai': StoryRaceSpec(
        'osaka_hai', 54, '大阪杯', 2000, '草地', '中距离', 'G1', 16, 540, (
            StoryRivalSpec('ラッキーライラック', (75, 60, 60, 40, 55), skill_count=6, recovery_count=1),
            StoryRivalSpec('ブラストワンピース', (60, 75, 65, 40, 45), skill_count=5, recovery_count=1),
        ),
    ),
    'takarazuka': StoryRaceSpec(
        'takarazuka', 60, '宝冢纪念', 2200, '草地', '中距离', 'G1', 18, 590, (
            StoryRivalSpec('ラッキーライラック', (75, 65, 60, 40, 55), skill_count=6, recovery_count=1),
            StoryRivalSpec('ブラストワンピース', (65, 75, 65, 45, 50), skill_count=6, recovery_count=1),
        ),
    ),
    'tenno_autumn': StoryRaceSpec(
        'tenno_autumn', 68, '天皇赏（秋）', 2000, '草地', '中距离', 'G1', 16, 650, (
            StoryRivalSpec('アーモンドアイ', (130, 80, 95, 65, 90), skill_count=8, recovery_count=1),
            StoryRivalSpec('ブラストワンピース', (65, 70, 65, 45, 50), skill_count=6, recovery_count=1),
        ),
    ),
    'arima': StoryRaceSpec(
        'arima', 72, '有马纪念', 2500, '草地', '长距离', 'G1', 16, 680, (
            StoryRivalSpec('ラヴズオンリーユー', (85, 85, 65, 45, 60), skill_count=7, recovery_count=1),
            StoryRivalSpec('カレンブーケドール', (75, 85, 60, 45, 55), skill_count=7, recovery_count=1),
            StoryRivalSpec('ラッキーライラック', (75, 80, 60, 45, 55), skill_count=6, recovery_count=1),
            StoryRivalSpec('ブラストワンピース', (70, 90, 70, 50, 50), skill_count=6, recovery_count=1),
        ),
    ),
    'ura_qualifier': StoryRaceSpec(
        'ura_qualifier', 74, 'URA预赛', 2000, '草地', '中距离', 'URA', 16, 630, (),
    ),
    'ura_semifinal': StoryRaceSpec(
        'ura_semifinal', 76, 'URA半决赛', 2000, '草地', '中距离', 'URA', 16, 690, (),
    ),
    'ura_final': StoryRaceSpec(
        'ura_final', 78, 'URA决赛', 2000, '草地', '中距离', 'URA', 18, 760, (
            StoryRivalSpec('ハッピーミーク', (85, 70, 75, 55, 70), skill_count=7, recovery_count=1),
        ),
    ),
}

CHARACTER_STORY_RACES: dict[str, dict[str, StoryRaceSpec]] = {
    'chrono-genesis': CHRONO_GENESIS_RACES,
}


def distance_category(distance_m: int) -> str:
    if distance_m <= 1400:
        return '短距离'
    if distance_m <= 1800:
        return '一哩'
    if distance_m <= 2400:
        return '中距离'
    return '长距离'


def _best_style(aptitudes: dict[str, str]) -> tuple[str, str]:
    order = {'S': 7, 'A': 6, 'B': 5, 'C': 4, 'D': 3, 'E': 2, 'F': 1, 'G': 0}
    best_name, best_grade = '前列', 'A'
    best_rank = -1
    for st in ('前列', '领头', '居中', '后追'):
        g = str(aptitudes.get(st, 'G')).upper()
        r = order.get(g, 0)
        if r > best_rank:
            best_rank = r
            best_name, best_grade = st, g
    return best_name, best_grade


def _grade_bonus(grade: str | None) -> int:
    return {'G1': 55, 'G2': 25, 'G3': 0, 'URA': 60, 'Debut': -20}.get(grade or '', 0)


def _turn_base_stat(turn: int, grade: str | None) -> int:
    # Smooth career curve from ~175 at turn 12 to ~720 at turn 78
    base = 120 + int(turn * 7.6) + _grade_bonus(grade)
    return max(140, min(800, base))


def _estimate_finish_seconds(
    *,
    stats: tuple[float, float, float, float, float],
    mood: int,
    surface_grade: str,
    dist_grade: str,
    style_grade: str,
    distance_m: int,
    skill_count: int,
    recovery_count: int,
    rng: random.Random,
) -> tuple[float, bool]:
    spd, sta, pwr, gut, wis = (max(1.0, float(x)) for x in stats)
    m = _MOOD_MULT.get(int(mood), 1.0)
    spd *= m
    sta *= m
    pwr *= m
    gut *= m
    wis *= m

    dist_mult = _DIST_APT_SPEED.get(dist_grade.upper(), 0.5)
    surf_mult = _SURF_APT_ACCEL.get(surface_grade.upper(), 0.5)
    style_mult = _STYLE_APT_WIS.get(style_grade.upper(), 0.5)

    base_speed = 20.0 - (distance_m - 2000.0) / 1000.0
    # Late-race top speed (Umamusume community formula)
    late_speed_bonus = math.sqrt(500.0 * spd) * dist_mult * 0.002 + (gut ** 0.597) * 0.0001
    # Acceleration contribution from power + surface aptitude
    accel_bonus = math.sqrt(500.0 * pwr) * surf_mult * 0.00055
    # Skill activation bonus scaled by effective wisdom
    eff_wis = max(1.0, wis * style_mult)
    act_rate = max(0.20, min(0.95, 1.0 - 90.0 / eff_wis))
    expected_skills = skill_count * act_rate
    skill_speed_bonus = min(0.85, expected_skills * 0.032)

    # Stamina HP vs distance drain (2400m Oaks / 2500m Arima require real stamina)
    hp = 0.8 * sta * 0.92 + distance_m + recovery_count * act_rate * 165.0
    # Approximate HP needed for full spurt at this distance
    required_hp = distance_m * (0.98 + max(0.0, (distance_m - 1600.0) / 3600.0)) + 0.08 * spd
    exhausted = hp < required_hp
    stamina_penalty = 0.0
    if exhausted:
        deficit = (required_hp - hp) / max(1.0, required_hp)
        stamina_penalty = min(2.6, deficit * 7.5)

    # Bad surface/distance aptitude penalty (e.g. G in Dirt or Short)
    apt_penalty = (1.0 - dist_mult) * 0.9 + (1.0 - surf_mult) * 0.6

    # Controlled race-day variance (start, positioning, traffic, late spurt)
    noise = rng.gauss(0.0, 0.07)

    eff_avg_speed = max(
        12.0,
        base_speed + 0.65 * late_speed_bonus + 1.25 * accel_bonus + skill_speed_bonus - stamina_penalty - apt_penalty + noise,
    )
    return distance_m / eff_avg_speed, exhausted


@dataclass(frozen=True)
class FieldRaceResult:
    rank: int
    field_size: int
    player_seconds: float
    exhausted: bool
    distance_m: int
    surface: str
    distance_type: str
    top3: tuple[tuple[str, float], ...]
    story_rivals: tuple[str, ...]
    rank_source: str = 'practice_field_simulation'


def resolve_race_spec(
    *,
    character_id: str,
    turn: int,
    key: str | None,
    optional_race=None,
    ura_stage: str | None = None,
) -> StoryRaceSpec:
    char_map = CHARACTER_STORY_RACES.get(character_id, CHRONO_GENESIS_RACES)
    if key and key in char_map:
        return char_map[key]
    if optional_race is not None:
        dist = int(getattr(optional_race, 'distance_m', None) or 2000)
        surf = str(getattr(optional_race, 'ground', None) or '草地')
        grade = str(getattr(optional_race, 'grade', None) or 'G2')
        name = str(getattr(optional_race, 'name', None) or '可选比赛')
        return StoryRaceSpec(
            key=str(getattr(optional_race, 'race_id', None) or f'opt_{turn}'),
            turn=turn,
            name=name,
            distance_m=dist,
            surface=surf,
            distance_type=distance_category(dist),
            grade=grade,
            field_size=18 if grade == 'G1' else 16,
            base_stat=_turn_base_stat(turn, grade),
            rivals=(),
        )
    # Fallback for unknown optional race
    return StoryRaceSpec(
        key=key or f'race_{turn}',
        turn=turn,
        name='可选比赛',
        distance_m=2000,
        surface='草地',
        distance_type='中距离',
        grade='G2',
        field_size=16,
        base_stat=_turn_base_stat(turn, 'G2'),
        rivals=(),
    )


def simulate_career_race(game, *, key: str | None, optional_race=None) -> FieldRaceResult:
    """Simulate a full career race field using deterministic draws from game.rng."""
    char_id = 'chrono-genesis'
    if getattr(game, 'content_identity', None):
        char_id = str(game.content_identity.get('character_id') or 'chrono-genesis')
    spec = resolve_race_spec(
        character_id=char_id,
        turn=game.turn,
        key=key,
        optional_race=optional_race,
        ura_stage=game.ura_stage,
    )
    # Derive an isolated deterministic RNG from game.rng without polluting caller stream heavily
    seed_bytes = sha256(f"field_sim:{game.turn}:{spec.key}:{game.rng.random()}:{game.rng.random()}".encode()).digest()
    race_rng = random.Random(int.from_bytes(seed_bytes[:8], 'big'))

    # Player inputs
    p_stats = tuple(float(x) for x in game.display_stats)
    apts = dict(getattr(game, 'aptitudes', {}) or {})
    surface_g = str(apts.get(spec.surface, 'A'))
    dist_g = str(apts.get(spec.distance_type, 'A'))
    _style_name, style_g = _best_style(apts)
    skills = list(getattr(game, 'skills', ()) or ())
    rec_count = sum(1 for s in skills if any(kw in str(s) for kw in _RECOVERY_KEYWORDS))

    p_sec, p_exhausted = _estimate_finish_seconds(
        stats=p_stats,
        mood=getattr(game, 'mood', 3),
        surface_grade=surface_g,
        dist_grade=dist_g,
        style_grade=style_g,
        distance_m=spec.distance_m,
        skill_count=len(skills),
        recovery_count=rec_count,
        rng=race_rng,
    )

    runners: list[tuple[float, str, bool]] = [(p_sec, '时代创世', True)]

    # Spawn named story rivals
    for rv in spec.rivals:
        rv_stats = tuple(max(80.0, spec.base_stat + d + race_rng.randint(-15, 15)) for d in rv.stat_delta)
        rv_sec, _ = _estimate_finish_seconds(
            stats=rv_stats,
            mood=race_rng.choice((3, 3, 4)),
            surface_grade='A',
            dist_grade='A',
            style_grade='A',
            distance_m=spec.distance_m,
            skill_count=rv.skill_count,
            recovery_count=rv.recovery_count,
            rng=race_rng,
        )
        runners.append((rv_sec, rv.name, False))

    # Fill remaining NPC field
    npc_count = max(1, spec.field_size - len(runners))
    for i in range(npc_count):
        tier_shift = race_rng.randint(-65, 35)
        npc_stats = tuple(max(60.0, spec.base_stat + tier_shift + race_rng.randint(-25, 25)) for _ in range(5))
        npc_skills = max(1, spec.turn // 14 + race_rng.randint(0, 2))
        npc_rec = 1 if spec.distance_m >= 2400 and race_rng.random() < 0.45 else 0
        npc_sec, _ = _estimate_finish_seconds(
            stats=npc_stats,
            mood=race_rng.choice((2, 3, 3, 4)),
            surface_grade='A',
            dist_grade='A',
            style_grade='A',
            distance_m=spec.distance_m,
            skill_count=npc_skills,
            recovery_count=npc_rec,
            rng=race_rng,
        )
        runners.append((npc_sec, f'NPC-{i + 1}', False))

    runners.sort(key=lambda item: item[0])
    player_rank = next(idx + 1 for idx, item in enumerate(runners) if item[2])
    top3 = tuple((name, round(sec, 2)) for sec, name, _ in runners[:3])
    return FieldRaceResult(
        rank=player_rank,
        field_size=len(runners),
        player_seconds=round(p_sec, 2),
        exhausted=p_exhausted,
        distance_m=spec.distance_m,
        surface=spec.surface,
        distance_type=spec.distance_type,
        top3=top3,
        story_rivals=tuple(r.name for r in spec.rivals),
    )


def fan_share_for_rank(rank: int) -> float:
    return _FAN_SHARE.get(rank, 0.10)


def reward_share_for_rank(rank: int) -> float:
    return _REWARD_SHARE.get(rank, 0.35)
