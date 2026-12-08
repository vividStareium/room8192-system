"""TW Island voluntary calendar exposed through the existing Practice action IDs."""
from dataclasses import dataclass
from functools import lru_cache

# IDs already serialized by the room action encoder and Chrono hidden events.
_SLUGS = {
    625: "hopeful_stakes", 164: "nhk_mile_cup", 73: "yasuda_kinen",
    77: "queen_elizabeth_ii_cup", 79: "japan_cup", 78: "mile_championship",
    81: "arima_kinen", 4: "tenno_spring", 5: "victoria_mile",
}
_PROGRAM_IDS = {name: pid for pid, name in _SLUGS.items()}


def public_id(pid):
    return _SLUGS.get(pid, f"program:{pid}")


def program_id(ident):
    if type(ident) is int:
        return ident
    if not isinstance(ident, str):
        return None
    if ident in _PROGRAM_IDS:
        return _PROGRAM_IDS[ident]
    prefix, sep, digits = ident.partition(":")
    if prefix == "program" and sep and digits.isascii() and digits.isdecimal():
        return int(digits)
    return None


@dataclass(frozen=True, slots=True)
class OptionalRace:
    race_id: str
    name: str
    name_jp: str | None
    year: int
    month: int
    half: int
    turn: int
    grade: str
    ground: str
    distance_m: int
    distance_class: str
    first_fans_base: int
    required_fans: int
    venue: str
    eligibility_other: str | None
    sources: tuple[str, ...]


@lru_cache(maxsize=72)
def _slot(turn):
    from practice_room.races.tw_career import GROUND, calendar
    cal = calendar()
    date = cal.turns[turn]
    entries = []
    for pid in cal.optional[turn]:
        p = cal.programs[pid]
        entries.append(OptionalRace(
            public_id(pid), p.name, None, date["year"], date["month"], date["half"], turn,
            {100: "G1", 200: "G2", 300: "G3", 800: "maiden", 900: "debut"}.get(p.grade, str(p.grade)),
            GROUND[p.ground], p.distance, p.category, cal.first_fans[p.fan_set], p.required_fans,
            str(p.track_id), None, ("TW races.json",)))
    return tuple(entries)


def races_at(turn, *, game=None):
    if type(turn) is not int or not 1 <= turn <= 72:
        raise ValueError("turn must be an integer in 1..72")
    rows = _slot(turn)
    if game is None:
        return rows
    if game.turn != turn:
        raise ValueError("race catalogue belongs to another turn")
    from practice_room.races.tw_career import optional_program_ids
    eligible = set(optional_program_ids(game))
    return tuple(row for row in rows if program_id(row.race_id) in eligible)


def race_at(turn, race_id):
    pid = program_id(race_id)
    return next((r for r in races_at(turn) if program_id(r.race_id) == pid), None)


def base_fans(turn, race_id=None, *, rank=1):
    if type(rank) is not int or rank < 1:
        raise ValueError("rank must be a positive integer")
    race = race_at(turn, race_id)
    if race is None:
        return None
    from practice_room.races.tw_career import calendar
    from practice_room.tw_data import get_tw_data
    fan_set = calendar().programs[program_id(race.race_id)].fan_set
    return get_tw_data().config["game_mechanics"]["races"]["fan_sets"][str(fan_set)].get(str(rank))


def fan_requirement_met(turn, race_id, fans=None):
    if fans is not None and (type(fans) is not int or fans < 0):
        raise ValueError("fans must be nonnegative or None")
    race = race_at(turn, race_id)
    return None if race is None or fans is None else fans >= race.required_fans


def __getattr__(name):
    if name == "RACES":
        return tuple(r for turn in range(1, 73) for r in races_at(turn))
    raise AttributeError(name)
