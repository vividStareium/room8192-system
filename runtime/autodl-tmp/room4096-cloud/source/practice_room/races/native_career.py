"""Build a full career field and run the project's persistent Rust simulator."""
import atexit
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
from queue import Empty, Queue
from threading import Lock, Thread

_GUARD = Lock()
_PROCESS = None
_KEY = None


@lru_cache(maxsize=1)
def _default_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "career_races").is_dir():
            return parent
    raise FileNotFoundError("set UMA_TW_ROOT to the installed career bundle")


@lru_cache(maxsize=1)
def _root():
    override = os.environ.get("UMA_TW_ROOT")
    return Path(override).resolve() if override else _default_root()


@lru_cache(maxsize=4)
def _fields_dir(data_dir=None):
    if data_dir is not None:
        return Path(data_dir).resolve() / "career_races"
    override = os.environ.get("UMA_CAREER_RACES_DIR")
    return Path(override).resolve() if override else _root() / "data" / "career_races"


@lru_cache(maxsize=4)
def _field_module(directory):
    path = directory / "field.py"
    spec = importlib.util.spec_from_file_location("uma_career_field", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pioneer_scenario_data(game):
    """JP Pioneer snapshot exports the sum of settled plan totals (type 11001)."""
    totals = getattr(game, "island_point_totals", None)
    settled = getattr(game, "evaluation_settled_turns", None)
    if totals is None and settled is not None and not settled:
        totals = ()
    if (not isinstance(totals, (list, tuple)) or settled is None
            or len(totals) != len(settled) or any(type(x) is not int or x < 0 for x in totals)):
        return []
    return [{"type": 11001, "value": sum(totals)}]


def _player(game):
    from practice_room.tw_data import get_tw_data
    from skill_prices import tw_skill_id

    master = get_tw_data()
    card = master.character_by_id[113301]
    if game._config().identity["character_id"] != "chrono-genesis":
        raise ValueError("no Taiwan card binding for this trainee")
    learned = []
    for name in game.skills:
        sid = tw_skill_id(name, inherited=name in game.inherited_learned)
        if sid is None:
            raise ValueError(f"learned skill has no Taiwan ID: {name}")
        level = min(6, game.unique_initial_level + game.unique_level_delta) if sid == 101331 else 1
        learned.append({"skill_id": sid, "level": level})

    def grades(*names):
        return ["GFEDCBAS".index(game.aptitudes[name]) + 1 for name in names]

    return dict(zip(("speed", "stamina", "pow", "guts", "wiz"), game.display_stats, strict=True),
                chara_id=card["chara_id"], card_id=card["card_id"], motivation=game.mood,
                rarity=game.unique_stars, skills=learned, fan_count=game.fans_estimate,
                scenario_data_array=pioneer_scenario_data(game),
                single_mode_win_count=sum(row.get("rank") == 1 for row in game.race_results),
                running_style=getattr(game, "running_style", card["source"]["card_data"]["running_style"]),
                proper_distance=grades("短距离", "一哩", "中距离", "长距离"),
                proper_ground=grades("草地", "沙地"), proper_running_style=grades("领头", "前列", "居中", "后追"))


def build_request(game, program_id, *, seed, data_dir=None):
    """Use field.py's seeded draw. Never attach assets or a process to the game."""
    directory = _fields_dir(data_dir)
    player = _player(game)
    field = _field_module(directory).build_field(
        program_id, game.turn, player["chara_id"], seed, data_dir=directory,
        branch_flags=getattr(game, "rival_flags", ()))
    horses = []
    for opponent in field["opponents"]:
        horse = {k: opponent[k] for k in (
            "chara_id", "mob_id", "speed", "stamina", "pow", "guts", "wiz", "motivation",
            "proper_distance", "proper_ground", "proper_running_style", "running_style", "skills")}
        for key in ("card_id", "rarity", "talent_level", "fan_count", "npc_type", "final_grade", "scenario_data_array",
                    "overseas_aptitude_levels", "uaf_final_wins"):
            if key in opponent:
                horse[key] = opponent[key]
        horses.append(horse)
    index = field["player_index"]
    if type(index) is not int or not 0 <= index <= len(horses) or field["entry_num"] != 1 + len(horses):
        raise ValueError("incomplete career field or invalid player gate")
    horses.insert(index, player)

    # Community career reference (single_mode_team.py), stable ties in field order.
    for h in horses:
        h["popularity_mark_rank"] = []
    for stat in ("speed", "stamina", "pow"):
        for rank, gate in enumerate(sorted(range(len(horses)), key=lambda i: -horses[i][stat]), 1):
            horses[gate]["popularity_mark_rank"].append(rank)
            if stat == "speed":
                horses[gate]["popularity"] = rank
    return dict(((key, field[key]) for key in ("course_set_id", "race_instance_id", "weather",
                "season", "time", "ground_condition")), horses=horses, player_index=index,
                program_id=program_id, seed=seed)


def _close():
    global _PROCESS, _KEY
    proc, _PROCESS, _KEY = _PROCESS, None, None
    if proc is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def _after_fork():
    # Closing inherited descriptors preserves the parent's native process.
    global _PROCESS, _KEY, _GUARD
    if _PROCESS is not None:
        _PROCESS.stdin.close()
        _PROCESS.stdout.close()
    _PROCESS, _KEY, _GUARD = None, None, Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(_close)


@lru_cache(maxsize=4)
def _backend_paths(data_dir):
    root = _root()
    exe = "career_races.exe" if os.name == "nt" else "career_races"
    return (Path(os.getenv("UMA_CAREER_BINARY", root / "native" / "career_races" / exe)).resolve(),
           Path(data_dir or os.getenv("UMA_CAREER_NATIVE_DATA", _fields_dir() / "native")).resolve(),
           Path(os.getenv("UMA_CAREER_SKILL_CATALOG", root / "data" / "native_skills" / "catalog.json")).resolve())


def _start(key):
    global _PROCESS, _KEY
    _close()
    proc = subprocess.Popen(key, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _PROCESS = proc
    # Startup may fail before reading stdin. Read its structured error or EOF.
    answer = Queue(maxsize=1)
    def read_ready():
        try:
            answer.put(proc.stdout.readline())
        except OSError as exc:
            answer.put(exc)
    try:
        Thread(target=read_ready, daemon=True).start()
        proc.stdin.write(b"[]\n")
        proc.stdin.flush()
        try:
            line = answer.get(timeout=30)
        except Empty:
            raise TimeoutError("native career preload exceeded 30 seconds") from None
        if isinstance(line, OSError):
            raise line
        if not line:
            raise RuntimeError(f"native career preload exited before acknowledgement: {proc.poll()}")
        ready = json.loads(line)
        if ready != {"results": []}:
            raise RuntimeError(f"native career preload failed: {ready}")
        _KEY = key
    except BaseException:
        proc.kill()
        _close()
        raise


def prepare(*, data_dir=None):
    """Load immutable field and course assets and await a real empty-batch reply."""
    key = _backend_paths(data_dir)
    with _GUARD:
        if _KEY == key and _PROCESS is not None and _PROCESS.poll() is None:
            return
        directory = _fields_dir()
        _field_module(directory)._load(directory)
        _start(key)


def simulate_batch(requests, *, data_dir=None):
    global _PROCESS, _KEY
    requests = list(requests)
    prepare(data_dir=data_dir)
    if not requests:
        return []
    key = _backend_paths(data_dir)
    payload = json.dumps(requests, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with _GUARD:
        if key != _KEY or _PROCESS is None or _PROCESS.poll() is not None:
            _start(key)
        try:
            _PROCESS.stdin.write(payload)
            _PROCESS.stdin.flush()
            line = _PROCESS.stdout.readline()
            if not line:
                raise RuntimeError("native career backend exited before sending results")
            reply = json.loads(line)
        except (OSError, ValueError, RuntimeError):
            _close()
            raise
    if "error" in reply:
        raise ValueError(reply["error"])
    rows = reply["results"]
    if len(rows) != len(requests):
        raise ValueError("incomplete native batch")
    return rows


def simulate_race(request, *, data_dir=None):
    return simulate_batch([request], data_dir=data_dir)[0]
