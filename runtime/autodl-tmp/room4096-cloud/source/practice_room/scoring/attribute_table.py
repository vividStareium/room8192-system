"""JP rating_formula (umamusume_ps 7bb6298, AGPL-3.0) on displayed stats."""
from functools import lru_cache

from practice_room.core import displayed
from practice_room.tw_data import get_tw_data


def _value(display, table):
    if display <= 0:
        return 0
    if display < len(table):
        return table[display]
    return table[-1] + (display - len(table) + 1) * (table[-1] - table[-2])


@lru_cache(maxsize=1)
def load_score_table():
    # Preserve the internal-unit lookup interface used by existing consumers.
    table = get_tw_data().config['game_mechanics']['rating']['stat_scores']
    return tuple(_value(displayed(value), table) for value in range(2801))


def attribute_score(stats, table):
    rules = get_tw_data().config['game_mechanics']['rating']
    table = load_score_table()
    total = sum(table[max(0, s)] if s < len(table) else _value(displayed(s), rules['stat_scores'])
                for s in stats)
    return min(rules['max_rank_score'], total)
