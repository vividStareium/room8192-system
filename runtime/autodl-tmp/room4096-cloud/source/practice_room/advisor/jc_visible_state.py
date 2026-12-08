"""V1 player-visible state shared once by the candidates at a Practice stop.

The 94 scalars use features.GLOBAL_FIELDS in its published order. Each item
has 24 float coordinates, encoded by jc_visible_room.item_row. For skill
items the primary identity is the exact displayed/stored spelling and the
related identity is its canonical skill key. The kind distinguishes a learned
entry, a hint-panel entry, inherited hint evidence, inherited ownership, and
an inherited identity conflict. Hint rows carry their recorded level on the
same asinh(value) / 4 scale as other item values.
The panel may already include inherited hint levels; its row describes what
the panel shows, independently of any recorded provenance. Unordered holdings
and maps are sorted by name and never truncated.
"""

from math import isfinite

from engine import skill_id
from . import features, jc_coach_runner
from . import jc_feature_expansion as _v2_exp
from . import jc_visible_room

SCHEMA = 'jc-visible-state/v1'
GLOBAL_FIELDS = features.GLOBAL_FIELDS
GLOBAL_DIM = 104
ITEM_DIM = 24


def _skill_items(game):
    for name in sorted(game.skills):
        yield jc_visible_room.item_row('learned_skill', name, skill_id(name))
    for kind, panel in (('panel_hint', game.hints), ('inherited_hint', game.inherited_hints)):
        for name, level in sorted(panel.items()):
            yield jc_visible_room.item_row(kind, name, skill_id(name), (level,))
    for kind, names in (('inherited_learned', game.inherited_learned),
                        ('inherited_conflict', game.inherited_hint_conflicts)):
        for name in sorted(names):
            yield jc_visible_room.item_row(kind, name, skill_id(name))


def encode(game, kind, *, room=False, room_draft=None, room_policy=None, _pack_checks_rows=False):
    """Read the currently visible global and item rows, without progressing the game."""
    if room:
        jc_visible_room.require_room_deck(game)
    special = room and not game.done and not game.failed and (
        kind == 'event' and bool(game.pending_events)
        or kind == 'turn' and not game.pending_events and not game.turn_in_progress
        and jc_coach_runner.runner._conflict(game) is not None)
    if not special:
        jc_coach_runner._require_pool_stop(game, kind)
    config = game._config().values
    # This is the exact scalar extractor used by features.encode on turns.
    # It reads no card positions, training previews, pending outcomes or RNG.
    global_row = _v2_exp.expand_global_row(game, list(map(float, features._global(game, config, config['CAPS']))))
    from .jc_visible_cache import list_cached
    skill_key = (tuple(sorted(game.skills)), tuple(sorted(game.hints.items())),
                 tuple(sorted(game.inherited_hints.items())), tuple(sorted(game.inherited_learned)),
                 tuple(sorted(game.inherited_hint_conflicts)))
    skill_rows = list_cached(game, 'skill-items', skill_key, lambda: list(_skill_items(game)))
    items = [*skill_rows, *jc_visible_room.room_items(
        game, kind, room=room, room_draft=room_draft, room_policy=room_policy)]
    if not _pack_checks_rows:
        if len(global_row) != GLOBAL_DIM or not all(map(isfinite, global_row)):
            raise ValueError('Invalid visible global observation')
        if any(len(row) != ITEM_DIM or not all(map(isfinite, row)) for row in items):
            raise ValueError('Invalid visible item observation')
    return {'global': global_row, 'items': items}


def with_visible_state(game, kind, options):
    """Attach one marker; packers locate its key, independently of option order."""
    if kind == 'deck':
        return options
    if not options or any('visible_state' in option for option in options):
        raise ValueError('Expected an unmarked, nonempty legal candidate set')
    return [dict(options[0], visible_state=encode(game, kind)), *options[1:]]


def with_room_state(game, kind, options, *, room_draft=None, room_policy=None, _pack_checks_rows=False):
    """Attach once after the router assembles every room action."""
    if kind == 'deck':
        return options
    if (not options or any('visible_state' in option for option in options)
            or (not _pack_checks_rows and len({str(option['id']) for option in options}) != len(options))):
        raise ValueError('Expected a complete, unmarked room candidate set with unique IDs')
    payload = encode(game, kind, room=True, room_draft=room_draft, room_policy=room_policy,
                     _pack_checks_rows=_pack_checks_rows)
    return [dict(options[0], visible_state=payload), *options[1:]]
