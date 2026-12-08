"""Autoregressive opening-deck actions for offline Japan Cup PPO.

Start with (LOCKED_CARD,), sample one option from each successive legal set,
and append the option's choice. Call final_slots once the prefix has six cards.
Use active_team_space(snapshot) to apply enabled and archived profile settings.
"""

from practice_room.content.user_island import DEFAULT_DECK

from . import jc_joint_v3_state as state
from .jc_joint_actions import ACTOR, LOCKED_CARD, final_slots


__all__ = ('LOCKED_CARD', 'card_options', 'reference_id', 'final_slots')


def card_options(space, chosen):
    """Return all legal next cards in v3 ID/level order, or [] at six cards."""
    chosen = tuple(chosen)
    if LOCKED_CARD not in chosen:
        raise ValueError('塔克 Lv50 须预先锁定')
    return state.card_options(space, chosen)


def reference_id(space, chosen, options):
    """Prefer the first legal original card, then the smallest legal ID/level."""
    legal = set(space.legal(tuple(chosen)))
    ids = {
        row['choice']: row['id']
        for row in options
        if row['choice'] in legal and space.cards[row['choice']][0] != ACTOR
    }
    if not ids:
        raise ValueError('当前没有可作为参考的合法支援卡')
    preferred = next((card for card in DEFAULT_DECK if card in ids), None)
    return ids[min(ids) if preferred is None else preferred]
