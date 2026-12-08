"""Shared turn and stat rules used by the practice coordinator and its adapters."""


def displayed(value):
    return value if value <= 1200 else 1200 + (value - 1200) // 2


def internal(value):
    return value if value <= 1200 else 1200 + (value - 1200) * 2


def apply_stat_gain(current, gain, cap):
    value = max(1, min(internal(cap), current + int(gain)))
    return value if value <= 1200 else value // 2 * 2


def is_summer_camp(turn):
    # Game.h:308-314 / preview.py. Source turns are zero-based.
    return 37 <= turn <= 40 or 61 <= turn <= 64
