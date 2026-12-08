"""Compatibility values for the default offline practice preset.

The authoritative definitions are in content/. New consumers should load a
ContentBundle and call make_legacy_data for each independent game.
"""
from pathlib import Path

from practice_room.content import load_content as _load_content

ROOT = Path(__file__).resolve().parent / 'shared-project'
_legacy = _load_content().make_legacy_data()
LABELS = _legacy['LABELS']
ACTIONS = _legacy['ACTIONS']
FACILITIES = _legacy['FACILITIES']
INITIAL = _legacy['INITIAL']
GROWTH = _legacy['GROWTH']
CAPS = _legacy['CAPS']
APTITUDES = _legacy['APTITUDES']
OWN_SKILLS = _legacy['OWN_SKILLS']
GOALS = _legacy['GOALS']
PLAN_TURNS = _legacy['PLAN_TURNS']
EVAL_TURNS = _legacy['EVAL_TURNS']
SPACE = _legacy['SPACE']
EVAL_STATUS = _legacy['EVAL_STATUS']
EVAL_PT = _legacy['EVAL_PT']
EVAL_BONUS = _legacy['EVAL_BONUS']
CARDS = _legacy['CARDS']
TRAINING_HINT_SKILLS = _legacy['TRAINING_HINT_SKILLS']
LEGACIES = _legacy['LEGACIES']
NON_SKILL_FACTORS = _legacy['NON_SKILL_FACTORS']
BASE_PROB = _legacy['BASE_PROB']
NOTES = _legacy['NOTES']
del _legacy


def card(name, title, typ, friendship, training, motivation, bond, specialty, bonus,
         race, fans, hint_lv=0, hint_rate=0, initial=None, **extra):
    return dict(name=name, title=title, type=typ, level=45 if typ == 3 else 50,
                rarity='SR' if typ == 3 else 'SSR', friendship=friendship, training=training,
                motivation=motivation, bond=bond, specialty=specialty, bonus=bonus,
                race=race, fans=fans, hint_lv=hint_lv, hint_rate=hint_rate,
                initial=initial or [0]*5, **extra)


def factors(blue, red, green, races, whites):
    out = []
    for kind, entries in [('blue',blue),('red',red),('green',green),('race',races),('white',whites)]:
        for entry in entries.split('|'):
            if entry:
                name, stars = entry.rsplit(':', 1)
                out.append(dict(kind=kind, name=name, stars=int(stars)))
    return out
