"""Chrono Genesis training opponents: public leads, NOT fixed or strongest proof.

No complete race-specific five-stat/aptitude/skill profile has been verified for
Taiwan Island. Empty candidates mean unresearched/unknown, not no opponent.
GameTora says these rivals may appear. Sources are community references.
Wikiwiki's Arima line says 11-late; race_rules.py's turn 72 remains authoritative
for this practice room. Do not silently resolve this source conflict.
"""
from dataclasses import dataclass
from race_rules import GOALS

GAMETORA = 'https://gametora.com/ja/umamusume/characters/chrono-genesis'
GAME8 = 'https://game8.jp/umamusume/697314'
WIKI = 'https://wikiwiki.jp/sppenpen/%E3%82%AF%E3%83%AD%E3%83%8E%E3%82%B8%E3%82%A7%E3%83%8D%E3%82%B7%E3%82%B9'
PADDOCK = 'https://w.atwiki.jp/aniwotawiki/pages/59092.html'

@dataclass(frozen=True)
class RivalLead:
    name: str
    evidence: str
    sources: tuple[str, ...]
    reported_skills: tuple[str, ...] = ()
    partial_stats: str = 'exact five stats not established'
    aptitude: str = 'unknown for this race/version'
    skills_complete: bool = False

@dataclass(frozen=True)
class RaceEvidence:
    key: str
    distance: int | None
    candidates: tuple[RivalLead, ...]
    note: str


def lead(name, *sources, evidence='reported rival, fixed presence and strongest unproven', skills=(), stats='exact five stats not established'):
    return RivalLead(name, evidence, sources, skills, stats)

_DATA = {
    'oka_sho': (lead('グランアレグリア', GAMETORA, WIKI, GAME8, PADDOCK,
        evidence='reported rival and strong opponent; strongest and fixed presence unproven',
        skills=('ハイボルテージ', 'トキメキハート', 'マイルの支配者'),
        stats='paddock commentary: average C to C+; individual exact values unknown'),),
    'oaks': (lead('カレンブーケドール', GAMETORA, WIKI),
             lead('ラヴズオンリーユー', GAMETORA, WIKI, GAME8, PADDOCK,
                  evidence='reported rival and strong opponent; strongest and fixed presence unproven',
                  skills=('王手', '唯一無二', 'ストレートハート'),
                  stats='paddock commentary: speed above B; other stats C to C+; exact values unknown')),
    'shuka_sho': (lead('カレンブーケドール', GAMETORA, WIKI),),
    'osaka_hai': (lead('ラッキーライラック', GAMETORA, WIKI), lead('ブラストワンピース', GAMETORA, WIKI)),
    'takarazuka': (lead('ラッキーライラック', GAMETORA, WIKI), lead('ブラストワンピース', GAMETORA, WIKI)),
    'tenno_autumn': (lead('アーモンドアイ', WIKI, GAME8,
                      evidence='reported rival and strong opponent; strongest and fixed presence unproven'),
                     lead('ブラストワンピース', WIKI)),
    'arima': tuple(lead(name, WIKI) for name in ('ブラストワンピース', 'カレンブーケドール', 'ラッキーライラック', 'ラヴズオンリーユー')),
}
_NOTE = ('All profiles incomplete: exact race/version-specific five stats, surface/distance/style aptitude, '
         'style, complete skills and strength ordering unknown. No default opponent is selected.')
RACES = {goal.key: RaceEvidence(goal.key, goal.distance, _DATA.get(goal.key, ()), _NOTE)
         for goal in GOALS}
for key in ('ura_qualifier', 'ura_semifinal', 'ura_final'):
    RACES[key] = RaceEvidence(key, None, (), _NOTE + ' URA distance and opponents not established.')


def evidence_for(key):
    """Return evidence, or None for an unknown key. Never manufactures a profile."""
    return RACES.get(key)
