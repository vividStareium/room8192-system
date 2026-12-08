"""Offline Island ending event references; no race simulation or state mutation.

Amounts are raw integer event rewards, without support bonuses, caps, or hint
conversion. They are community references, not verified Taiwan observations.
The three URA race rewards belong to race_rules, not this module. First place,
if supplied by a caller elsewhere, is only a simulation assumption.
final_evaluation is a whole-event reference, incompatible with applying the
current practice engine's partially settled event again: engine already grants
the evaluation HP recovery. Never add this entire Reward to that engine state.
An external, independently verified per-field ledger is needed for any merge.
"""
from dataclasses import dataclass

ISLAND_SOURCE = 'https://wikiwiki.jp/vip_umamusu/無人島へようこそ%20-DESIGN%20YOUR%20ISLAND-'
ALL_EVALUATIONS_SOURCE = 'https://wikiwiki.jp/sppenpen/スキル(速度6)'
TUCKER_SOURCE = 'https://wikiwiki.jp/vip_umamusu/タッカーブライン【本能は吼えているか！？】'


@dataclass(frozen=True)
class Reward:
    """One event's raw reward. None is unknown; hints are (name, level)."""
    event_id: str
    stats: tuple[int, int, int, int, int]  # speed, stamina, power, guts, wisdom
    skill_points: int
    hint: tuple[str, int] | None = None
    vital: int | None = None
    director_bond: int | None = None


@dataclass(frozen=True)
class Result:
    status: str  # reference, partial, conflict, unknown, ineligible, already_settled
    reward: Reward | None
    candidates: tuple[Reward, ...]
    sources: tuple[str, ...]
    note: str


FINAL_EVALUATION = Reward('island_final_evaluation', (35,)*5, 300,
                          ('全身全霊', 1), director_bond=5)
ENDING_HIGH = Reward('island_scenario_ending', (55,)*5, 540, ('本能の懸け橋', 1))
ENDING_LOW = Reward('island_scenario_ending', (45,)*5, 420, ('あるがままに', 3))
TUCKER_COMPLETE = Reward('tucker_ending', (15, 15, 0, 15, 0), 50)
TUCKER_INCOMPLETE = Reward('tucker_ending', (10, 10, 0, 10, 0), 40)


def _tri(value, name):
    if value is not None and type(value) is not bool:
        raise ValueError(f'{name} must be bool or None')


def _already(event_id, settled):
    if isinstance(settled, (str, bytes)):
        raise ValueError('settled must be a collection of event IDs')
    return event_id in settled


def final_evaluation(*, great_success=None, excess_development=None, settled=()):
    """Final evaluation great-success event; excess Pt is nonnegative integer.

    Recovery is min(30, excess_development // 8), a community integer-floor
    interpretation, before HP caps or other modifiers. Missing excess remains
    unknown. Lesser evaluation rewards are not established here.

    This is the whole event, not a pending-field delta. The practice engine
    already applies evaluation recovery; do not add this reward on top of it.
    If any fields from a partial result are applied, caller must mark the whole
    event ID settled before retrying. This prevents replay of stats/points but
    also prevents recovering unknown fields without a separate field ledger.
    """
    _tri(great_success, 'great_success')
    if excess_development is not None and (type(excess_development) is not int or excess_development < 0):
        raise ValueError('excess_development must be a nonnegative integer or None')
    if _already(FINAL_EVALUATION.event_id, settled):
        return Result('already_settled', None, (), (ISLAND_SOURCE,), 'Do not settle this event again.')
    if great_success is not True:
        return Result('unknown', None, (), (ISLAND_SOURCE,), 'Lesser or unknown evaluation event is unverified.')
    vital = None if excess_development is None else min(30, excess_development // 8)
    r = Reward(FINAL_EVALUATION.event_id, FINAL_EVALUATION.stats, 300,
               FINAL_EVALUATION.hint, vital, 5)
    return Result('partial' if vital is None else 'reference', r, (), (ISLAND_SOURCE,),
                  'Whole-event reference; incompatible with adding to the current practice engine, which already applies HP. '
                  'HP rounding/cap and Taiwan applicability unverified; no state cap applied.')


def scenario_ending(*, final_great=None, all_great=None, rule=None, settled=()):
    """Return ending candidates, or choose only under an explicit source rule.

    rule='final_evaluation' uses final_great; rule='all_evaluations' uses
    all_great. Source statements differ and the all-evaluations source is
    tentative. Without a rule, a branch is returned only when both agree.
    all_great=True implies final_great=True; final_great=False implies
    all_great=False. False all_great does not imply final failure.
    Insufficient input is unknown; conflict requires two known opposing
    source-rule results. This function does not establish event eligibility.
    """
    _tri(final_great, 'final_great')
    _tri(all_great, 'all_great')
    if rule not in (None, 'final_evaluation', 'all_evaluations'):
        raise ValueError('unknown source rule')
    if all_great is True and final_great is False:
        raise ValueError('all evaluations cannot succeed if final did not')
    if all_great is True:
        final_great = True
    if final_great is False:
        all_great = False
    sources = (ISLAND_SOURCE, ALL_EVALUATIONS_SOURCE)
    if _already(ENDING_HIGH.event_id, settled):
        return Result('already_settled', None, (), sources, 'High and low are the same event; do not settle twice.')
    if rule is None:
        selected = final_great if final_great is not None and final_great == all_great else None
    else:
        selected = final_great if rule == 'final_evaluation' else all_great
    if selected is None:
        conflict = rule is None and final_great is not None and all_great is not None and final_great != all_great
        return Result('conflict' if conflict else 'unknown', None,
                      (ENDING_HIGH, ENDING_LOW), sources,
                      'Ending eligibility and community condition remain unverified; candidates are mutually exclusive.')
    return Result('reference', ENDING_HIGH if selected else ENDING_LOW, (), sources,
                  'Community conditional reference, not an observed event; source conditions differ and eligibility is unverified.')


def tucker_ending(*, initial_goals_met=None, outings_complete=None,
                  card_present=None, settled=()):
    """SSR friend-card base event; all three inputs are True/False/None.

    Reward amounts exclude event-effect bonuses and scenario-link differences.
    Island-specific applicability remains unknown even if inputs are True.
    """
    for value, name in ((initial_goals_met, 'initial_goals_met'),
                        (outings_complete, 'outings_complete'), (card_present, 'card_present')):
        _tri(value, name)
    sources = (TUCKER_SOURCE, ISLAND_SOURCE)
    if _already(TUCKER_COMPLETE.event_id, settled):
        return Result('already_settled', None, (), sources, 'Complete and incomplete are the same event; do not settle twice.')
    if initial_goals_met is False or card_present is False:
        return Result('ineligible', None, (), sources, 'Generic card event precondition not met.')
    choices = (TUCKER_COMPLETE, TUCKER_INCOMPLETE) if outings_complete is None else (
        TUCKER_COMPLETE if outings_complete else TUCKER_INCOMPLETE,)
    return Result('unknown', None, choices, sources,
                  'Generic SSR base candidates only: Island trigger/link applicability and support bonus are unverified.')
