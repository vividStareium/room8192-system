"""G10 practice evolution facts v1; detached offline source-model snapshot.

No player input, engine mutations, skill actions, or TW accuracy claim.
"""
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from evolution_rules import Facts, RULES
from skill_prices import BWIKI_ROWS, BWIKI_JP_ROWS, CANONICAL_GROUPS
from data import EVAL_TURNS
from race_rules import GOALS
from optional_races import RACES
from practice_room.skills.binding import bind

VERSION = 'g10-evolution-facts/3'
_IDS = frozenset(x for rule in RULES.values() for x in (rule.original_id, rule.evolved_id))


def controlled_history(state, owned, idx, practice_marker, *, binding=None):
    """New-episode practice ledger, reconciled with exact current identities."""
    history, skills = state.get('evolution_history'), state.get('skills')
    in_scope = (binding.history_compatible if binding is not None else
                practice_marker and state.get('practice_character_identity') == '时代创世')
    if (not in_scope
            or type(history) is not dict or set(history) != {'version', 'records'}
            or type(history['version']) is not int or history['version'] != 2
            or type(history['records']) is not list or type(skills) is not list):
        return None
    def ids(name):
        if type(name) is not str:
            return set()
        key = name.replace('○', '◯').replace('〇', '◯')
        return ({key} if any(row[1] == key for row in BWIKI_ROWS) else set()) if key.isascii() and key.isdigit() else idx.get(key, set())
    inherited = state.get('inherited_learned')
    if type(inherited) is not set or any(type(name) is not str or len(ids(name)) != 1 for name in inherited):
        return None
    # An inherited identity must still be present in the owned skill ledger.
    if any(sum(ids(name) == ids(inherited_name) for name in skills) != 1
           for inherited_name in inherited):
        return None
    targets, originals = set(), set()
    for record in history['records']:
        if type(record) is not dict or set(record) != {'kind', 'original_id', 'target_id', 'original_name', 'target_name'}:
            return None
        target = record['target_id']
        rule = RULES.get(target) if type(target) is str else None
        if (rule is None or (binding is not None and target not in binding.evolution_ids)
                or record['kind'] != rule.kind or record['original_id'] != rule.original_id
                or target in targets or rule.original_id in originals
                or ids(record['original_name']) != {rule.original_id}
                or ids(record['target_name']) != {target}
                or owned.get(rule.original_id) is not False or owned.get(target) is not True
                or sum(ids(name) == {target} for name in skills) != 1
                or any(target in ids(name) and ids(name) != {target} for name in skills)):
            return None
        targets.add(target)
        originals.add(rule.original_id)
    for target, rule in RULES.items():
        if owned.get(target) is None or (owned.get(target) is True and target not in targets):
            return None
        matches = [ids(name) for name in skills]
        if sum(x == {rule.original_id} for x in matches) > 1 or any(rule.original_id in x and x != {rule.original_id} for x in matches):
            return None
    used = sum(RULES[target].kind == 'scenario' for target in targets)
    return used if used <= 2 else None


@cache
def _index():
    """Build the read-only skill-name index for the loaded catalog."""
    names = {}
    def add(name, sid):
        if isinstance(name, str) and name:
            names.setdefault(name.replace('○', '◯').replace('〇', '◯'), set()).add(sid)
    for row in BWIKI_ROWS:
        for name in (row[0], row[2], row[3]):
            add(name, row[1])
    for sid, jp, tw in BWIKI_JP_ROWS:
        add(jp, sid)
        add(tw, sid)
    # Alias groups may bridge existing exact identities, but never resolve a conflict.
    for canonical, aliases in CANONICAL_GROUPS.items():
        members = (canonical, *aliases)
        candidates = set().union(*(names.get(x.replace('○', '◯').replace('〇', '◯'), set()) for x in members))
        for name in members:
            for sid in candidates:
                add(name, sid)
    return MappingProxyType({name: frozenset(ids) for name, ids in names.items()})


_DISTANCE_CHAINS = {
    'middle': (('201102', '201101', '201103'), ('201112', '201111', '201113')),
    'long': (('201172', '201171', '201173'), ('201182', '201181', '201183')),
}

# Exact identities from the checked-in BWiki snapshot, not name patterns.
# Front restrictions are source-backed; speed membership is a deliberately
# limited practice default: the six straight/corner families below. The source
# snapshot has no effect-type field and cannot prove a complete speed taxonomy.
# See docs/modularization/EVOLUTION-CLASSIFICATIONS-20261113.md.
CLASSIFICATION_VERSION = 'evolution-classification-practice/1'
_FRONT_CHAINS = (('201312', '201311', '201313'),
                 ('201322', '201321', '201323'),
                 ('202982', '202981'))
_SPEED_CHAINS = (_FRONT_CHAINS[0], _FRONT_CHAINS[1],
                 *_DISTANCE_CHAINS['middle'], *_DISTANCE_CHAINS['long'])


def classification_practice_counts(skills, idx, *, unique_name=None):
    """Conservative family counts, never an exhaustive skill classification.

    Practice retains purchased predecessors in skills. Distinct tiers of one
    family therefore contribute at most one, including a held gold upgrade.
    Duplicate identities (even aliases outside the whitelist), ambiguity and
    malformed entries invalidate BOTH counts so an OR cannot hide pollution.
    The separately bound own unique is excluded, not guessed from its name.
    """
    unknown = {'front': None, 'speed': None}
    if type(skills) is not list:
        return unknown
    rows = {row[1]: row for row in BWIKI_ROWS}
    found, unique_ids = set(), set()
    for name in skills:
        if type(name) is not str:
            return unknown
        key = name.replace('○', '◯').replace('〇', '◯')
        ids = ({key} if key in rows else set()) if key.isascii() and key.isdigit() else idx.get(key, set())
        # The default own unique shares a display name with its inherited form.
        # A validated binding distinguishes that one slot; it must not hide an
        # ordinary/target candidate, a repeated slot or an additional ID alias.
        if (name == unique_name and skills.count(name) == 1 and ids
                and all(sid in rows and rows[sid][4] in ('独特', '普通·继承') for sid in ids)):
            if found & ids:
                return unknown
            unique_ids = set(ids)
            continue
        if len(ids) != 1:
            return unknown
        sid = next(iter(ids))
        if sid not in rows or sid in found or sid in unique_ids:
            return unknown
        found.add(sid)
    return {category: sum(bool(found.intersection(chain)) for chain in chains)
            for category, chains in (('front', _FRONT_CHAINS), ('speed', _SPEED_CHAINS))}


def distance_practice_counts(skills, idx):
    """Count at most one held white skill per modeled chain, as a practice assumption."""
    if type(skills) is not list:
        return {'middle': None, 'long': None}
    resolved = []
    for name in skills:
        if type(name) is not str:
            resolved.append(set())
            continue
        key = name.replace('○', '◯').replace('〇', '◯')
        ids = ({key} if any(row[1] == key for row in BWIKI_ROWS) else set()) if key.isascii() and key.isdigit() else idx.get(key, set())
        resolved.append(ids)
    counts = {}
    for distance, chains in _DISTANCE_CHAINS.items():
        count = 0
        for lower, upper, gold in chains:
            touching = [ids for ids in resolved if ids & {lower, upper, gold}]
            # Contradictions in either distance invalidate both counts; an OR
            # must not hide identity pollution in the other distance.
            if any(len(ids) != 1 for ids in touching):
                return {'middle': None, 'long': None}
            identities = [next(iter(ids)) for ids in touching]
            if (len(set(identities)) != len(identities) or
                    (gold in identities and any(x in identities for x in (lower, upper)))):
                return {'middle': None, 'long': None}
            # Distinct white tiers can coexist after a practice upgrade.
            if any(x in identities for x in (lower, upper)):
                count += 1
        counts[distance] = count
    return counts


@dataclass(frozen=True)
class Result:
    version: str
    facts: Facts
    evidence: object  # immutable field -> (source, explanation)
    gaps: tuple


def capture(practice):
    """Copy one Practice object's data; call while its owner has paused mutation.

    Never invoke engine methods or access live game. Unknown objects are accepted
    but cannot establish scenario identity. Caller must serialize concurrent edits.
    """
    state = deepcopy(vars(practice))
    marker = type(practice).__name__ == 'Practice' and type(practice).__module__ == 'engine'
    if marker:
        binding = bind(getattr(practice, '_runtime_config', None),
                       state.get('practice_character_identity'), island_evaluation_turns=EVAL_TURNS)
        return capture_bound(state, binding)
    return _aggregate(state, marker)


def capture_bound(state, binding):
    """Read detached runtime state using the actual episode's registered handlers."""
    return _aggregate(state, binding.island, binding=binding)


def _aggregate(state, practice_marker=False, *, binding=None):
    """Pure internal entry for static synthetic tests; marker is adapter provenance."""
    gaps, evidence = [], {}
    idx = _index()
    owned = {sid: None for sid in _IDS}
    skills = state.get('skills')
    if type(skills) is list:
        # A validated custom character may have an exact configured unique
        # absent from the legacy identity table. Only that single slot is safe
        # to distinguish from an otherwise unresolved ordinary skill.
        unique = binding.unique_name if binding is not None else None
        known_unique = unique if type(unique) is str and skills.count(unique) == 1 else None
        found, ambiguous, unbounded = set(), set(), False
        for name in skills:
            if not isinstance(name, str):
                unbounded = True
                gaps.append('skills contains non-string identity')
                continue
            key = name.replace('○', '◯').replace('〇', '◯')
            ids = idx.get(key, set())
            # Exact numeric skill IDs are allowed as explicit identities only if
            # present in the source table; ambiguity is never silently resolved.
            if key.isascii() and key.isdigit():
                ids = {key} if any(row[1] == key for row in BWIKI_ROWS) else set()
            if len(ids) == 1:
                found.update(ids)
            else:
                if not ids and name == known_unique:
                    continue
                if ids:
                    ambiguous.update(ids)
                else:
                    unbounded = True
                gaps.append('unresolved or conflicting skill identity: ' + name)
        for sid in _IDS:
            owned[sid] = True if sid in found else None if unbounded or sid in ambiguous else False
        evidence['owned'] = ('skills; BWIKI_ROWS/BWIKI_JP_ROWS/CANONICAL_GROUPS',
                             'Exact identity only; hints excluded; ambiguous candidate IDs block only matching absence; unknown names block all.')
    else:
        gaps.append('skills missing or malformed')
    values = {'owned': MappingProxyType(owned)}
    evidence.setdefault('owned', ('skills', 'missing or malformed'))
    identity = state.get('practice_character_identity')
    chrono = binding.chrono if binding is not None else identity == '时代创世'
    values['is_chrono_genesis'] = True if chrono else None
    if values['is_chrono_genesis'] is None:
        gaps.append('character identity missing or unrecognized')
    evidence['is_chrono_genesis'] = ('bound character identity', 'registered Chrono variant only')
    values['is_island_scenario'] = True if practice_marker else None
    evidence['is_island_scenario'] = ('bound ruleset', 'registered Island practice handler only')
    if not practice_marker:
        gaps.append('scenario identity not established by Practice adapter')
    stats = state.get('stats')
    for name, i in (('speed', 0), ('stamina', 1), ('guts', 3)):
        v = stats[i] if type(stats) is list and len(stats) == 5 else None
        values[name] = (v if v <= 1200 else 1200 + (v - 1200)//2) if type(v) is int and v >= 0 else None
        evidence[name] = ('stats / engine.display_stats', 'displayed unit; engine displayed conversion')
        if values[name] is None:
            gaps.append(name + ' display stat missing or invalid')
    cond = state.get('conditions')
    completion = state.get('final_shop') is True and state.get('turn_in_progress') is False
    if completion and type(cond) in (set, list, tuple) and all(type(c) is str for c in cond):
        values['sharp_at_completion'] = True if '切れ者' in cond else False if not cond else None
    else:
        values['sharp_at_completion'] = None
    evidence['sharp_at_completion'] = ('conditions, final_shop, turn_in_progress', 'only at final shop; unknown aliases prevent negative')
    if values['sharp_at_completion'] is None:
        gaps.append('completion condition unavailable or unrecognized')
    # Engine stores dates as an unordered set. Its separate ordered textual
    # evaluation ledger supplies the actual turn/result pairing; without it,
    # neither a sorted set nor a caller-provided order proves lifecycle history.
    ev, dates, log = (state.get('evaluation_great'), state.get('evaluation_settled_turns'),
                      state.get('evaluations'))
    now, progress = state.get('turn'), state.get('turn_in_progress')
    clock_ok = type(now) is int and 1 <= now <= 78 and type(progress) is bool
    expected = [t for t in EVAL_TURNS if clock_ok and t < now]
    valid = (practice_marker and clock_ok and type(ev) is list and
             all(type(x) is bool for x in ev) and type(dates) in (set, list, tuple) and
             all(type(x) is int for x in dates) and
             len(dates) == len(expected) == len(ev) and set(dates) == set(expected) and
             (type(dates) is set or list(dates) == expected) and
             type(log) is list and len(log) == len(expected) and
             log == [f'第{t}回合评价会：' + ('大好评' if value else '好评')
                     for t, value in zip(expected, ev)])
    values['all_island_evaluations_great'] = (False if False in ev else True if len(ev) == len(EVAL_TURNS) else None) if valid else None
    values['final_island_evaluation_great'] = ev[-1] if valid and len(ev) == len(EVAL_TURNS) else None
    for field in ('all_island_evaluations_great', 'final_island_evaluation_great'):
        evidence[field] = ('evaluation_great + evaluation_settled_turns + ordered evaluations + turn',
                           'paired, complete chronological practice-model ledger; not observed TW results')
        if values[field] is None:
            gaps.append(field + ': incomplete or conflicting evaluation history')
    races = state.get('race_results')
    wins, invalid = [], False
    if type(races) is list and clock_ok:
        goal_keys = {g.key for g in GOALS if g.key != 'debut'}
        goals = ({(turn, key) for turn, key in binding.goal_slots if key in goal_keys}
                 if binding is not None else {(g.turn, g.key) for g in GOALS if g.key in goal_keys})
        optional = {(r.turn, r.race_id) for r in RACES if r.grade == 'G1'}
        previous = 0
        for r in races:
            if type(r) is not dict:
                invalid = True
                break
            turn, key, rid = r.get('turn'), r.get('key'), r.get('race_id')
            if (type(turn) is not int or not 1 <= turn <= now or turn <= previous or
                    (turn == now and not progress and not (now == 78 and state.get('final_shop') is True)) or
                    (key is not None and type(key) is not str) or
                    (rid is not None and type(rid) is not str) or
                    (key is not None and rid is not None)):
                invalid = True
                break
            previous = turn
            goal = type(key) is str and (turn, key) in goals and rid is None
            opt = key is None and type(rid) is str and (turn, rid) in optional
            if ((goal or opt) and r.get('participated') is True and
                    type(r.get('rank')) is int and r['rank'] == 1 and
                    r.get('rank_source') == 'user_first_assumption'):
                wins.append((turn, key or rid, r['rank_source']))
    else:
        invalid = True
    values['g1_wins'] = 4 if not invalid and len(wins) >= 4 else None
    evidence['g1_wins'] = ('race_results; GOALS/RACES; turn', 'threshold lower bound only, practice first-place assumptions, not actual results: ' + repr(tuple(wins)))
    if values['g1_wins'] is None:
        gaps.append('G1 wins below threshold or record coverage/identity/chronology unknown')
    used = controlled_history(state, owned, idx, practice_marker, binding=binding)
    values['scenario_evolutions_used'] = used
    values['scenario_interactions_clear'] = True if used is not None else None
    for field in ('scenario_evolutions_used', 'scenario_interactions_clear'):
        evidence[field] = ('version 2 practice evolution history + current exact skill identities', 'separate character and scenario quotas are practice assumptions')
        if used is None:
            gaps.append(field + ': complete controlled history unavailable or conflicting')
    counts = distance_practice_counts(skills, idx) if used is not None else {'middle': None, 'long': None}
    for distance in ('middle', 'long'):
        field = distance + '_skill_count'
        count = counts[distance]
        values[field] = 2 if count is not None and count >= 2 else None
        evidence[field] = ('four modeled white-skill chains in held skills and controlled history',
                           f'practice assumption only; Taiwan rule unknown; modeled count={count}; threshold=2')
        if values[field] is None:
            gaps.append(field + f': practice count {count}; below 2 remains unknown')
    classifications = (classification_practice_counts(
        skills, idx, unique_name=binding.unique_name if binding is not None else None)
        if used is not None else {'front': None, 'speed': None})
    for category in ('front', 'speed'):
        field = category + '_skill_count'
        count = classifications[category]
        # Coverage is partial: only establish the existing >=3 predicate. A
        # smaller supported count cannot disprove it or become an exact zero.
        values[field] = 3 if count is not None and count >= 3 else None
        basis = ('BWiki condition=前列 on three exact families' if category == 'front' else
                 'six exact straight/corner families; speed membership is a practice assumption')
        evidence[field] = ('skills; BWIKI_ROWS/BWIKI_JP_ROWS/CANONICAL_GROUPS; controlled history v2; ' + CLASSIFICATION_VERSION,
                           f'{basis}; one per family; modeled count={count}; threshold lower bound=3; not TW verification')
        if values[field] is None:
            gaps.append(field + f': incomplete classification or untrusted identities/history; count={count}; below 3 remains unknown')
    values['fans'] = None
    evidence['fans'] = ('Practice state / source model', 'fans_estimate is not exact')
    gaps.append('fans: fans_estimate is not exact')
    return Result(VERSION, Facts(**values), MappingProxyType(evidence), tuple(gaps))
