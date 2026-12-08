"""Evolution identity, detached decisions and semantic revision fingerprints."""

from dataclasses import fields
from hashlib import sha256

from evolution_rules import Eligibility
from practice_room.journal.codec import canonical_value_bytes


_DISTANCE_TARGETS = frozenset({'411061', '411051', '411011', '411021'})


def identity_ids(name, index, bwiki_rows):
    if type(name) is not str:
        return set()
    key = name.replace('○', '◯').replace('〇', '◯')
    if key.isascii() and key.isdigit():
        return {key} if any(row[1] == key for row in bwiki_rows) else set()
    return index.get(key, set())


def original_identity(skills, rule, *, index, bwiki_rows):
    if type(skills) is not list:
        return None
    matches = []
    for name in skills:
        ids = identity_ids(name, index, bwiki_rows)
        if rule.original_id in ids:
            if ids != {rule.original_id}:
                return None
            matches.append(name)
    target = rule.evolved_jp
    if len(matches) == 1 and identity_ids(target, index, bwiki_rows) == {rule.evolved_id}:
        return matches[0], target
    return None


def snapshot_revision(state, rng_state, binding, captured):
    """Encode named state and facts, with no dependence on container identity."""
    facts = {f.name: getattr(captured.facts, f.name) for f in fields(captured.facts)}
    if facts['owned'] is not None:
        facts['owned'] = dict(facts['owned'])
    payload = dict(schema='practice-evolution-revision/v2', state=state, rng=rng_state,
                   selection=binding.selection_hash, rules=binding.evolution_ids,
                   facts_version=captured.version, facts=facts)
    try:
        return sha256(canonical_value_bytes(payload)).hexdigest()
    except (ValueError, TypeError, RecursionError):
        # Unsupported state cannot establish a usable version. Display the
        # diagnostic view without authorizing a mutation.
        return None


def view(state, captured, revision, *, race_pending, binding, rules, eligible,
         index, bwiki_rows, distance_counts):
    phase_ready = (type(state.get('turn')) is int and state['turn'] == 78
                   and state.get('final_shop') is True and state.get('done') is False
                   and state.get('failed') is False and state.get('planning') is False
                   and state.get('turn_in_progress') is False
                   and type(state.get('pending_events')) is list and not state['pending_events']
                   and not race_pending)
    ready = phase_ready and revision is not None
    facts = captured.facts
    valid_history = facts.scenario_evolutions_used is not None
    records = state['evolution_history']['records'] if valid_history else ()
    character_used = sum(r['kind'] == 'character' for r in records) if valid_history else None
    scenario_used = facts.scenario_evolutions_used
    distance_conflict = all(distance_counts[x] is None for x in ('middle', 'long'))
    rows = []
    bound = binding.evolution_ids
    for target, rule in rules.items():
        # Unbound rules do not enter the selectable catalog. Shop consumption
        # protection separately considers every recognizable legacy target.
        if target not in bound:
            continue
        result = eligible(target, facts)
        identity = original_identity(state.get('skills'), rule, index=index, bwiki_rows=bwiki_rows)
        reasons = []
        if not phase_ready:
            reasons.append('not_at_stable_final_shop')
        if revision is None:
            reasons.append('revision_unavailable')
        if result is not Eligibility.ELIGIBLE:
            reasons.append('rules_' + result.value)
        if not valid_history:
            reasons.append('history_unknown')
        if target in _DISTANCE_TARGETS and distance_conflict:
            reasons.append('distance_identity_conflict')
        if identity is None:
            reasons.append('original_identity_unresolved')
        elif valid_history and any(identity_ids(name, index, bwiki_rows) == {rule.original_id}
                                   for name in state['inherited_learned']):
            reasons.append('inherited_identity_unsupported')
        if (rule.kind == 'scenario' or (scenario_used is not None and scenario_used > 0)) and (
                facts.scenario_interactions_clear is not True):
            reasons.append('scenario_interactions_unknown')
        if (target in _DISTANCE_TARGETS and (not valid_history or distance_conflict)) or (
                result is Eligibility.ELIGIBLE and any(x != 'not_at_stable_final_shop' for x in reasons)):
            result = Eligibility.UNKNOWN
        rows.append(dict(original_id=rule.original_id, target_id=target, kind=rule.kind,
                         original_name=rule.original_jp, target_name=rule.evolved_jp,
                         eligibility=result.value, identity_resolved=identity is not None,
                         selectable=ready and result is Eligibility.ELIGIBLE, reasons=reasons))
    return dict(version=1, revision=revision, ready=ready,
                history_status='known' if valid_history else 'unknown',
                character_used=character_used, scenario_used=scenario_used,
                candidates=rows, gaps=list(captured.gaps))
