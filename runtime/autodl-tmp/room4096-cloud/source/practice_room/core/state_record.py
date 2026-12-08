"""Explicit projection of Practice fields for the existing offline journal."""

from dataclasses import dataclass
from types import GetSetDescriptorType, MemberDescriptorType


STATE_RECORD_VERSION = 1
_OUT_OF_BAND = frozenset({'rng', '_runtime_config'})
_RESERVED = _OUT_OF_BAND | {
    '__dict__', '__weakref__', 'serialize_state', 'runtime_config_snapshot',
}


@dataclass(frozen=True, slots=True)
class RecordFields:
    """Fields owned by one module; optional means preserve absence."""

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()


_GROUPS_V1 = (
    # Episode lifecycle and full log.
    RecordFields(required=('seed', 'affinity', 'turn', 'turn_in_progress', 'done', 'failed', 'log'),
                 optional=('content_identity',)),
    # Character stats and identity. The content identity above is a frame field,
    # separate from the selected definitions supplied to the journal header.
    RecordFields(required=('aptitudes', 'hp', 'max_hp', 'mood', 'stats', 'conditions',
                           'unique_initial_level', 'unique_level_delta', 'unique_stars'),
                 optional=('practice_character_identity',)),
    # Deck, support state and training participants/cache.
    RecordFields(required=('bonds', 'boost', 'card_event_stages', 'cards', 'counts', 'positions',
                           'hint_marks', 'guest_arrival_probability', 'guest_positions', 'guest_types',
                           'npc', '_preview_cache'),
                 optional=('_card_bond_binding', '_explicit_deck_enabled',
                           'laziness_training_enabled', 'laziness_refusal_probability', 'clinic_practice')),
    # Race schedule/results, fan evidence and optional race session.
    RecordFields(required=('goal_results', 'passed', 'race_conflict_source', 'race_results',
                           'fans_complete', 'fans_estimate', 'ura_expired_tickets'),
                 optional=('chrono_hidden_wins', 'chrono_hidden_awarded', 'chrono_watch_awarded',
                           'practice_race_session')),
    # Facilities, island evaluations and ending.
    RecordFields(required=('bonus_hint', 'bonus_pioneer', 'bonus_training', 'branches', 'built_full',
                           'built_half', 'facilities', 'pioneer', 'plan', 'plan_phase', 'plan_space',
                           'plan_used', 'planning', 'selected', 'ticket', 'evaluation_great',
                           'evaluation_settled_turns', 'evaluations', 'final_evaluation_delta_settled',
                           'ending_processed', 'ending_records', 'ending_rule'),
                 optional=('island_choice_state',)),
    # Queued/settled events, reporter evidence and outings.
    RecordFields(required=('pending_events', 'event_outcomes', 'seen_random_events', 'npc_bond',
                           'crane_game_queued', 'christmas_turn', 'friend_event', 'friend_unlocked',
                           'outing_stage', '_outing_requested', '_last_ordinary_outing'),
                 optional=('_pre_action_event_turn', '_reporter_ending_once', '_reporter_provenance')),
    # Skill purchases, evolution and inheritance.
    RecordFields(required=('skill_pt', 'skills', 'hints', 'final_shop', 'inheritance_log',
                           'inherited_hints', 'inherited_learned', 'inherited_hint_conflicts'),
                 optional=('awakening_practice', 'evolution_history', 'initial_skill_pt_reward')),
)


def _layout(groups):
    required, optional = set(), set()
    for group in groups:
        if type(group) is not RecordFields:
            raise TypeError('state record extensions must declare RecordFields')
        for names, destination in ((group.required, required), (group.optional, optional)):
            if type(names) is not tuple:
                raise TypeError('state record field declarations must be tuples')
            for name in names:
                if type(name) is not str or not name.isidentifier() or name in _RESERVED:
                    raise ValueError(f'invalid state record field declaration: {name!r}')
                if name in required or name in optional:
                    raise ValueError(f'duplicate state record field declaration: {name}')
                destination.add(name)
    return frozenset(required), frozenset(optional)


_REQUIRED_V1, _OPTIONAL_V1 = _layout(_GROUPS_V1)


def _instance_dictionary(practice, declared):
    practice_type = type(practice)
    if type(practice_type) is not type:
        raise TypeError('custom metaclasses are not supported for Practice state')
    # The application publishes a candidate's __dict__ as a unit. A second
    # mutable store (even an unset slot) cannot participate in that commit.
    dictionary = None
    has_runtime_slot = False
    protected = declared | _OUT_OF_BAND | {'__getattr__', '__getattribute__'}
    for cls in practice_type.__mro__[:-1]:  # object supplies native lookup
        for name, member in vars(cls).items():
            if name == '__dict__':
                if (dictionary is not None or type(member) is not GetSetDescriptorType
                        or member.__name__ != name or member.__objclass__ is not cls):
                    raise TypeError('class attribute shadows Practice state storage: __dict__')
                dictionary = member
            elif type(member) is MemberDescriptorType:
                if (name != '_runtime_config' or has_runtime_slot
                        or member.__name__ != name or member.__objclass__ is not cls):
                    raise TypeError(f'mutable Practice slots are not supported: {name}')
                has_runtime_slot = True
            elif name in protected:
                raise TypeError(f'class attribute shadows Practice state storage: {name}')
    if dictionary is None:
        raise TypeError('Practice state requires a native instance dictionary')
    # Bind the validated storage descriptor without a second name lookup.
    return dictionary.__get__(practice, practice_type)


def project_practice_state(
    practice, *, version: int = STATE_RECORD_VERSION, extensions: tuple[RecordFields, ...] = (),
) -> dict[str, object]:
    """Return the v1 field map for Practice.serialize_state under the journal lock.

    Values come only from the instance dictionary, in its existing order.
    The journal detaches and validates them before releasing the lock.
    The version is a projection contract, not a new field in the v2/v3 snapshot.
    """
    if type(version) is not int or version != STATE_RECORD_VERSION:
        raise ValueError('unsupported Practice state record version')
    if type(extensions) is not tuple:
        raise TypeError('state record extensions must be a tuple of RecordFields')
    required, optional = _layout((*_GROUPS_V1, *extensions)) if extensions else (_REQUIRED_V1, _OPTIONAL_V1)
    declared = required | optional
    state = _instance_dictionary(practice, declared)
    if any(type(name) is not str for name in state):
        raise TypeError('Practice instance field names must be strings')
    extra = state.keys() - declared - {'rng'}
    if extra:
        raise TypeError('undeclared Practice state fields: ' + ', '.join(sorted(extra)))
    missing = required - state.keys()
    if missing:
        raise ValueError('missing required Practice state fields: ' + ', '.join(sorted(missing)))
    return {name: value for name, value in state.items() if name in declared}
