"""Decision inputs: detached snapshots, with no engine, RNG or transition methods.

V3 assumes five ordered displayed stats with fixed caps, six ordered deck and
facility slots, the 72-turn calendar and URA marker, and stable action and
event IDs. A future versioned environment supplies the resolved next goal
(turn, distance, rank limit) and the legal IDs in sampling order. Changes to
these meanings, slot order or event-ID bindings need explicit compatibility
review before reusing v3 weights.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


# An explicit compatibility identity for the unversioned Chrono engine. It
# names the input contract, not a hash of the practice data or live-game rules.
LEGACY_CONTENT_VERSION = 'chrono-genesis-island:legacy-v1'

# Pinned selection verified against the old v3 inputs. A content version alone
# cannot establish compatibility; do not recompute this from the current bundle.
_V3_BUNDLED_IDENTITY = MappingProxyType({
    'schema': 'practice-content-identity/v1',
    'content_version': 'island-practice-v1',
    'preset_id': 'current-practice',
    'variant_id': 'chrono-genesis-historian',
    'character_id': 'chrono-genesis',
    'selection': 'bundled_default',
    'schedule_id': 'chrono-genesis-goals',
    'ruleset_id': 'island-practice-v1',
    'inheritance_id': 'current-lineage',
    'selected_sha256': '301ceace54524a525770dea9a9e7bf32ff836f41fb3d8680cf7aa371be124e1c',
})

# Separate v4 contract, pinned to the actual resolved story selection.
STORY_CONTENT_VERSION = 'chrono-genesis-island:story-v4'
STORY_IDENTITY = MappingProxyType({
    'schema': 'practice-content-identity/v1', 'content_version': 'island-practice-v1',
    'preset_id': 'chrono-stories-practice-v1',
    'variant_id': 'chrono-genesis-historian-stories-v1', 'character_id': 'chrono-genesis',
    'selection': 'custom', 'schedule_id': 'chrono-genesis-goals',
    'ruleset_id': 'island-practice-v1', 'inheritance_id': 'current-lineage',
    'selected_sha256': 'fdbbce82bb98e1b89fd8bff5d2527255321e089da789fb2eed0daa9b377cb4a1',
})


def require_story_identity(identity):
    if not isinstance(identity, Mapping) or identity != STORY_IDENTITY:
        raise ValueError('网络特征版本4不支持当前资料版本、预设或内容指纹。')

TURN_ACTIONS = range(10)  # old engine IDs 0..8 plus adapter-only friend outing 9
SKILL_ACTIONS = (0, 1)  # skip / buy the already eligible offer


def require_legacy_content(content_version):
    if type(content_version) is not str or content_version != LEGACY_CONTENT_VERSION:
        raise ValueError(
            f'网络特征版本3不支持资料版本 {content_version!r}；须先核对编码与权重兼容性。')


def require_v3_bundled_identity(identity):
    if not isinstance(identity, Mapping) or identity != _V3_BUNDLED_IDENTITY:
        raise ValueError('网络特征版本3不支持当前资料版本、预设或内容指纹；须先核对编码与权重兼容性。')


@dataclass(frozen=True, slots=True)
class GoalObservation:
    turn: int
    distance: int
    max_rank: int | None


@dataclass(frozen=True, slots=True)
class TurnObservation:
    content_version: str
    turn: int
    hp: int
    max_hp: int
    mood: int
    display_stats: tuple[int, ...]
    bonds: tuple[int, ...]
    facilities: tuple[int, ...]
    next_goal: GoalObservation | None
    is_goal_turn: bool
    in_ura: bool
    legal_actions: tuple[int, ...]


# Mapping keys are limited to v3 effect inputs. The adapter supplies a
# MappingProxyType with scalar values or tuples of scalars.
Effect = Mapping[str, int | float | bool | str | tuple]


@dataclass(frozen=True, slots=True)
class EventChoiceObservation:
    label: str
    effect: Effect
    candidate_effects: tuple[Effect, ...]
    outcome_kind: str | None


@dataclass(frozen=True, slots=True)
class EventObservation:
    content_version: str
    title: str
    choices: tuple[EventChoiceObservation, ...]

    @property
    def legal_actions(self):
        return tuple(range(len(self.choices)))


@dataclass(frozen=True, slots=True)
class SkillObservation:
    content_version: str
    turn: int
    skill_pt: int
    cost: int
    hint: int
    has_prerequisite: bool
    legal_actions: tuple[int, ...] = SKILL_ACTIONS

# Exact base-variant + card + inheritance domain, verified from normal Practice.
# This is separate from the v4 story selection; never derive trust dynamically.
RULES_CONTENT_VERSION = 'chrono-genesis-island:rules-v5'
RULES_PRESET = 'island-rules-practice-v1'
RULES_IDENTITY = MappingProxyType({
    'schema': 'practice-content-identity/v1',
    'content_version': 'island-practice-rules-v1',
    'preset_id': RULES_PRESET,
    'variant_id': 'chrono-genesis-historian',
    'character_id': 'chrono-genesis',
    'selection': 'custom',
    'schedule_id': 'chrono-genesis-goals',
    'ruleset_id': 'island-practice-v1',
    'inheritance_id': 'current-lineage',
    'card_effect_behavior': 'legacy-card-base-effects/v1',
    'inheritance_effect_behavior': 'current-lineage-effects/v1',
    'selected_sha256': '909cc75a7e4912fa422215c62e9bc6873bfdf1f7c6816409e86c1a2ba6e99635',
})


def require_rules_identity(identity):
    if not isinstance(identity, Mapping) or identity != RULES_IDENTITY:
        raise ValueError('v5 rules content identity does not match')
