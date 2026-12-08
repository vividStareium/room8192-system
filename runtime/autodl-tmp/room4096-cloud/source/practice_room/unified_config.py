"""Fixed offline unified domain. Old archives retain their original contracts."""
from types import MappingProxyType

PRESET = 'island-unified-all-enabled-v1'
CONTENT_VERSION = 'chrono-genesis-island:unified-v6'
TURN1_NO_MIXED_POOL = 'unified-turn1-no-mixed-pool/v1'
CHRISTMAS_USER_CONFIRMED_V2 = 'unified-turn1-no-mixed-pool/v2'
CHRISTMAS_FIXED_GATES_V3 = 'unified-turn1-no-mixed-pool/v3'
OPTIONAL_G1_TOP3_V4 = 'unified-turn1-no-mixed-pool/v4'
CURRENT_EPISODE_BEHAVIOR = OPTIONAL_G1_TOP3_V4
CHRISTMAS_FIXED_GATE_BEHAVIORS = (CHRISTMAS_FIXED_GATES_V3, OPTIONAL_G1_TOP3_V4)
CHRISTMAS_USER_RULE_BEHAVIORS = (CHRISTMAS_USER_CONFIRMED_V2, *CHRISTMAS_FIXED_GATE_BEHAVIORS)
OPENING_GUARD_BEHAVIORS = (TURN1_NO_MIXED_POOL, *CHRISTMAS_USER_RULE_BEHAVIORS)
CHRISTMAS_USER_RULE = MappingProxyType({
    'source_id': 'user-confirmed-rc02.4-2026-11-25',
    'user_statement': '12月后半训练前会出现这个事件 大于等于120000就行 会升级 成功不给pt',
    'scope': 'current_offline_practice_not_official_validation',
    'turn': 72,
    'minimum_fans': 120000,
    'success_unique_gain': 1,
    'success_skill_pt': 0,
    'failure_skill_pt': 20,
    'failure_reward_basis': 'legacy_practice_reference_not_user_confirmed',
    'incomplete_fans': 'unknown_no_award_no_backfill',
})
# Local exclusions only. This does not assert target-server event exclusivity.
CHRISTMAS_FIXED_GATE_TURNS_V3 = (35, 59, CHRISTMAS_USER_RULE['turn'])
LAZY_PROBABILITY = 0.2
CLINIC_PROBABILITY = 0.85
RULES = MappingProxyType({
    'version': 'all-enabled/v1',
    'laziness_training_enabled': True, 'laziness_refusal_probability': LAZY_PROBABILITY,
    'clinic_enabled': True, 'clinic_success_probability': CLINIC_PROBABILITY,
})
IDENTITY = MappingProxyType({
    'schema': 'practice-content-identity/v1', 'content_version': 'island-practice-unified-v1',
    'preset_id': PRESET, 'variant_id': 'chrono-genesis-historian-stories-v1',
    'character_id': 'chrono-genesis', 'selection': 'custom',
    'schedule_id': 'chrono-genesis-goals', 'ruleset_id': 'island-practice-v1',
    'inheritance_id': 'current-lineage', 'card_effect_behavior': 'legacy-card-base-effects/v1',
    'inheritance_effect_behavior': 'current-lineage-effects/v1',
    'unified_behavior': 'all-enabled/v1', 'selected_sha256': '23a44c6d769204e3a4883ecf4146537f515cac21cbd256b79b4364e0f2bd7532',
})


def require_identity(identity):
    if identity != IDENTITY:
        raise ValueError('v6 unified content identity does not match')


def require_episode_behavior(behavior, identity):
    if type(behavior) is not str or behavior not in OPENING_GUARD_BEHAVIORS:
        raise ValueError('unsupported episode behavior')
    require_identity(identity)


def require_rules(game):
    """No RNG/observations: validate the fixed rule parameters before execution."""
    fields = vars(game)
    clinic = game._validated_clinic()
    if (fields.get('laziness_training_enabled') is not True
            or type(fields.get('laziness_refusal_probability')) not in (int, float)
            or fields['laziness_refusal_probability'] != LAZY_PROBABILITY
            or clinic is None or clinic['probability'] != CLINIC_PROBABILITY):
        raise ValueError('unified v1 requires its fixed laziness and clinic rules')
