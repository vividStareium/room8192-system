"""Chrono awakening identities for an explicitly chosen offline practice level.

Unlocking an identity is neither acquiring a hint nor learning a skill.  No
account level is inferred. Prices and prerequisite chains belong to the
existing skill registry, not to this module. Community references are not
Taiwan-server observations; see workers/goal10-awakening-rules/REPORT.md.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class AwakeningSkill:
    skill_id: str  # BWIKI numeric skill identity; not an engine registry key
    traditional_name: str
    japanese_name: str
    registry_name: str  # canonicalize with skill_prices.canonical_skill_name
    required_level: int


# This is an opt-in practice assumption for a future caller, not account state.
PRACTICE_ASSUMED_LEVEL = 5

AWAKENING_SKILLS = (
    AwakeningSkill('202472', '咬住不放', '食らいつき', '咬住不放', 2),
    AwakeningSkill('202981', '流星一瞬', '流星光底', '流星一瞬', 3),
    AwakeningSkill('203642', '光明', '光明', '光明', 4),
    AwakeningSkill('203441', '奔向夢想的舞台', '夢の舞台へ', '奔向夢想的舞台', 5),
)


def unlocked_awakening_skills(practice_level: int) -> tuple[AwakeningSkill, ...]:
    """Return cumulative unlocked identities for explicit integer level 1..5.

    The result grants no possession, hint, purchase, or evolution.  Caller
    must separately resolve prices, prerequisites and actual shop eligibility.
    """
    if type(practice_level) is not int or not 1 <= practice_level <= 5:
        raise ValueError('practice_level must be an integer from 1 through 5')
    return tuple(skill for skill in AWAKENING_SKILLS
                 if skill.required_level <= practice_level)
