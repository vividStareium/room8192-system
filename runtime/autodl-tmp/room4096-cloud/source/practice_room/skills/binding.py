"""Bind registered skill handlers to an immutable episode selection."""

from dataclasses import dataclass

from awakening_rules import unlocked_awakening_skills
from practice_room.content._schema import _CHRONO_ACTORS


_CHRONO_NAMES = frozenset({'时代创世', '時代創世', 'クロノジェネシス'})
_OTHER_NAMES = frozenset({
    '艾尼风神', '艾尼風神', 'アイネスフウジン', '黄金城市', '黃金城市', 'ゴールドシチー',
    '目白莱恩', '目白雷恩', 'メジロライアン', '樱花千代王', '櫻花千代王', 'サクラチヨノオー',
    '玉藻十字', 'タマモクロス', '塔可拜茵', 'タッカーブライン',
})
_ISLAND_HANDLER = 'island-practice-v1'


@dataclass(frozen=True, slots=True)
class SkillBinding:
    chrono: bool = False
    island: bool = False
    history_compatible: bool = False
    awakening_ids: frozenset = frozenset()
    character_rules: frozenset = frozenset()
    scenario_rules: frozenset = frozenset()
    goal_slots: frozenset = frozenset()
    unique_name: str | None = None
    selection_hash: str | None = None

    @property
    def evolution_ids(self):
        return self.character_rules | self.scenario_rules


def bind(config, character_identity, *, island_evaluation_turns):
    if config is None:
        # A restored display name or assumption is not a declared rule set.
        return SkillBinding()
    ids, values = config.identity, config.values
    legacy_chrono = type(character_identity) is str and character_identity in _CHRONO_NAMES
    chrono = ((ids['character_id'], ids['variant_id']) in _CHRONO_ACTORS
              and (not config.legacy_injections or legacy_chrono))
    island = (ids['ruleset_id'] == _ISLAND_HANDLER
              and tuple(values['EVAL_TURNS']) == tuple(island_evaluation_turns))
    # Character rules still use the registered Chrono practice facts and
    # lifecycle; declaring an ID in an unrelated scenario cannot install it.
    character = chrono and island and config.chrono_events
    return SkillBinding(
        chrono=chrono, island=island,
        history_compatible=island and (not config.legacy_injections or legacy_chrono),
        awakening_ids=frozenset(values['awakening_skill_ids']) if chrono else frozenset(),
        character_rules=frozenset(values['character_evolution_rule_ids']) if character else frozenset(),
        scenario_rules=frozenset(values['scenario_evolution_rule_ids']) if island else frozenset(),
        goal_slots=frozenset((goal.turn, goal.rule_key) for goal in config.goals
                             if goal.rule_key is not None),
        unique_name=values['unique_name'], selection_hash=ids['selected_sha256'])


def awakening_view(binding, character_identity, assumption, *, skill_id,
                   unlock=unlocked_awakening_skills):
    if not binding.chrono:
        reason = ('角色身份与时代创世冲突' if type(character_identity) is str and character_identity in _OTHER_NAMES
                  else '角色身份缺失或未知')
        return dict(status='unknown', level=None, unlocked=[], note=reason + '；未释放觉醒假设。')
    if (not isinstance(assumption, dict) or assumption.get('status') != 'practice_assumption'
            or type(assumption.get('level')) is not int or not 1 <= assumption['level'] <= 5):
        return dict(status='unknown', level=None, unlocked=[],
                    note='觉醒练习假设缺失或无效；角色身份和技能提示不能证明账号觉醒。')
    level = assumption['level']
    # Keep registered order, even if a manifest lists the IDs differently.
    skills = [dict(skill_id=s.skill_id, name=skill_id(s.registry_name), required_level=s.required_level)
              for s in unlock(level) if s.skill_id in binding.awakening_ids]
    return dict(status='practice_assumption', level=level, unlocked=skills,
                note='离线练习假设，不代表真实账号觉醒等级或已学技能。')
