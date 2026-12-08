"""Pure CLI record labels; never settle, infer eligibility or recompute amounts.

Owning sources (read-only contracts, NEVER imported here):
* practice_room/races/__init__.py: pending/goal_result_update, practice_record,
  assumption_source, fan_estimate and first_place_reward.
* race_rules.py: Reward/FirstPlaceReward, post_race_reward/first_place_reward,
  FanEstimate/first_place_fans. Notes include an exact, bounded bonus suffix.
* ura_rules.py: Result and scenario_ending/tucker_ending source-rule labels.
* engine.py: record_goal_result, _settle_race, URA qualification stops,
  _settle_ending/_settle_tucker_ending/_settle_reporter_ending,
  _apply_automatic_ending and view's fans_note.

Every enum has a field namespace. Unknown keys/types remain 未知, never resolved.
Only the named record/summary fields are copied into diagnostic details; unrelated
logs/history/view fields are not inspected. Names and finite numeric values are
display copies. Missing is not zero, bool is not int, and a source selection does
not adjudicate a conflict. No generic English replacement or prose trust rule.
"""

from copy import deepcopy
from math import isfinite
import re


_MISSING = object()
_FIELDS = ("goal_results", "race_results", "ending_records", "fans_estimate",
           "fans_complete", "fans_note", "race_conflict_source", "ending_rule")
_LABELS = {
    "goal.status": {"pending": "尚未参加", "passed": "已达成（练习记录）",
                    "failed": "未达成", "unknown": "未知"},
    "goal.missing": {None: "无", "尚未参加": "尚未参加", "名次未知": "名次未知"},
    "rank.source": {"user_first_assumption": "用户设定的第1名练习假设", "manual": "手动提供",
                    "caller_reported": "调用方提供", "practice_rank_assumption": "练习名次假设",
                    "two_runner_simulation": "双人模拟候选（非完整赛事名次）"},
    "fans.status": {"sample_estimate": "有限样本估计（非真实粉丝）", "unknown": "未知"},
    "fans.missing": {"TW scenario applicability": "台服剧本适用性",
                     "complete bonus inputs": "完整加成输入", "random distribution and rounding": "随机分布与取整规则"},
    "reward.status": {"known": "已知参考字段", "partial": "部分已知", "conflict": "来源冲突",
                      "source_selected": "已选择来源（争议未裁决）", "unknown": "未知",
                      "approximate": "近似", "qualification_unknown": "资格未知"},
    "reward.base_source_status": {"source_reported": "来源记载", "reference_unverified": "参考尚未核验",
                                  "conflict": "来源冲突", "source_selected": "已选择来源（争议未裁决）", "unknown": "未知"},
    "reward.calculation_status": {"approximate": "近似计算", "partial_approximation": "部分近似计算", "unknown": "未知"},
    "reward.selected_by": {"automatic_policy": "自动策略选择（非玩家选择，争议未裁决）",
                           "manual": "手动补结算（争议未裁决）"},
    "reward.source": {"gamewith": "GameWith 社区参考", "game8": "Game8 社区参考",
                      "UAF community reference": "UAF 跨剧本社区参考"},
    "conflict.source": {None: "未选择", "gamewith": "GameWith 社区参考", "game8": "Game8 社区参考"},
    "ending.event": {"scenario_ending": "无人岛剧本结局", "tucker_ending": "塔可结局", "reporter_ending": "记者结局"},
    "ending.status": {"reference": "社区参考（非实测）", "partial": "部分已知", "conflict": "来源冲突",
                      "unknown": "未知", "ineligible": "不满足条件", "already_settled": "已结算（不得重复）",
                      "reference_estimate": "社区参考估计（非实测）", "community_reference_practice": "社区参考练习结果（非实测）"},
    "ending.rule": {None: "未选择", "final_evaluation": "最终评价规则", "all_evaluations": "全部评价规则"},
}

_REWARD_NOTES = {
    "unknown race": "赛事身份未知",
    "random three distinct stats; identity unknown": "随机三项不同属性；具体属性身份未知",
    "rank branch not listed": "该名次分支未收录",
    "no hint listed; additional effects unverified": "来源未列提示；额外效果尚未核验",
    "skill points 35 or 45; branch condition unknown": "技能点为35或45；分支条件未知",
    "source conflict: gamewith 75, game8 85; unresolved": "来源冲突：GameWith为75、Game8为85；尚未裁决",
    "source conflict: gamewith 75, game8 85; explicit source-specific selection": "来源冲突：GameWith为75、Game8为85；仅明确选择某一来源，争议未裁决",
    "目录G1首名；加成和向下取整近似，赛后提示池未知。": "目录G1首名；加成和向下取整近似，赛后提示池未知。",
    "赛事身份或该名次奖励未核实": "赛事身份或该名次奖励未核实",
    "跨剧本参考；无人岛适用性未核验；不含剧本结局及特殊分支；加成与向下取整为未核验近似": "跨剧本参考；无人岛适用性未核验；不含剧本结局及特殊分支；加成与向下取整为未核验近似",
    "UAF普通分支参考；无人岛及其他特殊分支未知；不含剧本结局及特殊分支；加成与向下取整为未核验近似": "UAF普通分支参考；无人岛及其他特殊分支未知；不含剧本结局及特殊分支；加成与向下取整为未核验近似",
}
_BONUS_SUFFIX = "; race bonus floor approximate; one character event only, no generic event; scenario unverified"
_FAN_NOTES = {
    "race identity or base fans unknown; no fixed optional-race value": "赛事身份或基础粉丝未知；没有固定的可选比赛粉丝值",
    "1.05395 user-provided sample estimate; floor is practice approximation; true distribution and true expectation unknown; other bonuses assumed as supplied": "1.05395为用户提供的有限样本估计；向下取整为练习近似；真实分布和精确期望未知，其他加成按给定值假设",
    "1.05395有限样本；向下取整为练习近似，其他加成假设为0": "1.05395有限样本；向下取整为练习近似，其他加成假设为0",
    "双人模拟名次不能证明真实资格，未入账": "双人模拟名次不能证明真实资格，未入账",
    "前序资格未知，未入账": "前序资格未知，未入账",
}
_ENDING_NOTES = {
    "Ending eligibility and community condition remain unverified; candidates are mutually exclusive.": "结局资格与社区条件仍未核验；候选互斥",
    "Community conditional reference, not an observed event; source conditions differ and eligibility is unverified.": "社区条件参考，非实测事件；来源条件有分歧且资格未核验",
    "High and low are the same event; do not settle twice.": "高低分支属于同一事件，不得重复结算",
    "Complete and incomplete are the same event; do not settle twice.": "完成与未完成分支属于同一事件，不得重复结算",
    "Generic card event precondition not met.": "未满足通用卡片事件前置条件",
    "Generic SSR base candidates only: Island trigger/link applicability and support bonus are unverified.": "仅为通用SSR基础候选；无人岛触发、剧本链接适用性及支援加成未核验",
    "旧结局待处理项缺少结算记录；保留unknown，不推断奖励。": "旧结局待处理项缺少结算记录；保留未知，不推断奖励。",
    "日服社区参考；终局商店前时序为练习近似，台服适用未知；名次为用户第一名练习假设，40边界来源有争议。": "日服社区参考；终局商店前时序为练习近似，台服适用未知；名次为用户第一名练习假设，40边界来源有争议。",
    "社区满凸无人岛参考；目标与外出为练习状态，终局商店前结算为时序近似，非台服实测。": "社区满凸无人岛参考；目标与外出为练习状态，终局商店前结算为时序近似，非台服实测。",
    "优先无人岛专页最终评价规则；来源分歧未裁决，台服未实测。": "优先无人岛专页最终评价规则；来源分歧未裁决，台服未实测。",
    "URA前序资格记录不足，不能假定出线或发放结局。": "URA前序资格记录不足，不能假定出线或发放结局。",
}


def record_label(namespace, value):
    """Strict namespace/type lookup; None is meaningful only where explicit."""
    if type(namespace) is not str or namespace not in _LABELS:
        return "未知"
    if value is not None and type(value) is not str:
        return "未知"
    return _LABELS[namespace].get(value, "未知")


def record_note(namespace, value):
    """Only exact owning-source text/known compositions, never fuzzy translation."""
    if type(value) is not str:
        return "未知"
    if namespace == "reward.note":
        if value in _REWARD_NOTES:
            return _REWARD_NOTES[value]
        if value.endswith(_BONUS_SUFFIX):
            base = _REWARD_NOTES.get(value[:-len(_BONUS_SUFFIX)])
            if base is not None:
                return base + "；比赛加成及向下取整为近似；仅一个角色事件，不另加通用事件；剧本适用性未核验"
    elif namespace == "fans.note":
        return _FAN_NOTES.get(value, "未知")
    elif namespace == "ending.note":
        return _ENDING_NOTES.get(value, "未知")
    elif namespace == "fans.summary_note":
        if re.fullmatch(r"初始[0-9]+人；1\.05395有限样本估计与向下取整，非真实粉丝或精确期望。", value):
            return value
    return "未知"


def _number(value):
    return value if type(value) is int or type(value) is float and isfinite(value) else "未知"


def _integer(value):
    return value if type(value) is int else "未知"


def _name(value):
    return value if type(value) is str and value else "未知"


def _row(value):
    return value if type(value) is dict else {}


def _missing_fans(value):
    if type(value) not in (list, tuple):
        return "未知"
    return "、".join(record_label("fans.missing", item) for item in value) or "无"


def _source(value):
    if type(value) is str and value.startswith(("https://", "http://")):
        return "来源链接见资料详情"
    return record_label("reward.source", value)


def project_cli_records(view):
    """Return detached print lines and scoped raw diagnostics; no global status.

    Every numeric output is a direct field copy or 未知, not a reward/fan model.
    Endings use their actual event discriminator; no title or log inference.
    """
    data = _row(view)
    details = {key: deepcopy(data[key]) for key in _FIELDS if key in data}
    if type(view) is not dict:
        details["invalid_input"] = deepcopy(view)
    lines = []
    for field, heading in (("goal_results", "九项目标记录："), ("race_results", "比赛记录（含URA）：")):
        lines.append(heading)
        rows = data.get(field, _MISSING)
        if type(rows) is not list:
            lines.append("  记录列表未知")
            continue
        for raw in rows:
            row = _row(raw)
            name, rank = _name(row.get("name")), _integer(row.get("rank"))
            rank_source = record_label("rank.source", row.get("rank_source", _MISSING))
            if field == "goal_results":
                status = record_label("goal.status", row.get("status", _MISSING))
                missing = record_label("goal.missing", row.get("missing", _MISSING))
                lines.append(f"  {name}：{status}，名次={rank}，来源={rank_source}，缺依据={missing}")
                continue
            candidate = _row(row.get("unmodelled_rank_candidate"))
            candidate_rank, candidate_source = candidate.get("rank"), candidate.get("source")
            candidate_text = ""
            if (type(candidate_rank) is int and candidate_rank > 0
                    and type(candidate_source) is str
                    and candidate_source in ("manual", "caller_reported", "two_runner_simulation")):
                label = record_label("rank.source", candidate_source)
                candidate_text = f"；候选名次={candidate_rank}（{label}，仅供追溯，未用于结算）"
            fans, reward = _row(row.get("fans")), _row(row.get("reward"))
            bonus = fans.get("bonus_percent")
            bonus_text = f"{bonus}%" if type(bonus) is int and bonus >= 0 else "未知"
            after = row.get("fans_estimate_after")
            after_complete = row.get("fans_complete_after")
            after_completeness = ("完整" if after_complete is True else
                                  "仅已知部分" if after_complete is False else "完整性未知")
            after_text = f"{after}（{after_completeness}）" if type(after) is int and after >= 0 else "未知"
            fans_status = record_label("fans.status", fans.get("status", _MISSING))
            missing = _missing_fans(fans.get("missing", _MISSING))
            reward_status = record_label("reward.status", row.get("reward_status", reward.get("status", _MISSING)))
            base_status = record_label("reward.base_source_status", reward.get("base_source_status", _MISSING))
            calculation = record_label("reward.calculation_status", reward.get("calculation_status", _MISSING))
            selected = record_label("reward.selected_by", reward.get("selected_by", _MISSING))
            note = record_note("reward.note", reward.get("note", _MISSING))
            lines.append(f"  第{_integer(row.get('turn'))}回合 {name}：练习记录名次={rank}（{rank_source}）{candidate_text}，粉丝样本估计={_number(fans.get('sample_estimate'))}，基础={_number(fans.get('base'))}，状态={fans_status}，缺依据={missing}，记录加成={bonus_text}，赛后累计粉丝样本估计={after_text}；奖励状态={reward_status}，基础来源状态={base_status}，计算状态={calculation}，来源={_source(reward.get('source'))}，选择方式={selected}，属性每项={_number(reward.get('stat_each'))}，技能点={_number(reward.get('skill_points'))}；{note}；完整资格未知")
            if "note" in fans:
                lines.append("    粉丝说明：" + record_note("fans.note", fans["note"]))
    complete = data.get("fans_complete", _MISSING)
    completeness = "当前已记录赛事完整" if complete is True else "不完整，仅已知部分" if complete is False else "完整性未知"
    summary_note = record_note("fans.summary_note", data.get("fans_note", _MISSING))
    lines.append(f"累计粉丝样本估计（{completeness}）：{_number(data.get('fans_estimate'))}；{summary_note} 非真实粉丝。")
    conflict = record_label("conflict.source", data.get("race_conflict_source", _MISSING))
    rule = record_label("ending.rule", data.get("ending_rule", _MISSING))
    lines.append(f"赛后冲突来源={conflict}（冲突未裁决）；结局规则={rule}，均为社区参考。")
    lines.append("结局记录：")
    endings = data.get("ending_records", _MISSING)
    if type(endings) is not list:
        lines.append("  记录列表未知")
    else:
        for raw in endings:
            row = _row(raw)
            event = record_label("ending.event", row.get("event", _MISSING))
            status = record_label("ending.status", row.get("status", _MISSING))
            rule = record_label("ending.rule", row.get("rule", _MISSING))
            applied = "已发放" if row.get("applied") is True else "未发放" if row.get("applied") is False else "未知"
            note = record_note("ending.note", row.get("note", _MISSING))
            lines.append(f"  {event}：状态={status}，规则={rule}，发放状态={applied}；{note}")
    return {"lines": lines, "details": details}
