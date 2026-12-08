"""Detached CLI-only skill labels; no catalog, engine, purchase or RNG imports.

Shop names are exact canonical source keys. Evolution names require BOTH the
complete numeric ID and exact source_name; no ID construction, alias search,
name-based deduplication, or eligibility/score inference takes place here.
The numeric guard remains authoritative for unresolved numeric identities.
Original objects and diagnostic enums are copied only into details. input_key
and target_id remain machine-interface values, never translated request keys.
"""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from re import fullmatch, search

from .zh_cn import SOURCE_BASELINE, UNKNOWN, ZhCnLexicon


_ELIGIBILITY = {"eligible": "符合条件", "ineligible": "不符合条件",
                "unknown": "未知", "already_evolved": "已进化"}
_HISTORY = {"known": "已核验", "unknown": "未知"}
_REASONS = {
    "not_at_stable_final_shop": "尚未处于稳定的终局商店阶段",
    "revision_unavailable": "无法核验当前状态版本",
    "rules_ineligible": "未满足进化规则条件",
    "rules_unknown": "进化规则所需事实未知",
    "rules_already_evolved": "目标技能已进化",
    "history_unknown": "进化历史未知",
    "distance_identity_conflict": "距离技能身份存在冲突",
    "original_identity_unresolved": "原技能身份未解决",
    "inherited_identity_unsupported": "不支持该继承技能身份参与进化",
    "scenario_interactions_unknown": "剧本进化额度及其他交互条件未知",
}


@lru_cache(maxsize=1)
def load_cli_skill_lexicon():
    """Explicit read-only dictionary load; no I/O occurs at module import."""
    try:
        return ZhCnLexicon(json.loads(Path(__file__).with_name("zh_cn.json").read_bytes()))
    except (OSError, TypeError, ValueError):
        return None


def _index(lexicon):
    if isinstance(lexicon, ZhCnLexicon):
        return lexicon
    if type(lexicon) is dict:
        try:
            return ZhCnLexicon(lexicon)
        except (TypeError, ValueError):
            pass
    return None


def _text(value):
    return type(value) is str and bool(value.strip())


def _unknown(raw, gap):
    return {"status": "unknown", "display": UNKNOWN,
            "details": {"original": deepcopy(raw), "gap": gap}}


def _source_name(raw, lexicon):
    if lexicon is None or not _text(raw):
        return _unknown(raw, "来源键或词典无效")
    return lexicon.lookup("skill_source_key", {"namespace": "skill_prices_canonical_alias", "source_key": raw},
                          original=raw, context={"baseline": SOURCE_BASELINE})


def project_cli_skill_purchase_log(raw):
    """Display the exact source-key name in a recent purchase log."""
    if type(raw) is not str:
        return None
    match = fullmatch(r"学习([^\r\n\u2028\u2029]+)：消耗(0|[1-9][0-9]*)技能点（取整近似）。", raw)
    if match is None:
        return None
    key, cost = match.groups()
    name = _source_name(key, load_cli_skill_lexicon())
    if name["status"] != "known" or name["details"].get("identity_status") != "resolved":
        return None
    return f"学习{name['display']}：消耗{cost}技能点（取整近似）。"


def project_cli_training_hint_log(raw):
    """Display a resolved skill name in a complete recent training-hint line."""
    if type(raw) is not str:
        return None
    match = fullmatch(r"训练提示（近似）：([^\r\n\u2028\u2029]+?) · ([^\r\n\u2028\u2029]+) \+([1-9][0-9]*)级。", raw)
    if match is None:
        return None
    card, key, level = match.groups()
    # C0, C1 and format character ranges match the Web event source guard.
    if not card.strip() or search(
            r"[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f\U0001aff0-\U0001b16f]", card):
        return None
    name = _source_name(key, load_cli_skill_lexicon())
    if name["status"] != "known" or name["details"].get("identity_status") != "resolved":
        return None
    return f"训练提示（近似）：{card} · {name['display']} +{level}级。"


def _numeric_name(skill_id, source_name, lexicon):
    raw = {"skill_id": skill_id, "source_name": source_name}
    if (lexicon is None or type(skill_id) is not str or not skill_id.isascii()
            or not skill_id.isdigit() or not _text(source_name)):
        return _unknown(raw, "必须提供完整字符串数值 ID 与精确来源名")
    numeric = lexicon.lookup("skill_numeric", {"namespace": "bwiki_numeric_skill_id", "skill_id": skill_id},
                             context={"baseline": SOURCE_BASELINE})
    if numeric["status"] != "known":
        result = _unknown(raw, "数值身份未解决或未收录")
        result["details"]["numeric"] = deepcopy(numeric)
        return result
    result = lexicon.lookup("skill_numeric_source_name",
                            {"namespace": "bwiki_numeric_skill_source_name", "skill_id": skill_id,
                             "source_name": source_name}, original=source_name,
                            context={"baseline": SOURCE_BASELINE})
    result["details"]["numeric"] = deepcopy(numeric["details"])
    return result


def _duplicates(rows, field):
    seen = set()
    for row in rows:
        key = row.get(field) if type(row) is dict else None
        if type(key) is str:
            if key in seen:
                return True
            seen.add(key)
    return False


def _enum(value, labels):
    return labels.get(value, "未知") if type(value) is str else "未知"


def project_cli_skill_shop(shop, lexicon):
    """Keep row order and raw input keys; reject duplicate source identities."""
    result = {"status": "unknown", "rows": [], "details": {"original": deepcopy(shop)}}
    if type(shop) is not list:
        result["details"]["gap"] = "商店资料形状未知"
        return result
    index = _index(lexicon)
    duplicate = _duplicates(shop, "name")
    for row in shop:
        raw = row.get("name") if type(row) is dict else None
        label = _unknown(raw, "商店来源键重复") if duplicate else _source_name(raw, index)
        result["rows"].append({"status": label["status"], "display": label["display"],
                               "input_key": raw if _text(raw) else None,
                               "details": {"original": deepcopy(row), "translation": deepcopy(label["details"])}})
    if index is not None and not duplicate and all(row["status"] == "known" for row in result["rows"]):
        result["status"] = "known"
    return result


def project_cli_skill_evolution(view, lexicon):
    """Name/status projection only; original revision/selectability stay in DTO."""
    result = {"status": "unknown", "rows": [], "history_status": "未知", "gaps": "未知",
              "details": {"original": deepcopy(view)}}
    if type(view) is not dict or type(view.get("candidates")) is not list:
        result["details"]["gap"] = "进化资料形状未知"
        return result
    result["history_status"] = _enum(view.get("history_status"), _HISTORY)
    gaps = view.get("gaps")
    if type(gaps) is list:
        result["gaps"] = f"共 {len(gaps)} 项，见资料详情" if gaps else "无"
    index = _index(lexicon)
    duplicate = _duplicates(view["candidates"], "target_id")
    for raw in view["candidates"]:
        row = raw if type(raw) is dict else {}
        if duplicate:
            original = _unknown(row.get("original_name"), "进化目标身份重复")
            target = _unknown(row.get("target_name"), "进化目标身份重复")
        else:
            original = _numeric_name(row.get("original_id"), row.get("original_name"), index)
            target = _numeric_name(row.get("target_id"), row.get("target_name"), index)
        reasons = row.get("reasons")
        translated_reasons = [_enum(reason, _REASONS) for reason in reasons] if type(reasons) is list else ["未知"]
        result["rows"].append({
            "status": "known" if original["status"] == target["status"] == "known" else "unknown",
            "original_name": original["display"], "target_name": target["display"],
            "original_id": row.get("original_id") if _text(row.get("original_id")) else None,
            "target_id": row.get("target_id") if _text(row.get("target_id")) else None,
            "eligibility": _enum(row.get("eligibility"), _ELIGIBILITY),
            "selectable": "是" if row.get("selectable") is True else "否" if row.get("selectable") is False else "未知",
            "reasons": translated_reasons,
            "details": {"original": deepcopy(raw), "original_translation": deepcopy(original["details"]),
                        "target_translation": deepcopy(target["details"])},
        })
    if index is not None and not duplicate and all(row["status"] == "known" for row in result["rows"]):
        result["status"] = "known"
    return result
