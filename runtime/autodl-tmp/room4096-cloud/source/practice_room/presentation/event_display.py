"""Display an existing native queue head without choosing or settling it."""

from copy import deepcopy
import json
from math import isfinite

from practice_room.events import legacy_dispatch
from .event_display_text import card_labels, is_builtin, story_labels, translate


SCHEMA = "practice-event-display/v1"
_STATS = ("速度", "持久力", "力量", "意志力", "智力")
_NUMERIC = {
    "max_hp": "体力上限", "hp": "体力", "mood": "心情", "pt": "技能点",
    "bond": "塔可羁绊", "card_bond": "支援卡羁绊", "pioneer": "开拓点",
    "boost": "次回合得意率", "unique_gain": "固有技能等级",
}
_DYNAMIC = {
    "guests": ("嘉宾", "加入人数受剩余容量限制，嘉宾类型由原规则生成。"),
    "card_event": ("支援连续事件", "由原规则推进对应支援事件。"),
    "extra_event": ("后续事件", "由原规则排入后续事件。"),
    "unlock_occurs": ("解锁事件", "由原规则排入解锁事件。"),
    "christmas_turn": ("圣诞时点", "由原规则记录该日期，并判定对应奖励。"),
}
_POSITIVE_BASIS = "user_positive_condition_practice"
_CONDITIONAL = {
    "圣诞事件时间存在来源冲突", "情人节：粉丝条件是否满足？",
    "粉丝感谢祭：条件是否满足？", "圣诞：粉丝条件是否满足？",
}
_IDENTITY = ("title", "source", "kind", "category", "random_event_id", "event_id",
             "event_owner_id", "event_instance_id", "occurrence_turn",
             "training_action", "pre_action_turn", "legacy_card_candidate",
             "legacy_tucker_candidate")
_PROJECTION_ERRORS = (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError)


def _native_copy(value):
    # Match the JSON representation of the existing public response.
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _probability(value):
    return value if _number(value) and 0 <= value <= 1 else None


def _signed(value):
    return f"{value:+g}" if type(value) is float and value else f"{value:+d}" if value else "0"


def _condition(name):
    if not isinstance(name, str):
        return "未知状态"
    if name == "切れ者":
        return "聪明伶俐（天赋异禀）"
    return translate(name)


def _effect_text(kind, value, name):
    if kind in _NUMERIC and _number(value):
        label = _NUMERIC[kind]
        return label, f"{label} {_signed(value)}"
    if kind == "stats" and isinstance(value, list) and len(value) == 5 and all(_number(v) for v in value):
        changes = [f"{stat} {_signed(n)}" for stat, n in zip(_STATS, value) if n]
        return "五维", "、".join(changes) if changes else "五维不变"
    if (kind == "hint" and isinstance(value, list) and len(value) == 2
            and isinstance(value[0], str) and _number(value[1])):
        return "技能提示", f"{name(value[0])} 提示 {_signed(value[1])}"
    if kind == "condition":
        return "状态", f"状态：{_condition(value)}"
    if kind == "random_condition":
        name = value.get("name") if isinstance(value, dict) else value
        probability = _probability(value.get("probability")) if isinstance(value, dict) else None
        if probability is None:
            return "可能获得状态", f"可能获得{_condition(name)}（概率未知，本地不代抽）"
        rate = f"{probability * 100:g}%"
        return "可能获得状态", f"可能获得{_condition(name)}（原生练习概率 {rate}，由系统判定）"
    if kind == "random_stats" and isinstance(value, dict):
        count, amount = value.get("count"), value.get("value")
        if type(count) is int and _number(amount):
            return "随机属性", f"系统随机选 {count} 项属性，各 {_signed(amount)}"
    if kind == "unlock" and type(value) is bool:
        return "塔可外出", "解锁塔可外出" if value else "不解锁塔可外出"
    if kind == "clear_known_bad" and type(value) is bool:
        return "已收录负面状态", "解除已收录负面状态" if value else "不解除负面状态"
    if kind in _DYNAMIC:
        return _DYNAMIC[kind]
    return "效果字段", f"{kind}：以原事件规则为准"


def _effects(effect, name):
    rows = []
    for kind, value in effect.items():
        label, text = _effect_text(kind, value, name)
        rows.append(dict(kind=kind, label=label, value=deepcopy(value), text=text))
    return rows


def _common_effect(outcomes):
    if not outcomes or not all(isinstance(outcome.get("effect"), dict) for outcome in outcomes):
        return {}
    first = outcomes[0]["effect"]
    return {key: value for key, value in first.items()
            if all(key in row["effect"] and type(row["effect"][key]) is type(value)
                   and row["effect"][key] == value for row in outcomes[1:])}


def _read_choices(game, event):
    """The public automatic view hides choices. Recover them from the native head.

    These are the existing read-only native classifiers, not the settlement
    entry point. The caller supplies the already detached Room state copy.
    """
    raw = game.pending_events[0]
    if "legacy_tucker_candidate" in event:
        full = legacy_dispatch.verified_tucker_head(game)
    elif "legacy_card_candidate" in event:
        full = legacy_dispatch.verified_head(game)
    else:
        full = game._classify_practice_event(raw)
    if (not isinstance(full, dict) or full.get("automatic") is not True
            or any(type(full.get(key)) is not type(event.get(key)) or full.get(key) != event.get(key)
                   for key in _IDENTITY)):
        return []
    positive = _positive_rows(event)
    if positive:
        # v4 rewrites the full classified candidates in its pure preview before
        # clearing automatic choices. Recover that same view, not the old queue
        # weights, and bind it to the published per-choice opportunity.
        from events import current_positive_condition_effects

        full = current_positive_condition_effects(full)
        if _positive_rows(full) != positive:
            return []
        return [game._positive_condition_choice_view(choice) for choice in full["choices"]]
    return full.get("choices", [])


def _positive_rows(event):
    rows = event.get("positive_condition_practice")
    if not isinstance(rows, list):
        return []
    accepted = {}
    invalid = set()
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("choice_index")) is not int
                or row["choice_index"] < 0 or not isinstance(row.get("condition"), str)
                or not row["condition"] or row.get("probability_basis") != _POSITIVE_BASIS
                or _probability(row.get("probability")) is None
                or "real_probability" not in row or row["real_probability"] is not None):
            continue
        key = row["choice_index"], row["condition"]
        record = {field: row[field] for field in (
            "choice_index", "condition", "probability", "probability_basis", "real_probability")}
        if key in accepted and accepted[key] != record:
            invalid.add(key)
        accepted[key] = record
    return [record for key, record in accepted.items() if key not in invalid]


def _percent(value):
    return f"{value * 100:g}%"


def _severe_failure_summary(event, index, outcomes, positive):
    # Classify the existing branch payloads only. This is a summary of one
    # already weighted result draw, never a second opportunity or a new weight.
    if event.get("failure_worst") is not True or index != 1 or len(outcomes) != 3 or len(positive) != 1:
        return None
    weights = {"injury": 0.0, "recovery": 0.0}
    granted = weights.copy()
    condition = positive[0]["condition"]
    for outcome in outcomes:
        chance, effect = _probability(outcome.get("probability")), outcome.get("effect")
        if chance is None or not isinstance(effect, dict):
            return None
        if effect.get("hp") == 10 and "stats" not in effect and "random_stats" not in effect:
            group = "recovery"
        elif effect.get("mood") == -3 and isinstance(effect.get("random_stats"), dict):
            group = "injury"
        else:
            return None
        weights[group] += chance
        if effect.get("condition") == condition:
            granted[group] += chance
    if abs(sum(weights.values()) - 1) > 1e-9 or abs(sum(granted.values()) - positive[0]["probability"]) > 1e-9:
        return None
    injury_points, recovery_points = (f"{granted[key] * 100:g}" for key in ("injury", "recovery"))
    return (f"重伤合计 {_percent(weights['injury'])}，恢复 {_percent(weights['recovery'])}；"
            f"{_condition(condition)}合计 {_percent(positive[0]['probability'])}，"
            f"其中重伤 {injury_points} 个百分点、恢复 {recovery_points} 个百分点。台服实际概率未知。")


def _conditional(event):
    if event.get("kind") == "scenario_ending_conflict":
        return "按已有评价与来源规则结算结局，最终奖励以实际结算为准。"
    if event.get("title") in _CONDITIONAL:
        return "由系统按原日期、粉丝或羁绊条件判定，候选不代表实际发放。"
    seasonal = event.get("seasonal_reference")
    if isinstance(seasonal, dict) and seasonal.get("status") == "unknown":
        return "发生回合未知，无法确定适用的季节候选。"
    return None


def _support_slot_matches(game, event):
    # Bound events carry the live slot and owner. A slot is not the attribute
    # index: the native settler takes stat_index from the classified choice.
    if "legacy_card_candidate" not in event:
        return True
    ref, slot = event.get("legacy_card_candidate"), event.get("legacy_card_slot")
    instances = getattr(game, "card_instances", None)
    if (not isinstance(ref, dict) or type(slot) is not int or not isinstance(instances, (list, tuple))
            or not 0 <= slot < len(instances) or not isinstance(instances[slot], dict)):
        return False
    active = instances[slot]
    return all(isinstance(ref.get(key), str) and active.get(key) == ref[key]
               for key in ("card_id", "instance_id"))


def _support_probabilities(game, event, choice, outcomes):
    if (choice.get("outcome_kind") != "random" or choice.get("rate_model") != "support_stat"
            or any(row.get("probability") is not None for row in outcomes)):
        return None, None
    index, better = choice.get("stat_index"), choice.get("better_index")
    stat_name = _STATS[index] if type(index) is int and 0 <= index < len(_STATS) else "相关属性"
    unavailable = f"本地练习按{stat_name}分档；当前属性或支援卡身份不足，分支比例未提供。"
    stats = getattr(game, "stats", None)
    if (len(outcomes) != 2 or type(index) is not int or not 0 <= index < len(_STATS)
            or type(better) is not int or better not in (0, 1)
            or not isinstance(stats, (list, tuple)) or not 0 <= index < len(stats)
            or any(type(value) is not int or value < 0 for value in stats)
            or not _support_slot_matches(game, event)):
        return None, unavailable
    shown = getattr(game, "display_stats", None)
    if not isinstance(shown, (list, tuple)) or not 0 <= index < len(shown):
        return None, unavailable
    from events import support_event_success_rate

    value = shown[index]
    try:
        rate, tier = support_event_success_rate(value)
    except ValueError:
        return None, unavailable
    weights = [1 - rate, 1 - rate]
    weights[better] = rate
    return weights, f"本地练习按{stat_name} {value}（{tier}）分档。台服实际概率未知。"


def _choice(game, choice, index, event, name, card_label, story_label, conditional, positive):
    automatic = event["automatic"]
    label = choice.get("label")
    label = label if isinstance(label, str) else ""
    effect = _native_copy(choice["effect"]) if isinstance(choice.get("effect"), dict) else None
    outcomes = choice.get("outcomes", [])
    if not isinstance(outcomes, list) or any(not isinstance(row, dict) for row in outcomes):
        outcomes = []
    outcomes = _native_copy(outcomes)
    outcome_mode = choice.get("outcome_kind")
    if outcome_mode not in ("random", "unknown", "unknown_common"):
        outcome_mode = "none" if not outcomes else "unknown"
    shown = dict(effect or {})
    if index == 0 and automatic and isinstance(event.get("automatic_effect"), dict):
        # Format the already guarded preview; the original effect copy stays intact.
        shown = _native_copy(event["automatic_effect"])
    if outcome_mode in ("random", "unknown_common"):
        shown.update(_common_effect(outcomes))
    resolution = "fixed" if shown else "unknown"
    note = conditional or None
    if automatic and conditional:
        resolution = "conditional"
        shown = {}
    elif event.get("kind") == "island_choice":
        resolution = "dynamic"
        note = "提示等级 +1；在编关系决定金色或普通技能，由原规则在结算时判定。"
    elif outcome_mode == "random":
        resolution = "random"
        note = note or "由系统抽取，候选结果不可选择。"
    elif outcome_mode in ("unknown", "unknown_common"):
        resolution = "unknown"
        note = note or "来源分歧或条件未知，不能指定任一候选为实际结果。"
    elif any(key in _DYNAMIC or key in ("random_condition", "random_stats") for key in shown):
        resolution = "dynamic"
    elif (automatic and isinstance(event.get("reference_selection"), dict)
          and not isinstance(event.get("automatic_effect"), dict)):
        # Legacy reference records require the original preview's full guard.
        resolution = "unknown"
        shown = {}
        note = "原生预览未确认可展示的参考效果。"
    if automatic and not shown and not outcomes and note is None:
        note = "暂无可独立确认的结算前效果。"
    if positive:
        random_field = shown.get("random_condition")
        if (isinstance(random_field, dict) and random_field.get("probability_basis") == _POSITIVE_BASIS
                and any(row["condition"] == random_field.get("name")
                        and row["probability"] == random_field.get("probability") for row in positive)):
            # Preserve the raw effect; show its one opportunity in the note.
            del shown["random_condition"]
        summary = _severe_failure_summary(event, index, outcomes, positive)
        if summary is None:
            summary = "、".join(f"{_condition(row['condition'])}合计 {_percent(row['probability'])}" for row in positive)
            summary = f"本地练习：{summary}。台服实际概率未知。"
        note = f"{note} {summary}" if note else summary
    weights, support_note = _support_probabilities(game, event, choice, outcomes)
    if support_note:
        note = f"{note} {support_note}" if note else support_note
    outcome_display = []
    for branch, row in enumerate(outcomes):
        raw_label = row.get("label")
        raw_label = raw_label if isinstance(raw_label, str) else ""
        native = row.get("effect")
        probability = weights[branch] if weights is not None else _probability(row.get("probability"))
        basis = ("support_stat" if support_note else
                 row["probability_basis"] if isinstance(row.get("probability_basis"), str) else
                 "native" if probability is not None else None)
        outcome_display.append(dict(
            label=card_label(raw_label, outcome=True) if card_label else name(raw_label),
            effects=_effects(native, name) if isinstance(native, dict) else [],
            probability=probability, probability_basis=basis,
            probability_kind=("practice_assumption" if weights is not None else
                              row["probability_kind"] if isinstance(row.get("probability_kind"), str) else None),
        ))
    return dict(
        index=None if automatic else index,
        label=story_label if story_label is not None else card_label(label) if card_label else name(label),
        effect=effect, effects=_effects(shown, name), outcomes=outcomes, outcome_display=outcome_display,
        outcome_mode=outcome_mode, resolution=resolution, note=note,
        probability=_probability(choice.get("probability")),
        probability_kind=choice.get("probability_kind") if isinstance(choice.get("probability_kind"), str) else None,
        rate_model=choice.get("rate_model") if isinstance(choice.get("rate_model"), str) else None,
    )


def event_display(game, event):
    """Build only the optional display DTO. The original event remains authoritative."""
    if (not getattr(game, "pending_events", None) or not isinstance(event, dict)
            or not isinstance(event.get("title"), str)
            or type(event.get("automatic")) is not bool or event.get("_classified") is not True):
        return None
    try:
        automatic = event["automatic"]
        positive = _positive_rows(event)
        if automatic:
            try:
                choices = _read_choices(game, event)
            except _PROJECTION_ERRORS:
                choices = []
            if not choices and isinstance(event.get("automatic_effect"), dict):
                choices = [{"label": "自动结算", "effect": event["automatic_effect"]}]
        else:
            choices = event.get("choices", [])
        if not isinstance(choices, list) or any(not isinstance(choice, dict) for choice in choices):
            choices = []
        source = event.get("source")
        source = source if isinstance(source, str) else None
        verified_card = ("legacy_card_slot" in event or "legacy_tucker_slot" in event) and source is not None
        authored = event.get("kind") == "content_effect_v1" and isinstance(event.get("event_id"), str)
        known = is_builtin(event) or verified_card or authored
        labels = card_labels(event, verified=verified_card)
        story = ()
        name = translate if known else str
        title = name(event["title"])
        if authored:
            title, story = story_labels(event, known)
        elif labels:
            title = labels[0]
        conditional = _conditional(event)
        event_note = event.get("note")
        event_note = event_note if isinstance(event_note, str) and event_note else None
        if automatic and not choices:
            uncertain = conditional or "原始自动候选未能核对，实际结算未知。"
            event_note = f"{event_note} {uncertain}" if event_note else uncertain
        trigger = event.get("event_trigger")
        trigger_probability = trigger.get("probability") if isinstance(trigger, dict) else None
        occurrence_id = event.get("event_id", event.get("random_event_id"))
        specialization = None
        if "card_effect_explanation" in event:
            specialization = "card_effect_explanation"
        elif event.get("kind") in ("island_choice", "scenario_ending_conflict", "chrono_optional_g1_choice"):
            specialization = event["kind"]
        result = dict(
            schema=SCHEMA, title=title, automatic=automatic, source=source, note=event_note,
            kind=event["kind"] if isinstance(event.get("kind"), str) else None, specialization=specialization,
            event_id=occurrence_id if type(occurrence_id) in (int, str) else None,
            probability=_probability(event.get("probability")),
            schedule_simulated_probability=_probability(event.get("schedule_simulated_probability")),
            trigger_probability=_native_copy(trigger_probability) if isinstance(trigger_probability, dict) else None,
            choices=[_choice(game, choice, index, event, name, labels[1] if labels else None,
                             story[index] if index < len(story) else None, conditional,
                             [row for row in positive if row["choice_index"] == index])
                     for index, choice in enumerate(choices)],
        )
        if positive:
            result["positive_condition_practice"] = positive
        return result
    except _PROJECTION_ERRORS:
        # An unsupported legacy display shape must never block state or settlement.
        return None
