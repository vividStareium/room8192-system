"""CLI labels and net changes for one native current-event interaction.

The CLI can use the shared native DTO for a bound v4 head. Other events retain
the existing legacy observation and label checks. No Room identity is invented.
The shared choice schema and native indices must align before rendering.
The post-call comparison uses observed state independently of candidate effects.

Coverage includes seven local manual actor events, five ordinary actor outings,
the existing five-card legacy pool, verified Tucker instances, six stories,
and the native fan letter, crane game, extra training, and optional G1 previews.
Seasonal identities remain unknown. General historical logs are outside this slice.
"""

from copy import deepcopy
from hashlib import sha256

import events
import extra_events
from optional_races import race_at
from practice_room.races import optional_g1

from practice_room.unified_config import IDENTITY as UNIFIED_IDENTITY, OPTIONAL_G1_TOP3_V4

from . import legacy_actor
from .current_event import observe_current_event
from .zh_cn import SOURCE_BASELINE, UNKNOWN


UNCOVERED_CURRENT_EVENT_SCOPES = (
    "六条已核验剧情、七条手动角色事件及五条普通角色外出以外的角色内容和随机事件",
    "季节、节日及其他未接入中文身份投影的事件",
    "无法核验完整来源、队列元数据或活动实例的卡片事件",
)
UNFINISHED_CLI_SURFACES = ("print_recent_log 历史裸串", "其他历史日志与记录的全面中文化")
_ROUTE_FIELDS = ("title", "source", "automatic", "classification", "_classified",
                 "legacy_card_candidate", "legacy_tucker_candidate", "legacy_card_slot",
                 "legacy_tucker_slot", "card_index", "random_event_id", "pre_action_turn", "kind", "tucker_slot")
_DIRECT_EFFECT_FIELDS = {"hp": ("体力", "hp_point"), "bond": ("塔可羁绊", "bond_point")}


def _same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def _text(value):
    return type(value) is str and bool(value.strip())


def _shared_event_bound(game, preview):
    """Limit the shared view to native, independently identified v4 heads."""
    config = game._config()
    if (config is None or config.episode_behavior != OPTIONAL_G1_TOP3_V4
            or config.identity != UNIFIED_IDENTITY or game.content_identity != UNIFIED_IDENTITY):
        return False
    head = game.pending_events[0]
    # _event_view has already verified these instance-bound heads.
    for candidate, slot in (("legacy_card_candidate", "legacy_card_slot"),
                            ("legacy_tucker_candidate", "legacy_tucker_slot")):
        if candidate in head:
            return (_same(head[candidate], preview.get(candidate)) and type(preview.get(slot)) is int)

    event_id, turn = head.get("random_event_id"), game.turn
    if type(event_id) is int:
        legacy_actor._owner_context(config.snapshot(), deepcopy(game.content_identity))
        outing = legacy_actor._OUTING_TEMPLATES.get(event_id)
        if outing:
            core = legacy_actor._manual_core(head, event_id, require_classified=False)
            return (game.turn_in_progress is True and game._last_ordinary_outing is True
                    and not (game.camp_training or game.ura_stage or game.done or game.final_shop)
                    and 1 <= turn <= 72 and core is not None
                    and sha256(legacy_actor._canonical(core).encode("utf-8")).hexdigest() == outing[0])
        if not (2 <= turn <= 72 and game.turn_in_progress is False and head.get("pre_action_turn") == turn):
            return False
        manual = legacy_actor._TEMPLATES.get(event_id)
        if manual:
            return legacy_actor._matches_head(head, event_id, turn, manual[0], require_classified=False)
        if event_id != 23 or preview.get("automatic") is not True:
            return False
        # 名指導 is native automatic and was outside the old seven manual IDs.
        template = deepcopy((extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS)[event_id])
        template.update(random_event_id=event_id, pre_action_turn=turn)
        template["note"] += legacy_actor._PRE_ACTION_NOTE
        return _same(head, template) or _same(head, events.classify_event(template))

    if (event_id in ("chrono_training_practice_0", "chrono_training_practice_1")
            and head.get("kind") == "chrono_training_practice"):
        first = event_id == "chrono_training_practice_0"
        reference = extra_events.chrono_random_references()[1 if first else 2]
        if (preview.get("automatic") is not True or head.get("title") != reference["title"]
                or head.get("source") != reference["source"] or type(turn) is not int or not 1 <= turn <= 72
                or not _same(head.get("occurrence_turn"), turn) or type(head.get("training_action")) is not int
                or head["training_action"] not in range(5) or len(head["choices"]) != 1):
            return False
        plain, extra = (row["effect"] for row in reference["variants"])
        choice = head["choices"][0]
        return (choice.get("outcome_kind") == "random" and choice.get("effect") == {}
                and _same([row["effect"] for row in choice["outcomes"]],
                          [plain, dict(plain, **extra) if first else extra])
                and all("probability" not in row for row in choice["outcomes"]))

    stat, worst = head.get("failure_stat"), head.get("failure_worst")
    if type(stat) is int and 0 <= stat < 5 and type(worst) is bool:
        template = events.training_failure(stat, worst)
        return _same(head, template) or _same(head, events.classify_event(template))
    return False


def observe_cli_current_event(game, *, include_actor_outings=False):
    """Get the shared DTO from the same detached native head as the Web view."""
    try:
        from .event_display import event_display
    except ModuleNotFoundError as exc:
        if exc.name != "practice_room.presentation.event_display":
            raise
        # The separately delivered CLI also works before the shared module lands.
        return observe_current_event(game, include_actor_outings=include_actor_outings)
    try:
        observed = deepcopy(game)
        preview = observed._event_view()
        if type(preview) is dict and _shared_event_bound(observed, preview):
            shared = event_display(observed, preview)
            if shared is not None:
                return dict(event=preview, legacy_event=None, shared_event=shared)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, RecursionError):
        pass
    return observe_current_event(game, include_actor_outings=include_actor_outings)


def _read_shared_event(event, shared, *, mixed_pool):
    if (type(shared) is not dict or shared.get("schema") != "practice-event-display/v1"
            or shared.get("automatic") is not event["automatic"] or not _text(shared.get("title"))
            or type(shared.get("choices")) is not list):
        return None
    rows = shared["choices"]
    automatic = event["automatic"]
    expected = [None] if automatic else list(range(len(event["choices"])))
    if (len(rows) != len(expected) or any(type(row) is not dict or not _text(row.get("label"))
            or "index" not in row or not _same(row["index"], index) for row, index in zip(rows, expected))):
        return None

    lines = []
    try:
        for row in rows:
            index = row["index"]
            prefix = "自动效果候选" if automatic else f"选项{index}效果候选"
            text = "、".join(effect["text"] for effect in row["effects"])
            if text:
                lines.append(f"{prefix}（结算前）：{text}。")
            if _text(row.get("note")):
                lines.append(f"{prefix}说明：{row['note']}")
            for outcome_index, outcome in enumerate(row["outcome_display"]):
                chance = outcome["probability"]
                rate = f"，练习权重 {100 * chance:g}%" if chance is not None else ""
                effects = "、".join(effect["text"] for effect in outcome["effects"])
                detail = f"：{effects}" if effects else ""
                lines.append(f"{prefix}的结果 {outcome_index}（只读，不可选择{rate}）：{outcome['label']}{detail}")
    except (KeyError, TypeError, ValueError):
        return None
    note = shared.get("note")
    if _text(note):
        # The renderable choice notes already contain the state rate and alias.
        # The full shared event note is also retained in the raw detail below.
        if not shared.get("positive_condition_practice"):
            if mixed_pool:
                note = note.replace(legacy_actor._PRE_ACTION_NOTE, "", 1)
            if _text(note):
                lines.append(note)
    return ([] if automatic else [row["label"] for row in rows]), lines


def _effective_amount_text(sample, choice):
    """Match each typed amount to a unique component of the verified effect."""
    effect = sample.get("candidate_effect")
    amounts = sample.get("amounts")
    if (type(effect) is not dict or not effect or not _same(effect, choice["effect"])
            or type(amounts) is not list):
        return None

    expected = {}
    for field, value in effect.items():
        if field == "stats":
            labels = ("速度", "耐力", "力量", "意志", "智力")
            if type(value) is not list or len(value) != len(labels):
                return None
            for component, (label, gain) in enumerate(zip(labels, value)):
                expected[field, component] = (label, "stat_gain_before_add_stats", gain)
        elif field in _DIRECT_EFFECT_FIELDS:
            label, unit = _DIRECT_EFFECT_FIELDS[field]
            expected[field, None] = (label, unit, value)
        else:
            return None

    parts = []
    for amount in amounts:
        if type(amount) is not dict:
            return None
        field, component = amount.get("field"), amount.get("component")
        if (type(field) is not str or "component" not in amount
                or (component is not None and type(component) is not int)):
            return None
        bound = expected.pop((field, component), None)
        if bound is None:
            return None
        label, unit, value = bound
        resolved = amount.get("resolved_value")
        if (type(value) is not int or type(resolved) is not int or not _same(amount.get("source_value"), value)
                or resolved != value or amount.get("unit") != unit
                or amount.get("rounding") != "already_effective_no_rescale"):
            return None
        if resolved:
            parts.append(f"{label}{resolved:+d}")
    return "、".join(parts) if not expected and parts else None


def _direct_effect_explanations(event, head, context):
    """Display the source-bound numeric samples for direct Tucker guidance choices."""
    ref = head.get("legacy_tucker_candidate")
    explanation = head.get("card_effect_explanation")
    if (type(ref) is not dict or ref.get("kind") != "guidance" or type(explanation) is not dict
            or type(context) is not dict or context.get("status") != "known"
            or context.get("baseline") != SOURCE_BASELINE or context.get("template_version") != SOURCE_BASELINE):
        return []
    card_id, instance_id = ref.get("card_id"), ref.get("instance_id")
    occurrence, selection = ref.get("occurrence_key"), ref.get("selection_sha256")
    source = head.get("source")
    identity = context.get("event_identity")
    if (not all(_text(value) for value in (card_id, instance_id, occurrence, selection, source))
            or type(identity) is not dict or identity.get("family") != "tucker"
            or not _same(identity.get("key"), {"card_id": card_id, "kind": "guidance"})
            or identity.get("instance_id") != instance_id or identity.get("occurrence_key") != occurrence
            or context.get("selection_sha256") != selection
            or explanation.get("schema") != "card-effect-explanation/v1" or explanation.get("status") != "known"
            or explanation.get("actual_delta") != "journal_before_after_only"
            or explanation.get("card_id") != card_id or explanation.get("instance_id") != instance_id
            or not _same(explanation.get("level"), 50) or not _same(explanation.get("source"), source)):
        return []

    # The verified head owns provenance. The independent preview only checks alignment.
    samples = explanation.get("samples")
    choices = head["choices"]
    if (type(samples) is not list or len(samples) != len(choices)
            or head.get("probability", False) is not None or event.get("probability", False) is not None
            or not _same(explanation, event.get("card_effect_explanation"))
            or not _same(choices, event["choices"])):
        return []
    lines = []
    for index, (choice, sample) in enumerate(zip(choices, samples)):
        if (type(choice) is not dict or set(choice) != {"label", "effect"}
                or type(sample) is not dict or sample.get("value_basis") != "effective"
                or "outcome_index" not in sample or sample["outcome_index"] is not None
                or not _same(sample.get("choice_index"), index) or not _same(sample.get("raw_index"), index)
                or not _same(sample.get("label"), choice["label"])):
            return []
        values = _effective_amount_text(sample, choice)
        if values is None:
            return []
        lines.append(f"选项{index}效果候选（已加成有效值，不再乘算）：{values}。"
                     "真实触发概率未知。实际结算变化以结算记录和前后状态为准。")
    return lines


def _actor_labels(event, projection, *, outing):
    """Bind the verified actor labels to this complete, ordered manual preview."""
    kind = "legacy_actor_outing/v1" if outing else "legacy_actor/v1"
    if (type(projection) is not dict
            or set(projection) != {"kind", "status", "title", "automatic", "classification", "choices", "details"}
            or projection["kind"] != kind or projection["status"] != "known"
            or not _text(projection["title"]) or projection["automatic"] is not False
            or projection["classification"] != "player_choice"):
        raise ValueError("角色显示投影形状未知")
    details = projection["details"]
    detail_fields = {"label_kind", "source_baseline", "owner", "original_event"}
    if outing:
        detail_fields.update(("phase", "observed_turn"))
    if (type(details) is not dict or set(details) != detail_fields
            or details["label_kind"] != "整理显示标签"
            or details["source_baseline"] != "e1380116eb9c73c84d91ff32a13a1074f323b28a"):
        raise ValueError("角色显示来源未知")
    owner = details["owner"]
    if (type(owner) is not dict
            or set(owner) != {"character_id", "variant_id", "content_version", "selected_sha256", "event_id", "binding_id"}
            or not all(_text(value) for value in owner.values())
            or owner["character_id"] != "chrono-genesis"
            or owner["variant_id"] not in ("chrono-genesis-historian", "chrono-genesis-historian-stories-v1")
            or owner["content_version"] not in ("island-practice-v1", "island-practice-unified-v1", "island-practice-rules-v1")
            or owner["event_id"] != "chrono-genesis-legacy-events"
            or owner["binding_id"] != "legacy.character.chrono-genesis"
            or len(owner["selected_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in owner["selected_sha256"])):
        raise ValueError("角色显示身份或绑定未知")
    event_fields = {"_classified", "automatic", "card_index", "category", "choices", "classification",
                    "note", "probability", "random_event_id", "source", "title", "trigger"}
    phase_fields = ({"schedule_source", "schedule_status", "schedule_probability", "schedule_simulated_probability"}
                    if outing else {"pre_action_turn"})
    if (set(event) != event_fields | phase_fields
            or not _same(event, details["original_event"])
            or event["_classified"] is not True or event["automatic"] is not False
            or event["classification"] != "player_choice"
            or event["card_index"] is not None or event["trigger"] is not None or event["probability"] is not None
            or not all(_text(event[key]) for key in ("title", "source", "note"))):
        raise ValueError("角色完整分类头与当前预览不符")
    turn = details["observed_turn"] if outing else event["pre_action_turn"]
    if type(turn) is not int or not 1 <= turn <= 72:
        raise ValueError("角色完整分类头与当前预览不符")
    event_id = event["random_event_id"]
    if outing:
        if (details["phase"] != "post_action" or event["category"] != "角色外出"
                or any(owner[key] != UNIFIED_IDENTITY[key] for key in ("variant_id", "content_version", "selected_sha256"))
                or event["schedule_source"] != "https://altema.jp/umamusume/balancetyousei"
                or event["schedule_status"] != "simulated_assumption" or event["schedule_probability"] is not None
                or not _same(event["schedule_simulated_probability"], 1.0)):
            raise ValueError("普通角色外出的行动后观察或本地绑定不符")
    elif event["category"] != ("角色随机事件" if event_id <= 13 else "胜负服事件"):
        raise ValueError("角色完整分类头与当前预览不符")
    rows = projection["choices"]
    count = 3 if outing and event_id == 20 else 2
    if type(rows) is not list or len(rows) != count or len(event["choices"]) != count:
        raise ValueError("角色实际选项数量不符")
    labels = []
    for index, (row, choice) in enumerate(zip(rows, event["choices"])):
        if (type(row) is not dict or set(row) != {"choice_index", "label"}
                or type(row["choice_index"]) is not int or row["choice_index"] != index or not _text(row["label"])
                or set(choice) != {"label", "effect"} or type(choice["effect"]) is not dict):
            raise ValueError("角色实际选项索引或形状不符")
        labels.append(row["label"])
    return labels


def _is_crane_preview(event):
    # This native preview has no event ID. Match the entire classified record.
    return _same(event, {
        "title": "抓娃娃",
        "source": ("https://uma-reference.b-cdn.net/guide/percentages-of-events | "
                   "https://gamewith.jp/uma-musume/article/show/259145"),
        "note": "约25%为社区近似；固定抓到3个、每局一次及与其他事件共存均为练习假设，无人岛台服未验证。",
        "_classified": True,
        "classification": "automatic",
        "automatic": True,
        "choices": [],
        "automatic_effect": {"hp": 10, "mood": 1, "hint": ["直线回复", 1]},
        "automatic_effect_note": (
            "自动结算前的选定候选效果字段，不可由玩家选择；并非实际变化，"
            "体力、属性、羁绊等可能受上限或当前状态影响。来源选定与未验证信息见事件说明。"),
    })


def _is_extra_training_preview(event):
    turn, action = event.get("occurrence_turn"), event.get("training_action")
    if type(turn) is not int or not 1 <= turn <= 72 or type(action) is not int or not 0 <= action < 5:
        return False
    return _same(event, {
        "title": "追加の自主トレ",
        "kind": "chrono_training_practice",
        "random_event_id": "chrono_training_practice_2",
        "category": "独立训练后练习事件",
        "occurrence_turn": turn,
        "training_action": action,
        "repeatable_instance_version": 1,
        "source": ("https://uma-reference.b-cdn.net/guide/percentages-of-events | "
                   "https://gamewith.jp/uma-musume/article/show/502583"),
        "note": ("成功普通训练后约6%为Global社区练习近似，分母为符合当前练习范围的成功训练；"
                 "样本和台服适用性未知，非台服真值。非合宿、非URA及与其他事件共存"
                 "为未证实的练习假设。负面状态清除范围及无人岛NPC羁绊未知，暂不计入。"),
        "probability": None,
        "schedule_simulated_probability": 0.06,
        "schedule_status": "global_community_practice_approximation",
        "_classified": True,
        "classification": "player_choice",
        "automatic": False,
        "choices": [
            {"label": "クロノの心意気を買うよ！頑張れ！",
             "effect": {"hp": -5, "stats": [5 if index == action else 0 for index in range(5)]}},
            {"label": "切り上げ時って判断は間違ってないよ", "effect": {"hp": 5}},
        ],
    })


def _is_optional_g1_preview(event):
    # The CLI observation has no room turn or race history. Check the native
    # race identity in its own turn without reading or reconstructing game state.
    turn, race_id = event.get("race_turn"), event.get("race_id")
    if type(turn) is not int or not 1 <= turn <= 72 or type(race_id) is not str or not race_id:
        return False
    race = race_at(turn, race_id)
    if race is None or race.grade != "G1":
        return False
    return _same(event, {
        "title": "レース勝利！(1着)",
        "kind": "chrono_optional_g1_choice",
        "race_turn": turn,
        "race_id": race_id,
        "category": "比赛后事件",
        "source": "https://gamewith.jp/uma-musume/article/show/502422",
        "note": "共同奖励已结算；下选项体力按四种结果等概率练习假设，真实概率未知。两项提示是否获得及提示池未知，未发放；台服未核实。",
        "_classified": True,
        "classification": "player_choice",
        "automatic": False,
        "choices": [
            {"label": "うん、着実に刻まれたよ", "effect": {"hp": -15}},
            {"label": "まだまだ、もっと積み重ねていこう！", "effect": {}, "outcome_kind": "random",
             "outcomes": [{"label": f"体力{hp}", "effect": {"hp": hp}} for hp in (-5, -10, -20, -30)]},
        ],
    })


def project_cli_current_event(observation, *, story_projection=None):
    """Detached labels in actual choice order; unknown still uses original indices.

    action_ready validates preview shape only. It grants no game action authority;
    the unchanged choose_event/resolve_automatic_event remains responsible for
    real queue validity. automatic choices are always empty in this CLI DTO.
    """
    result = {"status": "unknown", "title": UNKNOWN, "automatic": None, "action_ready": False,
              "choices": [], "explanations": [], "uncovered": list(UNCOVERED_CURRENT_EVENT_SCOPES),
              "details": {"observation": deepcopy(observation)}}
    if type(observation) is not dict or set(observation) not in (
            {"event", "legacy_event"}, {"event", "legacy_event", "shared_event"}):
        result["details"]["gap"] = "缺少无应用身份字段的当前观察"
        return result
    event = observation["event"]
    if type(event) is not dict or type(event.get("automatic")) is not bool or type(event.get("choices")) is not list:
        result["details"]["gap"] = "当前事件预览形状未知"
        return result
    automatic, choices = event["automatic"], event["choices"]
    result["automatic"] = automatic
    if automatic:
        result["action_ready"] = choices == []
    else:
        result["choices"] = [UNKNOWN for _ in choices]
        result["action_ready"] = bool(choices) and all(type(row) is dict and _text(row.get("label")) for row in choices)
    if not result["action_ready"]:
        result["details"]["gap"] = "预览不满足原玩家选项或自动唯一继续的形状"
        return result
    turn = event.get("pre_action_turn")
    pre_action = type(turn) is int and 2 <= turn <= 72
    event_id = event.get("random_event_id")
    actor = type(event_id) is int and event_id in (10, 11, 12, 13, 15, 16, 17)
    card, tucker = event.get("legacy_card_candidate"), event.get("legacy_tucker_candidate")
    card_from_pool = pre_action and (
        (type(card) is dict and "legacy_tucker_candidate" not in event and card.get("kind") in ("normal", "chain"))
        or (type(tucker) is dict and "legacy_card_candidate" not in event and tucker.get("kind") == "guidance"
            and tucker.get("pre_action") is True and _same(tucker.get("turn"), turn))
    )
    scheduling_note = ("练习房在符合条件且候选池非空的回合抽一次，整池命中率为 40%。"
                       "命中后从合格条目中等概率抽一条。单条发生概率取决于候选池，"
                       "连锁后续和事件结果各按自身规则处理。台服实际概率待核。")
    if "shared_event" in observation:
        shared = observation["shared_event"]
        # The shared observation already checked the raw actor or bound card head.
        mixed_pool = card_from_pool or (pre_action and (actor or (type(event_id) is int and event_id == 23)))
        rendered = _read_shared_event(event, shared, mixed_pool=mixed_pool)
        if rendered is not None:
            labels, explanations = rendered
            if mixed_pool:
                explanations.insert(0, scheduling_note)
            result.update(status="known", title=shared["title"], choices=labels,
                          explanations=explanations, uncovered=[])
            result["details"]["shared_event"] = shared["schema"]
            return result
    legacy = observation["legacy_event"]
    if (event.get("kind") == "chrono_optional_g1_choice"
            or event.get("title") in ("レース勝利！(1着)", "G1レース後の選択")):
        top3 = "choice_rule" in event or "race_rank" in event
        if (story_projection is None and type(legacy) is dict and legacy.get("status") == "unknown"
                and (optional_g1.is_top3_preview(event) if top3 else _is_optional_g1_preview(event))):
            result.update(status="known", title="G1 赛后选择", uncovered=[],
                          choices=["稳妥选择（体力减少 15）", "挑战选择（体力随机减少）"],
                          explanations=[
                              "练习房的共同比赛奖励已计入，本次选择只处理赛后效果。提示是否获得及提示池未知，未发放。台服未核实。",
                              "挑战项的体力减少候选为 5、10、20、30，由系统抽取，不可选择。各结果等概率仅为练习假设，真实概率未知。",
                          ])
            if top3:
                rank = event["race_rank"]
                band = "前三" if rank <= optional_g1.TOP3_MAX_RANK else "第 4 名及以后"
                losses = "、".join(str(-hp) for hp in optional_g1.challenge_hp(rank))
                awards = ("练习房的共同比赛奖励已计入。" if rank == 1
                          else "非首名的比赛奖励与粉丝仍未知。")
                result["explanations"] = [
                    f"本场练习结算名次第 {rank} 名（{band}）。{awards}本次选择只处理赛后效果。"
                    "提示是否获得及提示池未知，未发放。台服未核实。",
                    f"挑战项的体力减少候选为 {losses}，由系统抽取，不可选择。"
                    "分档和候选值按用户指定。组内等概率仅为本地练习假设，真实概率未知。",
                ]
        else:
            result["details"]["gap"] = "赛后事件身份或原选项形状未核验"
        return result
    outing = type(event_id) is int and 18 <= event_id <= 22
    kind = legacy.get("kind") if type(legacy) is dict else None
    if actor or outing or kind in ("legacy_actor/v1", "legacy_actor_outing/v1"):
        try:
            if not (actor or outing) or story_projection is not None:
                raise ValueError("当前事件超出角色显示范围")
            labels = _actor_labels(event, legacy, outing=outing)
            explanations = ["整理显示标签"]
            if actor and pre_action:
                explanations.append(scheduling_note)
            result.update(status="known", title=legacy["title"], choices=labels,
                          explanations=explanations, uncovered=[])
        except (ValueError, RecursionError) as exc:
            result["details"]["gap"] = str(exc)
        return result
    if story_projection is not None:
        result["details"]["story_projection"] = deepcopy(story_projection)
        if (type(story_projection) is dict and story_projection.get("status") == "known"
                and automatic is False and _text(story_projection.get("title"))
                and type(story_projection.get("choices")) is list
                and len(story_projection["choices"]) == len(choices)
                and all(_text(label) for label in story_projection["choices"])
                and type(story_projection.get("details")) is dict
                and _same(story_projection["details"].get("title"), event.get("title"))
                and _same(story_projection["details"].get("choices"), [row["label"] for row in choices])):
            result.update(status="known", title=story_projection["title"],
                          choices=deepcopy(story_projection["choices"]), uncovered=[])
        # A rejected story projection can never fall through to legacy labels.
        return result
    if type(legacy) is not dict or legacy.get("status") != "known":
        # The observer has no bound card projection for the native fan letter.
        # Match its classified preview after action_ready has checked the empty choices.
        if (automatic and type(legacy) is dict and legacy.get("status") == "unknown"
                and set(event) == {"title", "choices", "source", "note", "kind", "random_event_id",
                                   "probability", "schedule_simulated_probability", "occurrence_turn",
                                   "_classified", "classification", "automatic"}
                and event["title"] == "ファンレター / 粉丝来信"
                and event["kind"] == "fan_letter_practice" and event_id == "fan_letter_practice_v1"
                and event["_classified"] is True and event["classification"] == "automatic"
                and type(event["occurrence_turn"]) is int and 1 <= event["occurrence_turn"] <= 72
                and event["probability"] is None and _same(event["schedule_simulated_probability"], 0.04)
                and _text(event["source"]) and _text(event["note"])):
            result.update(status="known", title="粉丝来信",
                          explanations=["合格回合独立抽取 4% 为练习假设，真实触发概率未知。"], uncovered=[])
            return result
        if type(legacy) is dict and legacy.get("status") == "unknown":
            if automatic and event.get("title") == "抓娃娃" and _is_crane_preview(event):
                result.update(status="known", title="抓娃娃", uncovered=[],
                              explanations=["符合练习条件的普通外出后，约 25% 为练习参考，真实触发概率未知。"])
                return result
            if not automatic and event_id == "chrono_training_practice_2" and _is_extra_training_preview(event):
                result.update(status="known", title="追加自主训练", uncovered=[],
                              choices=["我赞赏创世这份干劲！加油！", "你决定到此为止没有错"],
                              explanations=["符合练习范围的成功普通训练后，约 6% 为练习估计，真实触发概率未知。"])
                return result
        result["details"]["gap"] = "当前身份未覆盖或既有 bound 校验未通过；不回退猜名"
        return result
    try:
        details = legacy["details"]
        head = details["original_event"]
        if type(head) is not dict or not _text(legacy.get("title")):
            raise ValueError("缺少已核验完整分类头")
        for field in _ROUTE_FIELDS:
            if (field in head) != (field in event) or not _same(head.get(field), event.get(field)):
                raise ValueError("完整头与预览的路由身份不一致")
        if (legacy.get("automatic") is not automatic
                or legacy.get("classification") != ("automatic" if automatic else "player_choice")
                or type(head.get("choices")) is not list or type(legacy.get("choices")) is not list
                or len(head["choices"]) != len(legacy["choices"])):
            raise ValueError("完整分类头与中文投影形状不一致")
        if not automatic and (len(choices) != len(head["choices"])
                              or not _same([row["label"] for row in choices], [row["label"] for row in head["choices"]])):
            raise ValueError("实际玩家选项顺序不一致")
        labels, explanations = [], []
        for index, row in enumerate(legacy["choices"]):
            if (type(row) is not dict or type(row.get("choice_index")) is not int or row["choice_index"] != index
                    or row.get("role") != ("automatic" if automatic else "player_choice") or not _text(row.get("label"))
                    or type(row.get("outcomes")) is not list):
                raise ValueError("实际选项索引或分类角色不一致")
            if automatic:
                explanations.append("自动候选说明（只读，非实际增量）：" + row["label"])
            else:
                labels.append(row["label"])
            outcomes = head["choices"][index].get("outcomes", [])
            if type(outcomes) is not list or len(outcomes) != len(row["outcomes"]):
                raise ValueError("实际随机结果顺序不一致")
            for outcome_index, outcome in enumerate(row["outcomes"]):
                if (type(outcome) is not dict or type(outcome.get("outcome_index")) is not int
                        or outcome["outcome_index"] != outcome_index or outcome.get("role") != "outcome"
                        or not _text(outcome.get("label"))):
                    raise ValueError("随机结果被误当为选项或索引未知")
                explanations.append(f"选项{index}的结果候选{outcome_index}（只读，不可选择，非实际增量）：{outcome['label']}")
        context = details.get("context")
        if not automatic:
            explanations.extend(_direct_effect_explanations(event, head, context))
        # The observer's bound head has already verified the native queue phase.
        if (card_from_pool and type(context) is dict and context.get("status") == "known"
                and context.get("baseline") == SOURCE_BASELINE):
            explanations.insert(0, scheduling_note)
        result.update(status="known", title=legacy["title"], choices=labels,
                      explanations=explanations, uncovered=[])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        result["details"]["gap"] = "完整头、预览或中文分类对齐失败；不重分类、不删除预览字段"
    return result


def current_event_processing_summary(display, *, selected_index=None):
    """Describe only the returned call, never infer an outcome or forge history."""
    title = display["title"]
    action = "既有唯一继续调用已返回" if display["automatic"] is True else f"原选项索引 {selected_index} 的既有处理调用已返回"
    return f"本次中文处理摘要：{title}；{action}。实际结算见日志原文详情；不据候选判断实际结果或增量。"


def current_event_net_state(game):
    return (game.turn, game.hp, game.max_hp, game.mood, game.skill_pt, tuple(game.display_stats),
            tuple(game.bonds), frozenset(game.conditions))


def current_event_net_change(before, after):
    """Compare observed state across the single returned native call."""
    from .event_display import _condition

    turn, end = before[0], after[0]
    labels = ("体力", "体力上限", "心情", "技能点", "速度", "持久力", "力量", "意志力", "智力")
    previous, current = before[1:5] + before[5], after[1:5] + after[5]
    changed = [f"{label} {a - b:+d}" for label, b, a in zip(labels, previous, current) if b != a]
    changed.extend(f"支援位 {slot} 羁绊 {a - b:+d}"
                   for slot, (b, a) in enumerate(zip(before[6], after[6]), 1) if b != a)
    if turn != end:
        changed.append(f"回合 {turn} → {end}")
    for prefix, names in (("新增状态", after[7] - before[7]), ("失去状态", before[7] - after[7])):
        if names:
            changed.append(prefix + "：" + "、".join(_condition(name) for name in sorted(names)))
    return "本次调用实际净变化（含原生推进）：" + ("；".join(changed) or "上述状态字段无变化") + "。"
