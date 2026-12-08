"""Read-only saved history and CLI evolution settlement display.

Saved inputs are journal/v2 records and snapshot/v2 or v3 frames. Existing
codec decoding is inspection only. A matching saved runtime digest is NOT seal
authentication, event issuance, current executability or business verification.
Caller-provided ``verified`` flags have no meaning here. The CLI supplies detached
before/after fields and the native result. No current game or deck is accepted.
Lexicons are injected decoded containers; this module opens no file.

``display`` is plain text, ``display_html`` is escaped text, and details retain
detached raw JSON. Consumers must never insert details as HTML. Nothing returned
may replace history, logs, RNG state or original exports.
"""

from copy import deepcopy
from hashlib import sha256
from html import escape
from re import fullmatch
from types import SimpleNamespace

from practice_room.journal.codec import decode_value, json_text, require_wire_value
from .cli_story import project_cli_story
from .zh_cn import SOURCE_BASELINE, UNKNOWN, ZhCnLexicon


COVERED_FAMILIES = ("six_stories", "clinic", "evolution", "successful_purchase", "optional_g1_manual_choice",
                    "extra_training_manual_choice", "crane_automatic_continue", "tucker_outing_started")
COVERED_ENGINE_APPEND_SITES = (969, 2001, 2069)
EVOLUTION_LIST_REPLACEMENT_SITE = 927
# ea9fd7c source inventory: 81 append/extend sites, only the three above covered.
# Even a covered site needs the saved context and unique exact association.
UNCOVERED_ENGINE_APPEND_SITES = (
    604, 794, 820, 857, 1042, 1227, 1237, 1253, 1325, 1345, 1369, 1479,
    1552, 1584, 1614, 1633, 1668, 1750, 1752, 1754, 1766, 1768, 1770,
    1772, 1795, 1800, 1807, 1901, 1943, 2144, 2157, 2159, 2164, 2168,
    2172, 2191, 2198, 2204, 2205, 2220, 2241, 2259, 2266, 2295, 2302,
    2336, 2348, 2388, 2405, 2408, 2410, 2442, 2464, 2500, 2516, 2560,
    2582, 2620, 2651, 2670, 2784, 2833, 2859, 2874, 2906, 2937, 2986,
    3014, 3020, 3044, 3052, 3058, 3297, 3337, 3343, 3381, 3392, 3395,
)

# Separate from structured identity coverage above. These are fixed-source
# display grammars, NOT proof that a line was emitted by that source or that a
# recorded action succeeded. No runtime source reads, imports or rule evaluation.
LITERAL_SOURCE_BASELINE = "feb77a519b31b94a63b8d2bb30992dd07b46ccd2"
LITERAL_SOURCE_RAW_SHA256 = {
    "engine.py": "67859a5b84c66007f343987b08c0c27e1c58adf467e98b1136e1ce6d1291d69f",
    "data.py": "741769167656e72b2a9954ea87e8338fffa52d2f3d1127ca1d19feaf82da468e",
    "content/rulesets.json": "a87cd6cbd4c5cc444a79e31cb75213c7b32a086675140f987e8f2e1fcef4b51d",
    "practice_room/content/__init__.py": "702b2a6e11e7c2e2add370cad4938d3639e3569d61d1a7e9e8dbf86165e64f0f",
}
# Literal boundaries, not an episode/eligibility validator. Deliberately support
# only canonical ASCII turns 1..78 and the five exact default training labels.
# data.py:13 obtains ACTIONS from ContentBundle.make_legacy_data():80, namely
# ruleset labels + extra_actions. No caller name/owner/URL field is accepted.
_TRAINING_LITERAL_PREFIX = r"第(?P<turn>[1-9]|[1-6][0-9]|7[0-8])回合 · (?P<training>速度|持久力|力量|意志力|智力)"
LITERAL_LOG_COVERAGE = (
    # AST hashes: Python 3.13 ast.dump(append.args[0], annotate_fields=True,
    # include_attributes=False), UTF-8 SHA256. Checkout raw byte pins above.
    {"id": "finish_assumptions", "source_line": 1042, "ast_shape": "Constant(str)",
     "ast_sha256": "7764bebfd882494373523925754ac42585be6b0e1ac4bd5d225ee2dfc729004e",
     "exact": "练习房结算完成；比赛和粉丝为练习假设或估计，未知项保留。"},
    {"id": "tucker_unknown_bonus", "source_line": 1668, "ast_shape": "Constant(str)",
     "ast_sha256": "e17ab0b1bf4e0092946d3b202763effbe8afc7d5dbd226dd41a2ab6b65fa1684",
     "exact": "塔可普通事件：羁绊与加成未知；仅结算来源基础效果。"},
    {"id": "ending_not_granted", "source_line": 2266, "ast_shape": "Constant(str)",
     "ast_sha256": "91dc03625ff2d115d064740450c68f4f1f9c4c4a97c27f98ae288836187a64e0",
     "exact": "目标或URA资格未达成，安全结束练习，不发放无人岛结局。"},
    {"id": "ending_unknown", "source_line": 2670, "ast_shape": "Constant(str)",
     "ast_sha256": "8d31ca38498be83f3b2648df5529a0d7760caf64a271f47985cb792467a2297b",
     "exact": "无人岛结局信息不足，保留候选和未结算状态，不发放。"},
    {"id": "training_refused_assumption", "source_line": 2144,
     "ast_shape": "BinOp(Name(prefix), Add, Constant(str)); prefix engine.py:2133 JoinedStr(turn, ACTIONS[action])",
     "ast_sha256": "3bd50465bdf963054b98c591acc3fe19463362cef07ba108189944e38bfb8dd0",
     "pattern": _TRAINING_LITERAL_PREFIX + "：懒散拒训，训练无效，体力不变；练习假设，台服未知。"},
    {"id": "training_success_text", "source_line": 2164,
     "ast_shape": "BinOp(Name(prefix), Add, Constant(str)); prefix engine.py:2133 JoinedStr(turn, ACTIONS[action])",
     "ast_sha256": "07e2ec8d533b644141b179d1de76efb24a8990d0da952ce7fd1c091a6fe8d5c8",
     "pattern": _TRAINING_LITERAL_PREFIX + "：成功"},
    {"id": "training_failure_pending", "source_line": 2172,
     "ast_shape": "BinOp(Name(prefix), Add, IfExp(Name(worst), Constant(str), Constant(str)))",
     "ast_sha256": "5cf594b77cf533008fd1136881274535d1c873e77a3f28fcaa3e0a653e330c89",
     "pattern": _TRAINING_LITERAL_PREFIX + "：(这次是严重失败|训练失败)。请选择上或下，系统再按社区大约概率结算。"},
)


_REGULAR_TRAINING_LABELS = ("速度", "持久力", "力量", "意志力", "智力")
_REGULAR_TRAINING_LITERAL_IDS = frozenset((
    "training_success_text", "training_refused_assumption", "training_failure_pending",
))
# engine.py:2207–2220, with the action label from the pinned ruleset.
# These phrases require a saved ordinary-outing pair, never a bare log lookup.
_ORDINARY_OUTING_SUFFIXES = (
    "卡拉OK，体力+0、心情+2。大约35%，社区近似，不是官方公布值。",
    "河边散步，体力+10、心情+1。大约30%，社区近似，不是官方公布值。",
    "神社小吉，体力+10、心情+1。大约20%，社区近似，不是官方公布值。",
    "神社中吉，体力+20、心情+1。大约10%，社区近似，不是官方公布值。",
    "神社大吉，体力+30、心情+1。大约5%，社区近似，不是官方公布值。",
)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if type(a) is list:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _raw(value):
    try:
        require_wire_value(value)
        return deepcopy(value)
    except (TypeError, ValueError, RecursionError):
        return None


def _result(status, text, original, reason, **details):
    return {
        "status": status, "display": text, "display_html": escape(text, quote=True),
        "details": {"original": _raw(original), "reason": reason, **deepcopy(details)},
        "provenance": {"scope": "historical_read_only_display",
                       "authentication": "not_checked", "business_verified": False,
                       "current_executability": "not_claimed"},
    }


# Separate bare-line translations from the pinned literal coverage above.
# aad8383 engine.py:1362–1364 supplies the two labels; lines 1945–1947 emit
# these complete lines on ordinary settlement when no status-block suffix is added.
_EXTRA_TRAINING_LOG_TRANSLATIONS = {
    "事件 追加の自主トレ：クロノの心意気を買うよ！頑張れ！":
        "事件 追加自主训练：我赞赏创世这份干劲！加油！",
    "事件 追加の自主トレ：切り上げ時って判断は間違ってないよ":
        "事件 追加自主训练：你决定到此为止没有错",
}


# Whole-line keys from engine.py:2339 and 1946. Labels follow the reviewed
# 5273ba9 legacy_actor._OUTING_TEMPLATES for IDs 18–22 in native choice order.
_OUTING_LOG_PREFIX = "普通角色外出事件："
_OUTING_LOG_NOTE = (
    "；有未用事件时模拟必定入队（simulated_probability=1.0）是练习假设，"
    "实际发生概率未知；独立队列、顺序洗牌及与其他事件共存是练习假设，台服适用未知。"
)
_OUTING_LOG_SOURCE = "来源 https://altema.jp/umamusume/balancetyousei"
_OUTING_LOG_LABELS = (
    ("【号外】衝撃の事実発覚！", "【号外】惊人事实曝光！", (
        ("他にどこか寄りたい場所ある？", "还有别的地方想去吗？"),
        ("焦らなくていいよ", "不用着急"),
    )),
    ("【続報】レーストーク禁止チャレンジ！", "【后续报道】禁止谈论比赛挑战！", (
        ("……疲れちゃったかな？", "……是不是累了？"),
        ("『いろいろ動物レース』面白かったな", "《各种动物比赛》很有趣啊"),
    )),
    ("【特報】衝撃の事実発覚！", "【特报】惊人事实曝光！", (
        ("ウサギとカメの動くボールペン", "兔子和乌龟会动的圆珠笔"),
        ("オシャレな缶のお菓子", "精美铁盒装的点心"),
        ("お揃いではなく記念撮影をする", "不买同款，拍张纪念照"),
    )),
    ("おいでよ、東京レース場", "欢迎来到东京赛场", (
        ("クロノはレース場が大好きなんだな", "创世真的很喜欢赛场啊"),
        ("他のレース場も案内してあげたいな", "还想带你看看其他赛场"),
    )),
    ("てのひらに歴史を", "掌中的历史", (
        ("ああ、一生懸命調べてみるよ！", "好，我会努力调查！"),
        ("俺にとって君はレース史の先生だな", "对我来说，你就是比赛历史的老师"),
    )),
)
_OUTING_LOG_TRANSLATIONS = {
    **{
        f"{_OUTING_LOG_PREFIX}{original_title}{_OUTING_LOG_NOTE}{_OUTING_LOG_SOURCE}":
            (f"{_OUTING_LOG_PREFIX}{title}{_OUTING_LOG_NOTE}", 2339)
        for original_title, title, _ in _OUTING_LOG_LABELS
    },
    **{
        f"事件 {original_title}：{original_label}": (f"事件 {title}：{label}", 1946)
        for original_title, title, choices in _OUTING_LOG_LABELS
        for original_label, label in choices
    },
    # events.py:266 and engine.py:1946 emit this exact fifth-outing line.
    "事件 塔可外出第5次：体力+48、心情+1、力量+39、パスファインダー提示+3、次回合得意率+120、羁绊+5":
        ("事件 塔可外出第5次：体力+48、心情+1、力量+39、开拓者提示+3、次回合得意率+120、羁绊+5", 1946),
}


# Whole lines recorded by the RC09 native and A14/F06 execution receipts.
_EVOLUTION_LOG_TRANSLATIONS = {
    "进化 流星光底 → 永永無窮（社区练习假设；未扣技能点）。":
        "进化 流星一瞬 → 永永无穷（社区练习假设；未扣技能点）。",
    "进化 全身全霊 → 大地を揺るがす疾走（社区练习假设；未扣技能点）。":
        "进化 全心全力 → 撼动大地的疾驰（社区练习假设；未扣技能点）。",
}


def project_log_line(raw, *, include_actor_outings=True):
    """Project complete audited literals; bare strings never identify owners.

    ``partial`` with either literal display mode means the text alone is displayable.
    It does not grant a known identity, authenticate origin, recompute numbers,
    or turn recorded success/failure/candidates into verified business results.
    Saved-record callers retain their existing scope by disabling the recent-only
    outing and evolution translations.
    """
    if type(raw) is str:
        for row in LITERAL_LOG_COVERAGE:
            match = fullmatch(row["pattern"], raw) if "pattern" in row else None
            if raw == row.get("exact") or match is not None:
                projected = _result("partial", raw, raw, "audited_literal_text_only",
                                    literal_template_id=row["id"], source_line=row["source_line"],
                                    source_baseline=LITERAL_SOURCE_BASELINE,
                                    literal_parameters=match.groupdict() if match is not None else {})
                projected["display_mode"] = "literal_preserved"
                projected["provenance"].update(identity="not_inferred", source_authenticity="not_checked")
                return projected
        translated = _EXTRA_TRAINING_LOG_TRANSLATIONS.get(raw)
        source_baseline, source_line = "aad83833970b5998b357c06f1f600b595fe6d9f6", 1946
        if translated is None and include_actor_outings:
            translated, source_line = _OUTING_LOG_TRANSLATIONS.get(raw, (None, None))
            source_baseline = "925b8771cd384af633e6bc3ebe4f1bd45d22b0c6"
            if translated is None:
                translated = _EVOLUTION_LOG_TRANSLATIONS.get(raw)
                source_baseline, source_line = "6400ec70a88db17464e459340074987f6120a921", 930
        if translated is not None:
            projected = _result("partial", translated, raw, "audited_literal_text_only",
                                source_baseline=source_baseline, source_line=source_line)
            projected["display_mode"] = "literal_translation"
            projected["provenance"].update(identity="not_inferred", source_authenticity="not_checked")
            return projected
    return _result("unknown", "历史日志名称或上下文未核实", raw,
                   "bare_string_has_no_saved_identity")


def _lexicon(container):
    if type(container) is not dict:
        return None
    try:
        return ZhCnLexicon(container)
    except (TypeError, ValueError, KeyError, RecursionError):
        return None


def _skill_key(kind, key):
    shapes = {
        "skill_source_key": ("skill_prices_canonical_alias", ("source_key",)),
        "skill_numeric": ("bwiki_numeric_skill_id", ("skill_id",)),
        "skill_numeric_source_name": ("bwiki_numeric_skill_source_name",
                                      ("skill_id", "source_name")),
    }
    if type(kind) is not str or kind not in shapes or type(key) is not dict:
        return False
    namespace, fields = shapes[kind]
    if (set(key) != {"namespace", *fields} or type(key["namespace"]) is not str
            or key["namespace"] != namespace
            or any(type(key[f]) is not str or not key[f].strip() for f in fields)):
        return False
    return "skill_id" not in key or (key["skill_id"].isascii()
                                    and key["skill_id"].isdigit())


def project_history_skill(kind, key, original, *, lexicon):
    """Exact typed source/numeric lookup; source-name conflicts stay unknown.

    The numeric + source-name join mirrors the existing UI display policy.
    It never infers a numeric ID from a translated or canonical name.
    """
    unknown = _result("unknown", UNKNOWN, original, "skill_identity_unknown")
    if not _skill_key(kind, key) or type(original) is not str or not original.strip():
        return unknown
    lookup = _lexicon(lexicon)
    if lookup is None:
        return unknown

    def one(k, identity, text):
        rows = [r for r in lexicon["entries"] if r.get("kind") == k
                and _same(r.get("key"), identity)]
        if len(rows) != 1 or rows[0].get("identity_status") != "resolved":
            return None, None
        projected = lookup.lookup(k, identity, original=text)
        return rows[0], projected["display"] if projected["status"] == "known" else None

    if kind == "skill_source_key":
        if key["source_key"] != original:
            return unknown
        _, display = one(kind, key, original)
    else:
        if kind == "skill_numeric_source_name" and key["source_name"] != original:
            return unknown
        numeric_key = {"namespace": "bwiki_numeric_skill_id", "skill_id": key["skill_id"]}
        source_key = {"namespace": "bwiki_numeric_skill_source_name",
                      "skill_id": key["skill_id"], "source_name": original}
        numeric_rows = [r for r in lexicon["entries"] if r.get("kind") == "skill_numeric"
                        and _same(r.get("key"), numeric_key)]
        source_rows = [r for r in lexicon["entries"] if r.get("kind") == "skill_numeric_source_name"
                       and _same(r.get("key"), source_key)]
        _, primary = one("skill_numeric", numeric_key, original)
        if not source_rows:
            display = primary
        else:
            row, alias = one("skill_numeric_source_name", source_key, original)
            if (alias is None or type(row.get("traditional_anchor")) is not str
                    or not row["traditional_anchor"].strip()):
                return unknown
            if numeric_rows:
                numeric = numeric_rows[0]
                if (numeric.get("original") != row["traditional_anchor"]
                        or (numeric.get("identity_status") == "resolved"
                            and numeric.get("zh_cn") != alias)):
                    return unknown
            if primary is not None and primary != alias:
                return unknown
            display = primary if primary is not None else alias
    if type(display) is not str or not display.strip():
        return unknown
    return _result("known", display, original, "exact_display_key_only", key=key)


def _tail(before, after):
    if (type(before) is not list or type(after) is not list or len(after) < len(before)
            or not all(_same(a, b) for a, b in zip(before, after))):
        raise ValueError("saved_prefix_not_continuous")
    return after[len(before):]


def _saved(record, header):
    """Inspect existing saved bindings, never authenticate a seal or run rules."""
    require_wire_value(record)
    require_wire_value(header)
    if (type(record) is not dict or type(header) is not dict
            or header.get("schema") != "practice-journal/v2"
            or type(header.get("game_id")) is not str or not header["game_id"]):
        raise ValueError("missing_saved_header")
    config = header.get("runtime_config")
    if config is None:
        metadata = decode_value(header.get("metadata"))
        config = metadata.get("content") if type(metadata) is dict else None
    if (type(config) is not dict or type(config.get("identity")) is not dict
            or type(config.get("selected")) is not dict or type(config.get("goals")) is not list
            or type(config.get("active_card_instances")) is not list):
        raise ValueError("missing_full_saved_runtime")
    digest = sha256(json_text(config, canonical=True).encode("utf-8")).hexdigest()
    fields = []
    for side in ("before", "after"):
        frame = record.get(side)
        if (type(frame) is not dict or frame.get("schema") not in
                ("practice-snapshot/v2", "practice-snapshot/v3")
                or frame.get("game_id") != header["game_id"]
                or frame.get("runtime_config_sha256") != digest):
            raise ValueError("saved_frame_binding_mismatch")
        value = decode_value(frame.get("fields"))
        if type(value) is not dict or not _same(value.get("content_identity"), config["identity"]):
            raise ValueError("saved_content_identity_mismatch")
        fields.append(value)
    action = decode_value(record.get("action"))
    result = decode_value(record.get("result"))
    if type(action) is not dict or action.get("game_id") != header["game_id"]:
        raise ValueError("saved_action_binding_mismatch")
    return fields[0], fields[1], action, result, config


def _story(before, after, action, result, config, lexicon):
    if action.get("route") not in ("/api/event", "/api/auto-step"):
        return None
    queue = before.get("pending_events")
    if type(queue) is not list or not queue or type(queue[0]) is not dict:
        raise ValueError("missing_historical_event")
    item = queue[0]
    projected = project_cli_story(item, lexicon)
    if (projected["status"] != "known"
            or item.get("event_owner_id") != config["identity"].get("variant_id")
            or item.get("event_content_version") != config["identity"].get("content_version")):
        raise ValueError("historical_story_identity_unknown")
    if action["route"] == "/api/event":
        selection = action.get("selection")
        index = selection.get("choice") if type(selection) is dict else None
    else:
        decision = result.get("decision") if type(result) is dict else None
        executed = decision.get("executed") if type(decision) is dict else None
        index = executed.get("index") if type(executed) is dict else None
        if type(index) is not int or not 0 <= index < len(item["choices"]):
            raise ValueError("missing_saved_story_decision")
        if executed.get("label") != item["choices"][index]["label"]:
            raise ValueError("saved_story_label_mismatch")
    if type(index) is not int or not 0 <= index < len(item["choices"]):
        raise ValueError("invalid_saved_choice")
    identity_keys = ("event_id", "event_content_version", "event_owner_kind",
                     "event_owner_id", "event_instance_id", "random_event_id")
    if not all(k in item for k in identity_keys):
        raise ValueError("incomplete_saved_story_identity")
    added = _tail(before.get("event_outcomes"), after.get("event_outcomes"))
    matches = [r for r in added if type(r) is dict and r.get("kind") == "content_effect_v1"
               and r.get("status") == "settled" and all(k in r and _same(r[k], item[k]) for k in identity_keys)
               and r.get("event") == item["title"] and r.get("choice_id") == item["event_choice_ids"][index]
               and r.get("choice") == item["choices"][index]["label"]]
    if len(matches) != 1 or type(matches[0].get("applied_effect")) is not dict:
        raise ValueError("ambiguous_or_missing_story_settlement")
    row = matches[0]
    if not _same(row.get("requested_effect"), item["choices"][index].get("effect")):
        raise ValueError("saved_requested_effect_mismatch")
    return (f"事件 {item['title']}：{item['choices'][index]['label']}",
            f"剧情历史记录：{projected['title']}；{projected['choices'][index]}。记录标示已结算，实际增量见详情。",
            "six_stories", {"recorded_requested_effect": row["requested_effect"],
                            "recorded_applied_effect": row["applied_effect"],
                            "event_id": item["event_id"], "choice_id": row["choice_id"]})


# Fixed raw template from events.py CARD_CHAINS[0][2][2] and card_event.
_F01_CARD = "kitasan-black-passion"
_F01_INSTANCE = "deck-kitasan-black-passion"
_F01_EVENT = "kitasan-black-passion-legacy-events"
_F01_TITLE = "北部玄驹 · 2人で行くこの花道"
_F01_SOURCE = ("https://gamewith.jp/uma-musume/article/show/266299 | "
               "https://wiki.biligame.com/umamusume/北部玄驹/2人で行くこの花道")
_F01_SETTLEMENT_KIND = "legacy_card_settlement_v1"
_F01_CHOICES = [
    dict(label="成功：速度力量+5、弧線のプロフェッサー提示+1、羁绊+5",
         effect=dict(stats=[5, 0, 5, 0, 0], hint=["弧線のプロフェッサー", 1], card_bond=5)),
    dict(label="大成功：速度力量+10、弧線のプロフェッサー提示+3、羁绊+5",
         effect=dict(stats=[10, 0, 10, 0, 0], hint=["弧線のプロフェッサー", 3], card_bond=5)),
]


def _f01_native_history_matches(before, after, config, check_history):
    # The F01 selection gate already pins custom card-effect behavior, which
    # excludes legacy injections. Give the native reader only detached data.
    snapshot = deepcopy({key: config[key] for key in ("identity", "selected", "goals")})
    runtime = SimpleNamespace(identity=snapshot["identity"], values=snapshot["selected"],
                              legacy_injections=False, snapshot=lambda: deepcopy(snapshot))
    fields = ("turn", "content_identity", "pending_events", "event_outcomes",
              "seen_random_events", "_legacy_card_event_history", "card_event_stages")
    for frame in (before, after):
        view = SimpleNamespace(_config=lambda: runtime, **{key: frame.get(key) for key in fields})
        if check_history(view) is None:
            return False
    return True


def _f01_bond_binding_matches(frame):
    # The native slot validator has already matched the cards to the deck.
    # Check the rest of Practice._binding_valid against this saved frame.
    cards = frame["cards"]
    bonds = frame.get("bonds")
    binding = frame.get("_card_bond_binding")
    return (type(bonds) is list and len(bonds) == len(cards)
            and all(type(value) is int and 0 <= value <= 100 for value in bonds)
            and all(type(card.get("type")) is int and type(card.get("level")) is int
                    and all(type(card.get(key)) is str and card[key]
                            for key in ("card_id", "instance_id", "name", "title", "rarity"))
                    for card in cards)
            and len({card["instance_id"] for card in cards}) == len(cards)
            and type(binding) is dict and binding.get("valid") is True
            and _same(binding.get("cards"), cards) and _same(binding.get("bonds"), bonds))


def _automatic_f01(before, after, action, logs, config, lexicon):
    identity = dict(config["identity"])
    selection = identity.pop("selected_sha256", None)
    selected = dict(identity=identity, selected=config["selected"], goals=config["goals"])
    digest = sha256(json_text(selected, canonical=True).encode("utf-8")).hexdigest()
    binding = "legacy.card." + _F01_CARD
    occurrence = f"legacy-card.v1:{_F01_CARD}:{_F01_INSTANCE}:{_F01_EVENT}:chain:2"
    candidate = dict(selection_sha256=digest, card_id=_F01_CARD, instance_id=_F01_INSTANCE,
                     event_id=_F01_EVENT, binding_id=binding, template_index=0, kind="chain", ordinal=2)
    if (selection != digest or identity.get("schema") != "practice-content-identity/v1"
            or identity.get("selection") != "custom"
            or identity.get("card_effect_behavior") != "legacy-card-base-effects/v1"
            or not _same(action.get("selection"), {})):
        raise ValueError("f01_saved_selection_mismatch")
    pinned, = [row for row in config["selected"]["card_instances"] if row["instance_id"] == _F01_INSTANCE]
    active, = [row for row in config["active_card_instances"] if row["instance_id"] == _F01_INSTANCE]
    level = pinned["level"]
    if (type(level) is not int or not 1 <= level <= 50 or pinned["card_id"] != _F01_CARD
            or not _same(active, dict(card_id=_F01_CARD, instance_id=_F01_INSTANCE, level=level))
            or [eid for eid, bid in zip(pinned["event_ids"], pinned["event_bindings"], strict=True)
                if bid == binding] != [_F01_EVENT]):
        raise ValueError("f01_saved_card_binding_mismatch")

    turn = before["turn"]
    queue = before.get("_legacy_card_event_history")
    pending = queue.get("pending") if type(queue) is dict else None
    if type(pending) is not list or len(pending) != 1 or type(pending[0]) is not dict:
        raise ValueError("f01_saved_queue_binding_mismatch")
    receipt = pending[0]
    pre_action = receipt.get("pre_action")
    occurrence_prefix = occurrence[:-1]
    prior = [occurrence_prefix + stage for stage in ("0", "1")]
    expected_receipt = dict(candidate=candidate, turn=turn, pre_action=pre_action)
    seen = before["seen_random_events"]
    if (type(turn) is not int or not 1 <= turn <= 78 or not _same(after["turn"], turn)
            or type(pre_action) is not bool
            or not _same(queue, dict(version=1, pending=[expected_receipt], settled=prior))
            or not _same(after["_legacy_card_event_history"],
                         dict(version=1, pending=[], settled=prior + [occurrence]))
            or not _same(after["pending_events"], [])
            or type(seen) is not set
            or not _same(after["seen_random_events"], seen | {occurrence})):
        raise ValueError("f01_saved_queue_binding_mismatch")

    try:
        from practice_room import support_cards
        from practice_room.core.runtime import _freeze
        from practice_room.events import legacy_cards, legacy_dispatch
        from practice_room.journal.capture import _runtime_digest
    except ImportError as exc:
        raise ValueError("f01_native_history_unavailable") from exc

    # Native _queue emits both raw shapes. Only the bound, typed receipt
    # selects the pre-action template extension.
    fixed_candidate = legacy_cards.LegacyCardCandidate(**candidate)
    issued_head = legacy_dispatch._payload(
        legacy_cards._raw_template(fixed_candidate), fixed_candidate,
        pre_action_turn=receipt["turn"] if pre_action else None)
    if not _same(before.get("pending_events"), [issued_head]):
        raise ValueError("f01_saved_queue_binding_mismatch")

    instances = _freeze(config["selected"]["card_instances"])
    for frame in (before, after):
        # An ordinary same-turn resolution with an empty resulting queue
        # cannot be the branch that completes a turn or enters the final shop.
        if any(frame.get(flag) is not False for flag in ("turn_in_progress", "done", "final_shop")):
            raise ValueError("f01_saved_action_phase_mismatch")
        race = frame.get("practice_race_session")
        if race is not None and (type(race) is not dict or "current_race" not in race
                                 or race["current_race"] is not None):
            raise ValueError("f01_saved_race_binding_mismatch")
        try:
            _runtime_digest(config, frame)
            if frame.get("_explicit_deck_enabled") is not True:
                raise ValueError("F01 requires the explicit selected deck")
            support_cards.require_instances(instances, frame["cards"])
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ValueError("f01_saved_active_slots_mismatch") from exc
        if not _f01_bond_binding_matches(frame):
            raise ValueError("f01_saved_bond_binding_mismatch")

    outcome, settled = _tail(before["event_outcomes"], after["event_outcomes"])
    # The display slice still requires the third receipt's owner/source
    # explanation with unknown numeric semantics. Native history validates it
    # in full when present, along with both snapshots' earlier receipts.
    explanation = settled.get("effect_explanation") if type(settled) is dict else None
    if (type(outcome) is not dict or outcome.get("kind") == _F01_SETTLEMENT_KIND
            or type(explanation) is not dict or explanation.get("source") != _F01_SOURCE
            or explanation.get("status") != "unknown" or not _same(explanation.get("samples"), [])
            or settled.get("occurrence_key") != occurrence or not _same(settled.get("turn"), turn)):
        raise ValueError("f01_saved_settlement_mismatch")
    better_result = outcome.get("better_result")
    if type(better_result) is not bool:
        raise ValueError("f01_saved_automatic_result_mismatch")
    # F01 classify_event keeps CARD_CHAINS order and sets better_index=1.
    # Interpret only the saved branch for this same-turn, single-head slice.
    selected_candidate = _F01_CHOICES[1 if better_result else 0]
    label = selected_candidate["label"]
    recorded_rate = outcome.get("simulated_success_probability")
    if (type(recorded_rate) is not float or not 0 < recorded_rate < 1
            or not _same(outcome.get("simulated_probability"), recorded_rate if better_result else 1 - recorded_rate)
            or not _same(outcome.get("stat_index"), 0)
            or not _same(outcome.get("probability"), None)
            or not _same(outcome.get("common_effect"), {})
            or not _same(outcome.get("candidates"), _F01_CHOICES)
            or outcome.get("status") != "simulated_support_stat_assumption"
            or outcome.get("event") != _F01_TITLE or outcome.get("source") != _F01_SOURCE
            or outcome.get("choice") != "自动结果" or outcome.get("selected_by") != "automatic"
            or outcome.get("selected") != label):
        raise ValueError("f01_saved_automatic_result_mismatch")
    if not _f01_native_history_matches(before, after, config, legacy_dispatch._history):
        raise ValueError("f01_saved_settlement_mismatch")
    raw = (f"事件结果 {_F01_TITLE}：{label}。按卡片属性推广的练习假设，"
           f"较好结果约{recorded_rate * 100:g}%；真实概率未知。")
    prefix = f"事件结果 {_F01_TITLE}："
    if [line for line in logs if line.startswith(prefix)] != [raw]:
        raise ValueError("f01_saved_result_log_not_unique")
    lookup = _lexicon(lexicon)
    if lookup is None:
        raise ValueError("f01_saved_lexicon_missing")
    key = dict(card_id=_F01_CARD, kind="chain", ordinal=2)
    context = dict(verified=True, baseline=SOURCE_BASELINE, template_version=SOURCE_BASELINE,
                   owner_id=_F01_CARD)
    title = lookup.lookup("legacy_card_event", key, original=_F01_TITLE, context=context)
    branch = lookup.lookup("legacy_template_label", dict(key, raw_label=label),
                           original=label, context=context)
    if title["status"] != "known" or branch["status"] != "known":
        raise ValueError("f01_saved_lexicon_mismatch")
    text = f"自动事件历史记录：{title['display']}；练习记录结果：{branch['display']}。真实概率未知。"
    return raw, text, "kitasan_f01_automatic_result", dict(
        occurrence_key=occurrence, card_id=_F01_CARD, instance_id=_F01_INSTANCE,
        recorded_candidate_effect=selected_candidate["effect"], recorded_effect_explanation=explanation)


def _clinic(before, after, action, lexicon):
    selection = action.get("selection")
    target = selection.get("target") if type(selection) is dict else None
    lookup = _lexicon(lexicon)
    if type(target) is not str or target not in ("なまけ癖", "懒散", "懶散") or lookup is None:
        raise ValueError("clinic_target_unknown")
    label = lookup.lookup("condition_alias", {"source_key": target}, original=target)
    if label["status"] != "known":
        raise ValueError("clinic_target_unknown")
    old, new = before.get("clinic_practice"), after.get("clinic_practice")
    if type(old) is not dict or type(new) is not dict:
        raise ValueError("missing_clinic_history")
    added = _tail(old.get("history"), new.get("history"))
    if len(added) != 1 or type(added[0]) is not dict:
        raise ValueError("ambiguous_clinic_history")
    row = added[0]
    if (row.get("target") != target or type(row.get("success")) is not bool
            or type(row.get("hp_delta")) is not int or type(row.get("turn")) is not int
            or type(before.get("turn")) is not int or row["turn"] != before["turn"]):
        raise ValueError("clinic_record_fields_unknown")
    return (f"Clinic turn {row['turn']}: {target}, success={row['success']}; simulated assumption.",
            f"医疗历史记录：{label['display']}；记录结果{'成功' if row['success'] else '失败'}；本次记录体力变化 {row['hp_delta']:+}。练习假设。",
            "clinic", {"recorded_success": row["success"], "recorded_hp_delta": row["hp_delta"],
                       "original_target": target})


def _evolution(before, after, action, result, lexicon):
    old, new = before.get("evolution_history"), after.get("evolution_history")
    if (type(old) is not dict or type(new) is not dict or type(old.get("version")) is not int
            or type(new.get("version")) is not int or old["version"] != 2 or new["version"] != 2):
        raise ValueError("evolution_history_unknown")
    added = _tail(old.get("records"), new.get("records"))
    if len(added) != 1 or type(added[0]) is not dict or type(result) is not dict:
        raise ValueError("ambiguous_evolution_history")
    row = added[0]
    if (result.get("status") != "evolved" or row.get("kind") not in ("character", "scenario")
            or type(action.get("target_id")) is not str
            or not _same(action["target_id"], row.get("target_id"))
            or any(not _same(row.get(k), result.get(k)) for k in ("target_id", "original_id", "kind"))):
        raise ValueError("evolution_result_mismatch")
    # Match the saved replacement and the log's 'no points deducted' claim;
    # do not evaluate eligibility, quotas, effects or present-day rules.
    skills = before.get("skills")
    if (type(skills) is not list or any(type(s) is not str for s in skills)
            or skills.count(row.get("original_name")) != 1
            or type(before.get("skill_pt")) is not int
            or not _same(before["skill_pt"], after.get("skill_pt"))):
        raise ValueError("evolution_saved_delta_conflict")
    replaced = skills.copy()
    replaced[replaced.index(row["original_name"])] = row.get("target_name")
    if not _same(replaced, after.get("skills")):
        raise ValueError("evolution_saved_replacement_conflict")
    labels = []
    for prefix in ("original", "target"):
        ident, name = row.get(prefix + "_id"), row.get(prefix + "_name")
        label = project_history_skill("skill_numeric_source_name",
            {"namespace": "bwiki_numeric_skill_source_name", "skill_id": ident, "source_name": name},
            name, lexicon=lexicon)
        if label["status"] != "known":
            raise ValueError("evolution_display_identity_unknown")
        labels.append(label["display"])
    return (f"进化 {row['original_name']} → {row['target_name']}（社区练习假设；未扣技能点）。",
            f"进化历史记录：{labels[0]} → {labels[1]}（社区练习假设；记录未扣技能点）。",
            "evolution", {"recorded_identity": row, "recorded_point_delta": 0})


def project_cli_evolution_settlement(before, after, *, target_id, revision, result, lexicon):
    """Read the detached state around one completed native CLI call."""
    logs = after.get("log")
    try:
        logs = _tail(before.get("log"), logs)
        new_revision = result.get("revision") if type(result) is dict else None
        if (type(revision) is not str or not fullmatch(r"[0-9a-f]{64}", revision)
                or type(new_revision) is not str or not fullmatch(r"[0-9a-f]{64}", new_revision)
                or new_revision == revision):
            raise ValueError("evolution_revision_mismatch")
        raw, display, _, data = _evolution(before, after, {"target_id": target_id}, result, lexicon)
        identity = data["recorded_identity"]
        if identity["original_id"] == identity["target_id"] or _same(before["skills"], after["skills"]):
            raise ValueError("evolution_replacement_missing")
        if not _same(logs, [raw]):
            raise ValueError("evolution_log_mismatch")
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        status, display, reason = "unknown", "进化结算显示未知：无法核验本次实际记录。", str(exc)
    else:
        status, reason = "known", "native_evolution_fields_match"
    return {
        "status": status,
        "display": display,
        "details": {"reason": reason, "original": deepcopy({
            "target_id": target_id, "submitted_revision": revision, "result": result,
            "evolution_history": after.get("evolution_history"), "logs": logs,
        })},
    }


def _purchase(before, after, action, lexicon):
    selection = action.get("selection")
    name = selection.get("name") if type(selection) is dict else None
    label = project_history_skill("skill_source_key",
        {"namespace": "skill_prices_canonical_alias", "source_key": name}, name, lexicon=lexicon)
    if label["status"] != "known" or not _same(_tail(before.get("skills"), after.get("skills")), [name]):
        raise ValueError("purchase_identity_unknown")
    old, new = before.get("skill_pt"), after.get("skill_pt")
    if type(old) is not int or type(new) is not int or not 0 <= new <= old:
        raise ValueError("purchase_delta_unknown")
    cost = old - new
    return (f"学习{name}：消耗{cost}技能点（取整近似）。",
            f"购买历史记录：{label['display']}；记录技能点减少 {cost}（取整近似）。",
            "successful_purchase", {"recorded_point_delta": new - old, "original_source_key": name})


def _training_literal(before, action, logs, record):
    """Bind one audited training line to saved action fields for display only."""
    selection = action.get("selection")
    if (type(selection) is not dict or selection.get("race_id") is not None
            or "race_rank" in selection or "rank_source" in selection):
        raise ValueError("saved_training_selection_unknown")
    index = selection.get("action")
    turn = before.get("turn")
    if (type(index) is not int or not 0 <= index < len(_REGULAR_TRAINING_LABELS)
            or type(turn) is not int or not 1 <= turn <= 78):
        raise ValueError("saved_training_selection_unknown")

    shown = [project_log_line(line, include_actor_outings=False) for line in logs]
    training = [row for row in shown
                if row["details"].get("literal_template_id") in _REGULAR_TRAINING_LITERAL_IDS]
    if len(training) != 1:
        raise ValueError("saved_training_literal_not_unique")
    expected = {"turn": str(turn), "training": _REGULAR_TRAINING_LABELS[index]}
    if training[0]["details"]["literal_parameters"] != expected:
        raise ValueError("saved_training_literal_binding_mismatch")

    projected = _result("partial", training[0]["display"], record,
                        "saved_training_literal_only", logs=shown)
    projected["display_mode"] = "literal_preserved"
    projected["provenance"].update(game_id=action["game_id"], route=action["route"],
                                   runtime_binding="saved_digest_matches",
                                   identity="not_inferred", source_authenticity="not_checked")
    return projected


_REST_NIGHT = "夜ふかし気味"
_REST_LUCKY = frozenset(("幸运体质", "幸運体質", "幸運體質"))
_REST_FLAGS = ("condition_granted", "condition_blocked", "condition_already_present")
_REST_BLOCKED_LOG = f"幸运体质抵消了候选状态{_REST_NIGHT}，幸运体质消失。"


def _rest_outcome(before, after):
    added = _tail(before.get("event_outcomes"), after.get("event_outcomes"))
    if not added or type(added[0]) is not dict:
        raise ValueError("missing_saved_rest_outcome")
    row = added[0]
    identity = {"event": "休息", "kind": "condition_resolution",
                "condition_candidate": _REST_NIGHT, "condition_drawn": True}
    if (row.keys() != identity.keys() | set(_REST_FLAGS)
            or not all(_same(row[key], value) for key, value in identity.items())
            or any(type(row[key]) is not bool for key in _REST_FLAGS)):
        raise ValueError("saved_rest_outcome_fields_unknown")

    # The ordinary rest outcome is written before any follow-on turn effects.
    competing_conditions = _REST_LUCKY | {_REST_NIGHT}
    for later in added[1:]:
        if type(later) is not dict:
            raise ValueError("saved_rest_outcome_tail_unknown")
        if (later.get("event") == "休息"
                or later.get("condition_candidate") in competing_conditions):
            raise ValueError("competing_saved_rest_outcome")
        effect = later.get("applied_effect", {})
        if type(effect) is not dict:
            raise ValueError("saved_rest_outcome_tail_unknown")
        if effect.get("condition") in competing_conditions:
            raise ValueError("competing_saved_rest_outcome")
        if effect.get("clear_known_bad", False) is not False:
            raise ValueError("later_saved_condition_clear")

    old, new = before.get("conditions"), after.get("conditions")
    if (type(old) is not set or type(new) is not set
            or any(type(name) is not str for name in old | new)):
        raise ValueError("saved_rest_conditions_unknown")
    granted, blocked, already = (row[key] for key in _REST_FLAGS)
    had_night = _REST_NIGHT in old
    had_luck = bool(old & _REST_LUCKY)
    if (granted, blocked, already) != (not had_night and not had_luck,
                                       not had_night and had_luck, had_night):
        raise ValueError("saved_rest_flags_conflict")
    if granted:
        old = old | {_REST_NIGHT}
    elif blocked:
        old = old - _REST_LUCKY
    if new != old:
        raise ValueError("saved_rest_conditions_conflict")
    return row


def _rest_phase(before, after, config):
    # Reuse the calendar predicate behind the engine's non-persisted camp property.
    from practice_room.core import is_summer_camp

    turn = before["turn"]
    goals = config["goals"]
    if (not goals or any(type(goal) is not dict or type(goal.get("turn")) is not int
                         or not 1 <= goal["turn"] <= 72 for goal in goals)):
        raise ValueError("saved_rest_schedule_unknown")
    if is_summer_camp(turn) or any(goal["turn"] == turn for goal in goals):
        raise ValueError("saved_rest_turn_not_ordinary")

    pending = before.get("pending_events")
    race = before.get("practice_race_session")
    if (any(before.get(flag) is not False for flag in ("turn_in_progress", "done", "final_shop", "planning"))
            or type(pending) is not list or pending
            or (race is not None and (type(race) is not dict or "current_race" not in race
                                      or race["current_race"] is not None))):
        raise ValueError("saved_rest_before_phase_unknown")

    # Same-turn returns wait on post-action events. An advance may start
    # planning and queue pre-action events for the new turn.
    pending = after.get("pending_events")
    next_turn = after["turn"]
    same_turn = next_turn == turn
    planning = after.get("planning")
    if (after.get("done") is not False or after.get("final_shop") is not False
            or type(planning) is not bool or (same_turn and planning)
            or after.get("turn_in_progress") is not same_turn or type(pending) is not list
            or (same_turn and not pending)):
        raise ValueError("saved_rest_after_phase_unknown")
    phase = "post_action" if same_turn else "pre_action"
    for event in pending:
        if type(event) is not dict or type(event.get("title")) is not str or not event["title"].strip():
            raise ValueError("saved_rest_after_phase_unknown")
        # Older queue items need only the frame phase. Explicit persisted markers
        # must agree with it and with the turn of the queued event.
        if (("pre_action_turn" in event and (same_turn or not _same(event["pre_action_turn"], next_turn)))
                or (event.get("kind") == "content_effect_v1"
                    and (event.get("event_phase") != phase or not _same(event.get("occurrence_turn"), next_turn)))):
            raise ValueError("saved_rest_after_phase_unknown")


def _rest_condition(before, after, action, logs, record, config, lexicon):
    """Associate one saved rest outcome and its ordered log, for display only."""
    selection = action["selection"]
    turn, next_turn = before.get("turn"), after.get("turn")
    if (selection.keys() - {"action", "race_id"} or selection.get("race_id") is not None
            or type(turn) is not int or not 1 <= turn <= 72
            or type(next_turn) is not int or next_turn not in (turn, turn + 1)
            or record["before"]["schema"] != record["after"]["schema"]):
        raise ValueError("saved_rest_action_binding_unknown")
    if "result" not in record or record["result"] is not None:
        raise ValueError("saved_rest_manual_result_unknown")
    _rest_phase(before, after, config)
    outcome = _rest_outcome(before, after)
    granted, blocked, _ = (outcome[key] for key in _REST_FLAGS)

    # Exact engine.py:2191 text is an association key, including its source
    # wording. The summary is limited to the saved condition outcome.
    prefix = f"第{turn}回合 · 休息："
    expected = (prefix + "恢复30体力" + ("，并变得有点熬夜" if granted else "")
                + "。大约2.5%，社区近似，不是官方公布值。")
    leading = [_REST_BLOCKED_LOG, expected] if blocked else [expected]
    if (logs[:len(leading)] != leading or logs.count(_REST_BLOCKED_LOG) != int(blocked)
            or sum(line.startswith(prefix) for line in logs) != 1):
        raise ValueError("saved_rest_log_association_unknown")

    lookup = _lexicon(lexicon)
    label = lookup.lookup("condition_alias", {"source_key": _REST_NIGHT},
                          original=_REST_NIGHT) if lookup is not None else None
    if label is None or label["status"] != "known":
        raise ValueError("saved_rest_display_identity_unknown")
    name = label["display"]
    if granted:
        text = f"普通休息历史记录：记录为新增「{name}」。"
    elif blocked:
        text = f"普通休息历史记录：「{name}」被记录为由幸运体质抵消。"
    else:
        text = f"普通休息历史记录：「{name}」原已持有，本次未新增。"

    index = len(leading) - 1
    shown = [_result("unknown", "历史日志名称或上下文未核实", line,
                     "outside_saved_rest_condition_slice") for line in logs]
    shown[index] = _result("known", text, logs[index], "unique_saved_template_match",
                           condition_outcome=outcome)
    projected = _result("known" if len(logs) == 1 else "partial", text, record,
                        "saved_fields_match_not_business_verification",
                        family="ordinary_rest_condition", condition_outcome=outcome,
                        logs=shown, uncovered_log_indices=[i for i in range(len(logs)) if i != index])
    projected["provenance"].update(game_id=action["game_id"], runtime_binding="saved_digest_matches",
                                   matched_log_offset=index, route=action["route"])
    return projected


def _validate_outing_rng(wire):
    """Check the saved v3 Random tuple layout without constructing a generator."""
    def tuple_items(encoded, length):
        if (type(encoded) is not dict or encoded.keys() != {"$type", "items"}
                or type(encoded["$type"]) is not str or encoded["$type"] != "tuple"
                or type(encoded["items"]) is not list or len(encoded["items"]) != length):
            raise ValueError("saved_outing_rng_shape_unknown")
        return encoded["items"]

    version, encoded_state, gaussian = tuple_items(wire, 3)
    words = tuple_items(encoded_state, 625)
    if (type(version) is not int or version != 3
            or gaussian is not None and type(gaussian) is not float
            or any(type(word) is not int for word in words)):
        raise ValueError("saved_outing_rng_shape_unknown")
    # The exact tag shape and scalar leaves bound decoder work to this tuple.
    _, state, _ = decode_value(wire)
    if not 0 <= state[-1] <= 624 or any(not 0 <= word <= 0xffffffff for word in state[:-1]):
        raise ValueError("saved_outing_rng_shape_unknown")


def _outing_literal(before, after, action, logs, record, config):
    """Associate the leading ordinary-outing log without validating its effects."""
    selection = action["selection"]
    turn, next_turn = before.get("turn"), after.get("turn")
    first, last = record["before"], record["after"]
    if (action.keys() != {"route", "game_id", "selection"}
            or type(action["game_id"]) is not str or not 1 <= len(action["game_id"]) <= 256
            or selection.keys() - {"action", "race_id"} or selection.get("race_id") is not None
            or type(turn) is not int or not 1 <= turn <= 72
            or type(next_turn) is not int or next_turn not in (turn, turn + 1)
            or "result" not in record or record["result"] is not None
            or "error" not in record or record["error"] is not None
            or first["schema"] != last["schema"]):
        raise ValueError("saved_outing_action_binding_unknown")

    frame_keys = {"schema", "game_id", "fields", "rng_state", "integrity", "runtime_config_sha256"}
    if first["schema"] == "practice-snapshot/v3":
        frame_keys.add("completeness")
        diagnostic = first.get("completeness")
        if type(diagnostic) is not dict or not diagnostic or not _same(diagnostic, last.get("completeness")):
            raise ValueError("saved_outing_snapshot_shape_unknown")
    if any(frame.keys() != frame_keys or type(frame["integrity"]) is not str
           or fullmatch(r"[0-9a-f]{64}", frame["integrity"]) is None for frame in (first, last)):
        raise ValueError("saved_outing_snapshot_shape_unknown")
    for frame in (first, last):
        _validate_outing_rng(frame["rng_state"])

    _rest_phase(before, after, config)
    stage = before.get("outing_stage")
    # The dispatch route and these saved markers distinguish the Tucker branch.
    if (any(frame.get("_outing_requested") is not False or frame.get("failed") is not False
            or not _same(frame.get("_pre_action_event_turn"), frame["turn"]) for frame in (before, after))
            or type(before.get("_last_ordinary_outing")) is not bool
            or after.get("_last_ordinary_outing") is not True
            or type(stage) is not int or not 0 <= stage <= 5 or not _same(stage, after.get("outing_stage"))):
        raise ValueError("saved_outing_markers_unknown")

    prefix = f"第{turn}回合 · 外出："
    if (not logs or not logs[0].startswith(prefix) or logs[0][len(prefix):] not in _ORDINARY_OUTING_SUFFIXES
            or any("回合 · 外出：" in line for line in logs[1:])):
        raise ValueError("saved_outing_log_association_unknown")

    raw = logs[0]
    text = f"普通外出记录原句：{raw}实际体力和心情变化未核实。"
    shown = [_result("partial", text, raw, "saved_ordinary_outing_literal_only")]
    shown += [_result("unknown", "历史日志名称或上下文未核实", line,
                      "outside_saved_ordinary_outing_literal_slice") for line in logs[1:]]
    projected = _result("partial", text, record, "saved_ordinary_outing_literal_only",
                        logs=shown, uncovered_log_indices=list(range(1, len(logs))))
    projected["display_mode"] = shown[0]["display_mode"] = "literal_preserved"
    projected["provenance"].update(game_id=action["game_id"], route=action["route"],
                                   runtime_binding="saved_digest_matches", matched_log_offset=0,
                                   identity="not_inferred", source_authenticity="not_checked")
    return projected


def _optional_g1_choice(before, after, action, result, config, record):
    from practice_room.races import optional_g1
    from practice_room.unified_config import CHRISTMAS_FIXED_GATES_V3, IDENTITY, OPTIONAL_G1_TOP3_V4
    from .cli_events import _is_optional_g1_preview

    behavior = config.get("episode_behavior")
    top3 = behavior == OPTIONAL_G1_TOP3_V4
    if (behavior not in (CHRISTMAS_FIXED_GATES_V3, OPTIONAL_G1_TOP3_V4)
            or not _same(config["identity"], dict(IDENTITY))
            or result is not None or record["error"] is not None):
        raise ValueError("saved_optional_g1_contract_unknown")
    selection = action["selection"]
    if type(selection) is not dict or selection.keys() != {"choice"}:
        raise ValueError("saved_optional_g1_selection_unknown")
    index = selection["choice"]
    if type(index) is not int or index not in (0, 1):
        raise ValueError("saved_optional_g1_selection_unknown")

    head = before["pending_events"][0]
    turn, race_id = head["race_turn"], head["race_id"]
    # The native queued item is unclassified. A fully classified copy is also
    # allowed if its three classifier fields already agree with the template.
    classification = {"_classified": True, "classification": "player_choice", "automatic": False}
    markers = classification.keys() & head.keys()
    preview = {**classification, **head}
    if ((markers and markers != classification.keys())
            or not (optional_g1.is_top3_preview(preview) if top3 else _is_optional_g1_preview(preview))):
        raise ValueError("saved_optional_g1_head_unknown")
    rank = head["race_rank"] if top3 else 1
    after_turn = after["turn"]
    if (not _same(before["turn"], turn) or before["turn_in_progress"] is not True
            or type(after_turn) is not int or after_turn not in (turn, turn + 1)):
        raise ValueError("saved_optional_g1_phase_unknown")
    pending = after["pending_events"]
    if type(pending) is not list or any(
            type(row) is dict and row.get("kind") == head["kind"]
            and _same(row.get("race_turn"), turn) and row.get("race_id") == race_id
            for row in pending):
        raise ValueError("saved_optional_g1_not_consumed")

    previous, following = before["race_results"], after["race_results"]
    if type(previous) is not list or type(following) is not list or len(previous) != len(following):
        raise ValueError("saved_optional_g1_race_unknown")
    matches = [i for i, row in enumerate(previous) if type(row) is dict
               and _same(row.get("turn"), turn) and row.get("race_id") == race_id]
    if len(matches) != 1:
        raise ValueError("saved_optional_g1_race_unknown")
    i = matches[0]
    prior, settled = previous[i], following[i]
    pending_race = {"choice_status": "pending", "hint_status": "unknown", "key": None,
                    "stage": None, "rank": rank, "participated": True,
                    "reward_status": "approximate" if rank == 1 else "unknown"}
    if (not _same({key: prior[key] for key in pending_race}, pending_race)
            or type(prior["fans_estimate_after"]) is not int
            or type(prior["fans_complete_after"]) is not bool):
        raise ValueError("saved_optional_g1_award_unknown")
    if rank == 1:
        if (type(prior["reward"]["skill_points"]) is not int or prior["reward"]["skill_points"] <= 0
                or prior["fans"]["status"] != "sample_estimate"
                or type(prior["fans"]["sample_estimate"]) is not int or prior["fans"]["sample_estimate"] <= 0
                or prior["fans_estimate_after"] < prior["fans"]["sample_estimate"]):
            raise ValueError("saved_optional_g1_award_unknown")
    elif (prior["reward"]["status"] != "unknown" or prior["fans"]["status"] != "unknown"
            or prior["fans"]["sample_estimate"] is not None or prior["fans_complete_after"] is not False
            or prior["fans_estimate_after"] < 0):
        raise ValueError("saved_optional_g1_non_first_unknown")

    choice = head["choices"][index]
    hp = settled["choice_hp"]
    candidates = [choice["effect"]] if index == 0 else [row["effect"] for row in choice["outcomes"]]
    if not any(_same({"hp": hp}, effect) for effect in candidates):
        raise ValueError("saved_optional_g1_effect_unknown")
    change = dict(choice_status="settled", choice_index=index, choice_label=choice["label"],
                  choice_selected_by="manual", choice_hp=hp, hint_status="unknown")
    if (not _same(settled, {**prior, **change})
            or not _same(previous[:i], following[:i]) or not _same(previous[i + 1:], following[i + 1:])):
        raise ValueError("saved_optional_g1_settlement_unknown")

    added = _tail(before["event_outcomes"], after["event_outcomes"])
    outcomes = [row for row in added if type(row) is dict and row.get("kind") == head["kind"]]
    expected = dict(event=head["title"], race_turn=turn, race_id=race_id, choice=choice["label"],
                    choice_index=index, selected_by="manual", status="practice_assumption",
                    probability=None, applied_effect={"hp": hp}, hint_status="unknown", source=head["source"])
    if top3:
        expected.update(race_rank=rank, choice_rule=optional_g1.RULE_ID)
    if len(outcomes) != 1 or not _same({key: outcomes[0][key] for key in expected}, expected):
        raise ValueError("saved_optional_g1_outcome_unknown")

    hp_before, hp_after = before["hp"], after["hp"]
    if any(type(value) is not int or not 0 <= value <= 120 for value in (hp_before, hp_after)):
        raise ValueError("saved_optional_g1_hp_unknown")
    delta = hp_after - hp_before
    label = ("稳妥选择", "挑战选择")[index]
    # The saved delta is for the entire step; a later action-start effect need
    # not be attributed to the race choice.
    text = (f"目标外 G1 赛后：{label}（第 {index + 1} 项）。记录的候选体力效果 {hp:+d}；"
            f"本步保存快照体力 {hp_before} → {hp_after}（变化 {delta:+d}）。")
    text += ("比赛奖励与粉丝已在参赛步入账，赛后选择不重复发放。" if rank == 1
             else "非首名的比赛奖励与粉丝仍未知，赛后选择未发放。")
    data = dict(race_turn=turn, race_id=race_id, choice_index=index, recorded_candidate_effect={"hp": hp},
                recorded_hp_before=hp_before, recorded_hp_after=hp_after, recorded_hp_delta=delta,
                hint_status="unknown", real_probability=None)
    if top3:
        hps = optional_g1.challenge_hp(rank)
        band = "前三" if rank <= optional_g1.TOP3_MAX_RANK else "第 4 名及以后"
        losses = "、".join(str(-value) for value in hps)
        text += (f"练习结算第 {rank} 名（{band}），挑战体力减少候选 {losses}。"
                 "分档和候选值按用户指定。组内等概率仅为本地练习假设，真实概率未知。技能提示未知。")
        data.update(race_rank=rank, choice_rule=optional_g1.RULE_ID, challenge_hp_candidates=list(hps))
    else:
        text += "真实概率与技能提示未知。"
    return f"事件 {head['title']}：{choice['label']}", text, "optional_g1_manual_choice", data


def _extra_training_choice(before, after, action, result, config, record, logs):
    """Associate a saved ordinary-training follow-up without replaying its effects."""
    from practice_room.unified_config import CHRISTMAS_FIXED_GATES_V3, IDENTITY, OPTIONAL_G1_TOP3_V4
    from .cli_events import _is_extra_training_preview

    if (config.get("episode_behavior") not in (CHRISTMAS_FIXED_GATES_V3, OPTIONAL_G1_TOP3_V4)
            or not _same(config["identity"], dict(IDENTITY))
            or result is not None or record["error"] is not None):
        raise ValueError("saved_extra_training_contract_unknown")
    selection = action["selection"]
    if type(selection) is not dict or selection.keys() != {"choice"}:
        raise ValueError("saved_extra_training_selection_unknown")
    index = selection["choice"]
    if type(index) is not int or index not in (0, 1):
        raise ValueError("saved_extra_training_selection_unknown")

    pending = before["pending_events"]
    head = pending[0]
    classification = {"_classified": True, "classification": "player_choice", "automatic": False}
    markers = classification.keys() & head.keys()
    if ((markers and markers != classification.keys())
            or not _is_extra_training_preview({**classification, **head})):
        raise ValueError("saved_extra_training_head_unknown")
    turn, training_action = head["occurrence_turn"], head["training_action"]
    training = _REGULAR_TRAINING_LABELS[training_action]
    if (not _same(before["turn"], turn) or before["turn_in_progress"] is not True
            or before["planning"] is not False or before["_last_ordinary_outing"] is not False
            or any(frame["done"] is not False or frame["final_shop"] is not False for frame in (before, after))
            or before["log"].count(f"第{turn}回合 · {training}：成功") != 1):
        raise ValueError("saved_extra_training_before_unknown")

    next_turn, following = after["turn"], after["pending_events"]
    if type(next_turn) is not int or next_turn not in (turn, turn + 1) or type(following) is not list:
        raise ValueError("saved_extra_training_after_unknown")
    same_turn = next_turn == turn
    tail = pending[1:]
    event_id = head["random_event_id"]
    if (after["turn_in_progress"] is not same_turn or bool(tail) is not same_turn
            or (same_turn and (after["planning"] is not False or not _same(tail, following)))
            or any(type(item) is not dict or item.get("random_event_id") == event_id
                   for queue in (tail, following) for item in queue)):
        raise ValueError("saved_extra_training_queue_unknown")

    attempt, settled = f"{event_id}:attempt:{turn}", f"{event_id}:settled:{turn}"
    seen_before, seen_after = before["seen_random_events"], after["seen_random_events"]
    unknown = {event_id, event_id + ":legacy_ambiguous_blocked"}
    if (type(seen_before) is not set or type(seen_after) is not set
            or seen_before & unknown or seen_after & unknown
            or attempt not in seen_before or settled in seen_before
            or not (seen_before | {settled}) <= seen_after
            or (same_turn and seen_after != seen_before | {settled})):
        raise ValueError("saved_extra_training_settlement_unknown")

    choice = head["choices"][index]
    raw = f"事件 {head['title']}：{choice['label']}"
    if any(line != raw and line in _EXTRA_TRAINING_LOG_TRANSLATIONS for line in logs):
        raise ValueError("saved_extra_training_log_conflict")
    translated = _EXTRA_TRAINING_LOG_TRANSLATIONS[raw]

    hp_before, hp_after = before["hp"], after["hp"]
    if (any(type(value) is not int or not 0 <= value <= 120 for value in (hp_before, hp_after))
            or any(type(frame["stats"]) is not list or len(frame["stats"]) != 5
                   or any(type(value) is not int or value < 1 for value in frame["stats"])
                   for frame in (before, after))):
        raise ValueError("saved_extra_training_state_unknown")
    stat_before, stat_after = before["stats"][training_action], after["stats"][training_action]
    effect = choice["effect"]
    candidate = f"体力 {effect['hp']:+d}"
    if index == 0:
        candidate += f"、{training} +{effect['stats'][training_action]}"
    hp_delta, stat_delta = hp_after - hp_before, stat_after - stat_before
    text = (f"第 {turn} 回合{training}训练后。{translated}（第 {index + 1} 项）。候选效果 {candidate}。"
            f"本步保存快照体力 {hp_before} → {hp_after}（变化 {hp_delta:+d}），"
            f"{training}内部数值 {stat_before} → {stat_after}（变化 {stat_delta:+d}）。")
    if not same_turn:
        text += f"本步推进至第 {next_turn} 回合，快照变化为整步合计，不能单独归给此选项。"
    text += "事件真实触发概率未知，台服适用性待核实。"
    return raw, text, "extra_training_manual_choice", dict(
        occurrence_turn=turn, training_action=training_action, choice_index=index,
        recorded_candidate_effect=effect, recorded_hp_before=hp_before, recorded_hp_after=hp_after,
        recorded_hp_delta=hp_delta, recorded_training_stat_before=stat_before,
        recorded_training_stat_after=stat_after, recorded_training_stat_delta=stat_delta,
        recorded_change_scope="saved_step_before_after", real_probability=None,
    )


def _crane_automatic(before, after, action, result, config, record, logs):
    """Bind one saved crane continuation to its raw post-outing queue head."""
    from practice_room.core import is_summer_camp
    from practice_room.unified_config import CHRISTMAS_FIXED_GATES_V3, IDENTITY, OPTIONAL_G1_TOP3_V4
    from skill_prices import canonical_skill_name
    from .cli_events import _is_crane_preview

    if (config.get("episode_behavior") not in (CHRISTMAS_FIXED_GATES_V3, OPTIONAL_G1_TOP3_V4)
            or not _same(config["identity"], dict(IDENTITY)) or not _same(action.get("selection"), {})
            or result is not None or record["error"] is not None):
        raise ValueError("saved_crane_contract_unknown")

    pending = before["pending_events"]
    if len(pending) != 1:
        raise ValueError("saved_crane_queue_unknown")
    head = pending[0]
    classification = {"_classified": True, "classification": "automatic", "automatic": True}
    raw_keys = {"title", "choices", "source", "note"}
    if (head.keys() not in (raw_keys, raw_keys | classification.keys())
            or any(key in head and not _same(head[key], value) for key, value in classification.items())):
        raise ValueError("saved_crane_head_unknown")
    choices = head["choices"]
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        raise ValueError("saved_crane_head_unknown")
    choice = choices[0]
    if (choice.keys() != {"label", "effect"}
            or choice["label"] != "抓到3个普通娃娃：体力+10、心情+1、直线回复提示+1"):
        raise ValueError("saved_crane_head_unknown")
    effect = choice["effect"]
    preview = {
        **head, **classification, "choices": [], "automatic_effect": effect,
        "automatic_effect_note": (
            "自动结算前的选定候选效果字段，不可由玩家选择；并非实际变化，"
            "体力、属性、羁绊等可能受上限或当前状态影响。来源选定与未验证信息见事件说明。"),
    }
    if not _is_crane_preview(preview):
        raise ValueError("saved_crane_head_unknown")

    turn, next_turn = before["turn"], after["turn"]
    goals = config["goals"]
    if (type(turn) is not int or not 25 <= turn <= 72 or is_summer_camp(turn)
            or not goals or any(type(goal) is not dict or type(goal.get("turn")) is not int
                                or not 1 <= goal["turn"] <= 72 or goal["turn"] == turn for goal in goals)
            or before["turn_in_progress"] is not True or before["planning"] is not False
            or before["_last_ordinary_outing"] is not True or before["_outing_requested"] is not False
            or any(frame["done"] is not False or frame["failed"] is not False
                   or frame["final_shop"] is not False or frame["crane_game_queued"] is not True
                   for frame in (before, after))):
        raise ValueError("saved_crane_outing_phase_unknown")
    queued = ("普通外出追加抓娃娃事件：约25%社区近似；固定抓到3个、每局一次和事件共存"
              "为练习假设，无人岛台服未验证。")
    prior_logs = before["log"]
    outing = f"第{turn}回合 · 外出："
    ordinary = [i for i, line in enumerate(prior_logs) if type(line) is str and line.startswith(outing)]
    raw = f"事件 {head['title']}：{choice['label']}"
    resolved_prefix = "事件 抓娃娃："
    if (len(ordinary) != 1 or prior_logs[ordinary[0]][len(outing):] not in _ORDINARY_OUTING_SUFFIXES
            or prior_logs.count(queued) != 1 or ordinary[0] >= prior_logs.index(queued)
            or any(type(line) is str and line.startswith(resolved_prefix) for line in prior_logs)
            or any(line == queued or (line.startswith(resolved_prefix) and line != raw) for line in logs)):
        raise ValueError("saved_crane_first_queue_unknown")

    following = after["pending_events"]
    if (not _same(next_turn, turn + 1) or after["turn_in_progress"] is not False
            or type(after["planning"]) is not bool or type(following) is not list):
        raise ValueError("saved_crane_queue_unknown")
    for item in following:
        if (type(item) is not dict or item.get("title") == "抓娃娃"
                or ("pre_action_turn" in item and not _same(item["pre_action_turn"], next_turn))
                or (item.get("kind") == "content_effect_v1" and
                    (item.get("event_phase") != "pre_action" or not _same(item.get("occurrence_turn"), next_turn)))):
            raise ValueError("saved_crane_queue_unknown")

    def snapshot_values(frame):
        hp, maximum, mood, hints = frame["hp"], frame["max_hp"], frame["mood"], frame["hints"]
        if (type(hp) is not int or type(maximum) is not int or not 0 <= hp <= maximum <= 120
                or maximum < 1 or type(mood) is not int or not 1 <= mood <= 5
                or type(hints) is not dict or any(type(key) is not str for key in hints)):
            raise ValueError("saved_crane_state_unknown")
        levels = [level for key, level in hints.items() if canonical_skill_name(key) == effect["hint"][0]]
        if len(levels) > 1 or (levels and (type(levels[0]) is not int or not 1 <= levels[0] <= 5)):
            raise ValueError("saved_crane_hint_unknown")
        return hp, mood, levels[0] if levels else 0

    old_hp, old_mood, old_hint = snapshot_values(before)
    new_hp, new_mood, new_hint = snapshot_values(after)
    if new_hint == 0:
        raise ValueError("saved_crane_hint_unknown")
    hp_delta, mood_delta, hint_delta = new_hp - old_hp, new_mood - old_mood, new_hint - old_hint
    text = (f"第 {turn} 回合普通外出后：抓娃娃（自动继续）。候选效果为体力 +10、心情 +1、直线回复提示 +1。"
            f"本步保存快照体力 {old_hp} → {new_hp}（变化 {hp_delta:+d}），"
            f"心情 {old_mood} → {new_mood}（变化 {mood_delta:+d}），"
            f"直线回复提示等级 {old_hint} → {new_hint}（变化 {hint_delta:+d}）。")
    text += (f"本步推进至第 {next_turn} 回合，快照变化为整步合计，不能单独归给抓娃娃。"
             "事件真实触发概率未知，台服适用性待核实。")
    return raw, text, "crane_automatic_continue", dict(
        occurrence_turn=turn, recorded_candidate_effect=effect,
        recorded_hp_before=old_hp, recorded_hp_after=new_hp, recorded_hp_delta=hp_delta,
        recorded_mood_before=old_mood, recorded_mood_after=new_mood, recorded_mood_delta=mood_delta,
        recorded_hint_before=old_hint, recorded_hint_after=new_hint, recorded_hint_delta=hint_delta,
        recorded_change_scope="saved_step_before_after", real_probability=None,
    )


def _tucker_outing_started(before, after, action, result, config, record):
    """Verify a saved outing issuance, without applying or interpreting its effects."""
    from practice_room import support_cards
    from practice_room.core import is_summer_camp
    from practice_room.core.runtime import _freeze
    from practice_room.events import legacy_dispatch
    from practice_room.journal.capture import _runtime_digest
    from practice_room.unified_config import CHRISTMAS_FIXED_GATES_V3, IDENTITY, OPTIONAL_G1_TOP3_V4

    if (config.get("episode_behavior") not in (CHRISTMAS_FIXED_GATES_V3, OPTIONAL_G1_TOP3_V4)
            or not _same(config["identity"], dict(IDENTITY)) or not _same(action.get("selection"), {})
            or result is not None or record["error"] is not None):
        raise ValueError("saved_tucker_outing_contract_unknown")

    turn, prior_stage, stage = before["turn"], before["outing_stage"], after["outing_stage"]
    goals = config["goals"]
    if (type(turn) is not int or not 1 <= turn <= 72 or not _same(after["turn"], turn)
            or type(prior_stage) is not int or not 0 <= prior_stage < 5 or not _same(stage, prior_stage + 1)
            or is_summer_camp(turn) or not goals
            or any(type(goal) is not dict or type(goal.get("turn")) is not int
                   or not 1 <= goal["turn"] <= 72 or goal["turn"] == turn for goal in goals)
            or before["turn_in_progress"] is not False or after["turn_in_progress"] is not True
            or not _same(before["pending_events"], []) or type(after["pending_events"]) is not list
            or after["_last_ordinary_outing"] is not False):
        raise ValueError("saved_tucker_outing_phase_unknown")

    snapshot = deepcopy({key: config[key] for key in ("identity", "selected", "goals")})
    runtime = SimpleNamespace(identity=snapshot["identity"], values=_freeze(snapshot["selected"]),
                              legacy_injections=False, snapshot=lambda: deepcopy(snapshot))
    instances = runtime.values["card_instances"]
    fields = ("turn", "content_identity", "cards", "pending_events", "event_outcomes", "seen_random_events",
              "_tucker_event_history", "friend_event", "friend_unlocked", "outing_stage")

    def view(frame):
        race = frame.get("practice_race_session")
        if (any(frame.get(flag) is not False for flag in
                ("done", "failed", "planning", "final_shop", "_outing_requested"))
                or frame.get("friend_event") is not True or frame.get("friend_unlocked") is not True
                or frame.get("_explicit_deck_enabled") is not True
                or (race is not None and (type(race) is not dict or race.get("current_race", False) is not None))):
            raise ValueError("saved_tucker_outing_phase_unknown")
        _runtime_digest(config, frame)
        support_cards.require_instances(instances, frame["cards"])
        return SimpleNamespace(_config=lambda: runtime, _require_card_instances=lambda: instances,
                               _binding_valid=lambda: _f01_bond_binding_matches(frame),
                               **{key: frame.get(key) for key in fields})

    old, new = view(before), view(after)
    if not legacy_dispatch.tucker_outing_stage_known(old):
        raise ValueError("saved_tucker_outing_prior_stage_unknown")
    _, slot, identity = legacy_dispatch.tucker_binding(old)
    # Native _tucker_issue reconstructs a raw template and reference without
    # appending anything. Verify the saved prefix and the independent ledger.
    kinds = ("outing", "gift") if turn < 61 else ("outing",)
    expected_heads, expected_refs = [], []
    for kind in kinds:
        item, ref, actual_slot = legacy_dispatch._tucker_issue(new, kind, stage, False)
        if actual_slot != slot or not _same({key: ref[key] for key in identity}, identity):
            raise ValueError("saved_tucker_outing_owner_unknown")
        expected_heads.append(item)
        expected_refs.append(ref)
    if (not _same(after["pending_events"], expected_heads)
            or not _same(after["_tucker_event_history"],
                         dict(version=1, pending=expected_refs, settled=before["_tucker_event_history"]["settled"]))):
        raise ValueError("saved_tucker_outing_queue_unknown")
    _tail(before["event_outcomes"], after["event_outcomes"])

    raw = f"第{turn}回合 · 外出：塔可外出第{stage}次，等待事件选择。"
    if raw in before["log"]:
        raise ValueError("saved_tucker_outing_log_already_recorded")
    gift_pending = len(expected_refs) == 2
    text = (f"第 {turn} 回合塔可第 {stage} 次外出发起。外出事件待处理。"
            + ("原队列另有赠礼事件待处理。" if gift_pending else "原队列无赠礼待处理。")
            + "本条仅记录发起，未记录外出效果或赠礼发放。")
    return raw, text, "tucker_outing_started", dict(
        occurrence_turn=turn, outing_stage=stage, tucker_instance_id=identity["instance_id"],
        outing_occurrence_key=expected_refs[0]["occurrence_key"], gift_pending=gift_pending,
        gift_occurrence_key=expected_refs[1]["occurrence_key"] if gift_pending else None,
    )


def project_history_record(record, *, header=None, lexicon=None):
    """Project one saved record, preserving every unassociated line as unknown.

    All 'known' labels mean exact display association only. No ``verified`` input
    can authenticate a header/frame or prove a successful business action.
    """
    try:
        before, after, action, result, config = _saved(record, header)
        logs = _tail(before.get("log"), after.get("log"))
        if any(type(line) is not str for line in logs):
            raise ValueError("non_string_saved_log")
        if record.get("status") == "failed":
            rolled = (type(result) is dict and result.get("rolled_back") is True
                      and _same(record["before"], record["after"]))
            return _result("partial", "操作失败；" + ("记录前后快照相同，候选已回滚。" if rolled else "回滚状态未知。"),
                           record, "failed_record_no_success_projection",
                           logs=[project_log_line(x, include_actor_outings=False) for x in logs])
        if record.get("status") != "succeeded":
            raise ValueError("record_success_not_recorded")
        route = action.get("route")
        pending = before.get("pending_events")
        if (route == "/api/event" and type(pending) is list and pending and type(pending[0]) is dict
                and pending[0].get("kind") == "chrono_optional_g1_choice"):
            matched = _optional_g1_choice(before, after, action, result, config, record)
        elif (route == "/api/event" and type(pending) is list and pending and type(pending[0]) is dict
              and pending[0].get("random_event_id") == "chrono_training_practice_2"):
            matched = _extra_training_choice(before, after, action, result, config, record, logs)
        elif route in ("/api/event", "/api/auto-step"):
            matched = _story(before, after, action, result, config, lexicon)
        elif (route == "/api/resolve-event" and type(pending) is list and pending and type(pending[0]) is dict
              and pending[0].get("title") == "抓娃娃"):
            matched = _crane_automatic(before, after, action, result, config, record, logs)
        elif route == "/api/resolve-event":
            matched = _automatic_f01(before, after, action, logs, config, lexicon)
        elif route == "/api/friend-outing":
            matched = _tucker_outing_started(before, after, action, result, config, record)
        elif route == "/api/clinic":
            matched = _clinic(before, after, action, lexicon)
        elif route == "/api/evolve":
            matched = _evolution(before, after, action, result, lexicon)
        elif route == "/api/buy-skill":
            matched = _purchase(before, after, action, lexicon)
        elif route == "/api/action":
            selection = action.get("selection")
            if type(selection) is dict:
                if _same(selection.get("action"), 5):
                    return _rest_condition(before, after, action, logs, record, config, lexicon)
                if _same(selection.get("action"), 6):
                    return _outing_literal(before, after, action, logs, record, config)
            return _training_literal(before, action, logs, record)
        else:
            raise ValueError("route_outside_first_slice")
        raw, text, family, data = matched
        indices = [i for i, line in enumerate(logs) if line == raw]
        if len(indices) != 1:
            raise ValueError("log_association_not_unique")
        index = indices[0]
        shown = [(_result("known", text, line, "unique_saved_template_match", **data)
                  if i == index else project_log_line(line, include_actor_outings=False))
                 for i, line in enumerate(logs)]
        projected = _result("known" if len(logs) == 1 else "partial", text, record,
                            "saved_fields_match_not_business_verification", family=family,
                            logs=shown, uncovered_log_indices=[i for i in range(len(logs)) if i != index], **data)
        projected["provenance"].update(game_id=header["game_id"], runtime_binding="saved_digest_matches",
                                       matched_log_offset=index, route=route)
        return projected
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, RecursionError) as exc:
        return _result("unknown", "历史记录名称或上下文未核实", record, str(exc))
