"""Shared and source-bound names for the read-only event display."""

from functools import lru_cache
import json
from pathlib import Path
import re

from .cli_story import load_cli_story_lexicon, project_cli_story
from .zh_cn import SOURCE_BASELINE


ROOT = Path(__file__).resolve().parents[2]

# Only spellings not covered by the existing browser dictionary, or labels
# already used by the specialized Web previews.
_EXTRA = {
    "新年の抱負": "新年抱负",
    "ゲート前、夢の絵巻を広げて": "在起跑门前展开梦想画卷",
    "歴史の帳を裂く綺羅星": "划破历史帷幕的璀璨星辰",
    "一票に夢を込めて": "将梦想托付给一票",
    "極めし道は": "钻研至极的道路",
    "失環": "失落的圆环",
    "最強ティアラ世代": "最强三冠后冠世代",
    "トレセン島のススメ": "特雷森岛指南",
    "道を指し、導く者": "指引道路的指导者",
    "俺もタッカーさんと同じレベルを目指します": "我也要以塔可为目标",
    "ウマ娘の未来を守るのは、俺だ！": "由我来守护赛马娘的未来！",
    "タッカーブラインとの絆・大秘境を往け": "与塔可拜茵的羁绊：进发大秘境",
    "君がいたから": "因为有你",
    "君のおかげだ": "多亏有你",
    "ファンレター / 粉丝来信": "粉丝来信",
    "ファンレター": "粉丝来信",
    "七つの塚を経て、繋がる": "走过七座古冢，连起往昔",
    "逃せない歴史のひと欠片": "不容错过的历史片段",
    "追加の自主トレ": "追加自主训练",
    "クロノの心意気を買うよ！頑張れ！": "我赞赏创世这份干劲！加油！",
    "切り上げ時って判断は間違ってないよ": "你决定到此为止没有错",
    "レース勝利！(1着)": "G1 赛后选择",
    "G1レース後の選択": "G1 赛后选择",
    "うん、着実に刻まれたよ": "稳妥选择",
    "まだまだ、もっと積み重ねていこう！": "挑战选择",
    "DIYに挑戦！": "挑战手工制作！",
    "イメチェン☆着回しオトナコーデ": "换个形象：成熟百搭装",
    "すごいオーラだ！": "好强的气场！",
    "力押し過ぎないか……？": "是不是太用蛮力了……？",
    "ルドルフの全体重視な意見に同意する": "赞同鲁铎象征重视整体的意见",
    "シリウスの個人重視な意見に同意する": "赞同天狼星象征重视个人的意见",
    "直線巧者": "直线达人",
    "込み上げる熱": "涌起的热情",
    "昂る鼓動": "高昂的心跳",
    "トップギア": "最高挡",
    "キレる脚": "凌厉脚步",
    "アグレッシブ": "积极进取",
    "尻尾の滝登り": "翘尾攀瀑",
    "アガッてきた！": "状态上来了！",
    "己を信じて": "相信自己",
    "攻めの姿勢": "进攻姿态",
    "端緒": "开端",
    "Uma娘ラボ": "Uma娘实验室",
    "なまけ癖": "懒散",
    "練習ベタ": "练习下手",
}

_CONTENT_PREFIX = "【资料事件】"


@lru_cache(maxsize=1)
def _translations():
    # The browser dictionary is a JSON object literal. Read that data without
    # evaluating JavaScript or retaining a second copy of the dictionary.
    try:
        text = (ROOT / "ui" / "format.js").read_text(encoding="utf-8")
        start = re.search(r"(?m)^const translations\s*=\s*", text)
        shared = json.JSONDecoder().raw_decode(text, start.end())[0] if start else {}
    except (OSError, ValueError):
        shared = {}
    entries = dict(shared, **_EXTRA)
    tokens = re.compile("|".join(re.escape(key) for key in sorted(entries, key=len, reverse=True)))
    return entries, tokens


def translate(text):
    entries, tokens = _translations()
    return tokens.sub(lambda match: entries[match[0]], text)


def _signature(event):
    title, source = event.get("title"), event.get("source")
    return title, source


@lru_cache(maxsize=1)
def _builtins():
    # All constructors here materialize local reference templates without a game.
    import events
    import extra_events

    pool = extra_events.CARD_NORMAL + extra_events.CHARACTER_EVENTS
    plain = pool + extra_events.CALENDAR_EVENTS + [
        events.fixed(turn) for turn in events.FIXED
    ] + [
        events.card_event(index, stage)
        for index, (_, _, chain) in enumerate(events.CARD_CHAINS) for stage in range(len(chain))
    ] + [
        events.fan_letter(), events.island_choice(), events.friend_unlock(),
        events.friend_training_followup(), events.tucker_classic_new_year_reference(),
        events.tucker_ending_reference(False), events.tucker_ending_reference(True),
        events.outing_bonus(), events.christmas_date(), events.christmas(),
        events.training_failure(0, False), events.training_failure(0, True),
    ] + [events.outing(stage) for stage in range(1, 6)] + [
        events.guest_arrival(phase) for phase in range(1, 6)
    ]
    indexed = tuple(_signature(item) for item in pool)
    return indexed, frozenset(_signature(item) for item in plain)


def is_builtin(event):
    title, source = _signature(event)
    if not isinstance(source, str) or not isinstance(title, str):
        return False
    from extra_events import CHRONO_RANDOM_REFERENCE_SOURCE

    event_id = event.get("random_event_id")
    kind = event.get("kind")
    pair = title, source
    if kind == "chrono_training_practice":
        definitions = {
            "chrono_training_practice_0": ("七つの塚を経て、繋がる", CHRONO_RANDOM_REFERENCE_SOURCE),
            "chrono_training_practice_1": ("逃せない歴史のひと欠片", CHRONO_RANDOM_REFERENCE_SOURCE),
            "chrono_training_practice_2": (
                "追加の自主トレ", "https://uma-reference.b-cdn.net/guide/percentages-of-events | "
                "https://gamewith.jp/uma-musume/article/show/502583"),
        }
        return isinstance(event_id, str) and definitions.get(event_id) == pair
    if kind == "fan_letter_practice":
        from events import fan_letter
        reference = fan_letter()
        return event_id == reference["random_event_id"] and pair == _signature(reference)
    if kind == "chrono_optional_g1_choice":
        if "choice_rule" in event:
            from practice_room.races.optional_g1 import is_top3_preview
            return is_top3_preview(event)
        return (title in ("レース勝利！(1着)", "G1レース後の選択")
                and source == "https://gamewith.jp/uma-musume/article/show/502422"
                and type(event.get("race_turn")) is int and isinstance(event.get("race_id"), str))
    indexed, templates = _builtins()
    if type(event_id) is int:
        if not 0 <= event_id < len(indexed):
            return False
        native_title, native_source = indexed[event_id]
        seasonal = (native_title == "『徒然、歴史語り』~偉大な先達編~"
                    and source == native_source + " | " + CHRONO_RANDOM_REFERENCE_SOURCE)
        return title == native_title and (source == native_source or seasonal)
    # Plain legacy templates have no occurrence ID. Typed IDs are handled above
    # or by the native card verifier; a different supplied ID is not a match.
    return event_id is None and pair in templates


def story_labels(event, known):
    lexicon = load_cli_story_lexicon()
    projected = project_cli_story(event, lexicon)
    if projected["status"] == "known":
        return projected["title"].removeprefix(_CONTENT_PREFIX), projected["choices"]
    title = event["title"]
    return (translate(title.removeprefix(_CONTENT_PREFIX)) if known else title), ()


def card_labels(event, *, verified):
    """Use the owner and ordinal from the existing native verifier's result."""
    if not verified:
        return None
    lexicon = load_cli_story_lexicon()
    if lexicon is None:
        return None
    ordinary = event.get("legacy_card_candidate")
    tucker = event.get("legacy_tucker_candidate")
    ref = ordinary or tucker
    if not isinstance(ref, dict):
        return None
    key = {"card_id": ref.get("card_id"), "kind": ref.get("kind")}
    if ordinary:
        key["ordinal"] = ref.get("ordinal")
        family = "legacy"
    else:
        if key["kind"] == "outing":
            key["stage"] = ref.get("stage")
        family = "tucker"
    context = {"verified": True, "baseline": SOURCE_BASELINE,
               "template_version": SOURCE_BASELINE, "owner_id": key["card_id"]}

    def lookup(text, kinds, extra):
        for kind in kinds:
            value = lexicon.lookup(kind, dict(key, **extra), original=text, context=context)
            if value["status"] == "known":
                return value["display"]
        return translate(text)

    def label(text, *, outcome=False):
        if family == "legacy":
            kinds = ("legacy_template_label",) if outcome else ("classified_choice", "legacy_template_label")
        else:
            kinds = ("tucker_choice", "tucker_template_label")
        return lookup(text, kinds, {"raw_label": text})

    kind = "legacy_card_event" if ordinary else "tucker_event"
    return lookup(event["title"], (kind,), {}), label
