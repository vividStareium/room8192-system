"""Display labels for fixed manual legacy actor events and ordinary outings.

The caller owns the read boundary. Supply detached copies of the current queue
head, the complete classified observation of that same head, the current turn,
RuntimeConfig.snapshot(), and the owner's independent content_identity. The
source root must describe the checkout used by that owner. This module checks
consistency with those inputs and the frozen local templates. It cannot establish
issuance, historical ownership, trigger validity, or settlement.
"""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

from practice_room.unified_config import (
    CHRISTMAS_FIXED_GATES_V3, CHRISTMAS_USER_CONFIRMED_V2, IDENTITY, OPENING_GUARD_BEHAVIORS,
    OPTIONAL_G1_TOP3_V4,
)
from practice_room.presentation.legacy_events import _POSITIVE_RULE_TEMPLATE_AST, _TEMPLATE_SOURCES


_BASELINE = "e1380116eb9c73c84d91ff32a13a1074f323b28a"
# Python 3.13 ast.dump without locations, UTF-8, SHA-256.
_SOURCE_AST = {
    "events.py": "c5820b2bf252620d89f148dc4cb99de4c7fc3cb6eb55d668ec4859f1ba3ea10f",
    "extra_events.py": "d16adbbbb508978e0383375c9a9f04904ec57bd50321085f416ba44b88f1926f",
    "engine.py": "79566e17b360694740f61a6f9ec581862e587f7ac5464027c62b5bca53a2576e",
    "practice_room/core/runtime.py": "18192fcd88472ed6d3b4c28e7b2584d6acb5fd1a9affe99259932ed6b7f42ab5",
    "practice_room/content/_schema.py": "1522ab28eee71ef942574a7531f3c8fa2f943a3b5e5c414eae186848639c03e2",
    "practice_room/events/dispatch.py": "ad333bdde0f698ae8de6736b3e66a4cfbe711745990281080b6bb0098acb3ee7",
    "practice_room/events/legacy_dispatch.py": "6f486dcb5c8158fc4807b7bccb7fff64f27e979642ca6a9d9dd1a6285f13b3e5",
}

# Exact revisions retaining the actor queue and display templates.
_V2_ENGINE_AST = "95a2192bf30c0203301d143d556d44e9e9f75f6529d2dc8c544cafd8f2384b80"
_V3_ENGINE_AST = "633e6035216ee3c4d631dbfca0b8ebe51ff87eee0675aca1d419b0dbbc273d5b"
_V4_ENGINE_AST = "1ed9bae2f7272fe72c6551584c37da1893a0548f5f75b32d3fc5dac2c7834a97"
_POSITIVE_RULE_ENGINE_AST = "d281a9e043005a890c7ac8b2f35f012ff5975b2300ad512c4ae5701c8335cf0a"

# The authored-history receipt-order fix retains the same actor display sources.
_CANONICAL_HISTORY_DISPATCH_AST = "0e1582d2eccbe42c59b6610147b65051b0a87f92312023a806d2c6a4352b9036"

_ACTOR = "chrono-genesis"
_VARIANTS = ("chrono-genesis-historian", "chrono-genesis-historian-stories-v1")
_CONTENT_VERSIONS = ("island-practice-v1", "island-practice-unified-v1", "island-practice-rules-v1")
_EVENT_ID = "chrono-genesis-legacy-events"
_BINDING = "legacy.character.chrono-genesis"
_IDENTITY_FIELDS = {"schema", "content_version", "preset_id", "variant_id",
                    "character_id", "selection", "schedule_id", "ruleset_id",
                    "inheritance_id", "selected_sha256"}
_OPTIONAL_IDENTITY_FIELDS = {"card_effect_behavior", "inheritance_effect_behavior", "unified_behavior"}
_PRE_ACTION_NOTE = (" 行动前发生为日服社区参考；40%和池内等权为练习假设，"
                    "固定事件及合宿例外不完整，无人岛台服适用未知。")
_CLASSIFICATION_FIELDS = {"_classified", "classification", "automatic"}

# Full ordered template record + local numeric ID, then original UI summaries.
# Hash input is canonical JSON; the table contains no game dialogue or assets.
_TEMPLATES = {
    10: ("d795d8d8ea0c0fa614a936d2d2a0e3f47a37ea166f0e285fc40f921ea1fe94ee",
         "舞蹈排练", ("参考旧舞步", "尝试自编舞步")),
    11: ("cd7a42af19dff9e2bacb16a7539e6137b2389627a7c9646f51e296b943b47912",
         "购物安排", ("腾出时间今天买", "享受购物前的期待")),
    12: ("897c75d7e2cbb5bb27f22f45d725314936536483b541da1b562d305418f354cb",
         "写作者交流", ("肯定写作表现", "聊聊笔名")),
    13: ("185fa27ad32cb19b571f09c806d78ea992e9a36e09a398046f19d7210f00c913",
         "黑白变装", ("搭配白色服装", "期待颜色变化")),
    15: ("963d5c51b5a73794e6ff580f04b785a68bd325dee7cef3cef13b698cde343f94",
         "报道的第一步", ("鼓励写好报道", "肯定坚持的想法")),
    16: ("56893cad464b43c3276eaeb507f9e256672de5128da804898e515706c6c66868",
         "神社同行", ("肯定可靠表现", "聊聊神社之行")),
    17: ("fa9bfd86a38db6f6f8fd661ff2aa9bbf709ebc3522999ce60b4ad2ef3224dadd",
         "相机取景", ("看看拍摄成果", "联想到摄影社")),
}


# Full unclassified queue records at the pinned source baseline. The digest
# includes the numeric ID, exact ordered effects, source, and schedule fields.
_OUTING_TEMPLATES = {
    18: ("39b7f35c14b4d2e007c47ed7e7ad2bf882af5964235586f8f0e0da013fd78e93",
         "【号外】惊人事实曝光！", ("还有别的地方想去吗？", "不用着急")),
    19: ("236687a7323cb5d870dd3a1c56b44d84ee4cbc2d47fbb7f99e8381d2490a3d8b",
         "【后续报道】禁止谈论比赛挑战！", ("……是不是累了？", "《各种动物比赛》很有趣啊")),
    20: ("55fd667e2b6ab199f6fbca77e403a21649981980dcd5fc19963f35ac03afabd9",
         "【特报】惊人事实曝光！", ("兔子和乌龟会动的圆珠笔", "精美铁盒装的点心", "不买同款，拍张纪念照")),
    21: ("04ae6ab10c0a4a295dd951c494d2e2313d9bf4a289fadcb9715c916662e10efe",
         "欢迎来到东京赛场", ("创世真的很喜欢赛场啊", "还想带你看看其他赛场")),
    22: ("9cb62d5d1b973cf8a7613561963f9d9199aab29cdcf7eda7015b163a1f8fdb6e",
         "掌中的历史", ("好，我会努力调查！", "对我来说，你就是比赛历史的老师")),
}
ACTOR_OUTING_IDS = frozenset(_OUTING_TEMPLATES)


def _canonical(value):
    def check(item):
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("显示资料的键必须是字符串")
            for child in item.values():
                check(child)
        elif type(item) is list:
            for child in item:
                check(child)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError("显示资料必须是普通 JSON 值")

    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _owner_context(snapshot, content_identity):
    if type(snapshot) is not dict or set(snapshot) != {"identity", "selected", "goals"}:
        raise ValueError("缺少独立三键运行时快照")
    if content_identity is snapshot["identity"]:
        raise ValueError("缺少独立的当前内容身份")
    stable = json.loads(_canonical(snapshot))
    identity = stable["identity"]
    if (type(identity) is not dict or type(content_identity) is not dict
            or _canonical(identity) != _canonical(content_identity)):
        raise ValueError("当前内容身份与运行时快照不符")
    if (not _IDENTITY_FIELDS <= identity.keys() <= _IDENTITY_FIELDS | _OPTIONAL_IDENTITY_FIELDS
            or any(type(value) is not str or not value.strip() for value in identity.values())
            or identity["schema"] != "practice-content-identity/v1"
            or identity["character_id"] != _ACTOR or identity["variant_id"] not in _VARIANTS
            or identity["content_version"] not in _CONTENT_VERSIONS
            or identity["selection"] not in ("bundled_default", "custom")):
        raise ValueError("当前内容版本或角色身份超出整理范围")
    digest = identity.pop("selected_sha256")
    if digest != sha256(_canonical(stable).encode("utf-8")).hexdigest():
        raise ValueError("运行时选择摘要不符")

    selected = stable["selected"]
    if type(selected) is not dict or type(stable["goals"]) is not list:
        raise ValueError("运行时选择资料形状未知")
    ids, bindings = selected.get("character_event_ids"), selected.get("character_event_bindings")
    if (type(ids) is not list or type(bindings) is not list or len(ids) != len(bindings)
            or any(type(item) is not str or not item.strip() for item in ids + bindings)
            or len(set(ids)) != len(ids)
            or [event_id for event_id, binding in zip(ids, bindings) if binding == _BINDING] != [_EVENT_ID]):
        raise ValueError("当前角色的事件绑定不符")
    return dict(character_id=identity["character_id"], variant_id=identity["variant_id"],
                content_version=identity["content_version"], selected_sha256=digest,
                event_id=_EVENT_ID, binding_id=_BINDING)


def _manual_core(head, event_id, *, require_classified):
    if (type(head) is not dict or any(type(key) is not str for key in head)
            or type(head.get("random_event_id")) is not int or head["random_event_id"] != event_id):
        return None
    core = head.copy()
    if require_classified or _CLASSIFICATION_FIELDS.intersection(core):
        if (core.pop("_classified", None) is not True
                or core.pop("automatic", None) is not False
                or type(core.get("classification")) is not str
                or core.pop("classification") != "player_choice"):
            return None
    return core


def _matches_head(head, event_id, turn, digest, *, require_classified):
    core = _manual_core(head, event_id, require_classified=require_classified)
    if core is None or type(core.get("pre_action_turn")) is not int or core.pop("pre_action_turn") != turn:
        return False
    note = core.get("note")
    if type(note) is not str or not note.endswith(_PRE_ACTION_NOTE):
        return False
    core["note"] = note[:-len(_PRE_ACTION_NOTE)]
    return sha256(_canonical(core).encode("utf-8")).hexdigest() == digest


def _verify_source(source_root, *, episode_behavior=None):
    if sys.version_info[:2] != (3, 13):
        raise ValueError("来源 AST 校验需要 Python 3.13")
    root = Path(source_root).resolve(strict=True)
    source_hashes = {}
    for relative, expected in _SOURCE_AST.items():
        tree = ast.parse((root / relative).read_bytes())
        actual = sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()
        source_hashes[relative] = actual
        if relative in _TEMPLATE_SOURCES:
            continue
        allowed = (expected,)
        if relative == "engine.py":
            if episode_behavior == OPTIONAL_G1_TOP3_V4:
                allowed = (_V4_ENGINE_AST,)
            elif episode_behavior == CHRISTMAS_FIXED_GATES_V3:
                allowed = (_V3_ENGINE_AST, _V4_ENGINE_AST)
            elif episode_behavior == CHRISTMAS_USER_CONFIRMED_V2:
                allowed = (_V2_ENGINE_AST, _V3_ENGINE_AST, _V4_ENGINE_AST)
            else:
                allowed = (expected, _V2_ENGINE_AST, _V3_ENGINE_AST, _V4_ENGINE_AST)
            # The new binary runs older bound behaviors too; require its exact
            # companion templates before accepting this engine fingerprint.
            allowed += (_POSITIVE_RULE_ENGINE_AST,)
        elif relative == "practice_room/events/dispatch.py":
            allowed = (expected, _CANONICAL_HISTORY_DISPATCH_AST)
        if actual not in allowed:
            raise ValueError("整理标签的冻结来源已漂移：" + relative)
    actual_templates = tuple(source_hashes[relative] for relative in _TEMPLATE_SOURCES)
    expected_templates = (_POSITIVE_RULE_TEMPLATE_AST
                          if source_hashes["engine.py"] == _POSITIVE_RULE_ENGINE_AST
                          else tuple(_SOURCE_AST[relative] for relative in _TEMPLATE_SOURCES))
    for relative, actual, expected in zip(_TEMPLATE_SOURCES, actual_templates, expected_templates):
        if actual != expected:
            raise ValueError("整理标签的冻结来源已漂移：" + relative)


def project_legacy_actor(raw_head, classified_head, *, source_root, runtime_snapshot,
                         content_identity, observed_turn):
    """Return detached display data, or unknown with no selectable labels.

    Both heads must hold the complete observed record. The raw queue head may
    already carry the exact manual classification. Only the pre-action path's
    turn and note suffix and the three manual classification fields are allowed
    beyond the frozen template and numeric ID.
    """
    try:
        event_id = raw_head.get("random_event_id") if type(raw_head) is dict else None
        if type(event_id) is not int or event_id not in _TEMPLATES:
            raise ValueError("当前数字事件 ID 超出整理范围")
        if type(observed_turn) is not int or not 1 <= observed_turn <= 72:
            raise ValueError("缺少当前行动前回合")
        digest, title, labels = _TEMPLATES[event_id]
        if not (_matches_head(raw_head, event_id, observed_turn, digest, require_classified=False)
                and _matches_head(classified_head, event_id, observed_turn, digest, require_classified=True)):
            raise ValueError("当前完整事件头与冻结手动模板不符")
        owner = _owner_context(runtime_snapshot, content_identity)
        _verify_source(source_root)
        original = json.loads(_canonical(classified_head))
    except ValueError as exc:
        return dict(status="unknown", title=None, choices=[], details=dict(gap=str(exc)))
    except (OSError, SyntaxError, TypeError, RecursionError):
        return dict(status="unknown", title=None, choices=[], details=dict(gap="显示材料无法核验"))

    return dict(status="known", title=title, automatic=False, classification="player_choice",
                choices=[dict(choice_index=index, label=label) for index, label in enumerate(labels)],
                details=dict(label_kind="整理显示标签", source_baseline=_BASELINE, owner=owner,
                             original_event=original))


def project_legacy_actor_outing(raw_head, classified_head, *, source_root, runtime_snapshot,
                               content_identity, observed_turn, episode_behavior, ordinary_post_action):
    """Project an ordinary outing only within the current native all-enabled room."""
    try:
        event_id = raw_head.get("random_event_id") if type(raw_head) is dict else None
        if type(event_id) is not int or event_id not in ACTOR_OUTING_IDS:
            raise ValueError("当前角色外出 ID 超出整理范围")
        if (ordinary_post_action is not True or type(observed_turn) is not int
                or not 1 <= observed_turn <= 72):
            raise ValueError("缺少当前普通外出行动后观察")
        if episode_behavior not in OPENING_GUARD_BEHAVIORS or content_identity != dict(IDENTITY):
            raise ValueError("当前角色外出内容身份超出整理范围")
        owner = _owner_context(runtime_snapshot, content_identity)
        expected, title, labels = _OUTING_TEMPLATES[event_id]
        for head, required in ((raw_head, False), (classified_head, True)):
            core = _manual_core(head, event_id, require_classified=required)
            if core is None or sha256(_canonical(core).encode("utf-8")).hexdigest() != expected:
                raise ValueError("当前角色外出记录与冻结模板或入队依据不符")
        _verify_source(source_root, episode_behavior=episode_behavior)
        original = json.loads(_canonical(classified_head))
    except ValueError as exc:
        return dict(status="unknown", title=None, choices=[], details=dict(gap=str(exc)))
    except (OSError, SyntaxError, TypeError, RecursionError):
        return dict(status="unknown", title=None, choices=[], details=dict(gap="显示材料无法核验"))

    return dict(status="known", title=title, automatic=False, classification="player_choice",
                choices=[dict(choice_index=index, label=label) for index, label in enumerate(labels)],
                details=dict(label_kind="整理显示标签", source_baseline=_BASELINE, owner=owner,
                             original_event=original, phase="post_action", observed_turn=observed_turn))
