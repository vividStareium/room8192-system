"""Detached Chinese display for already verified legacy card event heads.

Caller contract (under its existing state/read lock): supply RuntimeConfig's
three-key snapshot(), the independent current content_identity, and detached
active rows from _require_card_instances(). Those runtime rows are a frozen
tuple of mappings (including nested mapping proxies/tuples), not JSON dicts.
Use the EXISTING runtime.detached(rows) to obtain detached list/dict values;
list(rows) alone leaves frozen mappings inside. Do not use the fallback
card_instances view or values taken from an event. Pass a bound callback to the EXISTING
legacy_dispatch.verified_head(game) or verified_tucker_head(game). It must return
the classified head or raise; it must not classify an arbitrary payload instead.
This module imports neither dispatch, runtime nor engine. It does not establish
queue/history validity, active-deck validity or game-rule truth independently.

build_display_context calls that verifier once and seals a detached observation.
project_legacy_event accepts only that in-process context and the exact observed
head, including the complete classified choice/outcome order. Rebuild the context
for each observation; it is not an authorization, persistent receipt or cache.
Old records lacking independent context stay unknown; no backfill or mutation.

Caller sketch, entirely inside the SAME existing state/read boundary, after
choosing the appropriate existing verifier by verified event routing:

    verifier = partial(legacy_dispatch.verified_head, game)  # or verified_tucker_head
    context = build_display_context(
        source_root=source_root, runtime_snapshot=game._config().snapshot(),
        content_identity=deepcopy(game.content_identity),
        active_instances=runtime.detached(game._require_card_instances()),
        verified_head=verifier)
    full_head = context.details.get("head")  # detached copy of that ONE verifier result
    display = project_legacy_event(full_head, lexicon, context=context)

The sketch names caller-owned dependencies; it adds no imports or wiring here.
The complete classified head is NOT game._event_view(): that separate display
DTO can add automatic_effect/automatic_effect_note previews and replace automatic
choices with []. Retain its previews and empty button list separately. Never
compare that DTO to the full head, remove preview fields to force a match, or
turn projected automatic/outcome rows into player buttons. Projection must use
the context's complete head, including every original choice/outcome and field.

Template provenance is a Python 3.13 canonical AST fingerprint of the three
unchanged a208 source files, NOT a raw-file/NN-checkpoint hash. Comments and CRLF
do not affect it; any AST drift rejects the baseline. Read-only source I/O occurs
only in verify_source_baseline/build_display_context, never in projection.
"""

import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

from .zh_cn import SOURCE_BASELINE, UNKNOWN, ZhCnLexicon


AST_BASIS = "python-3.13/ast.dump(annotate_fields=True,include_attributes=False)/utf8/sha256"
_SOURCE_AST = {
    "events.py": "c5820b2bf252620d89f148dc4cb99de4c7fc3cb6eb55d668ec4859f1ba3ea10f",
    "extra_events.py": "d16adbbbb508978e0383375c9a9f04904ec57bd50321085f416ba44b88f1926f",
    "practice_room/events/legacy_cards.py": "9df330bf82ce8ae175e4cfc08d84fcc77ca4c25f9e673d1524eb6aefa8105d71",
}
# The positive-state rule changes both modules together, but keeps the pinned
# card templates and display keys. Admit the exact pair from 6001101.
_TEMPLATE_SOURCES = ("events.py", "extra_events.py")
_POSITIVE_RULE_TEMPLATE_AST = (
    "1478f055dca52d2ad822934db3a000e4fb21d593e887517bac9f9eda725904b8",
    "765aa3d099d490ce59bf350a767e790e0f0a64f33043c115c7abd8cc48dcc3eb",
)
_ISSUER = object()
_TUCKER = "tucker-bryne-instinct"


def _wire(value):
    # JSON equality preserves bool/int and full order, unlike Python ==.
    def check(item):
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError("资料键必须是字符串")
            for child in item.values():
                check(child)
        elif type(item) is list:
            for child in item:
                check(child)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError("资料必须是普通 JSON 值")
    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _text(value):
    return type(value) is str and bool(value.strip())


def verify_source_baseline(source_root):
    """Read only three source files; report precise gaps without importing them."""
    result = {"status": "unknown", "template_version": None,
              "basis": AST_BASIS, "files": {}, "gaps": []}
    if sys.version_info[:2] != (3, 13):
        result["gaps"].append("canonical AST 指纹要求 Python 3.13")
        return result
    try:
        root = Path(source_root).resolve(strict=True)
        result["source_root"] = str(root)
        for relative, expected in _SOURCE_AST.items():
            raw = (root / relative).read_bytes()
            tree = ast.parse(raw)
            fingerprint = sha256(ast.dump(tree, annotate_fields=True,
                                         include_attributes=False).encode("utf-8")).hexdigest()
            result["files"][relative] = {"raw_sha256": sha256(raw).hexdigest(),
                                         "canonical_ast_sha256": fingerprint}
            if relative not in _TEMPLATE_SOURCES and fingerprint != expected:
                result["gaps"].append("模板来源 AST 已漂移：" + relative)
            if relative.endswith("legacy_cards.py"):
                assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                                  and any(isinstance(target, ast.Name) and target.id == "_TEMPLATE_INDEX"
                                          for target in node.targets))
                result["template_indices"] = ast.literal_eval(assignment.value)
        original = tuple(_SOURCE_AST[relative] for relative in _TEMPLATE_SOURCES)
        observed = tuple(result["files"][relative]["canonical_ast_sha256"] for relative in _TEMPLATE_SOURCES)
        if observed not in (original, _POSITIVE_RULE_TEMPLATE_AST):
            for relative, current, expected in zip(_TEMPLATE_SOURCES, observed, original):
                if current != expected:
                    result["gaps"].append("模板来源 AST 已漂移：" + relative)
    except (OSError, TypeError, ValueError, SyntaxError, StopIteration, RecursionError) as exc:
        result["gaps"].append("模板来源无法核验：" + type(exc).__name__)
    if not result["gaps"]:
        result.update(status="known", template_version=SOURCE_BASELINE)
    return result


class LegacyDisplayContext:
    """Process-local observation, not a JSON-supplied verified=True assertion."""

    __slots__ = ("_receipt", "_issuer")

    def __init__(self, receipt, *, _issuer=None):
        if _issuer is not _ISSUER:
            raise ValueError("显示上下文必须由 build_display_context 建立")
        self._receipt = _wire(receipt)
        self._issuer = _issuer

    @property
    def details(self):
        return json.loads(self._receipt)

    @property
    def status(self):
        return self.details["status"]


def _snapshot_cards(snapshot, content_identity, active_instances):
    if type(snapshot) is not dict or set(snapshot) != {"identity", "selected", "goals"}:
        raise ValueError("缺少独立三键 runtime snapshot")
    snapshot = deepcopy(snapshot)
    identity = snapshot["identity"]
    if (type(identity) is not dict or identity.get("schema") != "practice-content-identity/v1"
            or type(content_identity) is not dict or _wire(identity) != _wire(content_identity)):
        raise ValueError("当前内容身份与独立 snapshot 不符")
    selected = identity.pop("selected_sha256", None)
    if (type(selected) is not str or len(selected) != 64
            or selected != sha256(_wire(snapshot).encode("utf-8")).hexdigest()):
        raise ValueError("三键内容摘要无法核验")
    if (type(snapshot["selected"]) is not dict or type(snapshot["goals"]) is not list
            or type(snapshot["selected"].get("card_instances")) is not list
            or type(active_instances) is not list or not active_instances):
        raise ValueError("缺少独立活动卡实例映射")
    cards = {}
    for row in snapshot["selected"]["card_instances"]:
        if (type(row) is not dict or not _text(row.get("instance_id"))
                or not _text(row.get("card_id")) or row["instance_id"] in cards):
            raise ValueError("固定卡实例映射无效或重复")
        cards[row["instance_id"]] = row
    active = []
    for row in active_instances:
        if (type(row) is not dict or not _text(row.get("instance_id"))
                or not _text(row.get("card_id")) or row["instance_id"] in active):
            raise ValueError("活动卡实例映射无效或重复")
        pinned = cards.get(row["instance_id"])
        if pinned is None or pinned["card_id"] != row["card_id"]:
            raise ValueError("活动实例与固定内容冲突")
        active.append(row["instance_id"])
    return selected, cards, active


def _event_identity(head, selection, cards, active, source):
    if type(head) is not dict or not _text(head.get("title")) or not _text(head.get("source")):
        raise ValueError("缺少已核验事件标题或来源")
    standard = "legacy_card_candidate" in head
    tucker = "legacy_tucker_candidate" in head
    if standard == tucker:
        raise ValueError("事件缺少唯一队列身份元数据")
    ref = head["legacy_card_candidate" if standard else "legacy_tucker_candidate"]
    if type(ref) is not dict:
        raise ValueError("队列身份元数据无效")
    required = {"selection_sha256", "card_id", "instance_id", "event_id", "binding_id", "kind"}
    required |= {"template_index", "ordinal"} if standard else {"turn", "stage", "pre_action", "occurrence_key"}
    if set(ref) != required or any(not _text(ref.get(key)) for key in
                                  ("selection_sha256", "card_id", "instance_id", "event_id", "binding_id", "kind")):
        raise ValueError("队列身份字段缺失或无效")
    cid, iid, kind = ref["card_id"], ref["instance_id"], ref["kind"]
    if ref["selection_sha256"] != selection or iid not in active or cards[iid]["card_id"] != cid:
        raise ValueError("事件没有匹配当前内容的活动 owner/instance")
    row = cards[iid]
    ids, bindings = row.get("event_ids"), row.get("event_bindings")
    binding = "legacy.card." + cid
    if (type(ids) is not list or type(bindings) is not list or len(ids) != len(bindings)
            or any(not _text(value) for value in ids + bindings)
            or len(set(ids)) != len(ids) or ref["binding_id"] != binding
            or [event_id for event_id, bound in zip(ids, bindings) if bound == binding] != [ref["event_id"]]):
        raise ValueError("事件引用与固定 owner binding 冲突")
    slot = head.get("legacy_card_slot" if standard else "legacy_tucker_slot")
    if type(slot) is not int or slot != active.index(iid):
        raise ValueError("事件槽位与活动实例顺序冲突")
    if "pre_action_turn" in head and (type(head["pre_action_turn"]) is not int
                                      or not 1 <= head["pre_action_turn"] <= 78):
        raise ValueError("行动前回合元数据无效")
    if standard:
        ordinal = ref["ordinal"]
        if (cid not in source["template_indices"] or kind not in ("chain", "normal")
                or type(ordinal) is not int or ordinal < 0 or type(ref["template_index"]) is not int
                or ref["template_index"] != source["template_indices"][cid]
                or type(head.get("card_index")) is not int or head["card_index"] != ref["template_index"]):
            raise ValueError("卡片模板 typed key 无效")
        occurrence = f"legacy-card.v1:{cid}:{iid}:{ref['event_id']}:{kind}:{ordinal}"
        if head.get("random_event_id") != occurrence:
            raise ValueError("卡片 occurrence 与队列记录冲突")
        key = {"card_id": cid, "kind": kind, "ordinal": ordinal}
    else:
        stage, turn = ref["stage"], ref["turn"]
        if (cid != _TUCKER or kind not in ("guidance", "training", "unlock", "outing", "gift", "new_year")
                or type(turn) is not int or not 1 <= turn <= 78 or type(ref["pre_action"]) is not bool
                or ref["pre_action"] and kind != "guidance"):
            raise ValueError("塔可 typed kind/turn 无效")
        if kind in ("outing", "gift"):
            if type(stage) is not int or not 1 <= stage <= 5:
                raise ValueError("塔可外出 stage 无效")
            point = stage
        else:
            if stage is not None or kind == "new_year" and turn != 25:
                raise ValueError("塔可事件 stage/turn 冲突")
            point = turn if kind == "training" else 25 if kind == "new_year" else 0
        occurrence = f"tucker.v1:{iid}:{kind}:{point}"
        if ref["occurrence_key"] != occurrence:
            raise ValueError("塔可 occurrence 与队列记录冲突")
        if (("pre_action_turn" in head) is not ref["pre_action"]
                or kind == "new_year" and (head.get("kind") != "tucker_classic_new_year"
                    or type(head.get("tucker_slot")) is not int or head["tucker_slot"] != slot)):
            raise ValueError("塔可模板种类或队列元数据冲突")
        if ref["pre_action"] and (type(head.get("pre_action_turn")) is not int
                                  or head["pre_action_turn"] != turn):
            raise ValueError("塔可行动前回合元数据冲突")
        key = {"card_id": cid, "kind": kind}
        if kind == "outing":
            key["stage"] = stage
    return {"key": key, "family": "legacy" if standard else "tucker",
            "instance_id": iid, "occurrence_key": occurrence}


def _validate_classified_shape(head):
    choices = head.get("choices")
    automatic = head.get("automatic")
    if (head.get("_classified") is not True or type(automatic) is not bool
            or head.get("classification") != ("automatic" if automatic else "player_choice")
            or type(choices) is not list or not choices or automatic != (len(choices) == 1)):
        raise ValueError("缺少现有 classifier 的一致分类结果")
    for choice in choices:
        if type(choice) is not dict or not _text(choice.get("label")):
            raise ValueError("实际选项标签无效")
        if "outcomes" in choice:
            if (type(choice["outcomes"]) is not list or not choice["outcomes"]
                    or not _text(choice.get("outcome_kind"))):
                raise ValueError("实际随机结果分类无效")
            for outcome in choice["outcomes"]:
                if (type(outcome) is not dict or not _text(outcome.get("label"))
                        or "outcomes" in outcome):
                    raise ValueError("实际随机结果标签无效")
        labels = [outcome["label"] for outcome in choice.get("outcomes", [])]
        if len(set(labels)) != len(labels):
            raise ValueError("实际随机结果标签重复")
    if len({choice["label"] for choice in choices}) != len(choices):
        raise ValueError("实际选项标签重复")


def build_display_context(*, source_root, runtime_snapshot, content_identity,
                          active_instances, verified_head):
    """Caller-owned verifier + independent snapshots; unknown records list gaps.

The callback is a trusted integration dependency, NOT event-supplied code. Its
returned classification and queue validity are not reimplemented here. A valid
content digest proves snapshot consistency, not that it is the current runtime;
the caller must obtain all inputs together under its existing read boundary.
active_instances must already be runtime.detached(_require_card_instances()).
Pass a bound existing verifier, then project context.details["head"] in that
same boundary; do not fetch a second head or substitute an _event_view DTO.
"""
    source = verify_source_baseline(source_root)
    receipt = {"status": "unknown", "source": source, "gaps": list(source["gaps"])}
    if source["status"] != "known":
        return LegacyDisplayContext(receipt, _issuer=_ISSUER)
    try:
        selection, cards, active = _snapshot_cards(runtime_snapshot, content_identity, active_instances)
        if not callable(verified_head):
            raise ValueError("缺少调用方现有 verified_head 验证器")
        head = deepcopy(verified_head())
        _wire(head)
        identity = _event_identity(head, selection, cards, active, source)
        _validate_classified_shape(head)
        receipt.update(status="known", head=head, event_identity=identity,
                       selection_sha256=selection, baseline=SOURCE_BASELINE,
                       template_version=SOURCE_BASELINE)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        receipt["gaps"].append("可信显示上下文无法建立：" + str(exc))
    return LegacyDisplayContext(receipt, _issuer=_ISSUER)


def project_legacy_event(event, lexicon, *, context=None):
    """Project exact observed title/actual choices/outcomes, never effect values.

All original text, queue metadata, source and effects remain in detached details.
Indices follow the classified head, not the raw template. Unknown context or
any unmatched label makes the whole display unknown; no partial known claim.
event must be that context's complete verifier head, not the preview/empty-choice
_event_view DTO. The automatic/outcome roles are display facts, never buttons.
"""
    result = {"status": "unknown", "title": UNKNOWN, "classification": "unknown",
              "automatic": None, "choices": [], "details": {"original_event": deepcopy(event)}}
    try:
        if type(context) is not LegacyDisplayContext or context._issuer is not _ISSUER:
            raise ValueError("缺少独立核验的显示上下文")
        receipt = context.details
        result["details"]["context"] = {key: value for key, value in receipt.items() if key != "head"}
        if receipt["status"] != "known" or _wire(event) != _wire(receipt["head"]):
            raise ValueError("事件与独立观察不符或上下文未知；须保留完整实际选项及结果顺序")
        if type(lexicon) is not ZhCnLexicon:
            raise ValueError("缺少已验证中文词典")
        identity = receipt["event_identity"]
        key, family = identity["key"], identity["family"]
        ctx = {"verified": True, "baseline": receipt["baseline"],
               "template_version": receipt["template_version"], "owner_id": key["card_id"]}

        def lookup(kind, raw, extra=None):
            projected = lexicon.lookup(kind, dict(key, **(extra or {})), original=raw, context=ctx)
            if projected["status"] != "known" or type(projected["display"]) is not str:
                raise ValueError("固定词条未收录当前完整身份或原文：" + kind)
            return projected

        title = lookup("legacy_card_event" if family == "legacy" else "tucker_event", event["title"])
        translated = []
        for index, choice in enumerate(event["choices"]):
            raw = choice["label"]
            if event["automatic"] and "outcomes" in choice and raw == "自动结果":
                label = {"status": "known", "display": "自动结果",
                         "details": {"original": raw, "sources": ["events.py#classify_event"]}}
            elif family == "legacy":
                classified = lexicon.lookup("classified_choice", dict(key, raw_label=raw), original=raw, context=ctx)
                label = classified if classified["status"] == "known" else lookup("legacy_template_label", raw, {"raw_label": raw})
            else:
                kind = "tucker_choice" if key["kind"] == "guidance" else "tucker_template_label"
                label = lookup(kind, raw, {"raw_label": raw})
            row = {"choice_index": index, "label": label["display"],
                   "role": "automatic" if event["automatic"] else "player_choice",
                   "outcomes": [], "details": label["details"]}
            for outcome_index, outcome in enumerate(choice.get("outcomes", [])):
                raw_outcome = outcome["label"]
                projected = lookup("legacy_template_label" if family == "legacy" else "tucker_template_label",
                                   raw_outcome, {"raw_label": raw_outcome})
                row["outcomes"].append({"outcome_index": outcome_index, "label": projected["display"],
                                        "role": "outcome", "details": projected["details"]})
            if "outcomes" in choice:
                row["outcome_kind"] = choice["outcome_kind"]
            translated.append(row)
        result.update(status="known", title=title["display"], classification=event["classification"],
                      automatic=event["automatic"], choices=translated)
        result["details"]["title"] = title["details"]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        result["details"]["gap"] = str(exc)
    return result
