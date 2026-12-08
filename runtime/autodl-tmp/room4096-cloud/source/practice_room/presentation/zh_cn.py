"""Exact, display-only lookups against a caller-supplied lexicon container.

Callers must validate any identity hints themselves.  For ordinal-based legacy
entries they must also provide the verified source baseline and card owner in
``context``.  This module cannot establish that a payload belongs to a baseline.
Returned data is detached from both the lexicon and the caller's objects.
"""

from copy import deepcopy

SOURCE_BASELINE = "a2082475b07f329f39a73204be0a52e2a49e3082"
UNKNOWN = "名称未收录"
_MISSING = object()


def _key(kind, key):
    if not isinstance(kind, str) or not isinstance(key, dict) or not key:
        return None
    if any(not isinstance(k, str) or type(v) not in (str, int)
           for k, v in key.items()):
        return None
    # Include value type: bool, integers and textual ordinals are not equivalent.
    return kind, tuple(sorted((k, type(v).__name__, v) for k, v in key.items()))


def _valid_display(kind, display):
    if isinstance(display, str):
        return bool(display.strip())
    return (kind == "card" and isinstance(display, dict)
            and display.keys() == {"name", "title"}
            and all(isinstance(value, str) and value.strip()
                    for value in display.values()))


class ZhCnLexicon:
    """Index a decoded JSON container. Duplicate namespace/key pairs are errors."""

    def __init__(self, container):
        if (not isinstance(container, dict)
                or container.get("schema") != "island-zh-lexicon/v1"
                or container.get("baseline") != SOURCE_BASELINE
                or not isinstance(container.get("entries"), list)):
            raise ValueError("unsupported lexicon container")
        self._entries = {}
        for row in container["entries"]:
            if not isinstance(row, dict):
                raise ValueError("invalid lexicon entry")
            identity = _key(row.get("kind"), row.get("key"))
            if identity is None or identity in self._entries:
                raise ValueError("invalid or duplicate lexicon identity")
            if not all(field in row for field in
                       ("original", "zh_cn", "translation_type", "sources")):
                raise ValueError("incomplete lexicon entry")
            self._entries[identity] = deepcopy(row)

    def lookup(self, kind, key, *, original=_MISSING, context=None):
        """Return a detached display result; raw input appears only in details.

        ``original``, when supplied, must exactly equal the recorded original.
        ``context`` may contain verified owner_id/character_id hints. Any such
        hint must match a recorded identity and ``verified`` must be True.
        An ordinal key additionally requires context {verified: True,
        baseline: SOURCE_BASELINE, template_version: SOURCE_BASELINE,
        owner_id: <key card_id>}. A mismatched
        baseline, unverified hint, or unverifiable owner yields unknown.
        Roles are provenance text, never a declaration that a label is a choice.
        Explicit identity_status must be "resolved"; legacy rows may omit it.
        Missing/invalid display values remain unknown, with copied provenance.
        """
        result = {"status": "unknown", "display": UNKNOWN, "details": {}}
        if original is not _MISSING:
            result["details"]["original"] = deepcopy(original)
        identity = _key(kind, key)
        row = self._entries.get(identity) if identity is not None else None
        if row is None or (original is not _MISSING and original != row["original"]):
            return result
        if context is not None and not isinstance(context, dict):
            return result
        ctx = context or {}
        if "baseline" in ctx and ctx["baseline"] != SOURCE_BASELINE:
            return result
        if "template_version" in ctx and ctx["template_version"] != SOURCE_BASELINE:
            return result
        if "ordinal" in key:
            if (ctx.get("verified") is not True
                    or ctx.get("baseline") != SOURCE_BASELINE
                    or ctx.get("template_version") != SOURCE_BASELINE
                    or ctx.get("owner_id") != key.get("card_id")):
                return result
        expected = {"owner_id": row.get("owner_id"),
                    "character_id": row.get("character_id")}
        # Composite card identities are also authoritative owner hints.
        if expected["owner_id"] is None and "card_id" in key:
            expected["owner_id"] = key["card_id"]
        if kind == "story_choice":
            title = self._entries.get(_key("story_title", {"event_id": key["event_id"]}))
            if title is not None:
                expected["owner_id"] = title.get("owner_id")
        for field, value in expected.items():
            if field in ctx and (ctx.get("verified") is not True
                                 or value is None or ctx[field] != value):
                return result
        details = {field: deepcopy(row[field]) for field in
                   ("original", "translation_type", "official_status", "sources", "role", "note",
                    "identity_status", "unresolved_reason", "source_pages",
                    "source_row_traditional_names", "source_japanese_table_names")
                   if field in row}
        if (("identity_status" in row
             and (type(row["identity_status"]) is not str
                  or row["identity_status"] != "resolved"))
                or not _valid_display(kind, row["zh_cn"])):
            result["details"] = details
            return result
        return {"status": "known", "display": deepcopy(row["zh_cn"]), "details": details}
