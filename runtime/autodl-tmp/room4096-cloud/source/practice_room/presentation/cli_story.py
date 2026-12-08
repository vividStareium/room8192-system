"""Exact, display-only projection for the six current content stories."""

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from .zh_cn import UNKNOWN, ZhCnLexicon


_TITLE_PREFIX = "【资料事件】"
_OWNER_KIND = "character"
_OWNER_ID = "chrono-genesis-historian-stories-v1"
_CONTENT_VERSION = "island-practice-unified-v1"
_CHOICE_IDS = ("continue",)
_STORY_IDS = (
    "chrono-story-gate-scroll-v1",
    "chrono-story-history-star-v1",
    "chrono-story-dream-vote-v1",
    "chrono-story-mastered-path-v1",
    "chrono-story-lost-ring-v1",
    "chrono-story-strongest-tiara-generation-v1",
)
CLI_STORY_EVENT_IDS = _STORY_IDS


@lru_cache(maxsize=1)
def load_cli_story_lexicon():
    """Read only the accepted presentation dictionary beside this module."""
    path = Path(__file__).with_name("zh_cn.json")
    try:
        container = json.loads(path.read_text(encoding="utf-8"))
        return ZhCnLexicon(container)
    except (OSError, TypeError, ValueError):
        return None


def _raw_details(event):
    if type(event) is not dict:
        return {"title": None, "choices": []}
    choices = event.get("choices")
    labels = []
    if type(choices) is list:
        for choice in choices:
            label = choice.get("label") if type(choice) is dict else None
            labels.append(deepcopy(label) if type(label) is str else None)
    title = event.get("title")
    return {
        "title": deepcopy(title) if type(title) is str else None,
        "choices": labels,
    }


def _unknown(details):
    return {
        "status": "unknown",
        "title": UNKNOWN,
        "choices": [UNKNOWN for _ in details["choices"]],
        "details": deepcopy(details),
    }


def project_cli_story(event, lexicon):
    """Return detached labels only when the full event identity matches.

    ``lexicon`` may be a caller-supplied decoded container or an already
    constructed :class:`ZhCnLexicon`. No event, choice, effect, or RNG state is
    changed by this projection.
    """
    details = _raw_details(event)
    if type(event) is not dict:
        return _unknown(details)
    event_id = event.get("event_id")
    if event_id not in _STORY_IDS:
        return _unknown(details)

    choices = event.get("choices")
    choice_ids = event.get("event_choice_ids")
    owner_id = event.get("event_owner_id")
    original_title = details["title"]
    if (type(event.get("kind")) is not str
            or event["kind"] != "content_effect_v1"
            or event.get("automatic") is not False
            or event.get("event_content_version") != _CONTENT_VERSION
            or event.get("event_owner_kind") != _OWNER_KIND
            or owner_id != _OWNER_ID
            or type(choice_ids) is not list or choice_ids != list(_CHOICE_IDS)
            or type(choices) is not list or len(choices) != len(_CHOICE_IDS)
            or type(original_title) is not str
            or not original_title.startswith(_TITLE_PREFIX)):
        return _unknown(details)

    if isinstance(lexicon, dict):
        try:
            lexicon = ZhCnLexicon(lexicon)
        except (TypeError, ValueError):
            return _unknown(details)
    if not isinstance(lexicon, ZhCnLexicon):
        return _unknown(details)

    context = {"verified": True, "owner_id": owner_id}
    title_original = original_title[len(_TITLE_PREFIX):]
    title = lexicon.lookup(
        "story_title", {"event_id": event_id},
        original=title_original, context=context,
    )
    if title.get("status") != "known":
        return _unknown(details)

    projected_choices = []
    for choice_id, choice in zip(_CHOICE_IDS, choices):
        if type(choice) is not dict or type(choice.get("label")) is not str:
            return _unknown(details)
        label = lexicon.lookup(
            "story_choice", {"event_id": event_id, "choice_id": choice_id},
            original=choice["label"], context=context,
        )
        if label.get("status") != "known":
            return _unknown(details)
        projected_choices.append(deepcopy(label["display"]))

    return {
        "status": "known",
        "title": _TITLE_PREFIX + deepcopy(title["display"]),
        "choices": projected_choices,
        "details": deepcopy(details),
    }
