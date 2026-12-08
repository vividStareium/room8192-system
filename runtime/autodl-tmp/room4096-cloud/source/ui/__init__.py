"""Assemble the practice page from a fixed set of local assets."""
import json
from pathlib import Path

_UI_DIR = Path(__file__).resolve().parent
# One classic script keeps the existing inline button handlers and CSP. The
# order defines shared helpers and panels before the page starts reconnecting.
_SCRIPTS = (
    "api.js",
    "format.js",
    "pending.js",
    "facilities.js",
    "presentation.js",
    "events.js",
    "records.js",
    "races.js",
    "skills.js",
    "training.js",
    "deck-picker.js",
    "advisor.js",
    "planning-advisor.js",
    "pool-advice.js",
    "deck-selector.js",
    "japan-cup.js",
    "page.js",
)
_SCRIPT_SLOT = "__PRACTICE_SCRIPT__"


def render_practice_page(token="__TOKEN__", *, user_cards=None):
    """Return the same page for both HTTP entry paths and offline fixtures."""
    template = (_UI_DIR / "index.html").read_text(encoding="utf-8")
    lexicon = json.loads((_UI_DIR.parent / "practice_room/presentation/zh_cn.json").read_text(encoding="utf-8"))
    entries = [row for row in lexicon["entries"] if row.get("kind") in (
        "story_title", "story_choice", "skill_source_key", "skill_numeric", "skill_content",
        "skill_numeric_source_name", "card")]
    if user_cards is not None:
        for row in user_cards:
            if row['card_id'].startswith('support-'):
                labels = {key: row['effective'][key] for key in ('name', 'title')}
                entries.append(dict(kind='card', key=dict(card_id=row['card_id']),
                                    original=labels, zh_cn=labels))
    # JSON is inside a classic script element: prevent HTML/script termination,
    # JavaScript line separators, and accidental replacement of the token marker.
    embedded = json.dumps(entries, ensure_ascii=True, separators=(",", ":"))
    for character in "<>&":
        embedded = embedded.replace(character, "\\u%04x" % ord(character))
    embedded = embedded.replace("__TOKEN__", "\\u005f_TOKEN__")
    from practice_room.presentation.tw_skills import build_tw_skill_map
    tw_embedded = json.dumps(build_tw_skill_map(), ensure_ascii=True, separators=(",", ":"))
    for character in "<>&":
        tw_embedded = tw_embedded.replace(character, "\\u%04x" % ord(character))
    tw_embedded = tw_embedded.replace("__TOKEN__", "\\u005f_TOKEN__")
    source = "\n".join((_UI_DIR / name).read_text(encoding="utf-8") for name in _SCRIPTS)
    source = source.replace("__STORY_LEXICON__", embedded, 1)
    source = source.replace("__TW_SKILL_NAMES__", tw_embedded, 1)
    template = template.replace("__TOKEN__", token)
    return template.replace(_SCRIPT_SLOT, source.rstrip("\n"), 1).replace("__TOKEN__", token, 1)
