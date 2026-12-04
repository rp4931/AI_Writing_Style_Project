"""Shared helpers for both collectors: map a raw submission to the six-column schema."""
import csv
from pathlib import Path

from .schema import COLUMNS

BAD_TEXT = {"", "[deleted]", "[removed]"}


def to_record(post_id, created_utc, topic, title, selftext, source_type, min_chars=40, min_body_chars=0):
    """Return a schema row, or None if the item is deleted/removed/too short. No usernames kept."""
    title = (title or "").strip()
    body = (selftext or "").strip()
    if body in BAD_TEXT:
        body = ""
    if len(body) < min_body_chars:  # link posts / headline-only posts are not the author's own writing
        return None
    text = f"{title}. {body}".strip(". ").strip() if body else title
    if len(text) < min_chars:
        return None
    return {"post_id": post_id, "created_utc": int(created_utc), "platform": "reddit",
            "topic": topic, "text": text, "source_type": source_type}


def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


BOT_AUTHORS = {"AutoModerator"}


def comment_to_record(item, source_type="comment_archive", min_chars=100):
    """Map an archive comment to a schema row (topic is set by the caller). Authors are never stored."""
    body = (item.get("body") or "").strip()
    if body in BAD_TEXT or len(body) < min_chars:
        return None
    if item.get("author") in BOT_AUTHORS or body.lower().startswith("i am a bot"):
        return None
    return {"post_id": f"c_{item.get('id')}", "created_utc": int(item.get("created_utc", 0)),
            "platform": "reddit", "topic": None, "text": body, "source_type": source_type}
