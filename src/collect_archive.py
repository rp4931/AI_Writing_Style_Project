"""Historical collector (2019-2021 and recent years) using the Arctic Shift public archive API.

Collects text posts and (optionally) comments, one checkpoint file per (kind, topic, year):
    data/raw/archive_posts_technology_2019.csv ...
Re-running SKIPS parts that already exist, so an interrupted run can simply be restarted.
Use --force to redo parts. Run ONE instance at a time (the archive rate-limits).

    python -m src.collect_archive --years 2019 --limit-per-cell 50   # small test
    python -m src.collect_archive                                     # full run
Check the archive's terms/removal policy and your instructor's data rules before using it.
"""
import argparse
import random
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import requests

from .collect_common import comment_to_record, to_record, write_rows

MAX_PAGES_PER_MONTH = 4


def _ts(year, month=1):
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp())


def _get(url, params, retries=4):
    """GET with back-off on rate limit / timeout. Returns a list of items, or None on failure."""
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 429 or (r.status_code == 422 and "imeout" in r.text):
            time.sleep(5 * (attempt + 1))
            continue
        if not r.ok:
            print(f"  skip window {params['subreddit']} after={params['after']}: HTTP {r.status_code} {r.text[:200]!r}")
            return None
        return r.json().get("data", [])
    print(f"  skip window {params['subreddit']} after={params['after']}: rate-limited/timeout")
    return None


def _convert(kind, it, cfg):
    s = cfg["sampling"]
    if kind == "posts":
        return to_record(it.get("id"), it.get("created_utc", 0), None, it.get("title"), it.get("selftext"),
                         "post_archive", s["min_text_chars"], s.get("min_body_chars", 0))
    return comment_to_record(it, "comment_archive", s.get("min_comment_chars", 100))


def _collect_window(cfg, kind, url, subreddit, after, end, need):
    """Page through [after, end) collecting up to `need` usable items."""
    arch = cfg["archive"]
    rows = []
    for _ in range(MAX_PAGES_PER_MONTH):
        items = _get(url, {"subreddit": subreddit, "after": after, "before": end, "sort": "asc",
                           "limit": arch["page_size"]})
        time.sleep(arch["sleep_seconds"])
        if not items:
            break
        rows.extend(r for r in (_convert(kind, it, cfg) for it in items) if r)
        if len(rows) >= need or len(items) < arch["page_size"]:
            break
        after = int(items[-1]["created_utc"]) + 1
    return rows[:need]


def fetch_cell(cfg, kind, subreddit, year, cap):
    """Up to `cap` usable items for one subreddit-year, spread over 12 monthly windows.

    Each month starts at a reproducible pseudo-random point (first 70% of the month) so samples do
    not all come from the first days; if that leaves too few items, the earlier part of the month
    fills the remainder.
    """
    arch = cfg["archive"]
    seed = cfg["sampling"].get("seed", 42)
    url = arch["base_url"] if kind == "posts" else arch["comments_url"]
    per_month = max(1, -(-cap // 12))
    got = []
    for month in range(1, 13):
        start = _ts(year, month)
        end = _ts(year + 1, 1) if month == 12 else _ts(year, month + 1)
        rng = random.Random(f"{seed}-{kind}-{subreddit}-{year}-{month}")
        mid = start + int(rng.random() * 0.7 * (end - start))
        rows = _collect_window(cfg, kind, url, subreddit, mid, end, per_month)
        if len(rows) < per_month and mid > start:
            rows += _collect_window(cfg, kind, url, subreddit, start, mid, per_month - len(rows))
        got.extend(rows)
    return got[:cap]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/collection.toml")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--years", nargs="*", type=int, help="subset of years (default: all)")
    ap.add_argument("--limit-per-cell", type=int, default=None, help="override cap for posts and comments")
    ap.add_argument("--no-comments", action="store_true")
    ap.add_argument("--only", choices=["posts", "comments"], help="collect just one kind")
    ap.add_argument("--force", action="store_true", help="redo parts that already exist")
    a = ap.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text())
    s = cfg["sampling"]
    years = a.years or cfg["years"]["earlier"] + cfg["years"]["later"]
    kinds = [("posts", a.limit_per_cell or s["posts_per_year_per_topic"])]
    if s.get("include_comments", False) and not a.no_comments:
        kinds.append(("comments", a.limit_per_cell or s["comments_per_year_per_topic"]))

    if a.only:
        kinds = [k for k in kinds if k[0] == a.only] or [(a.only, a.limit_per_cell or s["comments_per_year_per_topic"])]
    for topic, subs in cfg["topics"].items():
        for year in years:
            for kind, cap in kinds:
                part = Path(a.out) / f"archive_{kind}_{topic}_{year}.csv"
                if part.exists() and not a.force:
                    print(f"{kind} {topic} {year}: exists, skipping")
                    continue
                rows, seen = [], set()
                for sub in subs:
                    for rec in fetch_cell(cfg, kind, sub, year, max(1, cap // len(subs))):
                        rec["topic"] = topic
                        if rec["post_id"] not in seen:
                            seen.add(rec["post_id"])
                            rows.append(rec)
                write_rows(rows, part)
                print(f"{kind} {topic} {year}: {len(rows)} rows -> {part.name}")


if __name__ == "__main__":
    main()
