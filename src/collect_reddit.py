"""Official Reddit API collector (PRAW) - recent posts only.

Reddit listings stop at ~1,000 items, so this covers only the most recent weeks per subreddit.
Use it for the latest part of the later period; use collect_archive.py for historical years.

Credentials come from environment variables (see .env.example). NEVER commit real credentials.
    python -m src.collect_reddit --config config/collection.toml --out data/raw
"""
import argparse
import os
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from .collect_common import to_record, write_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/collection.toml")
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args(argv)

    import praw  # lazy import
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    cfg = tomllib.loads(Path(a.config).read_text())
    reddit = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"],
                         client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                         user_agent=os.environ["REDDIT_USER_AGENT"])
    reddit.read_only = True

    rows, seen = [], set()
    min_chars = cfg["sampling"]["min_text_chars"]
    for topic, subs in cfg["topics"].items():
        for sub in subs:
            for s in reddit.subreddit(sub).new(limit=cfg["reddit_api"]["listing_limit"]):
                rec = to_record(s.id, s.created_utc, topic, s.title, s.selftext, "post_api", min_chars,
                                cfg["sampling"].get("min_body_chars", 0))
                if rec and rec["post_id"] not in seen:
                    seen.add(rec["post_id"])
                    rows.append(rec)
            print(f"{topic}/{sub}: running total {len(rows)}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = Path(a.out) / f"reddit_api_{stamp}.csv"
    write_rows(rows, out)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
