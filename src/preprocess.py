"""Cleaning: schema check -> drop missing -> parse UTC -> dedup -> clean text -> filter -> period.

Design notes
- Case and punctuation are kept in `text` (VADER uses them); `tokenize` lowercases for counting.
- The URL / whitespace handling follows the same idea as the RedditLens clean_text step
  (html.unescape, URL removal, control-character removal, whitespace collapse).
"""
import html
import re

import pandas as pd

from .schema import COLUMNS, MIN_TOKENS, period_of

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
REMOVED_MARKERS = {"[deleted]", "[removed]", "deleted", "removed"}


def clean_text(text) -> str:
    text = html.unescape(str(text))
    text = URL_RE.sub(" ", text)
    text = "".join(ch if ch.isprintable() else " " for ch in text)  # drops \n \t \r too
    return WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list:
    return TOKEN_RE.findall(str(text).lower().replace("’", "'"))


def preprocess(df: pd.DataFrame):
    """Return (clean_df, report_dict). Raises ValueError if the schema is wrong."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    report = {"rows_in": int(len(df))}
    df = df[COLUMNS].copy()

    df = df.dropna(subset=["post_id", "created_utc", "topic", "text"])
    df = df[df["text"].astype(str).str.strip().str.lower().isin(REMOVED_MARKERS) == False]  # noqa: E712
    report["after_drop_missing"] = int(len(df))

    ts = pd.to_datetime(df["created_utc"], unit="s", utc=True, errors="coerce")
    df = df.assign(created_utc=ts).dropna(subset=["created_utc"])
    report["after_parse_utc"] = int(len(df))

    df = df.drop_duplicates(subset="post_id", keep="first")
    report["after_dedup"] = int(len(df))

    df["text"] = df["text"].map(clean_text)
    df["tokens"] = df["text"].map(tokenize)
    df = df[df["tokens"].map(len) >= MIN_TOKENS]
    report["after_min_tokens"] = int(len(df))

    df["year"] = df["created_utc"].dt.year
    df["period"] = df["year"].map(period_of)
    df = df[df["period"].notna()]
    report["after_period_filter"] = int(len(df))

    return df.reset_index(drop=True), report
