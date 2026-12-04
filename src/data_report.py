"""Write a data summary (markdown) for the submission from a finished pipeline run.

    python -m src.data_report --run outputs_final --out docs/data_summary.md
Uses clean_records.csv and run_metadata.json. No usernames exist in the data; samples are truncated.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def build(run_dir) -> str:
    run = Path(run_dir)
    df = pd.read_csv(run / "clean_records.csv")
    meta = json.loads((run / "run_metadata.json").read_text())
    out = ["# Data summary", "",
           f"Generated from `{run}` (run {meta['run_utc']}). Source file: `{meta['input']}`.", "",
           f"**Total cleaned records:** {len(df):,}  |  **Years:** {df.year.min()}–{df.year.max()} (2022 excluded)", "",
           "## Cleaning funnel", "", _md(pd.DataFrame(list(meta["preprocessing"].items()), columns=["step", "rows"])), "",
           "## Records per year and topic", "",
           _md(df.pivot_table(index="year", columns="topic", values="post_id", aggfunc="count", margins=True).fillna(0).astype(int).reset_index()), ""]
    if "source_type" in df.columns:
        out += ["## Records per period and source type", "",
                _md(df.pivot_table(index="period", columns="source_type", values="post_id", aggfunc="count", margins=True).fillna(0).astype(int).reset_index()), ""]
    out += ["## Text length (tokens)", "",
            _md(df.groupby("period")["token_count"].describe()[["count", "mean", "50%", "min", "max"]].round(1).reset_index()), "",
            "## Sample records (truncated to 200 characters)", ""]
    for period, g in df.groupby("period"):
        for r in g.sample(min(3, len(g)), random_state=0).itertuples():
            out.append(f"- **{period} / {r.topic} / {r.year}:** {str(r.text)[:200]!r}")
    out += ["", "## Notes and limitations", "",
            "- Source: Arctic Shift public Reddit archive; subreddits chosen per topic in `config/collection.toml`.",
            "- Only text posts with a 150+ character body and comments with 100+ characters are kept.",
            "- No usernames are stored. Deleted/removed items and bot comments are dropped.",
            "- Per-month sampling starts at a seeded random point, so results are reproducible.",
            "- Archive coverage and later Reddit-side removals may make older years incomplete."]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="docs/data_summary.md")
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(build(a.run), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
