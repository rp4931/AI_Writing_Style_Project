"""Merge all CSVs in data/raw into one input file (dedup by post_id).

    python -m src.merge_raw --raw data/raw --out data/processed/reddit_posts.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from .schema import COLUMNS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/reddit_posts.csv")
    a = ap.parse_args(argv)
    files = sorted(Path(a.raw).glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV files in {a.raw}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)[COLUMNS]
    df = df.drop_duplicates("post_id")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(files)} files -> {len(df)} unique rows -> {a.out}")


if __name__ == "__main__":
    main()
