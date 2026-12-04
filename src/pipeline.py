"""End-to-end batch pipeline.

python -m src.pipeline --input data/sample_synthetic.csv --out outputs --device cuda
Use --skip-sentiment / --skip-ai to run on a machine without those packages.
"""
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import analysis, features, preprocess, report, similarity, vocabulary


def run(input_csv, out_dir, device="cuda", skip_sentiment=False, skip_ai=False,
        sentiment_fn=None, ai_fn=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_csv)
    df, prep_report = preprocess.preprocess(raw)
    df = features.style_features(df)

    if not skip_sentiment:
        if sentiment_fn is None:
            from .sentiment import vader_scores as sentiment_fn
        df["sentiment"] = sentiment_fn(df["text"].tolist())
    if not skip_ai:
        if ai_fn is None:
            from .ai_score import detector_scores as ai_fn
            scores = ai_fn(df["text"].tolist(), device=device)
        else:
            scores = ai_fn(df["text"].tolist())
        df["ai_score"] = scores

    by_yt, by_period = report.aggregate(df)
    docs = similarity.build_documents(df)
    sim = similarity.similarity_matrix(docs)
    sim_summary = similarity.similarity_summary(sim)

    df.drop(columns=["tokens"]).to_csv(out / "clean_records.csv", index=False)
    by_yt.to_csv(out / "metrics_by_year_topic.csv", index=False)
    by_period.to_csv(out / "period_summary.csv", index=False)
    vocabulary.top_terms(df, 1).to_csv(out / "top_unigrams.csv", index=False)
    vocabulary.top_terms(df, 2).to_csv(out / "top_bigrams.csv", index=False)
    analysis.effect_table(df).round(4).to_csv(out / "effect_sizes.csv", index=False)
    sim.to_csv(out / "similarity_matrix.csv")
    (out / "similarity_summary.json").write_text(json.dumps(sim_summary, indent=2))
    report.charts(df, by_yt, sim, out)

    meta = {"run_utc": datetime.now(timezone.utc).isoformat(), "input": str(input_csv),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "preprocessing": prep_report, "skipped": {"sentiment": skip_sentiment, "ai": skip_ai}}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    return df, by_yt, sim_summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--skip-sentiment", action="store_true")
    ap.add_argument("--skip-ai", action="store_true")
    a = ap.parse_args(argv)
    run(a.input, a.out, a.device, a.skip_sentiment, a.skip_ai)
    print(f"Done. Outputs in {a.out}/")


if __name__ == "__main__":
    main()
