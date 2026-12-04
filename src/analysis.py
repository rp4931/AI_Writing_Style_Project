"""Earlier-vs-later effect sizes with bootstrap CIs, plus a length-adjusted estimate.

Run on saved pipeline output (no GPU needed):
    python -m src.analysis --input outputs_reddit/clean_records.csv --out outputs_reddit

For each scope (all topics pooled, then each topic) and each metric:
  diff       later mean - earlier mean, with a 95% bootstrap CI (records resampled)
  cohens_d   diff / pooled SD
  adj_diff   the same difference after controlling for log(token_count) (and topic when pooled),
             so a trend can't be explained by post length alone
ai_score_p95 compares the 95th percentile (the upper tail) instead of the mean.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import TOPICS

METRICS = ["token_count", "unique_ratio", "mean_word_len", "question_marks", "sentiment", "ai_score"]


def _design(sub, metric, scope):
    cols = [np.ones(len(sub)), (sub["period"] == "later").to_numpy(float)]
    if metric != "token_count":
        cols.append(np.log(sub["token_count"].to_numpy(float).clip(min=1)))
    if scope == "all":
        for t in TOPICS[1:]:
            cols.append((sub["topic"] == t).to_numpy(float))
    return np.column_stack(cols)


def _later_coef(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0][1]


def effect_table(df, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for scope in ["all"] + TOPICS:
        sub = df if scope == "all" else df[df["topic"] == scope]
        sub = sub.reset_index(drop=True)
        is_later = (sub["period"] == "later").to_numpy()
        if is_later.all() or not is_later.any():
            continue
        for metric in [m for m in METRICS if m in sub.columns] + (["ai_score_p95"] if "ai_score" in sub.columns else []):
            tail = metric == "ai_score_p95"
            y = sub["ai_score" if tail else metric].to_numpy(float)
            stat = (lambda v: np.quantile(v, 0.95)) if tail else np.mean
            e, l = y[~is_later], y[is_later]
            diff = stat(l) - stat(e)
            pooled = np.sqrt(((len(e) - 1) * e.var(ddof=1) + (len(l) - 1) * l.var(ddof=1)) / (len(e) + len(l) - 2))
            X = None if tail else _design(sub, metric, scope)
            adj = None if tail else _later_coef(X, y)
            boots, adj_boots = [], []
            n = len(sub)
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)
                lb = is_later[idx]
                if lb.all() or not lb.any():
                    continue
                yb = y[idx]
                boots.append(stat(yb[lb]) - stat(yb[~lb]))
                if not tail:
                    adj_boots.append(_later_coef(X[idx], yb))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            alo, ahi = np.percentile(adj_boots, [2.5, 97.5]) if adj_boots else (np.nan, np.nan)
            rows.append({"scope": scope, "metric": metric, "n_earlier": int((~is_later).sum()),
                         "n_later": int(is_later.sum()), "earlier": stat(e), "later": stat(l), "diff": diff,
                         "diff_ci_low": lo, "diff_ci_high": hi, "cohens_d": diff / pooled if pooled else np.nan,
                         "adj_diff": adj if adj is not None else np.nan, "adj_ci_low": alo, "adj_ci_high": ahi,
                         "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="clean_records.csv from a pipeline run")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    df = pd.read_csv(a.input)
    res = effect_table(df, a.n_boot)
    out = Path(a.out) / "effect_sizes.csv"
    res.round(4).to_csv(out, index=False)
    print(res[res.scope == "all"][["metric", "earlier", "later", "diff", "diff_ci_low", "diff_ci_high",
                                   "adj_diff", "adj_ci_low", "adj_ci_high"]].round(4).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
