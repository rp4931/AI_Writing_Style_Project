"""Group similarity: TF-IDF on year-topic documents, cosine matrix, within vs between period.

Statistic: mean within-period similarity divided by mean between-period similarity, averaged
over topics. Check: re-assign year labels in all C(7,3)=35 ways (3 'earlier' years, 4 'later')
and see where the real split ranks.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema import ALL_YEARS, EARLIER_YEARS, TOPICS


def build_documents(df: pd.DataFrame) -> pd.DataFrame:
    docs = df.groupby(["year", "topic"])["text"].apply(lambda s: " ".join(s.str.lower())).reset_index()
    docs["label"] = docs["year"].astype(str) + "_" + docs["topic"]
    return docs


def similarity_matrix(docs: pd.DataFrame) -> pd.DataFrame:
    tfidf = TfidfVectorizer(stop_words="english", token_pattern=r"[a-z]+(?:'[a-z]+)*")
    m = cosine_similarity(tfidf.fit_transform(docs["text"]))
    return pd.DataFrame(m, index=docs["label"], columns=docs["label"])


def _ratio(sim: pd.DataFrame, topic: str, earlier) -> float:
    years = [y for y in ALL_YEARS if f"{y}_{topic}" in sim.index]
    e = [y for y in years if y in earlier]
    l = [y for y in years if y not in earlier]
    within, between = [], []
    for a, b in combinations(years, 2):
        v = sim.loc[f"{a}_{topic}", f"{b}_{topic}"]
        (within if (a in e) == (b in e) else between).append(v)
    if not within or not between:
        return float("nan")
    return float(np.mean(within) / np.mean(between))


def _stat(sim, earlier) -> float:
    vals = [_ratio(sim, t, earlier) for t in TOPICS]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def similarity_summary(sim: pd.DataFrame) -> dict:
    per_topic = {t: _ratio(sim, t, EARLIER_YEARS) for t in TOPICS}
    observed = _stat(sim, EARLIER_YEARS)
    splits = [set(c) for c in combinations(ALL_YEARS, len(EARLIER_YEARS))]
    null = [_stat(sim, s) for s in splits]
    valid = [v for v in null if not np.isnan(v)]
    p = float(np.mean([v >= observed for v in valid])) if valid and not np.isnan(observed) else float("nan")
    return {"within_between_ratio_by_topic": per_topic, "observed_mean_ratio": observed,
            "n_splits": len(splits), "permutation_p": p}
