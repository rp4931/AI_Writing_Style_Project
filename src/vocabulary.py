"""Unigram/bigram frequencies per 10,000 tokens for each period (top-N)."""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def top_terms(df: pd.DataFrame, ngram: int, top_n: int = 25) -> pd.DataFrame:
    rows = []
    for period, g in df.groupby("period"):
        vec = CountVectorizer(ngram_range=(ngram, ngram), stop_words="english", token_pattern=r"[a-z]+(?:'[a-z]+)*")
        counts = vec.fit_transform(g["text"].str.lower())
        total_tokens = int(g["token_count"].sum())
        freq = counts.sum(axis=0).A1
        terms = vec.get_feature_names_out()
        top = freq.argsort()[::-1][:top_n]
        for rank, i in enumerate(top, 1):
            rows.append({"period": period, "rank": rank, "term": terms[i], "count": int(freq[i]),
                         "per_10k_tokens": round(freq[i] / total_tokens * 10_000, 2)})
    return pd.DataFrame(rows)
