"""Per-record style features."""
import pandas as pd


def style_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    n = out["tokens"].map(len)
    out["token_count"] = n
    out["unique_ratio"] = out["tokens"].map(lambda t: len(set(t)) / len(t) if t else 0.0)
    out["mean_word_len"] = out["tokens"].map(lambda t: sum(map(len, t)) / len(t) if t else 0.0)
    out["question_marks"] = out["text"].str.count(r"\?")
    return out
