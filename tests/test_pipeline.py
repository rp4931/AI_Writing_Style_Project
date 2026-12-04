"""Tests run offline: sentiment and detector are stubbed (no VADER / PyTorch needed)."""
import pandas as pd
import pytest

from src import preprocess, similarity
from src.collect_common import to_record
from src.generate_demo_data import generate
from src.pipeline import run


def test_generator_is_deterministic_and_sized():
    a, b = generate(), generate()
    assert a.equals(b)
    assert len(a) == 210
    assert set(a["topic"]) == {"technology", "education", "hobbies"}


def test_preprocess_cleans_and_filters():
    df = generate().head(5).copy()
    df.loc[0, "text"] = "Check https://example.com now\n\nthis   is   fine"
    df.loc[1, "text"] = "hi"  # too short
    df.loc[2, "post_id"] = df.loc[3, "post_id"]  # duplicate id
    clean, rep = preprocess.preprocess(df)
    assert "http" not in clean.loc[0, "text"] and "\n" not in clean.loc[0, "text"]
    assert len(clean) == 3 and rep["rows_in"] == 5


def test_2022_is_excluded():
    df = generate().head(3).copy()
    df["created_utc"] = 1654041600  # 2022-06-01
    clean, _ = preprocess.preprocess(df)
    assert clean.empty


def test_missing_column_raises():
    with pytest.raises(ValueError):
        preprocess.preprocess(pd.DataFrame({"post_id": [1]}))


def test_to_record_drops_removed_and_short():
    assert to_record("a", 1, "t", "Title here that is long enough to pass the filter", "[removed]", "x")["text"].startswith("Title")
    assert to_record("a", 1, "t", "short", "", "x") is None


def test_similarity_summary_has_35_splits():
    clean, _ = preprocess.preprocess(generate())
    from src.features import style_features
    sim = similarity.similarity_matrix(similarity.build_documents(style_features(clean)))
    s = similarity.similarity_summary(sim)
    assert sim.shape == (21, 21) and s["n_splits"] == 35 and 0 <= s["permutation_p"] <= 1


def test_end_to_end_with_stubs(tmp_path):
    src = tmp_path / "in.csv"
    generate().to_csv(src, index=False)
    out = tmp_path / "out"
    df, by_yt, _ = run(src, out, sentiment_fn=lambda t: [0.1] * len(t), ai_fn=lambda t: [0.2] * len(t))
    assert {"sentiment", "ai_score"} <= set(df.columns)
    for f in ["clean_records.csv", "metrics_by_year_topic.csv", "period_summary.csv", "top_unigrams.csv",
              "top_bigrams.csv", "similarity_matrix.csv", "similarity_summary.json", "run_metadata.json",
              "similarity_heatmap.png", "trend_ai_score.png"]:
        assert (out / f).exists(), f
    assert len(by_yt) == 21


def test_body_filter_drops_headline_only_posts():
    assert to_record("a", 1, "t", "A long enough headline for the title filter to pass", "", "x", min_body_chars=150) is None
    assert to_record("a", 1, "t", "Title of a real text post here", "x" * 200, "x", min_body_chars=150) is not None


def test_comment_filter():
    from src.collect_common import comment_to_record
    ok = {"id": "x1", "body": "word " * 40, "created_utc": 5, "author": "someone"}
    assert comment_to_record(ok)["post_id"] == "c_x1"
    assert comment_to_record({**ok, "author": "AutoModerator"}) is None
    assert comment_to_record({**ok, "body": "[removed]"}) is None
    assert comment_to_record({**ok, "body": "too short"}) is None


def test_effect_table_runs_and_detects_length_signal(tmp_path):
    from src import analysis, features
    clean, _ = preprocess.preprocess(generate())
    df = features.style_features(clean)
    res = analysis.effect_table(df, n_boot=50)
    assert {"all", "technology"} <= set(res["scope"])
    assert {"diff", "adj_diff", "cohens_d", "ci_excludes_zero"} <= set(res.columns)
    assert res["diff_ci_low"].le(res["diff_ci_high"]).all()


def test_data_report_builds(tmp_path):
    from src import data_report
    src = tmp_path / "in.csv"
    generate().to_csv(src, index=False)
    run(src, tmp_path / "o", skip_sentiment=True, skip_ai=True)
    text = data_report.build(tmp_path / "o")
    assert "Cleaning funnel" in text and "Records per year and topic" in text
