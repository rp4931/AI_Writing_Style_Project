"""Aggregation and charts."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRICS = ["token_count", "unique_ratio", "mean_word_len", "question_marks", "sentiment", "ai_score"]


def aggregate(df: pd.DataFrame):
    cols = [c for c in METRICS if c in df.columns]
    by_yt = df.groupby(["year", "topic", "period"])[cols].mean().reset_index()
    by_yt.insert(3, "n_records", df.groupby(["year", "topic", "period"]).size().values)
    by_period = df.groupby(["period", "topic"])[cols].mean().reset_index()
    return by_yt, by_period


def charts(df: pd.DataFrame, by_yt: pd.DataFrame, sim: pd.DataFrame, out_dir):
    sns.set_theme(style="whitegrid")
    for m in [c for c in METRICS if c in by_yt.columns]:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.lineplot(data=by_yt, x="year", y=m, hue="topic", marker="o", ax=ax)
        ax.axvspan(2021.5, 2022.5, color="grey", alpha=0.15)  # excluded transition year
        ax.set_title(f"{m} by year (2022 excluded)")
        fig.tight_layout()
        fig.savefig(out_dir / f"trend_{m}.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(sim, cmap="viridis", ax=ax, xticklabels=True, yticklabels=True)
    ax.set_title("Cosine similarity of year-topic documents")
    fig.tight_layout()
    fig.savefig(out_dir / "similarity_heatmap.png", dpi=150)
    plt.close(fig)
