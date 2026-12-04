# Social Media Writing Style Evolution (Reddit, 2019–2021 vs 2023–2026)

DSCI 601 capstone, RIT, Fall 2026. Pipeline implementing the Architecture and Approach write-ups.

## Quick start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m src.generate_demo_data
python -m pytest -q
python -m src.pipeline --input data/sample_synthetic.csv --out outputs --device cuda
```

No GPU/VADER yet? Add `--skip-sentiment --skip-ai`.

## Real data

```powershell
copy .env.example .env          # then fill in your own Reddit credentials
python -m src.collect_archive --years 2019 --limit-per-cell 50   # small test first
python -m src.collect_archive                                     # full historical run
python -m src.collect_reddit                                      # recent posts (official API)
python -m src.merge_raw
python -m src.pipeline --input data/processed/reddit_posts.csv --out outputs_reddit --device cuda
```

## Layout

| Path | Purpose |
|---|---|
| `config/collection.toml` | subreddits per topic, years, caps (placeholders, confirm) |
| `src/collect_reddit.py` | official API (PRAW), recent posts only |
| `src/collect_archive.py` | historical posts (needed for 2019–2021) |
| `src/preprocess.py` | cleaning, dedup, tokenizer, period assignment |
| `src/features.py`, `sentiment.py`, `ai_score.py` | style metrics, VADER, detector score |
| `src/vocabulary.py`, `similarity.py`, `report.py` | terms, TF-IDF similarity + permutation check, charts |
| `src/pipeline.py` | end-to-end run |
| `tests/` | offline tests (sentiment/detector stubbed) |

## Status

Done: all modules above; 7 tests pass; demo pipeline runs end to end on the synthetic set.
Not yet run: VADER, the RoBERTa detector, PRAW and archive collectors (no packages/network in the build sandbox).
Open: see "Setup required" in the hand-off notes (credentials, historical source, subreddit choice, detector revision hash).

Reddit credentials must only live in `.env` (git-ignored). Synthetic data is for testing only.
