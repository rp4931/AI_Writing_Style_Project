# Project Plan and Status (as of 2026-11-23)

Question: has writing style on Reddit changed between 2019–2021 and 2023–2026 (2022 excluded), and is any change consistent with growing AI-generated or AI-influenced text?

NOTE: the timeline below is a PROPOSAL. Month windows are my estimates for a two-semester project (DSCI 601 in Fall 2026, continuing in Spring 2027). Replace them with your real course deadlines.

## Part 1. Problem definition and design — DONE
- Project proposal, related work, architecture write-up, approach write-up.

## Part 2. Data collection — PARTLY DONE
- Done: Arctic Shift collector with body-text filter, retries, checkpointing; 9,806 text posts collected (7 years x 3 topics, 321–498 per cell).
- Not done: comments (collector written and unit-tested, but never run on the live archive); random sampling inside each month (currently the earliest posts of each month are taken); sampling check across more subreddits.
- Data-use note to write: archive source, terms, no usernames stored.

## Part 3. Baseline pipeline — DONE
- Cleaning, style features, VADER sentiment, RoBERTa AI score (revision pinned), term counts, TF-IDF similarity with 35-split permutation check, charts, run metadata. 10 tests pass.
- First real run complete (outputs_reddit/).

## Part 4. Statistical analysis — IN PROGRESS
- Done: effect sizes with bootstrap 95% CIs and a length-adjusted estimate (src/analysis.py).
- Next: read results per topic; decide which findings are robust; multiple-comparison caution (6 metrics x 4 scopes).

## Part 5. Validating the AI-score measurement — NOT STARTED (most important open risk)
The first run shows AI scores of 0.003–0.038 in every year, including pre-ChatGPT years. Before interpreting any trend we must show the detector works on this kind of text.
- Positive control: build a labelled set of known AI-written Reddit-style posts and check the detector scores them high.
- Negative control: 2019–2021 posts (already in place).
- Sensitivity: repeat with a second detector or a simple stylometric proxy; report disagreement.
- If the detector does not work on modern LLM text, say so and lean on the style and vocabulary results.

## Part 6. Robustness and extensions — NOT STARTED
- Posts vs comments; removing the month-start sampling bias; excluding one subreddit at a time; length-matched subsamples.
- Vocabulary shifts: terms rising or falling between periods (top unigrams/bigrams already produced).

## Part 7. Writing and presentation — NOT STARTED
- Results and discussion, limitations (detector validity, subreddit choice, moderator removal of AI content, archive coverage), final report, presentation.

## Proposed timeline
| When (approx.) | Work |
|---|---|
| Now to end of Fall term | Run comments collection; read effect sizes; draft Fall deliverable from Parts 1–4 (check what 601 requires) |
| Jan 2027 | Random within-month sampling and recollection; start Part 5 positive-control set |
| Feb 2027 | Finish Part 5; second detector or proxy |
| Mar 2027 | Part 6 robustness and vocabulary analysis |
| Apr 2027 | Freeze results; write report and figures |
| May 2027 | Presentation, final submission, code clean-up |

## Risks
1. Detector may not detect modern AI text (Part 5 addresses).
2. Topic dominates similarity; period effect is small (p ~ 0.057 in first run).
3. Sampling bias (earliest posts each month; 3 subreddits per topic) limits generalization.
4. Archive availability and Reddit-side removals: keep raw data backed up.
