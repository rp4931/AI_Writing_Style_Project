"""Deterministic synthetic dataset (210 records = 30 per year x 7 years) for testing the pipeline.

The text is template-generated, NOT real Reddit data; results on it mean nothing scientifically.
Later years get slightly longer, more formal sentences so the pipeline has a signal to find.
"""
import argparse
import random
from datetime import datetime, timezone

import pandas as pd

from .schema import ALL_YEARS, COLUMNS, TOPICS

WORDS = {
    "technology": ["laptop", "battery", "software", "update", "phone", "chip", "camera", "network", "app", "memory"],
    "education": ["course", "exam", "professor", "lecture", "campus", "grade", "essay", "student", "study", "degree"],
    "hobbies": ["garden", "guitar", "camera", "hiking", "recipe", "painting", "bike", "puzzle", "fishing", "knitting"],
}
CASUAL = ["honestly", "lol", "kinda", "tbh", "my {w} is acting weird", "anyone else dealing with {w} stuff?",
          "just bought a new {w} and it rocks", "idk what to do about my {w}"]
FORMAL = ["Overall, the {w} offers a comprehensive and robust experience.",
          "It is worth noting that the {w} delivers meaningful improvements.",
          "Furthermore, a thoughtful approach to the {w} can be quite rewarding.",
          "In conclusion, the {w} provides a nuanced balance of value and quality."]


def generate(seed=42, per_year=30):
    rng = random.Random(seed)
    rows, n = [], 0
    for year in ALL_YEARS:
        for i in range(per_year):
            topic = TOPICS[i % 3]
            w = rng.choice(WORDS[topic])
            formal_p = 0.1 if year <= 2021 else 0.15 + 0.15 * (year - 2023)
            parts = [rng.choice(FORMAL if rng.random() < formal_p else CASUAL).format(w=w) for _ in range(rng.randint(2, 4))]
            ts = int(datetime(year, rng.randint(1, 12), rng.randint(1, 28), tzinfo=timezone.utc).timestamp())
            rows.append({"post_id": f"demo_{n:05d}", "created_utc": ts, "platform": "reddit", "topic": topic,
                         "text": " ".join(parts), "source_type": "synthetic"})
            n += 1
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample_synthetic.csv")
    a = ap.parse_args()
    generate().to_csv(a.out, index=False)
    print("wrote", a.out)
