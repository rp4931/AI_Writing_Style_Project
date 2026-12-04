"""Shared constants: the six-column schema, topics, and period definitions."""

COLUMNS = ["post_id", "created_utc", "platform", "topic", "text", "source_type"]
TOPICS = ["technology", "education", "hobbies"]

EARLIER_YEARS = (2019, 2020, 2021)
LATER_YEARS = (2023, 2024, 2025, 2026)  # 2022 is excluded as a transition year
EXCLUDED_YEARS = (2022,)
ALL_YEARS = EARLIER_YEARS + LATER_YEARS

MIN_TOKENS = 3  # records with fewer alphabetic tokens are dropped


def period_of(year: int):
    """Return 'earlier', 'later', or None (excluded / out of range)."""
    if year in EARLIER_YEARS:
        return "earlier"
    if year in LATER_YEARS:
        return "later"
    return None
