"""VADER compound sentiment (-1..1). Imported lazily so tests run without the package."""


def vader_scores(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    return [analyzer.polarity_scores(t)["compound"] for t in texts]
