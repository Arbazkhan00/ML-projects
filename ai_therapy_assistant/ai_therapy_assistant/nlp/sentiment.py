from __future__ import annotations

from typing import Dict

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> Dict[str, float | str]:
    scores = _analyzer.polarity_scores(text or "")
    label = "neutral"
    if scores["compound"] >= 0.2:
        label = "positive"
    elif scores["compound"] <= -0.2:
        label = "negative"
    return {**scores, "label": label}
