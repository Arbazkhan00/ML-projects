from __future__ import annotations

from typing import Dict

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    # NRCLex adds basic emotion tagging
    from nrclex import NRCLex  # type: ignore
except Exception:  # pragma: no cover
    NRCLex = None  # type: ignore

_analyzer = SentimentIntensityAnalyzer()


def _top_emotion(text: str) -> str:
    if not text or NRCLex is None:
        return "unknown"
    try:
        emo = NRCLex(text)
        if not emo.top_emotions:
            return "unknown"
        # top_emotions is list of tuples (emotion, score)
        return emo.top_emotions[0][0]
    except Exception:
        return "unknown"


def analyze_sentiment(text: str) -> Dict[str, float | str]:
    scores = _analyzer.polarity_scores(text or "")
    label = "neutral"
    if scores["compound"] >= 0.2:
        label = "positive"
    elif scores["compound"] <= -0.2:
        label = "negative"
    emotion = _top_emotion(text or "")
    return {**scores, "label": label, "emotion": emotion}
