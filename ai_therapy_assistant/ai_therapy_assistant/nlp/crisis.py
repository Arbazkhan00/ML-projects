from __future__ import annotations

from typing import List, Optional
import re

CRISIS_PATTERNS = [
    r"\bkill myself\b",
    r"\bsuicid(e|al)\b",
    r"\bself[- ]?harm\b",
    r"\bno reason to live\b",
    r"\bhopeless\b",
    r"\bi want to die\b",
    r"\bend it all\b",
]

_crisis_regex = re.compile("|".join(CRISIS_PATTERNS), flags=re.IGNORECASE)


def detect_crisis(text: str) -> Optional[str]:
    if not text:
        return None
    m = _crisis_regex.search(text)
    return m.group(0) if m else None


def get_helplines(country: str) -> List[str]:
    country = (country or "").lower()
    if country in {"pakistan"}:
        return [
            "Rozan Helpline (Pakistan): +92 51 111-174-174",
            "Umang Pakistan: 0311-7786264",
        ]
    if country in {"usa", "united states"}:
        return [
            "988 Suicide & Crisis Lifeline (USA): Call or Text 988",
            "Crisis Text Line: Text HOME to 741741",
        ]
    if country in {"uk", "united kingdom"}:
        return [
            "Samaritans (UK): 116 123",
            "Shout (UK): Text SHOUT to 85258",
        ]
    if country in {"canada"}:
        return [
            "Talk Suicide Canada: 1-833-456-4566",
            "Kids Help Phone: 1-800-668-6868 or Text CONNECT to 686868",
        ]
    return [
        "If you're in immediate danger, call your local emergency number.",
        "Find helplines by country: https://www.opencounseling.com/suicide-hotlines",
    ]
