from __future__ import annotations

import os
from typing import Optional, Dict

DEFAULT_SYSTEM = (
    "You are a supportive, empathetic mental wellness assistant. "
    "Acknowledge feelings, normalize experiences, encourage self-care, and suggest seeking professional help when appropriate. "
    "Avoid diagnosing. Keep responses concise, warm, and empowering."
)

APOLOGY = "I'm sorry you're going through this."


def _format_prompt(user_text: str, sentiment: Dict, crisis: Optional[str]) -> str:
    tone = sentiment.get("label", "neutral")
    extra = ""
    if crisis:
        extra = (
            "\nImportant: The user may be in crisis (signal: '%s'). "
            "Offer immediate help suggestions and helplines, encourage contacting trusted people and emergency services."
        ) % crisis
    return f"User tone: {tone}.\nUser message: {user_text}\n{extra}\nRespond empathetically."


def _openai_client():
    try:
        from openai import OpenAI
    except Exception:  # pragma: no cover
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def _llm_reply(user_text: str, sentiment: Dict, crisis: Optional[str]) -> Optional[str]:
    client = _openai_client()
    if not client:
        return None
    try:
        prompt = _format_prompt(user_text, sentiment, crisis)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": DEFAULT_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=300,
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def _rule_based_reply(user_text: str, sentiment: Dict, crisis: Optional[str]) -> str:
    tone = sentiment.get("label", "neutral")
    compound = sentiment.get("compound", 0.0)

    if crisis:
        return (
            f"{APOLOGY} It sounds very serious. You are not alone. "
            "If you are in immediate danger, please contact local emergency services right now. "
            "You can also reach out to a trusted friend or family member. "
            "Would you like some helpline options?"
        )

    if tone == "negative":
        return (
            f"{APOLOGY} Thank you for sharing. It can help to take a slow, deep breath—"
            "inhale for 4, hold for 4, exhale for 6. "
            "What feels most difficult right now?"
        )

    if tone == "positive":
        return (
            "I'm glad to hear something went well. "
            "What contributed to this, and how can you build on it?"
        )

    # neutral
    return (
        "I'm here with you. Tell me more about what's on your mind."
    )


def generate_response(user_text: str, sentiment: Dict, crisis: Optional[str]) -> str:
    reply = _llm_reply(user_text, sentiment, crisis)
    if reply:
        return reply
    return _rule_based_reply(user_text, sentiment, crisis)
