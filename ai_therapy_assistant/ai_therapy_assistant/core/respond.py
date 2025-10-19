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


def _gemini_client():
    """Initialize Gemini client if API key is present."""
    try:
        import google.generativeai as genai  # type: ignore
    except Exception:
        return None, None
    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GOOGLE_API_TOKEN")
    )
    if not api_key:
        return None, None
    try:
        genai.configure(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        model = genai.GenerativeModel(model_name, system_instruction=DEFAULT_SYSTEM)
        return genai, model
    except Exception:
        return None, None


def _gemini_reply(user_text: str, sentiment: Dict, crisis: Optional[str]) -> Optional[str]:
    genai, model = _gemini_client()
    if not model:
        return None
    try:
        prompt = _format_prompt(user_text, sentiment, crisis)
        resp = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.7,
                "max_output_tokens": 300,
            },
        )
        text = getattr(resp, "text", None)
        if text:
            return text
        # Fallback to candidates structure if present
        try:
            candidates = getattr(resp, "candidates", None) or []
            for c in candidates:
                parts = (
                    getattr(c, "content", None) or {}
                ).get("parts") if hasattr(c, "content") else None
                if parts and len(parts) > 0 and hasattr(parts[0], "text"):
                    return parts[0].text
        except Exception:
            pass
        return None
    except Exception:
        return None


def _openai_client():
    try:
        from openai import OpenAI
    except Exception:  # pragma: no cover
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def _openai_reply(user_text: str, sentiment: Dict, crisis: Optional[str]) -> Optional[str]:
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
    # Prefer Gemini when available, then OpenAI, then rule-based fallback
    reply = _gemini_reply(user_text, sentiment, crisis)
    if reply:
        return reply
    reply = _openai_reply(user_text, sentiment, crisis)
    if reply:
        return reply
    return _rule_based_reply(user_text, sentiment, crisis)
