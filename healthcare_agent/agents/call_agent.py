from __future__ import annotations

import os
from typing import Optional

try:
    import speech_recognition as sr
except Exception:  # pragma: no cover
    sr = None  # type: ignore

try:
    from gtts import gTTS
except Exception:  # pragma: no cover
    gTTS = None  # type: ignore

try:
    from twilio.rest import Client as TwilioClient
except Exception:  # pragma: no cover
    TwilioClient = None  # type: ignore

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def synthesize_tts(message: str, out_path: Optional[Path] = None) -> Path:
    out = out_path or (ASSETS_DIR / "call_message.mp3")
    if gTTS is None:
        # Fallback: write text to file as 'audio placeholder'
        out.write_text(f"[TTS unavailable] {message}", encoding="utf-8")
        return out
    try:
        tts = gTTS(message)
        tts.save(str(out))
    except Exception:
        # On any TTS failure (e.g., no internet), write placeholder
        out.write_text(f"[TTS failed] {message}", encoding="utf-8")
    return out


def recognize_speech(timeout: int = 5) -> str:
    if sr is None:
        return "confirm"  # default confirm in non-audio envs
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:  # may fail in container without audio devices
            audio = recognizer.listen(source, phrase_time_limit=timeout)
        try:
            return recognizer.recognize_google(audio).lower()
        except Exception:
            return "confirm"
    except Exception:
        return "confirm"


def make_twilio_call(message: str) -> Optional[str]:
    if TwilioClient is None:
        return None
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")
    to_number = os.getenv("TWILIO_TO_NUMBER")
    if not all([sid, token, from_number, to_number]):
        return None
    client = TwilioClient(sid, token)
    # Simple TwiML for TTS playback
    twiml = f"<Response><Say>{message}</Say></Response>"
    call = client.calls.create(twiml=twiml, to=to_number, from_=from_number)
    return call.sid


def run_call_flow(user_name: str, doctor: str, time_str: str) -> str:
    message = (
        f"Hello, this is your AI Health Assistant. Your appointment with {doctor} "
        f"is confirmed for {time_str}. Please say confirm or reschedule."
    )
    synthesize_tts(message)
    _ = make_twilio_call(message)
    # Simulate or use microphone
    response = recognize_speech()
    if "reschedule" in response:
        return "reschedule"
    return "confirm"
