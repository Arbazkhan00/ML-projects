from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, date
from typing import List, Optional

import pandas as pd
from sqlalchemy import Column, DateTime, Float, Integer, String, Boolean, create_engine
from sqlalchemy.orm import declarative_base, Session

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DB_PATH = os.path.join(DATA_DIR, "journal.sqlite")

Base = declarative_base()


def _maybe_encrypt(text: str) -> str:
    """Optionally encrypt content with a simple symmetric key (Fernet) if available.

    This is a best-effort local privacy layer. If cryptography is unavailable or key is missing,
    content is stored in plaintext.
    """
    key = os.getenv("JOURNAL_ENC_KEY")
    if not key:
        return text
    try:
        from cryptography.fernet import Fernet  # type: ignore
        f = Fernet(key.encode())
        return f.encrypt(text.encode()).decode()
    except Exception:
        return text


def _maybe_decrypt(text: str) -> str:
    key = os.getenv("JOURNAL_ENC_KEY")
    if not key:
        return text
    try:
        from cryptography.fernet import Fernet  # type: ignore
        f = Fernet(key.encode())
        return f.decrypt(text.encode()).decode()
    except Exception:
        return text


class JournalEntry(Base):
    __tablename__ = "journal_entries"

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, nullable=False, index=True)
    content = Column(String, nullable=False)
    sentiment_score = Column(Float, nullable=False)
    emotion_label = Column(String, nullable=False)
    crisis_flag = Column(Boolean, default=False, nullable=False)


def ensure_data_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def _get_engine():
    ensure_data_dir()
    return create_engine(f"sqlite:///{DB_PATH}", future=True)


def init_db() -> None:
    engine = _get_engine()
    Base.metadata.create_all(engine)


@dataclass
class JournalStore:
    def __post_init__(self):
        init_db()
        self.engine = _get_engine()

    def add_entry(
        self,
        content: str,
        sentiment_score: float,
        emotion_label: str,
        crisis_flag: bool,
    ) -> int:
        entry = JournalEntry(
            created_at=datetime.utcnow(),
            content=_maybe_encrypt(content.strip()),
            sentiment_score=sentiment_score,
            emotion_label=emotion_label,
            crisis_flag=crisis_flag,
        )
        with Session(self.engine) as session:
            session.add(entry)
            session.commit()
            session.refresh(entry)
            return entry.id

    def get_entries_df(self, since: Optional[date] = None) -> pd.DataFrame:
        with Session(self.engine) as session:
            q = session.query(JournalEntry).order_by(JournalEntry.created_at.asc())
            rows: List[JournalEntry] = q.all()
        data = [
            {
                "id": r.id,
                "created_at": r.created_at,
                "content": _maybe_decrypt(r.content),
                "sentiment_score": r.sentiment_score,
                "emotion_label": r.emotion_label,
                "crisis_flag": r.crisis_flag,
            }
            for r in rows
        ]
        df = pd.DataFrame(data)
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "id",
                    "created_at",
                    "content",
                    "sentiment_score",
                    "emotion_label",
                    "crisis_flag",
                ]
            )
        if since is not None:
            df = df[df["created_at"] >= pd.Timestamp(since)]
        return df
