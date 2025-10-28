import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple

DB_PATH = Path(__file__).resolve().parent / "healthcare.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
SEED_PATH = Path(__file__).resolve().parent / "seed_doctors.json"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            conn.executescript(f.read())
        # Seed doctors if empty
        cur = conn.execute("SELECT COUNT(*) as c FROM doctors")
        if cur.fetchone()[0] == 0:
            doctors = json.loads(SEED_PATH.read_text(encoding="utf-8"))
            conn.executemany(
                "INSERT INTO doctors(name, specialization, available_time) VALUES (?, ?, ?)",
                [(d["name"], d["specialization"], d["available_time"]) for d in doctors],
            )


def create_user(name: str, age: int) -> int:
    with get_connection() as conn:
        cur = conn.execute("INSERT INTO users(name, age) VALUES (?, ?)", (name, age))
        return cur.lastrowid


def list_doctors() -> List[Dict]:
    with get_connection() as conn:
        cur = conn.execute("SELECT id, name, specialization, available_time FROM doctors")
        return [dict(r) for r in cur.fetchall()]


def book_appointment(user_id: int, doctor_id: int, disease: str, appointment_time: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO appointments(user_id, doctor_id, disease, appointment_time, status) VALUES (?, ?, ?, ?, ?)",
            (user_id, doctor_id, disease, appointment_time, "Booked"),
        )
        return cur.lastrowid


def get_appointment(appointment_id: int) -> Optional[Dict]:
    with get_connection() as conn:
        cur = conn.execute(
            """
            SELECT a.id, u.name as user_name, u.age as user_age, d.name as doctor_name, d.specialization,
                   a.disease, a.appointment_time, a.status
            FROM appointments a
            JOIN users u ON u.id = a.user_id
            JOIN doctors d ON d.id = a.doctor_id
            WHERE a.id = ?
            """,
            (appointment_id,),
        )
        row = cur.fetchone()
        return dict(row) if row else None


def update_appointment_time(appointment_id: int, new_time: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE appointments SET appointment_time = ?, status = ? WHERE id = ?",
            (new_time, "Rescheduled", appointment_id),
        )
