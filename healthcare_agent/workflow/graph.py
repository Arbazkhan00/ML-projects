from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

from langgraph.graph import StateGraph, END

from ..models.inference import predict_disease
from ..agents.meds import recommend_medicines
from ..db.database import (
    init_db,
    create_user,
    list_doctors,
    book_appointment,
    get_appointment,
    update_appointment_time,
)
from ..agents.call_agent import run_call_flow


@dataclass
class AppState:
    name: str
    age: int
    symptoms: str
    predicted_disease: str | None = None
    confidence: float | None = None
    medicines: list[str] | None = None
    doctor_id: int | None = None
    appointment_id: int | None = None


def node_collect_symptoms(state: AppState) -> AppState:
    # In UI this is collected interactively; here we assume provided
    return state


def node_predict_disease(state: AppState) -> AppState:
    disease, conf = predict_disease(state.symptoms)
    state.predicted_disease = disease
    state.confidence = conf
    return state


def node_maybe_clarify(state: AppState) -> AppState:
    # Placeholder for iterative Q&A: if low confidence, append a prompt
    if (state.confidence or 0) < 0.8:
        # For CLI we just proceed; UI can loop to ask more
        pass
    return state


def node_recommend_meds(state: AppState) -> AppState:
    if state.predicted_disease:
        state.medicines = recommend_medicines(state.predicted_disease)
    return state


def node_show_doctors_and_book(state: AppState) -> AppState:
    init_db()
    user_id = create_user(state.name, state.age)
    doctors = list_doctors()
    # naive selection: first matching specialization else first
    chosen = doctors[0]
    state.doctor_id = chosen["id"]
    appt_id = book_appointment(
        user_id=user_id,
        doctor_id=state.doctor_id,
        disease=state.predicted_disease or "Unknown",
        appointment_time=chosen["available_time"],
    )
    state.appointment_id = appt_id
    return state


def node_call_confirm(state: AppState) -> AppState:
    appt = get_appointment(state.appointment_id) if state.appointment_id else None
    if not appt:
        return state
    result = run_call_flow(
        user_name=appt["user_name"],
        doctor=appt["doctor_name"],
        time_str=appt["appointment_time"],
    )
    if result == "reschedule":
        # Simplistic reschedule logic: append ' (Rescheduled +30m)'
        new_time = f"{appt['appointment_time']} (+30m)"
        update_appointment_time(state.appointment_id, new_time)
    return state


def build_graph():
    graph = StateGraph(AppState)
    graph.add_node("collect", node_collect_symptoms)
    graph.add_node("predict", node_predict_disease)
    graph.add_node("clarify", node_maybe_clarify)
    graph.add_node("meds", node_recommend_meds)
    graph.add_node("book", node_show_doctors_and_book)
    graph.add_node("call", node_call_confirm)

    graph.set_entry_point("collect")
    graph.add_edge("collect", "predict")
    graph.add_edge("predict", "clarify")
    graph.add_edge("clarify", "meds")
    graph.add_edge("meds", "book")
    graph.add_edge("book", "call")
    graph.add_edge("call", END)
    return graph
