from __future__ import annotations

import streamlit as st

from ..workflow.graph import AppState, build_graph
from ..db.database import get_appointment

st.set_page_config(page_title="AI Health Assistant", page_icon="🩺", layout="centered")

st.title("🩺 Healthcare Appointment & Medicine Agent")

with st.form("symptom_form"):
    name = st.text_input("Name", value="")
    age = st.number_input("Age", min_value=1, max_value=120, value=30)
    symptoms = st.text_area("Describe your symptoms", height=120)
    submitted = st.form_submit_button("Analyze & Book")

if submitted:
    graph = build_graph().compile()
    state = AppState(name=name, age=age, symptoms=symptoms)
    final_state = graph.invoke(state)
    if isinstance(final_state, dict):
        final_state = AppState(**final_state)
    appt = get_appointment(final_state.appointment_id) if final_state.appointment_id else None

    st.subheader("Result")
    st.write({
        "Patient": name,
        "Symptoms": symptoms,
        "Predicted Disease": final_state.predicted_disease,
        "Confidence": round(final_state.confidence or 0.0, 2),
        "Recommended Medicine": final_state.medicines,
        "Doctor": appt["doctor_name"] + f" ({appt['specialization']})" if appt else None,
        "Appointment": appt["appointment_time"] if appt else None,
        "Status": "Confirmed via Call Agent",
    })

    st.success("Appointment processed and confirmation call simulated.")

st.caption("Note: Voice features simulated unless microphone/Twilio configured.")
