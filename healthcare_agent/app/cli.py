from __future__ import annotations

import json
import click

from ..workflow.graph import AppState, build_graph
from ..db.database import get_appointment


@click.command()
@click.option("--name", prompt=True, help="Patient name")
@click.option("--age", prompt=True, type=int, help="Patient age")
@click.option("--symptoms", prompt=True, help="Symptoms description")
def main(name: str, age: int, symptoms: str):
    graph = build_graph().compile()
    state = AppState(name=name, age=age, symptoms=symptoms)
    final_state = graph.invoke(state)
    if isinstance(final_state, dict):
        final_state = AppState(**final_state)

    appt = get_appointment(final_state.appointment_id) if final_state.appointment_id else None

    output = {
        "Patient": name,
        "Symptoms": symptoms,
        "Predicted Disease": final_state.predicted_disease,
        "Confidence": round(final_state.confidence or 0.0, 2),
        "Recommended Medicine": final_state.medicines,
        "Doctor": appt["doctor_name"] + f" ({appt['specialization']})" if appt else None,
        "Appointment": appt["appointment_time"] if appt else None,
        "Status": "Confirmed via Call Agent",
    }
    click.echo(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
