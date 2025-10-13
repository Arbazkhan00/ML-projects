from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

MODEL_PATH = Path(__file__).resolve().parent / "disease_model.joblib"


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        from .train_model import train_and_save
        model, _ = train_and_save()
        return model
    return joblib.load(MODEL_PATH)


def predict_disease(symptom_text: str) -> Tuple[str, float]:
    model = load_model()
    # LinearSVC has no predict_proba; we approximate confidence using decision_function margin
    if hasattr(model.named_steps["clf"], "decision_function"):
        vec = model.named_steps["vec"].transform([symptom_text])
        decision = model.named_steps["clf"].decision_function(vec)
        if decision.ndim == 1:
            # binary case
            margin = float(abs(decision[0]))
            confidence = 1 - np.exp(-margin)
            label = model.predict([symptom_text])[0]
            return label, float(confidence)
        margins = np.max(np.abs(decision), axis=1)
        confidence = 1 - np.exp(-margins[0])
        label = model.predict([symptom_text])[0]
        return label, float(confidence)
    # Fallback: predict and use 0.6 confidence
    label = model.predict([symptom_text])[0]
    return label, 0.6
