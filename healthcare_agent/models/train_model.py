from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

DATA_PATH = Path(__file__).resolve().parent / "symptom_disease_samples.json"
MODEL_PATH = Path(__file__).resolve().parent / "disease_model.joblib"


@dataclass
class Sample:
    symptoms: str
    disease: str


def load_samples() -> List[Sample]:
    if not DATA_PATH.exists():
        samples = [
            {"symptoms": "fever cough body ache", "disease": "Flu"},
            {"symptoms": "sneezing runny nose itchy eyes", "disease": "Allergy"},
            {"symptoms": "chest pain shortness of breath", "disease": "Cardiac Issue"},
            {"symptoms": "sore throat ear pain", "disease": "ENT Infection"},
            {"symptoms": "headache nausea sensitivity to light", "disease": "Migraine"},
            {"symptoms": "fever rash joint pain", "disease": "Dengue"},
            {"symptoms": "fever cough cold fatigue", "disease": "Flu"},
            {"symptoms": "dry cough wheezing", "disease": "Asthma"},
            {"symptoms": "stomach pain diarrhea vomiting", "disease": "Food Poisoning"},
            {"symptoms": "fever chills sweating", "disease": "Malaria"}
        ]
        DATA_PATH.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    return [Sample(**d) for d in data]


def train_and_save() -> Tuple[Pipeline, str]:
    samples = load_samples()
    X = [s.symptoms for s in samples]
    y = [s.disease for s in samples]

    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1)
    clf = LinearSVC()
    pipe = Pipeline([("vec", vectorizer), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    report = classification_report(y_test, y_pred)

    joblib.dump(pipe, MODEL_PATH)
    return pipe, report


if __name__ == "__main__":
    _, rep = train_and_save()
    print(rep)
