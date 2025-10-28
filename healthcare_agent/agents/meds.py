from __future__ import annotations

from typing import Dict, List

DISEASE_TO_MEDICINES: Dict[str, List[str]] = {
    "Flu": ["Paracetamol", "Rest", "Hydration"],
    "Allergy": ["Antihistamines", "Avoid allergens"],
    "Cardiac Issue": ["Aspirin (if advised)", "Consult cardiologist immediately"],
    "ENT Infection": ["Antibiotics (if bacterial)", "Warm saline gargle"],
    "Migraine": ["NSAIDs", "Dark quiet room"],
    "Dengue": ["Paracetamol", "Fluids", "Platelet monitoring"],
    "Asthma": ["Inhaled bronchodilators", "Avoid triggers"],
    "Food Poisoning": ["ORS", "Rest", "Light diet"],
    "Malaria": ["Antimalarials", "Rest", "Fluids"],
}


def recommend_medicines(disease: str) -> List[str]:
    return DISEASE_TO_MEDICINES.get(disease, ["Consult physician for tailored advice"]) 
