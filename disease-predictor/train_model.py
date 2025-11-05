# train_model.py
import os
import json
import random
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# Create folders
os.makedirs("model", exist_ok=True)

# === 1) Define a canonical symptom vocabulary and disease templates ===
SYMPTOMS = [
    "fever", "cough", "sore_throat", "runny_nose", "fatigue", "headache",
    "nausea", "vomit", "diarrhea", "chest_pain", "shortness_of_breath",
    "rash", "itching", "abdominal_pain", "loss_of_smell", "loss_of_taste"
]

# Map diseases to a set of typical symptoms (simple templates for synthetic data)
DISEASE_TEMPLATES = {
    "Influenza": ["fever", "cough", "fatigue", "headache", "sore_throat"],
    "Common Cold": ["runny_nose", "sore_throat", "cough"],
    "COVID-19": ["fever", "cough", "loss_of_smell", "loss_of_taste", "fatigue"],
    "Migraine": ["headache", "nausea", "vomit", "sensitivity_to_light"],
    "Food Poisoning": ["nausea", "vomit", "diarrhea", "abdominal_pain"],
    "Gastroenteritis": ["diarrhea", "abdominal_pain", "nausea", "fever"],
    "Pneumonia": ["fever", "cough", "shortness_of_breath", "chest_pain"],
    "Allergic Rhinitis": ["runny_nose", "itching", "sore_throat", "rash"]
}

# === 2) Build synthetic dataset ===
rows = []
random.seed(42)
for disease, base_symptoms in DISEASE_TEMPLATES.items():
    # Generate multiple examples per disease with some noise
    for _ in range(200):  # 200 samples per disease → ~1600 rows
        # Each sample: start with base symptoms, randomly drop/add noise
        present = set(base_symptoms) & set(SYMPTOMS)  # ensure only known symptoms
        # Add some random symptom noise
        for s in SYMPTOMS:
            if random.random() < 0.03:  # small chance to add any other symptom
                present.add(s)
        # Randomly drop some base symptoms for variability
        present = {s for s in present if random.random() > 0.05}
        # Create binary feature vector
        row = {sym: (1 if sym in present else 0) for sym in SYMPTOMS}
        # Randomly add simple metadata (age/weight bucket) as features (optional)
        age = random.randint(1, 90)
        weight = random.randint(30, 120)
        row["age"] = age
        row["weight"] = weight
        row["disease"] = disease
        rows.append(row)

df = pd.DataFrame(rows)
# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# === 3) Train a model ===
feature_cols = SYMPTOMS + ["age", "weight"]
X = df[feature_cols]
y = df["disease"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.18, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"Validation accuracy (synthetic): {acc:.3f}")

# === 4) Save model + symptom list ===
joblib.dump({"model": model, "symptoms": SYMPTOMS, "feature_cols": feature_cols}, "model/disease_model.pkl")
print("Saved model to model/disease_model.pkl")

# === 5) Create a medicine/advice CSV ===
med_data = [
    {"disease": "Influenza", "medicine": "Paracetamol, rest, fluids", "advice": "Rest, hydrate, paracetamol for fever. See doctor if breathing difficulty."},
    {"disease": "Common Cold", "medicine": "Decongestant, throat lozenges", "advice": "Rest, fluids, steam inhalation."},
    {"disease": "COVID-19", "medicine": "Symptomatic care (paracetamol), isolate, seek testing", "advice": "Isolate, get tested, monitor oxygen levels."},
    {"disease": "Migraine", "medicine": "Ibuprofen or prescription triptans", "advice": "Rest in a dark, quiet room; seek doctor if severe."},
    {"disease": "Food Poisoning", "medicine": "Oral rehydration, antiemetics as prescribed", "advice": "Hydrate with ORS; seek care if bloody diarrhea or high fever."},
    {"disease": "Gastroenteritis", "medicine": "ORS, probiotics", "advice": "Hydration and rest; see doctor if severe."},
    {"disease": "Pneumonia", "medicine": "Antibiotics (if bacterial) — doctor prescription required", "advice": "Seek immediate medical attention."},
    {"disease": "Allergic Rhinitis", "medicine": "Antihistamines", "advice": "Avoid triggers; consider antihistamines."}
]
med_df = pd.DataFrame(med_data)
med_df.to_csv("model/disease_medicine.csv", index=False)
print("Saved medicine lookup to model/disease_medicine.csv")

# === 6) Save symptom list separately (optional) ===
with open("model/symptoms.json", "w") as f:
    json.dump(SYMPTOMS, f)
print("Saved symptom list to model/symptoms.json")
