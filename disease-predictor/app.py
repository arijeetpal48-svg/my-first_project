# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "disease_model.pkl")
MED_CSV = os.path.join("model", "disease_medicine.csv")

# Load artifacts
art = joblib.load(MODEL_PATH)
model = art["model"]
SYMPTOMS = art["symptoms"]           # list of symptom names used as features
FEATURE_COLS = art["feature_cols"]   # SYMPTOMS + ['age','weight']

# Load medicine/advice table
med_df = pd.read_csv(MED_CSV)

@app.route("/")
def home():
    return render_template("index.html")

def build_input_vector(symptoms_text, age, weight):
    text = symptoms_text.lower()
    vec = {}
    for s in SYMPTOMS:
        # treat underscores in SYMPTOMS (if any) as spaces for matching
        s_for_match = s.replace("_", " ")
        vec[s] = 1 if s_for_match in text else 0
    # include numeric features
    vec["age"] = int(age) if age is not None else 0
    vec["weight"] = int(weight) if weight is not None else 0
    return pd.DataFrame([vec])

@app.route("/predict", methods=["POST"])
def predict():
    symptoms_text = request.form.get("symptoms", "").strip()
    age = request.form.get("age", None)
    weight = request.form.get("weight", None)
    gender = request.form.get("gender", "").lower()

    if not symptoms_text:
        return jsonify({"error": "Please provide symptoms."}), 400

    X_input = build_input_vector(symptoms_text, age, weight)
    predicted = model.predict(X_input)[0]
    proba = None
    try:
        proba_vals = model.predict_proba(X_input)
        # Get probability of predicted class
        idx = list(model.classes_).index(predicted)
        proba = float(proba_vals[0][idx])
    except Exception:
        proba = None

    # Lookup medicine/advice
    matched = med_df[med_df["disease"].str.lower() == predicted.lower()]
    if not matched.empty:
        medicine = matched.iloc[0]["medicine"]
        extra_advice = matched.iloc[0]["advice"]
    else:
        medicine = "No medicine data available."
        extra_advice = ""

    # Build general advice (non-medical)
    advice_lines = []
    advice_lines.append(f"Suggested diagnosis: {predicted}.")
    if proba is not None:
        advice_lines.append(f"Model confidence (approx): {proba:.2f}")
    if age:
        try:
            age_val = int(age)
            if age_val >= 60:
                advice_lines.append("Note: age ≥ 60 — please consult a physician earlier.")
            elif age_val <= 2:
                advice_lines.append("Note: infants require immediate pediatric consultation.")
        except Exception:
            pass
    if weight:
        try:
            w = int(weight)
            if w >= 120:
                advice_lines.append("High body weight — consider physician/nutrition advice if chronic conditions present.")
        except Exception:
            pass

    # Add medicine lookup
    advice_lines.append(f"Medicine suggestion (informational): {medicine}")
    if extra_advice:
        advice_lines.append(f"Practical advice: {extra_advice}")

    # Safety reminder
    advice_lines.append("Disclaimer: This is an automated suggestion for demo only. Consult a licensed healthcare professional for diagnosis and prescriptions.")

    return jsonify({
        "prediction": predicted,
        "advice": " ".join(advice_lines),
        "medicine": medicine
    })

if __name__ == "__main__":
    app.run(debug=True)
