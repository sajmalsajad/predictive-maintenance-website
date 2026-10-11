from pathlib import Path
import json

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/raw/ai4i2020.csv"
MODEL_FILE = ROOT / "models/trained_models.joblib"
METRICS_FILE = ROOT / "models/model_metrics.json"

if not MODEL_FILE.exists() or not METRICS_FILE.exists():
    raise FileNotFoundError("Saved model or metrics file is missing.")

models = joblib.load(MODEL_FILE)

with METRICS_FILE.open("r", encoding="utf-8") as file:
    metrics = json.load(file)

expected_models = {
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
}

if set(models) != expected_models:
    raise ValueError(f"Unexpected saved models: {list(models)}")

df = pd.read_csv(DATA_FILE)

features = metrics["features"]

# Select one normal record and one failure record.
samples = {
    "Normal-record example": df.loc[
        df["Machine failure"] == 0, features
    ].iloc[[0]].copy(),
    "Failure-record example": df.loc[
        df["Machine failure"] == 1, features
    ].iloc[[0]].copy(),
}

print("=== SAVED MODEL VERIFICATION ===")
print("Models loaded:", len(models))
print("Input features:", len(features))

for model_name, model in models.items():
    print(f"\n{model_name}")

    for sample_name, sample in samples.items():
        prediction = int(model.predict(sample)[0])
        probabilities = model.predict_proba(sample)[0]

        if prediction not in (0, 1):
            raise ValueError("Unexpected prediction class.")

        if abs(float(probabilities.sum()) - 1.0) > 1e-6:
            raise ValueError("Prediction probabilities do not sum to 1.")

        status = (
            "Potential Machine Failure"
            if prediction == 1
            else "Normal Operation"
        )

        print(f"  {sample_name}: {status}")

print("\nSaved evaluation file:", METRICS_FILE.name)
print("Verification completed successfully.")
