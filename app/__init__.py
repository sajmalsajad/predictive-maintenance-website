from pathlib import Path
import json
import math

import joblib
import pandas as pd
from flask import Flask, jsonify, request, render_template


ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = ROOT / "models" / "trained_models.joblib"
METRICS_FILE = ROOT / "models" / "model_metrics.json"

DEFAULT_MODEL = "Decision Tree"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_FEATURES = FEATURES[1:]
VALID_MACHINE_TYPES = {"L", "M", "H"}
FEATURE_RANGES = {
    "Air temperature [K]": (295.3, 304.5),
    "Process temperature [K]": (305.7, 313.8),
    "Rotational speed [rpm]": (1168, 2886),
    "Torque [Nm]": (3.8, 76.6),
    "Tool wear [min]": (0, 253),
}
FAILURE_WARNING = (
    "Potential Machine Failure Detected — "
    "Maintenance Inspection Required."
)

DISCLAIMER = (
    "Experimental prediction based on the AI4I 2020 synthetic dataset. "
    "This result is not a substitute for industrial inspection."
)


def create_app(testing=False):
    app = Flask(__name__)
    app.config["TESTING"] = testing

    # Load trained models and evaluation data once at startup.
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Trained models not found: {MODEL_FILE}"
        )

    if not METRICS_FILE.is_file():
        raise FileNotFoundError(
            f"Evaluation metrics not found: {METRICS_FILE}"
        )

    models = joblib.load(MODEL_FILE)

    with METRICS_FILE.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    if DEFAULT_MODEL not in models:
        raise ValueError(
            f"Default model is unavailable: {DEFAULT_MODEL}"
        )

    app.config["MODELS"] = models
    app.config["METRICS"] = metrics

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "models_loaded": True,
            "available_models": list(app.config["MODELS"].keys()),
            "default_model": DEFAULT_MODEL,
        })

    @app.get("/api/metrics")
    def get_metrics():
        # These values come from the saved test evaluation.
        return jsonify(app.config["METRICS"])

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "error": "Send the input as a JSON object."
            }), 400

        missing = [
            feature for feature in FEATURES
            if feature not in payload
        ]

        if missing:
            return jsonify({
                "error": "Required input fields are missing.",
                "missing_fields": missing,
            }), 400

        machine_type = payload["Type"]

        if (
            not isinstance(machine_type, str)
            or machine_type not in VALID_MACHINE_TYPES
        ):
            return jsonify({
                "error": "Type must be L, M, or H."
            }), 400

        values = {"Type": machine_type}

        for feature in NUMERIC_FEATURES:
            raw_value = payload[feature]

            # Reject strings, booleans, null, and other nonnumeric input.
            if (
                isinstance(raw_value, bool)
                or not isinstance(raw_value, (int, float))
            ):
                return jsonify({
                    "error": f"{feature} must be a numeric value."
                }), 400

            value = float(raw_value)

            if not math.isfinite(value):
                return jsonify({
                    "error": f"{feature} must be finite."
                }), 400

            minimum, maximum = FEATURE_RANGES[feature]

            if not minimum <= value <= maximum:
                return jsonify({
                    "error": (
                        f"{feature} must be between "
                        f"{minimum} and {maximum}."
                    )
                }), 400

            values[feature] = value

        model_name = payload.get("model", DEFAULT_MODEL)

        if (
            not isinstance(model_name, str)
            or model_name not in app.config["MODELS"]
        ):
            return jsonify({
                "error": "Select one of the available models.",
                "available_models": list(
                    app.config["MODELS"].keys()
                ),
            }), 400

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES,
        )

        model = app.config["MODELS"][model_name]
        prediction = int(model.predict(input_data)[0])

        if prediction == 1:
            status = "Potential Machine Failure"
            warning = FAILURE_WARNING
        else:
            status = "Normal Operation"
            warning = None

        return jsonify({
            "model": model_name,
            "prediction": prediction,
            "status": status,
            "warning": warning,
            "disclaimer": DISCLAIMER,
        })

    return app
