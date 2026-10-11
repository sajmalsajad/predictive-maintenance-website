from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/raw/ai4i2020.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load the dataset.
df = pd.read_csv(DATA_FILE)

# These are the operating parameters used for prediction.
numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

categorical_features = ["Type"]
feature_columns = categorical_features + numeric_features
target_column = "Machine failure"

# Validate the expected columns.
required_columns = feature_columns + [
    target_column,
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing dataset columns: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

X = df[feature_columns].copy()
y = df[target_column].astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError("Expected a binary target containing 0 and 1.")

# Split first: the test records remain unseen during training.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Preprocessing is fitted separately inside each training pipeline.
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=2,
    ),
}

trained_models = {}
results = {}

print("=== DATA SPLIT ===")
print(f"Total records: {len(df):,}")
print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")
print(f"Training failure records: {int(y_train.sum())}")
print(f"Testing failure records: {int(y_test.sum())}")
print(f"Input features: {feature_columns}")

for name, classifier in models.items():
    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Positive class (1) means machine failure.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "failure_precision": float(
            precision_score(y_test, predictions, pos_label=1,
                            zero_division=0)
        ),
        "failure_recall": float(
            recall_score(y_test, predictions, pos_label=1,
                         zero_division=0)
        ),
        "failure_f1": float(
            f1_score(y_test, predictions, pos_label=1,
                     zero_division=0)
        ),
        "average_precision": float(
            average_precision_score(y_test, probabilities)
        ),
        "confusion_matrix": cm.tolist(),
    }

    trained_models[name] = pipeline
    results[name] = metrics

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Failure precision: {metrics['failure_precision']:.4f}")
    print(f"Failure recall:    {metrics['failure_recall']:.4f}")
    print(f"Failure F1-score:  {metrics['failure_f1']:.4f}")
    print(f"Average precision: {metrics['average_precision']:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(cm)

# Save the actual trained pipelines and evaluation results.
joblib.dump(
    trained_models,
    MODEL_DIR / "trained_models.joblib",
)

evaluation = {
    "dataset": "AI4I 2020 Predictive Maintenance Dataset",
    "total_records": int(len(df)),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "training_failure_records": int(y_train.sum()),
    "testing_failure_records": int(y_test.sum()),
    "features": feature_columns,
    "excluded_columns": [
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    ],
    "positive_class": "Machine failure",
    "random_state": 42,
    "test_size": 0.20,
    "metrics": results,
}

with (MODEL_DIR / "model_metrics.json").open("w") as file:
    json.dump(evaluation, file, indent=2)

print("\n=== TRAINING COMPLETED ===")
print("Saved models: models/trained_models.joblib")
print("Saved evaluation: models/model_metrics.json")
