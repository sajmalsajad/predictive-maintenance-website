# Predictive Maintenance and Early Failure Detection

An academic web application demonstrating how machine learning can help identify potential failures in industrial machines.

## Live Demo

**Hosted application:** https://predictive-maintenance-website.onrender.com/

## 1. Project Objectives

- Analyse industrial machine operating data.
- Generate exploratory data analysis (EDA) charts.
- Train and compare three machine-learning classifiers.
- Predict machine status using operating parameters.
- Display an early warning when a potential failure is predicted.

This project is an academic prototype, not an industrial safety system.

## 2. Technology Stack

- Python 3.12
- Flask
- Pandas and NumPy
- Scikit-learn and Joblib
- Matplotlib and Seaborn
- HTML, CSS and JavaScript
- Pytest and Gunicorn

## 3. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset contains 10,000 records and 14 columns.

- Normal records: 9,661
- Failure records: 339

The target variable is `Machine failure`.

- Class 0: Normal Operation
- Class 1: Potential Machine Failure

The six prediction inputs are machine type, air temperature, process temperature, rotational speed, torque and tool wear.

Identifier fields and failure-type indicators are excluded from the model inputs to reduce data leakage.

## 4. Project Structure

- `app/` — Flask backend, HTML templates, CSS, JavaScript and charts
- `data/raw/` — Original dataset
- `models/` — Trained models and evaluation metrics
- `scripts/` — Data analysis, training and model verification
- `tests/` — Automated tests
- `docs/` — Project documentation
- `run.py` — Application entry point
- `requirements.txt` — Direct dependencies
- `requirements-lock.txt` — Pinned package versions

## 5. Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

Ensure the dataset and saved model files are present.

## 6. Run the Website

From the project directory, activate the virtual environment and run:

```bash
python run.py
```

Open the website in a browser:

http://127.0.0.1:5000

The local server must remain running while the website is being used.

## 7. Reproduce the Analysis and Training

Run these commands from the project directory:

```bash
python scripts/eda.py
python scripts/train_models.py
python scripts/verify_saved_models.py
```

The EDA script generates four charts. The training script trains three classification models, evaluates them on a held-out test set, and saves the model artifacts and metrics.

## 8. Model Evaluation

Measured results from the executed experiment:

| Model | Accuracy | Failure Precision | Failure Recall | Failure F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.45% | 14.18% | 82.35% | 0.2419 |
| Decision Tree | 97.90% | 73.21% | 60.29% | 0.6613 |
| Random Forest | 97.85% | 93.10% | 39.71% | 0.5567 |

The test set contains 2,000 records, including 68 actual failure records.

Decision Tree is the provisional default because it achieved the highest failure-class F1-score in this experiment. However, it missed 27 of the 68 actual failures in the test set.

The models demonstrate different trade-offs between detecting failures and
generating false alarms. Logistic Regression detected 56 of 68 actual failures
but generated 339 false positives. Decision Tree detected 41 failures with
15 false positives, while Random Forest detected 27 failures with only 2
false positives. Therefore, model selection depends on the balance between
missed failures and false alarms.

These results come from a synthetic benchmark dataset and do not establish reliability on real industrial machines.

## 9. API Endpoints

- `GET /api/health` — Checks application and model status.
- `GET /api/metrics` — Returns model evaluation results.
- `POST /api/predict` — Predicts machine status from supplied parameters.

The prediction endpoint accepts machine operating parameters and returns the predicted class, status, selected model and disclaimer.

## 10. Automated Testing

Run the test suite:

```bash
python -m pytest -v
```

The latest verified run passed all 14 tests, covering API endpoints, predictions, input validation, model selection, out-of-range values and homepage loading.

Run the tests again after changing the application or dependencies.

## 11. Limitations

- The dataset is synthetic.
- Failure records are underrepresented.
- The models miss some actual failures.
- Inputs are manually supplied rather than collected from live sensors.
- Predictions do not guarantee that a machine is safe.
- Further validation on suitable real-world industrial data is required before practical deployment.

## 12. Deployment Status

The application has been tested locally, and its API endpoints and model-loading functionality have been verified.

The application is hosted on Render:

https://predictive-maintenance-website.onrender.com/

The hosted demo is provided for demonstration. The application has also been tested locally, and its API endpoints and model-loading functionality have been verified.
