import pytest
from app import create_app


def setup_client():
    app = create_app(testing=True)
    return app.test_client()


def valid_input():
    return {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }


def test_health_endpoint():
    client = setup_client()
    response = client.get("/api/health")

    assert response.status_code == 200

    result = response.get_json()
    assert result["status"] == "ok"
    assert result["models_loaded"] is True
    assert "Decision Tree" in result["available_models"]


def test_metrics_endpoint():
    client = setup_client()
    response = client.get("/api/metrics")

    assert response.status_code == 200

    result = response.get_json()
    assert result["total_records"] == 10000
    assert len(result["metrics"]) == 3


def test_valid_prediction():
    client = setup_client()
    response = client.post(
        "/api/predict",
        json=valid_input(),
    )

    assert response.status_code == 200

    result = response.get_json()
    assert result["model"] == "Decision Tree"
    assert result["prediction"] in (0, 1)
    assert result["status"] in (
        "Normal Operation",
        "Potential Machine Failure",
    )
    assert result["disclaimer"]


def test_other_model_can_be_selected():
    client = setup_client()
    data = valid_input()
    data["model"] = "Random Forest"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 200
    assert response.get_json()["model"] == "Random Forest"


def test_missing_input_is_rejected():
    client = setup_client()

    response = client.post(
        "/api/predict",
        json={"Type": "M"},
    )

    assert response.status_code == 400
    assert "missing_fields" in response.get_json()


def test_invalid_machine_type_is_rejected():
    client = setup_client()
    data = valid_input()
    data["Type"] = "X"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_nonnumeric_input_is_rejected():
    client = setup_client()
    data = valid_input()
    data["Torque [Nm]"] = "not a number"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_unknown_model_is_rejected():
    client = setup_client()
    data = valid_input()
    data["model"] = "Unknown Model"

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400


def test_homepage_loads():
    client = setup_client()
    response = client.get("/")

    assert response.status_code == 200
    assert b"Machine condition analysis" in response.data
    assert b"model-metrics-body" in response.data


@pytest.mark.parametrize(
    "feature,value",
    [
        ("Air temperature [K]", 305.0),
        ("Process temperature [K]", 314.0),
        ("Rotational speed [rpm]", 3000),
        ("Torque [Nm]", 80.0),
        ("Tool wear [min]", 254),
    ],
)
def test_out_of_range_input_is_rejected(feature, value):
    client = setup_client()
    data = valid_input()
    data[feature] = value

    response = client.post("/api/predict", json=data)

    assert response.status_code == 400
    assert "must be between" in response.get_json()["error"]
