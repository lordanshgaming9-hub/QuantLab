import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from quantlab.api.portfolio import router

app = FastAPI()
app.include_router(router)
client = TestClient(app)


@pytest.fixture
def portfolio_payload():
    return {
        "asset_returns": {
            "asset_a": [0.02, -0.01, 0.03, -0.02],
            "asset_b": [0.01, 0.02, -0.01, 0.03],
        },
        "weights": {
            "asset_a": 0.6,
            "asset_b": 0.4,
        },
    }


def test_portfolio_analysis(portfolio_payload):
    response = client.post(
        "/portfolio/analyse",
        json=portfolio_payload,
    )

    assert response.status_code == 200

    result = response.json()

    assert result["assets"] == ["asset_a", "asset_b"]
    assert result["observations"] == 4
    assert result["weights"] == {
        "asset_a": 0.6,
        "asset_b": 0.4,
    }
    assert result["portfolio_metrics"]["annualised_volatility"] > 0
    assert result["data_quality"]["sufficient_observations"] is False
    assert result["data_quality"]["warning"] is not None


def test_portfolio_correlation(portfolio_payload):
    response = client.post(
        "/portfolio/correlation",
        json={
            "asset_returns": portfolio_payload["asset_returns"],
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["assets"] == ["asset_a", "asset_b"]
    assert "asset_a" in result["correlation_matrix"]


def test_portfolio_covariance(portfolio_payload):
    response = client.post(
        "/portfolio/covariance?periods_per_year=365",
        json={
            "asset_returns": portfolio_payload["asset_returns"],
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["periods_per_year"] == 365
    assert "asset_a" in result["covariance_matrix"]


def test_portfolio_analysis_rejects_weights_not_summing_to_one(
    portfolio_payload,
):
    portfolio_payload["weights"] = {
        "asset_a": 0.5,
        "asset_b": 0.3,
    }

    response = client.post(
        "/portfolio/analyse",
        json=portfolio_payload,
    )

    assert response.status_code == 422


def test_portfolio_analysis_rejects_negative_weights(
    portfolio_payload,
):
    portfolio_payload["weights"] = {
        "asset_a": 1.2,
        "asset_b": -0.2,
    }

    response = client.post(
        "/portfolio/analyse",
        json=portfolio_payload,
    )

    assert response.status_code == 422


def test_portfolio_analysis_rejects_mismatched_assets(
    portfolio_payload,
):
    portfolio_payload["weights"] = {
        "asset_a": 1.0,
    }

    response = client.post(
        "/portfolio/analyse",
        json=portfolio_payload,
    )

    assert response.status_code == 422


def test_portfolio_rejects_unequal_observation_lengths():
    response = client.post(
        "/portfolio/correlation",
        json={
            "asset_returns": {
                "asset_a": [0.01, 0.02, 0.03],
                "asset_b": [0.02, 0.03],
            },
        },
    )

    assert response.status_code == 422


def test_portfolio_rejects_empty_asset_data():
    response = client.post(
        "/portfolio/correlation",
        json={"asset_returns": {}},
    )

    assert response.status_code == 422


def test_portfolio_rejects_non_numeric_returns():
    response = client.post(
        "/portfolio/correlation",
        json={
            "asset_returns": {
                "asset_a": ["0.01", "0.02"],
            },
        },
    )

    assert response.status_code == 422


def test_portfolio_rejects_boolean_returns():
    response = client.post(
        "/portfolio/correlation",
        json={
            "asset_returns": {
                "asset_a": [True, False],
            },
        },
    )

    assert response.status_code == 422


def test_constant_asset_correlation_is_json_safe():
    response = client.post(
        "/portfolio/correlation",
        json={
            "asset_returns": {
                "constant": [0.02, 0.02, 0.02, 0.02],
                "variable": [0.01, 0.03, 0.02, 0.04],
            },
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["correlation_matrix"]["constant"]["variable"] is None


def test_covariance_rejects_invalid_annualisation():
    response = client.post(
        "/portfolio/covariance?periods_per_year=0",
        json={
            "asset_returns": {
                "asset_a": [0.01, 0.02, 0.03],
            },
        },
    )

    assert response.status_code == 422


def test_portfolio_rejects_insufficient_observations():
    response = client.post(
        "/portfolio/analyse",
        json={
            "asset_returns": {
                "asset_a": [0.01],
            },
            "weights": {
                "asset_a": 1.0,
            },
        },
    )

    assert response.status_code == 422


def test_portfolio_analysis_rejects_numerical_overflow():
    response = client.post(
        "/portfolio/analyse",
        json={
            "asset_returns": {
                "asset_a": [1e308, 0.0],
            },
            "weights": {
                "asset_a": 1.0,
            },
        },
    )

    assert response.status_code == 422
    assert "finite" in response.json()["detail"].lower()


@pytest.mark.parametrize("invalid_weight", [True, "0.5"])
def test_portfolio_analysis_rejects_invalid_weight_types(
    portfolio_payload, invalid_weight
):
    portfolio_payload["weights"] = {
        "asset_a": invalid_weight,
        "asset_b": 0.5,
    }

    response = client.post("/portfolio/analyse", json=portfolio_payload)

    assert response.status_code == 422


@pytest.mark.parametrize("invalid_weight", ["Infinity", "-Infinity", "NaN"])
def test_portfolio_analysis_rejects_non_finite_weights(
    portfolio_payload, invalid_weight
):
    portfolio_payload["weights"] = {
        "asset_a": invalid_weight,
        "asset_b": 0.5,
    }

    response = client.post("/portfolio/analyse", json=portfolio_payload)

    assert response.status_code == 422
