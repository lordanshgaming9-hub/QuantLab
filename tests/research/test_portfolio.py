import numpy as np
import pandas as pd
import pytest

from quantlab.research.portfolio import build_efficient_frontier, optimise_portfolio


@pytest.fixture
def returns():
    return pd.DataFrame({
        "asset_a": [0.01, 0.02, -0.01, 0.015, 0.005],
        "asset_b": [0.03, -0.01, 0.02, -0.02, 0.01],
        "asset_c": [0.005, 0.007, 0.004, 0.006, 0.008],
    })


def test_minimum_variance_weights_are_valid(returns):
    result = optimise_portfolio(returns)

    assert result.objective == "minimum_variance"
    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= 0).all()
    assert (result.weights <= 1).all()
    assert result.annualised_volatility >= 0


def test_maximum_sharpe_weights_are_valid(returns):
    result = optimise_portfolio(returns, objective="maximum_sharpe")

    assert result.objective == "maximum_sharpe"
    assert result.weights.sum() == pytest.approx(1.0)
    assert (result.weights >= 0).all()
    assert np.isfinite(result.sharpe_ratio)


def test_single_asset_portfolio(returns):
    result = optimise_portfolio(returns[["asset_a"]])

    assert result.weights["asset_a"] == pytest.approx(1.0)


def test_unsupported_objective_rejected(returns):
    with pytest.raises(ValueError):
        optimise_portfolio(returns, objective="unsupported")


def test_non_finite_returns_rejected(returns):
    returns.iloc[0, 0] = np.nan

    with pytest.raises(ValueError):
        optimise_portfolio(returns)


def test_non_numeric_returns_rejected():
    data = pd.DataFrame({"asset_a": ["0.01", "0.02"]})

    with pytest.raises(TypeError):
        optimise_portfolio(data)


def test_unsorted_index_rejected(returns):
    returns = returns.iloc[::-1]

    with pytest.raises(ValueError, match="sorted"):
        optimise_portfolio(returns)


def test_extreme_risk_free_rate_cannot_produce_non_finite_metrics(returns):
    with pytest.raises(ValueError, match="finite"):
        optimise_portfolio(returns, risk_free_rate=-1e308)


def test_negative_risk_free_rate_is_supported(returns):
    result = optimise_portfolio(
        returns,
        risk_free_rate=-0.01,
    )

    assert np.isfinite(result.sharpe_ratio)


def test_efficient_frontier_has_requested_points(returns):
    result = build_efficient_frontier(returns, points=10)

    assert len(result) == 10
    assert {
        "expected_return",
        "annualised_volatility",
        "sharpe_ratio",
    }.issubset(result.columns)


def test_efficient_frontier_weights_are_valid(returns):
    result = build_efficient_frontier(returns, points=5)
    weight_columns = [
        column for column in result.columns
        if column.startswith("weight__")
    ]

    assert (result[weight_columns] >= -1e-8).all().all()
    assert (result[weight_columns] <= 1 + 1e-8).all().all()
    assert np.allclose(result[weight_columns].sum(axis=1), 1.0)


def test_efficient_frontier_volatility_is_non_negative(returns):
    result = build_efficient_frontier(returns)

    assert (result["annualised_volatility"] >= 0).all()


def test_invalid_frontier_points_rejected(returns):
    with pytest.raises(ValueError):
        build_efficient_frontier(returns, points=1)

    with pytest.raises(TypeError):
        build_efficient_frontier(returns, points=2.5)
