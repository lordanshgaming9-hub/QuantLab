import numpy as np
import pandas as pd
import pytest

from quantlab.core.portfolio import (
    calculate_correlation_matrix,
    calculate_covariance_matrix,
    calculate_portfolio_cumulative_returns,
    calculate_portfolio_returns,
    calculate_portfolio_volatility,
)


@pytest.fixture
def asset_returns():
    return pd.DataFrame(
        {
            "asset_a": [0.02, -0.01, 0.03, -0.02],
            "asset_b": [0.01, 0.02, -0.01, 0.03],
        }
    )


@pytest.fixture
def weights():
    return pd.Series({"asset_a": 0.6, "asset_b": 0.4})


def test_portfolio_returns(asset_returns, weights):
    result = calculate_portfolio_returns(asset_returns, weights)

    expected = asset_returns["asset_a"] * 0.6 + asset_returns["asset_b"] * 0.4

    pd.testing.assert_series_equal(result, expected.rename("portfolio_return"))


def test_portfolio_cumulative_returns(asset_returns, weights):
    result = calculate_portfolio_cumulative_returns(asset_returns, weights)

    expected = ((1 + calculate_portfolio_returns(asset_returns, weights)).cumprod() - 1).rename(
        "cumulative_return"
    )

    pd.testing.assert_series_equal(result, expected)


def test_portfolio_volatility(asset_returns, weights):
    result = calculate_portfolio_volatility(
        asset_returns,
        weights,
        periods_per_year=252,
    )

    portfolio_returns = calculate_portfolio_returns(asset_returns, weights)
    expected = portfolio_returns.std(ddof=1) * np.sqrt(252)

    assert result == pytest.approx(expected)


def test_correlation_matrix(asset_returns):
    result = calculate_correlation_matrix(asset_returns)

    assert result.shape == (2, 2)
    assert result.loc["asset_a", "asset_a"] == pytest.approx(1.0)
    assert result.loc["asset_b", "asset_b"] == pytest.approx(1.0)


def test_covariance_matrix(asset_returns):
    result = calculate_covariance_matrix(
        asset_returns,
        periods_per_year=252,
    )

    expected = asset_returns.cov() * 252

    pd.testing.assert_frame_equal(result, expected)


def test_weights_must_sum_to_one(asset_returns):
    weights = pd.Series({"asset_a": 0.5, "asset_b": 0.3})

    with pytest.raises(ValueError):
        calculate_portfolio_returns(asset_returns, weights)


def test_negative_weights_rejected(asset_returns):
    weights = pd.Series({"asset_a": 1.2, "asset_b": -0.2})

    with pytest.raises(ValueError):
        calculate_portfolio_returns(asset_returns, weights)


def test_missing_asset_weight_rejected(asset_returns):
    weights = pd.Series({"asset_a": 1.0})

    with pytest.raises(ValueError):
        calculate_portfolio_returns(asset_returns, weights)


def test_non_numeric_returns_rejected():
    returns = pd.DataFrame(
        {
            "asset_a": ["0.01", "0.02"],
            "asset_b": [0.02, 0.03],
        }
    )
    weights = pd.Series({"asset_a": 0.5, "asset_b": 0.5})

    with pytest.raises(TypeError):
        calculate_portfolio_returns(returns, weights)


def test_non_finite_returns_rejected():
    returns = pd.DataFrame(
        {
            "asset_a": [0.01, np.nan],
            "asset_b": [0.02, 0.03],
        }
    )
    weights = pd.Series({"asset_a": 0.5, "asset_b": 0.5})

    with pytest.raises(ValueError):
        calculate_portfolio_returns(returns, weights)


def test_duplicate_asset_names_rejected():
    returns = pd.DataFrame(
        [[0.01, 0.02], [0.02, 0.03]],
        columns=["asset_a", "asset_a"],
    )
    weights = pd.Series([0.5, 0.5], index=["asset_a", "asset_b"])

    with pytest.raises(ValueError):
        calculate_portfolio_returns(returns, weights)


def test_invalid_annualisation_rejected(asset_returns, weights):
    with pytest.raises(ValueError):
        calculate_portfolio_volatility(
            asset_returns,
            weights,
            periods_per_year=0,
        )


def test_non_series_weights_rejected(asset_returns):
    with pytest.raises(TypeError):
        calculate_portfolio_returns(
            asset_returns,
            {"asset_a": 0.5, "asset_b": 0.5},
        )


def test_weights_order_does_not_change_results():
    returns = pd.DataFrame(
        {
            "asset_a": [0.02, 0.04, -0.01],
            "asset_b": [0.01, -0.02, 0.03],
        }
    )

    weights = pd.Series({"asset_b": 0.4, "asset_a": 0.6})

    result = calculate_portfolio_returns(returns, weights)

    expected = returns["asset_a"] * 0.6 + returns["asset_b"] * 0.4

    pd.testing.assert_series_equal(
        result,
        expected.rename("portfolio_return"),
    )


def test_perfectly_correlated_assets():
    returns = pd.DataFrame(
        {
            "asset_a": [0.01, 0.02, 0.03, 0.04],
            "asset_b": [0.02, 0.04, 0.06, 0.08],
        }
    )

    result = calculate_correlation_matrix(returns)

    assert result.loc["asset_a", "asset_b"] == pytest.approx(1.0)


def test_perfectly_negatively_correlated_assets():
    returns = pd.DataFrame(
        {
            "asset_a": [0.01, 0.02, 0.03, 0.04],
            "asset_b": [-0.01, -0.02, -0.03, -0.04],
        }
    )

    result = calculate_correlation_matrix(returns)

    assert result.loc["asset_a", "asset_b"] == pytest.approx(-1.0)


def test_constant_asset_returns():
    returns = pd.DataFrame(
        {
            "asset_a": [0.02, 0.02, 0.02, 0.02],
            "asset_b": [0.01, 0.03, 0.02, 0.04],
        }
    )

    result = calculate_correlation_matrix(returns)

    assert pd.isna(result.loc["asset_a", "asset_b"])


def test_non_finite_weights_rejected(asset_returns):
    weights = pd.Series({"asset_a": np.inf, "asset_b": 0.0})

    with pytest.raises(ValueError):
        calculate_portfolio_returns(asset_returns, weights)


def test_boolean_weights_rejected(asset_returns):
    weights = pd.Series({"asset_a": True, "asset_b": False})

    with pytest.raises(TypeError):
        calculate_portfolio_returns(asset_returns, weights)


def test_single_asset_portfolio():
    returns = pd.DataFrame({"asset_a": [0.02, -0.01, 0.03, 0.01]})
    weights = pd.Series({"asset_a": 1.0})

    result = calculate_portfolio_returns(returns, weights)

    pd.testing.assert_series_equal(
        result,
        returns["asset_a"].rename("portfolio_return"),
    )


def test_single_asset_volatility():
    returns = pd.DataFrame({"asset_a": [0.02, -0.01, 0.03, 0.01]})
    weights = pd.Series({"asset_a": 1.0})

    result = calculate_portfolio_volatility(returns, weights, periods_per_year=252)

    expected = returns["asset_a"].std(ddof=1) * np.sqrt(252)

    assert result == pytest.approx(expected)


def test_missing_asset_label_rejected():
    returns = pd.DataFrame(
        [[0.01, 0.02], [0.02, 0.03]],
        columns=["asset_a", None],
    )
    weights = pd.Series(
        [0.5, 0.5],
        index=["asset_a", None],
    )

    with pytest.raises(ValueError):
        calculate_portfolio_returns(returns, weights)


@pytest.mark.parametrize(
    "periods_per_year",
    [True, False, 0, -1, 252.5, "252"],
)
def test_invalid_volatility_annualisation_rejected(asset_returns, weights, periods_per_year):
    expected_error = (
        ValueError
        if isinstance(periods_per_year, int) and not isinstance(periods_per_year, bool)
        else TypeError
    )

    with pytest.raises(expected_error):
        calculate_portfolio_volatility(
            asset_returns,
            weights,
            periods_per_year=periods_per_year,
        )


@pytest.mark.parametrize(
    "periods_per_year",
    [True, False, 0, -1, 252.5, "252"],
)
def test_invalid_covariance_annualisation_rejected(asset_returns, periods_per_year):
    expected_error = (
        ValueError
        if isinstance(periods_per_year, int) and not isinstance(periods_per_year, bool)
        else TypeError
    )

    with pytest.raises(expected_error):
        calculate_covariance_matrix(
            asset_returns,
            periods_per_year=periods_per_year,
        )


def test_cumulative_returns_reject_overflow():
    returns = pd.DataFrame({"asset_a": [1e308, 1e308]})
    weights = pd.Series({"asset_a": 1.0})

    with pytest.raises(ValueError, match="finite"):
        calculate_portfolio_cumulative_returns(returns, weights)


def test_portfolio_volatility_rejects_overflow():
    returns = pd.DataFrame({"asset_a": [1e308, 0.0]})
    weights = pd.Series({"asset_a": 1.0})

    with pytest.raises(ValueError, match="finite"):
        calculate_portfolio_volatility(returns, weights)


def test_covariance_matrix_rejects_overflow():
    returns = pd.DataFrame({"asset_a": [1e308, 0.0]})

    with pytest.raises(ValueError, match="finite"):
        calculate_covariance_matrix(returns)


def test_correlation_matrix_handles_large_finite_returns():
    returns = pd.DataFrame(
        {
            "asset_a": [1e100, 2e100, 3e100],
            "asset_b": [3e100, 2e100, 1e100],
        }
    )

    result = calculate_correlation_matrix(returns)

    assert result.loc["asset_a", "asset_a"] == pytest.approx(1.0)
    assert result.loc["asset_b", "asset_b"] == pytest.approx(1.0)
    assert result.loc["asset_a", "asset_b"] == pytest.approx(-1.0)
