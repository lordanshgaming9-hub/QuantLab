import numpy as np
import pandas as pd
import pytest

from quantlab.core.analytics import (
    calculate_cumulative_returns,
    calculate_ema,
    calculate_returns,
    calculate_sma,
    calculate_summary,
    calculate_volatility,
)


@pytest.fixture
def prices():
    return pd.Series([100.0, 105.0, 110.0, 115.0, 120.0])


def test_returns(prices):
    result = calculate_returns(prices)

    assert result.iloc[0] != result.iloc[0]
    assert result.iloc[1] == pytest.approx(0.05)


def test_cumulative_returns(prices):
    result = calculate_cumulative_returns(prices)

    assert result.iloc[-1] == pytest.approx(0.20)


def test_sma(prices):
    result = calculate_sma(prices, window=3)

    assert result.iloc[-1] == pytest.approx(115.0)


def test_ema(prices):
    result = calculate_ema(prices, span=3)

    assert result.iloc[-1] > prices.iloc[0]


def test_volatility(prices):
    result = calculate_volatility(
        prices,
        window=2,
    )

    assert np.isfinite(result.dropna()).all()


def test_summary(prices):
    result = calculate_summary(prices)

    assert result["observations"] == 5
    assert result["total_return"] == pytest.approx(0.20)


def test_non_positive_prices_rejected():
    with pytest.raises(ValueError):
        calculate_returns(pd.Series([100.0, 0.0]))


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        calculate_sma(pd.Series([10.0, 20.0]), window=0)


def test_empty_prices_rejected():
    with pytest.raises(ValueError):
        calculate_returns(pd.Series(dtype=float))


@pytest.mark.parametrize(
    "values",
    [
        [100.0, np.nan, 110.0],
        [100.0, np.inf, 110.0],
        [100.0, -np.inf, 110.0],
    ],
)
def test_non_finite_prices_rejected(values):
    with pytest.raises(ValueError):
        calculate_returns(pd.Series(values))


def test_duplicate_price_index_rejected():
    prices = pd.Series([100.0, 105.0], index=[0, 0])

    with pytest.raises(ValueError):
        calculate_returns(prices)


def test_non_numeric_prices_rejected():
    with pytest.raises(ValueError):
        calculate_returns(pd.Series(["100", "invalid"]))


@pytest.mark.parametrize("window", [0, -1, 2.5, True])
def test_invalid_sma_window_rejected(window):
    with pytest.raises((ValueError, TypeError)):
        calculate_sma(pd.Series([100.0, 105.0]), window=window)


@pytest.mark.parametrize("span", [0, -1, 2.5, True])
def test_invalid_ema_span_rejected(span):
    with pytest.raises((ValueError, TypeError)):
        calculate_ema(pd.Series([100.0, 105.0]), span=span)


def test_invalid_volatility_window_rejected():
    with pytest.raises(ValueError):
        calculate_volatility(pd.Series([100.0, 105.0]), window=1)


def test_invalid_periods_per_year_rejected():
    with pytest.raises(ValueError):
        calculate_volatility(
            pd.Series([100.0, 105.0]),
            periods_per_year=0,
        )


def test_single_observation_summary_rejected():
    with pytest.raises(ValueError):
        calculate_summary(pd.Series([100.0]))


def test_non_series_input_rejected():
    with pytest.raises(TypeError):
        calculate_returns([100.0, 105.0])
