import numpy as np
import pandas as pd
import pytest

from quantlab.core.risk import (
    calculate_calmar_ratio,
    calculate_maximum_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)


@pytest.fixture
def returns():
    return pd.Series([0.02, -0.01, 0.03, -0.02, 0.01])


def test_maximum_drawdown():
    result = calculate_maximum_drawdown(
        pd.Series([0.10, -0.20, 0.10])
    )
    assert result == pytest.approx(-0.20)


def test_maximum_drawdown_initial_loss():
    result = calculate_maximum_drawdown(
        pd.Series([-0.10, 0.05])
    )
    assert result == pytest.approx(-0.10)


def test_maximum_drawdown_no_losses():
    result = calculate_maximum_drawdown(
        pd.Series([0.05, 0.10, 0.03])
    )
    assert result == pytest.approx(0.0)


def test_sharpe_ratio(returns):
    result = calculate_sharpe_ratio(
        returns,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    assert result == pytest.approx(expected)


def test_sharpe_ratio_zero_volatility():
    result = calculate_sharpe_ratio(
        pd.Series([0.01, 0.01, 0.01])
    )
    assert result is None


def test_sortino_ratio(returns):
    result = calculate_sortino_ratio(
        returns,
        risk_free_rate=0.0,
        periods_per_year=252,
    )
    downside = np.minimum(returns.to_numpy(), 0.0)
    downside_deviation = np.sqrt(np.mean(downside**2))
    expected = returns.mean() / downside_deviation * np.sqrt(252)

    assert result == pytest.approx(expected)


def test_sortino_ratio_without_downside():
    result = calculate_sortino_ratio(
        pd.Series([0.01, 0.02, 0.03])
    )
    assert result is None


def test_calmar_ratio():
    values = pd.Series([0.10, -0.20, 0.10])

    result = calculate_calmar_ratio(
        values,
        periods_per_year=252,
    )

    total_return = (1 + values).prod() - 1
    annualised_return = (1 + total_return) ** (252 / len(values)) - 1
    expected = annualised_return / 0.20

    assert result == pytest.approx(expected)


def test_calmar_ratio_without_drawdown():
    result = calculate_calmar_ratio(
        pd.Series([0.01, 0.02, 0.03])
    )
    assert result is None


def test_empty_returns_rejected():
    with pytest.raises(ValueError):
        calculate_maximum_drawdown(pd.Series(dtype=float))


def test_non_finite_returns_rejected():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            pd.Series([0.01, np.nan, 0.02])
        )


def test_returns_below_negative_one_rejected():
    with pytest.raises(ValueError):
        calculate_maximum_drawdown(
            pd.Series([0.01, -1.01])
        )


def test_duplicate_index_rejected():
    values = pd.Series([0.01, 0.02], index=[0, 0])

    with pytest.raises(ValueError):
        calculate_maximum_drawdown(values)


def test_invalid_annualisation_rejected():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            pd.Series([0.01, 0.02]),
            periods_per_year=0,
        )


def test_non_series_input_rejected():
    with pytest.raises(TypeError):
        calculate_maximum_drawdown([0.01, 0.02])


def test_numeric_string_returns_rejected():
    with pytest.raises(TypeError):
        calculate_maximum_drawdown(
            pd.Series(["0.01", "0.02"])
        )


def test_boolean_returns_rejected():
    with pytest.raises(TypeError):
        calculate_maximum_drawdown(
            pd.Series([True, False])
        )


def test_boolean_risk_free_rate_rejected():
    with pytest.raises(TypeError):
        calculate_sharpe_ratio(
            pd.Series([0.01, 0.02]),
            risk_free_rate=True,
        )


def test_non_numeric_risk_free_rate_rejected():
    with pytest.raises(TypeError):
        calculate_sharpe_ratio(
            pd.Series([0.01, 0.02]),
            risk_free_rate="0.05",
        )


def test_non_finite_risk_free_rate_rejected():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            pd.Series([0.01, 0.02]),
            risk_free_rate=float("inf"),
        )


def test_calmar_ratio_total_loss():
    result = calculate_calmar_ratio(
        pd.Series([-1.0, 0.10]),
        periods_per_year=2,
    )

    assert result == pytest.approx(-1.0)
