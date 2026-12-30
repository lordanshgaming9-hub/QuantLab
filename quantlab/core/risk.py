import numpy as np
import pandas as pd


def _validate_returns(returns: pd.Series) -> pd.Series:
    if not isinstance(returns, pd.Series):
        raise TypeError("Returns must be a pandas Series")

    if returns.empty:
        raise ValueError("Returns cannot be empty")

    if not returns.index.is_unique:
        raise ValueError("Return index must be unique")

    if pd.api.types.is_bool_dtype(returns.dtype):
        raise TypeError("Boolean returns are not supported")

    if not pd.api.types.is_numeric_dtype(returns.dtype):
        raise TypeError("Returns must contain numeric values")

    try:
        values = returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Returns must be numeric") from error

    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite")

    if (values < -1).any():
        raise ValueError("Returns cannot be below -100%")

    return pd.Series(values, index=returns.index, name=returns.name)


def _validate_periods(periods_per_year: int) -> None:
    if isinstance(periods_per_year, bool) or not isinstance(
        periods_per_year, int
    ):
        raise TypeError("Periods per year must be an integer")

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")


def _validate_risk_free_rate(risk_free_rate: float) -> None:
    if isinstance(risk_free_rate, bool) or not isinstance(
        risk_free_rate, (int, float, np.integer, np.floating)
    ):
        raise TypeError("Risk-free rate must be numeric")

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite")


def calculate_maximum_drawdown(returns: pd.Series) -> float:
    """Calculate the largest peak-to-trough decline in compounded wealth."""
    returns = _validate_returns(returns)

    wealth = (1 + returns).cumprod()
    running_peak = wealth.cummax().clip(lower=1.0)
    drawdowns = wealth / running_peak - 1

    return float(drawdowns.min())


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float | None:
    """Calculate annualised Sharpe ratio using an annual risk-free rate."""
    returns = _validate_returns(returns)
    _validate_periods(periods_per_year)
    _validate_risk_free_rate(risk_free_rate)

    excess_returns = returns - risk_free_rate / periods_per_year
    standard_deviation = excess_returns.std(ddof=1)

    if pd.isna(standard_deviation) or standard_deviation == 0:
        return None

    return float(
        excess_returns.mean()
        / standard_deviation
        * np.sqrt(periods_per_year)
    )


def calculate_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float | None:
    """Calculate annualised Sortino ratio using downside deviation."""
    returns = _validate_returns(returns)
    _validate_periods(periods_per_year)
    _validate_risk_free_rate(risk_free_rate)

    target_return = risk_free_rate / periods_per_year
    excess_returns = returns - target_return

    downside_returns = np.minimum(
        excess_returns.to_numpy(dtype=float),
        0.0,
    )
    downside_deviation = np.sqrt(np.mean(downside_returns**2))

    if downside_deviation == 0:
        return None

    return float(
        excess_returns.mean()
        / downside_deviation
        * np.sqrt(periods_per_year)
    )


def calculate_calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 252,
) -> float | None:
    """Calculate annualised compounded return divided by maximum drawdown."""
    returns = _validate_returns(returns)
    _validate_periods(periods_per_year)

    maximum_drawdown = abs(calculate_maximum_drawdown(returns))

    if maximum_drawdown == 0:
        return None

    total_return = float((1 + returns).prod() - 1)

    annualised_return = (
        (1 + total_return) ** (periods_per_year / len(returns)) - 1
    )

    return float(annualised_return / maximum_drawdown)
