import numpy as np
import pandas as pd


def _validate_prices(prices: pd.Series) -> None:
    if not isinstance(prices, pd.Series):
        raise TypeError("Prices must be a pandas Series")

    if prices.empty:
        raise ValueError("Price series cannot be empty")

    if not prices.index.is_unique:
        raise ValueError("Price index must be unique")

    try:
        values = prices.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Prices must be numeric") from error

    if not np.isfinite(values).all():
        raise ValueError("Prices must be finite")

    if (values <= 0).any():
        raise ValueError("Prices must be positive")


def _validate_window(window: int, name: str = "Window") -> None:
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(f"{name} must be an integer")

    if window <= 0:
        raise ValueError(f"{name} must be positive")


def calculate_returns(prices: pd.Series) -> pd.Series:
    _validate_prices(prices)
    return prices.pct_change(fill_method=None)


def calculate_cumulative_returns(prices: pd.Series) -> pd.Series:
    returns = calculate_returns(prices)
    return (1 + returns.fillna(0)).cumprod() - 1


def calculate_sma(
    prices: pd.Series,
    window: int = 20,
) -> pd.Series:
    _validate_prices(prices)
    _validate_window(window)

    return prices.rolling(window=window).mean()


def calculate_ema(
    prices: pd.Series,
    span: int = 20,
) -> pd.Series:
    _validate_prices(prices)
    _validate_window(span, "Span")

    return prices.ewm(span=span, adjust=False).mean()


def calculate_volatility(
    prices: pd.Series,
    window: int = 20,
    periods_per_year: int = 252,
) -> pd.Series:
    _validate_prices(prices)
    _validate_window(window)

    if window < 2:
        raise ValueError("Window must be at least 2")

    _validate_window(periods_per_year, "Periods per year")

    returns = calculate_returns(prices)

    return returns.rolling(window=window).std() * np.sqrt(periods_per_year)


def calculate_summary(prices: pd.Series) -> dict:
    _validate_prices(prices)

    returns = calculate_returns(prices).dropna()

    if returns.empty:
        raise ValueError("At least two prices are required")

    return {
        "observations": len(prices),
        "mean_return": float(returns.mean()),
        "median_return": float(returns.median()),
        "return_std": float(returns.std()),
        "minimum_price": float(prices.min()),
        "maximum_price": float(prices.max()),
        "total_return": float((prices.iloc[-1] / prices.iloc[0]) - 1),
    }
