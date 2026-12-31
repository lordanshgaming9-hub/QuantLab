import numpy as np
import pandas as pd

from quantlab.core.analytics import (
    calculate_cumulative_returns,
    calculate_ema,
    calculate_returns,
    calculate_sma,
    calculate_volatility,
)


def _validate_windows(windows: tuple[int, ...], name: str) -> None:
    if not isinstance(windows, tuple):
        raise TypeError(f"{name} must be a tuple")

    if not windows:
        raise ValueError(f"{name} cannot be empty")

    for window in windows:
        if isinstance(window, bool) or not isinstance(window, int):
            raise TypeError(f"{name} values must be integers")
        if window <= 0:
            raise ValueError(f"{name} values must be positive")

    if len(set(windows)) != len(windows):
        raise ValueError(f"{name} values must be unique")


def build_price_features(
    ohlcv: pd.DataFrame,
    sma_windows: tuple[int, ...] = (20,),
    ema_spans: tuple[int, ...] = (20,),
    volatility_window: int = 20,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Build reproducible price-derived research features from OHLCV data."""
    if not isinstance(ohlcv, pd.DataFrame):
        raise TypeError("OHLCV data must be a pandas DataFrame")

    if ohlcv.empty:
        raise ValueError("OHLCV data cannot be empty")

    if not ohlcv.columns.is_unique:
        raise ValueError("OHLCV column names must be unique")

    required = {"date", "close"}
    missing = required - set(ohlcv.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    dates = pd.DatetimeIndex(
        pd.to_datetime(ohlcv["date"], errors="coerce", format="mixed")
    )
    if dates.isna().any():
        raise ValueError("Dates must be valid and non-missing")

    if not dates.is_unique:
        raise ValueError("Dates must be unique")

    if not dates.is_monotonic_increasing:
        raise ValueError("Dates must be in ascending order")

    close = ohlcv["close"]
    if (
        not pd.api.types.is_numeric_dtype(close.dtype)
        or pd.api.types.is_bool_dtype(close.dtype)
    ):
        raise TypeError("Closing prices must be numeric")

    values = close.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Closing prices must be finite")

    if (values <= 0).any():
        raise ValueError("Closing prices must be positive")

    _validate_windows(sma_windows, "SMA windows")
    _validate_windows(ema_spans, "EMA spans")

    if isinstance(volatility_window, bool) or not isinstance(
        volatility_window, int
    ):
        raise TypeError("Volatility window must be an integer")

    if volatility_window < 2:
        raise ValueError("Volatility window must be at least 2")

    if isinstance(periods_per_year, bool) or not isinstance(
        periods_per_year, int
    ):
        raise TypeError("Periods per year must be an integer")

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")

    prices = pd.Series(values, index=dates, name="close")

    features = pd.DataFrame(index=dates)
    features["close"] = prices
    features["returns"] = calculate_returns(prices)
    features["cumulative_returns"] = calculate_cumulative_returns(prices)

    for window in sma_windows:
        features[f"sma_{window}"] = calculate_sma(prices, window)

    for span in ema_spans:
        features[f"ema_{span}"] = calculate_ema(prices, span)

    features[f"volatility_{volatility_window}"] = calculate_volatility(
        prices,
        window=volatility_window,
        periods_per_year=periods_per_year,
    )

    return features
