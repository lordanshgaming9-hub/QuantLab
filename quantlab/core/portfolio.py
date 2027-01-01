import numpy as np
import pandas as pd


def _validate_returns(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("Returns cannot be empty")

    if returns.shape[1] < 1:
        raise ValueError("At least one asset is required")

    if returns.columns.hasnans:
        raise ValueError("Asset names cannot be missing")

    if not returns.columns.is_unique:
        raise ValueError("Asset names must be unique")

    if not returns.index.is_unique:
        raise ValueError("Return index must be unique")

    if not all(
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        for dtype in returns.dtypes
    ):
        raise TypeError("All asset returns must be numeric and non-boolean")

    values = returns.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Returns must contain only finite values")

    if (values < -1).any():
        raise ValueError("Returns cannot be below -100%")

    if len(returns) < 2:
        raise ValueError("At least two return observations are required")

    return returns.astype(float)


def _validate_weights(
    weights: pd.Series,
    assets: pd.Index,
) -> pd.Series:
    if not isinstance(weights, pd.Series):
        raise TypeError("Weights must be a pandas Series")

    if not weights.index.is_unique:
        raise ValueError("Weight asset names must be unique")

    if set(weights.index) != set(assets):
        raise ValueError("Weights must match the return asset names")

    if not pd.api.types.is_numeric_dtype(weights.dtype) or pd.api.types.is_bool_dtype(
        weights.dtype
    ):
        raise TypeError("Weights must be numeric and non-boolean")

    values = weights.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Weights must be finite")

    if (values < 0).any():
        raise ValueError("Negative weights are not supported")

    if not np.isclose(values.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1")

    return weights.reindex(assets).astype(float)


def calculate_portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Calculate portfolio returns from aligned asset returns and weights."""
    asset_returns = _validate_returns(asset_returns)
    weights = _validate_weights(weights, asset_returns.columns)

    return asset_returns.dot(weights).rename("portfolio_return")


def calculate_portfolio_cumulative_returns(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
) -> pd.Series:
    """Calculate compounded cumulative portfolio returns."""
    portfolio_returns = calculate_portfolio_returns(asset_returns, weights)

    with np.errstate(over="ignore", invalid="ignore"):
        cumulative_returns = (1 + portfolio_returns).cumprod() - 1

    if not np.isfinite(cumulative_returns.to_numpy(dtype=float)).all():
        raise ValueError("Cumulative portfolio returns must be finite")

    return cumulative_returns.rename("cumulative_return")


def calculate_portfolio_volatility(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """Calculate annualised portfolio volatility using sample covariance."""
    asset_returns = _validate_returns(asset_returns)
    weights = _validate_weights(weights, asset_returns.columns)

    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int):
        raise TypeError("Periods per year must be an integer")

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")

    covariance = asset_returns.cov().to_numpy()
    weight_values = weights.to_numpy()

    with np.errstate(over="ignore", invalid="ignore"):
        variance = weight_values @ covariance @ weight_values
        volatility = np.sqrt(max(variance, 0.0) * periods_per_year)

    if not np.isfinite([variance, volatility]).all():
        raise ValueError("Portfolio volatility must be finite")

    return float(volatility)


def calculate_correlation_matrix(
    asset_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate pairwise asset return correlations."""
    asset_returns = _validate_returns(asset_returns)

    scales = asset_returns.abs().max().replace(0.0, 1.0)
    normalized_returns = asset_returns.div(scales)

    return normalized_returns.corr()


def calculate_covariance_matrix(
    asset_returns: pd.DataFrame,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Calculate annualised asset return covariance."""
    asset_returns = _validate_returns(asset_returns)

    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int):
        raise TypeError("Periods per year must be an integer")

    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")

    with np.errstate(over="ignore", invalid="ignore"):
        covariance = asset_returns.cov() * periods_per_year

    if not np.isfinite(covariance.to_numpy(dtype=float)).all():
        raise ValueError("Covariance matrix must be finite")

    return covariance
