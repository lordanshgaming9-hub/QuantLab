from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class OptimisationResult:
    weights: pd.Series
    expected_return: float
    annualised_volatility: float
    sharpe_ratio: float
    objective: str


def _validate_inputs(
    returns: pd.DataFrame,
    periods_per_year: int,
    risk_free_rate: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Returns must be a pandas DataFrame")
    if returns.empty or returns.shape[1] == 0:
        raise ValueError("Returns must contain observations and assets")
    if len(returns) < 2:
        raise ValueError("At least two observations are required")
    if not returns.columns.is_unique or returns.columns.hasnans:
        raise ValueError("Asset names must be unique and non-missing")
    if not returns.index.is_unique or returns.index.hasnans:
        raise ValueError("Return index must be unique and non-missing")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return index must be sorted")
    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_bool_dtype(dtype)
        for dtype in returns.dtypes
    ):
        raise TypeError("Returns must be numeric and non-boolean")

    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite")
    if (values < -1).any():
        raise ValueError("Returns cannot be below -100%")

    if isinstance(periods_per_year, bool) or not isinstance(
        periods_per_year, int
    ):
        raise TypeError("Periods per year must be an integer")
    if periods_per_year <= 0:
        raise ValueError("Periods per year must be positive")

    if isinstance(risk_free_rate, bool) or not isinstance(
        risk_free_rate, (int, float)
    ):
        raise TypeError("Risk-free rate must be numeric")
    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite")

    clean_returns = returns.astype(float)
    mean_returns = clean_returns.mean().to_numpy() * periods_per_year
    covariance = clean_returns.cov().to_numpy() * periods_per_year

    if not np.isfinite(mean_returns).all():
        raise ValueError("Expected returns must be finite")
    if not np.isfinite(covariance).all():
        raise ValueError("Covariance matrix must be finite")

    return clean_returns, mean_returns, covariance


def _portfolio_metrics(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    covariance: np.ndarray,
    risk_free_rate: float,
) -> tuple[float, float, float]:
    expected_return = float(weights @ mean_returns)
    variance = float(weights @ covariance @ weights)
    volatility = float(np.sqrt(max(variance, 0.0)))

    excess_return = expected_return - risk_free_rate
    sharpe = (
        excess_return / volatility if volatility > 0 else 0.0
    )

    if not np.isfinite([expected_return, variance, volatility, sharpe]).all():
        raise ValueError("Portfolio metrics must be finite")

    return expected_return, volatility, float(sharpe)


def optimise_portfolio(
    returns: pd.DataFrame,
    objective: str = "minimum_variance",
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> OptimisationResult:
    """Optimise long-only portfolio weights that sum to one."""
    if objective not in {"minimum_variance", "maximum_sharpe"}:
        raise ValueError("Unsupported optimisation objective")

    clean_returns, mean_returns, covariance = _validate_inputs(
        returns, periods_per_year, risk_free_rate
    )

    asset_count = clean_returns.shape[1]
    initial_weights = np.full(asset_count, 1.0 / asset_count)

    constraints = [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0}
    ]
    bounds = [(0.0, 1.0)] * asset_count

    if objective == "minimum_variance":
        def objective_function(weights: np.ndarray) -> float:
            return float(weights @ covariance @ weights)
    else:
        def objective_function(weights: np.ndarray) -> float:
            _, volatility, sharpe = _portfolio_metrics(
                weights, mean_returns, covariance, risk_free_rate
            )
            return -sharpe if volatility > 0 else 1e10

    result = minimize(
        objective_function,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        raise RuntimeError(
            f"Portfolio optimisation failed: {result.message}"
        )

    weights = np.asarray(result.x, dtype=float)
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()

    expected_return, volatility, sharpe = _portfolio_metrics(
        weights, mean_returns, covariance, risk_free_rate
    )

    return OptimisationResult(
        weights=pd.Series(weights, index=clean_returns.columns, name="weight"),
        expected_return=expected_return,
        annualised_volatility=volatility,
        sharpe_ratio=sharpe,
        objective=objective,
    )


def build_efficient_frontier(
    returns: pd.DataFrame,
    points: int = 25,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    """Generate minimum-variance portfolios across target returns."""
    if isinstance(points, bool) or not isinstance(points, int):
        raise TypeError("Points must be an integer")
    if points < 2:
        raise ValueError("At least two frontier points are required")

    clean_returns, mean_returns, covariance = _validate_inputs(
        returns, periods_per_year, risk_free_rate
    )

    asset_count = clean_returns.shape[1]
    minimum_return = float(mean_returns.min())
    maximum_return = float(mean_returns.max())
    targets = np.linspace(minimum_return, maximum_return, points)

    equal_weights = np.full(asset_count, 1.0 / asset_count)
    equal_return = float(equal_weights @ mean_returns)
    maximum_index = int(np.argmax(mean_returns))
    maximum_weights = np.zeros(asset_count)
    maximum_weights[maximum_index] = 1.0

    frontier = []

    for target in targets:
        if target <= equal_return:
            initial_weights = equal_weights.copy()
        elif maximum_return > equal_return:
            fraction = (target - equal_return) / (
                maximum_return - equal_return
            )
            initial_weights = (
                (1.0 - fraction) * equal_weights
                + fraction * maximum_weights
            )
        else:
            initial_weights = equal_weights.copy()

        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: np.sum(weights) - 1.0,
            },
            {
                "type": "ineq",
                "fun": lambda weights, target=target: (
                    weights @ mean_returns - target
                ),
            },
        ]

        result = minimize(
            lambda weights: float(weights @ covariance @ weights),
            initial_weights,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * asset_count,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )

        if not result.success:
            raise RuntimeError(
                f"Efficient frontier optimisation failed: {result.message}"
            )

        weights = np.clip(result.x, 0.0, 1.0)
        weights /= weights.sum()

        expected_return, volatility, sharpe = _portfolio_metrics(
            weights, mean_returns, covariance, risk_free_rate
        )

        row = {
            "expected_return": expected_return,
            "annualised_volatility": volatility,
            "sharpe_ratio": sharpe,
        }
        row.update({
            f"weight__{asset}": float(weight)
            for asset, weight in zip(clean_returns.columns, weights)
        })
        frontier.append(row)

    return pd.DataFrame(frontier)
