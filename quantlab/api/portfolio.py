import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, StrictFloat, StrictInt

from quantlab.core.portfolio import (
    calculate_correlation_matrix,
    calculate_covariance_matrix,
    calculate_portfolio_cumulative_returns,
    calculate_portfolio_returns,
    calculate_portfolio_volatility,
)

router = APIRouter(prefix="/portfolio", tags=["Portfolio"])

Numeric = StrictFloat | StrictInt


class AssetReturnsRequest(BaseModel):
    asset_returns: dict[str, list[Numeric]]


class PortfolioRequest(AssetReturnsRequest):
    weights: dict[str, Numeric]


def build_returns_dataframe(request: AssetReturnsRequest) -> pd.DataFrame:
    try:
        if not request.asset_returns:
            raise ValueError("At least one asset is required")

        lengths = {len(values) for values in request.asset_returns.values()}

        if len(lengths) != 1:
            raise ValueError("All assets must have the same number of observations")

        returns = pd.DataFrame(request.asset_returns, dtype=float)

        if returns.empty:
            raise ValueError("Asset returns cannot be empty")

        return returns

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


def build_weights_series(request: PortfolioRequest) -> pd.Series:
    try:
        return pd.Series(request.weights, dtype=float)
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


@router.post("/analyse")
def analyse_portfolio(request: PortfolioRequest):
    returns = build_returns_dataframe(request)

    if set(request.weights) != set(returns.columns):
        raise HTTPException(
            status_code=422,
            detail="Weights must match all supplied asset names",
        )

    weights = build_weights_series(request)

    try:
        portfolio_returns = calculate_portfolio_returns(
            returns,
            weights,
        )

        cumulative_returns = calculate_portfolio_cumulative_returns(
            returns,
            weights,
        )

        volatility = calculate_portfolio_volatility(
            returns,
            weights,
        )

        return {
            "assets": list(returns.columns),
            "observations": len(returns),
            "weights": weights.to_dict(),
            "portfolio_metrics": {
                "mean_periodic_return": float(portfolio_returns.mean()),
                "total_return": float(cumulative_returns.iloc[-1]),
                "annualised_volatility": volatility,
            },
            "data_quality": {
                "sufficient_observations": len(returns) >= 30,
                "warning": (
                    None
                    if len(returns) >= 30
                    else ("Fewer than 30 observations. Annualised metrics may be unstable.")
                ),
            },
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


@router.post("/correlation")
def portfolio_correlation(request: AssetReturnsRequest):
    returns = build_returns_dataframe(request)

    try:
        matrix = calculate_correlation_matrix(returns)
        safe_matrix = matrix.astype(object).where(
            pd.notna(matrix),
            None,
        )

        return {
            "assets": list(matrix.columns),
            "correlation_matrix": safe_matrix.to_dict(),
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


@router.post("/covariance")
def portfolio_covariance(
    request: AssetReturnsRequest,
    periods_per_year: int = Query(default=252, ge=1, le=1000),
):
    returns = build_returns_dataframe(request)

    try:
        matrix = calculate_covariance_matrix(
            returns,
            periods_per_year,
        )

        return {
            "assets": list(matrix.columns),
            "periods_per_year": periods_per_year,
            "covariance_matrix": matrix.to_dict(),
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
