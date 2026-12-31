from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        for name, value in (
            ("Fee", self.fee_bps),
            ("Slippage", self.slippage_bps),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

        if isinstance(self.periods_per_year, bool) or not isinstance(self.periods_per_year, int):
            raise TypeError("Periods per year must be an integer")
        if self.periods_per_year <= 0:
            raise ValueError("Periods per year must be positive")


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    metrics: dict[str, float | int]


def run_backtest(
    ohlcv: pd.DataFrame,
    signals: pd.Series,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Backtest long-only target exposures using next-period execution."""
    if config is None:
        config = BacktestConfig()
    if not isinstance(config, BacktestConfig):
        raise TypeError("Config must be a BacktestConfig")

    if not isinstance(ohlcv, pd.DataFrame):
        raise TypeError("OHLCV data must be a pandas DataFrame")
    if not ohlcv.columns.is_unique:
        raise ValueError("OHLCV columns must be unique")
    if ohlcv.empty or "close" not in ohlcv.columns:
        raise ValueError("OHLCV data must contain close prices")

    if not isinstance(signals, pd.Series):
        raise TypeError("Signals must be a pandas Series")
    if signals.empty or not signals.index.is_unique:
        raise ValueError("Signals must be non-empty with a unique index")
    if ohlcv.index.hasnans:
        raise ValueError("OHLCV index must not contain missing values")
    if not ohlcv.index.is_unique:
        raise ValueError("OHLCV index must be unique")
    if not ohlcv.index.is_monotonic_increasing:
        raise ValueError("OHLCV index must be sorted")
    if not signals.index.equals(ohlcv.index):
        raise ValueError("Signal index must exactly match OHLCV index")

    close = ohlcv["close"]
    if not pd.api.types.is_numeric_dtype(close.dtype) or pd.api.types.is_bool_dtype(close.dtype):
        raise TypeError("Closing prices must be numeric")

    prices = close.to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Closing prices must be finite and positive")

    if not pd.api.types.is_numeric_dtype(signals.dtype) or pd.api.types.is_bool_dtype(
        signals.dtype
    ):
        raise TypeError("Signals must be numeric and non-boolean")

    values = signals.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Signals must be finite")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Signals must be between 0 and 1")

    target_exposure = pd.Series(values, index=signals.index, name="target_exposure")
    positions = target_exposure.shift(1).fillna(0.0)
    asset_returns = close.pct_change(fill_method=None).fillna(0.0)
    if not np.isfinite(asset_returns.to_numpy(dtype=float)).all():
        raise ValueError("Asset returns must be finite")

    turnover = positions.diff().abs()
    turnover.iloc[0] = positions.iloc[0]
    cost_rate = (config.fee_bps + config.slippage_bps) / 10_000
    transaction_costs = turnover * cost_rate

    strategy_returns = positions * asset_returns - transaction_costs
    if (strategy_returns <= -1).any():
        raise ValueError("Strategy returns must remain above -100%")

    with np.errstate(over="ignore", invalid="ignore"):
        equity = (1 + strategy_returns).cumprod()

    if not np.isfinite(equity.to_numpy(dtype=float)).all():
        raise ValueError("Equity curve must be finite")
    running_peak = equity.cummax().clip(lower=1.0)
    drawdown = equity / running_peak - 1.0

    observations = len(strategy_returns)
    total_return = float(equity.iloc[-1] - 1.0)
    annualised_return = float(equity.iloc[-1] ** (config.periods_per_year / observations) - 1)
    volatility = (
        float(strategy_returns.std(ddof=1) * np.sqrt(config.periods_per_year))
        if observations > 1
        else 0.0
    )

    standard_deviation = strategy_returns.std(ddof=1)
    sharpe = (
        float(strategy_returns.mean() / standard_deviation * np.sqrt(config.periods_per_year))
        if pd.notna(standard_deviation) and standard_deviation > 0
        else 0.0
    )

    metric_values = [
        total_return,
        annualised_return,
        volatility,
        sharpe,
        float(drawdown.min()),
        float(turnover.sum()),
        float(transaction_costs.sum()),
    ]
    if not np.isfinite(metric_values).all():
        raise ValueError("Backtest metrics must be finite")

    metrics = {
        "observations": observations,
        "total_return": total_return,
        "annualised_return": annualised_return,
        "annualised_volatility": volatility,
        "sharpe_ratio": sharpe,
        "maximum_drawdown": float(drawdown.min()),
        "total_turnover": float(turnover.sum()),
        "total_transaction_costs": float(transaction_costs.sum()),
    }

    equity_curve = pd.DataFrame(
        {
            "close": close,
            "signal": target_exposure,
            "position": positions,
            "asset_return": asset_returns,
            "turnover": turnover,
            "transaction_cost": transaction_costs,
            "strategy_return": strategy_returns,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=ohlcv.index,
    )

    return BacktestResult(equity_curve, metrics)
