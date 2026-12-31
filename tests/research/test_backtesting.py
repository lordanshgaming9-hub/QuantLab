import numpy as np
import pandas as pd
import pytest

from quantlab.research.backtesting import (
    BacktestConfig,
    run_backtest,
)


@pytest.fixture
def market_data():
    index = pd.date_range("2025-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "close": [100.0, 110.0, 105.0, 115.0, 120.0],
        },
        index=index,
    )


def test_backtest_returns_expected_columns(market_data):
    signals = pd.Series(1.0, index=market_data.index)

    result = run_backtest(market_data, signals)

    assert list(result.equity_curve.columns) == [
        "close",
        "signal",
        "position",
        "asset_return",
        "turnover",
        "transaction_cost",
        "strategy_return",
        "equity",
        "drawdown",
    ]


def test_signals_execute_one_period_later(market_data):
    signals = pd.Series(1.0, index=market_data.index)

    result = run_backtest(
        market_data,
        signals,
        BacktestConfig(fee_bps=5, slippage_bps=2),
    )

    assert result.equity_curve["position"].tolist() == [
        0.0, 1.0, 1.0, 1.0, 1.0
    ]


def test_first_period_has_no_exposure(market_data):
    signals = pd.Series(1.0, index=market_data.index)

    result = run_backtest(market_data, signals)

    assert result.equity_curve["strategy_return"].iloc[0] == 0.0


def test_transaction_costs_are_applied(market_data):
    signals = pd.Series(1.0, index=market_data.index)

    result = run_backtest(
        market_data,
        signals,
        BacktestConfig(fee_bps=10, slippage_bps=5),
    )

    assert result.metrics["total_transaction_costs"] > 0


def test_zero_exposure_produces_zero_returns(market_data):
    signals = pd.Series(0.0, index=market_data.index)

    result = run_backtest(market_data, signals)

    assert np.allclose(result.equity_curve["strategy_return"], 0.0)
    assert result.metrics["total_return"] == 0.0


def test_metrics_are_present(market_data):
    signals = pd.Series(1.0, index=market_data.index)

    result = run_backtest(market_data, signals)

    expected = {
        "observations",
        "total_return",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio",
        "maximum_drawdown",
        "total_turnover",
        "total_transaction_costs",
    }

    assert set(result.metrics) == expected


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError):
        BacktestConfig(fee_bps=-1)

    with pytest.raises(ValueError):
        BacktestConfig(slippage_bps=-1)

    with pytest.raises(ValueError):
        BacktestConfig(periods_per_year=0)


def test_invalid_signal_exposure_is_rejected(market_data):
    signals = pd.Series(1.5, index=market_data.index)

    with pytest.raises(ValueError):
        run_backtest(market_data, signals)


def test_non_finite_signals_are_rejected(market_data):
    signals = pd.Series(1.0, index=market_data.index)
    signals.iloc[2] = np.nan

    with pytest.raises(ValueError):
        run_backtest(market_data, signals)


def test_overflowing_asset_returns_are_rejected():
    index = pd.date_range("2025-01-01", periods=3, freq="D")
    data = pd.DataFrame({"close": [1e-300, 1e300, 1e300]}, index=index)
    signals = pd.Series(1.0, index=index)

    with pytest.raises(ValueError, match="finite"):
        run_backtest(data, signals)


def test_invalid_prices_are_rejected(market_data):
    market_data.loc[market_data.index[2], "close"] = 0.0
    signals = pd.Series(1.0, index=market_data.index)

    with pytest.raises(ValueError):
        run_backtest(market_data, signals)


def test_mismatched_signal_index_is_rejected(market_data):
    signals = pd.Series(
        1.0,
        index=pd.date_range("2025-02-01", periods=5, freq="D"),
    )

    with pytest.raises(ValueError):
        run_backtest(market_data, signals)


def test_invalid_input_types_are_rejected(market_data):
    with pytest.raises(TypeError):
        run_backtest([], pd.Series([1.0]))

    with pytest.raises(TypeError):
        run_backtest(market_data, [1.0])


def test_results_are_reproducible(market_data):
    signals = pd.Series(0.5, index=market_data.index)

    first = run_backtest(market_data, signals)
    second = run_backtest(market_data, signals)

    pd.testing.assert_frame_equal(
        first.equity_curve,
        second.equity_curve,
    )
    assert first.metrics == second.metrics


def test_unsorted_market_data_is_rejected(market_data):
    unsorted = market_data.iloc[::-1]
    signals = pd.Series(1.0, index=unsorted.index)

    with pytest.raises(ValueError, match="sorted"):
        run_backtest(unsorted, signals)


def test_strategy_loss_at_or_below_100_percent_is_rejected():
    index = pd.date_range("2025-01-01", periods=3, freq="D")
    data = pd.DataFrame({"close": [100.0, 100.0, 0.01]}, index=index)
    signals = pd.Series([1.0, 1.0, 1.0], index=index)

    with pytest.raises(ValueError, match="above -100%"):
        run_backtest(
            data,
            signals,
            BacktestConfig(fee_bps=10000, slippage_bps=0),
        )


def test_duplicate_ohlcv_columns_are_rejected(market_data):
    duplicate_columns = pd.concat(
        [market_data, market_data["close"]],
        axis=1,
    )
    duplicate_columns.columns = ["close", "close"]

    signals = pd.Series(1.0, index=market_data.index)

    with pytest.raises(ValueError, match="columns must be unique"):
        run_backtest(duplicate_columns, signals)


def test_missing_timestamps_are_rejected():
    index = pd.DatetimeIndex(
        ["2025-01-01", None, "2025-01-03"]
    )
    data = pd.DataFrame(
        {"close": [100.0, 101.0, 102.0]},
        index=index,
    )
    signals = pd.Series(1.0, index=index)

    with pytest.raises(ValueError, match="missing values"):
        run_backtest(data, signals)


def test_backtest_rejects_equity_curve_overflow():
    index = pd.date_range("2025-01-01", periods=5, freq="D")
    data = pd.DataFrame(
        {"close": [1e-150, 1e150, 1e-150, 1e150, 1e-150]},
        index=index,
    )
    signals = pd.Series([1.0, 0.0, 1.0, 0.0, 0.0], index=index)

    with pytest.raises(ValueError, match="finite"):
        run_backtest(data, signals)
