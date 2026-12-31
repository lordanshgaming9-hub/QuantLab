import numpy as np
import pandas as pd
import pytest

from quantlab.research.features import build_price_features


@pytest.fixture
def ohlcv():
    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2026-01-01",
                periods=30,
                freq="D",
            ),
            "open": np.arange(100.0, 130.0),
            "high": np.arange(102.0, 132.0),
            "low": np.arange(99.0, 129.0),
            "close": np.arange(101.0, 131.0),
            "volume": np.full(30, 1000),
        }
    )


def test_build_price_features(ohlcv):
    result = build_price_features(
        ohlcv,
        sma_windows=(5, 10),
        ema_spans=(5, 10),
        volatility_window=5,
    )

    expected_columns = {
        "close",
        "returns",
        "cumulative_returns",
        "sma_5",
        "sma_10",
        "ema_5",
        "ema_10",
        "volatility_5",
    }

    assert set(result.columns) == expected_columns
    assert len(result) == len(ohlcv)


def test_feature_timestamps_are_preserved(ohlcv):
    result = build_price_features(ohlcv)

    expected = pd.DatetimeIndex(ohlcv["date"])

    assert result.index.equals(expected)


def test_feature_calculations(ohlcv):
    result = build_price_features(
        ohlcv,
        sma_windows=(5,),
        ema_spans=(5,),
        volatility_window=5,
    )

    assert result["close"].iloc[-1] == 130.0
    assert result["returns"].iloc[1] == pytest.approx(
        102.0 / 101.0 - 1
    )
    assert result["sma_5"].iloc[-1] == pytest.approx(128.0)
    assert np.isfinite(result["ema_5"]).all()
    assert np.isfinite(result["volatility_5"].dropna()).all()


def test_default_feature_configuration(ohlcv):
    result = build_price_features(ohlcv)

    assert "sma_20" in result.columns
    assert "ema_20" in result.columns
    assert "volatility_20" in result.columns


def test_empty_ohlcv_rejected():
    with pytest.raises(ValueError):
        build_price_features(pd.DataFrame())


def test_non_dataframe_input_rejected():
    with pytest.raises(TypeError):
        build_price_features([])


def test_missing_required_columns_rejected():
    frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=2)})

    with pytest.raises(ValueError, match="Missing required columns"):
        build_price_features(frame)


def test_duplicate_dates_rejected(ohlcv):
    ohlcv.loc[1, "date"] = ohlcv.loc[0, "date"]

    with pytest.raises(ValueError, match="unique"):
        build_price_features(ohlcv)


def test_unsorted_dates_rejected(ohlcv):
    ohlcv.loc[[0, 1], "date"] = ohlcv.loc[[1, 0], "date"].to_numpy()

    with pytest.raises(ValueError, match="ascending"):
        build_price_features(ohlcv)


@pytest.mark.parametrize(
    "value",
    [0.0, -10.0, np.nan, np.inf, -np.inf],
)
def test_invalid_closing_prices_rejected(ohlcv, value):
    ohlcv.loc[0, "close"] = value

    with pytest.raises(ValueError):
        build_price_features(ohlcv)


def test_non_numeric_closing_prices_rejected(ohlcv):
    ohlcv["close"] = ohlcv["close"].astype(object)
    ohlcv.loc[0, "close"] = "invalid"

    with pytest.raises(TypeError):
        build_price_features(ohlcv)


@pytest.mark.parametrize(
    "windows",
    [
        (),
        (0,),
        (-1,),
        (2.5,),
        (True,),
        (5, 5),
    ],
)
def test_invalid_sma_windows_rejected(ohlcv, windows):
    with pytest.raises((TypeError, ValueError)):
        build_price_features(ohlcv, sma_windows=windows)


@pytest.mark.parametrize(
    "spans",
    [
        (),
        (0,),
        (-1,),
        (2.5,),
        (True,),
        (5, 5),
    ],
)
def test_invalid_ema_spans_rejected(ohlcv, spans):
    with pytest.raises((TypeError, ValueError)):
        build_price_features(ohlcv, ema_spans=spans)


@pytest.mark.parametrize(
    "window",
    [0, 1, -1, 2.5, True],
)
def test_invalid_volatility_window_rejected(ohlcv, window):
    with pytest.raises((TypeError, ValueError)):
        build_price_features(ohlcv, volatility_window=window)


@pytest.mark.parametrize(
    "periods",
    [0, -1, 2.5, True],
)
def test_invalid_periods_per_year_rejected(ohlcv, periods):
    with pytest.raises((TypeError, ValueError)):
        build_price_features(ohlcv, periods_per_year=periods)


def test_duplicate_columns_rejected(ohlcv):
    ohlcv.columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "close",
    ]

    with pytest.raises(ValueError, match="column names must be unique"):
        build_price_features(ohlcv)


def test_invalid_dates_rejected(ohlcv):
    ohlcv["date"] = ohlcv["date"].astype(object)
    ohlcv.loc[0, "date"] = "not-a-date"

    with pytest.raises(ValueError, match="valid and non-missing"):
        build_price_features(ohlcv)


def test_missing_dates_rejected(ohlcv):
    ohlcv.loc[0, "date"] = pd.NaT

    with pytest.raises(ValueError, match="valid and non-missing"):
        build_price_features(ohlcv)
