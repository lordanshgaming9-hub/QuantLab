import pandas as pd
import pytest

from quantlab.data.ohlcv import (
    DatasetValidationError,
    load_ohlcv_csv,
)


def test_valid_dataset_is_sorted(tmp_path):
    file = tmp_path / "sample.csv"

    pd.DataFrame({
        "date": ["2025-01-02", "2025-01-01"],
        "open": [102, 100],
        "high": [105, 103],
        "low": [99, 98],
        "close": [104, 101],
        "volume": [1000, 1200],
    }).to_csv(file, index=False)

    result = load_ohlcv_csv(file)

    assert len(result) == 2
    assert result["date"].is_monotonic_increasing


def test_missing_columns_are_rejected(tmp_path):
    file = tmp_path / "invalid.csv"

    pd.DataFrame({
        "date": ["2025-01-01"],
        "close": [100],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_duplicate_dates_are_rejected(tmp_path):
    file = tmp_path / "duplicate.csv"

    pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01"],
        "open": [100, 101],
        "high": [105, 106],
        "low": [98, 99],
        "close": [103, 104],
        "volume": [1000, 1200],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_invalid_ohlc_is_rejected(tmp_path):
    file = tmp_path / "invalid_prices.csv"

    pd.DataFrame({
        "date": ["2025-01-01"],
        "open": [100],
        "high": [95],
        "low": [98],
        "close": [103],
        "volume": [1000],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)
