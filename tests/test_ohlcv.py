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


def test_empty_dataset_is_rejected(tmp_path):
    file = tmp_path / "empty.csv"

    pd.DataFrame(columns=[
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_non_numeric_prices_are_rejected(tmp_path):
    file = tmp_path / "non_numeric.csv"

    pd.DataFrame({
        "date": ["2025-01-01"],
        "open": ["invalid"],
        "high": [105],
        "low": [98],
        "close": [103],
        "volume": [1000],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_infinite_values_are_rejected(tmp_path):
    file = tmp_path / "infinite.csv"

    pd.DataFrame({
        "date": ["2025-01-01"],
        "open": [100],
        "high": [105],
        "low": [98],
        "close": [103],
        "volume": [float("inf")],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_negative_volume_is_rejected(tmp_path):
    file = tmp_path / "negative_volume.csv"

    pd.DataFrame({
        "date": ["2025-01-01"],
        "open": [100],
        "high": [105],
        "low": [98],
        "close": [103],
        "volume": [-100],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_invalid_dates_are_rejected(tmp_path):
    file = tmp_path / "invalid_dates.csv"

    pd.DataFrame({
        "date": ["not-a-date"],
        "open": [100],
        "high": [105],
        "low": [98],
        "close": [103],
        "volume": [1000],
    }).to_csv(file, index=False)

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)


def test_duplicate_normalized_columns_are_rejected(tmp_path):
    file = tmp_path / "duplicate_columns.csv"

    file.write_text(
        "date,open,high,low,close, Close ,volume\n"
        "2025-01-01,100,105,98,103,103,1000\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError):
        load_ohlcv_csv(file)
