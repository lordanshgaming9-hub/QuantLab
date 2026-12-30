from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


class DatasetValidationError(ValueError):
    """Raised when a financial dataset fails validation."""


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a historical OHLCV CSV dataset."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Unable to read CSV: {exc}"
        ) from exc

    frame.columns = [
        str(column).strip().lower()
        for column in frame.columns
    ]

    if len(frame.columns) != len(set(frame.columns)):
        raise DatasetValidationError("Duplicate column names detected.")

    missing = set(REQUIRED_COLUMNS) - set(frame.columns)

    if missing:
        raise DatasetValidationError(
            f"Missing required columns: {sorted(missing)}"
        )

    frame = frame[REQUIRED_COLUMNS].copy()
    if frame.empty:
        raise DatasetValidationError("Dataset contains no observations.")

    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="coerce",
        utc=True,
    )

    if frame["date"].isna().any():
        raise DatasetValidationError("Invalid or missing dates detected.")

    numeric_columns = [
        "open", "high", "low", "close", "volume"
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    values = frame[numeric_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise DatasetValidationError(
            "Missing or non-finite numerical values detected."
        )

    if (frame[numeric_columns] < 0).any().any():
        raise DatasetValidationError(
            "Negative financial values detected."
        )

    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise DatasetValidationError(
            "OHLC prices must be greater than zero."
        )

    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise DatasetValidationError("Invalid high prices detected.")

    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise DatasetValidationError("Invalid low prices detected.")

    if frame["date"].duplicated().any():
        raise DatasetValidationError("Duplicate timestamps detected.")

    return (
        frame.sort_values("date")
        .reset_index(drop=True)
    )
