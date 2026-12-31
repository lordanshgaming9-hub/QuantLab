from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from quantlab.core.analytics import (
    calculate_cumulative_returns,
    calculate_ema,
    calculate_sma,
    calculate_summary,
    calculate_volatility,
)
from quantlab.core.risk import (
    calculate_calmar_ratio,
    calculate_maximum_drawdown,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from quantlab.data.ohlcv import DatasetValidationError, load_ohlcv_csv
from quantlab.data.snapshots import DatasetSnapshotStore
from quantlab.database.registry import DatasetRegistry

router = APIRouter(prefix="/datasets", tags=["Datasets"])

DATA_DIR = Path("datasets/raw")
DATABASE_PATH = Path("datasets/quantlab.db")

DATA_DIR.mkdir(parents=True, exist_ok=True)

SNAPSHOT_DIR = Path("datasets/versions")
snapshot_store = DatasetSnapshotStore(SNAPSHOT_DIR)
registry = DatasetRegistry(DATABASE_PATH, snapshot_store=snapshot_store)


class DatasetRegistration(BaseModel):
    filename: str = Field(min_length=1, max_length=255)


def validate_filename(filename: str) -> Path:
    if Path(filename).name != filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported",
        )

    file_path = DATA_DIR / filename

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Dataset file not found")

    return file_path


def verify_dataset_integrity(filename: str, file_path: Path) -> None:
    registered = registry.find_by_filename(filename)
    if registered is None:
        return
    current_hash = registry.calculate_hash(file_path)
    if current_hash != registered["file_hash"]:
        raise HTTPException(
            status_code=409,
            detail="Dataset content has changed since registration. Register it again.",
        )


def latest_or_none(series: pd.Series) -> float | None:
    value = series.iloc[-1]
    return None if pd.isna(value) else float(value)


@router.post("/register")
def register_dataset(request: DatasetRegistration):
    file_path = validate_filename(request.filename)
    filename = request.filename

    try:
        dataframe = load_ohlcv_csv(file_path)
        file_hash = registry.calculate_hash(file_path)
        existing = registry.find_by_filename(filename)

        if existing is not None and existing["file_hash"] == file_hash:
            return {
                "message": "Dataset already registered",
                "dataset_id": existing["id"],
                "filename": filename,
                "row_count": len(dataframe),
                "version": existing["version"],
                "duplicate": True,
            }

        dataset_id = registry.register_dataset(
            file_path=file_path,
            row_count=len(dataframe),
            start_date=dataframe["date"].min().isoformat(),
            end_date=dataframe["date"].max().isoformat(),
        )

        registered = registry.find_by_id(dataset_id)
        if registered is None:
            raise RuntimeError("Registered dataset could not be retrieved")
        return {
            "message": "Dataset registered successfully",
            "dataset_id": dataset_id,
            "filename": filename,
            "row_count": len(dataframe),
            "version": registered["version"],
            "duplicate": False,
        }
    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/")
def list_datasets():
    return {"datasets": registry.list_datasets()}


@router.get("/id/{dataset_id}/lineage")
def get_dataset_lineage(dataset_id: int):
    if dataset_id < 1:
        raise HTTPException(
            status_code=422,
            detail="Dataset ID must be a positive integer",
        )

    lineage = registry.find_dataset_lineage(dataset_id)

    if lineage is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset lineage not found",
        )

    return lineage


@router.get("/{filename}/analytics")
def analyse_dataset(
    filename: str,
    window: int = Query(default=20, ge=2, le=500),
):
    file_path = validate_filename(filename)
    verify_dataset_integrity(filename, file_path)

    try:
        dataframe = load_ohlcv_csv(file_path)
        prices = dataframe["close"]

        if len(prices) < 2:
            raise HTTPException(
                status_code=422,
                detail="At least two price observations are required",
            )

        summary = calculate_summary(prices)
        cumulative_returns = calculate_cumulative_returns(prices)
        sma = calculate_sma(prices, window)
        ema = calculate_ema(prices, window)
        volatility = calculate_volatility(prices, window)

        return {
            "filename": filename,
            "window": window,
            "summary": summary,
            "latest_indicators": {
                "cumulative_return": latest_or_none(cumulative_returns),
                "sma": latest_or_none(sma),
                "ema": latest_or_none(ema),
                "annualised_volatility": latest_or_none(volatility),
            },
        }

    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/{filename}/risk")
def analyse_dataset_risk(
    filename: str,
    periods_per_year: int = Query(default=252, ge=1, le=1000),
    risk_free_rate: float = Query(default=0.0),
):
    file_path = validate_filename(filename)
    verify_dataset_integrity(filename, file_path)

    try:
        dataframe = load_ohlcv_csv(file_path)
        prices = dataframe["close"]

        if len(prices) < 2:
            raise HTTPException(
                status_code=422,
                detail="At least two price observations are required",
            )

        returns = prices.pct_change(fill_method=None).dropna()

        return {
            "filename": filename,
            "observations": len(returns),
            "data_quality": {
                "sufficient_observations": len(returns) >= 30,
                "warning": (
                    None
                    if len(returns) >= 30
                    else (
                        "Fewer than 30 return observations. "
                        "Annualised metrics may be unstable."
                    )
                ),
            },
            "assumptions": {
                "periods_per_year": periods_per_year,
                "annual_risk_free_rate": risk_free_rate,
            },
            "risk_metrics": {
                "maximum_drawdown": calculate_maximum_drawdown(returns),
                "sharpe_ratio": calculate_sharpe_ratio(
                    returns,
                    risk_free_rate,
                    periods_per_year,
                ),
                "sortino_ratio": calculate_sortino_ratio(
                    returns,
                    risk_free_rate,
                    periods_per_year,
                ),
                "calmar_ratio": calculate_calmar_ratio(
                    returns,
                    periods_per_year,
                ),
            },
        }

    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/{filename}/versions")
def list_dataset_versions(filename: str):
    if Path(filename).name != filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported",
        )

    versions = registry.list_versions(filename)

    if not versions:
        raise HTTPException(status_code=404, detail="Dataset history not found")

    return {
        "filename": filename,
        "total_versions": len(versions),
        "versions": versions,
    }


@router.get("/{filename}/versions/{version}")
def get_dataset_version(filename: str, version: int):
    if Path(filename).name != filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported",
        )

    if version < 1:
        raise HTTPException(status_code=422, detail="Version must be at least 1")

    record = registry.find_by_filename_and_version(filename, version)

    if record is None:
        raise HTTPException(status_code=404, detail="Dataset version not found")

    return record



@router.get("/{filename}/versions/{version}/download")
def download_dataset_version(filename: str, version: int):
    if Path(filename).name != filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported",
        )

    if version < 1:
        raise HTTPException(
            status_code=422,
            detail="Version must be at least 1",
        )

    record = registry.find_by_filename_and_version(filename, version)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset version not found",
        )

    if registry.snapshot_store is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset snapshot not found",
        )

    try:
        snapshot_path = registry.snapshot_store.load_snapshot(
            filename,
            version,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Dataset snapshot not found",
        ) from error

    if not registry.snapshot_store.verify_snapshot(
        filename,
        version,
        record["file_hash"],
    ):
        raise HTTPException(
            status_code=409,
            detail="Dataset snapshot failed integrity verification",
        )

    return FileResponse(
        path=snapshot_path,
        media_type="text/csv",
        filename=filename,
    )
