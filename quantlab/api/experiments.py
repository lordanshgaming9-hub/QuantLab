import sqlite3
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from quantlab.api.datasets import DATABASE_PATH
from quantlab.database.experiments import ExperimentRegistry
from quantlab.research.experiments import ExperimentConfig

router = APIRouter(prefix="/experiments", tags=["Experiments"])

registry = ExperimentRegistry(DATABASE_PATH)


class ExperimentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    dataset_id: int = Field(gt=0)
    description: str = ""
    feature_config: dict[str, Any]
    strategy_config: dict[str, Any]
    code_version: str | None = None


@router.post("/")
def create_experiment(request: ExperimentRequest):
    try:
        config = ExperimentConfig(**request.model_dump())
        experiment_id = registry.create_experiment(config)
        result = registry.find_by_id(experiment_id)

        if result is None:
            raise RuntimeError("Created experiment could not be retrieved")

        return asdict(result)

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except sqlite3.Error as error:
        raise HTTPException(
            status_code=500, detail="Experiment storage operation failed"
        ) from error


@router.get("/")
def list_experiments():
    try:
        return {"experiments": [asdict(experiment) for experiment in registry.list_experiments()]}
    except sqlite3.Error as error:
        raise HTTPException(
            status_code=500, detail="Experiment storage operation failed"
        ) from error


@router.get("/{experiment_id}")
def get_experiment(experiment_id: int):
    if experiment_id < 1:
        raise HTTPException(
            status_code=422,
            detail="Experiment ID must be positive",
        )

    try:
        result = registry.find_by_id(experiment_id)
    except sqlite3.Error as error:
        raise HTTPException(
            status_code=500, detail="Experiment storage operation failed"
        ) from error

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Experiment not found",
        )

    return asdict(result)
