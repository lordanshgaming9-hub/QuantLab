from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    dataset_id: int
    feature_config: dict[str, Any]
    strategy_config: dict[str, Any]
    description: str = ""
    code_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Experiment name cannot be empty")

        if isinstance(self.dataset_id, bool) or not isinstance(
            self.dataset_id, int
        ):
            raise TypeError("Dataset ID must be an integer")

        if self.dataset_id < 1:
            raise ValueError("Dataset ID must be positive")

        if not isinstance(self.description, str):
            raise TypeError("Description must be a string")

        if not isinstance(self.feature_config, dict):
            raise TypeError("Feature configuration must be a dictionary")

        if not isinstance(self.strategy_config, dict):
            raise TypeError("Strategy configuration must be a dictionary")

        if self.code_version is not None and not isinstance(
            self.code_version, str
        ):
            raise TypeError("Code version must be a string or None")


@dataclass(frozen=True)
class ExperimentRecord:
    id: int
    name: str
    description: str
    dataset_id: int
    dataset_version: int
    dataset_hash: str
    feature_config: dict[str, Any]
    strategy_config: dict[str, Any]
    code_version: str | None
    created_at: str
