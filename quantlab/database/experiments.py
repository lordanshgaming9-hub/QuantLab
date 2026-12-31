import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from quantlab.research.experiments import (
    ExperimentConfig,
    ExperimentRecord,
)


class ExperimentRegistry:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_table()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _create_table(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    dataset_id INTEGER NOT NULL,
                    dataset_version INTEGER NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    feature_config_json TEXT NOT NULL,
                    strategy_config_json TEXT NOT NULL,
                    code_version TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id)
                        REFERENCES datasets(id) ON DELETE RESTRICT
                )
                """
            )

    @staticmethod
    def _to_record(row: sqlite3.Row) -> ExperimentRecord:
        return ExperimentRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            dataset_id=row["dataset_id"],
            dataset_version=row["dataset_version"],
            dataset_hash=row["dataset_hash"],
            feature_config=json.loads(row["feature_config_json"]),
            strategy_config=json.loads(row["strategy_config_json"]),
            code_version=row["code_version"],
            created_at=row["created_at"],
        )

    def create_experiment(
        self,
        config: ExperimentConfig,
    ) -> int:
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")

        try:
            feature_json = json.dumps(
                config.feature_config,
                sort_keys=True,
                allow_nan=False,
            )
            strategy_json = json.dumps(
                config.strategy_config,
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Experiment configurations must contain valid JSON values"
            ) from error

        created_at = datetime.now(UTC).isoformat()

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            dataset = connection.execute(
                """
                SELECT id, version, file_hash
                FROM datasets
                WHERE id = ?
                """,
                (config.dataset_id,),
            ).fetchone()

            if dataset is None:
                raise ValueError(
                    f"Dataset {config.dataset_id} does not exist"
                )

            cursor = connection.execute(
                """
                INSERT INTO experiments (
                    name,
                    description,
                    dataset_id,
                    dataset_version,
                    dataset_hash,
                    feature_config_json,
                    strategy_config_json,
                    code_version,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config.name.strip(),
                    config.description,
                    dataset["id"],
                    dataset["version"],
                    dataset["file_hash"],
                    feature_json,
                    strategy_json,
                    config.code_version,
                    created_at,
                ),
            )

            return cursor.lastrowid

    def find_by_id(self, experiment_id: int) -> ExperimentRecord | None:
        if (
            isinstance(experiment_id, bool)
            or not isinstance(experiment_id, int)
            or experiment_id < 1
        ):
            raise ValueError("Experiment ID must be a positive integer")

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()

        return self._to_record(row) if row is not None else None

    def list_experiments(self) -> list[ExperimentRecord]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM experiments ORDER BY id"
            ).fetchall()

        return [self._to_record(row) for row in rows]
