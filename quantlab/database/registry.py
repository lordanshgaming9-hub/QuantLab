import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class DatasetRegistry:
    def __init__(self, database_path: str | Path, snapshot_store=None):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_store = snapshot_store
        self._create_table()

    def _connect(self):
        connection = sqlite3.connect(self.database_path)
        connection.execute('PRAGMA foreign_keys = ON')
        return connection

    def _create_table(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    imported_at TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS dataset_provenance (
                    dataset_id INTEGER PRIMARY KEY,
                    source_manifest_json TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS dataset_lineage_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    child_dataset_id INTEGER NOT NULL UNIQUE,
                    transformation_name TEXT NOT NULL,
                    transformation_version TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    code_version TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(child_dataset_id)
                        REFERENCES datasets(id) ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS dataset_lineage_inputs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    parent_dataset_id INTEGER NOT NULL,
                    input_order INTEGER NOT NULL,
                    FOREIGN KEY(run_id)
                        REFERENCES dataset_lineage_runs(id) ON DELETE CASCADE,
                    FOREIGN KEY(parent_dataset_id)
                        REFERENCES datasets(id) ON DELETE RESTRICT,
                    UNIQUE(run_id, parent_dataset_id),
                    UNIQUE(run_id, input_order)
                )
            """)

            columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)").fetchall()}
            if "version" not in columns:
                connection.execute("ALTER TABLE datasets ADD COLUMN version INTEGER NOT NULL DEFAULT 1")
                connection.execute("""
                    UPDATE datasets AS current SET version = (
                        SELECT COUNT(*) FROM datasets AS previous
                        WHERE previous.filename = current.filename AND previous.id <= current.id
                    )
                """)

    @staticmethod
    def calculate_hash(file_path: str | Path) -> str:
        digest = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def register_dataset(
        self,
        file_path: str | Path,
        row_count: int,
        start_date: str,
        end_date: str,
        *,
        source_manifest: dict | None = None,
    ) -> int:
        return self._register_dataset_transaction(
            file_path=file_path,
            row_count=row_count,
            start_date=start_date,
            end_date=end_date,
            source_manifest=source_manifest,
        )

    def register_derived_dataset(
        self,
        file_path: str | Path,
        row_count: int,
        start_date: str,
        end_date: str,
        *,
        parent_dataset_ids: list[int] | tuple[int, ...],
        transformation_name: str,
        transformation_version: str,
        parameters: dict,
        code_version: str | None = None,
    ) -> int:
        if not isinstance(parent_dataset_ids, (list, tuple)):
            raise TypeError("parent_dataset_ids must be a list or tuple")

        if not parent_dataset_ids:
            raise ValueError("At least one parent dataset is required")

        for dataset_id in parent_dataset_ids:
            if (
                isinstance(dataset_id, bool)
                or not isinstance(dataset_id, int)
                or dataset_id < 1
            ):
                raise ValueError("Parent dataset IDs must be positive integers")

        if len(set(parent_dataset_ids)) != len(parent_dataset_ids):
            raise ValueError("Parent dataset IDs must be unique")

        if not isinstance(transformation_name, str) or not transformation_name.strip():
            raise ValueError("transformation_name must be a non-empty string")

        if (
            not isinstance(transformation_version, str)
            or not transformation_version.strip()
        ):
            raise ValueError("transformation_version must be a non-empty string")

        if not isinstance(parameters, dict):
            raise TypeError("parameters must be a dictionary")

        if code_version is not None and not isinstance(code_version, str):
            raise TypeError("code_version must be a string or None")

        try:
            parameters_json = json.dumps(
                parameters,
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("parameters must be JSON-serializable") from exc

        lineage = {
            "parent_dataset_ids": parent_dataset_ids,
            "transformation_name": transformation_name,
            "transformation_version": transformation_version,
            "parameters_json": parameters_json,
            "code_version": code_version,
        }

        return self._register_dataset_transaction(
            file_path=file_path,
            row_count=row_count,
            start_date=start_date,
            end_date=end_date,
            lineage=lineage,
        )

    def _register_dataset_transaction(
        self,
        file_path: str | Path,
        row_count: int,
        start_date: str,
        end_date: str,
        *,
        source_manifest: dict | None = None,
        lineage: dict | None = None,
    ) -> int:
        if source_manifest is not None:
            if not isinstance(source_manifest, dict):
                raise TypeError("source_manifest must be a dictionary")
            try:
                source_manifest_json = json.dumps(
                    source_manifest,
                    sort_keys=True,
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "source_manifest must be JSON-serializable"
                ) from exc
        else:
            source_manifest_json = None

        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        if row_count <= 0:
            raise ValueError("row_count must be positive")

        try:
            start = datetime.fromisoformat(start_date)
            end = datetime.fromisoformat(end_date)
            if start.tzinfo is None:
                start = start.replace(tzinfo=UTC)
            else:
                start = start.astimezone(UTC)
            if end.tzinfo is None:
                end = end.replace(tzinfo=UTC)
            else:
                end = end.astimezone(UTC)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("Dates must be valid ISO 8601 strings") from exc

        if start > end:
            raise ValueError("start_date cannot be later than end_date")

        file_hash = self.calculate_hash(path)
        imported_at = datetime.now(UTC).isoformat()
        snapshot_path = None
        snapshot_created = False

        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")

                if lineage is not None:
                    for parent_id in lineage["parent_dataset_ids"]:
                        parent = connection.execute(
                            "SELECT 1 FROM datasets WHERE id = ?",
                            (parent_id,),
                        ).fetchone()
                        if parent is None:
                            raise ValueError(
                                f"Parent dataset {parent_id} does not exist"
                            )

                version = connection.execute(
                    """
                    SELECT COALESCE(MAX(version), 0) + 1
                    FROM datasets
                    WHERE filename = ?
                    """,
                    (path.name,),
                ).fetchone()[0]

                if self.snapshot_store is not None:
                    snapshot_path, snapshot_created = (
                        self.snapshot_store.save_snapshot(
                            source=path,
                            filename=path.name,
                            version=version,
                            expected_hash=file_hash,
                        )
                    )

                cursor = connection.execute(
                    """
                    INSERT INTO datasets (
                        filename, file_hash, row_count,
                        start_date, end_date, imported_at, version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        path.name,
                        file_hash,
                        row_count,
                        start_date,
                        end_date,
                        imported_at,
                        version,
                    ),
                )
                dataset_id = cursor.lastrowid

                if source_manifest_json is not None:
                    connection.execute(
                        """
                        INSERT INTO dataset_provenance (
                            dataset_id, source_manifest_json
                        )
                        VALUES (?, ?)
                        """,
                        (dataset_id, source_manifest_json),
                    )

                if lineage is not None:
                    run_cursor = connection.execute(
                        """
                        INSERT INTO dataset_lineage_runs (
                            child_dataset_id,
                            transformation_name,
                            transformation_version,
                            parameters_json,
                            code_version,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            dataset_id,
                            lineage["transformation_name"],
                            lineage["transformation_version"],
                            lineage["parameters_json"],
                            lineage["code_version"],
                            imported_at,
                        ),
                    )
                    run_id = run_cursor.lastrowid

                    connection.executemany(
                        """
                        INSERT INTO dataset_lineage_inputs (
                            run_id, parent_dataset_id, input_order
                        )
                        VALUES (?, ?, ?)
                        """,
                        [
                            (run_id, parent_id, order)
                            for order, parent_id in enumerate(
                                lineage["parent_dataset_ids"]
                            )
                        ],
                    )

            return dataset_id

        except BaseException:
            if snapshot_created and snapshot_path is not None:
                snapshot_path.unlink(missing_ok=True)
            raise

    def list_datasets(self) -> list[dict]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM datasets ORDER BY id"
            ).fetchall()

        return [dict(row) for row in rows]


    def find_by_hash(self, file_hash: str) -> dict | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM datasets WHERE file_hash = ? ORDER BY id DESC LIMIT 1",
                (file_hash,),
            ).fetchone()

        return dict(row) if row is not None else None

    def find_by_id(self, dataset_id: int) -> dict | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM datasets WHERE id = ?",
                (dataset_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def find_by_filename(self, filename: str) -> dict | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM datasets WHERE filename = ? ORDER BY id DESC LIMIT 1",
                (filename,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_versions(self, filename: str) -> list[dict]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT * FROM datasets
                WHERE filename = ?
                ORDER BY version DESC
                """,
                (filename,),
            ).fetchall()
        return [dict(row) for row in rows]

    def find_by_filename_and_version(
        self,
        filename: str,
        version: int,
    ) -> dict | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """
                SELECT * FROM datasets
                WHERE filename = ? AND version = ?
                LIMIT 1
                """,
                (filename, version),
            ).fetchone()
        return dict(row) if row is not None else None


    def find_dataset_lineage(self, dataset_id: int) -> dict | None:
        if isinstance(dataset_id, bool) or not isinstance(dataset_id, int) or dataset_id < 1:
            raise ValueError("dataset_id must be a positive integer")

        with self._connect() as connection:
            connection.row_factory = sqlite3.Row

            run = connection.execute(
                """
                SELECT *
                FROM dataset_lineage_runs
                WHERE child_dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()

            if run is None:
                return None

            inputs = connection.execute(
                """
                SELECT
                    inputs.input_order,
                    datasets.id AS dataset_id,
                    datasets.filename,
                    datasets.file_hash,
                    datasets.version,
                    datasets.row_count,
                    datasets.start_date,
                    datasets.end_date
                FROM dataset_lineage_inputs AS inputs
                JOIN datasets ON datasets.id = inputs.parent_dataset_id
                WHERE inputs.run_id = ?
                ORDER BY inputs.input_order
                """,
                (run["id"],),
            ).fetchall()

        return {
            "run_id": run["id"],
            "child_dataset_id": run["child_dataset_id"],
            "transformation_name": run["transformation_name"],
            "transformation_version": run["transformation_version"],
            "parameters": json.loads(run["parameters_json"]),
            "code_version": run["code_version"],
            "created_at": run["created_at"],
            "inputs": [dict(item) for item in inputs],
        }

    def find_source_provenance(self, dataset_id: int) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT source_manifest_json FROM dataset_provenance WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        return json.loads(row[0]) if row is not None else None
