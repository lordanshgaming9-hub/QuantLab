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
        if source_manifest is not None:
            if not isinstance(source_manifest, dict):
                raise TypeError("source_manifest must be a dictionary")
            try:
                source_manifest_json = json.dumps(source_manifest, sort_keys=True)
            except (TypeError, ValueError) as exc:
                raise ValueError("source_manifest must be JSON-serializable") from exc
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

                version = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 FROM datasets WHERE filename = ?",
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
                        "INSERT INTO dataset_provenance (dataset_id, source_manifest_json) VALUES (?, ?)",
                        (dataset_id, source_manifest_json),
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


    def find_source_provenance(self, dataset_id: int) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT source_manifest_json FROM dataset_provenance WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        return json.loads(row[0]) if row is not None else None
