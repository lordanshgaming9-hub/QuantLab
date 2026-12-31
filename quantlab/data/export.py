import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from quantlab.data.snapshots import DatasetSnapshotStore

EXPORT_FORMAT_VERSION = 1


class ExportIntegrityError(ValueError):
    """Raised when an exported dataset package is invalid or corrupted."""


class DatasetExporter:
    """Export registered dataset versions as portable verified packages."""

    def __init__(self, registry):
        self.registry = registry

    @staticmethod
    def _calculate_hash(file_path: Path) -> str:
        digest = hashlib.sha256()

        with file_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    def export_dataset(
        self,
        filename: str,
        version: int,
        destination: str | Path,
    ) -> Path:
        DatasetSnapshotStore._validate_filename(filename)
        DatasetSnapshotStore._validate_version(version)

        if self.registry.snapshot_store is None:
            raise ValueError("Registry has no snapshot store configured")

        record = self.registry.find_by_filename_and_version(
            filename,
            version,
        )

        if record is None:
            raise FileNotFoundError(
                f"Dataset version not found: {filename} v{version}"
            )

        snapshot = self.registry.snapshot_store.load_snapshot(
            filename,
            version,
        )

        expected_hash = record["file_hash"]

        if self._calculate_hash(snapshot) != expected_hash:
            raise ExportIntegrityError(
                "Source snapshot failed SHA-256 verification"
            )

        destination = Path(destination)

        if destination.exists():
            raise FileExistsError(destination)

        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_directory = Path(
            tempfile.mkdtemp(
                prefix=".quantlab-export-",
                dir=destination.parent,
            )
        )

        try:
            dataset_path = temporary_directory / "dataset.csv"
            shutil.copyfile(snapshot, dataset_path)

            if self._calculate_hash(dataset_path) != expected_hash:
                raise ExportIntegrityError(
                    "Exported dataset failed SHA-256 verification"
                )

            manifest = {
                "format": "quantlab-dataset-export",
                "format_version": EXPORT_FORMAT_VERSION,
                "dataset": {
                    "filename": record["filename"],
                    "version": record["version"],
                    "registry_id": record["id"],
                    "sha256": expected_hash,
                    "row_count": record["row_count"],
                    "start_date": record["start_date"],
                    "end_date": record["end_date"],
                    "imported_at": record["imported_at"],
                },
                "exported_at": datetime.now(UTC).isoformat(),
            }

            manifest_path = temporary_directory / "manifest.json"

            with manifest_path.open("w", encoding="utf-8") as file:
                json.dump(manifest, file, indent=2, sort_keys=True)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.rename(temporary_directory, destination)

            return destination

        finally:
            if temporary_directory.exists():
                shutil.rmtree(temporary_directory)

    @staticmethod
    def _validate_timestamp(value: object, field: str) -> None:
        if not isinstance(value, str):
            raise ExportIntegrityError(f"Invalid {field} timestamp")

        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ExportIntegrityError(
                f"Invalid {field} timestamp"
            ) from exc

    @staticmethod
    def verify_export(package_path: str | Path) -> dict:
        package_path = Path(package_path)

        if not package_path.is_dir():
            raise ExportIntegrityError(
                "Export package directory does not exist"
            )

        manifest_path = package_path / "manifest.json"
        dataset_path = package_path / "dataset.csv"

        if (
            not manifest_path.is_file()
            or manifest_path.is_symlink()
            or not dataset_path.is_file()
            or dataset_path.is_symlink()
        ):
            raise ExportIntegrityError(
                "Export package is missing or has invalid required files"
            )

        try:
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExportIntegrityError(
                "Export manifest is unreadable or invalid"
            ) from exc

        if not isinstance(manifest, dict):
            raise ExportIntegrityError("Manifest must be a JSON object")

        if manifest.get("format") != "quantlab-dataset-export":
            raise ExportIntegrityError("Unsupported export format")

        format_version = manifest.get("format_version")

        if (
            isinstance(format_version, bool)
            or not isinstance(format_version, int)
            or format_version != EXPORT_FORMAT_VERSION
        ):
            raise ExportIntegrityError("Unsupported export format version")

        metadata = manifest.get("dataset")

        if not isinstance(metadata, dict):
            raise ExportIntegrityError("Dataset metadata is missing")

        required_fields = {
            "filename",
            "version",
            "registry_id",
            "sha256",
            "row_count",
            "start_date",
            "end_date",
            "imported_at",
        }

        if not required_fields.issubset(metadata):
            raise ExportIntegrityError("Dataset metadata is incomplete")

        try:
            DatasetSnapshotStore._validate_filename(metadata["filename"])
            DatasetSnapshotStore._validate_version(metadata["version"])
        except (TypeError, ValueError) as exc:
            raise ExportIntegrityError(
                "Dataset filename or version is invalid"
            ) from exc

        registry_id = metadata["registry_id"]

        if (
            isinstance(registry_id, bool)
            or not isinstance(registry_id, int)
            or registry_id < 1
        ):
            raise ExportIntegrityError("Invalid registry ID")

        expected_hash = metadata["sha256"]

        if (
            not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
        ):
            raise ExportIntegrityError("Invalid SHA-256 checksum in manifest")

        row_count = metadata["row_count"]

        if (
            isinstance(row_count, bool)
            or not isinstance(row_count, int)
            or row_count <= 0
        ):
            raise ExportIntegrityError("Invalid dataset row count")

        for field in ("start_date", "end_date", "imported_at"):
            DatasetExporter._validate_timestamp(metadata[field], field)

        try:
            start = datetime.fromisoformat(metadata["start_date"])
            end = datetime.fromisoformat(metadata["end_date"])
        except (TypeError, ValueError) as exc:
            raise ExportIntegrityError("Invalid dataset date range") from exc

        try:
            if start > end:
                raise ExportIntegrityError("Dataset date range is reversed")
        except TypeError as exc:
            raise ExportIntegrityError(
                "Dataset date range uses incompatible timestamps"
            ) from exc

        DatasetExporter._validate_timestamp(
            manifest.get("exported_at"),
            "exported_at",
        )

        actual_hash = DatasetExporter._calculate_hash(dataset_path)

        if actual_hash != expected_hash:
            raise ExportIntegrityError(
                "Exported dataset checksum does not match manifest"
            )

        return manifest
