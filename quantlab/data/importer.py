import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from quantlab.data.export import DatasetExporter
from quantlab.data.ohlcv import (
    DatasetValidationError,
    load_ohlcv_csv,
)


class DatasetImportError(ValueError):
    """Raised when a dataset import cannot be completed."""


class DatasetImporter:
    """Import and verify portable QuantLab dataset packages."""

    def __init__(self, registry):
        self.registry = registry

    @staticmethod
    def _parse_utc(value: str) -> datetime:
        parsed = datetime.fromisoformat(value)

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)

        return parsed.astimezone(UTC)

    def import_dataset(self, package_path: str | Path) -> int:
        if self.registry.snapshot_store is None:
            raise DatasetImportError(
                "A snapshot store is required for dataset imports."
            )

        package_path = Path(package_path)

        manifest = DatasetExporter.verify_export(package_path)
        metadata = manifest["dataset"]
        source_path = package_path / "dataset.csv"

        try:
            frame = load_ohlcv_csv(source_path)
        except (DatasetValidationError, FileNotFoundError) as exc:
            raise DatasetImportError(
                f"Imported CSV failed validation: {exc}"
            ) from exc

        actual_row_count = len(frame)

        if actual_row_count != metadata["row_count"]:
            raise DatasetImportError(
                "CSV row count does not match manifest metadata."
            )

        actual_start = frame["date"].iloc[0].to_pydatetime().astimezone(UTC)
        actual_end = frame["date"].iloc[-1].to_pydatetime().astimezone(UTC)

        expected_start = self._parse_utc(metadata["start_date"])
        expected_end = self._parse_utc(metadata["end_date"])

        if actual_start != expected_start or actual_end != expected_end:
            raise DatasetImportError(
                "CSV date range does not match manifest metadata."
            )

        filename = metadata["filename"]
        file_hash = metadata["sha256"]

        existing_versions = self.registry.list_versions(filename)

        if any(
            record["file_hash"] == file_hash
            for record in existing_versions
        ):
            raise DatasetImportError(
                "Dataset with this filename and content is already registered."
            )

        with tempfile.TemporaryDirectory(prefix="quantlab-import-") as temp_dir:
            staged_path = Path(temp_dir) / filename

            # Preserve the original CSV bytes; never reserialize the DataFrame.
            shutil.copyfile(source_path, staged_path)

            return self.registry.register_dataset(
                staged_path,
                row_count=actual_row_count,
                start_date=actual_start.isoformat(),
                end_date=actual_end.isoformat(),
                source_manifest=manifest,
            )
