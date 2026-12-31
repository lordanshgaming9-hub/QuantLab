
import json

import pytest

from quantlab.data.export import (
    DatasetExporter,
    ExportIntegrityError,
)
from quantlab.data.snapshots import DatasetSnapshotStore
from quantlab.database.registry import DatasetRegistry


def create_registered_dataset(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-01-01,10,12,9,11,100\n"
        "2026-01-02,11,13,10,12,150\n",
        encoding="utf-8",
    )

    snapshot_store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=snapshot_store,
    )

    dataset_id = registry.register_dataset(
        source,
        row_count=2,
        start_date="2026-01-01T00:00:00+00:00",
        end_date="2026-01-02T00:00:00+00:00",
    )

    return registry, source, dataset_id


def test_export_dataset_creates_verified_package(tmp_path):
    registry, source, dataset_id = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "exports" / "sample-v1"

    result = exporter.export_dataset(
        "sample.csv",
        1,
        destination,
    )

    assert result == destination
    assert (destination / "dataset.csv").read_bytes() == source.read_bytes()

    manifest = exporter.verify_export(destination)

    assert manifest["format"] == "quantlab-dataset-export"
    assert manifest["format_version"] == 1
    assert manifest["dataset"]["filename"] == "sample.csv"
    assert manifest["dataset"]["version"] == 1
    assert manifest["dataset"]["registry_id"] == dataset_id
    assert manifest["dataset"]["row_count"] == 2


def test_export_verification_does_not_need_registry(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"

    exporter.export_dataset("sample.csv", 1, destination)

    manifest = DatasetExporter.verify_export(destination)

    assert manifest["dataset"]["version"] == 1


def test_corrupted_export_is_rejected(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"

    exporter.export_dataset("sample.csv", 1, destination)
    (destination / "dataset.csv").write_text(
        "corrupted data",
        encoding="utf-8",
    )

    with pytest.raises(ExportIntegrityError):
        exporter.verify_export(destination)


def test_corrupted_manifest_is_rejected(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"

    exporter.export_dataset("sample.csv", 1, destination)
    (destination / "manifest.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ExportIntegrityError):
        exporter.verify_export(destination)


def test_missing_export_file_is_rejected(tmp_path):
    destination = tmp_path / "sample-export"
    destination.mkdir()

    with pytest.raises(ExportIntegrityError):
        DatasetExporter.verify_export(destination)


def test_existing_export_destination_is_never_overwritten(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"
    destination.mkdir()
    existing_file = destination / "keep.txt"
    existing_file.write_text("preserve this", encoding="utf-8")

    with pytest.raises(FileExistsError):
        exporter.export_dataset("sample.csv", 1, destination)

    assert existing_file.read_text(encoding="utf-8") == "preserve this"


def test_missing_dataset_version_is_rejected(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)

    with pytest.raises(FileNotFoundError):
        exporter.export_dataset(
            "sample.csv",
            99,
            tmp_path / "missing-export",
        )


def test_export_rejects_corrupted_source_snapshot(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)

    snapshot = registry.snapshot_store.load_snapshot("sample.csv", 1)
    snapshot.write_text("corrupted snapshot", encoding="utf-8")

    with pytest.raises(ExportIntegrityError):
        exporter.export_dataset(
            "sample.csv",
            1,
            tmp_path / "sample-export",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", True),
        ("registry_id", 0),
        ("registry_id", True),
        ("row_count", True),
        ("start_date", "not-a-date"),
        ("end_date", "not-a-date"),
        ("imported_at", "not-a-date"),
        ("exported_at", "not-a-date"),
    ],
)
def test_invalid_manifest_metadata_is_rejected(tmp_path, field, value):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"

    exporter.export_dataset("sample.csv", 1, destination)

    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if field in manifest["dataset"]:
        manifest["dataset"][field] = value
    else:
        manifest[field] = value

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ExportIntegrityError):
        exporter.verify_export(destination)


def test_mixed_timezone_date_range_is_rejected(tmp_path):
    registry, _, _ = create_registered_dataset(tmp_path)
    exporter = DatasetExporter(registry)
    destination = tmp_path / "sample-export"

    exporter.export_dataset("sample.csv", 1, destination)

    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["dataset"]["start_date"] = "2026-01-01T00:00:00+00:00"
    manifest["dataset"]["end_date"] = "2026-01-02T00:00:00"

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ExportIntegrityError, match="incompatible timestamps"):
        exporter.verify_export(destination)
