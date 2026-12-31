import pytest

from quantlab.data.export import DatasetExporter
from quantlab.data.snapshots import DatasetSnapshotStore
from quantlab.database.registry import DatasetRegistry


def create_export_package(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(
        b"date,open,high,low,close,volume\n"
        b"2026-01-01,10,12,9,11,100\n"
        b"2026-01-02,11,13,10,12,150\n"
    )

    store = DatasetSnapshotStore(tmp_path / "source_versions")
    registry = DatasetRegistry(
        tmp_path / "source.db",
        snapshot_store=store,
    )
    registry.register_dataset(
        source,
        row_count=2,
        start_date="2026-01-01T00:00:00+00:00",
        end_date="2026-01-02T00:00:00+00:00",
    )

    package = tmp_path / "export"
    DatasetExporter(registry).export_dataset(
        "source.csv",
        1,
        package,
    )
    return package


def create_destination_registry(tmp_path):
    store = DatasetSnapshotStore(tmp_path / "destination_versions")
    registry = DatasetRegistry(
        tmp_path / "destination.db",
        snapshot_store=store,
    )
    return registry, store


def test_import_preserves_csv_and_source_provenance(tmp_path):
    package = create_export_package(tmp_path)
    registry, store = create_destination_registry(tmp_path)

    from quantlab.data.importer import DatasetImporter

    dataset_id = DatasetImporter(registry).import_dataset(package)

    record = registry.find_by_id(dataset_id)
    assert record["filename"] == "source.csv"
    assert record["version"] == 1
    assert record["row_count"] == 2

    snapshot = store.load_snapshot("source.csv", 1)
    assert snapshot.read_bytes() == (package / "dataset.csv").read_bytes()

    manifest = DatasetExporter.verify_export(package)
    assert registry.find_source_provenance(dataset_id) == manifest


def test_import_rejects_duplicate_filename_and_hash(tmp_path):
    package = create_export_package(tmp_path)
    registry, _ = create_destination_registry(tmp_path)

    from quantlab.data.importer import DatasetImporter, DatasetImportError

    importer = DatasetImporter(registry)
    importer.import_dataset(package)

    with pytest.raises(DatasetImportError, match="already registered"):
        importer.import_dataset(package)

    assert len(registry.list_datasets()) == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("row_count", 99),
        ("start_date", "2025-12-31T00:00:00+00:00"),
        ("end_date", "2026-01-03T00:00:00+00:00"),
    ],
)
def test_import_rejects_manifest_metadata_mismatch(
    tmp_path,
    field,
    value,
):
    import json

    package = create_export_package(tmp_path)
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset"][field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    registry, store = create_destination_registry(tmp_path)

    from quantlab.data.importer import DatasetImporter

    with pytest.raises(ValueError):
        DatasetImporter(registry).import_dataset(package)

    assert registry.list_datasets() == []
    assert not store.snapshot_path("source.csv", 1).exists()


def test_import_rejects_invalid_csv_without_registry_changes(tmp_path):
    package = create_export_package(tmp_path)
    dataset_path = package / "dataset.csv"

    dataset_path.write_bytes(b"not,a,valid,ohlcv,dataset\n1,2,3,4,5\n")

    registry, store = create_destination_registry(tmp_path)

    from quantlab.data.importer import DatasetImporter

    with pytest.raises(ValueError):
        DatasetImporter(registry).import_dataset(package)

    assert registry.list_datasets() == []
    assert not store.snapshot_path("source.csv", 1).exists()
