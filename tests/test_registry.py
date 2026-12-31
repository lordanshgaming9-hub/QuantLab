import hashlib

import pytest

from quantlab.database.registry import DatasetRegistry


def test_register_dataset(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
    )

    database = tmp_path / "quantlab.db"
    registry = DatasetRegistry(database)

    dataset_id = registry.register_dataset(
        csv_file,
        row_count=1,
        start_date="2026-01-01",
        end_date="2026-01-01",
    )

    datasets = registry.list_datasets()

    assert dataset_id == 1
    assert len(datasets) == 1
    assert datasets[0]["filename"] == "sample.csv"
    assert datasets[0]["row_count"] == 1


def test_dataset_hash_is_correct(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")

    registry = DatasetRegistry(tmp_path / "quantlab.db")

    expected = hashlib.sha256(b"sample data").hexdigest()

    assert registry.calculate_hash(csv_file) == expected


def test_missing_file_is_rejected(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")

    try:
        registry.register_dataset(
            tmp_path / "missing.csv",
            row_count=1,
            start_date="2026-01-01",
            end_date="2026-01-01",
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing file should be rejected")


def test_non_positive_row_count_is_rejected(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")

    registry = DatasetRegistry(tmp_path / "quantlab.db")

    for row_count in [0, -1]:
        try:
            registry.register_dataset(
                csv_file,
                row_count=row_count,
                start_date="2026-01-01",
                end_date="2026-01-01",
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Non-positive row count should be rejected")


def test_reversed_date_range_is_rejected(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")

    registry = DatasetRegistry(tmp_path / "quantlab.db")

    try:
        registry.register_dataset(
            csv_file,
            row_count=2,
            start_date="2026-02-01",
            end_date="2026-01-01",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Reversed date range should be rejected")


def test_invalid_date_format_is_rejected(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    try:
        registry.register_dataset(csv_file, row_count=1, start_date="not-a-date", end_date="2026-01-01")
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid date format should be rejected")

def test_find_dataset_by_hash(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")
    registry = DatasetRegistry(tmp_path / "quantlab.db")

    dataset_id = registry.register_dataset(
        csv_file, 1, "2026-01-01", "2026-01-01"
    )

    file_hash = registry.calculate_hash(csv_file)
    result = registry.find_by_hash(file_hash)

    assert result is not None
    assert result["id"] == dataset_id
    assert result["filename"] == "sample.csv"
    assert result["file_hash"] == file_hash


def test_find_unknown_hash_returns_none(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")

    result = registry.find_by_hash("unknown-hash")

    assert result is None


def test_find_dataset_by_filename(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    dataset_id = registry.register_dataset(
        csv_file, 1, "2026-01-01", "2026-01-01"
    )
    result = registry.find_by_filename("sample.csv")
    assert result is not None
    assert result["id"] == dataset_id
    assert result["filename"] == "sample.csv"


def test_find_unknown_filename_returns_none(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    result = registry.find_by_filename("unknown.csv")
    assert result is None


def test_dataset_versions_increment_per_filename(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    first = tmp_path / "sample.csv"
    first.write_text("version one")
    second = tmp_path / "other.csv"
    second.write_text("other dataset")

    registry.register_dataset(first, 1, "2026-01-01", "2026-01-01")
    first.write_text("version two")
    registry.register_dataset(first, 1, "2026-01-01", "2026-01-02")
    registry.register_dataset(second, 1, "2026-01-01", "2026-01-01")

    records = registry.list_datasets()
    assert [record["version"] for record in records] == [1, 2, 1]


def test_legacy_database_migration_preserves_records(tmp_path):
    import sqlite3

    database = tmp_path / "legacy.db"

    with sqlite3.connect(database) as connection:
        connection.execute("""
            CREATE TABLE datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                imported_at TEXT NOT NULL
            )
        """)
        connection.executemany(
            """
            INSERT INTO datasets
            (filename, file_hash, row_count, start_date, end_date, imported_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                ("sample.csv", "hash1", 1, "2026-01-01", "2026-01-01", "time1"),
                ("sample.csv", "hash2", 2, "2026-01-01", "2026-01-02", "time2"),
                ("other.csv", "hash3", 1, "2026-01-01", "2026-01-01", "time3"),
            ],
        )

    registry = DatasetRegistry(database)
    records = registry.list_datasets()

    assert [record["id"] for record in records] == [1, 2, 3]
    assert [record["version"] for record in records] == [1, 2, 1]


def test_list_dataset_versions_returns_newest_first(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    csv_file = tmp_path / "sample.csv"

    csv_file.write_text("version one")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    csv_file.write_text("version two")
    registry.register_dataset(csv_file, 2, "2026-01-01", "2026-01-02")

    versions = registry.list_versions("sample.csv")

    assert [record["version"] for record in versions] == [2, 1]
    assert all(record["filename"] == "sample.csv" for record in versions)


def test_find_dataset_by_filename_and_version(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    csv_file = tmp_path / "sample.csv"

    csv_file.write_text("version one")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    csv_file.write_text("version two")
    registry.register_dataset(csv_file, 2, "2026-01-01", "2026-01-02")

    result = registry.find_by_filename_and_version("sample.csv", 1)

    assert result is not None
    assert result["filename"] == "sample.csv"
    assert result["version"] == 1


def test_find_unknown_dataset_version_returns_none(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")

    assert registry.find_by_filename_and_version("sample.csv", 99) is None
    assert registry.list_versions("sample.csv") == []


def test_register_dataset_creates_snapshot(tmp_path):
    from quantlab.data.snapshots import DatasetSnapshotStore

    csv_file = tmp_path / "sample.csv"
    csv_file.write_bytes(b"version one")

    store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=store,
    )

    dataset_id = registry.register_dataset(
        csv_file, 1, "2026-01-01", "2026-01-01"
    )

    record = registry.find_by_id(dataset_id)
    snapshot = store.load_snapshot("sample.csv", 1)

    assert record is not None
    assert record["version"] == 1
    assert snapshot.read_bytes() == b"version one"
    assert store.verify_snapshot(
        "sample.csv", 1, record["file_hash"]
    )


def test_register_dataset_preserves_previous_snapshot(tmp_path):
    from quantlab.data.snapshots import DatasetSnapshotStore

    csv_file = tmp_path / "sample.csv"
    csv_file.write_bytes(b"version one")

    store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=store,
    )

    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    csv_file.write_bytes(b"version two")

    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-02")

    assert store.load_snapshot("sample.csv", 1).read_bytes() == b"version one"
    assert store.load_snapshot("sample.csv", 2).read_bytes() == b"version two"


def test_database_failure_rolls_back_new_snapshot(tmp_path):
    import sqlite3

    import pytest

    from quantlab.data.snapshots import DatasetSnapshotStore

    csv_file = tmp_path / "sample.csv"
    csv_file.write_bytes(b"version one")

    database = tmp_path / "quantlab.db"
    store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(database, snapshot_store=store)

    with sqlite3.connect(database) as connection:
        connection.execute("""
            CREATE TRIGGER reject_dataset_insert
            BEFORE INSERT ON datasets
            BEGIN
                SELECT RAISE(ABORT, 'forced insertion failure');
            END
        """)

    with pytest.raises(sqlite3.IntegrityError):
        registry.register_dataset(
            csv_file, 1, "2026-01-01", "2026-01-01"
        )

    assert not store.snapshot_path("sample.csv", 1).exists()
    assert registry.list_datasets() == []


def test_source_manifest_rejects_non_finite_json_values(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("sample data")

    with pytest.raises(ValueError, match="JSON-serializable"):
        registry.register_dataset(
            csv_file,
            1,
            "2026-01-01",
            "2026-01-01",
            source_manifest={"value": float("nan")},
        )


def test_register_dataset_stores_source_provenance(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
    )
    manifest = {
        "format": "quantlab-dataset-export",
        "format_version": 1,
        "dataset": {
            "filename": "sample.csv",
            "version": 2,
            "registry_id": 7,
            "sha256": registry.calculate_hash(csv_file),
            "row_count": 1,
            "start_date": "2026-01-01",
            "end_date": "2026-01-01",
            "imported_at": "2026-01-01T00:00:00+00:00",
        },
        "exported_at": "2026-01-02T00:00:00+00:00",
    }

    dataset_id = registry.register_dataset(
        csv_file,
        1,
        "2026-01-01",
        "2026-01-01",
        source_manifest=manifest,
    )

    assert registry.find_source_provenance(dataset_id) == manifest


def test_provenance_failure_rolls_back_dataset_and_snapshot(tmp_path):
    import sqlite3

    import pytest

    from quantlab.data.snapshots import DatasetSnapshotStore

    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
    )

    database = tmp_path / "quantlab.db"
    store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(database, snapshot_store=store)

    with sqlite3.connect(database) as connection:
        connection.execute("""
            CREATE TRIGGER reject_provenance_insert
            BEFORE INSERT ON dataset_provenance
            BEGIN
                SELECT RAISE(ABORT, 'forced provenance failure');
            END
        """)

    with pytest.raises(sqlite3.IntegrityError):
        registry.register_dataset(
            csv_file,
            1,
            "2026-01-01",
            "2026-01-01",
            source_manifest={"format": "quantlab-dataset-export"},
        )

    assert registry.list_datasets() == []
    assert not store.snapshot_path("sample.csv", 1).exists()


def test_register_derived_dataset_records_multiple_inputs(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")

    parent_a = tmp_path / "source_a.csv"
    parent_b = tmp_path / "source_b.csv"
    child = tmp_path / "derived.csv"

    parent_a.write_text("source a")
    parent_b.write_text("source b")
    child.write_text("derived data")

    parent_a_id = registry.register_dataset(
        parent_a, 1, "2026-01-01", "2026-01-01"
    )
    parent_b_id = registry.register_dataset(
        parent_b, 1, "2026-01-01", "2026-01-02"
    )

    child_id = registry.register_derived_dataset(
        child,
        2,
        "2026-01-01",
        "2026-01-02",
        parent_dataset_ids=[parent_a_id, parent_b_id],
        transformation_name="merge_datasets",
        transformation_version="1.0.0",
        parameters={"method": "outer"},
        code_version="abc123",
    )

    lineage = registry.find_dataset_lineage(child_id)

    assert lineage is not None
    assert lineage["child_dataset_id"] == child_id
    assert lineage["transformation_name"] == "merge_datasets"
    assert lineage["transformation_version"] == "1.0.0"
    assert lineage["parameters"] == {"method": "outer"}
    assert lineage["code_version"] == "abc123"
    assert [item["dataset_id"] for item in lineage["inputs"]] == [
        parent_a_id,
        parent_b_id,
    ]
    assert [item["input_order"] for item in lineage["inputs"]] == [0, 1]


def test_register_derived_dataset_rejects_invalid_parent_ids(tmp_path):
    import pytest

    registry = DatasetRegistry(tmp_path / "quantlab.db")
    child = tmp_path / "derived.csv"
    child.write_text("derived data")

    common = {
        "file_path": child,
        "row_count": 1,
        "start_date": "2026-01-01",
        "end_date": "2026-01-01",
        "transformation_name": "test",
        "transformation_version": "1",
        "parameters": {},
    }

    invalid_parent_lists = [
        [],
        [999],
        [1, 1],
        [True],
        [0],
        [-1],
    ]

    for parent_ids in invalid_parent_lists:
        with pytest.raises((TypeError, ValueError)):
            registry.register_derived_dataset(
                **common,
                parent_dataset_ids=parent_ids,
            )

    with pytest.raises(TypeError):
        registry.register_derived_dataset(
            **common,
            parent_dataset_ids="1",
        )

    assert registry.list_datasets() == []


def test_find_dataset_lineage_returns_none_for_regular_dataset(tmp_path):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    source = tmp_path / "source.csv"
    source.write_text("source data")

    dataset_id = registry.register_dataset(
        source, 1, "2026-01-01", "2026-01-01"
    )

    assert registry.find_dataset_lineage(dataset_id) is None


def test_lineage_failure_rolls_back_dataset_and_snapshot(tmp_path):
    import sqlite3

    from quantlab.data.snapshots import DatasetSnapshotStore

    database = tmp_path / "quantlab.db"
    store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(database, snapshot_store=store)

    parent = tmp_path / "parent.csv"
    child = tmp_path / "child.csv"
    parent.write_text("parent data")
    child.write_text("child data")

    parent_id = registry.register_dataset(
        parent, 1, "2026-01-01", "2026-01-01"
    )

    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_lineage_insert
            BEFORE INSERT ON dataset_lineage_runs
            BEGIN
                SELECT RAISE(ABORT, 'forced lineage failure');
            END
            """
        )

    with pytest.raises(sqlite3.IntegrityError):
        registry.register_derived_dataset(
            child,
            1,
            "2026-01-01",
            "2026-01-01",
            parent_dataset_ids=[parent_id],
            transformation_name="test",
            transformation_version="1",
            parameters={},
        )

    assert len(registry.list_datasets()) == 1
    assert registry.find_dataset_lineage(parent_id) is None
    assert not store.snapshot_path("child.csv", 1).exists()


def test_register_derived_dataset_rejects_non_standard_json_numbers(tmp_path):
    import math

    registry = DatasetRegistry(tmp_path / "quantlab.db")
    source = tmp_path / "derived.csv"
    source.write_text("derived data")

    with pytest.raises(ValueError, match="JSON-serializable"):
        registry.register_derived_dataset(
            source,
            1,
            "2026-01-01",
            "2026-01-01",
            parent_dataset_ids=[1],
            transformation_name="transform",
            transformation_version="1.0",
            parameters={"invalid": math.nan},
        )
