import hashlib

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
