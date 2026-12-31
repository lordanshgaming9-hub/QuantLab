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
