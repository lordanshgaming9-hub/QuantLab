import hashlib
from pathlib import Path

import pytest

from quantlab.data.snapshots import (
    DatasetSnapshotStore,
    SnapshotIntegrityError,
)


def test_save_and_load_snapshot(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"original dataset")

    store = DatasetSnapshotStore(tmp_path / "versions")
    expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    path, created = store.save_snapshot(
        source, "sample.csv", 1, expected_hash
    )

    assert created is True
    assert path.read_bytes() == b"original dataset"
    assert store.load_snapshot("sample.csv", 1) == path
    assert store.verify_snapshot("sample.csv", 1, expected_hash)


def test_existing_identical_snapshot_is_not_overwritten(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"original")

    store = DatasetSnapshotStore(tmp_path / "versions")
    expected_hash = store.calculate_hash(source)

    first_path, created = store.save_snapshot(
        source, "sample.csv", 1, expected_hash
    )

    second_path, created_again = store.save_snapshot(
        source, "sample.csv", 1, expected_hash
    )

    assert created is True
    assert created_again is False
    assert first_path == second_path
    assert first_path.read_bytes() == b"original"


def test_existing_different_snapshot_is_never_overwritten(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"new content")

    store = DatasetSnapshotStore(tmp_path / "versions")
    destination = store.snapshot_path("sample.csv", 1)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old content")

    expected_hash = store.calculate_hash(source)

    with pytest.raises(FileExistsError):
        store.save_snapshot(source, "sample.csv", 1, expected_hash)

    assert destination.read_bytes() == b"old content"


def test_source_hash_mismatch_is_rejected(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"actual content")

    store = DatasetSnapshotStore(tmp_path / "versions")

    with pytest.raises(SnapshotIntegrityError):
        store.save_snapshot(source, "sample.csv", 1, "incorrect-hash")


def test_snapshot_corruption_is_detected(tmp_path):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"original content")

    store = DatasetSnapshotStore(tmp_path / "versions")
    expected_hash = store.calculate_hash(source)

    path, _ = store.save_snapshot(
        source, "sample.csv", 1, expected_hash
    )

    path.write_bytes(b"corrupted content")

    assert not store.verify_snapshot("sample.csv", 1, expected_hash)


def test_missing_snapshot_is_rejected(tmp_path):
    store = DatasetSnapshotStore(tmp_path / "versions")

    with pytest.raises(FileNotFoundError):
        store.load_snapshot("sample.csv", 1)


@pytest.mark.parametrize(
    "filename",
    ["../sample.csv", "/sample.csv", ".", "..", "sample.txt", ""],
)
def test_invalid_filename_is_rejected(tmp_path, filename):
    store = DatasetSnapshotStore(tmp_path / "versions")

    with pytest.raises(ValueError):
        store.snapshot_path(filename, 1)


@pytest.mark.parametrize("version", [0, -1, True, 1.5])
def test_invalid_version_is_rejected(tmp_path, version):
    store = DatasetSnapshotStore(tmp_path / "versions")

    with pytest.raises(ValueError):
        store.snapshot_path("sample.csv", version)


def test_failed_snapshot_copy_cleans_temporary_file(tmp_path, monkeypatch):
    source = tmp_path / "sample.csv"
    source.write_bytes(b"original content")
    store = DatasetSnapshotStore(tmp_path / "versions")
    expected_hash = store.calculate_hash(source)

    def fail_verification(path):
        if Path(path).suffix == ".tmp":
            return "incorrect-hash"
        return expected_hash

    monkeypatch.setattr(store, "calculate_hash", fail_verification)

    with pytest.raises(SnapshotIntegrityError, match="changed during copying"):
        store.save_snapshot(source, "sample.csv", 1, expected_hash)

    assert list((tmp_path / "versions" / "sample.csv").glob(".snapshot-*.tmp")) == []
    assert not store.snapshot_path("sample.csv", 1).exists()
