import hashlib
import os
import tempfile
from pathlib import Path


class SnapshotIntegrityError(ValueError):
    """Raised when a dataset snapshot fails integrity verification."""


class DatasetSnapshotStore:
    """Store immutable, versioned copies of registered datasets."""

    def __init__(self, root: str | Path = "datasets/versions"):
        self.root = Path(root)

    @staticmethod
    def calculate_hash(file_path: str | Path) -> str:
        digest = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    @staticmethod
    def _validate_filename(filename: str) -> None:
        if (
            not filename
            or Path(filename).name != filename
            or filename in {".", ".."}
            or not filename.lower().endswith(".csv")
        ):
            raise ValueError("Invalid CSV filename")

    @staticmethod
    def _validate_version(version: int) -> None:
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("Version must be a positive integer")

    def snapshot_path(self, filename: str, version: int) -> Path:
        self._validate_filename(filename)
        self._validate_version(version)

        return self.root / filename / f"v{version}.csv"

    def save_snapshot(
        self,
        source: str | Path,
        filename: str,
        version: int,
        expected_hash: str,
    ) -> tuple[Path, bool]:
        source = Path(source)

        if not source.is_file():
            raise FileNotFoundError(source)

        destination = self.snapshot_path(filename, version)
        source_hash = self.calculate_hash(source)

        if source_hash != expected_hash:
            raise SnapshotIntegrityError(
                "Source file does not match the expected SHA-256 hash"
            )

        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists():
            if self.calculate_hash(destination) == expected_hash:
                return destination, False

            raise FileExistsError(
                f"Snapshot already exists with different content: {destination}"
            )

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=".snapshot-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                with open(source, "rb") as source_file:
                    for chunk in iter(
                        lambda: source_file.read(1024 * 1024),
                        b"",
                    ):
                        temporary_file.write(chunk)

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            if self.calculate_hash(temporary_path) != expected_hash:
                raise SnapshotIntegrityError(
                    "Snapshot content changed during copying"
                )

            try:
                os.link(temporary_path, destination)
            except FileExistsError:
                if self.calculate_hash(destination) != expected_hash:
                    raise
                return destination, False

            return destination, True

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def verify_snapshot(
        self,
        filename: str,
        version: int,
        expected_hash: str,
    ) -> bool:
        path = self.snapshot_path(filename, version)

        if not path.is_file():
            return False

        return self.calculate_hash(path) == expected_hash

    def load_snapshot(self, filename: str, version: int) -> Path:
        path = self.snapshot_path(filename, version)

        if not path.is_file():
            raise FileNotFoundError(path)

        return path
