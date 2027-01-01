import pytest
from fastapi.testclient import TestClient

from quantlab.api import datasets
from quantlab.api.main import app
from quantlab.database.registry import DatasetRegistry

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_dataset_registration(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    database_path = tmp_path / "quantlab.db"

    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    monkeypatch.setattr(
        datasets,
        "registry",
        DatasetRegistry(database_path),
    )

    csv_file = data_dir / "sample.csv"

    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
    )

    response = client.post(
        "/datasets/register",
        json={"filename": "sample.csv"},
    )

    assert response.status_code == 200
    assert response.json()["row_count"] == 2


@pytest.mark.parametrize(
    "storage_error",
    [OSError("disk failure"), datasets.sqlite3.OperationalError("database failure")],
)
def test_dataset_registration_storage_failure(tmp_path, monkeypatch, storage_error):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    csv_file = data_dir / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
    )

    def fail_hash(_file_path):
        raise storage_error

    monkeypatch.setattr(datasets.registry, "calculate_hash", fail_hash)
    response = client.post("/datasets/register", json={"filename": "sample.csv"})

    assert response.status_code == 500
    assert "internal storage error" in response.json()["detail"]


def test_missing_dataset():
    response = client.post(
        "/datasets/register",
        json={"filename": "missing.csv"},
    )

    assert response.status_code == 404


def test_invalid_file_extension():
    response = client.post(
        "/datasets/register",
        json={"filename": "sample.txt"},
    )

    assert response.status_code == 400


def test_dataset_analytics(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    csv_file = data_dir / "analytics.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,105,95,100,1000\n"
        "2026-01-02,100,110,98,105,1200\n"
        "2026-01-03,105,115,103,110,1400\n"
    )

    response = client.get("/datasets/analytics.csv/analytics?window=2")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "analytics.csv"
    assert result["summary"]["observations"] == 3
    assert result["summary"]["total_return"] == pytest.approx(0.10)
    assert result["latest_indicators"]["sma"] == pytest.approx(107.5)


def test_dataset_analytics_missing_file():
    response = client.get("/datasets/missing.csv/analytics")

    assert response.status_code == 404


def test_dataset_risk_endpoint(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    csv_file = data_dir / "risk.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,105,95,100,1000\n"
        "2026-01-02,100,110,98,105,1200\n"
        "2026-01-03,105,115,103,110,1400\n"
        "2026-01-04,110,112,100,105,1300\n"
    )

    response = client.get("/datasets/risk.csv/risk")

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "risk.csv"
    assert result["observations"] == 3
    assert result["assumptions"]["periods_per_year"] == 252
    assert result["assumptions"]["annual_risk_free_rate"] == 0.0

    metrics = result["risk_metrics"]

    assert metrics["maximum_drawdown"] < 0
    assert metrics["sharpe_ratio"] is not None
    assert metrics["sortino_ratio"] is not None
    assert metrics["calmar_ratio"] is not None


@pytest.mark.parametrize("risk_free_rate", ["nan", "inf", "-inf"])
def test_dataset_risk_rejects_non_finite_risk_free_rate(risk_free_rate):
    response = client.get(f"/datasets/risk.csv/risk?risk_free_rate={risk_free_rate}")
    assert response.status_code == 422


def test_dataset_risk_missing_file():
    response = client.get("/datasets/missing.csv/risk")

    assert response.status_code == 404


def test_dataset_risk_invalid_filename():
    response = client.get("/datasets/../risk")

    assert response.status_code in {400, 404, 422}


def test_dataset_risk_insufficient_observations(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    csv_file = data_dir / "single.csv"
    csv_file.write_text("date,open,high,low,close,volume\n2026-01-01,100,105,95,100,1000\n")

    response = client.get("/datasets/single.csv/risk")

    assert response.status_code == 422


def test_dataset_risk_custom_assumptions(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()

    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    csv_file = data_dir / "custom.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,105,95,100,1000\n"
        "2026-01-02,100,110,98,105,1200\n"
        "2026-01-03,105,115,103,110,1400\n"
    )

    response = client.get("/datasets/custom.csv/risk?periods_per_year=365&risk_free_rate=0.04")

    assert response.status_code == 200

    assumptions = response.json()["assumptions"]

    assert assumptions["periods_per_year"] == 365
    assert assumptions["annual_risk_free_rate"] == 0.04


def test_duplicate_dataset_registration(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = data_dir / "sample.csv"
    csv_file.write_text("date,open,high,low,close,volume\n2026-01-01,100,110,95,105,1000\n")

    first = client.post("/datasets/register", json={"filename": "sample.csv"})
    second = client.post("/datasets/register", json={"filename": "sample.csv"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["duplicate"] is False
    assert second.json()["duplicate"] is True
    assert first.json()["dataset_id"] == second.json()["dataset_id"]
    assert len(registry.list_datasets()) == 1


@pytest.mark.parametrize(
    "endpoint",
    [
        "/datasets/sample.csv/analytics",
        "/datasets/sample.csv/risk",
    ],
)
def test_modified_registered_dataset_returns_conflict(tmp_path, monkeypatch, endpoint):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    monkeypatch.setattr(datasets, "registry", DatasetRegistry(tmp_path / "quantlab.db"))

    csv_file = data_dir / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
        "2026-01-03,110,120,105,115,1400\n"
    )

    registration = client.post("/datasets/register", json={"filename": "sample.csv"})
    assert registration.status_code == 200

    csv_file.write_text(
        csv_file.read_text().replace("110,120,105,115,1400", "110,121,105,115,1400")
    )

    response = client.get(endpoint)
    assert response.status_code == 409


def test_dataset_integrity_storage_error_returns_500(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)
    csv_file = data_dir / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
    )
    registration = client.post("/datasets/register", json={"filename": "sample.csv"})
    assert registration.status_code == 200

    def fail_hash(path):
        raise OSError("disk failure")

    monkeypatch.setattr(registry, "calculate_hash", fail_hash)

    response = TestClient(app, raise_server_exceptions=False).get("/datasets/sample.csv/analytics")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Dataset integrity verification failed due to an internal storage error"
    )


def test_unchanged_registered_dataset_allows_analysis(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)
    monkeypatch.setattr(datasets, "registry", DatasetRegistry(tmp_path / "quantlab.db"))

    csv_file = data_dir / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
        "2026-01-03,110,120,105,115,1400\n"
    )

    registration = client.post("/datasets/register", json={"filename": "sample.csv"})
    assert registration.status_code == 200

    analytics = client.get("/datasets/sample.csv/analytics")
    risk = client.get("/datasets/sample.csv/risk")

    assert analytics.status_code == 200
    assert risk.status_code == 200


def test_modified_dataset_registration_creates_new_version(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = data_dir / "sample.csv"
    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
    )

    first = client.post("/datasets/register", json={"filename": "sample.csv"})

    csv_file.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-01,100,110,95,105,1000\n"
        "2026-01-02,105,115,100,110,1200\n"
        "2026-01-03,110,120,105,115,1500\n"
    )

    second = client.post("/datasets/register", json={"filename": "sample.csv"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["version"] == 1
    assert second.json()["version"] == 2
    assert second.json()["duplicate"] is False
    assert len(registry.list_datasets()) == 2

    latest = registry.find_by_filename("sample.csv")
    assert latest["version"] == 2


def test_identical_content_under_different_filenames(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    monkeypatch.setattr(datasets, "DATA_DIR", data_dir)

    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    content = "date,open,high,low,close,volume\n2026-01-01,100,110,95,105,1000\n"

    (data_dir / "first.csv").write_text(content)
    (data_dir / "second.csv").write_text(content)

    first = client.post("/datasets/register", json={"filename": "first.csv"})
    second = client.post("/datasets/register", json={"filename": "second.csv"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["dataset_id"] != second.json()["dataset_id"]
    assert first.json()["version"] == 1
    assert second.json()["version"] == 1
    assert len(registry.list_datasets()) == 2


def test_dataset_version_history(tmp_path, monkeypatch):
    database_path = tmp_path / "quantlab.db"
    registry = DatasetRegistry(database_path)
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = tmp_path / "history.csv"

    csv_file.write_text("version one")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    csv_file.write_text("version two")
    registry.register_dataset(csv_file, 2, "2026-01-01", "2026-01-02")

    response = client.get("/datasets/history.csv/versions")

    assert response.status_code == 200
    result = response.json()
    assert result["filename"] == "history.csv"
    assert result["total_versions"] == 2
    assert [item["version"] for item in result["versions"]] == [2, 1]


def test_get_specific_dataset_version(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = tmp_path / "history.csv"
    csv_file.write_text("version one")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    csv_file.write_text("version two")
    registry.register_dataset(csv_file, 2, "2026-01-01", "2026-01-02")

    response = client.get("/datasets/history.csv/versions/1")

    assert response.status_code == 200
    assert response.json()["version"] == 1
    assert response.json()["filename"] == "history.csv"


def test_dataset_version_history_not_found(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    response = client.get("/datasets/missing.csv/versions")

    assert response.status_code == 404


def test_dataset_version_history_survives_source_file_deletion(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)
    csv_file = tmp_path / "history.csv"
    csv_file.write_text("version one")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")
    csv_file.unlink()

    history = client.get("/datasets/history.csv/versions")
    version = client.get("/datasets/history.csv/versions/1")

    assert history.status_code == 200
    assert history.json()["total_versions"] == 1
    assert version.status_code == 200
    assert version.json()["file_hash"] == registry.list_datasets()[0]["file_hash"]


def test_specific_dataset_version_not_found(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    response = client.get("/datasets/missing.csv/versions/5")

    assert response.status_code == 404


def test_dataset_version_must_be_positive():
    response = client.get("/datasets/history.csv/versions/0")

    assert response.status_code == 422


def test_download_historical_dataset_versions(tmp_path, monkeypatch):
    from quantlab.data.snapshots import DatasetSnapshotStore

    snapshot_store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=snapshot_store,
    )
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = tmp_path / "history.csv"

    first_content = "version one\n"
    csv_file.write_text(first_content)
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    second_content = "version two\n"
    csv_file.write_text(second_content)
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-02")

    first = client.get("/datasets/history.csv/versions/1/download")
    second = client.get("/datasets/history.csv/versions/2/download")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.text == first_content
    assert second.text == second_content
    assert first.headers["content-type"] == "text/csv; charset=utf-8"
    assert 'filename="history.csv"' in first.headers["content-disposition"]


def test_download_missing_dataset_snapshot_returns_404(tmp_path, monkeypatch):
    from quantlab.data.snapshots import DatasetSnapshotStore

    snapshot_store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=snapshot_store,
    )
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = tmp_path / "history.csv"
    csv_file.write_text("version one\n")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    snapshot_store.snapshot_path("history.csv", 1).unlink()

    response = client.get("/datasets/history.csv/versions/1/download")

    assert response.status_code == 404


def test_download_corrupted_dataset_snapshot_returns_409(tmp_path, monkeypatch):
    from quantlab.data.snapshots import DatasetSnapshotStore

    snapshot_store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=snapshot_store,
    )
    monkeypatch.setattr(datasets, "registry", registry)

    csv_file = tmp_path / "history.csv"
    csv_file.write_text("version one\n")
    registry.register_dataset(csv_file, 1, "2026-01-01", "2026-01-01")

    snapshot_store.snapshot_path("history.csv", 1).write_text("corrupted content\n")

    response = client.get("/datasets/history.csv/versions/1/download")

    assert response.status_code == 409
    assert "integrity" in response.json()["detail"].lower()


def test_download_unknown_dataset_version_returns_404(tmp_path, monkeypatch):
    from quantlab.data.snapshots import DatasetSnapshotStore

    snapshot_store = DatasetSnapshotStore(tmp_path / "versions")
    registry = DatasetRegistry(
        tmp_path / "quantlab.db",
        snapshot_store=snapshot_store,
    )
    monkeypatch.setattr(datasets, "registry", registry)

    response = client.get("/datasets/history.csv/versions/99/download")

    assert response.status_code == 404


def test_get_derived_dataset_lineage(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    parent_a = tmp_path / "parent_a.csv"
    parent_b = tmp_path / "parent_b.csv"
    child = tmp_path / "derived.csv"

    parent_a.write_text("parent a")
    parent_b.write_text("parent b")
    child.write_text("derived data")

    parent_a_id = registry.register_dataset(parent_a, 1, "2026-01-01", "2026-01-01")
    parent_b_id = registry.register_dataset(parent_b, 1, "2026-01-01", "2026-01-02")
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

    response = client.get(f"/datasets/id/{child_id}/lineage")

    assert response.status_code == 200
    result = response.json()
    assert result["child_dataset_id"] == child_id
    assert result["transformation_name"] == "merge_datasets"
    assert result["parameters"] == {"method": "outer"}
    assert [item["dataset_id"] for item in result["inputs"]] == [
        parent_a_id,
        parent_b_id,
    ]


def test_get_regular_dataset_lineage_returns_404(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    source = tmp_path / "source.csv"
    source.write_text("source data")
    dataset_id = registry.register_dataset(source, 1, "2026-01-01", "2026-01-01")

    response = client.get(f"/datasets/id/{dataset_id}/lineage")

    assert response.status_code == 404


def test_get_unknown_dataset_lineage_returns_404(tmp_path, monkeypatch):
    registry = DatasetRegistry(tmp_path / "quantlab.db")
    monkeypatch.setattr(datasets, "registry", registry)

    response = client.get("/datasets/id/999/lineage")

    assert response.status_code == 404


def test_get_dataset_lineage_rejects_invalid_ids():
    response = client.get("/datasets/id/0/lineage")
    assert response.status_code == 422

    response = client.get("/datasets/id/not-an-id/lineage")
    assert response.status_code == 422


def test_experiment_api_endpoints(tmp_path, monkeypatch):
    from quantlab.api import experiments
    from quantlab.database.experiments import ExperimentRegistry

    database_path = tmp_path / "quantlab.db"
    datasets_registry = DatasetRegistry(database_path)
    monkeypatch.setattr(
        experiments,
        "registry",
        ExperimentRegistry(database_path),
    )

    source = tmp_path / "sample.csv"
    source.write_text("date,close\n2026-01-01,100\n")

    dataset_id = datasets_registry.register_dataset(
        source,
        row_count=1,
        start_date="2026-01-01",
        end_date="2026-01-01",
    )

    response = client.post(
        "/experiments/",
        json={
            "name": "API Experiment",
            "dataset_id": dataset_id,
            "description": "API integration test",
            "feature_config": {"sma_windows": [5, 10]},
            "strategy_config": {"threshold": 0.02},
            "code_version": "1.0.0",
        },
    )

    assert response.status_code == 200
    experiment = response.json()
    assert experiment["name"] == "API Experiment"
    assert experiment["dataset_id"] == dataset_id

    experiment_id = experiment["id"]

    listed = client.get("/experiments/")
    assert listed.status_code == 200
    assert len(listed.json()["experiments"]) == 1

    retrieved = client.get(f"/experiments/{experiment_id}")
    assert retrieved.status_code == 200
    assert retrieved.json()["id"] == experiment_id

    missing = client.get("/experiments/999")
    assert missing.status_code == 404


def test_experiment_api_rejects_unknown_dataset(tmp_path, monkeypatch):
    from quantlab.api import experiments
    from quantlab.database.experiments import ExperimentRegistry

    database_path = tmp_path / "quantlab.db"
    DatasetRegistry(database_path)

    monkeypatch.setattr(
        experiments,
        "registry",
        ExperimentRegistry(database_path),
    )

    response = client.post(
        "/experiments/",
        json={
            "name": "Invalid Experiment",
            "dataset_id": 999,
            "feature_config": {},
            "strategy_config": {},
        },
    )

    assert response.status_code == 422


def test_experiment_api_storage_errors_return_500(tmp_path, monkeypatch):
    import sqlite3

    from quantlab.api import experiments
    from quantlab.database.experiments import ExperimentRegistry

    database_path = tmp_path / "quantlab.db"
    DatasetRegistry(database_path)
    registry = ExperimentRegistry(database_path)
    monkeypatch.setattr(experiments, "registry", registry)

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk failure")

    monkeypatch.setattr(registry, "create_experiment", fail)
    payload = {
        "name": "Storage Failure Test",
        "dataset_id": 1,
        "feature_config": {},
        "strategy_config": {},
    }
    response = client.post("/experiments/", json=payload)
    assert response.status_code == 500
    assert response.json()["detail"] == "Experiment storage operation failed"

    monkeypatch.setattr(registry, "list_experiments", fail)
    response = client.get("/experiments/")
    assert response.status_code == 500
    assert response.json()["detail"] == "Experiment storage operation failed"

    monkeypatch.setattr(registry, "find_by_id", fail)
    response = client.get("/experiments/1")
    assert response.status_code == 500
    assert response.json()["detail"] == "Experiment storage operation failed"


def test_dashboard_page():
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert "QuantLab" in response.text


def test_dashboard_static_assets():
    response = client.get("/static/style.css")

    assert response.status_code == 200
    assert "text/css" in response.headers["content-type"]


def test_dashboard_javascript_asset():
    response = client.get("/static/app.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert "function navigate" in response.text
