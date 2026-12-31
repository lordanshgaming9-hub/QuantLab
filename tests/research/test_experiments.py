import pytest

from quantlab.database.experiments import ExperimentRegistry
from quantlab.database.registry import DatasetRegistry
from quantlab.research.experiments import ExperimentConfig


@pytest.fixture
def registries(tmp_path):
    database = tmp_path / "quantlab.db"
    datasets = DatasetRegistry(database)
    experiments = ExperimentRegistry(database)

    source = tmp_path / "sample.csv"
    source.write_text("date,close\n2026-01-01,100\n")

    dataset_id = datasets.register_dataset(
        source,
        row_count=1,
        start_date="2026-01-01",
        end_date="2026-01-01",
    )

    return datasets, experiments, source, dataset_id


@pytest.fixture
def config(registries):
    _, _, _, dataset_id = registries

    return ExperimentConfig(
        name="Moving Average Research",
        description="Initial moving average experiment",
        dataset_id=dataset_id,
        feature_config={"sma_windows": [5, 10], "ema_spans": [10]},
        strategy_config={"entry_threshold": 0.02},
        code_version="1.0.0",
    )


def test_create_and_retrieve_experiment(registries, config):
    _, registry, _, dataset_id = registries

    experiment_id = registry.create_experiment(config)
    result = registry.find_by_id(experiment_id)

    assert result is not None
    assert result.name == "Moving Average Research"
    assert result.dataset_id == dataset_id
    assert result.dataset_version == 1
    assert result.feature_config == {
        "sma_windows": [5, 10],
        "ema_spans": [10],
    }
    assert result.strategy_config == {"entry_threshold": 0.02}
    assert result.code_version == "1.0.0"
    assert result.created_at


def test_experiment_captures_dataset_version_and_hash(registries):
    datasets, experiments, source, dataset_id = registries

    first_hash = datasets.find_by_id(dataset_id)["file_hash"]

    experiment_id = experiments.create_experiment(
        ExperimentConfig(
            name="Version One",
            dataset_id=dataset_id,
            feature_config={},
            strategy_config={},
        )
    )

    source.write_text("date,close\n2026-01-01,110\n")
    datasets.register_dataset(
        source,
        row_count=1,
        start_date="2026-01-01",
        end_date="2026-01-01",
    )

    result = experiments.find_by_id(experiment_id)

    assert result.dataset_version == 1
    assert result.dataset_hash == first_hash


def test_list_experiments(registries):
    _, registry, _, dataset_id = registries

    for name in ("Experiment A", "Experiment B"):
        registry.create_experiment(
            ExperimentConfig(
                name=name,
                dataset_id=dataset_id,
                feature_config={},
                strategy_config={},
            )
        )

    results = registry.list_experiments()

    assert [item.name for item in results] == [
        "Experiment A",
        "Experiment B",
    ]


def test_unknown_experiment_returns_none(registries):
    _, registry, _, _ = registries

    assert registry.find_by_id(999) is None


def test_nonexistent_dataset_rejected(registries):
    _, registry, _, _ = registries

    config = ExperimentConfig(
        name="Invalid Dataset",
        dataset_id=999,
        feature_config={},
        strategy_config={},
    )

    with pytest.raises(ValueError, match="does not exist"):
        registry.create_experiment(config)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_configuration_values_rejected(registries, value):
    _, registry, _, dataset_id = registries

    config = ExperimentConfig(
        name="Invalid Configuration",
        dataset_id=dataset_id,
        feature_config={"invalid": value},
        strategy_config={},
    )

    with pytest.raises(ValueError, match="valid JSON"):
        registry.create_experiment(config)


def test_non_json_configuration_values_rejected(registries):
    _, registry, _, dataset_id = registries

    config = ExperimentConfig(
        name="Invalid Configuration",
        dataset_id=dataset_id,
        feature_config={"invalid": object()},
        strategy_config={},
    )

    with pytest.raises(ValueError, match="valid JSON"):
        registry.create_experiment(config)


def test_invalid_config_type_rejected(registries):
    _, registry, _, _ = registries

    with pytest.raises(TypeError, match="ExperimentConfig"):
        registry.create_experiment({})


@pytest.mark.parametrize("experiment_id", [0, -1, True, "1"])
def test_invalid_experiment_ids_rejected(registries, experiment_id):
    _, registry, _, _ = registries

    with pytest.raises(ValueError, match="positive integer"):
        registry.find_by_id(experiment_id)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"name": ""}, ValueError),
        ({"name": "   "}, ValueError),
        ({"dataset_id": 0}, ValueError),
        ({"dataset_id": True}, TypeError),
        ({"dataset_id": "1"}, TypeError),
        ({"feature_config": []}, TypeError),
        ({"strategy_config": []}, TypeError),
        ({"description": 123}, TypeError),
        ({"code_version": 123}, TypeError),
    ],
)
def test_experiment_config_validation(kwargs, error):
    values = {
        "name": "Test",
        "dataset_id": 1,
        "feature_config": {},
        "strategy_config": {},
    }
    values.update(kwargs)

    with pytest.raises(error):
        ExperimentConfig(**values)


def test_experiment_references_same_dataset_database(registries):
    _, registry, _, dataset_id = registries

    registry.create_experiment(
        ExperimentConfig(
            name="Shared Database",
            dataset_id=dataset_id,
            feature_config={},
            strategy_config={},
        )
    )

    assert registry.list_experiments()[0].dataset_id == dataset_id
