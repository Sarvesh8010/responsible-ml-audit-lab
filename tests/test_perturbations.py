
import numpy as np
import pandas as pd
import pytest

from responsible_audit.robustness import (
    numeric_perturbation,
    categorical_perturbation,
    missing_data_stress,
    distribution_shift,
)


NUMERICAL_FEATURES = [
    "Attribute2",
    "Attribute5",
    "Attribute8",
    "Attribute11",
    "Attribute13",
    "Attribute16",
    "Attribute18",
]

ALL_FEATURES = [f"Attribute{i}" for i in range(1, 21)]

CATEGORICAL_FEATURES = [
    column for column in ALL_FEATURES
    if column not in NUMERICAL_FEATURES
]


class RecordingPreprocessor:
    """Record the data passed to transform without changing it."""

    def __init__(self):
        self.transformed_data = []

    def fit(self, data):
        self.training_data = data.copy()
        return self

    def transform(self, data):
        self.transformed_data.append(data.copy())
        return np.zeros((len(data), 1))


class DummyModel:
    """Deterministic model for testing the perturbation runners."""

    def predict(self, data):
        return np.arange(len(data)) % 2

    def predict_proba(self, data):
        probabilities = np.linspace(0.1, 0.9, len(data))
        return np.column_stack([
            1 - probabilities,
            probabilities,
        ])


@pytest.fixture
def synthetic_dataset():
    rng = np.random.default_rng(42)

    features = pd.DataFrame(index=range(100))

    for column in NUMERICAL_FEATURES:
        features[column] = rng.normal(
            loc=10,
            scale=2,
            size=100,
        )

    for column in CATEGORICAL_FEATURES:
        features[column] = rng.choice(
            ["A", "B"],
            size=100,
        )

    features = features[ALL_FEATURES]

    targets = pd.Series(
        [0, 1] * 50,
        index=features.index,
    )

    sensitive = pd.DataFrame({
        "gender": ["Female", "Male"] * 50,
        "age_group": ["Young", "Adult", "Senior", "Adult"] * 25,
    }, index=features.index)

    return features, targets, sensitive


def prepare_runner(
    module,
    synthetic_dataset,
    monkeypatch,
    tmp_path,
):
    features, targets, sensitive = synthetic_dataset

    preprocessor = RecordingPreprocessor()

    monkeypatch.setattr(
        module,
        "load_data",
        lambda: (features, targets),
    )

    monkeypatch.setattr(
        module,
        "extract_sensitive_features",
        lambda data: sensitive,
    )

    monkeypatch.setattr(
        module,
        "create_preprocessor",
        lambda: preprocessor,
    )

    monkeypatch.setattr(
        module.joblib,
        "load",
        lambda path: DummyModel(),
    )

    monkeypatch.setattr(
        module,
        "NUMERICAL_FEATURES",
        NUMERICAL_FEATURES,
        raising=False,
    )

    monkeypatch.setattr(
        module,
        "CATEGORICAL_FEATURES",
        CATEGORICAL_FEATURES,
        raising=False,
    )

    monkeypatch.chdir(tmp_path)

    return features, preprocessor


def test_numeric_perturbation_validity_and_integrity(
    synthetic_dataset, monkeypatch, tmp_path
):
    module = numeric_perturbation

    original, preprocessor = prepare_runner(
        module,
        synthetic_dataset,
        monkeypatch,
        tmp_path,
    )

    original_copy = original.copy(deep=True)

    module.run_numeric_perturbation()

    # Baseline plus three perturbation levels.
    assert len(preprocessor.transformed_data) == 4

    pd.testing.assert_frame_equal(original, original_copy)

    X_train, X_test, *_ = __import__(
        "sklearn.model_selection",
        fromlist=["train_test_split"],
    ).train_test_split(
        original,
        synthetic_dataset[1],
        synthetic_dataset[2],
        test_size=0.2,
        random_state=42,
        stratify=synthetic_dataset[1],
    )

    for perturbed in preprocessor.transformed_data[1:]:

        assert len(perturbed) == len(X_test)
        assert perturbed[NUMERICAL_FEATURES].notna().all().all()

        for column in NUMERICAL_FEATURES:
            assert perturbed[column].between(
                X_train[column].min(),
                X_train[column].max(),
            ).all()

    output = pd.read_csv(
        "results/robustness/numeric_perturbation/"
        "numeric_perturbation_results.csv"
    )

    assert len(output) == 3
    assert output["Perturbation Level"].tolist() == [
        "5%", "10%", "20%"
    ]


def test_categorical_perturbation_uses_valid_categories(
    synthetic_dataset, monkeypatch, tmp_path
):
    module = categorical_perturbation

    original, preprocessor = prepare_runner(
        module,
        synthetic_dataset,
        monkeypatch,
        tmp_path,
    )

    original_copy = original.copy(deep=True)

    module.run_categorical_perturbation()

    assert len(preprocessor.transformed_data) == 4

    pd.testing.assert_frame_equal(original, original_copy)

    X_train, X_test, *_ = __import__(
        "sklearn.model_selection",
        fromlist=["train_test_split"],
    ).train_test_split(
        original,
        synthetic_dataset[1],
        synthetic_dataset[2],
        test_size=0.2,
        random_state=42,
        stratify=synthetic_dataset[1],
    )

    for perturbed in preprocessor.transformed_data[1:]:

        assert len(perturbed) == len(X_test)

        for column in CATEGORICAL_FEATURES:
            assert set(perturbed[column].unique()).issubset(
                set(X_train[column].unique())
            )

    output = pd.read_csv(
        "results/robustness/categorical_perturbation/"
        "categorical_perturbation_results.csv"
    )

    assert len(output) == 3
    assert output["Perturbation Level"].tolist() == [
        "5%", "10%", "20%"
    ]


def test_missing_data_stress_uses_training_imputation(
    synthetic_dataset, monkeypatch, tmp_path
):
    module = missing_data_stress

    original, preprocessor = prepare_runner(
        module,
        synthetic_dataset,
        monkeypatch,
        tmp_path,
    )

    original_copy = original.copy(deep=True)

    module.run_missing_data_stress()

    assert len(preprocessor.transformed_data) == 4

    pd.testing.assert_frame_equal(original, original_copy)

    for imputed_data in preprocessor.transformed_data:

        assert imputed_data.isna().sum().sum() == 0
        assert len(imputed_data) == 20

    output = pd.read_csv(
        "results/robustness/missing_data/"
        "missing_data_results.csv"
    )

    assert len(output) == 3
    assert output["Missingness Level"].tolist() == [
        "5%", "10%", "20%"
    ]

    assert (output["Missing Cells"] > 0).all()
    assert output["Actual Missing Percentage"].between(
        0, 100
    ).all()


def test_distribution_shift_respects_training_bounds(
    synthetic_dataset, monkeypatch, tmp_path
):
    module = distribution_shift

    original, preprocessor = prepare_runner(
        module,
        synthetic_dataset,
        monkeypatch,
        tmp_path,
    )

    original_copy = original.copy(deep=True)

    module.run_distribution_shift()

    assert len(preprocessor.transformed_data) == 4

    pd.testing.assert_frame_equal(original, original_copy)

    X_train, X_test, *_ = __import__(
        "sklearn.model_selection",
        fromlist=["train_test_split"],
    ).train_test_split(
        original,
        synthetic_dataset[1],
        synthetic_dataset[2],
        test_size=0.2,
        random_state=42,
        stratify=synthetic_dataset[1],
    )

    for shifted in preprocessor.transformed_data[1:]:

        assert len(shifted) == len(X_test)

        for column in NUMERICAL_FEATURES:
            assert shifted[column].between(
                X_train[column].min(),
                X_train[column].max(),
            ).all()

    output = pd.read_csv(
        "results/robustness/distribution_shift/"
        "distribution_shift_results.csv"
    )

    assert len(output) == 3
    assert output["Shift Standard Deviations"].tolist() == [
        0.25, 0.50, 1.00
    ]
