
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# Project paths
DATA_DIR = Path("data/raw")

# Numerical attributes
NUMERICAL_FEATURES = [
    "Attribute2",
    "Attribute5",
    "Attribute8",
    "Attribute11",
    "Attribute13",
    "Attribute16",
    "Attribute18",
]

# Categorical attributes
CATEGORICAL_FEATURES = [
    "Attribute1",
    "Attribute3",
    "Attribute4",
    "Attribute6",
    "Attribute7",
    "Attribute9",
    "Attribute10",
    "Attribute12",
    "Attribute14",
    "Attribute15",
    "Attribute17",
    "Attribute19",
    "Attribute20",
]



def load_data():
    """Load and validate the German Credit dataset."""

    features_path = DATA_DIR / "german_credit_features.csv"
    targets_path = DATA_DIR / "german_credit_targets.csv"

    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {features_path}"
        )

    if not targets_path.exists():
        raise FileNotFoundError(
            f"Target dataset not found: {targets_path}"
        )

    features = pd.read_csv(features_path)
    targets = pd.read_csv(targets_path)

    expected_features = set(
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    if set(features.columns) != expected_features:
        missing = expected_features - set(features.columns)
        extra = set(features.columns) - expected_features

        raise ValueError(
            f"Feature schema mismatch. Missing: {missing}; "
            f"Unexpected: {extra}"
        )

    if len(targets.columns) != 1:
        raise ValueError(
            "Target file must contain exactly one column."
        )

    if len(features) != len(targets):
        raise ValueError(
            "Feature and target files have different row counts."
        )

    raw_targets = targets.iloc[:, 0]

    if raw_targets.isna().any():
        raise ValueError("Target column contains missing values.")

    if not raw_targets.isin([1, 2]).all():
        raise ValueError(
            "Unexpected target value. Expected only classes 1 and 2."
        )

    # Class 1 = Good credit
    # Class 2 = Bad credit
    # Binary target: 0 = Good, 1 = Bad
    y = (raw_targets == 2).astype(int)

    return features, y




def extract_sensitive_features(features):
    """Extract and validate demographic groups for fairness auditing."""

    required_columns = ["Attribute9", "Attribute13"]

    for column in required_columns:
        if column not in features.columns:
            raise ValueError(
                f"Required sensitive attribute missing: {column}"
            )

    if features[required_columns].isna().any().any():
        raise ValueError(
            "Sensitive attributes contain missing values."
        )

    gender_mapping = {
        "A91": "Male",
        "A92": "Female",
        "A93": "Male",
        "A94": "Male",
        "A95": "Female",
    }

    gender = features["Attribute9"].map(gender_mapping)

    if gender.isna().any():
        raise ValueError("Unknown gender category found.")

    age = pd.to_numeric(
        features["Attribute13"],
        errors="coerce"
    )

    if age.isna().any() or (age <= 0).any():
        raise ValueError(
            "Age must contain valid positive numeric values."
        )

    age_group = age.apply(
        lambda value: (
            "Young (<25)" if value < 25
            else "Adult (25-54)" if value <= 54
            else "Senior (55+)"
        )
    )

    return pd.DataFrame({
        "gender": gender,
        "age_group": age_group
    }, index=features.index)



def create_preprocessor():
    """Create numerical and categorical preprocessing pipelines."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            )
        ]
    )

    return preprocessor


def prepare_data(test_size=0.2, random_state=42):
    """Load, split and prepare data for model training."""

    features, targets = load_data()

    sensitive = extract_sensitive_features(features)

    # Keep all 20 original features in the baseline model.
    # Sensitive attributes are separately retained for auditing.
    X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = (
        train_test_split(
            features,
            targets,
            sensitive,
            test_size=test_size,
            random_state=random_state,
            stratify=targets
        )
    )

    preprocessor = create_preprocessor()

    # Fit only on training data to prevent data leakage.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using the already fitted preprocessor.
    X_test_processed = preprocessor.transform(X_test)

    print("\n========== PREPROCESSING COMPLETE ==========")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nGender group distribution:")
    print(sensitive_train["gender"].value_counts())

    print("\nAge group distribution:")
    print(sensitive_train["age_group"].value_counts())

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        sensitive_train,
        sensitive_test,
        preprocessor
    )


if __name__ == "__main__":
    prepare_data()
