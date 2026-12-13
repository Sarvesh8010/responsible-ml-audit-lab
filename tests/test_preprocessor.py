
import pandas as pd
import pytest

from responsible_audit.preprocessing import preprocessor as prep


def make_valid_features(rows=4):
    return pd.DataFrame({
        "Attribute1": ["A11"] * rows,
        "Attribute2": [6] * rows,
        "Attribute3": ["A30"] * rows,
        "Attribute4": ["A40"] * rows,
        "Attribute5": [1000] * rows,
        "Attribute6": ["A61"] * rows,
        "Attribute7": ["A71"] * rows,
        "Attribute8": [4] * rows,
        "Attribute9": ["A91", "A92", "A93", "A94"][:rows],
        "Attribute10": ["A101"] * rows,
        "Attribute11": [4] * rows,
        "Attribute12": ["A121"] * rows,
        "Attribute13": [20, 25, 54, 55][:rows],
        "Attribute14": ["A141"] * rows,
        "Attribute15": ["A151"] * rows,
        "Attribute16": [2] * rows,
        "Attribute17": ["A171"] * rows,
        "Attribute18": [1] * rows,
        "Attribute19": ["A191"] * rows,
        "Attribute20": ["A201"] * rows,
    })


def test_target_mapping_and_dataset_loading(tmp_path, monkeypatch):

    features = make_valid_features()
    targets = pd.DataFrame({"class": [1, 2, 1, 2]})

    features.to_csv(
        tmp_path / "german_credit_features.csv",
        index=False
    )

    targets.to_csv(
        tmp_path / "german_credit_targets.csv",
        index=False
    )

    monkeypatch.setattr(prep, "DATA_DIR", tmp_path)

    loaded_features, y = prep.load_data()

    assert len(loaded_features) == 4
    assert y.tolist() == [0, 1, 0, 1]


def test_unexpected_target_value_is_rejected(tmp_path, monkeypatch):

    make_valid_features().to_csv(
        tmp_path / "german_credit_features.csv",
        index=False
    )

    pd.DataFrame({"class": [1, 2, 3, 1]}).to_csv(
        tmp_path / "german_credit_targets.csv",
        index=False
    )

    monkeypatch.setattr(prep, "DATA_DIR", tmp_path)

    with pytest.raises(ValueError, match="Unexpected target"):
        prep.load_data()


def test_mismatched_feature_and_target_rows_are_rejected(
    tmp_path, monkeypatch
):

    make_valid_features().to_csv(
        tmp_path / "german_credit_features.csv",
        index=False
    )

    pd.DataFrame({"class": [1, 2]}).to_csv(
        tmp_path / "german_credit_targets.csv",
        index=False
    )

    monkeypatch.setattr(prep, "DATA_DIR", tmp_path)

    with pytest.raises(ValueError, match="different row counts"):
        prep.load_data()


def test_missing_feature_column_is_rejected(tmp_path, monkeypatch):

    features = make_valid_features().drop(columns=["Attribute2"])

    features.to_csv(
        tmp_path / "german_credit_features.csv",
        index=False
    )

    pd.DataFrame({"class": [1, 2, 1, 2]}).to_csv(
        tmp_path / "german_credit_targets.csv",
        index=False
    )

    monkeypatch.setattr(prep, "DATA_DIR", tmp_path)

    with pytest.raises(ValueError, match="Feature schema mismatch"):
        prep.load_data()


def test_gender_and_age_group_mapping():

    features = make_valid_features()

    result = prep.extract_sensitive_features(features)

    assert result["gender"].tolist() == [
        "Male", "Female", "Male", "Male"
    ]

    assert result["age_group"].tolist() == [
        "Young (<25)",
        "Adult (25-54)",
        "Adult (25-54)",
        "Senior (55+)"
    ]


def test_unknown_gender_category_is_rejected():

    features = make_valid_features()
    features.loc[0, "Attribute9"] = "UNKNOWN"

    with pytest.raises(ValueError, match="Unknown gender"):
        prep.extract_sensitive_features(features)


def test_invalid_age_is_rejected():

    features = make_valid_features()

    features["Attribute13"] = features["Attribute13"].astype(object)
    features.loc[0, "Attribute13"] = "invalid"

    with pytest.raises(ValueError, match="Age must contain"):
        prep.extract_sensitive_features(features)


def test_missing_sensitive_attribute_is_rejected():

    features = make_valid_features()
    features.loc[0, "Attribute9"] = None

    with pytest.raises(ValueError, match="missing values"):
        prep.extract_sensitive_features(features)
