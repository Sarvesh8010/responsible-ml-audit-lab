
import numpy as np
import pandas as pd
import pytest

from responsible_audit.privacy import k_anonymity as ka


def test_generalise_age():
    assert ka.generalise_age(23, 5) == "20-24"
    assert ka.generalise_age(37, 10) == "30-39"
    assert ka.generalise_age(58, 20) == "40-59"


def test_generalise_employment():
    assert ka.generalise_employment("A71") == "Unemployed_or_under_1_year"
    assert ka.generalise_employment("A72") == "Unemployed_or_under_1_year"
    assert ka.generalise_employment("A73") == "1_to_under_4_years"
    assert ka.generalise_employment("A74") == "4_or_more_years"
    assert ka.generalise_employment("A75") == "4_or_more_years"


def test_generalise_employment_rejects_unknown_category():
    with pytest.raises(ValueError):
        ka.generalise_employment("A99")


def test_calculate_equivalence_classes():
    data = pd.DataFrame({
        "age_group": ["20-24", "20-24", "20-24", "30-34"],
        "employment_group": ["1_to_under_4_years"] * 4,
        "gender": ["Male", "Male", "Male", "Female"],
    })

    result = ka.calculate_equivalence_classes(data)

    assert result["Class Size"].sum() == 4
    assert sorted(result["Class Size"].tolist()) == [1, 3]


def test_calculate_k_anonymity_detects_violations():
    data = pd.DataFrame({
        "age_group": ["20-24"] * 5 + ["30-34"] * 3,
        "employment_group": ["1_to_under_4_years"] * 8,
        "gender": ["Male"] * 8,
    })

    result = ka.calculate_k_anonymity(data)

    assert result["Minimum K"] == 3
    assert result["Number of Equivalence Classes"] == 2
    assert result["Classes Below K=5"] == 1
    assert result["Records in Classes Below K=5"] == 3
    assert result["K=5 Satisfied"] is False


def test_calculate_k_anonymity_passes_when_all_classes_are_safe():
    data = pd.DataFrame({
        "age_group": ["20-24"] * 5 + ["30-34"] * 6,
        "employment_group": ["1_to_under_4_years"] * 11,
        "gender": ["Male"] * 11,
    })

    result = ka.calculate_k_anonymity(data)

    assert result["Minimum K"] == 5
    assert result["Classes Below K=5"] == 0
    assert result["K=5 Satisfied"] is True


def test_calculate_k_anonymity_handles_empty_data():
    data = pd.DataFrame(
        columns=["age_group", "employment_group", "gender"]
    )

    result = ka.calculate_k_anonymity(data)

    assert result["Minimum K"] == 0
    assert result["K=5 Satisfied"] is False


def test_information_loss_calculation():
    original = pd.DataFrame({
        "age": [20, 21, 22, 23, 24],
    })

    retained = pd.Series(
        [True, True, True, True, False]
    )

    age_loss, suppression_rate = ka.calculate_information_loss(
        original,
        5,
        retained,
    )

    assert age_loss >= 0
    assert suppression_rate == pytest.approx(0.2)


def test_information_loss_when_no_records_are_retained():
    original = pd.DataFrame({
        "age": [20, 21, 22],
    })

    retained = pd.Series([False, False, False])

    age_loss, suppression_rate = ka.calculate_information_loss(
        original,
        5,
        retained,
    )

    assert np.isnan(age_loss)
    assert suppression_rate == 1.0


def test_end_to_end_release_suppresses_small_classes(
    monkeypatch,
    tmp_path,
):
    features = pd.DataFrame({
        "Attribute13": [30] * 5 + [60] * 4,
        "Attribute7": ["A73"] * 5 + ["A75"] * 4,
    })

    sensitive = pd.DataFrame({
        "gender": ["Male"] * 5 + ["Female"] * 4,
        "age_group": ["Adult"] * 5 + ["Senior"] * 4,
    })

    monkeypatch.setattr(
        ka,
        "load_data",
        lambda: (features, pd.DataFrame()),
    )

    monkeypatch.setattr(
        ka,
        "extract_sensitive_features",
        lambda data: sensitive,
    )

    monkeypatch.chdir(tmp_path)

    ka.run_k_anonymity()

    output_dir = tmp_path / "results" / "privacy" / "k_anonymity"

    for interval in ka.AGE_INTERVALS:
        release_path = (
            output_dir / f"anonymised_release_age_{interval}.csv"
        )

        assert release_path.exists()

        released = pd.read_csv(release_path)

        assert len(released) == 5
        assert set(released.columns) == {
            "age_group",
            "employment_group",
            "gender",
        }

        stats = ka.calculate_k_anonymity(released)
        assert stats["K=5 Satisfied"] is True

    summary = pd.read_csv(
        output_dir / "k_anonymity_summary.csv"
    )

    assert len(summary) == len(ka.AGE_INTERVALS)
    assert summary["K=5 Satisfied After Suppression"].all()
    assert (summary["Records Suppressed"] == 4).all()
