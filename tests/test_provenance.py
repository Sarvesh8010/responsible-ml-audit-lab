
import hashlib
import json

import pandas as pd

from responsible_audit.reporting import export


def test_environment_records_python_and_packages():
    environment = export.collect_environment()

    assert environment["python_version"]
    assert environment["python_implementation"]
    assert "numpy" in environment["packages"]
    assert "scikit-learn" in environment["packages"]


def test_git_provenance_records_unavailable_without_git(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(export, "PROJECT_ROOT", tmp_path)

    result = export.collect_git_provenance()

    assert result["available"] is False
    assert result["remote_information_collected"] is False


def test_dataset_provenance_records_hash_and_structure(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)

    source = data_dir / "sample.csv"

    pd.DataFrame({
        "feature": [1, 2, 3],
        "target": [0, 1, 0],
    }).to_csv(source, index=False)

    monkeypatch.setattr(export, "DATA_DIR", data_dir)

    result = export.collect_dataset_provenance()

    expected_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    assert result["available"] is True
    assert len(result["files"]) == 1
    assert result["files"][0]["sha256"] == expected_hash
    assert result["files"][0]["rows"] == 3
    assert result["files"][0]["missing_values"] == 0


def test_code_provenance_records_source_hashes(
    tmp_path, monkeypatch
):
    source_dir = tmp_path / "src" / "responsible_audit"
    source_dir.mkdir(parents=True)

    source = source_dir / "sample.py"
    source.write_text("VALUE = 42\n", encoding="utf-8")

    monkeypatch.setattr(export, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(export, "SOURCE_CODE_DIR", source_dir)

    result = export.collect_code_provenance()

    expected_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    assert result["available"] is True
    assert result["file_count"] == 1
    assert result["files"][0]["sha256"] == expected_hash


def test_experiment_protocol_contains_verified_settings():
    protocol = export.collect_experiment_protocol()

    assert protocol["baseline"]["test_size"] == 0.20
    assert protocol["baseline"]["random_state"] == 42

    assert protocol["fairness_cross_validation"]["n_splits"] == 5
    assert protocol["fairness_cross_validation"]["n_repeats"] == 3

    assert protocol["fairness_bootstrap"]["replicates"] == 2000

    assert protocol["differential_privacy"]["epsilon_values"] == [
        0.5, 1.0, 2.0, 4.0
    ]

    assert protocol["differential_privacy"]["random_seeds"] == [
        11, 22, 33, 44, 55
    ]


def test_manifest_preserves_original_fields_and_adds_provenance(
    tmp_path, monkeypatch
):
    source = tmp_path / "baseline.csv"

    pd.DataFrame({
        "Model": ["Logistic Regression"],
        "Accuracy": [0.75],
    }).to_csv(source, index=False)

    monkeypatch.setattr(export, "RESULTS_DIR", tmp_path)

    manifest = export.build_manifest({
        "baseline": "baseline.csv"
    })

    assert manifest["project"] == "Responsible AI Audit Lab"
    assert manifest["source_count"] == 1
    assert manifest["sources"][0]["name"] == "baseline"
    assert manifest["sources"][0]["sha256"] == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    assert "environment" in manifest
    assert "git" in manifest
    assert "datasets" in manifest
    assert "code" in manifest
    assert "experiment_protocol" in manifest


def test_dataset_provenance_handles_missing_directory(
    tmp_path, monkeypatch
):
    missing_dir = tmp_path / "missing_data"

    monkeypatch.setattr(export, "DATA_DIR", missing_dir)

    result = export.collect_dataset_provenance()

    assert result["available"] is False
    assert result["files"] == []
