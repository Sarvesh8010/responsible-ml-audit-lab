
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "integrated"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
SOURCE_CODE_DIR = PROJECT_ROOT / "src" / "responsible_audit"


SOURCE_FILES = {
    "baseline": "baseline_model_results.csv",
    "fairness_cv": "fairness/cross_validation/cross_validation_summary.csv",
    "fairness_mitigation": "fairness/mitigation_comparison/mitigation_summary.csv",
    "fairness_bootstrap": "fairness/fairness_bootstrap_confidence_intervals.csv",
    "explainability": "explainability/comparison/explainability_comparison_summary.csv",
    "robustness": "robustness/comparison/robustness_summary.csv",
    "k_anonymity": "privacy/k_anonymity/k_anonymity_summary.csv",
    "dp_utility": "privacy/differential_privacy/differential_privacy_results.csv",
    "dp_fairness": "privacy/differential_privacy/dp_fairness_summary.csv",
}


TRACKED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "plotly",
    "streamlit",
    "pyyaml",
    "ucimlrepo",
    "fairlearn",
    "shap",
    "diffprivlib",
    "pytest",
    "jupyter",
    "setuptools",
]


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_source(name: str, relative_path: str) -> pd.DataFrame:
    """Read a required source CSV and fail clearly if unavailable."""
    path = RESULTS_DIR / relative_path

    if not path.exists():
        raise FileNotFoundError(
            f"Required reporting source is missing: {path}"
        )

    return pd.read_csv(path)


def save_csv(data: pd.DataFrame, filename: str) -> None:
    """Save a consolidated reporting table."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_DIR / filename, index=False)


def calculate_dp_utility(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate DP utility statistics across individual seeds."""

    required = {
        "Model", "Epsilon", "Seed", "Accuracy",
        "Balanced Accuracy", "ROC_AUC_Bad",
        "Brier_Score_Bad", "Expected_Credit_Cost",
    }

    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"DP utility file is missing columns: {sorted(missing)}"
        )

    standard = data[
        data["Model"] == "Standard Logistic Regression"
    ].copy()

    private = data[
        data["Model"] == "Differentially Private Logistic Regression"
    ].copy()

    if private.empty:
        raise ValueError(
            "No differentially private model results were found."
        )

    metrics = [
        "Accuracy",
        "Balanced Accuracy",
        "Precision_Bad",
        "Recall_Bad",
        "F1_Bad",
        "ROC_AUC_Bad",
        "Brier_Score_Bad",
        "Expected_Credit_Cost",
    ]

    summary = (
        private.groupby("Epsilon")[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "Epsilon" if column[0] == "Epsilon"
        else f"{column[0]}_{column[1]}"
        for column in summary.columns
    ]

    return summary, standard


def calculate_dp_fairness(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate fairness mean and standard deviation across DP seeds."""

    required = {
        "Model",
        "Epsilon",
        "Seed",
        "Sensitive_Attribute",
        "Demographic_Parity_Gap",
        "Disparate_Impact_Ratio",
        "Equal_Opportunity_Gap_Good",
        "FPR_Gap_Bad",
    }

    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"DP fairness file is missing columns: {sorted(missing)}"
        )

    private = data[
        data["Model"] == "Differentially Private Logistic Regression"
    ].copy()

    if private.empty:
        raise ValueError("No DP fairness results were found.")

    metrics = [
        "Demographic_Parity_Gap",
        "Disparate_Impact_Ratio",
        "Equal_Opportunity_Gap_Good",
        "FPR_Gap_Bad",
    ]

    summary = (
        private.groupby(["Epsilon", "Sensitive_Attribute"])[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in column if part != "")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]

    return summary


def validate_bootstrap_results(data: pd.DataFrame) -> None:
    """Validate the structure and completeness of bootstrap results."""

    required = {
        "Model",
        "Attribute",
        "Metric",
        "Point Estimate",
        "Confidence Level",
        "Lower CI",
        "Upper CI",
        "Bootstrap Replicates",
        "Valid Replicates",
        "Invalid Replicates",
        "Valid Fraction",
    }

    missing = required.difference(data.columns)

    if missing:
        raise ValueError(
            f"Bootstrap results are missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Bootstrap results cannot be empty.")

    if data.duplicated(
        ["Model", "Attribute", "Metric"]
    ).any():
        raise ValueError(
            "Bootstrap results contain duplicate model/attribute/metric rows."
        )

    if data[
        ["Point Estimate", "Lower CI", "Upper CI"]
    ].isna().any().any():
        raise ValueError(
            "Bootstrap results contain missing estimates or confidence bounds."
        )

    if (data["Lower CI"] > data["Upper CI"]).any():
        raise ValueError(
            "Bootstrap confidence interval lower bounds exceed upper bounds."
        )

    if (
        data["Valid Replicates"] + data["Invalid Replicates"]
        != data["Bootstrap Replicates"]
    ).any():
        raise ValueError(
            "Bootstrap replicate counts are inconsistent."
        )


def collect_environment() -> dict:
    """Record the Python runtime and installed project dependencies."""

    packages = {}

    for package in TRACKED_PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }


def collect_git_provenance() -> dict:
    """Inspect local Git state without reading remotes or contacting networks."""

    git_directory = PROJECT_ROOT / ".git"

    if not git_directory.exists():
        return {
            "available": False,
            "reason": "No local .git directory exists.",
            "remote_information_collected": False,
        }

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

        return {
            "available": True,
            "commit": commit,
            "working_tree_clean": not bool(status),
            "uncommitted_change_count": len(status.splitlines()) if status else 0,
            "remote_information_collected": False,
        }

    except (subprocess.SubprocessError, OSError) as error:
        return {
            "available": False,
            "reason": f"Local Git inspection failed: {type(error).__name__}",
            "remote_information_collected": False,
        }


def collect_dataset_provenance() -> dict:
    """Record fingerprints and structural information for raw CSV datasets."""

    if not DATA_DIR.exists():
        return {
            "available": False,
            "reason": "Raw dataset directory does not exist.",
            "files": [],
        }

    entries = []

    for path in sorted(DATA_DIR.glob("*.csv")):
        data = pd.read_csv(path)

        entries.append({
            "filename": path.name,
            "sha256": sha256_file(path),
            "rows": len(data),
            "columns": list(data.columns),
            "missing_values": int(data.isna().sum().sum()),
        })

    return {
        "available": bool(entries),
        "files": entries,
    }


def collect_code_provenance() -> dict:
    """Fingerprint Python source files belonging to this project package."""

    if not SOURCE_CODE_DIR.exists():
        return {
            "available": False,
            "files": [],
        }

    entries = []

    for path in sorted(SOURCE_CODE_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue

        entries.append({
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(path),
        })

    return {
        "available": bool(entries),
        "file_count": len(entries),
        "files": entries,
    }


def collect_experiment_protocol() -> dict:
    """Record verified experiment settings used by the current implementation."""

    return {
        "baseline": {
            "test_size": 0.20,
            "split_strategy": "Stratified train/test split",
            "random_state": 42,
        },
        "fairness_cross_validation": {
            "method": "RepeatedStratifiedKFold",
            "n_splits": 5,
            "n_repeats": 3,
            "random_state": 42,
        },
        "fairness_bootstrap": {
            "replicates": 2000,
            "confidence_level": 0.95,
            "random_state": 42,
        },
        "explainability": {
            "permutation_importance_repeats": 20,
            "random_state": 42,
        },
        "differential_privacy": {
            "epsilon_values": [0.5, 1.0, 2.0, 4.0],
            "random_seeds": [11, 22, 33, 44, 55],
            "data_norm": 10.0,
            "logistic_regression_C": 1.0,
            "max_iter": 2000,
            "tolerance": 0.0001,
            "jobs": 1,
        },
        "target_mapping": {
            "raw_class_1": "Good credit (0)",
            "raw_class_2": "Bad credit (1)",
        },
    }


def build_manifest(source_paths: dict[str, str]) -> dict:
    """Record reporting sources and project-level provenance."""

    entries = []

    for name, relative_path in source_paths.items():
        path = RESULTS_DIR / relative_path

        if not path.exists():
            raise FileNotFoundError(
                f"Required reporting source is missing: {path}"
            )

        data = pd.read_csv(path)

        entries.append({
            "name": name,
            "path": relative_path,
            "rows": len(data),
            "columns": list(data.columns),
            "sha256": sha256_file(path),
        })

    return {
        "project": "Responsible AI Audit Lab",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_count": len(entries),
        "sources": entries,
        "environment": collect_environment(),
        "git": collect_git_provenance(),
        "datasets": collect_dataset_provenance(),
        "code": collect_code_provenance(),
        "experiment_protocol": collect_experiment_protocol(),
    }


def export_results() -> None:
    """Generate integrated reporting tables and provenance manifest."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "baseline_summary.csv": read_source(
            "baseline", SOURCE_FILES["baseline"]
        ),
        "fairness_cross_validation.csv": read_source(
            "fairness_cv", SOURCE_FILES["fairness_cv"]
        ),
        "fairness_mitigation.csv": read_source(
            "fairness_mitigation", SOURCE_FILES["fairness_mitigation"]
        ),
        "fairness_bootstrap_confidence_intervals.csv": read_source(
            "fairness_bootstrap", SOURCE_FILES["fairness_bootstrap"]
        ),
        "explainability_summary.csv": read_source(
            "explainability", SOURCE_FILES["explainability"]
        ),
        "robustness_summary.csv": read_source(
            "robustness", SOURCE_FILES["robustness"]
        ),
        "k_anonymity_summary.csv": read_source(
            "k_anonymity", SOURCE_FILES["k_anonymity"]
        ),
    }

    validate_bootstrap_results(
        tables["fairness_bootstrap_confidence_intervals.csv"]
    )

    for filename, data in tables.items():
        save_csv(data, filename)

    dp_utility = read_source(
        "dp_utility", SOURCE_FILES["dp_utility"]
    )

    dp_utility_summary, dp_baseline = calculate_dp_utility(
        dp_utility
    )

    save_csv(dp_utility_summary, "dp_utility_summary.csv")
    save_csv(dp_baseline, "dp_standard_baseline_reference.csv")

    dp_fairness = read_source(
        "dp_fairness", SOURCE_FILES["dp_fairness"]
    )

    dp_fairness_summary = calculate_dp_fairness(dp_fairness)

    save_csv(dp_fairness_summary, "dp_fairness_summary.csv")

    manifest = build_manifest(SOURCE_FILES)

    manifest_path = OUTPUT_DIR / "source_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("Integrated reporting exports generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Source files verified: {manifest['source_count']}")
    print(f"Consolidated tables generated: {len(tables) + 3}")
    print("Manifest generated: source_manifest.json")
    print(
        "Dataset files fingerprinted:",
        len(manifest["datasets"]["files"]),
    )
    print(
        "Python source files fingerprinted:",
        manifest["code"].get("file_count", 0),
    )
    print(
        "Local Git available:",
        manifest["git"]["available"],
    )


if __name__ == "__main__":
    export_results()
