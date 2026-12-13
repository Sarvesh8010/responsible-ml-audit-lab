
from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Responsible AI Audit Lab",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------

@st.cache_data
def load_csv(relative_path):
    path = RESULTS / relative_path

    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception:
        return None


def show_csv(title, relative_path):
    st.subheader(title)

    data = load_csv(relative_path)

    if data is None:
        st.info(f"Result not available: {relative_path}")
        return None

    st.dataframe(data, use_container_width=True)
    st.caption(f"{len(data)} records | {len(data.columns)} columns")

    return data


def show_image(title, relative_path, caption=None):
    path = RESULTS / relative_path

    if not path.exists():
        return

    st.subheader(title)
    st.image(str(path), use_container_width=True)

    if caption:
        st.caption(caption)


def show_metric_cards(data, columns):
    if data is None or data.empty:
        return

    available = [
        column for column in columns
        if column in data.columns
    ]

    if not available:
        return

    cols = st.columns(min(len(available), 4))

    for index, column in enumerate(available[:4]):
        value = data.iloc[0][column]

        if pd.api.types.is_numeric_dtype(data[column]):
            value = f"{value:.4f}" if pd.notna(value) else "N/A"

        cols[index].metric(column, str(value))


def show_section_intro(description):
    st.caption(description)
    st.divider()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.title("Responsible AI Audit Lab")
st.sidebar.caption("Research and model auditing framework")
st.sidebar.divider()

st.sidebar.markdown(
    """
    **Audit dimensions**

    - Model performance
    - Fairness
    - Mitigation
    - Explainability
    - Robustness
    - Privacy
    """
)

st.sidebar.divider()
st.sidebar.caption("German Credit dataset | Research prototype")


# ---------------------------------------------------------
# Main header
# ---------------------------------------------------------

st.title("Responsible AI Audit Lab")

st.markdown(
    """
    An integrated framework for evaluating machine-learning
    models across performance, fairness, explainability,
    robustness and privacy dimensions.
    """
)

st.info(
    "This dashboard presents previously generated audit results. "
    "Opening the dashboard does not retrain models or rerun experiments."
)


# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------

tabs = st.tabs([
    "Overview",
    "Fairness",
    "Mitigation",
    "Explainability",
    "Robustness",
    "Privacy",
])


# =========================================================
# 1. OVERVIEW
# =========================================================

with tabs[0]:

    show_section_intro(
        "High-level view of model performance and integrated audit outputs."
    )

    baseline = load_csv("baseline_model_results.csv")

    if baseline is not None and not baseline.empty:

        st.subheader("Baseline model performance")

        show_metric_cards(
            baseline,
            [
                "Accuracy",
                "Balanced Accuracy",
                "ROC AUC",
                "Expected Credit Cost",
            ],
        )

        st.dataframe(
            baseline,
            use_container_width=True,
        )

    st.subheader("Integrated audit summaries")

    integrated_files = {
        "Baseline summary": "integrated/baseline_summary.csv",
        "Fairness cross-validation": "integrated/fairness_cross_validation.csv",
        "Fairness mitigation": "integrated/fairness_mitigation.csv",
        "Explainability": "integrated/explainability_summary.csv",
        "Robustness": "integrated/robustness_summary.csv",
        "Privacy": "integrated/k_anonymity_summary.csv",
    }

    for title, path in integrated_files.items():

        with st.expander(title):
            show_csv(title, path)

    manifest_path = RESULTS / "integrated/source_manifest.json"

    st.subheader("Source manifest")

    if manifest_path.exists():

        try:
            with open(manifest_path, "r", encoding="utf-8") as file:
                manifest = json.load(file)

            st.json(manifest)

        except Exception as error:
            st.warning(f"Could not read source manifest: {error}")

    else:
        st.info("Source manifest is not available.")


# =========================================================
# 2. FAIRNESS
# =========================================================

with tabs[1]:

    show_section_intro(
        "Evaluate group fairness across gender and age groups, "
        "including cross-validation and bootstrap uncertainty."
    )

    show_csv(
        "Fairness cross-validation summary",
        "fairness/cross_validation/cross_validation_summary.csv",
    )

    show_csv(
        "Fold-level fairness evaluation",
        "fairness/cross_validation/cross_validation_fold_results.csv",
    )

    show_csv(
        "Group-level fairness",
        "fairness/group_level_fairness.csv",
    )

    show_csv(
        "Fairness comparison",
        "fairness/fairness_comparison.csv",
    )

    show_csv(
        "Bootstrap confidence intervals",
        "fairness/fairness_bootstrap_confidence_intervals.csv",
    )


# =========================================================
# 3. MITIGATION
# =========================================================

with tabs[2]:

    show_section_intro(
        "Compare fairness mitigation approaches and their "
        "performance trade-offs."
    )

    show_csv(
        "All mitigation results",
        "fairness/mitigation_comparison/all_mitigation_results.csv",
    )

    show_csv(
        "Mitigation summary",
        "fairness/mitigation_comparison/mitigation_summary.csv",
    )

    show_csv(
        "Reweighing comparison",
        "fairness/reweighing_comparison.csv",
    )

    show_csv(
        "Exponentiated Gradient results",
        "fairness/exponentiated_gradient/exponentiated_gradient_results.csv",
    )

    show_csv(
        "Threshold Optimizer results",
        "fairness/threshold_optimizer/threshold_optimizer_results.csv",
    )


# =========================================================
# 4. EXPLAINABILITY
# =========================================================

with tabs[3]:

    show_section_intro(
        "Inspect global and local explanations, feature importance, "
        "stability and subgroup-level explanations."
    )

    show_csv(
        "Global SHAP importance",
        "explainability/shap_global_importance.csv",
    )

    show_image(
        "SHAP global importance",
        "explainability/shap_global_importance.png",
    )

    show_image(
        "SHAP beeswarm",
        "explainability/shap_beeswarm.png",
    )

    show_image(
        "Local SHAP explanation",
        "explainability/shap_local_explanation.png",
    )

    show_csv(
        "Permutation importance",
        "explainability/permutation/permutation_importance.csv",
    )

    show_image(
        "Permutation importance — Balanced Accuracy",
        "explainability/permutation/permutation_importance_balanced_accuracy.png",
    )

    show_image(
        "Permutation importance — ROC AUC",
        "explainability/permutation/permutation_importance_roc_auc.png",
    )

    show_csv(
        "Explainability comparison",
        "explainability/comparison/explainability_comparison.csv",
    )

    show_csv(
        "SHAP stability summary",
        "explainability/stability/shap_stability_summary.csv",
    )

    show_image(
        "SHAP stability",
        "explainability/stability/shap_stability_plot.png",
    )

    show_csv(
        "Age subgroup importance",
        "explainability/subgroups/shap_age_group_importance.csv",
    )

    show_csv(
        "Gender subgroup importance",
        "explainability/subgroups/shap_gender_importance.csv",
    )

    st.subheader("Subgroup explanations")

    subgroup_images = [
        ("Young age group", "explainability/subgroups/age_group_young_lt25.png"),
        ("Adult age group", "explainability/subgroups/age_group_adult_25_54.png"),
        ("Senior age group", "explainability/subgroups/age_group_senior_55plus.png"),
        ("Female subgroup", "explainability/subgroups/gender_female.png"),
        ("Male subgroup", "explainability/subgroups/gender_male.png"),
    ]

    for title, path in subgroup_images:
        show_image(title, path)


# =========================================================
# 5. ROBUSTNESS
# =========================================================

with tabs[4]:

    show_section_intro(
        "Evaluate model degradation under numeric perturbation, "
        "categorical perturbation, missing data and distribution shift."
    )

    show_csv(
        "Robustness comparison",
        "robustness/comparison/robustness_comparison.csv",
    )

    show_csv(
        "Robustness summary",
        "robustness/comparison/robustness_summary.csv",
    )

    show_csv(
        "Subgroup robustness comparison",
        "robustness/comparison/robustness_subgroup_comparison.csv",
    )

    robustness_sections = [
        (
            "Numeric perturbation",
            "numeric_perturbation",
        ),
        (
            "Categorical perturbation",
            "categorical_perturbation",
        ),
        (
            "Missing-data stress",
            "missing_data",
        ),
        (
            "Distribution shift",
            "distribution_shift",
        ),
    ]

    for title, folder in robustness_sections:

        st.subheader(title)

        show_csv(
            f"{title} results",
            f"robustness/{folder}/{folder}_results.csv",
        )

        show_csv(
            f"{title} subgroup results",
            f"robustness/{folder}/{folder}_subgroups.csv",
        )

        show_image(
            f"{title} performance",
            f"robustness/{folder}/{folder}_performance.png",
        )

    show_image(
        "Prediction flip comparison",
        "robustness/comparison/robustness_prediction_flip_comparison.png",
    )

    show_image(
        "ROC AUC comparison",
        "robustness/comparison/robustness_roc_auc_comparison.png",
    )


# =========================================================
# 6. PRIVACY
# =========================================================

with tabs[5]:

    show_section_intro(
        "Review k-anonymity releases and differential privacy "
        "utility and fairness trade-offs."
    )

    st.subheader("K-anonymity")

    show_csv(
        "K-anonymity summary",
        "privacy/k_anonymity/k_anonymity_summary.csv",
    )

    show_csv(
        "Equivalence class sizes",
        "privacy/k_anonymity/equivalence_class_sizes.csv",
    )

    show_image(
        "K-anonymity comparison",
        "privacy/k_anonymity/k_anonymity_comparison.png",
    )

    st.subheader("Differential privacy")

    show_csv(
        "Differential privacy utility results",
        "privacy/differential_privacy/dp_utility_mean_std.csv",
    )

    show_csv(
        "Differential privacy fairness results",
        "privacy/differential_privacy/dp_fairness_mean_std.csv",
    )

    show_csv(
        "Differential privacy experiment results",
        "privacy/differential_privacy/differential_privacy_results.csv",
    )

    show_csv(
        "Differential privacy group fairness",
        "privacy/differential_privacy/dp_group_fairness_results.csv",
    )

    dp_images = [
        ("Accuracy comparison", "dp_accuracy_comparison.png"),
        ("ROC AUC comparison", "dp_roc_auc_comparison.png"),
        ("Brier score comparison", "dp_brier_comparison.png"),
        ("Expected credit cost comparison", "dp_credit_cost_comparison.png"),
    ]

    for title, filename in dp_images:

        show_image(
            title,
            f"privacy/differential_privacy/{filename}",
        )

    metadata_path = (
        RESULTS
        / "privacy"
        / "differential_privacy"
        / "dp_experiment_metadata.json"
    )

    if metadata_path.exists():

        st.subheader("Differential privacy experiment metadata")

        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                st.json(json.load(file))

        except Exception as error:
            st.warning(f"Could not read DP metadata: {error}")


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Responsible AI Audit Lab | Research prototype | "
    "Results are dataset- and experiment-specific. "
    "They do not establish universal fairness, privacy or robustness."
)
