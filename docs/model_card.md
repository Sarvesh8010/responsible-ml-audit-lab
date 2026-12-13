# Model Card — Responsible AI Audit Lab

## 1. Overview

This card documents the baseline classifiers and experimental variants evaluated using the UCI Statlog German Credit dataset. The project is an educational and research-oriented audit framework, not a deployable credit decision system.

## 2. Model Inventory

| Model | Role | Recorded configuration |
|---|---|---|
| Logistic Regression | Baseline | `max_iter=2000`, `class_weight="balanced"`, `random_state=42` |
| Decision Tree | Baseline | `max_depth=5`, `min_samples_leaf=10`, `class_weight="balanced"`, `random_state=42` |
| Random Forest | Baseline | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1` |

Additional audit variants include class-balanced Logistic Regression, gender and age reweighing, Fairlearn Exponentiated Gradient, Threshold Optimizer, and diffprivlib differentially private Logistic Regression. They are experimental variants, not interchangeable with the three baseline checkpoints.

## 3. Intended Use

**Appropriate:** academic research, responsible-AI education, audit-method demonstrations, fairness comparisons, explainability, robustness, and privacy-utility experiments.

**Inappropriate:** real credit approval or rejection, lending eligibility, pricing, credit limits, applicant ranking, or any consequential decision about an individual.

## 4. Training and Evaluation Data

The UCI Statlog German Credit dataset contains 1,000 records and 20 original attributes. The recorded baseline workflow uses 800 training records and 200 test records. Processed matrices contain 61 features.

Original target: 1 = good credit risk; 2 = bad credit risk. Project mapping: 0 = good; 1 = bad.

Recorded full-dataset demographic counts:

| Attribute | Group | Count |
|---|---|---:|
| Gender | Male | 551 |
| Gender | Female | 249 |
| Age | Young (under 25) | 110 |
| Age | Adult (25–54) | 632 |
| Age | Senior (55+) | 58 |

Recorded training target counts: 560 class 0 and 240 class 1.

## 5. Performance

Recorded 80/20 holdout results:

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 0.750 | 0.580 | 0.735 |
| Balanced accuracy | 0.7643 | 0.6190 | 0.7155 |
| Precision | 0.5581 | 0.3909 | 0.5479 |
| Recall | 0.8000 | 0.7167 | 0.6667 |
| F1 | 0.6575 | 0.5059 | 0.6015 |
| ROC AUC | 0.8058 | 0.6338 | 0.7955 |
| Brier score | 0.1824 | 0.2703 | 0.1818 |
| Expected credit cost | 0.490 | 0.760 | 0.665 |

Expected-cost assumptions: cost 5 for actual bad credit predicted as good; cost 1 for actual good credit predicted as bad. These are project assumptions, not validated real-world loss estimates.

Repeated stratified cross-validation evaluates six configurations over 15 folds each. Its fold standard deviations are descriptive, not independent-sample confidence intervals.

## 6. Fairness

The project evaluates gender and age groups using demographic parity difference, disparate impact ratio, equal opportunity difference, equalized odds difference, and group-level rates and counts.

In repeated cross-validation:
- Gender reweighing mean gender demographic-parity difference: 0.0521, versus 0.1084 for standard Logistic Regression.
- Gender reweighing mean gender disparate-impact ratio: 0.9348, versus 0.8647.
- Age reweighing mean age demographic-parity difference: 0.1761, versus 0.2079.
- Age reweighing mean age disparate-impact ratio: 0.7969, versus 0.7639.

Disparities remain. Age-group estimates have substantial variability, and the Senior group is small. The holdout bootstrap uses 2,000 paired-record resamples, but intervals condition on fixed predictions and the holdout sample.

## 7. Explainability

The project uses SHAP and permutation importance, including global, local, subgroup, and stability analyses. The integrated comparison reports Spearman rank correlation 0.3053 (p=0.0167) and seven overlapping features among the respective top tens (70%). Feature importance describes model behavior; it does not establish causality.

## 8. Robustness

The project evaluates numeric perturbation, categorical perturbation, missing-data stress, and distribution shift. The integrated categorical-perturbation summary reports mean prediction-flip rate 0.1233 and maximum ROC AUC degradation 0.0806. Distribution shift reports maximum accuracy degradation 0.1550.

These are selected controlled tests, not formal adversarial robustness certification.

## 9. Privacy

The project evaluates diffprivlib Logistic Regression at epsilon 0.5, 1, 2, and 4 over five seeds, plus a separate k-anonymity data-release analysis.

The DP guarantee is conditional on the estimator, mechanism, configuration, and assumptions. The project uses a data-norm bound of 10; the privacy audit notes it was selected after inspecting observed feature norms, so independence from the private dataset has not been established. The guarantee does not automatically cover preprocessing, the source dataset, or all outputs. Multiple model releases require composition accounting.

The public source dataset is not made private by these experiments.

## 10. Risks and Limitations

- Only 1,000 historical records.
- May not represent contemporary applicants or other populations.
- Uneven and small subgroup sizes, particularly Senior applicants.
- Holdout results depend on one split.
- Fairness definitions can conflict.
- Some mitigation methods require sensitive attributes during training or prediction.
- Randomized post-processing can vary.
- Explanations are not causal.
- Robustness tests cover selected perturbations only.
- Privacy guarantees are mechanism- and assumption-specific.
- No external validation on contemporary independent data is documented.

## 11. Operational Notes

The Streamlit dashboard displays generated outputs; it does not retrain models or execute experiments when launched. Training and reporting are separate commands.

The latest recorded test run completed with 84 passing tests and 60 non-blocking deprecation warnings. Independent checkpoint verification reported zero absolute difference across 24 recomputed metric comparisons for the three baseline models.

## 12. Ethical Use Statement

Credit decisions can materially affect access to financial services. Historical labels and demographic patterns may encode past institutional practices. Aggregate metrics cannot establish that individual decisions are justified or fair.

**No model described here is approved for real-world credit decisions.**
