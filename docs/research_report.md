# Responsible AI Audit Lab — Research Report

**Dataset:** UCI Statlog German Credit  
**Scope:** Predictive performance, fairness, mitigation, explainability, robustness, and privacy.  
**Status:** Experimental research report. Findings are limited to the recorded project outputs.

## Abstract

Responsible AI Audit Lab is a modular framework for examining machine-learning systems across predictive performance, group fairness, mitigation, explainability, robustness, and privacy. The project uses the 1,000-record UCI Statlog German Credit dataset as an educational benchmark.

On the recorded 80/20 holdout split, Logistic Regression achieved accuracy 0.750, balanced accuracy 0.7643, ROC AUC 0.8058, and expected credit cost 0.490. Repeated stratified cross-validation compared six configurations over 90 evaluations. Gender reweighing reduced mean gender demographic-parity difference relative to standard Logistic Regression in that protocol, while age disparities remained material. The explainability comparison reported Spearman rank correlation 0.3053 and seven overlapping features among the respective top tens. Robustness experiments showed different sensitivities across perturbation families. Differentially private Logistic Regression had lower mean utility than the recorded standard reference, but the standard reference is one fit (seed 11), whereas DP results average five seeds. The k-anonymity experiment produced three releases satisfying k=5 after suppression.

The dataset is small and historical. These results do not establish that any model is unbiased, universally fair, production-ready, or appropriate for real credit decisions.

## 1. Research Questions

1. How do Logistic Regression, Decision Tree, and Random Forest compare on predictive performance and expected credit cost?
2. Do prediction and error rates differ across the project's gender and age groups?
3. How do reweighing, class weighting, Exponentiated Gradient, and Threshold Optimizer affect measured fairness and utility?
4. How consistent are SHAP and permutation feature rankings, and how do explanations vary across runs and subgroups?
5. How sensitive are predictions to numeric and categorical perturbations, missing data, and distribution shift?
6. What utility and fairness trade-offs are observed with differentially private Logistic Regression?
7. What suppression and information-loss trade-offs arise from k-anonymous data releases?

## 2. Dataset and Target

The benchmark is the UCI Statlog German Credit dataset (1,000 records, 20 original attributes), DOI [10.24432/C5NC77](https://doi.org/10.24432/C5NC77), licensed CC BY 4.0.

Original target encoding: 1 = good credit risk; 2 = bad credit risk. Project mapping: 0 = good; 1 = bad.

Audited attributes:
- Gender: Male and Female.
- Age: Young (under 25), Adult (25–54), Senior (55+).

The project cost assumption is 5 for actual bad credit predicted as good, and 1 for actual good credit predicted as bad. This is an experimental assumption, not a validated real-world loss estimate.

## 3. Experimental Design

### 3.1 Baseline holdout

The recorded split contains 800 training records and 200 test records; processed matrices contain 61 features. Training target counts were 560 class-0 and 240 class-1.

Models:
- Logistic Regression: `max_iter=2000`, class-balanced, random state 42.
- Decision Tree: maximum depth 5, minimum leaf size 10, class-balanced, random state 42.
- Random Forest: 200 estimators, maximum depth 8, minimum leaf size 5, class-balanced, random state 42, `n_jobs=-1`.

Metrics: accuracy, balanced accuracy, precision, recall, F1, ROC AUC, Brier score, and expected credit cost.

### 3.2 Repeated fairness cross-validation

Six configurations were evaluated using repeated stratified five-fold cross-validation with three repeats: 15 folds per configuration and 90 evaluations overall. Configurations: standard Logistic Regression, class-balanced Logistic Regression, gender reweighing, age reweighing, Decision Tree, and Random Forest. Preprocessing is fitted within each training fold.

Fold means and standard deviations are descriptive; folds are not independent observations and these standard deviations are not confidence intervals.

### 3.3 Holdout mitigation and uncertainty

The mitigation comparison uses a single 80/20 holdout. It includes class weighting, gender and age reweighing, Exponentiated Gradient, and Threshold Optimizer. Some post-processing methods may require sensitive attributes at prediction time. Blank ROC AUC fields mean the metric was not reported, not that it equals zero.

The fairness bootstrap uses 2,000 paired-record replicates, random state 42, and minimum valid fraction 0.8. All 2,000 replicates were valid for reported combinations. Intervals condition on fixed model predictions and holdout records; they do not include model-training or split uncertainty.

### 3.4 Explainability and robustness

Explainability includes SHAP, permutation importance, local/global and subgroup analyses, and stability analysis. Robustness includes numeric perturbation, categorical perturbation, missing-data stress, and distribution shift. These are controlled stress tests, not formal adversarial robustness certification.

### 3.5 Privacy

The privacy work has two distinct parts:
- k-anonymity: generalisation, quasi-identifier equivalence classes, and suppression to satisfy k=5.
- Differential privacy: diffprivlib Logistic Regression at epsilon 0.5, 1, 2, and 4, with five random seeds per epsilon.

The DP mechanism's guarantee is conditional on its implementation and assumptions. The project records a data-norm bound of 10; the existing privacy audit notes that it was selected after inspecting observed feature norms, so independence from the private dataset has not been established. DP does not automatically protect preprocessing, the public source dataset, or every project output. Multiple releases require composition accounting.

## 4. Results

### 4.1 Baseline holdout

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

Logistic Regression had the strongest recorded holdout accuracy, balanced accuracy, precision, recall, F1, ROC AUC, and expected cost. Random Forest had a slightly lower Brier score. This is one split, not a universal ranking.

### 4.2 Repeated cross-validation

| Configuration | Accuracy mean ± SD | Balanced accuracy mean ± SD | ROC AUC mean ± SD | Expected cost mean ± SD |
|---|---:|---:|---:|---:|
| Standard Logistic Regression | 0.7497 ± 0.0291 | 0.6717 ± 0.0318 | 0.7806 ± 0.0309 | 0.8783 ± 0.0798 |
| Class-Balanced Logistic Regression | 0.7133 ± 0.0255 | 0.7108 ± 0.0253 | 0.7799 ± 0.0299 | 0.6413 ± 0.0621 |
| Gender Reweighing | 0.7497 ± 0.0286 | 0.6694 ± 0.0304 | 0.7784 ± 0.0324 | 0.8877 ± 0.0742 |
| Age Reweighing | 0.7493 ± 0.0278 | 0.6676 ± 0.0287 | 0.7785 ± 0.0302 | 0.8947 ± 0.0682 |
| Decision Tree | 0.6580 ± 0.0351 | 0.6719 ± 0.0412 | 0.7143 ± 0.0361 | 0.6940 ± 0.1209 |
| Random Forest | 0.7313 ± 0.0300 | 0.7113 ± 0.0250 | 0.7902 ± 0.0305 | 0.6753 ± 0.0539 |

Class-balanced Logistic Regression had the lowest mean expected cost (0.6413). Random Forest had the highest mean ROC AUC (0.7902) and balanced accuracy (0.7113, narrowly above class-balanced Logistic Regression).

For gender, gender reweighing mean demographic-parity difference was 0.0521 versus 0.1084 for standard Logistic Regression; mean disparate-impact ratio was 0.9348 versus 0.8647. For age, age reweighing mean demographic-parity difference was 0.1761 versus 0.2079 for standard Logistic Regression; mean disparate-impact ratio was 0.7969 versus 0.7639. Age disparities remain material.

### 4.3 Selected holdout mitigation results

| Method | Audited attribute | Demographic parity difference | Disparate impact ratio | Equal opportunity difference | Accuracy |
|---|---|---:|---:|---:|---:|
| Standard Logistic Regression | Gender | 0.1264 | 0.8417 | 0.0798 | 0.780 |
| Gender Reweighing | Gender | 0.0177 | 0.9766 | 0.0150 | 0.760 |
| Exponentiated Gradient (gender) | Gender | 0.0295 | 0.9617 | 0.0195 | 0.760 |
| Threshold Optimizer (age) | Age | 0.0048 | 0.9877 | 0.1789 | 0.595 |

A method can improve one fairness metric while worsening another or reducing utility. These results are from one holdout.

### 4.4 Bootstrap intervals

| Attribute | Metric | Point estimate | 95% interval |
|---|---|---:|---:|
| Gender | Demographic parity difference | 0.0889 | [0.0039, 0.2434] |
| Gender | Disparate impact ratio | 0.8511 | [0.6239, 0.9926] |
| Gender | Equal opportunity difference | 0.0645 | [0.0035, 0.2399] |
| Gender | Equalized odds difference | 0.0750 | [0.0251, 0.2983] |
| Age | Demographic parity difference | 0.1575 | [0.0372, 0.4231] |
| Age | Disparate impact ratio | 0.7456 | [0.4474, 0.9370] |
| Age | Equal opportunity difference | 0.0584 | [0.0268, 0.3546] |
| Age | Equalized odds difference | 0.2105 | [0.0986, 0.4211] |

These intervals are conditional on fixed holdout predictions and do not capture model-training or split uncertainty.

### 4.5 Explainability

| Measure | Result |
|---|---:|
| Spearman rank correlation | 0.3053 |
| Spearman p-value | 0.0167 |
| Top-ten overlap | 7 of 10 (70%) |

The ranking correlation is modest despite top-ten overlap. Feature importance describes model behavior, not causality.

### 4.6 Robustness

| Experiment | Mean accuracy | Mean balanced accuracy | Mean ROC AUC | Mean prediction-flip rate | Mean probability change | Max ROC AUC degradation | Max accuracy degradation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Categorical perturbation | 0.7267 | 0.7286 | 0.7584 | 0.1233 | 0.1001 | 0.0806 | 0.0450 |
| Distribution shift | 0.6633 | 0.7183 | 0.8048 | 0.1200 | 0.0931 | 0.0029 | 0.1550 |
| Missing data | 0.7600 | 0.7540 | 0.7954 | 0.0833 | 0.0620 | 0.0239 | -0.0050 |
| Numeric perturbation | 0.7450 | 0.7560 | 0.8046 | 0.0183 | 0.0092 | 0.0019 | 0.0050 |

Categorical perturbation had the largest mean prediction-flip rate and maximum ROC AUC degradation. Distribution shift had the largest maximum accuracy degradation. The negative maximum accuracy degradation for missing data represents a small improvement in that aggregated value, not evidence that missing data improves model quality.

### 4.7 Differential privacy utility

DP results are mean ± standard deviation across five seeds.

| Epsilon | Accuracy | Balanced accuracy | ROC AUC | Brier score | Expected cost |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.603 ± 0.064 | 0.556 ± 0.065 | 0.567 ± 0.084 | 0.393 ± 0.064 | 1.069 ± 0.195 |
| 1 | 0.611 ± 0.054 | 0.557 ± 0.060 | 0.576 ± 0.080 | 0.385 ± 0.053 | 1.081 ± 0.175 |
| 2 | 0.625 ± 0.039 | 0.565 ± 0.052 | 0.589 ± 0.073 | 0.373 ± 0.040 | 1.075 ± 0.150 |
| 4 | 0.608 ± 0.050 | 0.573 ± 0.061 | 0.591 ± 0.057 | 0.391 ± 0.050 | 1.008 ± 0.298 |

The standard reference records one fit at seed 11: accuracy 0.780, balanced accuracy 0.7095, ROC AUC 0.8040, Brier 0.1550, expected cost 0.780. This is not a five-seed mean, so the comparison is not protocol-matched.

### 4.8 Differential privacy fairness

| Epsilon | Attribute | Mean DP gap | Mean disparate-impact ratio | Mean equal-opportunity gap | Mean FPR gap |
|---:|---|---:|---:|---:|---:|
| 0.5 | Age | 0.3452 | 0.5976 | 0.3326 | 0.4737 |
| 1 | Age | 0.3223 | 0.6230 | 0.3292 | 0.4359 |
| 2 | Age | 0.3009 | 0.6564 | 0.2901 | 0.4200 |
| 4 | Age | 0.1985 | 0.6911 | 0.1906 | 0.3962 |
| 0.5 | Gender | 0.1632 | 0.7695 | 0.1060 | 0.2850 |
| 1 | Gender | 0.1564 | 0.7878 | 0.1125 | 0.2500 |
| 2 | Gender | 0.1389 | 0.8141 | 0.0883 | 0.2450 |
| 4 | Gender | 0.1052 | 0.8227 | 0.0775 | 0.1600 |

The five-seed means generally show smaller gaps and higher disparate-impact ratios at larger epsilon. This is specific to this experiment and does not show that DP inherently improves fairness. Consult the exported standard deviations.

### 4.9 k-Anonymity

| Age generalisation | Records released | Suppressed | Suppression rate | Minimum k after suppression | Normalised age information loss |
|---|---:|---:|---:|---:|---:|
| 5-year bands | 941 | 59 | 5.9% | 5 | 0.0211 |
| 10-year bands | 977 | 23 | 2.3% | 5 | 0.0421 |
| 20-year bands | 991 | 9 | 0.9% | 5 | 0.0832 |

All releases satisfy k=5 after suppression. Broader age generalisation reduces suppression but increases the project's age information-loss measure.

## 5. Discussion

The results show why predictive performance cannot stand in for responsible-AI evaluation. Mitigation can improve a selected disparity measure while affecting utility or other fairness measures. Explanation methods have partial but not complete ranking agreement. Robustness varies by perturbation family. Differential privacy introduces a measurable utility trade-off under the selected mechanism, while k-anonymity illustrates a release-level suppression/generalisation trade-off.

## 6. Limitations

- Only 1,000 historical records are available.
- Some demographic groups are small; the holdout Senior group has 21 records and two bad-credit cases.
- Holdout metrics depend on one split.
- Cross-validation fold standard deviations are descriptive, not confidence intervals.
- Bootstrap intervals condition on fixed predictions.
- Fairness metrics represent different definitions and can conflict.
- Some mitigation methods require sensitive attributes at prediction time.
- Explanations are not causal.
- Robustness tests cover selected scenarios only.
- DP guarantees depend on mechanism assumptions; the norm bound was selected after inspecting observed norms.
- The standard DP comparison reference is one fit, unlike the five-seed DP means.
- k-anonymity depends on chosen quasi-identifiers and threat assumptions.
- The public source dataset is not made private by these experiments.

## 7. Reproducibility

Baseline training:

```cmd
python -m responsible_audit.models.train_models
```

Integrated export:

```cmd
python -m responsible_audit.reporting.export
```

The export consolidates existing experiment outputs; it does not rerun every experiment. The latest export generated ten CSV tables and a source manifest, fingerprinting two dataset files and 36 Python source files. Local Git metadata was unavailable, so commit-level provenance was not recorded.

The latest recorded test run was 84 passed with 60 non-blocking deprecation warnings.

## 8. Conclusion

The framework demonstrates an integrated audit workflow and exposes trade-offs across utility, fairness, explainability, robustness, and privacy. Findings remain bounded by the benchmark, sample size, configuration, and evaluation protocols.

**This is an educational research project, not a production credit-scoring system. It must not be used for real credit decisions.**
