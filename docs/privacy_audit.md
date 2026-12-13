# Privacy Audit

## 1. Overview

The privacy audit evaluates two complementary approaches:

1. **k-Anonymity:** Reduces record-level disclosure risk when releasing transformed tabular data.
2. **Differential Privacy (DP):** Evaluates the effect of privacy-preserving model training on predictive utility and group fairness.

Both experiments use the UCI Statlog German Credit dataset, containing 1,000 records.

The two methods address different privacy risks. k-Anonymity operates on a separate transformed data release, while differential privacy is applied to a Logistic Regression training mechanism.

---

## 2. k-Anonymity Analysis

### 2.1 Methodology

The k-anonymity experiment evaluates whether combinations of quasi-identifiers can distinguish individual records.

The selected quasi-identifiers are:

- Age
- Employment duration
- Gender

Age is generalised into intervals of 5, 10 and 20 years. Employment-duration categories are grouped into broader categories, and gender is retained.

Equivalence classes are formed using the combination of these three quasi-identifiers.

The minimum equivalence-class size is calculated. Classes containing fewer than five records are suppressed from the release copy.

The original dataset and model-training data remain unchanged.

### 2.2 Results

| Age generalisation | Records before suppression | Records released | Records suppressed | Suppression rate | Minimum k after suppression |
|---|---:|---:|---:|---:|---:|
| 5 years | 1,000 | 941 | 59 | 5.9% | 5 |
| 10 years | 1,000 | 977 | 23 | 2.3% | 5 |
| 20 years | 1,000 | 991 | 9 | 0.9% | 5 |

All three transformed releases satisfy the selected k=5 criterion.

### 2.3 Information Loss

Normalised age information loss is estimated using the average deviation between exact age and the midpoint of the generalised age interval, normalised by the observed age range.

| Age generalisation | Normalised age information loss |
|---|---:|
| 5 years | 0.0211 |
| 10 years | 0.0421 |
| 20 years | 0.0832 |

Broader age intervals reduce the number of suppressed records but increase age information loss.

This demonstrates a trade-off between disclosure-risk reduction and the usefulness of released information.

The information-loss measure is a project-specific indicator of age precision loss, not a comprehensive measure of all information lost through anonymisation.

### 2.4 Interpretation

The experiment demonstrates that controlled generalisation and suppression can produce releases satisfying k=5 for the selected quasi-identifiers.

However, k-anonymity does not guarantee protection against every form of disclosure. It does not independently prevent sensitive-attribute inference, and its protection depends on the selected quasi-identifiers and assumed external information available to an attacker.

The results should therefore be interpreted as a bounded anonymisation demonstration rather than a guarantee of complete privacy.

---

## 3. Differential Privacy Experiment

### 3.1 Methodology

Differentially private Logistic Regression was implemented using IBM Diffprivlib.

The experiment compares a standard Logistic Regression model against differentially private models trained using the following privacy budgets:

- Epsilon = 0.5
- Epsilon = 1
- Epsilon = 2
- Epsilon = 4

Five random seeds were evaluated for each epsilon setting, resulting in 20 DP model fits.

The experiment uses:

| Configuration | Value |
|---|---|
| Model | Logistic Regression |
| Library | IBM Diffprivlib |
| Diffprivlib version | 0.6.6 |
| Scikit-learn version | 1.6.1 |
| SciPy version | 1.17.0 |
| Data norm | 10.0 |
| Regularisation parameter C | 1.0 |
| Maximum iterations | 2,000 |
| Random seeds | 11, 22, 33, 44, 55 |
| Epsilon values | 0.5, 1, 2, 4 |
| Delta recorded in experiment metadata | 0 |

The same bounded feature representation is used for the standard and DP comparisons. The maximum observed training and test feature norms were below 10, so no records required clipping in this experiment.

The Diffprivlib Logistic Regression estimator uses a differentially private optimisation mechanism based on the Vector mechanism. Its privacy guarantee is conditional on the estimator's documented assumptions and configuration, including the specified data-norm bound. The guarantee does not automatically extend to preprocessing, other data handling or all project outputs.

**Data-norm assumption:** The experiment uses a fixed L2 data-norm bound of 10.0. The observed feature norms were inspected when establishing this value. Consequently, independence of the bound from the private dataset has not been established. This is an important limitation when interpreting the formal privacy guarantee.

### 3.2 Predictive Utility Results

Results are reported as the mean across five random seeds.

| Model | Accuracy | Balanced accuracy | ROC-AUC | Brier score | Expected credit cost |
|---|---:|---:|---:|---:|---:|
| Standard Logistic Regression | 0.780 | 0.710 | 0.804 | 0.155 | 0.780 |
| DP, epsilon = 0.5 | 0.603 | 0.556 | 0.567 | 0.393 | 1.069 |
| DP, epsilon = 1 | 0.611 | 0.557 | 0.576 | 0.385 | 1.081 |
| DP, epsilon = 2 | 0.625 | 0.565 | 0.589 | 0.373 | 1.075 |
| DP, epsilon = 4 | 0.608 | 0.573 | 0.591 | 0.391 | 1.008 |

**Comparison qualification:** The integrated standard Logistic Regression reference contains one recorded fit (seed 11), whereas the DP rows contain means across five seeds. The comparison is therefore indicative rather than a matched five-seed comparison.

The standard Logistic Regression model outperforms all evaluated DP configurations on the reported predictive utility metrics.

The DP experiments show lower predictive accuracy and ROC-AUC, higher Brier scores and higher expected credit costs.

There is no consistent monotonic improvement across every utility metric as epsilon increases.

Among the evaluated DP settings, epsilon 4 achieves the highest mean ROC-AUC and lowest mean expected credit cost, while epsilon 2 achieves the highest mean accuracy.

### 3.3 Fairness Results

Fairness was evaluated for gender and age groups.

The reported metrics include demographic parity gap, disparate impact ratio, equal opportunity gap for good-credit applicants and false-positive-rate gap for bad-credit applicants.

| Epsilon | Attribute | Demographic parity gap | Disparate impact ratio | Equal opportunity gap |
|---:|---|---:|---:|---:|
| 0.5 | Age | 0.345 | 0.598 | 0.333 |
| 1 | Age | 0.322 | 0.623 | 0.329 |
| 2 | Age | 0.301 | 0.656 | 0.290 |
| 4 | Age | 0.199 | 0.691 | 0.191 |
| 0.5 | Gender | 0.163 | 0.770 | 0.106 |
| 1 | Gender | 0.156 | 0.788 | 0.113 |
| 2 | Gender | 0.139 | 0.814 | 0.088 |
| 4 | Gender | 0.105 | 0.823 | 0.077 |

The mean fairness metrics generally improve as epsilon increases in these experiments.

Age-related disparities remain larger than gender-related disparities. The results also show that fairness improvements do not eliminate group disparities.

The false-positive-rate gaps remain an important concern, particularly for age groups.

These are averages across five random seeds. The corresponding standard deviations are available in `dp_fairness_summary.csv`. The variability should be considered when interpreting differences between epsilon settings.

### 3.4 Privacy Budget Composition

Each fitted model is a separate privacy release.

Releasing all five seeds for one epsilon setting requires basic sequential composition accounting, giving an upper bound of 5 x epsilon for that collection, assuming each fit provides the stated guarantee.

Releasing all 20 fitted models across all four epsilon settings gives a basic composed upper bound of:

**epsilon_total = 5 x (0.5 + 1 + 2 + 4) = 37.5**

This assumes that every fit has the stated guarantee with respect to the same underlying dataset and that all fitted models are released.

These are basic composition bounds, not optimised privacy-accounting results. The epsilon value of an individual model must not be presented as the privacy guarantee for the entire collection of released models.

### 3.5 Interpretation

The experiment demonstrates a substantial privacy-utility trade-off for the evaluated DP Logistic Regression implementation.

The non-private reference model achieves stronger predictive performance. Among the evaluated DP settings, epsilon 4 has the highest mean ROC-AUC and the lowest mean expected credit cost, while epsilon 2 has the highest mean accuracy.

Increasing epsilon corresponds to a weaker privacy guarantee, not stronger privacy.

The observed fairness improvements should not be interpreted as proof that differential privacy inherently improves fairness. They are empirical results from this particular dataset, model, configuration and random-seed experiment.

---

## 4. Limitations and Threat Model

### 4.1 k-Anonymity Limitations

- The analysis considers only the selected quasi-identifiers.
- k-Anonymity does not prevent all sensitive-attribute inference.
- Suppression and generalisation reduce the precision and usefulness of released data.
- The experiment does not establish protection against every possible external linkage attack.
- The information-loss measure focuses on age precision and does not capture every dimension of information loss.

### 4.2 Differential Privacy Limitations

- The DP experiment uses one train/test split and five random seeds, rather than repeated cross-validation.
- Results may vary because of the randomised training mechanism.
- The privacy guarantee depends on the estimator, mechanism, configuration and assumptions.
- The fixed data-norm bound was selected after inspecting observed feature norms. Its independence from the private dataset has not been established.
- The UCI German Credit dataset is already public. This experiment demonstrates a privacy-preserving training mechanism; it does not make the original public dataset private.
- Releasing multiple models requires accounting for the composition of their privacy budgets.
- The privacy guarantee does not automatically cover preprocessing, data releases or other project outputs.

### 4.3 Overall Limitations

The dataset contains only 1,000 records. Small subgroup sizes can make fairness metrics unstable. The findings are therefore specific to this experimental setting and should not be generalised to real-world credit decisions.

The privacy experiments are educational demonstrations and should not be interpreted as a complete privacy certification or end-to-end privacy assessment.

---

## 5. Conclusion

The privacy audit evaluates two distinct approaches to reducing privacy risks in tabular machine-learning systems.

The k-anonymity experiment successfully produced three transformed data releases satisfying k=5, with different suppression and information-loss trade-offs.

The differential privacy experiment demonstrated that the evaluated DP Logistic Regression models experienced substantial predictive utility degradation compared with the standard reference model. Average fairness metrics generally improved at higher epsilon values, although disparities remained.

Together, these experiments illustrate that privacy protection, predictive performance and group fairness must be evaluated together rather than treated as interchangeable objectives.

**Project scope:** This is an educational research audit using a public benchmark dataset. It is not a production credit-scoring system and does not establish that any model is fair, unbiased or suitable for real credit decisions.