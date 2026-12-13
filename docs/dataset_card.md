# Dataset Card — UCI Statlog German Credit

## 1. Dataset Identity

| Field | Description |
|---|---|
| Name | Statlog (German Credit Data) |
| Repository | UCI Machine Learning Repository |
| DOI | [10.24432/C5NC77](https://doi.org/10.24432/C5NC77) |
| Records | 1,000 |
| Original attributes | 20 |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Project use | Educational machine-learning auditing |

## 2. Description

The dataset is a historical tabular benchmark containing information associated with credit applicants and a binary credit-risk target. Original attributes cover demographic, financial, employment, and credit-history information.

It is used to demonstrate how predictive performance and responsible-AI audit metrics can be evaluated together. It is not assumed to represent current credit applicants.

## 3. Source and Citation

Dua, D. and Graff, C. (2019). *UCI Machine Learning Repository*. University of California, Irvine, School of Information and Computer Sciences. Statlog (German Credit Data). https://doi.org/10.24432/C5NC77

License: CC BY 4.0. Consult the UCI repository and license terms when redistributing the dataset or derived materials.

The integrated project manifest fingerprints two dataset files in the latest recorded export.

## 4. Target Definition

Original encoding:

| Value | Meaning |
|---|---|
| 1 | Good credit risk |
| 2 | Bad credit risk |

Project mapping:

| Value | Meaning |
|---|---|
| 0 | Good credit risk |
| 1 | Bad credit risk |

Preserve this mapping when interpreting confusion matrices, precision, recall, fairness metrics, and expected credit cost.

## 5. Protected and Audited Attributes

### Gender

| Group | Records |
|---|---:|
| Male | 551 |
| Female | 249 |

### Age group

| Group | Definition | Records |
|---|---|---:|
| Young | Under 25 | 110 |
| Adult | 25–54 | 632 |
| Senior | 55+ | 58 |

These are project operational group definitions, not universal demographic categories.

## 6. Project Processing

Recorded baseline output:

| Partition | Records | Processed features |
|---|---:|---:|
| Training | 800 | 61 |
| Testing | 200 | 61 |

Training target distribution: 560 class-0 records and 240 class-1 records.

The project applies preprocessing before model training. In repeated cross-validation, preprocessing is fitted independently within each training fold to reduce leakage risk. Detailed transformations and category mappings are implemented in the project's preprocessing modules; this card does not infer additional field-level mappings.

## 7. Experimental Cost Assumption

| Actual class | Predicted class | Cost |
|---|---|---:|
| Bad credit (1) | Good credit (0) | 5 |
| Good credit (0) | Bad credit (1) | 1 |

This is a project-defined evaluation assumption, not an estimate of actual bank loss, regulatory cost, or applicant harm.

## 8. Data Quality and Representation Considerations

- The dataset contains only 1,000 records.
- The recorded training target distribution is imbalanced.
- The Senior age group has 58 records in the full dataset.
- In the recorded holdout, the Senior group has 21 records and only two bad-credit cases.
- Historical data may encode past institutional practices and social conditions.
- Age and gender are sensitive demographic information and require careful handling.
- The available categories do not represent the full range of real-world identities or circumstances.

## 9. Intended and Inappropriate Uses

**Intended:** educational classification demonstrations, fairness and mitigation research, explainability comparisons, controlled robustness experiments, privacy-utility demonstrations, and reproducible audit workflows.

**Inappropriate:** real credit approval or rejection, lending eligibility, pricing, credit-limit decisions, applicant ranking, profiling, or claims about the creditworthiness of contemporary individuals.

## 10. Privacy and Data Handling

The source dataset is public. Public availability does not remove privacy, fairness, or ethical concerns associated with demographic data.

The project separately demonstrates k-anonymity through generalisation and suppression, and differential privacy through a configured training mechanism. These experiments do not make the original public dataset private. k-anonymity is bounded by the selected quasi-identifiers and threat assumptions. DP is bounded by the estimator, configuration, data-norm assumptions, and release composition. The privacy audit notes that the norm bound was selected after inspecting observed feature norms, so its independence from the private dataset has not been established.

## 11. Limitations

1. Small historical benchmark.
2. May not represent contemporary lending populations or practices.
3. Uneven and small group counts.
4. Limited demographic categories.
5. Age thresholds are project choices, not universal standards.
6. Historical labels may reflect institutional decisions and historical bias.
7. Benchmark performance does not establish real-world validity.
8. Privacy demonstrations have bounded threat models and assumptions.

## 12. Provenance and Maintenance

The project generates `results/integrated/source_manifest.json` using:

```cmd
python -m responsible_audit.reporting.export
```

This command fingerprints configured source files and consolidates existing outputs; it does not download or reprocess the dataset by itself. Regenerate the manifest when source data, code, or experiment outputs change. Local Git metadata was unavailable in the latest export, so commit-level provenance was not captured.

## 13. Attribution

This card documents use of the UCI Statlog German Credit dataset within Responsible AI Audit Lab. Dataset ownership and licensing remain with the original source and applicable rights holders. Consult UCI for authoritative metadata and license information.
