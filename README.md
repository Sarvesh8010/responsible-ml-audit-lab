# Responsible AI Audit Lab

A reproducible framework for auditing machine-learning models across **fairness, explainability, robustness, and privacy**.

Responsible AI Audit Lab investigates how conventional machine-learning models behave under different evaluation conditions and whether their predictive performance, group-level outcomes, explanations, robustness, and privacy characteristics reveal potential risks.

The project uses the **UCI Statlog German Credit** dataset as a controlled educational case study. It is designed as a research and auditing framework, not as a production credit-scoring system.

---

## 1. Project Objectives

Machine-learning models can achieve reasonable predictive performance while exhibiting differences in their treatment of demographic groups, sensitivity to input changes, or privacy-related trade-offs.

This project develops an integrated audit workflow to examine these dimensions.

### Research Questions

1. **Predictive performance:** How do different machine-learning models compare in predictive performance and expected credit cost?
2. **Fairness:** Do model predictions and error rates differ across gender and age groups?
3. **Mitigation:** Can fairness interventions reduce measured disparities, and what trade-offs do they introduce?
4. **Explainability:** Which features influence model predictions, and how stable are these explanations across runs and demographic subgroups?
5. **Robustness:** How do predictions and performance change under controlled input perturbations, missing data, and distribution shifts?
6. **Privacy:** How does differential privacy affect predictive utility and group-level fairness, and what privacy-utility trade-offs arise?

---

## 2. System Architecture

The framework follows a modular audit pipeline.

```text
                  UCI German Credit Dataset
                             |
                             v
                    Data Acquisition
                             |
                             v
                     Data Processing
                  Validation and Mapping
                             |
                             v
                    Preprocessing Layer
                  Encoding and Scaling
                             |
                             v
                      Model Training
                 /          |          \
                v           v           v
           Logistic     Decision      Random
          Regression     Tree         Forest
                 \          |          /
                             |
                             v
                       Audit Pipeline
                             |
       +---------------------+---------------------+
       |                     |                     |
       v                     v                     v
    Fairness            Explainability          Robustness
    Auditing              Analysis               Testing
       |                     |                     |
       v                     v                     v
   Mitigation          Feature Analysis       Perturbation
   Evaluation          and Stability          Evaluation

                             |
                             v
                       Privacy Auditing
                   Differential Privacy
                       k-Anonymity

                             |
                             v
                    Integrated Reporting
                             |
                  +----------+----------+
                  |                     |
                  v                     v
             CSV Exports          Streamlit Dashboard
                  |
                  v
             Provenance Manifest
```

### Main Components

| Component | Responsibility |
|---|---|
| Data acquisition | Retrieves and prepares the German Credit dataset. |
| Preprocessing | Handles feature transformation, encoding, and scaling. |
| Models | Trains and evaluates baseline classifiers. |
| Fairness | Measures demographic disparities and evaluates mitigation methods. |
| Explainability | Performs global, local, subgroup, and stability analysis. |
| Robustness | Evaluates sensitivity to input perturbations and distribution changes. |
| Privacy | Evaluates differential privacy and k-anonymity. |
| Reporting | Consolidates experimental results and generates provenance information. |
| Dashboard | Presents generated audit results through an interactive interface. |

---

## 3. Dataset

### UCI Statlog German Credit

**Source:** UCI Machine Learning Repository  
**Dataset:** Statlog (German Credit Data)  
**DOI:** [10.24432/C5NC77](https://doi.org/10.24432/C5NC77)  
**Dataset size:** 1,000 records  
**Attributes:** 20  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains information about individuals applying for credit, including demographic, financial, employment, and credit-history attributes.

### Target Variable

The original dataset uses:

| Original value | Meaning |
|---|---|
| 1 | Good credit risk |
| 2 | Bad credit risk |

The project applies the following internal mapping:

| Project value | Meaning |
|---|---|
| 0 | Good credit risk |
| 1 | Bad credit risk |

This distinction is important when interpreting classification metrics and fairness results.

### Protected Attributes

The project evaluates two demographic attributes:

- **Gender:** Male and Female.
- **Age:** Young (under 25), Adult (25–54), and Senior (55+).

These groups are derived from the dataset's demographic information and the project's group-mapping rules.

### Credit Cost Assumptions

The project uses an asymmetric cost structure:

| Actual outcome | Predicted outcome | Cost |
|---|---|---:|
| Bad credit | Good credit | 5 |
| Good credit | Bad credit | 1 |

This reflects the higher assumed cost of incorrectly classifying a bad credit risk as good.

These are experimental assumptions, not validated real-world financial loss estimates.

---

## 4. Machine-Learning Models

Three CPU-friendly baseline classifiers are evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The models use a shared preprocessing and holdout evaluation workflow.

### Baseline Holdout Results

The following results were obtained from the project's verified 80/20 train-test split.

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 0.750 | 0.580 | 0.735 |
| Balanced Accuracy | 0.7643 | 0.6190 | 0.7155 |
| Precision | 0.5581 | 0.3909 | 0.5479 |
| Recall | 0.8000 | 0.7167 | 0.6667 |
| F1 Score | 0.6575 | 0.5059 | 0.6015 |
| ROC AUC | 0.8058 | 0.6338 | 0.7955 |
| Brier Score | 0.1824 | 0.2703 | 0.1818 |
| Expected Credit Cost | 0.490 | 0.760 | 0.665 |

Logistic Regression achieved the highest holdout accuracy, balanced accuracy, ROC AUC, and recall among these three models in this evaluation.

These results describe one fixed holdout evaluation. They do not establish that the same model will perform best across other datasets or populations.

---

## 5. Experimental Methodology

### 5.1 Predictive Evaluation

The baseline workflow uses:

- 80% training data
- 20% testing data
- Stratified splitting
- Shared preprocessing
- Consistent evaluation metrics

The evaluation includes:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1 score
- ROC AUC
- Brier score
- Expected credit cost

### 5.2 Fairness Auditing

Fairness is evaluated across gender and age groups.

The framework examines:

- Demographic Parity Difference (DPD)
- Disparate Impact (DI)
- Equal Opportunity Difference (EOD)
- Equalized Odds Difference
- Group selection rates
- Group-level true-positive and false-positive rates
- Group sample counts

Fairness results are interpreted alongside predictive performance and group sample sizes.

### 5.3 Repeated Cross-Validation

The cross-validation evaluation compares six experimental configurations:

1. Standard Logistic Regression
2. Class-Balanced Logistic Regression
3. Gender Reweighing
4. Age Reweighing
5. Decision Tree
6. Random Forest

The protocol uses **Repeated Stratified 5-Fold Cross-Validation with 3 repeats**, resulting in 15 evaluations per configuration and 90 evaluations overall.

Preprocessing is fitted independently within each training fold to avoid information leakage.

The reported fold means and standard deviations are descriptive summaries. They should not be interpreted as confidence intervals based on independent observations.

### 5.4 Fairness Mitigation

The project evaluates mitigation approaches including:

- Reweighing
- Exponentiated Gradient
- Threshold Optimization

The interventions are compared against baseline performance and fairness metrics.

Some methods require sensitive attributes during training or prediction. Their operational implications are therefore considered when interpreting the results.

### 5.5 Explainability

The explainability pipeline examines:

- Global feature importance
- Local prediction explanations
- SHAP-based explanations
- Permutation feature importance
- Subgroup-level explanations
- Explanation stability across repeated runs

The objective is to investigate which features influence predictions and whether explanations vary across demographic groups or evaluation runs.

### 5.6 Robustness

The robustness pipeline evaluates model sensitivity through controlled input changes, including:

- Numeric feature perturbations
- Categorical feature perturbations
- Missing-data stress tests
- Distribution-shift experiments

The evaluation includes multiple severity levels and subgroup-level performance comparisons.

Perturbation experiments are controlled stress tests. They do not constitute formal adversarial robustness certification.

### 5.7 Privacy

Two privacy-related approaches are investigated.

**Differential Privacy**

Differentially private Logistic Regression is evaluated using diffprivlib across:

- Epsilon = 0.5
- Epsilon = 1
- Epsilon = 2
- Epsilon = 4

Multiple random seeds are used to examine variability in utility and fairness metrics.

The privacy analysis compares predictive utility and group-level fairness against a standard Logistic Regression reference.

The stated privacy guarantee applies to the differential privacy training mechanism under its configured assumptions. It does not automatically cover the entire data-processing pipeline or every exported result. Repeated model releases require privacy-composition accounting.

**k-Anonymity**

The project evaluates age generalization and suppression strategies using age, employment duration, and gender as quasi-identifiers.

The analysis considers:

- k-anonymity
- Minimum equivalence-class size
- Suppression rate
- Information loss

k-Anonymity is treated as a separate data-release privacy analysis and not as a substitute for differential privacy.

---

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13+ | Core implementation |
| NumPy | Numerical computation |
| Pandas | Data processing and reporting |
| SciPy | Scientific computation |
| Scikit-learn | Machine learning and evaluation |
| Fairlearn | Fairness assessment and mitigation |
| SHAP | Model explainability |
| diffprivlib | Differential privacy |
| Matplotlib | Static visualizations |
| Seaborn | Statistical visualization |
| Plotly | Interactive visualizations |
| Streamlit | Audit dashboard |
| PyYAML | Configuration support |
| pytest | Automated testing |
| ucimlrepo | UCI dataset retrieval |

---

## 7. Project Structure

```text
responsible-ml-audit-lab/
│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── docs/
│   ├── privacy_audit.md
│   ├── research_report.md
│   ├── model_card.md
│   └── dataset_card.md
│
├── results/
│   ├── models/
│   ├── fairness/
│   ├── explainability/
│   ├── robustness/
│   ├── privacy/
│   └── integrated/
│
├── src/
│   └── responsible_audit/
│       ├── data/
│       ├── preprocessing/
│       ├── models/
│       ├── evaluation/
│       ├── fairness/
│       ├── explainability/
│       ├── robustness/
│       ├── privacy/
│       └── reporting/
│
├── dashboard/
│   └── app.py
│
├── tests/
│
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

The results directory contains generated experiment outputs, model checkpoints, and integrated reporting artifacts.

---

## 8. Installation and Setup

### Prerequisites

- Windows, Linux, or macOS
- Python 3.13 or later
- pip
- Internet connectivity for initial dataset retrieval, if the dataset is not already available locally

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd responsible-ml-audit-lab
```

### Step 2: Create a Virtual Environment

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The development installation includes the dependencies required for running the automated tests.

---

## 9. Running the Project

Run commands from the repository root with the virtual environment activated.

### Train Baseline Models

```bash
python -m responsible_audit.models.train_models
```

This command:

1. Prepares the dataset.
2. Applies preprocessing.
3. Creates the training and testing partitions.
4. Trains Logistic Regression, Decision Tree, and Random Forest.
5. Evaluates the models.
6. Saves the trained model artifacts and baseline results.

### Run Repeated Fairness Cross-Validation

```bash
python -m responsible_audit.fairness.cross_validation
```

This executes the six-configuration, 90-evaluation cross-validation experiment.

### Run k-Anonymity Analysis

```bash
python -m responsible_audit.privacy.k_anonymity
```

### Generate Integrated Reporting Exports

```bash
python -m responsible_audit.reporting.export
```

This consolidates the available experiment outputs into `results/integrated/` and generates the source provenance manifest.

It does not retrain the models or rerun every audit experiment. The relevant source experiment outputs must already exist.

### Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard provides six sections:

- Overview
- Fairness
- Mitigation
- Explainability
- Robustness
- Privacy

It reads generated experiment outputs. Launching the dashboard does not retrain models or execute the audit experiments.

### Run Automated Tests

```bash
pytest tests -q
```

The current validated test suite contains **84 passing tests**.

---

## 10. Integrated Reporting and Provenance

The reporting module generates consolidated tables and a provenance manifest.

Generated artifacts include:

- `baseline_summary.csv`
- `fairness_cross_validation.csv`
- `fairness_mitigation.csv`
- `fairness_bootstrap_confidence_intervals.csv`
- `explainability_summary.csv`
- `robustness_summary.csv`
- `k_anonymity_summary.csv`
- `dp_utility_summary.csv`
- `dp_standard_baseline_reference.csv`
- `dp_fairness_summary.csv`
- `source_manifest.json`

The provenance manifest records information about:

- Source experiment files
- Dataset file fingerprints
- Python source file fingerprints
- Environment information
- Experiment protocol
- Git availability

The latest verified export generated 10 consolidated CSV tables and one JSON manifest, verifying nine source files, fingerprinting two dataset files and 36 Python source files.

Local Git metadata was unavailable during that export. Consequently, the manifest does not provide commit-level provenance for that run.

---

## 11. Testing and Validation

The project includes automated tests covering:

- Data preprocessing
- Train/test split behavior
- Cost-sensitive evaluation
- Fairness metrics
- Reweighing
- Mitigation leakage safeguards
- Bootstrap evaluation
- Robustness perturbations
- Robustness result comparisons
- Result schemas
- Provenance validation
- k-anonymity

The latest recorded full test execution completed with:

**84 passed, 60 warnings.**

The warnings were associated with scikit-learn/SciPy Logistic Regression deprecations and did not cause test failures.

Model reproducibility was also checked independently by loading the saved model checkpoints and comparing recomputed evaluation metrics. All three baseline models passed 24 metric comparisons with zero absolute difference.

---

## 12. Limitations and Responsible Use

This project has important limitations.

1. **Dataset size:** The German Credit dataset contains only 1,000 records. Results may be sensitive to the selected train/test split and demographic group sizes.
2. **Historical context:** The dataset reflects historical credit-related data and should not be assumed to represent contemporary applicants or lending environments.
3. **Group representation:** Some demographic subgroups have relatively small sample sizes, limiting the reliability of subgroup-level conclusions.
4. **Fairness definitions:** Different fairness metrics capture different properties. Improving one metric does not necessarily improve all others.
5. **Mitigation trade-offs:** Fairness interventions can affect utility, prediction behavior, and deployment requirements.
6. **Explainability limitations:** Feature importance and SHAP explanations describe model behavior; they do not establish causality.
7. **Robustness scope:** The perturbation tests cover selected controlled scenarios and do not certify robustness against all possible distribution shifts or adversarial attacks.
8. **Privacy scope:** Differential privacy guarantees depend on the mechanism, parameters, and assumptions. They do not automatically protect every stage of the project.
9. **Generalization:** Findings from this dataset should not be generalized to all credit-scoring systems or demographic populations.

### Intended Use

This framework is intended for:

- Academic research
- Responsible AI education
- Experimental model auditing
- Fairness and explainability studies
- Privacy-utility analysis
- Reproducible machine-learning experimentation

**It is not intended for real-world credit approval, lending, or other consequential decision-making.**

No model evaluated in this project should be considered unbiased, universally fair, production-ready, or suitable for real credit decisions based on these experiments.

---

## 13. References and Attribution

### Dataset

Dua, D. and Graff, C. (2019). *UCI Machine Learning Repository*. University of California, Irvine, School of Information and Computer Sciences.

Statlog (German Credit Data).  
https://doi.org/10.24432/C5NC77

License: Creative Commons Attribution 4.0 International (CC BY 4.0).

### Frameworks and Libraries

- Scikit-learn: https://scikit-learn.org/
- Fairlearn: https://fairlearn.org/
- SHAP: https://shap.readthedocs.io/
- diffprivlib: https://diffprivlib.readthedocs.io/
- Streamlit: https://streamlit.io/

### Project Attribution

The project was independently implemented as a modular responsible-machine-learning auditing framework.

The repository `BeTechBo/German-Credit-Risk-Analysis` was considered as a reference for project inspiration. This project does not claim ownership of that repository or imply permission to reuse its code. The implementation and experimental workflow presented here are independently developed.

---

## 14. Project Status

The current implementation includes:

- Three baseline machine-learning models
- Repeated fairness cross-validation
- Multiple fairness mitigation experiments
- Bootstrap-based fairness uncertainty analysis
- Global, local, subgroup, and stability explainability
- Multiple robustness perturbation families
- Differential privacy experiments
- k-anonymity analysis
- Integrated reporting and provenance exports
- Six-section Streamlit dashboard
- Automated test suite

Research documentation and final validation artifacts are maintained separately under `docs/` and `results/`.

