# Survey-Based Machine Learning for Self-Reported Diagnosed Diabetes Status

This repository contains the scripts, generated outputs, figures, and documentation for the MSc Data Science & Society thesis:

**Survey-Based Machine Learning for Self-Reported Diagnosed Diabetes Status: Model Comparison, Feature Importance, and Subgroup Error Analysis in BRFSS 2023**

Author: Luke Rodermond  
Tilburg University, MSc Data Science & Society  
Resit / final thesis version, June 2026

## Project overview

This thesis examines how well machine learning models can classify **self-reported diagnosed diabetes status** using non-laboratory survey variables from the 2023 Behavioral Risk Factor Surveillance System (BRFSS).

The target variable reflects whether respondents reported having been told by a health professional that they had diabetes. It should not be interpreted as clinically verified diabetes or as a standalone diagnostic outcome.

## Analytical sample

The final complete-case analytical sample contains:

- 269,215 respondents
- 41,668 positive cases
- 227,547 negative cases
- 15.48% positive-class prevalence

## Models

The thesis compares:

- Logistic Regression
- Random Forest
- XGBoost

Class imbalance was handled using algorithm-level weighting. Thresholds were selected using out-of-fold training predictions.

## Final model performance

The selected final model was XGBoost. Held-out test performance:

- ROC-AUC: 0.803
- PR-AUC: 0.414
- F1-score: 0.459

XGBoost achieved the strongest overall performance, but differences compared with logistic regression and random forest were modest.

## Repository structure

```text
data/
    modeled_dataset_resit.csv

scripts/
    create_modeling_dataset_resit_v2.py
    modeling_diabetes_resit_fixed.py
    nested_cv_model_comparison_resit.py
    run_uncertainty_analysis_resit.py
    make_thesis_figures_resit.py

outputs/
    data/
    figures/
    figures_thesis/
    models/
    nested_cv/
    subgroups/
    uncertainty/

docs/
    Resit_DSS_thesis_Luke_Rodermond.pdf

requirements.txt
environment_info.txt
```

## Thesis figures

The main thesis figures are stored in `outputs/figures_thesis/`. Where available, figures are provided in PNG, PDF, and SVG format.

Main figures:

- `Figure_1_analytical_workflow.png`
- `figure_2_pr_curves_thesis.png`
- `figure_2_pr_curves_thesis.pdf`
- `figure_2_pr_curves_thesis.svg`
- `figure_3_feature_importance_thesis.png`
- `figure_3_feature_importance_thesis.pdf`
- `figure_3_feature_importance_thesis.svg`
- `figure_4_subgroup_error_rates_thesis.png`
- `figure_4_subgroup_error_rates_thesis.pdf`
- `figure_4_subgroup_error_rates_thesis.svg`
- `figure_5_combined_subgroup_error_rates_thesis.png`
- `figure_5_combined_subgroup_error_rates_thesis.pdf`
- `figure_5_combined_subgroup_error_rates_thesis.svg`

Additional diagnostic figure:

- `appendix_calibration_curves_thesis.png`
- `appendix_calibration_curves_thesis.pdf`
- `appendix_calibration_curves_thesis.svg`

## Output folders

The generated outputs are organized as follows:

- `outputs/data/` contains preprocessing and sample-construction audit outputs.
- `outputs/models/` contains model-performance outputs and model-comparison results.
- `outputs/nested_cv/` contains nested cross-validation robustness outputs.
- `outputs/subgroups/` contains subgroup-performance and fairness-gap outputs.
- `outputs/uncertainty/` contains uncertainty-analysis outputs.
- `outputs/figures/` and `outputs/figures_thesis/` contain generated figures.

## Data note

The raw BRFSS 2023 XPT file is not included in this repository due to file size. The raw public-use BRFSS data can be obtained from the CDC BRFSS 2023 data release.

The included `modeled_dataset_resit.csv` is the processed modeling dataset used for the final analysis.

## Reproducibility

The analysis was conducted in Python. The main environment used for the final analysis was:

- Python 3.13.7
- Windows 11
- pandas 2.3.3
- NumPy 2.3.4
- scikit-learn 1.7.2
- XGBoost 3.1.2
- SciPy 1.16.3
- matplotlib 3.10.8
- openpyxl 3.1.5

The package versions are listed in `requirements.txt`. The environment used for the final analysis is summarized in `environment_info.txt`.

A typical reproduction order is:

1. `create_modeling_dataset_resit_v2.py`
2. `modeling_diabetes_resit_fixed.py`
3. `nested_cv_model_comparison_resit.py`
4. `run_uncertainty_analysis_resit.py`
5. `make_thesis_figures_resit.py`

Depending on local file paths, users may need to adjust input and output paths before running the scripts.

## Important interpretation note

The models in this repository classify self-reported diagnosed diabetes status in BRFSS survey data. They should not be used for clinical diagnosis, automated clinical decision-making, eligibility decisions, insurance decisions, or replacing medical screening.