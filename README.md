# ML Group 11 – 90-Day Repeat Purchase Prediction

Machine Learning Project – NOVA IMS – 2026/2027

## Project overview
Predict whether a customer will make another purchase within 90 days of the current purchase. The final pipeline incorporates fold-local near-constant feature filtering and chronological model assessment.

Repository: [MachineLearning202627](https://github.com/tomasmuachoDSAN/MachineLearning202627).

## Repository structure
```text
MachineLearning202627/
├── README.md
├── environment.yml
├── ENUNCIADO_PROJETO/
├── notebooks/
│   ├── Sections I-III - Business Needs, Exploration, Preprocessing and Simple Model.ipynb
│   └── ML_Group11_Final.ipynb
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── clientes.csv
│   └── sample_submission.csv
├── report/
└── submissions/
    ├── submission_01_logreg_l1.csv
    ├── submission_final.csv
    └── results.json
```

## Environment and execution
From the repository root:
```bash
conda env create -f environment.yml
conda activate machine_learning
python -m ipykernel install --user --name machine_learning --display-name "Machine Learning"
```
If the environment already exists, activate it instead. Open `notebooks/ML_Group11_Final.ipynb`, select the Machine Learning kernel, restart and run all cells. Keep the four input CSVs in `data/`. The notebook supports relative paths and writes the final CSV and JSON to `submissions/`.

## Methodology
Four expanding chronological development folds with a 90-day label gap; fold-local near-constant and redundancy filtering, imputation and encoding; comparison of logistic regression, decision tree, Gaussian Naive Bayes, KNN and Random Forest; hyperparameter and threshold comparison; feature ablation, calibration and segment analysis. The two-SE rule is a heuristic, not a formal significance test. The later evaluation period is retrospective, not fully blind.

## Results
| Metric | Final execution |
|---|---:|
| Selected model | Random Forest |
| Threshold | 0.450 |
| Pooled development F1 | 0.7536 |
| Retrospective F1 | 0.7920 |
| ROC AUC | 0.8037 |
| Precision | 0.7540 |
| Recall | 0.8340 |
| Eligible deployment rows | 6469 |
| Predictions | 986 |

V4 reported a Kaggle public F1 of 0.79104. The final CSV produces identical predictions to the supplied V4 CSV; no separate leaderboard score has been verified for the final submission.

## Limitations
The retrospective holdout has been examined during earlier development iterations and is not an independent blind test. At the selected threshold, the model identifies no positive cases among the 44 first-time customers in the holdout; this small subgroup warrants further investigation. The calibration experiment shows only a marginal improvement in log loss. Negative monetary values are treated as suspect by the existing cleaning rule, although legitimate returns or credit notes cannot be ruled out. The ablation uses the RF classifier with baseline preprocessing, not the complete deployment pipeline.

## Reproducibility and development history
The pipeline was successfully executed end-to-end in both tested environments:

- Validation environment: scikit-learn 1.8.0 and pandas 2.2.3.
- Official course environment: Python 3.13.5, scikit-learn 1.9.0, pandas 3.0.3 and NumPy 2.4.6.

In the official course environment, all 59 code cells ran sequentially without recorded execution errors, and the outputs were saved in the notebook. Both executions produced matching primary metrics and all 986 classification predictions, confirming reproducibility across the two tested environments.

Historical grid-search results are explicitly labelled V4; V5 re-evaluates the retained candidates. The notebook contains a development history from the initial implementation through V6, including historical metrics, decisions and limitations. The original notebook and initial submission are preserved in the project history. The final notebook preserves the validated executable pipeline and reproduces the V5 and V6 evaluation metrics and submission predictions.
