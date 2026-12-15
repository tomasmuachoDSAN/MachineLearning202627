# ML Group 11 – 90-Day Repeat Purchase Prediction

Machine Learning Project – NOVA IMS – 2026/2027

## Project overview
Predict whether a customer will make another purchase within 90 days of the current purchase. The final model is a Random Forest. All preprocessing and feature selection are learned inside each validation fold, and the model is always tested on purchases that come after the ones it was trained on.

Repository: [MachineLearning202627](https://github.com/tomasmuachoDSAN/MachineLearning202627).

## Repository structure
```text
MachineLearning202627/
├── README.md
├── environment.yml
├── ENUNCIADO_PROJETO/
├── notebooks/
│   ├── Sections I-III - Business Needs, Exploration, Preprocessing and Simple Model.ipynb   (earlier homework)
│   └── ML_Group11_Final.ipynb                                                              (final notebook)
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── clientes.csv
│   └── sample_submission.csv
├── report/
└── submissions/
    ├── submission_01_logreg_l1.csv   (earlier submission)
    ├── submission_final.csv          (final submission)
    └── results.json                  (final metrics)
```

> **Note:** the notebook to read is `ML_Group11_Final.ipynb`, and the file submitted to Kaggle is `submission_final.csv`. The earlier notebook and `submission_01_logreg_l1.csv` are kept only to show how the project evolved from the intermediate delivery to the final version.

## How to run
From the repository root:
```bash
conda env create -f environment.yml
conda activate machine_learning
python -m ipykernel install --user --name machine_learning --display-name "Machine Learning"
```
If the environment already exists, just activate it. Then open `notebooks/ML_Group11_Final.ipynb`, choose the Machine Learning kernel and run all cells (Restart & Run All). The four CSV files must be in `data/`. The notebook saves the final CSV and JSON to `submissions/`.

## Methodology
- **Validation in time order:** four folds that train on older purchases and test on newer ones, with a 90-day gap between them because the label looks 90 days ahead.
- **Inside each fold:** filling missing values, encoding, and removing near-constant and redundant variables are learned only from that fold's training data.
- **Models compared:** logistic regression, decision tree, Naive Bayes, KNN and Random Forest.
- **Tuning:** hyperparameters and the decision threshold are compared on the validation folds.
- **Extra analyses:** comparison of feature sets, calibration and errors by customer segment.
- **Decision rule:** a change that adds complexity is only kept if it improves F1 by more than two standard errors. This is a rule of thumb, not a formal statistical test.
- **Later evaluation period:** the last 20% of the data. It was looked at during development, so it is not a fully blind test.

## Results
| Metric | Final execution |
|---|---:|
| Selected model | Random Forest |
| Threshold | 0.450 |
| Pooled development F1 | 0.7536 |
| Later evaluation period F1 | 0.7920 |
| ROC AUC | 0.8037 |
| Precision | 0.7540 |
| Recall | 0.8340 |
| Eligible deployment rows | 6469 |
| Predictions | 986 |

Kaggle public F1: **0.79104**.

## Limitations
- The later evaluation period was looked at during development, so it is not a fully independent test.
- At the chosen threshold, the model does not find any of the returning customers among the 44 first-time buyers in the evaluation period. This small group would need more study.
- Calibration only improves log loss very slightly.
- Negative purchase values are treated as errors by the cleaning rule, although some could be legitimate returns or credit notes.
- The comparison of feature sets uses the Random Forest with the basic preprocessing, not the full final pipeline.

## Reproducibility and development history
The notebook ran from start to finish in two environments:

- Validation environment: scikit-learn 1.8.0 and pandas 2.2.3.
- Official course environment: Python 3.13.5, scikit-learn 1.9.0, pandas 3.0.3 and NumPy 2.4.6.

In the course environment all 59 code cells ran in order without errors, and the outputs are saved in the notebook. Both environments gave the same main metrics and the same 986 predictions.

The "Development history and revision log" section at the start of the notebook summarises each revision (up to Version 6), with its metrics, decisions and limitations. The grid-search results shown in Section 3.4 come from Version 4; Version 5 re-evaluates the selected candidates. The original notebook and first submission are kept in the repository. The final notebook reproduces the Version 5 and Version 6 metrics and submission predictions.
