
# ML Group 11 – 90-Day Repeat Purchase Prediction

Machine Learning Project – NOVA IMS – 2026/2027

## Project Overview

The objective of this project is to predict whether a customer will make a repeat purchase within 90 days, using historical customer and transaction data.

The final notebook extends the initial implementation through additional preprocessing, classification benchmarking, feature selection, hyperparameter optimization, temporal validation and open-ended experiments.

## Repository Structure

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
│   ├── sample_submission.csv
│   └── processed/
├── report/
└── submissions/
    ├── submission_01_logreg_l1.csv
    ├── submission_final.csv
    └── results.json
```

The original notebook and the initial Kaggle submission are preserved as historical records of the project.

The final notebook uses relative paths and supports execution from either the repository root or the notebooks directory. The notebooks and data folders must remain side by side.

## Environment

The project uses the official course environment, defined in `environment.yml`.

Main dependencies:

- Python 3.13.5
- Scikit-Learn 1.9.0
- Pandas 3.0.3
- NumPy 2.4.6
- Matplotlib
- Seaborn
- SciPy
- Jupyter Notebook

To create and activate the environment, run the following commands from the repository root:

```bash
conda env create -f environment.yml
conda activate machine_learning
```

Register the Jupyter kernel if necessary:

```bash
python -m ipykernel install --user --name machine_learning --display-name "Machine Learning"
```

## How to Run

1. Clone or download the repository.
2. Create and activate the course environment.
3. Ensure that the four required CSV files are available in the data directory.
4. Open `notebooks/ML_Group11_Final.ipynb` in Jupyter Notebook or Visual Studio Code.
5. Select the Machine Learning kernel.
6. Restart the kernel and run all cells from top to bottom.
7. Save the executed notebook.

No manual changes to absolute file paths are required.

## Methodological Improvements

The final notebook includes:

- A 90-day temporal gap to prevent target-related data leakage.
- Fold-specific preprocessing and feature selection.
- Benchmarking of eight classification algorithms.
- Hyperparameter and classification threshold optimization.
- Temporally appropriate probability calibration.
- Feature ablation experiments.
- Performance analysis for first-time and returning customers.
- Compatibility corrections for the official course environment.
- Reproducible deployment and relative file paths.

The development history, intermediate results, methodological decisions and their respective justifications are documented within the final notebook.

## Final Model and Results

The selected model is Random Forest with quantile capping and an optimized classification threshold.

| Metric | Value |
|---|---:|
| Classification threshold | 0.450 |
| Development F1-score | 0.7503 |
| Retrospective holdout F1-score | 0.7779 |
| ROC AUC | 0.8011 |
| Precision | 0.7410 |
| Recall | 0.8186 |
| Eligible deployment training observations | 6,469 |

An earlier Soft Voting implementation achieved a retrospective holdout F1-score of 0.7910. However, the final model was selected according to development performance following methodological and compatibility corrections, rather than by optimizing against the holdout results.

The retrospective evaluation is not considered a fully blind assessment.

## Files Created When the Final Notebook Runs

### data/processed/

Intermediate preprocessed datasets, including:

- `train_initial_preprocessed.csv`
- `test_initial_preprocessed.csv`

### submissions/

- `submission_final.csv`: Final Random Forest predictions for the Kaggle competition.
- `results.json`: Model configuration and evaluation metrics.

The original `submission_01_logreg_l1.csv` is retained for historical comparison.

## Reproducibility

The final notebook was successfully executed multiple times using the official course environment, producing identical primary evaluation metrics and all 986 classification predictions.

Independent reproduction by other group members and confirmation of the final Kaggle score remain pending.

## Development History

The original implementation, subsequent methodological improvements, historical performance metrics, experimental findings and final model selection rationale are documented within `ML_Group11_Final.ipynb`.

The notebook should be considered the primary reference for the complete methodology, experimental results and project conclusions.
