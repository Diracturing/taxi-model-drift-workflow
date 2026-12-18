# Taxi Duration: Model Comparison and Drift

Predicts NYC yellow taxi trip duration before and during COVID-19 to check
for model drift.

## Review Notebooks

- [01_data.ipynb](notebooks/01_data.ipynb): populations, target and input preparation.
- [03_models.ipynb](notebooks/03_models.ipynb): tracked leaderboard, family comparison,
  training/validation errors, test metrics and registered-model verification.
- [05_univariate_drift.ipynb](notebooks/05_univariate_drift.ipynb): input and prediction
  distributions, JS divergence, Wasserstein distance, missing/unseen values.
- [06_multivariate_drift.ipynb](notebooks/06_multivariate_drift.ipynb): training-fitted PCA
  and reconstruction loss.
- [07_domain_classifier.ipynb](notebooks/07_domain_classifier.ipynb): training versus each
  comparison month, with training and holdout AUC and log loss.
- [08_performance_drift.ipynb](notebooks/08_performance_drift.ipynb): champion errors against
  actual durations, all trips and 1-180 minutes.
- [09_retraining_experiment.ipynb](notebooks/09_retraining_experiment.ipynb): recent-data
  leaderboard, selected configuration and May 2020 champion-versus-challenger comparison.

## Tools Used

- [uv](https://docs.astral.sh/uv/): Python environment and dependency management
- [MLflow](https://mlflow.org/): experiment tracking, model registry and aliases
- [scikit-learn](https://scikit-learn.org/): preprocessing pipeline, models, PCA and domain classifier
- [pandas](https://pandas.pydata.org/) and [pyarrow](https://arrow.apache.org/docs/python/): data handling and Parquet files
- [SciPy](https://scipy.org/): Jensen-Shannon and Wasserstein distances
- [Matplotlib](https://matplotlib.org/): plots
- [Jupyter](https://jupyter.org/): executed notebooks
- [pytest](https://pytest.org/) and [Ruff](https://docs.astral.sh/ruff/): tests and linting

Data: [NYC TLC yellow taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

Notebook outputs are included for reading without a running MLflow instance.
Executing the notebooks requires the local tracking store produced by the search and a
running MLflow server; Git does not contain the database, raw data or model binaries.
