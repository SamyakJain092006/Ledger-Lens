# data/raw

Put external datasets here. Everything in this folder except this README is git-ignored.

## Kaggle "Credit Card Fraud Detection" (optional)

1. Open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (free Kaggle account needed).
2. Click **Download**, unzip, and copy `creditcard.csv` (~144 MB, 284,807 rows) to
   `data/raw/creditcard.csv`.
3. Run `uv run ledgerlens train`. The Kaggle model is trained and reported alongside the
   synthetic one (`benchmarks/ml_results.md`, `models/fraud_model_kaggle.joblib`).

If the file is missing, training uses only the synthetic labelled fraud.
