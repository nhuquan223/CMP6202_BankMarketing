# Predicting term-deposit subscription (Bank Marketing) - CMP6202

Coursework project: binary classification to predict, before a telemarketing call, whether a
bank client will subscribe to a term deposit. All code is in Python.

## Dataset
- Bank Marketing, file `bank-additional-full.csv` (41,188 rows, 20 input columns + target `y`)
- Source: https://archive.ics.uci.edu/dataset/222/bank
- License: CC BY 4.0
- Citation: Moro, S., Rita, P. and Cortez, P. (2014) Bank Marketing [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

## Repository structure
- `data/raw/` original dataset
- `data/processed/` stratified 80/20 train/test split created by `01_eda_bank.py`
- `01_eda_bank.py` split + exploratory data analysis (training data only)
- `02_models_bank.py` cross-validated model comparison and grid search (training data only)
- `03_final_test_bank.py` threshold selection and final evaluation on the test set (run once)
- `02b_compare_more_models.py` 8-model 5-fold CV comparison (training data only, added after the test evaluation)
- `04_train_vs_cv_check.py` train vs CV vs test under/overfitting check (training data only, added after the test evaluation)
- `figures/`, `results/` generated plots and tables

## How to run
Run the scripts from the repository root, in this order:

```bash
pip install -r requirements.txt

# 1. Split the raw data into train.csv / test.csv (stratified 80/20), then EDA on train.csv only
python3 01_eda_bank.py > eda_bank_output.txt

# 2. 5-fold CV model comparison + 3-fold grid search (reads train.csv only)
python3 02_models_bank.py

# 3. Choose model and threshold by CV on train.csv, then the single evaluation on test.csv
#    (the only script that reads test.csv; run it once)
python3 03_final_test_bank.py
#    Note: final_output.txt is the saved console log from the original run of 03; its section
#    headings differ slightly from the current script, which was not re-run so that the test
#    set is used only once.

# 4. 8-model 5-fold CV comparison (reads train.csv only)
python3 02b_compare_more_models.py | tee more_models_output.txt

# 5. Train vs CV vs test under/overfitting check (reads train.csv only;
#    test scores are read from results/test_model_comparison.csv, not from test.csv)
python3 04_train_vs_cv_check.py
```

`02b_compare_more_models.py` and `04_train_vs_cv_check.py` were added after the test
evaluation in `03_final_test_bank.py`. They use the training set only, to re-check the
model choice and the degree of overfitting; they did not change the final model, its
parameters or its decision threshold. `test.csv` is used only once, in `03_final_test_bank.py`.

All random seeds are fixed (`random_state=42`).

## Notes
- The data is split before any analysis; the test set is only used in `03_final_test_bank.py`.
- The column `duration` is excluded from the main models because it is only known after the call.
