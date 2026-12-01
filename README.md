# Predicting term-deposit subscription (Bank Marketing) - CMP6202

Coursework project: binary classification of whether a bank client subscribes to a
term deposit after a telemarketing call. All code is in Python.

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
- `figures/`, `results/` generated plots and tables

## How to run
pip install -r requirements.txt
python3 01_eda_bank.py > eda_bank_output.txt
python3 02_models_bank.py
python3 03_final_test_bank.py
All random seeds are fixed (`random_state=42`).

## Notes
- The data is split before any analysis; the test set is only used in `03_final_test_bank.py`.
- The column `duration` is excluded from the main models because it is only known after the call.
