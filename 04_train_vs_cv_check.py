# Parts of this script were drafted with Claude (Anthropic) and checked/run by the author.
"""
04 - Under/overfitting check for the FINAL model (Random Forest).
Compares the score on SEEN data (the training set itself) with scores on
UNSEEN data:
  - CV score  : 5-fold StratifiedKFold on train.csv, computed here
                (same folds as 02b: shuffle=True, random_state=42)
  - Test score: read from results/test_model_comparison.csv (written by 03)
This script reads ONLY data/processed/train.csv. test.csv is NOT read, and
no test score is recomputed.
"""
import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)  # same as 03
RANDOM_STATE = 42
RES_DIR = Path("results")
OUT_FILE = Path("train_vs_cv_output.txt")
FINAL_NAME = "Forest"  # final model chosen in 03 by cross-validated PR-AUC

train = pd.read_csv("data/processed/train.csv")
y_train = train.pop("y").values
best = json.load(open(RES_DIR / "best_params.json"))


# --- make_features and build_pipeline: copied unchanged from 03_final_test_bank.py ---
def make_features(df, keep_duration):
    X = df.copy()
    X["pdays_known"] = (X["pdays"] != 999).astype(int)
    X = X.drop(columns=["pdays"])
    if not keep_duration:
        X = X.drop(columns=["duration"])
    return X


def build_pipeline(name, params, X):
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes("number").columns.tolist()
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    if name == "LogReg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "Tree":
        clf = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=RANDOM_STATE)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.set_params(**params)
    return pipe


lines = []


def out(text=""):
    print(text, flush=True)
    lines.append(text)


def title(text):
    out("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


params = best[FINAL_NAME]["params"]
X_train = make_features(train, keep_duration=False)

# 1. Score on SEEN data: fit on the whole training set, score the same rows
title(f"1. SEEN DATA: final model ({FINAL_NAME}) fitted and scored on train.csv")
out(f"Parameters from best_params.json: {params}")
pipe = build_pipeline(FINAL_NAME, params, X_train).fit(X_train, y_train)
proba_train = pipe.predict_proba(X_train)[:, 1]
train_pr = average_precision_score(y_train, proba_train)
train_roc = roc_auc_score(y_train, proba_train)
out(f"Train PR-AUC: {train_pr:.4f} | Train ROC-AUC: {train_roc:.4f}")

# 2. Score on UNSEEN data (1): 5-fold CV on train.csv only, same folds as 02b
title("2. UNSEEN DATA (CV): 5-fold StratifiedKFold on train.csv")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
s = cross_validate(build_pipeline(FINAL_NAME, params, X_train), X_train, y_train, cv=cv,
                   scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"})
cv_pr, cv_pr_std = s["test_pr_auc"].mean(), s["test_pr_auc"].std()
cv_roc, cv_roc_std = s["test_roc_auc"].mean(), s["test_roc_auc"].std()
out("PR-AUC per fold: " + ", ".join(f"{v:.4f}" for v in s["test_pr_auc"]))
out(f"CV PR-AUC: {cv_pr:.4f} (+/- {cv_pr_std:.4f}) | "
    f"CV ROC-AUC: {cv_roc:.4f} (+/- {cv_roc_std:.4f})")

# 3. Score on UNSEEN data (2): test score read back from file, NOT recomputed
title("3. UNSEEN DATA (test): read from results/test_model_comparison.csv")
comp = pd.read_csv(RES_DIR / "test_model_comparison.csv").set_index("model")
test_pr = comp.loc[FINAL_NAME, "test_pr_auc"]
test_roc = comp.loc[FINAL_NAME, "test_roc_auc"]
out(f"Test PR-AUC: {test_pr:.4f} | Test ROC-AUC: {test_roc:.4f}")

# 4. Comparison table
title("4. TRAIN vs CV vs TEST")
nan = float("nan")
table = pd.DataFrame({
    "PR-AUC": [train_pr, cv_pr, test_pr],
    "PR-AUC std": [nan, cv_pr_std, nan],
    "ROC-AUC": [train_roc, cv_roc, test_roc],
    "ROC-AUC std": [nan, cv_roc_std, nan],
    "gap PR-AUC (train - x)": [0.0, train_pr - cv_pr, train_pr - test_pr],
    "gap ROC-AUC (train - x)": [0.0, train_roc - cv_roc, train_roc - test_roc],
}, index=["train (seen)", "CV 5-fold (unseen)", "test (unseen)"]).round(4)
pd.set_option("display.width", 200)
out(table.to_string())
out(f"\nReference: grid search 3-fold PR-AUC {best[FINAL_NAME]['cv_pr_auc']:.4f} "
    "(best_params.json)")
out(f"No-skill PR-AUC baseline (share of 'yes' in train): {y_train.mean():.4f}")
out("Notes:")
out("- CV row: 5-fold StratifiedKFold (shuffle=True, random_state=42) on train.csv only.")
out("- Test row: from the single test evaluation in 03; test.csv is not read here.")

OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nDONE. Output saved to {OUT_FILE}")
