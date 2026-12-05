# Parts of this script were drafted with Claude (Anthropic) and checked/run by the author.
"""
02b - Broad model comparison with 5-fold stratified CV (training data only).
The test set is NOT touched in this script. No hyper-parameter tuning here:
every model uses fixed, reasonable settings so the comparison is fair.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
# Spurious numpy 2.x matmul warnings on macOS; results are unaffected (LogReg still gives 0.4439 as in 02).
warnings.filterwarnings("ignore", category=RuntimeWarning)
RANDOM_STATE = 42
RES_DIR = Path("results")
RES_DIR.mkdir(exist_ok=True)

train = pd.read_csv("data/processed/train.csv")
y = train.pop("y").values


def make_features(df, keep_duration):
    # Same feature handling as make_features in 02_models_bank.py
    X = df.copy()
    X["pdays_known"] = (X["pdays"] != 999).astype(int)
    X = X.drop(columns=["pdays"])
    if not keep_duration:
        X = X.drop(columns=["duration"])
    return X


def build_preprocessor(X):
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes("number").columns.tolist()
    # sparse_threshold=0 -> dense output (GaussianNB does not accept sparse input)
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ], sparse_threshold=0)


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70, flush=True)


X = make_features(train, keep_duration=False)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "Dummy (prior)": DummyClassifier(strategy="prior"),
    "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "GaussianNB": GaussianNB(),
    "KNN (k=25)": KNeighborsClassifier(n_neighbors=25),
    "LinearSVC": LinearSVC(class_weight="balanced", max_iter=5000,
                           random_state=RANDOM_STATE),
    "DecisionTree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20,
                                           class_weight="balanced",
                                           random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=RANDOM_STATE),
    "HistGradBoost": HistGradientBoostingClassifier(class_weight="balanced",
                                                    random_state=RANDOM_STATE),
}

# PR-AUC / ROC-AUC use predict_proba, or decision_function for LinearSVC
# (both metrics only depend on the ranking of the scores).
scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}

title("A. 5-FOLD CV COMPARISON (no duration, training data only)")
rows = []
for name, clf in models.items():
    pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    t0 = time.time()
    s = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
    row = {"model": name,
           "pr_auc_mean": s["test_pr_auc"].mean(),
           "pr_auc_std": s["test_pr_auc"].std(),
           "roc_auc_mean": s["test_roc_auc"].mean(),
           "roc_auc_std": s["test_roc_auc"].std(),
           "recall": s["test_recall"].mean(),
           "precision": s["test_precision"].mean(),
           "f1": s["test_f1"].mean(),
           "pct_pred_outside_0_1": np.nan,
           "seconds": time.time() - t0}
    rows.append(row)
    print(f"{name:15s} PR-AUC={row['pr_auc_mean']:.4f} (+/- {row['pr_auc_std']:.4f})  "
          f"ROC-AUC={row['roc_auc_mean']:.4f}  recall={row['recall']:.3f}  "
          f"precision={row['precision']:.3f}  F1={row['f1']:.3f}  ({row['seconds']:.0f}s)",
          flush=True)

# ---------------------------------------------------------------------------
# Linear Regression: NOT a classifier. Shown only to explain why it is not used.
# Same folds as above; it predicts a number, not a probability.
# ---------------------------------------------------------------------------
title("B. LINEAR REGRESSION (why it is not suitable for a yes/no target)")
ap, auc, rec, prec, f1, below, above = [], [], [], [], [], [], []
t0 = time.time()
for tr_idx, va_idx in cv.split(X, y):
    pipe = Pipeline([("prep", build_preprocessor(X)), ("reg", LinearRegression())])
    pipe.fit(X.iloc[tr_idx], y[tr_idx])
    pred = pipe.predict(X.iloc[va_idx])
    y_va = y[va_idx]
    below.append((pred < 0).mean())
    above.append((pred > 1).mean())
    ap.append(average_precision_score(y_va, pred))
    auc.append(roc_auc_score(y_va, pred))
    label = (pred >= 0.5).astype(int)
    rec.append(recall_score(y_va, label))
    prec.append(precision_score(y_va, label, zero_division=0))
    f1.append(f1_score(y_va, label, zero_division=0))

pct_out = (np.mean(below) + np.mean(above)) * 100
print(f"Predictions < 0: {np.mean(below) * 100:.2f}%  |  > 1: {np.mean(above) * 100:.2f}%  "
      f"|  outside [0, 1]: {pct_out:.2f}%")
print(f"Range of predictions in last fold: min={pred.min():.3f}, max={pred.max():.3f}")
print(f"PR-AUC={np.mean(ap):.4f} (+/- {np.std(ap):.4f})  ROC-AUC={np.mean(auc):.4f}  "
      f"recall@0.5={np.mean(rec):.3f}  precision@0.5={np.mean(prec):.3f}  F1@0.5={np.mean(f1):.3f}")
rows.append({"model": "LinearRegression (not a classifier)",
             "pr_auc_mean": np.mean(ap), "pr_auc_std": np.std(ap),
             "roc_auc_mean": np.mean(auc), "roc_auc_std": np.std(auc),
             "recall": np.mean(rec), "precision": np.mean(prec), "f1": np.mean(f1),
             "pct_pred_outside_0_1": pct_out, "seconds": time.time() - t0})

title("C. SUMMARY (sorted by PR-AUC)")
res = pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).round(4)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
print(f"\nNo-skill PR-AUC baseline (share of 'yes' in train): {y.mean():.4f}")
res.to_csv(RES_DIR / "cv_more_models.csv", index=False)
print("\nDONE. Results saved to results/cv_more_models.csv")
