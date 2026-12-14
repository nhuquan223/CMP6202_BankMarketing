# Parts of this script were drafted with Claude (Anthropic) and checked/run by the author.
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
RES_DIR = Path("results")
RES_DIR.mkdir(exist_ok=True)

# Training data only. The test set is NOT touched in this script.
train = pd.read_csv("data/processed/train.csv")
y = train.pop("y")


def make_features(df, keep_duration):
    X = df.copy()
    X["pdays_known"] = (X["pdays"] != 999).astype(int)
    X = X.drop(columns=["pdays"])
    if not keep_duration:
        X = X.drop(columns=["duration"]) 
    return X


def build_preprocessor(X):
    cat = X.select_dtypes(exclude="number").columns.tolist()
    num = X.select_dtypes("number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def make_model(name, balanced):
    if name == "LogReg":
        return LogisticRegression(
            max_iter=2000, class_weight="balanced" if balanced else None)
    if name == "Tree":
        return DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20,
            class_weight="balanced" if balanced else None,
            random_state=RANDOM_STATE)
    return RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5,
        class_weight="balanced_subsample" if balanced else None,
        n_jobs=-1, random_state=RANDOM_STATE)


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70, flush=True)
title("A. CROSS-VALIDATION COMPARISON")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {"recall": "recall", "precision": "precision", "f1": "f1",
           "roc_auc": "roc_auc", "pr_auc": "average_precision"}

rows = []
for fs_name, keep in [("no_duration", False), ("with_duration", True)]:
    X = make_features(train, keep)
    for name in ["LogReg", "Tree", "Forest"]:
        for balanced in [False, True]:
            pipe = Pipeline([("prep", build_preprocessor(X)),
                             ("clf", make_model(name, balanced))])
            t0 = time.time()
            s = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
            row = {"features": fs_name, "model": name,
                   "class_weight": "balanced" if balanced else "none"}
            row.update({m: round(s["test_" + m].mean(), 4) for m in scoring})
            rows.append(row)
            print(f"{fs_name:13s} {name:7s} balanced={balanced!s:5s} "
                  f"PR-AUC={row['pr_auc']:.3f} recall={row['recall']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

results = pd.DataFrame(rows)
results.to_csv(RES_DIR / "cv_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n", results.sort_values(["features", "pr_auc"], ascending=[True, False]))

title("B. GRID SEARCH (no duration, scoring = PR-AUC)")
X = make_features(train, False)
grids = {
    "LogReg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
               {"clf__C": [0.01, 0.1, 1, 10]}),
    "Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
             {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [10, 50]}),
    "Forest": (RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=RANDOM_STATE),
               {"clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [5, 20]}),
}
best = {}
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
for name, (est, grid) in grids.items():
    pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", est)])
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv3, refit=False)
    gs.fit(X, y)
    best[name] = {"params": gs.best_params_, "cv_pr_auc": float(round(gs.best_score_, 4))}
    print(name, best[name], f"({time.time() - t0:.0f}s)", flush=True)

with open(RES_DIR / "best_params.json", "w") as f:
    json.dump(best, f, indent=2)
print("\nDONE. Results saved in the 'results' folder.")
