# Parts of this script were drafted with Claude (Anthropic) and checked/run by the author.
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)
RANDOM_STATE = 42
RES_DIR = Path("results")
FIG_DIR = Path("figures")
RES_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")

train = pd.read_csv("data/processed/train.csv")
test = pd.read_csv("data/processed/test.csv")
y_train = train.pop("y").values
y_test = test.pop("y").values
best = json.load(open(RES_DIR / "best_params.json"))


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


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70, flush=True)


def evaluate(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    p = precision_score(y_true, pred, zero_division=0)
    r = recall_score(y_true, pred)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"threshold": round(float(thr), 3), "precision": round(p, 3),
            "recall": round(r, 3), "f1": round(f1, 3),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def capture(y_true, proba, frac):
    k = int(len(y_true) * frac)
    top = np.argsort(-proba)[:k]
    return y_true[top].sum() / y_true.sum()


X_train = make_features(train, False)
X_test = make_features(test, False)

# ---------------------------------------------------------------------------
# 1. Choose the final model by CROSS-VALIDATION score (not by the test set)
# ---------------------------------------------------------------------------
title("1. FINAL MODEL (chosen by cross-validated PR-AUC on training data)")
final_name = max(best, key=lambda k: best[k]["cv_pr_auc"])
print({k: v["cv_pr_auc"] for k, v in best.items()}, "->", final_name)

# ---------------------------------------------------------------------------
# 2. Choose the decision threshold using CROSS-VALIDATED training predictions
# ---------------------------------------------------------------------------
title("2. DECISION THRESHOLD (from cross-validation on training data)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
pipe = build_pipeline(final_name, best[final_name]["params"], X_train)
cv_proba = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
prec, rec, thr = precision_recall_curve(y_train, cv_proba)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
thr_f1 = thr[np.argmax(f1s)]
ok = np.where(rec[:-1] >= 0.70)[0]
thr_r70 = thr[ok[-1]] if len(ok) else thr[0]
print("Threshold maximising F1: %.3f | highest threshold with recall >= 0.70: %.3f"
      % (thr_f1, thr_r70))

# ---------------------------------------------------------------------------
# 3. FINAL evaluation on the test set (run this script only once)
# ---------------------------------------------------------------------------
title("3. TEST SET RESULTS (final model)")
pipe.fit(X_train, y_train)
proba = pipe.predict_proba(X_test)[:, 1]
print("ROC-AUC: %.4f | PR-AUC: %.4f | share of positives in test: %.3f"
      % (roc_auc_score(y_test, proba), average_precision_score(y_test, proba),
         y_test.mean()))
rows = []
for label, t in [("default 0.5", 0.5), ("max F1", thr_f1), ("recall>=0.70", thr_r70)]:
    row = {"setting": label}
    row.update(evaluate(y_test, proba, t))
    rows.append(row)
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv(RES_DIR / "test_thresholds.csv", index=False)

print("\nShare of all subscribers found when calling only the top-scored clients:")
for frac in [0.1, 0.2, 0.3]:
    print(f"  top {int(frac * 100)}% of clients -> {capture(y_test, proba, frac):.3f} of subscribers")

# Confusion matrix at the 'max F1' threshold
cm = confusion_matrix(y_test, (proba >= thr_f1).astype(int))
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["no", "yes"], yticklabels=["no", "yes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion matrix ({final_name}, threshold {thr_f1:.2f})")
plt.tight_layout()
plt.savefig(FIG_DIR / "08_final_confusion_matrix.png", dpi=150)
plt.close()


title("ALL TUNED MODELS ON THE TEST SET")
comp = []
plt.figure(figsize=(6, 4.5))
for name in best:
    p = build_pipeline(name, best[name]["params"], X_train).fit(X_train, y_train)
    pr = p.predict_proba(X_test)[:, 1]
    comp.append({"model": name,
                 "cv_pr_auc": best[name]["cv_pr_auc"],
                 "test_roc_auc": round(roc_auc_score(y_test, pr), 4),
                 "test_pr_auc": round(average_precision_score(y_test, pr), 4)})
    pp, rr, _ = precision_recall_curve(y_test, pr)
    plt.plot(rr, pp, label=f"{name} (AP={comp[-1]['test_pr_auc']:.3f})")
plt.axhline(y_test.mean(), color="grey", ls="--", label="no-skill baseline")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curves (test set)")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "09_final_pr_curves.png", dpi=150)
plt.close()
comp = pd.DataFrame(comp)
print(comp.to_string(index=False))
comp.to_csv(RES_DIR / "test_model_comparison.csv", index=False)

title("REFERENCE: WITH 'duration' (not realistic, for comparison only)")
Xd_train = make_features(train, True)
Xd_test = make_features(test, True)
pd_pipe = build_pipeline(final_name, best[final_name]["params"], Xd_train).fit(Xd_train, y_train)
pd_proba = pd_pipe.predict_proba(Xd_test)[:, 1]
print("With duration -> ROC-AUC: %.4f | PR-AUC: %.4f"
      % (roc_auc_score(y_test, pd_proba), average_precision_score(y_test, pd_proba)))

title("FEATURE IMPORTANCE (final model)")
clf = pipe.named_steps["clf"]
names = pipe.named_steps["prep"].get_feature_names_out()
if hasattr(clf, "feature_importances_"):
    imp = pd.Series(clf.feature_importances_, index=names)
else:
    imp = pd.Series(np.abs(clf.coef_[0]), index=names)
top = imp.sort_values(ascending=False).head(15)
print(top.round(4))
plt.figure(figsize=(7, 5))
sns.barplot(x=top.values, y=[n.replace("num__", "").replace("cat__", "") for n in top.index],
            color="steelblue")
plt.title(f"Top 15 features ({final_name})")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(FIG_DIR / "10_final_feature_importance.png", dpi=150)
plt.close()
print("\nDONE. Tables in 'results', figures in 'figures'.")
