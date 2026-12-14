# Parts of this script were drafted with Claude (Anthropic) and checked/run by the author.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/raw/bank-additional-full.csv")
FIG_DIR = Path("figures")
PROC_DIR = Path("data/processed")
FIG_DIR.mkdir(exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150)
    plt.close()


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


#  Load 
df = pd.read_csv(DATA_PATH, sep=";")
title("1. LOAD")
print("Shape (rows, columns):", df.shape)

X = df.drop(columns="y")
y = (df["y"] == "yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
title("2. SPLIT")
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Share 'yes' -> train: %.3f | test: %.3f" % (y_train.mean(), y_test.mean()))
X_train.assign(y=y_train).to_csv(PROC_DIR / "train.csv", index=False)
X_test.assign(y=y_test).to_csv(PROC_DIR / "test.csv", index=False)

train = X_train.assign(y=y_train)
cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
num_cols = X_train.select_dtypes("number").columns.tolist()
print("Categorical:", cat_cols)
print("Numeric:", num_cols)

#Data quality
title("3. DATA QUALITY")
print("Duplicate rows:", train.duplicated().sum())
nan = train.isna().sum()
print("Real NaN values:", int(nan.sum()))
unk = (train[cat_cols] == "unknown").sum()
unk_tab = pd.DataFrame({"unknown_n": unk, "unknown_%": (unk / len(train) * 100).round(2)})
print("'unknown' per categorical column:\n",
      unk_tab[unk_tab["unknown_n"] > 0].sort_values("unknown_n", ascending=False))
print("Share of pdays == 999: %.3f" % (train["pdays"] == 999).mean())
print("Share of duration == 0:", (train["duration"] == 0).sum(), "rows")
print(train[num_cols].describe().T.round(2))

#Target distribution
title("4. TARGET DISTRIBUTION")
counts = train["y"].value_counts().sort_index()
print(counts, "\n", (counts / counts.sum()).round(3))
ax = sns.countplot(x=train["y"].map({0: "no", 1: "yes"}), order=["no", "yes"])
ax.set_title("Target distribution (training set)")
ax.set_xlabel("Subscribed to term deposit")
save_fig("01_target_distribution")

# Categorical features vs target
title("5. CATEGORICAL FEATURES VS TARGET (subscription rate)")
for col in cat_cols:
    t = train.groupby(col)["y"].agg(n="size", subscription_rate="mean")
    t = t.sort_values("subscription_rate", ascending=False)
    print(f"\n--- {col} ---\n", t.round(3))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(x=t.index.astype(str), y=t["subscription_rate"], ax=ax, color="steelblue")
    ax.axhline(train["y"].mean(), color="red", ls="--", label="overall rate")
    ax.set_title(f"Subscription rate by {col}")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    save_fig(f"02_rate_by_{col}")

title("5b. CRAMER'S V (categorical vs target)")
rows = []
for col in cat_cols:
    ct = pd.crosstab(train[col], train["y"])
    chi2, p, _, _ = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    rows.append((col, p, v))
assoc = pd.DataFrame(rows, columns=["feature", "p_value", "cramers_v"])
assoc = assoc.sort_values("cramers_v", ascending=False)
print(assoc.round(4))
plt.figure(figsize=(7, 5))
sns.barplot(data=assoc, y="feature", x="cramers_v", color="steelblue")
plt.title("Association with the target (Cramer's V)")
save_fig("03_cramers_v_with_target")

# Numeric features
title("6. NUMERIC FEATURES")
print("Skewness:\n", train[num_cols].skew().round(2))
n_cols = 3
n_rows = int(np.ceil(len(num_cols) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
axes = axes.ravel()
for ax, col in zip(axes, num_cols):
    sns.histplot(train[col], bins=30, ax=ax)
    ax.set_title(col)
for ax in axes[len(num_cols):]:
    ax.set_visible(False)
save_fig("04_numeric_histograms")

fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
axes = axes.ravel()
for ax, col in zip(axes, num_cols):
    sns.boxplot(x=train["y"].map({0: "no", 1: "yes"}), y=train[col], ax=ax,
                order=["no", "yes"])
    ax.set_title(col)
for ax in axes[len(num_cols):]:
    ax.set_visible(False)
save_fig("05_numeric_boxplots_by_target")

out_rows = []
for col in num_cols:
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((train[col] < q1 - 1.5 * iqr) | (train[col] > q3 + 1.5 * iqr)).sum()
    out_rows.append((col, int(n_out), round(n_out / len(train) * 100, 2)))
print("Outliers (1.5*IQR rule):\n",
      pd.DataFrame(out_rows, columns=["feature", "n_outliers", "outliers_%"]))

# Correlation
title("7. CORRELATION (numeric features and target)")
corr = train[num_cols + ["y"]].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (training set)")
save_fig("06_correlation_heatmap")
print("Correlation with target:\n",
      corr["y"].drop("y").sort_values(key=abs, ascending=False).round(3))
pairs = corr.drop(index="y", columns="y").where(
    np.triu(np.ones((len(num_cols), len(num_cols))), k=1).astype(bool)).stack()
print("\nMost correlated feature pairs:\n",
      pairs.sort_values(key=abs, ascending=False).head(8).round(3))

# The 'duration' issue (possible data leakage)
title("8. DURATION")
print(train.groupby("y")["duration"].describe().round(1))
sns.boxplot(x=train["y"].map({0: "no", 1: "yes"}), y=train["duration"],
            order=["no", "yes"])
plt.title("Call duration by outcome")
save_fig("07_duration_by_target")

# Feature-engineering ideas
title("9. FEATURE-ENGINEERING IDEAS")
fe = train.copy()
fe["previously_contacted"] = (fe["pdays"] != 999).astype(int)
print(fe.groupby("previously_contacted")["y"].agg(n="size", rate="mean").round(3))
fe["age_group"] = pd.cut(fe["age"], bins=[17, 25, 35, 45, 55, 65, 100])
print(fe.groupby("age_group", observed=True)["y"].agg(n="size", rate="mean").round(3))
print("\nDONE. Figures saved in the 'figures' folder.")
