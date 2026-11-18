from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/mushroom.csv")
FIG_DIR = Path("figures")
PROC_DIR = Path("data/processed")
FIG_DIR.mkdir(exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TARGET = "poisonous"  # 'p' = poisonous, 'e' = edible

sns.set_theme(style="whitegrid")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150)
    plt.close()


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    if min(ct.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(ct)[0]
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def title(text):
    print("\n" + "=" * 70 + "\n" + text + "\n" + "=" * 70)


# 1. Load
df = pd.read_csv(DATA_PATH).replace("?", np.nan)
title("1. LOAD")
print("Shape (rows, columns):", df.shape)

# 2. Split first, explore the training set only
X = df.drop(columns=TARGET)
y = (df[TARGET] == "p").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
title("2. SPLIT")
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Share poisonous -> train: %.3f | test: %.3f" % (y_train.mean(), y_test.mean()))
X_train.assign(y=y_train).to_csv(PROC_DIR / "train.csv", index=False)
X_test.assign(y=y_test).to_csv(PROC_DIR / "test.csv", index=False)

train = X_train.assign(y=y_train)
features = X_train.columns.tolist()
train_f = train.fillna("missing")

# 3. Data quality
title("3. DATA QUALITY")
print("Duplicate rows:", train.duplicated().sum())
missing = train[features].isna().sum()
print("Missing values per column:\n", missing[missing > 0])
print("Missing share (%):\n", (missing[missing > 0] / len(train) * 100).round(2))
nunique = train[features].nunique()
print("Constant columns:", nunique[nunique < 2].index.tolist())
print("Number of categories per feature:\n", nunique.sort_values(ascending=False))

# 4. Is missingness informative?
title("4. MISSING VALUES VS TARGET")
for col in missing[missing > 0].index:
    t = train_f.groupby(col)["y"].agg(n="size", poisonous_rate="mean").round(3)
    print(f"--- {col} ---\n", t)

# 5. Target distribution
title("5. TARGET DISTRIBUTION")
counts = train["y"].value_counts().sort_index()
print(counts, "\n", (counts / counts.sum()).round(3))
ax = sns.countplot(x=train["y"].map({0: "edible", 1: "poisonous"}),
                   order=["edible", "poisonous"])
ax.set_title("Target distribution (training set)")
save_fig("01_target_distribution")

# 6. Each feature vs target
title("6. FEATURES VS TARGET (share poisonous per category)")
summary_rows = []
for col in features:
    t = train_f.groupby(col)["y"].agg(n="size", poisonous_rate="mean")
    t = t.sort_values("poisonous_rate", ascending=False)
    n_pure = int(((t["poisonous_rate"] == 0) | (t["poisonous_rate"] == 1)).sum())
    summary_rows.append((col, len(t), n_pure))
    print(f"\n--- {col} ---\n", t.round(3))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(x=t.index.astype(str), y=t["poisonous_rate"], ax=ax, color="steelblue")
    ax.axhline(train["y"].mean(), color="red", ls="--", label="overall rate")
    ax.set_title(f"Share of poisonous mushrooms by {col}")
    ax.legend()
    save_fig(f"02_rate_by_{col}")
purity = pd.DataFrame(summary_rows, columns=["feature", "n_categories", "n_pure_categories"])
title("6b. PURE CATEGORIES (rate exactly 0 or 1)")
print(purity.sort_values("n_pure_categories", ascending=False))

# 7. Association with target
title("7. CRAMER'S V WITH TARGET")
rows = []
for col in features:
    ct = pd.crosstab(train_f[col], train_f["y"])
    p = chi2_contingency(ct)[1] if min(ct.shape) > 1 else np.nan
    rows.append((col, p, cramers_v(train_f[col], train_f["y"])))
assoc = pd.DataFrame(rows, columns=["feature", "p_value", "cramers_v"])
assoc = assoc.sort_values("cramers_v", ascending=False)
print(assoc.round(4))
plt.figure(figsize=(7, 6))
sns.barplot(data=assoc, y="feature", x="cramers_v", color="steelblue")
plt.title("Association of each feature with the target (Cramer's V)")
save_fig("03_cramers_v_with_target")

# 8. Redundancy between features
title("8. FEATURE-TO-FEATURE ASSOCIATION")
cols = [c for c in features if nunique[c] > 1]
cv = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
for a, b in combinations(cols, 2):
    cv.loc[a, b] = cv.loc[b, a] = cramers_v(train_f[a], train_f[b])
plt.figure(figsize=(11, 9))
sns.heatmap(cv, cmap="viridis", vmin=0, vmax=1)
plt.title("Feature-to-feature association (Cramer's V)")
save_fig("04_feature_association_heatmap")
pairs = (cv.where(np.triu(np.ones(cv.shape), k=1).astype(bool))
           .stack().sort_values(ascending=False).head(10))
print("Most associated feature pairs:\n", pairs.round(3))

# 9. How easy is the problem?
title("9. STRONGEST SINGLE FEATURE")
best = assoc.iloc[0]["feature"]
print("Strongest single feature:", best)
print(pd.crosstab(train_f[best], train_f["y"].map({0: "edible", 1: "poisonous"})))

# 10. Encoding size
title("10. ENCODING")
print("Columns after one-hot encoding:",
      int(sum(n for n in nunique if n > 1)) + int(missing.gt(0).sum()))
print("\nDONE. Figures saved in the 'figures' folder.")
