import pandas as pd

cols = ["poisonous", "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
        "gill-attachment", "gill-spacing", "gill-size", "gill-color",
        "stalk-shape", "stalk-root", "stalk-surface-above-ring",
        "stalk-surface-below-ring", "stalk-color-above-ring",
        "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
        "ring-type", "spore-print-color", "population", "habitat"]

df = pd.read_csv("data/raw/agaricus-lepiota.data", header=None, names=cols)
df.to_csv("data/mushroom.csv", index=False)
print(df.shape)
print(df.head())
