import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split   # used ONLY for the split


def load_gtzan(path="data/features_30_sec.csv", seed=42):
    df = pd.read_csv(path).drop(columns=["filename", "length"])
    classes = sorted(df["label"].unique())
    y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = df.drop(columns=["label"]).to_numpy(dtype=float)

    # 70% train, 30% temp -> temp split in half = 15% val / 15% test (stratified)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)

    # Standardize with TRAINING statistics only
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd[sd == 0] = 1.0
    X_tr, X_val, X_te = [(A - mu) / sd for A in (X_tr, X_val, X_te)]

    # The network expects (features, samples)
    return {"X_tr": X_tr.T, "y_tr": y_tr, "X_val": X_val.T, "y_val": y_val,
            "X_te": X_te.T, "y_te": y_te, "classes": classes}
