import numpy as np, pandas as pd
from train import build_mlp, fit

SPACE = {
    "hidden": [[64], [128], [256], [128, 64], [256, 128], [256, 128, 64]],
    "lr": [0.003, 0.01, 0.03, 0.1],
    "momentum": [0.0, 0.9],
    "batch_size": [16, 32, 64],
    "weight_decay": [0.0, 1e-4, 1e-3, 1e-2],
}


def random_search(data, n_trials=40, max_epochs=300, patience=20, seed=42):
    rng = np.random.default_rng(seed)
    n_in, n_cls = data["X_tr"].shape[0], len(data["classes"])
    rows = []
    for t in range(n_trials):
        cfg = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        model = build_mlp(n_in, cfg["hidden"], n_cls, seed=seed)
        h = fit(model, data, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
                batch_size=cfg["batch_size"], max_epochs=max_epochs, patience=patience, seed=seed)
        rows.append({**cfg, "hidden": str(cfg["hidden"]), "best_epoch": h["best_epoch"],
                     "val_loss": h["best_val_loss"], "val_acc": h["best_val_acc"]})
        print(f"[{t+1}/{n_trials}] {rows[-1]}")
    table = pd.DataFrame(rows).sort_values("val_loss").reset_index(drop=True)
    best_row = table.iloc[0]
    best = {k: SPACE[k][[str(x) for x in SPACE[k]].index(str(best_row[k]))] if k == "hidden" else best_row[k].item()
            for k in SPACE}
    return best, table


def tune_softmax_regression(data, max_epochs=300, patience=20, seed=42):
    n_in, n_cls = data["X_tr"].shape[0], len(data["classes"])
    best, best_loss = None, np.inf
    for lr in [0.001, 0.003, 0.01, 0.03, 0.1]:
        for wd in [0.0, 1e-3, 1e-2]:
            model = build_mlp(n_in, [], n_cls, seed=seed)
            h = fit(model, data, lr=lr, momentum=0.9, weight_decay=wd, batch_size=32,
                    max_epochs=max_epochs, patience=patience, seed=seed)
            if h["best_val_loss"] < best_loss:
                best_loss, best = h["best_val_loss"], {"lr": lr, "weight_decay": wd}
    return best
