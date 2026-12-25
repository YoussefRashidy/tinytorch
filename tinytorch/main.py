import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_gtzan
from train import build_mlp, fit, evaluate
from tune import random_search, tune_softmax_regression
from nn import SoftmaxCrossEntropy

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/features_30_sec.csv")
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--max-epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=20)
args = ap.parse_args()
os.makedirs("results", exist_ok=True)
SEED = 42

data = load_gtzan(args.data, SEED)
n_in, classes = data["X_tr"].shape[0], data["classes"]
print({k: data[k].shape for k in data if k != "classes"})

# ---------- 1. tune on validation ----------
best, table = random_search(data, args.trials, args.max_epochs, args.patience, SEED)
table.to_csv("results/tuning_table.csv", index=False)
print("\nBest config (by validation loss):", best)

def run(early_stopping):
    m = build_mlp(n_in, best["hidden"], len(classes), seed=SEED)
    h = fit(m, data, lr=best["lr"], momentum=best["momentum"], weight_decay=best["weight_decay"],
            batch_size=best["batch_size"], max_epochs=args.max_epochs, patience=args.patience,
            early_stopping=early_stopping, seed=SEED)
    return m, h

# ---------- 2. with / without early stopping ----------
m_no, h_no = run(False)
m_es, h_es = run(True)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for a, h, title in ((ax[0], h_no, "Without early stopping"), (ax[1], h_es, "With early stopping")):
    ep = np.arange(1, len(h["train_loss"]) + 1)
    a.plot(ep, h["train_loss"], label="train loss"); a.plot(ep, h["val_loss"], label="validation loss")
    a.set_title(title); a.set_xlabel("epoch"); a.grid(alpha=.3)
ax[0].set_ylabel("cross-entropy loss")
ax[0].axvline(h_es["stopped_epoch"], color="red", ls="--", label=f"early stopping would stop (epoch {h_es['stopped_epoch']})")
ax[0].axvline(h_es["best_epoch"], color="green", ls=":", label=f"best val loss (epoch {h_es['best_epoch']})")
ax[1].axvline(h_es["stopped_epoch"], color="red", ls="--", label=f"stopped at epoch {h_es['stopped_epoch']}")
ax[1].axvline(h_es["best_epoch"], color="green", ls=":", label=f"best weights (epoch {h_es['best_epoch']})")
for a in ax: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/loss_curves.png", dpi=150)

# ---------- 3. TEST set (touched only now) ----------
lf = SoftmaxCrossEntropy()
res = {}
for name, m in (("no_early_stopping", m_no), ("early_stopping", m_es)):
    res[name] = {"val_acc": evaluate(m, lf, data["X_val"], data["y_val"])[1],
                 "test_acc": evaluate(m, lf, data["X_te"], data["y_te"])[1]}
print("\nTest accuracy:", res)

Z = m_es(data["X_te"]); pred = Z.argmax(axis=0)
cm = np.zeros((10, 10), int)
for t, p in zip(data["y_te"], pred): cm[t, p] += 1
fig, a = plt.subplots(figsize=(6.5, 5.5)); im = a.imshow(cm, cmap="Blues")
a.set_xticks(range(10)); a.set_xticklabels(classes, rotation=60); a.set_yticks(range(10)); a.set_yticklabels(classes)
a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title("Test confusion matrix (early-stopped NN)")
for i in range(10):
    for j in range(10): a.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150)

# robustness: same config, different init/shuffle seeds (reporting only, no tuning)
accs = []
for s in range(5):
    m = build_mlp(n_in, best["hidden"], len(classes), seed=s)
    fit(m, data, lr=best["lr"], momentum=best["momentum"], weight_decay=best["weight_decay"],
        batch_size=best["batch_size"], max_epochs=args.max_epochs, patience=args.patience, seed=s)
    accs.append(evaluate(m, lf, data["X_te"], data["y_te"])[1])
print(f"NN test acc over 5 seeds: {np.mean(accs):.4f} +- {np.std(accs):.4f}")

# ---------- 4. softmax regression baseline (Lab 4 model, same split) ----------
sr_cfg = tune_softmax_regression(data, args.max_epochs, args.patience, SEED)
sr = build_mlp(n_in, [], len(classes), seed=SEED)
fit(sr, data, momentum=0.9, batch_size=32, max_epochs=args.max_epochs, patience=args.patience, seed=SEED, **sr_cfg)
sr_acc = evaluate(sr, lf, data["X_te"], data["y_te"])[1]
print(f"Softmax regression ({sr_cfg}) test acc: {sr_acc:.4f}")

json.dump({"best_config": best, "results": res, "nn_5seed_mean": float(np.mean(accs)), "nn_5seed_std": float(np.std(accs)),
           "best_epoch": h_es["best_epoch"], "stopped_epoch": h_es["stopped_epoch"],
           "softmax_regression": {"config": sr_cfg, "test_acc": sr_acc}}, open("results/summary.json", "w"), indent=2)
