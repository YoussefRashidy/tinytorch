import json, numpy as np, torch, torch.nn as nn
from data import load_gtzan

cfg = json.load(open("results/summary.json"))["best_config"]
data = load_gtzan("data/features_30_sec.csv", 42)
T = lambda a, dt=torch.float32: torch.tensor(a.T if a.ndim == 2 else a, dtype=dt)
Xtr, Xva, Xte = T(data["X_tr"]), T(data["X_val"]), T(data["X_te"])
ytr, yva, yte = [torch.tensor(data[k], dtype=torch.long) for k in ("y_tr", "y_val", "y_te")]

def run(seed, max_epochs=300, patience=20):
    torch.manual_seed(seed)
    layers, prev = [], Xtr.shape[1]
    for h in cfg["hidden"]:
        lin = nn.Linear(prev, h); nn.init.kaiming_normal_(lin.weight, nonlinearity="relu"); nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]; prev = h
    lin = nn.Linear(prev, 10); nn.init.kaiming_normal_(lin.weight, nonlinearity="relu"); nn.init.zeros_(lin.bias)
    model = nn.Sequential(*layers, lin)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    ce, g = nn.CrossEntropyLoss(), torch.Generator().manual_seed(seed)
    best, state, wait = float("inf"), None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            opt.zero_grad(); ce(model(Xtr[idx]), ytr[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = ce(model(Xva), yva).item()
        if vl < best - 1e-4: best, wait, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): return (model(Xte).argmax(1) == yte).float().mean().item(), ep

accs = [run(s)[0] for s in range(5)]
print(f"PyTorch test acc over 5 seeds: {np.mean(accs):.4f} +- {np.std(accs):.4f}")
print("NumPy (from summary.json):", json.load(open("results/summary.json"))["nn_5seed_mean"])
