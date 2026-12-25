import numpy as np
from nn import Sequential, Linear, ReLU, SoftmaxCrossEntropy
from optim import SGD


def build_mlp(fan_in, hidden, n_classes, seed=0):
    """hidden=[] gives plain softmax regression (a single Linear layer)."""
    np.random.seed(seed)                      # controls weight initialisation
    layers, prev = [], fan_in
    for h in hidden:
        layers += [Linear(prev, h), ReLU()]
        prev = h
    layers.append(Linear(prev, n_classes))    # logits; softmax is fused in the loss
    return Sequential(*layers)


def evaluate(model, loss_fn, X, y):
    model.eval()
    Z = model(X)
    return loss_fn.forward(Z, y), float(np.mean(loss_fn.predict(Z) == y))


def fit(model, data, lr=0.01, momentum=0.9, weight_decay=0.0, batch_size=32,
        max_epochs=300, patience=20, early_stopping=True, min_delta=1e-4, seed=0):
    X_tr, y_tr, X_val, y_val = data["X_tr"], data["y_tr"], data["X_val"], data["y_val"]
    loss_fn = SoftmaxCrossEntropy(model)
    opt = SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)         # controls mini-batch shuffling
    n = X_tr.shape[1]

    h = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0
    stopped_epoch = max_epochs

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn.forward(model(X_tr[:, idx]), y_tr[idx])
            loss_fn.backward()                # backprop through the whole model
            opt.step()

        tl, ta = evaluate(model, loss_fn, X_tr, y_tr)
        vl, va = evaluate(model, loss_fn, X_val, y_val)
        for k, v in zip(h, (tl, vl, ta, va)):
            h[k].append(v)

        if vl < best_val - min_delta:         # validation loss improved
            best_val, best_epoch, wait = vl, epoch, 0
            best_state = model.state_dict()
        else:
            wait += 1
            if early_stopping and wait >= patience:
                stopped_epoch = epoch
                break

    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)     # restore best weights
    h.update(best_epoch=best_epoch, stopped_epoch=epoch if early_stopping else max_epochs,
             best_val_loss=best_val, best_val_acc=h["val_acc"][best_epoch - 1])
    return h
