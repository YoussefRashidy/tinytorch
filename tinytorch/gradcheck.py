import numpy as np
from nn import Sequential, Linear, ReLU, SoftmaxCrossEntropy

np.random.seed(0)
model = Sequential(Linear(6, 5), ReLU(), Linear(5, 4))
loss = SoftmaxCrossEntropy(model)
X, y = np.random.randn(6, 8), np.random.randint(0, 4, 8)

model.zero_grad(); loss.forward(model(X), y); loss.backward()
worst = 0.0
for p in model.parameters():
    num = np.zeros_like(p.data)
    for idx in np.ndindex(*p.data.shape):
        old = p.data[idx]
        p.data[idx] = old + 1e-6; lp = loss.forward(model(X), y)
        p.data[idx] = old - 1e-6; lm = loss.forward(model(X), y)
        p.data[idx] = old; num[idx] = (lp - lm) / 2e-6
    worst = max(worst, np.max(np.abs(num - p.grad) / (np.abs(num) + np.abs(p.grad) + 1e-12)))
print("max relative error:", worst)
