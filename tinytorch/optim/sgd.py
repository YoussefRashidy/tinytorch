import numpy as np


class SGD:
    """Gradient descent step. Mini-batch vs full-batch is decided by the training loop.
    Optional momentum and L2 weight decay (weight_decay=0 -> plain SGD)."""

    def __init__(self, parameters, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = [np.zeros_like(p.data) for p in self.parameters]

    def step(self):
        for p, v in zip(self.parameters, self.velocities):
            g = p.grad + self.weight_decay * p.data if self.weight_decay else p.grad
            if self.momentum:
                v *= self.momentum
                v += g
                p.data -= self.lr * v
            else:
                p.data -= self.lr * g

    def zero_grad(self):
        for p in self.parameters:
            p.grad.fill(0.0)
