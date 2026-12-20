import numpy as np

class SGD:
    """Gradient descent step. Mini-batch vs full-batch is decided by the training loop."""

    def __init__(self,parameters,lr=0.01,momentum=0.0):
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.velocities = [np.zeros_like(p.data) for p in self.parameters]
        
    def step(self):
        for p , v in zip(self.parameters , self.velocities):
            if self.momentum :
                v *= self.momentum
                v += p.grad 
                p.data -= self.lr * v
            else:
                p.data -= self.lr * p.grad
                
    def zero_grad(self):
        for p in self.parameters:
            p.grad.fill(0.0)