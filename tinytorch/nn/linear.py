import numpy as np
from .module import Module, Parameter

class Linear(Module):
    """Z = W @ X + b.   X: (fan_in, N)   W: (fan_out, fan_in)   b: (fan_out, 1)"""

    def __init__(self , fan_in , fan_out):
        super().__init__()
        # He initialization: variance 2/fan_in, suited to ReLU-family activations (override with cutom initializer object) 
        self.W = Parameter(np.random.randn(fan_out,fan_in) * np.sqrt(2/fan_in))
        self.b = Parameter(np.zeros((fan_out,1)))
        self.X = None
        
    def forward(self, X):
        self.X = X
        return self.W.data @ X + self.b.data
    
    def backward(self, dZ): 
        self.W.grad += dZ @ self.X.T 
        self.b.grad += np.sum(dZ, axis=1,keepdims=True)
        return self.W.data.T @ dZ