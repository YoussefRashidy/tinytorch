import numpy as np
from .module import Module, Parameter

class ReLU(Module):
    """ReLU activation function: f(x) = max(0,x)"""
    
    def __init__(self):
        super().__init__()
        self.X = None

    def forward(self, X):
        self.X = X
        return np.maximum(0, X)

    def backward(self, dZ):
        dX = dZ * (self.X > 0)
        return dX
    
class LeakyReLU(Module):
    """Leaky ReLU activation function: f(x) = x if x > 0 else alpha * x"""
    
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha
        
    def forward(self, X):
        self.X = X
        return np.where(X > 0 , X , self.alpha * X)
    
    def backward(self, dZ):
        return dZ * np.where(self.X > 0 , 1 , self.alpha)
         
    
class ELU(Module):
    """Exponential Linear Unit activation function: f(x) = x if x > 0 else alpha * (exp(x) - 1)"""
    
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.X = None
        self.output = None
        
    def forward(self, X):
        self.X = X
        z = np.minimum(X, 0)
        self.output = np.where(X > 0, X, self.alpha * np.expm1(z))
        return self.output

    def backward(self, dZ):
       return dZ * np.where(self.X > 0, 1,self.output + self.alpha)
        