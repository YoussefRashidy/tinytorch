from .module import Module
import numpy as np

class Loss(Module):
    """Base class. Subclasses implement forward(Z, Y) and _dZ()."""

    def __init__(self, model=None):
        super().__init__()
        self.model = model

    def _dZ(self):
        raise NotImplementedError

    def backward(self):
        dZ = self._dZ()
        if self.model is None:
            return dZ                 
        self.model.backward(dZ) 
        
    
class SoftmaxCrossEntropy(Loss):
    """Mean cross-entropy of softmax(Z) against integer labels. Z: logits (C, N)    Y: integer class labels (N,)"""
    def __init__(self, model = None):
        super().__init__(model)
        self.probs = None
        self.labels = None
        
    def forward(self , Z , Y):
        shifted = Z - Z.max(axis=0, keepdims=True)  # for numerical stability
        exp_scores = np.exp(shifted)
        log_probs = shifted - np.log(np.sum(exp_scores, axis=0, keepdims=True))
        probs = np.exp(log_probs)
        self.probs = probs
        self.labels = Y 
        return -np.mean(log_probs[Y,np.arange(Z.shape[1])])
    
    def _dZ(self):
        dZ = self.probs.copy()
        dZ[self.labels, np.arange(dZ.shape[1])] -= 1
        return dZ / dZ.shape[1] 
    
    @staticmethod
    def predict(Z):
        return Z.argmax(axis=0)
    
    
class MSELoss(Loss):
    """Mean squared error. Z, Y: (D, N), same shape, real-valued."""

    def __init__(self,model = None):
        super().__init__(model)
        self.diff = None

    def forward(self, Z, Y):
        self.diff = Z - Y
        return np.mean(self.diff ** 2)

    def _dZ(self):
        return 2.0 * self.diff / self.diff.size          


class BinaryCrossEntropy(Loss):
    """Sigmoid + binary cross-entropy, fused. Z: logits (D, N), Y: 0/1 floats, same shape."""

    def __init__(self,model = None ):
        super().__init__(model)
        self.P = None
        self.Y = None

    def forward(self, Z, Y):
        loss = np.maximum(Z, 0) - Z * Y + np.log1p(np.exp(-np.abs(Z)))
        self.P = np.exp(-np.logaddexp(0, -Z))            # sigmoid(Z) without overflow
        self.Y = Y
        return loss.mean()

    def _dZ(self):
        return (self.P - self.Y) / self.P.size

    @staticmethod
    def predict(Z, threshold=0.5):
        return (Z > 0).astype(int) if threshold == 0.5 else (1 / (1 + np.exp(-Z)) > threshold).astype(int)