from .module import Module, Parameter

class Sequential(Module):
    """A container module that chains together a sequence of modules."""
    
    def __init__(self , *modules):
        super().__init__()
        self.layers = list(modules)
        for i , module in enumerate(self.layers):
            self._modules[str(i)] = module
            
    def forward(self, X):
        for layer in self.layers:
            X = layer(X)
        return X
    
    def backward(self, dZ):
        for layer in reversed(self.layers):
            dZ = layer.backward(dZ)
        return dZ
    
    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        return self.layers[i]