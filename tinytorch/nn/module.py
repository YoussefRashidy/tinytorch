import numpy as np 


class Parameter:
    def __init__(self, data):
        self.data = data
        self.grad = np.zeros_like(data)
        

class Module:
    """Base class for every layer, activation, loss-free building block, and container."""

    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True
        
    def forward(self, *input):
        raise NotImplementedError
    
    def backward(self, *gradwrtoutput):
        raise NotImplementedError
    
    def named_parameters(self,prefix: str = ''):
        """Returns an iterator over module parameters, yielding both the name of the parameter as well as the parameter itself."""
        for name , param in self._parameters.items():
            yield prefix + name, param
        for name , module in self._modules.items():
            yield from module.named_parameters(prefix=prefix + name + '.')
            
    def parameters(self,prefix: str = ''):
        for _, p in self.named_parameters(prefix=prefix):
            yield p
            
    def __call__(self, *input):
        return self.forward(*input)
    
    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)
        
    def zero_grad(self):
        for p in self.parameters():
            p.grad[...] = 0

    def state_dict(self):
        return {k: p.data.copy() for k, p in self.named_parameters()}
    
    def load_state_dict(self, state):
        for k, p in self.named_parameters():
            p.data[...] = state[k]
            
    def train(self, mode=True):
        self.training = mode
        for m in self._modules.values():
            m.train(mode)
        return self
    
    def eval(self):
        return self.train(False)