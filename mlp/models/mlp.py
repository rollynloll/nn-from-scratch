import numpy as np
from nnfs.mlp.utils.activations import ReLU

class LinearLayer:
    def __init__(self, in_dim, out_dim):
        self.in_dim = in_dim
        self.out_dim = out_dim
        # He initialization
        self.W = np.random.randn(out_dim, in_dim) * np.sqrt(2 / in_dim)
        self.b = np.zeros(out_dim)

    def forward(self, x):
        self.x = x
        return x @ np.transpose(self.W) + self.b
    
    def backward(self, grad_output):
        self.dx = np.dot(grad_output, self.W)
        self.dW = np.transpose(grad_output) @ self.x
        self.db = np.sum(grad_output, axis=0)
        return self.dx
    
    def update(self, lr):
        self.W = self.W - lr * self.dW
        self.b = self.b - lr * self.db

class MLP:
    def __init__(self, layer_dims):
        self.layers = list()
        for index in range(len(layer_dims) -1):
            self.layers.append(LinearLayer(layer_dims[index], layer_dims[index+1]))
        self.activations = [ReLU() for _ in range(len(layer_dims) -2)]

    def forward(self, x):
        out = x
        self.intermediate = [x]
        for index in range(len(self.layers)-1):
            out = self.layers[index].forward(out)
            out = self.activations[index].forward(out)
            self.intermediate.append(out)
        out = self.layers[-1].forward(out)
        self.intermediate.append(out)
        return out
    
    def backward(self, grad_loss):
        grad = grad_loss
        for index in reversed(range(1, len(self.layers))):
            grad = self.layers[index].backward(grad)
            grad = self.activations[index-1].backward(grad)
        grad = self.layers[0].backward(grad)
        return grad
    
    def update(self, lr):
        for layer in self.layers:
            layer.update(lr)

