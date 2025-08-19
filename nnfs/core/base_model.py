import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseModel(nn.Module, ABC):
    def __init__(self):
        pass

    @abstractmethod
    def forward(self, x):
        pass

    def backward(self, loss):
        # Optional: override if needed
        loss.backward()

    def update(self, optimizer):
        # Optional: override if needed
        optimizer.step()