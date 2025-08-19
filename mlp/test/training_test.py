import numpy as np
from ..models.mlp import MLP
from ..utils.loss import CrossEntropyLoss
from ..dataloader.dataloader_iris import *
from ..training.training import Trainer

# 1. HyperParameters
layer_dims = [4, 16, 16, 3]
lr = 0.01
epochs = 50
batch_size = 16
checkpoint_path = '../checkpoints'

# 2. Learning Model, Loss Function
print("Learning Model, Loss Function Loading...")
model = MLP(layer_dims)
loss_fn = CrossEntropyLoss()
print("success")

# 3. DataLoader
print("Iris DataLoader Loading...")
train_X, test_X, train_y, test_y = load_iris_data()
train_loader = IrisDataLoader(train_X, train_y)
val_loader = IrisDataLoader(test_X, test_y)
print("success")

# 4. Training
trainer = Trainer(model, loss_fn, lr, train_loader, val_loader, epochs)
trainer.train()
trainer.visualize()
