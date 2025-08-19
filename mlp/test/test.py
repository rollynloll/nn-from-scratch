import numpy as np
from nnfs.mlp.models.mlp import MLP
from nnfs.mlp.utils.loss import CrossEntropyLoss

np.random.seed(42)
x = np.random.randn(4, 5) # (batch size, input dim)
y = np.array([0,2,1,3]) # (batch size, )

model = MLP([5, 10, 4]) # input dim = 5, hidden dim = 10, output dim = 4
loss_fn = CrossEntropyLoss()

for idx in range(20):

    # Forward process
    logits = model.forward(x)

    # Loss 계산
    loss = loss_fn.forward(logits, y)
    print(idx, "th trial loss: ", loss.mean())

    # Backward process
    grad = loss_fn.backward()
    model.backward(grad)

    #Update
    model.update(lr=0.05)

print(logits)
print(y)

