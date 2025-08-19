import pickle
import numpy as np

class Inference:
    def __init__(self, checkpoint_path):
        self.model = self.load_checkpoint (checkpoint_path)

    def load_checkpoint(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)

        return data
    
    def predict(self, X):
        logits = self.model.forward(X)
        probs = self._softmax(logits)
        preds = np.argmax(probs, axis=1)
        return preds, probs

    def _softmax(self, logits):
        exp_y = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_y / np.sum(exp_y, axis = 1, keepdims = True)
        