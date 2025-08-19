import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_iris_data(test_size = 0.2, seed = 42):
    data = load_iris()
    X = data.data
    y = data.target

    # Normalization (mean=0, std=1)
    scalar = StandardScaler()
    X = scalar.fit_transform(X)

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return X_train, X_test, y_train, y_test

class IrisDataLoader:
    def __init__(self, X, y, batch_size=32, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = X.shape[0]
        self._reset()

    def _reset(self):
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current_idx = 0

    def __iter__(self):
        self._reset()
        return self

    def __next__(self):
        if self.current_idx >= self.num_samples:
            raise StopIteration

        idx = self.indices[self.current_idx : self.current_idx + self.batch_size]
        batch_X = self.X[idx]
        batch_y = self.y[idx]
        self.current_idx += self.batch_size
        return batch_X, batch_y