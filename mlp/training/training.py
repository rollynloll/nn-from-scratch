import numpy as np
from tqdm import tqdm
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

class Trainer:
    def __init__(self, model, loss_fn, lr, train_loader, val_loader=None, epochs=10):
        self.model = model
        self.loss_fn = loss_fn
        self.lr = lr
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt_dir = os.path.join(base_dir, "../checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        for idx in range(self.epochs):
            print(idx,"th epoch training")
            loss = self._train_one_epoch()
            self.train_losses.append(loss)
        
            if self.val_loader is not None:
                val_acc, val_loss = self.evaluate(self.val_loader)
                self.val_accuracies.append(val_acc)
                self.val_losses.append(val_loss)

            # 🔽 10 에폭마다 체크포인트 저장
            if (idx + 1) % 10 == 0:
                ckpt_path = os.path.join(ckpt_dir, f"epoch_{idx+1}.pkl")
                self.save_checkpoint(ckpt_path)
                print(f"✅ Saved checkpoint: {ckpt_path}")
        

    def _train_one_epoch(self):
        total_loss = []
        for batch_x, batch_y in tqdm(self.train_loader, desc="Training", leave=False):
            logits = self.model.forward(batch_x)
            loss = self.loss_fn.forward(logits, batch_y)
            total_loss.extend(loss.tolist())

            grad = self.loss_fn.backward()
            self.model.backward(grad)
            self.model.update(self.lr)

        return np.mean(total_loss)

    def evaluate(self, loader):
        total_loss = list()
        total_acc = 0
        for batch_x, batch_y in loader:
            logits = self.model.forward(batch_x)
            loss = self.loss_fn.forward(logits, batch_y)

            total_acc = total_acc + self.loss_fn.accuracy()
            total_loss.extend(loss)

        total_acc = total_acc / loader.num_samples
        print(f"num_samples: {loader.num_samples} / accuracy: {total_acc:.4f} / loss: {np.mean(total_loss):.4f}")
        return total_acc, np.mean(total_loss) 
    
    def visualize(self):
        epochs = list(range(1, self.epochs + 1))

        plt.figure(figsize=(12, 5))

        # Loss 그래프
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses, label='Train Loss')
        plt.plot(epochs, self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Loss over Epochs')
        plt.legend()

        # Accuracy 그래프
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.val_accuracies, label='Val Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Validation Accuracy over Epochs')
        plt.legend()

        plt.tight_layout()
        plt.savefig('training_plot.png')  # 이미지로 저장

    def save_checkpoint(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)

    def load_checkpoint(self, path):
        with open(path, 'rb') as f:
            self.model = pickle.load(f)