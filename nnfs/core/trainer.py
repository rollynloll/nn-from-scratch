import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import os
import pickle
import matplotlib.pyplot as plt

class Trainer:
    def __init__(self, model, train_dataloader, optimizer, loss_fn, device, val_dataloader=None):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device

        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

    def train(self, num_epochs):
        self.epochs = num_epochs
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt_dir = os.path.join(base_dir, "../checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        for idx in range(1, num_epochs+1):
            print(idx,"th epoch training")
            loss = self._train_one_epoch()
            self.train_losses.append(loss)
        
            if self.val_dataloader is not None:
                val_acc, val_loss = self._evaluate(self.val_dataloader)
                self.val_accuracies.append(val_acc)
                self.val_losses.append(val_loss)
                print(f"Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")

            # 🔽 10 에폭마다 체크포인트 저장
            if idx % 10 == 0:
                ckpt_model_dir = os.path.join(ckpt_dir, self.model.name)
                os.makedirs(ckpt_model_dir, exist_ok=True)
                ckpt_path = os.path.join(ckpt_model_dir, f"epoch_{idx}.ckpt")

                self.save_checkpoint(ckpt_path)
                print(f"✅ Saved checkpoint: {ckpt_path}")


    def _train_one_epoch(self):
        self.model.train()
        total_loss = 0.0
        total_sample = 0

        for batch_x, batch_y in tqdm(self.train_dataloader, desc="Training", leave=False):
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            self.optimizer.zero_grad()

            logits = self.model(batch_x)
            loss = self.loss_fn(logits, batch_y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * batch_y.size(0)
            total_sample += batch_y.size(0)

        return total_loss / total_sample
    
    @torch.no_grad()
    def _evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0
        correct_count = 0
        samples_count = 0

        for batch_x, batch_y in tqdm(dataloader, desc="validating", leave=False):
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            logits = self.model(batch_x)
            loss = self.loss_fn(logits, batch_y)

            total_loss += loss.item() * batch_y.size(0)
            pred = torch.argmax(logits, dim=1)
            correct_count += (pred == batch_y).sum().item()
            samples_count += batch_y.size(0)

        avg_loss = total_loss / samples_count
        avg_acc = correct_count / samples_count
        return avg_acc, avg_loss
    
    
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
        torch.save(self.model.state_dict(), path)
