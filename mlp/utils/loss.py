import numpy as np

class CrossEntropyLoss:
    def forward(self, logits, targets):
        exp_y = np.exp(logits)
        soft_y = exp_y / np.sum(exp_y, axis = 1, keepdims = True)
        self.pred = soft_y
        
        correct_class_probs = soft_y[np.arange(logits.shape[0]), targets]
        CE_loss = -np.log(correct_class_probs)

        self.tar_idx = targets
        gt_y = np.zeros(logits.shape)
        gt_y[np.arange(logits.shape[0]), targets] = 1
        self.target = gt_y

        return CE_loss


    def backward(self):
        return self.pred - self.target
    
    def accuracy(self):
        softmax_indices = np.argmax(self.pred, axis = 1)
        correct_count = np.sum(softmax_indices == self.tar_idx)
        return correct_count