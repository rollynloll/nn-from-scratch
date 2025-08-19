# core/inference.py
from typing import Any, Dict, List, Tuple, Optional, Callable, Iterable

import os
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Inference:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        loss_fn: Optional[nn.Module] = None,
        ckpt_dir: str = "../checkpoints",
        ckpt_epoch: Optional[int] = None,   # None이면 ckpt_path를 반드시 제공
        ckpt_path: Optional[str] = None,
        use_amp: bool = False,
        strict: bool = True,
        map_location: Optional[str] = None,
        file_ext: str = ".ckpt",            # 저장 확장자 컨벤션 (.ckpt / .pth 등)
    ):
        self.model = model
        self.device = device
        self.loss_fn = loss_fn
        self.use_amp = use_amp
        self.ckpt_dir = ckpt_dir
        self.strict = strict
        self.map_location = map_location
        self.file_ext = file_ext

        self.load_checkpoint(ckpt_dir=ckpt_dir, ckpt_epoch=ckpt_epoch, ckpt_path=ckpt_path)

    def _resolve_ckpt_path(self, ckpt_dir: str, ckpt_epoch: Optional[int], ckpt_path: Optional[str]) -> str:
        if ckpt_path is not None:
            return ckpt_path
        assert ckpt_epoch is not None, "ckpt_epoch 또는 ckpt_path 중 하나는 반드시 지정해야 합니다."

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_name = getattr(self.model, "name", self.model.__class__.__name__)
        model_dir = os.path.join(base_dir, ckpt_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)

        filename = f"epoch_{ckpt_epoch}{self.file_ext}"
        return os.path.join(model_dir, filename)

    def load_checkpoint(self, ckpt_dir: str, ckpt_epoch: Optional[int], ckpt_path: Optional[str] = None) -> None:
        path = self._resolve_ckpt_path(ckpt_dir, ckpt_epoch, ckpt_path)
        state = torch.load(path, map_location=self.map_location or self.device)
        self.model.load_state_dict(state, strict=self.strict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_single(
        self,
        x: torch.Tensor,
        return_logits: bool = False,
        with_softmax: bool = False,
    ):
        # [C,H,W] -> [1,C,H,W]
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(self.device)

        if self.use_amp:
            with torch.autocast(device_type=self.device.type, enabled=True):
                logits = self.model(x)
        else:
            logits = self.model(x)

        # logits: [1, num_classes]
        if with_softmax:
            out = torch.softmax(logits, dim=1)
        else:
            out = logits

        pred = torch.argmax(out, dim=1)  # [1]
        pred_item = pred.item()

        if return_logits:
            return out, pred_item
        return pred_item

    @torch.no_grad()
    def predict_batch(
        self,
        loader: DataLoader,
    ) -> Tuple[float, float]:
        """테스트셋 전체에 대해 (accuracy, avg_loss) 반환. loss_fn이 없으면 loss=nan."""
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_x, batch_y in tqdm(loader, desc="Inference", leave=False):
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            if self.use_amp:
                with torch.autocast(device_type=self.device.type, enabled=True):
                    logits = self.model(batch_x)
            else:
                logits = self.model(batch_x)

            corrects, loss = self.evaluate(logits, batch_y)
            total_correct += corrects
            total_samples += batch_x.size(0)
            if not np.isnan(loss):
                total_loss += loss * batch_x.size(0)

        acc = total_correct / max(1, total_samples)
        avg_loss = (total_loss / total_samples) if (self.loss_fn is not None and total_samples > 0) else float("nan")
        return acc, avg_loss

    @torch.no_grad()
    def evaluate(self, logits: torch.Tensor, batch_y: torch.Tensor) -> Tuple[int, float]:
        """하나의 배치에 대해 (정답수, 배치평균 로스) 반환. loss_fn이 없으면 loss=nan."""
        pred = torch.argmax(logits, dim=1)
        corrects = (pred == batch_y).sum().item()

        if self.loss_fn is None:
            return corrects, float("nan")

        loss = self.loss_fn(logits, batch_y).item()
        return corrects, loss
