# main.py
import os, sys
import json
import random
from typing import Any, Dict, Tuple, Optional
import yaml
from PIL import Image
from IPython.display import display
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.backends import cudnn
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

# 프로젝트 모듈
from models.cnn import CNN                          # 예시: 네가 쓰는 모델 클래스
from dataloaders.MNIST_dataloader import get_mnist_dataloaders
from core.trainer import Trainer
from core.inference import Inference


# -----------------------
# 유틸리티
# -----------------------
def set_seed(seed: int) -> None:
    """random / numpy / torch 시드 고정 및 cudnn 설정."""
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_device(device_str: Optional[str] = None) -> torch.device:
    """'cpu' | 'cuda' | 'mps' 등 문자열에서 torch.device 생성."""
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    return device

def save_run_config(save_dir: str, cfg: Dict[str, Any]) -> None:
    """실험 설정을 JSON으로 save_dir/config.json에 저장."""
    pass


# -----------------------
# 데이터
# -----------------------
def build_dataloaders(
    dataset_root: str,
    dataset_name: str,
    batch_size: int,
    num_workers: int,
    seed: Optional[int] = None,
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """(train_loader, val_loader, test_loader) 반환."""
    if dataset_name == "mnist":
        return get_mnist_dataloaders(batch_size=batch_size, data_dir= dataset_root)
    else:
        raise ValueError(f"Undefined dataset name: {dataset_name}")


# -----------------------
# 모델 / 최적화 / 손실
# -----------------------
def build_model(params) -> nn.Module:
    """모델 인스턴스 생성 후 반환."""
    if params["name"] == "cnn":
        return CNN(params["in_channels"], params["out_channels"], params["conv_channels"], params["kernel_size"])
    else:
        raise ValueError(f"Undefined model class: {name}")

def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optimizer_name: str = "adam",
    betas: Tuple[float, float] = (0.9, 0.999),
    momentum: float = 0.9,
) -> optim.Optimizer:
    """Adam/SGD Optimizer 생성."""
    if optimizer_name == "adam":
        return torch.optim.Adam(
            params = model.parameters(),
            lr = lr,
            weight_decay = weight_decay,
            betas = betas
        )
    else:
        raise ValueError(f"Undefined optimizer class: {optimizer_name}")

def build_loss_fn(loss_name: str = "ce") -> nn.Module:
    """'ce', 'bce', 'mse' 등 문자열로 손실함수 선택."""
    if loss_name == "ce":
        return nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Undefined loss function class: {loss_name}")


# -----------------------
# 실행 루틴
# -----------------------
def run_train(args: argparse.Namespace, params) -> None:
    """학습 루틴: 로더/모델/옵티마이저/트레이너 구성 후 train."""
    model = build_model(params)
    optim = build_optimizer(model, args.lr, args.weight_decay)
    loss_fn = build_loss_fn(params["loss_name"])

    device = build_device()
    model = model.to(device)

    train_loader, val_loader, test_loader = build_dataloaders(
        dataset_root = params["dataset_root"],
        dataset_name = params["dataset_name"],
        batch_size = args.batch_size,
        num_workers = params["num_workers"],
    )

    trainer = Trainer(model, train_loader, optim, loss_fn, device, val_loader)
    trainer.train(num_epochs=args.epochs)
    trainer.visualize()

def run_infer(args: argparse.Namespace, params) -> None:
    """추론 루틴: Inference 엔진을 사용해 단일 또는 배치 추론."""
    model = build_model(params)
    loss_fn = build_loss_fn(params["loss_name"])

    device = build_device()
    model = model.to(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307, ), (0.3081, )) 
    ])

    train_loader, val_loader, test_loader = build_dataloaders(
        dataset_root = params["dataset_root"],
        dataset_name = params["dataset_name"],
        batch_size = args.batch_size,
        num_workers = params["num_workers"],
    )

    infer = Inference(
        model = model,
        loss_fn = loss_fn,
        device = device,
        ckpt_path = args.ckpt_path,
        ckpt_epoch = args.ckpt_epochs
    )
    if args.single_pred is None:
        acc, loss = infer.predict_batch(test_loader)
        print(f"Inference acc: {acc:.4f} / loss: {loss:.4f}")
    else:
        img = Image.open(args.single_pred).convert("L")
        x = transform(img)
        probs, pred = infer.predict_single(x, return_logits=True, with_softmax=True)
        print("probs: ", probs)
        print("pred: ", pred)
        if args.label is not None:
            print("label: ", args.label)
            display(img)
            return pred == args.label
        display(img)

    return 0


# -----------------------
# CLI
# -----------------------
def parse_args(params) -> argparse.Namespace:

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=["train", "infer"], required=True)
    parser.add_argument('--epochs', type=int, default=params["epochs"])
    parser.add_argument('--batch_size', type=int, default=params["batch_size"])
    parser.add_argument('--ckpt_epochs', type=int, default=params["ckpt_epochs"])
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--lr', type=float, default=params["lr"])
    parser.add_argument('--weight_decay', type=float, default=params["weight_decay"])
    parser.add_argument('--single_pred', type=str, default=None)
    parser.add_argument('--label', type=int, default=None)
    return parser.parse_args()

def load_yaml_configs(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main() -> None:
    """args.mode에 따라 train 또는 infer로 분기."""
    params = load_yaml_configs("../configs/cnn_params.yaml")
    args = parse_args(params)
    if args.mode == "train":
        run_train(args, params)
    elif args.mode == "infer":
        return run_infer(args, params)
    else:
        raise ValueError(f"Undefined routine mode: {args.mode}")



if __name__ == "__main__":
    main()
