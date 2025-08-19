# models/vae.py

from __future__ import annotations
from typing import Tuple, Optional, Dict, Any, List
import torch
import torch.nn as nn

# 외부 설정: configs/vae_params.py에 정의됨 (스키마만 참조)
from configs.vae_params import (
    VAEParams,        # dataclass: encoder, decoder, latent_dim, in_channels, out_channels, input_size 등
    EncoderParams,    # dataclass: conv_spec(list), hidden_dim, norm, act 등
    DecoderParams,    # dataclass: deconv_spec(list), hidden_dim, norm, act, out_act 등
)

__all__ = [
    "VAE", "Encoder", "Decoder",
    "make_conv_stack", "make_deconv_stack",
]

def _make_act(a: str) -> nn.Module:
        if a == "relu":
            return nn.ReLU(inplace=True)
        if a == "leaky_relu":
            return nn.LeakyReLU(negative_slope=0.2, inplace=True)
        if a == "gelu":
            return nn.GELU()
        if a == "silu":
            return nn.SiLU(inplace=True)
        if a == "sigmoid":
            return nn.Sigmoid()
        if a == "tanh":
            return nn.Tanh()
        raise ValueError(f"Undefined activation function: {a}")

def _make_norm(n: Optional[str], c: int) -> Optional[nn.Module]:
    if n is None:
        return None
    if n == "bn":
        return nn.BatchNorm2d(c)
    if n == "in":
        # InstanceNorm2d: 작은 배치에 안정적, 러닝 통계는 보통 끔
        return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)
    if n == "ln":
        # CNN에서 LayerNorm 대체로 많이 쓰는 방식: GroupNorm(num_groups=1)
        return nn.GroupNorm(num_groups=1, num_channels=c)
    raise ValueError(f"Undefined norm: {n}")

def make_conv_stack(
    in_channels: int,
    conv_spec: List[Dict[str, Any]],
    norm: Optional[str] = "bn",
    act: str = "relu"
) -> nn.Sequential:

    layers = []
    in_ch = in_channels
    bias = (norm is None)    

    for data in conv_spec:
        layer = nn.Conv2d(
            in_channels = in_ch,
            out_channels = data["out_channels"],
            kernel_size = data["k"],
            stride = data["s"],
            padding = data["p"],
            dilation = data["d"],
            bias = bias
        )
        layers.append(layer)
        if not bias:
            layers.append(_make_norm(norm, data["out_channels"]))
        
        layers.append(_make_act(act))
        in_ch = data["out_channels"]
    
    stack = nn.Sequential(*layers)
    return stack

def make_deconv_stack(
    in_channels: int,
    deconv_spec: List[Dict[str, Any]],
    norm: Optional[str] = "bn",
    act: str = "relu",
    out_act: str = "sigmoid"
) -> nn.Sequential:

    layers = []
    in_ch = in_channels
    bias = (norm is None)    

    for data in deconv_spec:
        layer = nn.ConvTranspose2d(
            in_channels = in_ch,
            out_channels = data["out_channels"],
            kernel_size = data["k"],
            stride = data["s"],
            padding = data["p"],
            dilation = data["d"],
            bias = bias
        )
        layers.append(layer)
        if not bias:
            layers.append(_make_norm(norm, data["out_channels"]))
        
        layers.append(_make_act(act))
        in_ch = data["out_channels"]

    layers = layers[:-2]
    layers.append(_make_act(out_act))
    
    stack = nn.Sequential(*layers)
    return stack

class Encoder(nn.Module):
    def __init__(
        self,
        enc_cfg: EncoderParams,
        in_channels: int,
        input_size: Tuple[int, int],
        latent_dim: int
    ):
        super().__init__()

        self.conv_stack = make_conv_stack(in_channels, enc_cfg.conv_spec, enc_cfg.norm, enc_cfg.act)
        x = torch.zeros((1, in_channels, input_size[0], input_size[1]))
        out_dim = self.output_feature_dim(x, self.conv_stack)
        self.flatten = nn.Flatten()
        self.linear_mu = nn.Linear(out_dim, latent_dim)
        self.linear_logvar = nn.Linear(out_dim, latent_dim)

    def output_feature_dim(self, x: torch.Tensor, block: nn.Sequential):
        with torch.no_grad():
            y = block(x)
            return y.shape[1]*y.shape[2]*y.shape[3]
    
    def forward(self, x: torch.Tensor):
        out = self.conv_stack(x)
        out = self.flatten(out)
        mu = self.linear_mu(out)
        logvar = self.linear_logvar(out)
        return mu, logvar

class Decoder(nn.Module):
    def __init__(
        self,
        dec_cfg: DecoderParams,
        out_channels: int,
        output_size: Tuple[int, int],
        latent_dim: int
    ):
        super().__init__()
        
        self.deconv_stack = make_deconv_stack()