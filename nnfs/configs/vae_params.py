# configs/vae_params.py (예시 스키마; 여기서는 참고용 타입 정의만)
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

@dataclass
class EncoderParams:
    conv_spec: List[Dict[str, Any]]   # [{"out_ch":32,"k":4,"s":2,"p":1}, ...]
    hidden_dim: int = 256
    norm: Optional[str] = "bn"
    act: str = "relu"

@dataclass
class DecoderParams:
    deconv_spec: List[Dict[str, Any]] # [{"out_ch":32,"k":4,"s":2,"p":1}, ...] (마지막 out_ch는 무시/강제설정 가능)
    hidden_dim: int = 256
    norm: Optional[str] = "bn"
    act: str = "relu"
    out_act: str = "sigmoid"

@dataclass
class VAEParams:
    in_channels: int
    out_channels: int
    input_size: Tuple[int, int]       # (H, W)
    output_size: Tuple[int, int]      # (H, W)
    latent_dim: int
    encoder: EncoderParams
    decoder: DecoderParams
