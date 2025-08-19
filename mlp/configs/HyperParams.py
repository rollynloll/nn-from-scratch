from dataclasses import dataclass, field

@dataclass
class HyperParams:
    layer_dims: list = field(default_factory=lambda: [4, 16, 16, 3])
    lr: float = 0.01
    epochs: int = 50
    batch_size: int = 16