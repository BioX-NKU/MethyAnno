import dataclasses
from typing import List

@dataclasses.dataclass
class MethyAnnoConfig:
    """
    Hyperparameter configurations for the MethyAnno model.
    """
    # 1. Random Seed
    seed: int = 123
    
    # 2. Network Architecture & Dimensions
    subspace_dim: int = 8
    hidden_dim: int = 256
    dropout_rate: float = 0.6
    
    # 3. Training Hyperparameters
    batch_size: int = 64
    epochs: int = 70
    lr: float = 0.001
    weight_decay: float = 0.0001
    gamma: float = 0.95
    
    # 4. Loss Function Weights & Temperatures
    alpha: float = 1.0
    prototype_temperature: float = 0.5
    sup_temperature: float = 0.8
    lambda_proto_contra: float = 0.1
    lambda_ortho: float = 0.1
    lambda_sup_contra: float = 0.8
        
    # 5. Novel prediction and interpretation
    is_calculate_metric: bool = False
    is_discover_novel_type: bool = False
    is_interpret_model: bool = False
        
    # 6. Output path
    output_dir: str = None
    
    # 7. Data specific configurations
    bin_foldname: List[str] = dataclasses.field(default_factory=lambda: [None, '10X'])

    def update(self, **kwargs):
        """Update configurations via keyword arguments."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise KeyError(f"Invalid configuration key: {key}")