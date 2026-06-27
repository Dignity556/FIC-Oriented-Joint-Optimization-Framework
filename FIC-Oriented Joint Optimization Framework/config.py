import os
from dataclasses import dataclass, field


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class PathConfig:
    base_dir: str = BASE_DIR
    supply_chain: str = field(default_factory=lambda: os.path.join(BASE_DIR, "bmw_supply_chain_transactions.csv"))
    reputation: str = field(default_factory=lambda: os.path.join(BASE_DIR, "bmw_reputation_data.csv"))
    incentive: str = field(default_factory=lambda: os.path.join(BASE_DIR, "bmw_incentive_data.csv"))
    performance: str = field(default_factory=lambda: os.path.join(BASE_DIR, "bmw_performance_data.csv"))
    consensus: str = field(default_factory=lambda: os.path.join(BASE_DIR, "bmw_consensus_data.csv"))
    checkpoint_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "checkpoints"))
    log_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "logs"))
    vis_dir: str = field(default_factory=lambda: os.path.join(BASE_DIR, "visualizations"))


@dataclass
class ModelConfig:
    hidden_channels: int = 256
    out_channels: int = 128
    num_heads: int = 4
    num_layers: int = 2
    encoder_dropout: float = 0.2

    gen_hidden_dim: int = 256
    gen_num_heads: int = 8
    gen_num_layers: int = 3
    max_seq_len: int = 5
    num_types: int = 3
    num_targets: int = 0
    num_amplitudes: int = 5
    gen_dropout: float = 0.1

    eval_hidden_dim: int = 256
    eval_dropout: float = 0.1

    lambda_reg: float = 0.1
    w_F: float = 0.4
    w_I: float = 0.3
    w_C: float = 0.3


@dataclass
class TrainingConfig:
    pretrain_epochs: int = 20
    pretrain_batch_size: int = 16
    pretrain_lr: float = 1e-4
    pretrain_gen_epochs: int = 5
    pretrain_gen_episodes: int = 8
    pretrain_gen_lr: float = 1e-4

    gen_epochs: int = 20
    episodes_per_epoch: int = 8
    gen_lr: float = 1e-4

    joint_epochs: int = 20
    joint_episodes_per_epoch: int = 8
    joint_lr_gen: float = 1e-4
    joint_lr_eval: float = 1e-4

    self_train_interval: int = 20
    self_train_epochs: int = 5


@dataclass
class AutomationConfig:
    tx_interval: int = 500
    warmup_transactions: int = 200
    candidates_per_cycle: int = 5
    automation_cycles: int = 5
    shortlist_size: int = 3
    llm_votes: int = 1
    use_llm_semantic_calibration: bool = True
    llm_verify_connection: bool = False


@dataclass
class ExperimentConfig:
    dataset_seed: int = 20260504


@dataclass
class DeviceConfig:
    use_cuda: bool = True
    cuda_device: int = 0

    @property
    def device(self):
        import torch

        if self.use_cuda and torch.cuda.is_available():
            return torch.device(f"cuda:{self.cuda_device}")
        return torch.device("cpu")


class Config:
    def __init__(self):
        self.path = PathConfig()
        self.model = ModelConfig()
        self.model.num_targets = 64
        self.train = TrainingConfig()
        self.automation = AutomationConfig()
        self.experiment = ExperimentConfig()
        self.device = DeviceConfig()

    def ensure_dirs(self):
        os.makedirs(self.path.checkpoint_dir, exist_ok=True)
        os.makedirs(self.path.log_dir, exist_ok=True)
        os.makedirs(self.path.vis_dir, exist_ok=True)


config = Config()
