
from dataclasses import dataclass, field
from pathlib import Path

from common.runtime import ALLOW_TF32, DETERMINISTIC, DEFAULT_SEED
from .polyploid_models import PolyploidModelConfig


def _default_data_root() -> str:
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in (
        repo_root.parent / "data",
        repo_root.parent / "generate_data",
        repo_root / "data",
        repo_root / "generate_data",
    ):
        if candidate.is_dir():
            return str(candidate)
    return str(repo_root.parent / "data")


# ============================================================================
# Data Loading Configuration
# ============================================================================

@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    data_root: str = field(default_factory=_default_data_root)
    haplotype_prefix: str = "4_potato30_iter"
    haplotype_count: int = 5
    min_overlap: int = 2
    corr_threshold: float = 0.0
    min_read_covered_snps: int = 2


# ============================================================================
# Graph Building Configuration
# ============================================================================

@dataclass
class GraphConfig:
    """Read overlap graph building configuration."""
    node_order_mode: str = "degree" 
    degree_first_prob: float = 0.6  # Used in hybrid mode: 60% degree + 40% random

# ============================================================================
# Reward Configuration
# ============================================================================

@dataclass
class RewardConfig:
    """RL reward shaping configuration."""
    local_corr_reward_coef: float = 1.0
    consensus_delta_reward_coef: float = 1.5
    likelihood_reward_coef: float = 0.2
    ambiguity_temperature: float = 1.0

    estimated_error_min: float = 1e-4
    estimated_error_max: float = 0.01
    estimated_error_default: float = 1e-3

@dataclass
class TemperatureConfig:
    """Temperature annealing for exploration."""
    enable_temperature: bool = True
    temperature_start: float = 2.2
    temperature_end: float = 0.5
    adaptive_boost_factor: float = 1.5  # Adaptive entropy boost multiplier
    adaptive_entropy_threshold: float = 0.15  # Entropy ratio threshold for boost


# ============================================================================
# Per-node Embedding Configuration
# ============================================================================

@dataclass
class EmbedConfig:
    """Per-node embedding configuration."""
    embed_dim: int = field(default_factory=lambda: PolyploidModelConfig().embed_dim)
    hidden_dim: int = field(default_factory=lambda: PolyploidModelConfig().hidden_dim)


# ============================================================================
# PPO Algorithm Configuration
# ============================================================================

@dataclass
class PPOConfig:
    """Proximal Policy Optimization algorithm configuration."""
    ppo_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.06
    entropy_coef_end: float = 0.001
    value_coef: float = 0.5
    actor_lr: float = 4e-4
    critic_lr: float = 4e-4
    critic_huber_beta: float = 1.0
    max_grad_norm: float = 1.0
    rl_algo: str = "ppo"


# ============================================================================
# Iterated Local Search Configuration
# ============================================================================

@dataclass
class ILSConfig:
    """Iterated Local Search post-hoc MEC refinement."""
    enable_ils: bool = True
    local_passes: int = 2
    local_tabu_epochs: int = 3
    kick_ratio: float = 0.08
    ils_max_iters: int = 3


# ============================================================================
# Training Configuration
# ============================================================================

@dataclass
class TrainConfig:
    """Main training configuration."""
    device: str = "cuda:0"
    num_hap: int = 4
    epochs: int = 600
    output_dir: str = "outputs_polyploid_rl"
    seed: int = DEFAULT_SEED

    use_torch_compile: bool = True
    use_prob_guidance: bool = True

    data: DataConfig = None
    graph: GraphConfig = None
    reward: RewardConfig = None
    temperature: TemperatureConfig = None
    embed: EmbedConfig = None
    ppo: PPOConfig = None
    ils: ILSConfig = None

    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.graph is None:
            self.graph = GraphConfig()
        if self.reward is None:
            self.reward = RewardConfig()
        if self.temperature is None:
            self.temperature = TemperatureConfig()
        if self.embed is None:
            self.embed = EmbedConfig()
        if self.ppo is None:
            self.ppo = PPOConfig()
        if self.ils is None:
            self.ils = ILSConfig()


# ============================================================================
# Default Configuration Instance
# ============================================================================

DEFAULT_CONFIG = TrainConfig()
