"""Central configuration for CR-IT2-Former experiments (Section 4.1.4 of the manuscript)."""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class ExperimentConfig:
    """All experimental, architectural, and filesystem settings."""

    # Model / version tags
    # Paper default uses CR_TAG='v3' with pua_decoupled=False (Eq. 18) and radius_temperature (Eq. 20).
    # Set run_pilot=True and cr_tag='v4' with pua_decoupled=True to compare decoupled PUA against v3 on validation.
    cr_tag: str = "v3"
    cr_tag_prev: str = "v3"
    run_pilot: bool = False
    pilot_datasets: List[str] = field(default_factory=lambda: ["AirlineTwitter", "Sentiment140", "Amazon"])

    # Core backbone & training hyperparameters
    backbone: str = "microsoft/deberta-v3-base"
    max_len: int = 128
    batch_size: int = 32
    lr: float = 2e-5
    cr_head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = 2
    max_samples: int = 200_000

    # CR-IT2-Former architectural & PUA defaults
    n_cr_layers: int = 2
    n_heads: int = 12
    adapter_act: str = "softplus"
    radius_adapter: bool = True
    init_bias: float = -6.0
    entropy_coef: float = 1e-3
    learnable_gate: bool = True
    use_pua: bool = True
    alpha_strategy: str = "linear"
    radius_reg_beta: float = 0.15
    label_smoothing: float = 0.025
    pua_r_floor: float = 0.1
    pua_beta_nll: float = 0.5
    pua_decoupled: bool = False

    # Seeds & dataset scope
    datasets: List[str] = field(default_factory=lambda: ["Amazon", "AirlineTwitter", "Sentiment140", "T4SA"])
    seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    de_extra_seeds: List[int] = field(default_factory=lambda: [45, 46])
    ablation_seeds: List[int] = field(default_factory=lambda: [42, 43, 44])
    backbone_seeds: List[int] = field(default_factory=lambda: [42])
    sensitivity_seeds: List[int] = field(default_factory=lambda: [42])
    ablation_datasets: Optional[List[str]] = None
    backbone_datasets: Optional[List[str]] = None
    sensitivity_dataset: str = "Sentiment140"
    extra_backbones: List[str] = field(default_factory=lambda: ["roberta-base", "bert-base-uncased"])

    # Uncertainty, calibration & evaluation settings
    mc_samples: int = 10
    ensemble_size: int = 5
    ece_bins: int = 15
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    noise_max_samples: int = 5000
    ood_max_samples: int = 5000
    stage_max_samples: int = 2000
    bootstrap_iters: int = 1000
    predictive_rule: Optional[str] = None  # None -> auto-selected by 2-fold CV on validation

    # Fuzzy baseline settings (Table 5)
    fuzzy_input_dim: int = 16
    fuzzy_num_mf: int = 3
    fuzzy_num_rules: int = 32
    ekm_max_iters: int = 10

    # Efficiency benchmark settings (Table 15)
    eff_train_warmup: int = 30
    eff_train_steps: int = 1000
    eff_infer_warmup: int = 50
    eff_infer_batch: int = 500

    # Data sources
    t4sa_dirs: List[str] = field(default_factory=lambda: ["data/T4SA", "/kaggle/input/t4sa-dataset"])
    t4sa_kaggle_slug: str = "sandeepkumarkushwaha/t4sa-dataset"

    # Stage switches
    smoke_test_only: bool = False
    run_efficiency: bool = False
    run_main: bool = True
    run_ablation: bool = True
    run_backbones: bool = True
    run_sensitivity: bool = True
    run_robustness: bool = True
    run_report: bool = True

    # Base directory (resolved at runtime)
    base_dir: str = field(default_factory=lambda: os.path.abspath(os.getcwd()))

    # Runtime device (populated by init_paths_and_runtime)
    device: torch.device = field(default_factory=lambda: torch.device("cuda:0" if torch.cuda.is_available() else "cpu"), repr=False)

    @property
    def de_seeds(self) -> List[int]:
        return (self.seeds + self.de_extra_seeds)[: self.ensemble_size]

    @property
    def data_dir(self) -> str:
        return os.path.join(self.base_dir, "data")

    @property
    def out_dir(self) -> str:
        return os.path.join(self.base_dir, "results")

    @property
    def run_dir(self) -> str:
        return os.path.join(self.out_dir, "runs")

    @property
    def ckpt_dir(self) -> str:
        return os.path.join(self.out_dir, "checkpoints")

    @property
    def fig_dir(self) -> str:
        return os.path.join(self.out_dir, "figures")

    @property
    def tab_dir(self) -> str:
        return os.path.join(self.out_dir, "tables")

    @property
    def cache_dir(self) -> str:
        return os.path.join(self.base_dir, "cache_tokenized")

    def cr_default_dict(self) -> Dict[str, object]:
        """Return CR-IT2-Former hyperparameter dictionary matching CRIT2Former.__init__."""
        return {
            "backbone": self.backbone,
            "n_cr_layers": self.n_cr_layers,
            "n_heads": self.n_heads,
            "adapter_act": self.adapter_act,
            "radius_adapter": self.radius_adapter,
            "init_bias": self.init_bias,
            "entropy_coef": self.entropy_coef,
            "learnable_gate": self.learnable_gate,
            "use_pua": self.use_pua,
            "alpha_strategy": self.alpha_strategy,
            "radius_reg_beta": self.radius_reg_beta,
            "label_smoothing": self.label_smoothing,
            "pua_r_floor": self.pua_r_floor,
            "pua_beta_nll": self.pua_beta_nll,
            "pua_decoupled": self.pua_decoupled,
        }

    def ensure_dirs(self) -> None:
        """Create all required output and cache directories."""
        for d in (
            self.data_dir,
            self.out_dir,
            self.run_dir,
            self.ckpt_dir,
            self.fig_dir,
            self.tab_dir,
            self.cache_dir,
            os.path.join(self.data_dir, "T4SA"),
        ):
            os.makedirs(d, exist_ok=True)

    def save_snapshot(self, env_info: Dict[str, object]) -> str:
        """Save environment and configuration snapshot to results/environment_and_config.json."""
        self.ensure_dirs()
        cfg_dict = {k: v for k, v in asdict(self).items() if k != "device"}
        path = os.path.join(self.out_dir, "environment_and_config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"environment": env_info, "config": cfg_dict}, f, indent=2)
        return path
