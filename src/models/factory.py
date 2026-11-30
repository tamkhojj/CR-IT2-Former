"""Model instantiation factory and parameter counter."""

from typing import Dict, Optional

import torch.nn as nn
from transformers import AutoModel

from src.config import ExperimentConfig
from src.models.baselines import (
    EDLClassifier,
    IT2FuzzyClassifier,
    T1FuzzyClassifier,
    VanillaClassifier,
)
from src.models.cr_it2_former import CRIT2Former


def load_backbone(name: str) -> nn.Module:
    return AutoModel.from_pretrained(name)


def build_model(
    kind: str,
    exp_cfg: ExperimentConfig,
    backbone: Optional[str] = None,
    model_cfg: Optional[Dict[str, object]] = None,
) -> nn.Module:
    """Instantiate one of {'vanilla', 'edl', 't1', 'it2', 'cr'}."""
    bb = backbone or exp_cfg.backbone
    if kind == "vanilla":
        return VanillaClassifier(bb)
    if kind == "edl":
        return EDLClassifier(bb)
    if kind == "t1":
        return T1FuzzyClassifier(
            bb,
            input_dim=exp_cfg.fuzzy_input_dim,
            num_mf=exp_cfg.fuzzy_num_mf,
            num_rules=exp_cfg.fuzzy_num_rules,
        )
    if kind == "it2":
        return IT2FuzzyClassifier(
            bb,
            input_dim=exp_cfg.fuzzy_input_dim,
            num_mf=exp_cfg.fuzzy_num_mf,
            num_rules=exp_cfg.fuzzy_num_rules,
            ekm_max_iters=exp_cfg.ekm_max_iters,
        )
    if kind == "cr":
        merged = {**exp_cfg.cr_default_dict(), **(model_cfg or {}), "backbone": bb}
        return CRIT2Former(merged)
    raise ValueError(f"Unknown model kind: {kind}")


def count_params(model: nn.Module) -> int:
    """Return total number of trainable + frozen parameters."""
    return sum(p.numel() for p in model.parameters())
