"""Training loss functions (Section 3.6, Eqs. 18–19) and EDL Dirichlet loss."""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ExperimentConfig

_BCE = nn.BCEWithLogitsLoss()
_PUA_CACHE: Dict[Tuple[float, float, float], "PUALoss"] = {}


class PUALoss(nn.Module):
    """Performance-Uncertainty Awareness (PUA) loss (Eq. 18): beta-NLL weighted Gaussian NLL in logit space.

    Targets smoothed label logits t = +/- logit(1 - eps) (~ +/- 3.66 for eps=0.025)
    with sigma = (y_r + r_floor) / 1.96 and stop-gradient variance weighting sg[sigma^(2*beta_nll)].
    """

    def __init__(self, label_smoothing: float = 0.025, r_floor: float = 0.1, beta_nll: float = 0.5) -> None:
        super().__init__()
        self.t_pos = math.log((1.0 - label_smoothing) / label_smoothing)
        self.r_floor = r_floor
        self.beta_nll = beta_nll

    def forward(
        self,
        logit: torch.Tensor,
        radius: torch.Tensor,
        y: torch.Tensor,
        decoupled: bool = False,
    ) -> torch.Tensor:
        t = (2.0 * y.view(-1, 1).float() - 1.0) * self.t_pos
        if decoupled:
            z = logit.detach()
            logit = torch.where(t > 0, torch.minimum(z, t), torch.maximum(z, t))
        sigma = (radius + self.r_floor) / 1.96
        var = sigma**2
        nll = 0.5 * (torch.log(var) + (logit - t) ** 2 / var)
        if self.beta_nll > 0:
            nll = nll * (var.detach() ** self.beta_nll)
        return nll.mean()


def get_pua(model_cfg: Dict[str, object]) -> PUALoss:
    key = (
        float(model_cfg["label_smoothing"]),
        float(model_cfg["pua_r_floor"]),
        float(model_cfg["pua_beta_nll"]),
    )
    if key not in _PUA_CACHE:
        _PUA_CACHE[key] = PUALoss(*key)
    return _PUA_CACHE[key]


def edl_loss(evidence: torch.Tensor, labels: torch.Tensor, kl_coef: float) -> torch.Tensor:
    """Evidential Deep Learning MSE + annealed Dirichlet KL loss (Sensoy et al., 2018)."""
    y = F.one_hot(labels.long(), 2).float()
    alpha = evidence + 1.0
    S = alpha.sum(-1, keepdim=True)
    p = alpha / S
    mse = ((y - p) ** 2 + p * (1.0 - p) / (S + 1.0)).sum(-1)
    a_t = y + (1.0 - y) * alpha
    S_t = a_t.sum(-1, keepdim=True)
    kl = (
        torch.lgamma(S_t).squeeze(-1)
        - math.lgamma(2.0)
        - torch.lgamma(a_t).sum(-1)
        + ((a_t - 1.0) * (torch.digamma(a_t) - torch.digamma(S_t))).sum(-1)
    )
    return (mse + kl_coef * kl).mean()


def alpha_at_step(model_cfg: Dict[str, object], global_step: int, total_steps: int) -> float:
    """Linear decay schedule for dual-stream mixing weight alpha(t): 1.0 -> 0.5 (Eq. 19)."""
    if model_cfg.get("alpha_strategy", "linear") == "fixed":
        return 0.5
    return 1.0 - 0.5 * (global_step / max(1, total_steps - 1))


def compute_loss(
    kind: str,
    model: nn.Module,
    ids: torch.Tensor,
    mask: torch.Tensor,
    y: torch.Tensor,
    epoch: int,
    exp_cfg: ExperimentConfig,
    model_cfg: Dict[str, object],
    global_step: int = 0,
    total_steps: int = 1,
) -> torch.Tensor:
    """Unified loss dispatcher for CR-IT2-Former and all baseline models (loss computed in FP32)."""
    dev_type = ids.device.type
    if kind in ("vanilla", "t1", "it2"):
        ls = exp_cfg.label_smoothing
        y_s = y * (1.0 - 2.0 * ls) + ls
        return _BCE(model(ids, mask).float(), y_s.unsqueeze(1))

    if kind == "edl":
        ev = model(ids, mask)
        with torch.autocast(device_type=dev_type, enabled=False):
            return edl_loss(ev.float(), y, kl_coef=min(1.0, (epoch + 1) / exp_cfg.epochs))

    if kind == "cr":
        logit, radius = model(ids, mask)
        with torch.autocast(device_type=dev_type, enabled=False):
            logit, radius = logit.float(), radius.float()
            ls = float(model_cfg["label_smoothing"])
            y_s = (y * (1.0 - 2.0 * ls) + ls).unsqueeze(1)
            bce = _BCE(logit, y_s)
            reg = float(model_cfg["radius_reg_beta"]) * torch.mean(radius**2)
            if not model_cfg.get("use_pua", True):
                return bce + reg
            a = alpha_at_step(model_cfg, global_step, total_steps)
            pua = get_pua(model_cfg)(logit, radius, y, bool(model_cfg.get("pua_decoupled", False)))
            return a * bce + (1.0 - a) * pua + reg

    raise ValueError(f"Unknown model kind: {kind}")
