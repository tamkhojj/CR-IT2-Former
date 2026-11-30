"""Baseline classifiers sharing the same Transformer backbone (Section 4.1.2 & Table 5).

Includes:
- VanillaClassifier (used for Deterministic, +TS, +VS, MC Dropout, and Deep Ensemble M=5)
- EDLClassifier (Evidential Deep Learning)
- T1FuzzyClassifier (Type-1 Fuzzy TSK adapter)
- IT2FuzzyClassifier (Interval Type-2 Fuzzy TSK adapter with batched GPU EKM type reduction)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class VanillaClassifier(nn.Module):
    """Standard deterministic Transformer classifier."""

    def __init__(self, backbone: str = "microsoft/deberta-v3-base") -> None:
        super().__init__()
        self.transformer = AutoModel.from_pretrained(backbone)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.transformer.config.hidden_size, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.transformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(self.dropout(h))


class EDLClassifier(nn.Module):
    """Evidential Deep Learning classifier outputting non-negative Dirichlet evidence."""

    def __init__(self, backbone: str = "microsoft/deberta-v3-base") -> None:
        super().__init__()
        self.transformer = AutoModel.from_pretrained(backbone)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.transformer.config.hidden_size, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.transformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return F.softplus(self.head(self.dropout(h)))


def ekm_endpoints(
    y: torch.Tensor, f_low: torch.Tensor, f_up: torch.Tensor, max_iters: int = 10
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched GPU Enhanced Karnik-Mendel (EKM) type reduction (Wu & Mendel, 2009)."""
    B, N = y.shape
    ys, order = torch.sort(y, dim=-1)
    fl = torch.gather(f_low, 1, order)
    fu = torch.gather(f_up, 1, order)
    z = y.new_zeros(B, 1)
    c_fuy = torch.cat([z, torch.cumsum(fu * ys, -1)], -1)
    c_fly = torch.cat([z, torch.cumsum(fl * ys, -1)], -1)
    c_fu = torch.cat([z, torch.cumsum(fu, -1)], -1)
    c_fl = torch.cat([z, torch.cumsum(fl, -1)], -1)

    def _eval(k: torch.Tensor, left: bool) -> torch.Tensor:
        g = lambda c: torch.gather(c, 1, k)
        if left:
            num = g(c_fuy) + (c_fly[:, -1:] - g(c_fly))
            den = g(c_fu) + (c_fl[:, -1:] - g(c_fl))
        else:
            num = g(c_fly) + (c_fuy[:, -1:] - g(c_fuy))
            den = g(c_fl) + (c_fu[:, -1:] - g(c_fu))
        return num / den.clamp_min(1e-12)

    out = []
    for left, init in ((True, round(N / 2.4)), (False, round(N / 1.7))):
        k = torch.full((B, 1), max(1, min(N - 1, init)), dtype=torch.long, device=y.device)
        for _ in range(max_iters):
            k_new = torch.searchsorted(
                ys.detach().contiguous(), _eval(k, left).detach().contiguous(), right=True
            ).clamp(1, N - 1)
            if torch.equal(k_new, k):
                break
            k = k_new
        out.append(_eval(k, left))
    return out[0], out[1]


class _FuzzyBase(nn.Module):
    """Shared Gaussian MF + 32-rule first-order TSK fuzzy base (Table 5)."""

    def __init__(
        self,
        interval: bool,
        backbone: str = "microsoft/deberta-v3-base",
        input_dim: int = 16,
        num_mf: int = 3,
        num_rules: int = 32,
        ekm_max_iters: int = 10,
    ) -> None:
        super().__init__()
        self.transformer = AutoModel.from_pretrained(backbone)
        self.ekm_max_iters = ekm_max_iters
        d = self.transformer.config.hidden_size
        p, M, R = input_dim, num_mf, num_rules
        self.proj = nn.Linear(d, p)
        self.dropout = nn.Dropout(0.1)
        self.centers = nn.Parameter(torch.linspace(-1.0, 1.0, M).repeat(p, 1))
        self.log_sigma = nn.Parameter(torch.full((p, M), math.log(0.6)))
        if interval:
            self.log_sigma_gap = nn.Parameter(torch.full((p, M), math.log(0.3)))
        g = torch.Generator().manual_seed(42)
        self.register_buffer("rule_mf_idx", torch.randint(0, M, (R, p), generator=g))
        self.conseq = nn.Linear(p, R)

    def _features(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.transformer(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return torch.tanh(self.proj(self.dropout(h)))

    def _log_firing(self, x: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
        logmu = -0.5 * ((x.unsqueeze(-1) - self.centers) / torch.exp(log_sigma)) ** 2
        idx = self.rule_mf_idx.t().unsqueeze(0).expand(x.size(0), -1, -1)
        return torch.gather(logmu, 2, idx).sum(1)


class T1FuzzyClassifier(_FuzzyBase):
    """Type-1 Fuzzy Adapter baseline."""

    def __init__(
        self,
        backbone: str = "microsoft/deberta-v3-base",
        input_dim: int = 16,
        num_mf: int = 3,
        num_rules: int = 32,
    ) -> None:
        super().__init__(False, backbone, input_dim, num_mf, num_rules)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feats = self._features(ids, mask)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            x = feats.float()
            w = torch.softmax(self._log_firing(x, self.log_sigma), -1)
            return (w * self.conseq(x)).sum(-1, keepdim=True)


class IT2FuzzyClassifier(_FuzzyBase):
    """Interval Type-2 Fuzzy Adapter baseline with EKM type reduction."""

    def __init__(
        self,
        backbone: str = "microsoft/deberta-v3-base",
        input_dim: int = 16,
        num_mf: int = 3,
        num_rules: int = 32,
        ekm_max_iters: int = 10,
    ) -> None:
        super().__init__(True, backbone, input_dim, num_mf, num_rules, ekm_max_iters)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feats = self._features(ids, mask)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            x = feats.float()
            s_low = self.log_sigma
            s_up = torch.log(torch.exp(self.log_sigma) + torch.exp(self.log_sigma_gap))
            ll, lu = self._log_firing(x, s_low), self._log_firing(x, s_up)
            shift = lu.max(-1, keepdim=True).values
            y_l, y_r = ekm_endpoints(
                self.conseq(x),
                torch.exp(ll - shift),
                torch.exp(lu - shift),
                max_iters=self.ekm_max_iters,
            )
            return 0.5 * (y_l + y_r)
