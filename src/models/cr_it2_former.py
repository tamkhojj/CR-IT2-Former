"""CR-IT2-Former architecture (Section 3 of the manuscript).

Implements:
- CenterRadiusLinear (Eq. 7): midpoint-radius interval linear projection with dense gradients.
- RadiusPropagatingAttention (Eqs. 14–15): subtractive uncertainty attention penalty and entropy accumulation.
- CRBlock: residual connection and exact affine LayerNorm radius rescaling.
- CRIT2Former: backbone + Radius Adapter (Eq. 6) + L CRBlocks + Context-Aware Type Reduction (Eqs. 16–17).
"""

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class CenterRadiusLinear(nn.Module):
    """Differentiable Center-Radius linear layer (Eq. 7)."""

    def __init__(
        self,
        in_f: int,
        out_f: int,
        act: str = "softplus",
        wr_init: float = -12.0,
        br_init: float = -12.0,
        xavier_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.weight_c = nn.Linear(in_f, out_f)
        nn.init.xavier_uniform_(self.weight_c.weight, gain=xavier_gain)
        nn.init.zeros_(self.weight_c.bias)
        self.weight_r_param = nn.Parameter(torch.full((out_f, in_f), float(wr_init)))
        self.bias_r_param = nn.Parameter(torch.full((out_f,), float(br_init)))
        self.act = F.relu if act == "relu" else F.softplus

    def forward(self, x_c: torch.Tensor, x_r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        W_r = self.act(self.weight_r_param)
        b_r = self.act(self.bias_r_param)
        y_c = self.weight_c(x_c)
        y_r = (
            F.linear(x_r, self.weight_c.weight.abs())
            + F.linear(x_c.abs(), W_r)
            + F.linear(x_r, W_r)
            + b_r
        )
        return y_c, y_r


class RadiusPropagatingAttention(nn.Module):
    """Multi-head self-attention modulated by token uncertainty radii (Eqs. 14–15)."""

    def __init__(self, d: int, n_heads: int, act: str = "softplus", entropy_coef: float = 1e-3) -> None:
        super().__init__()
        self.h = n_heads
        self.dk = d // n_heads
        self.q = CenterRadiusLinear(d, d, act)
        self.k = CenterRadiusLinear(d, d, act)
        self.v = CenterRadiusLinear(d, d, act)
        self.o = CenterRadiusLinear(d, d, act, xavier_gain=0.02)
        self.gamma_param = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))
        self.entropy_coef = entropy_coef

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.dk).transpose(1, 2)

    def forward(
        self, h_c: torch.Tensor, h_r: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qc, qr = self.q(h_c, h_r)
        kc, kr = self.k(h_c, h_r)
        vc, vr = self.v(h_c, h_r)
        qc, qr, kc, kr, vc, vr = map(self._split, (qc, qr, kc, kr, vc, vr))

        gamma = F.softplus(self.gamma_param)
        energy = (qc @ kc.transpose(-1, -2)) / math.sqrt(self.dk)
        penalty = F.softplus(qr.mean(-1).unsqueeze(-1) + kr.mean(-1).unsqueeze(-2))
        energy = energy - gamma * penalty

        key_mask = mask[:, None, None, :].bool()
        energy = energy.masked_fill(~key_mask, torch.finfo(energy.dtype).min)
        A = torch.softmax(energy.float(), dim=-1)
        ent = -(A * torch.log(A.clamp_min(1e-12))).sum(-1, keepdim=True)

        oc = A.to(vc.dtype) @ vc
        orad = (A.to(vr.dtype) @ vr) + self.entropy_coef * ent.to(vr.dtype)

        B, _, n, _ = oc.shape
        oc = oc.transpose(1, 2).reshape(B, n, -1)
        orad = orad.transpose(1, 2).reshape(B, n, -1)
        oc, orad = self.o(oc, orad)
        return oc, orad, A, penalty


class CRBlock(nn.Module):
    """Single Center-Radius Transformer block: RadiusPropagatingAttention + Residual + LayerNorm."""

    def __init__(self, d: int, n_heads: int, act: str = "softplus", entropy_coef: float = 1e-3) -> None:
        super().__init__()
        self.attn = RadiusPropagatingAttention(d, n_heads, act, entropy_coef)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.1)

    def forward(
        self, h_c: torch.Tensor, h_r: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        oc, orad, A, pen = self.attn(h_c, h_r, mask)
        x_c, x_r = h_c + self.drop(oc), h_r + orad
        sigma = torch.sqrt(x_c.float().var(-1, unbiased=False, keepdim=True) + self.ln.eps).to(x_c.dtype)
        return self.ln(x_c), x_r * self.ln.weight.abs() / sigma, A, pen


class CRIT2Former(nn.Module):
    """Center-Radius Interval Type-2 Fuzzy Transformer (CR-IT2-Former)."""

    def __init__(self, cfg: Dict[str, object], backbone_model: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        self.transformer = (
            backbone_model if backbone_model is not None else AutoModel.from_pretrained(str(cfg["backbone"]))
        )
        d = self.transformer.config.hidden_size
        act = str(cfg.get("adapter_act", "softplus"))
        self.out_act = F.relu if act == "relu" else F.softplus

        if cfg.get("radius_adapter", True):
            self.adapter_in = nn.Linear(d, d)
            self.adapter_out = nn.Linear(d, d)
            nn.init.kaiming_uniform_(self.adapter_in.weight, a=math.sqrt(5))
            nn.init.zeros_(self.adapter_in.bias)
            nn.init.kaiming_uniform_(self.adapter_out.weight, a=math.sqrt(5))
            nn.init.constant_(self.adapter_out.bias, float(cfg.get("init_bias", -6.0)))
        else:
            self.global_radius = nn.Parameter(torch.full((d,), float(cfg.get("init_bias", -6.0))))

        n_layers = int(cfg.get("n_cr_layers", 2))
        n_heads = int(cfg.get("n_heads", 12))
        entropy_coef = float(cfg.get("entropy_coef", 1e-3))
        self.blocks = nn.ModuleList([CRBlock(d, n_heads, act, entropy_coef) for _ in range(n_layers)])
        self.dropout = nn.Dropout(0.1)
        self.head = CenterRadiusLinear(d, d // 2, act, xavier_gain=0.1)
        self.gate = nn.Linear(d, 1)
        self.final = nn.Linear(d // 2, 1)
        nn.init.normal_(self.final.weight, std=0.002)
        nn.init.zeros_(self.final.bias)
        self.final_br = nn.Parameter(torch.tensor(-6.0))

    def radius_of(self, h_c: torch.Tensor) -> torch.Tensor:
        if self.cfg.get("radius_adapter", True):
            return self.out_act(self.adapter_out(torch.tanh(self.adapter_in(h_c))))
        return F.softplus(self.global_radius).expand_as(h_c)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_details: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]]:
        tr_out = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=return_details,
        )
        h_c = self.dropout(tr_out.last_hidden_state)
        h_r = self.radius_of(h_c)

        details: Dict[str, object] = {
            "radius_per_layer": [h_r.float().mean(-1)],
            "attn": [],
            "penalty": [],
        }
        if return_details and getattr(tr_out, "attentions", None) is not None:
            details["backbone_last_attn"] = tr_out.attentions[-1]

        for blk in self.blocks:
            h_c, h_r, A, pen = blk(h_c, h_r, attention_mask)
            if return_details:
                details["radius_per_layer"].append(h_r.float().mean(-1))  # type: ignore[union-attr]
                details["attn"].append(A)  # type: ignore[union-attr]
                details["penalty"].append(pen)  # type: ignore[union-attr]

        x_c, x_r = h_c[:, 0], h_r[:, 0]
        f_c, f_r = self.head(x_c, x_r)
        if self.cfg.get("learnable_gate", True):
            lam = torch.sigmoid(self.gate(torch.cat([f_c, f_r], dim=-1)))
            crisp = f_c + (2.0 * lam - 1.0) * f_r
        else:
            crisp = f_c

        logit = self.final(crisp)
        radius = F.linear(f_r, self.final.weight.abs()) + F.softplus(self.final_br)
        if return_details:
            return logit, radius, details
        return logit, radius
