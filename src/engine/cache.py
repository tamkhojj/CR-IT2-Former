"""Run caching, checkpoint loading, and validation-based predictive rule selection."""

import json
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import ExperimentConfig
from src.engine.calibration import (
    PREDICTIVE_RULES,
    calibrate_cr,
    cr_predictive_logit,
    fit_temperature,
    fit_vector_scaling,
    metrics_of,
    radius_diagnostics,
    sigmoid_np,
    val_cv_rule,
)
from src.models.factory import build_model


def bb_short(backbone: str) -> str:
    return backbone.split("/")[-1]


def rid_cr(cfg: ExperimentConfig, exp: str, ds: str, seed: int, extra: str = "") -> str:
    """Canonical run ID for CR-IT2-Former runs (prefixed with cfg.cr_tag)."""
    return f"{cfg.cr_tag}_{exp}_cr{('_' + extra) if extra else ''}_{ds}_s{seed}"


def ckpt_cr(cfg: ExperimentConfig, ds: str, seed: int, backbone: Optional[str] = None) -> str:
    bb = backbone or cfg.backbone
    return f"{cfg.cr_tag}_cr_{bb_short(bb)}_{ds}_s{seed}.pt"


def run_path(cfg: ExperimentConfig, run_id: str) -> str:
    return os.path.join(cfg.run_dir, run_id + ".npz")


def meta_path(cfg: ExperimentConfig, run_id: str) -> str:
    return os.path.join(cfg.run_dir, run_id + ".json")


def run_done(cfg: ExperimentConfig, run_id: str) -> bool:
    return os.path.exists(run_path(cfg, run_id)) and os.path.exists(meta_path(cfg, run_id))


def save_run(cfg: ExperimentConfig, run_id: str, arrays: Dict[str, np.ndarray], meta: Dict[str, object]) -> None:
    tmp = run_path(cfg, run_id) + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    with open(meta_path(cfg, run_id), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=float)
    os.replace(tmp, run_path(cfg, run_id))


def load_raw_run(
    cfg: ExperimentConfig, run_id: str
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, object]]]:
    """Load unmodified raw `.npz` arrays and `.json` metadata from disk."""
    if not run_done(cfg, run_id):
        return None, None
    z = np.load(run_path(cfg, run_id), allow_pickle=False)
    arrays = {k: z[k] for k in z.files}
    with open(meta_path(cfg, run_id), encoding="utf-8") as f:
        meta = json.load(f)
    return arrays, meta


def get_predictive_rule(cfg: ExperimentConfig) -> str:
    """Select the CR-IT2-Former predictive rule once across all datasets via 2-fold CV on validation."""
    if cfg.predictive_rule is not None:
        return cfg.predictive_rule

    rule_file = os.path.join(cfg.tab_dir, "predictive_rule_selection.csv")
    rows = []
    for ds in cfg.datasets:
        for seed in cfg.seeds:
            arr, _ = load_raw_run(cfg, rid_cr(cfg, "main", ds, seed))
            if arr is None:
                continue
            for rule in PREDICTIVE_RULES:
                val_cv_nll, val_cv_ece = val_cv_rule(
                    arr["val_logit"], arr["val_radius"], arr["y_val"], rule, ece_bins=cfg.ece_bins
                )
                kappa, T = calibrate_cr(arr["val_logit"], arr["val_radius"], arr["y_val"], rule)
                zt = cr_predictive_logit(arr["test_logit"], arr["test_radius"], rule, kappa)
                mt = metrics_of(sigmoid_np(zt / T), arr["y_test"], ece_bins=cfg.ece_bins)
                ab = kappa if isinstance(kappa, (tuple, list)) else (float("nan"), float("nan"))
                rows.append(
                    {
                        "Dataset": ds,
                        "Seed": seed,
                        "Rule": rule,
                        "T": T,
                        "a": ab[0],
                        "b": ab[1],
                        "val_NLL": val_cv_nll,
                        "val_ECE": val_cv_ece,
                        "test_NLL": mt["NLL"],
                        "test_ECE": mt["ECE"],
                    }
                )

    n_expected = len(cfg.datasets) * len(cfg.seeds) * len(PREDICTIVE_RULES)
    if len(rows) < n_expected:
        return "probit"

    df = pd.DataFrame(rows)
    score = df.groupby(["Rule", "Dataset"])["val_NLL"].mean().groupby("Rule").mean()
    cfg.predictive_rule = str(score.idxmin())
    df["Selected"] = df["Rule"] == cfg.predictive_rule
    df.to_csv(rule_file, index=False)
    print(
        f"   Selected CR-IT2-Former predictive rule on validation (2-fold CV): {cfg.predictive_rule} "
        f"(mean val NLL: {', '.join(f'{k} {v:.4f}' for k, v in score.items())})"
    )
    return cfg.predictive_rule


def load_run(
    cfg: ExperimentConfig, run_id: str
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, object]]]:
    """Load a cached run; for CR-IT2-Former, apply the selected predictive rule and recompute calibration metrics."""
    arrays, meta = load_raw_run(cfg, run_id)
    if arrays is None or meta is None or meta.get("kind") != "cr" or "val_radius" not in arrays:
        return arrays, meta

    rule = get_predictive_rule(cfg)
    y_val, y_test = arrays["y_val"], arrays["y_test"]
    kappa, T = calibrate_cr(arrays["val_logit"], arrays["val_radius"], y_val, rule)
    for sp in ("val", "test"):
        arrays[f"{sp}_center_logit"] = arrays[f"{sp}_logit"]
        arrays[f"{sp}_logit"] = cr_predictive_logit(arrays[f"{sp}_logit"], arrays[f"{sp}_radius"], rule, kappa)

    meta["kappa"] = kappa
    if isinstance(kappa, (tuple, list)):
        meta["rt_a"], meta["rt_b"] = kappa

    w, b = fit_vector_scaling(arrays["val_logit"], y_val)
    r_t = arrays["test_radius"]
    raw_logit = arrays["test_center_logit"] if rule == "radius_temperature" else arrays["test_logit"]
    meta.update(
        {
            "predictive_rule": rule,
            "T": T,
            "vs_w": w,
            "vs_b": b,
            "raw_metrics": metrics_of(sigmoid_np(raw_logit), y_test, r_t, ece_bins=cfg.ece_bins),
            "ts_metrics": metrics_of(sigmoid_np(arrays["test_logit"] / T), y_test, r_t, ece_bins=cfg.ece_bins),
            "vs_metrics": metrics_of(
                sigmoid_np(arrays["test_logit"] * w + b), y_test, r_t, ece_bins=cfg.ece_bins
            ),
            "radius_test": radius_diagnostics(arrays["test_logit"], r_t, y_test),
        }
    )
    Tc = fit_temperature(arrays["val_center_logit"], y_val)
    meta["center_T"] = Tc
    meta["center_ts_metrics"] = metrics_of(
        sigmoid_np(arrays["test_center_logit"] / Tc), y_test, r_t, ece_bins=cfg.ece_bins
    )
    return arrays, meta


def load_ckpt(
    kind: str,
    ckpt_name: str,
    cfg: ExperimentConfig,
    backbone: Optional[str] = None,
) -> Optional[nn.Module]:
    """Load saved PyTorch model weights from checkpoints directory."""
    path = os.path.join(cfg.ckpt_dir, ckpt_name)
    if not os.path.exists(path):
        return None
    model = build_model(kind, cfg, backbone=backbone)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(cfg.device).eval()
