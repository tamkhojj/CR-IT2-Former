"""Calibration rules (Eq. 20), evaluation metrics (Eqs. 21–22), bootstrap tests, and radius diagnostics."""

from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PREDICTIVE_RULES = ("center", "probit", "interval_lower", "radius_temperature")


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Numerically stable NumPy sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def binary_entropy_np(p: np.ndarray) -> np.ndarray:
    """Binary Shannon entropy in nats."""
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def probs_of(pred: Dict[str, np.ndarray]) -> np.ndarray:
    """Extract predicted positive-class probability from a predict() output dict."""
    return pred["prob"] if "prob" in pred else sigmoid_np(pred["logit"])


def ece_score(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with `n_bins` equal-width confidence bins in [0.5, 1.0] (Eq. 21)."""
    conf = np.maximum(p, 1.0 - p)
    pred = (p > 0.5).astype(int)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += abs(conf[m].mean() - correct[m].mean()) * m.mean()
    return float(ece)


def metrics_of(
    p: np.ndarray,
    y: np.ndarray,
    radius: Optional[np.ndarray] = None,
    ece_bins: int = 15,
) -> Dict[str, float]:
    """Compute Acc, Macro-F1, ECE, NLL, Brier, and mean Radius."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y).astype(int)
    pred = (p > 0.5).astype(int)
    return {
        "Acc": float(accuracy_score(y, pred)),
        "F1": float(f1_score(y, pred, average="macro")),
        "ECE": ece_score(p, y, n_bins=ece_bins),
        "NLL": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "Brier": float(np.mean((p - y) ** 2)),
        "Rad": float(np.mean(radius)) if radius is not None else float("nan"),
    }


def _nll_logits(z: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature(val_logit: np.ndarray, y_val: np.ndarray) -> float:
    """Fit single global temperature T > 0 by minimizing validation NLL."""
    res = minimize_scalar(
        lambda lt: _nll_logits(val_logit / np.exp(lt), y_val),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    return float(np.exp(res.x))


def fit_vector_scaling(val_logit: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
    """Fit binary Vector Scaling (w, b) by minimizing validation NLL."""
    res = minimize(
        lambda wb: _nll_logits(val_logit * wb[0] + wb[1], y_val),
        x0=np.array([1.0, 0.0]),
        method="L-BFGS-B",
    )
    return float(res.x[0]), float(res.x[1])


def cr_predictive_logit(
    logit: np.ndarray,
    radius: np.ndarray,
    rule: str,
    kappa: Union[float, Tuple[float, float]] = 0.0,
) -> np.ndarray:
    """Convert CR-IT2-Former center and radius [y_c - y_r, y_c + y_r] into an effective predictive logit.

    Supported rules (Table 2):
    - 'center':             y_c
    - 'probit':             y_c / sqrt(1 + pi * (y_r / 1.96)^2 / 8)
    - 'interval_lower':     sign(y_c) * max(|y_c| - y_r, 1e-4)
    - 'radius_temperature': y_c / (a + b * y_r)  [Eq. 20]
    """
    logit = np.asarray(logit, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    if rule == "radius_temperature":
        a, b = kappa if isinstance(kappa, (tuple, list)) else (1.0, 0.0)
        return logit / (a + b * radius)
    if rule == "center":
        return logit
    if rule == "probit":
        return logit / np.sqrt(1.0 + np.pi * (radius / 1.96) ** 2 / 8.0)
    if rule == "interval_lower":
        sgn = np.where(logit >= 0.0, 1.0, -1.0)
        return sgn * np.maximum(np.abs(logit) - radius, 1e-4)
    raise ValueError(f"Unknown predictive rule: {rule}")


def fit_radius_temperature(
    z: np.ndarray, r: np.ndarray, y: np.ndarray
) -> Tuple[Tuple[float, float], float]:
    """Fit radius-dependent temperature T(S) = a + b * y_r (a = e^u, b = e^v) via multi-start L-BFGS-B (Eq. 20)."""
    z = np.asarray(z, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    f = lambda v: _nll_logits(z / (np.exp(v[0]) + np.exp(v[1]) * r), y)
    best = None
    for x0 in ([0.0, -6.0], [0.0, 0.0], [-3.0, 0.0], [-6.0, 1.0]):
        res = minimize(f, x0=np.array(x0), method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    return (float(np.exp(best.x[0])), float(np.exp(best.x[1]))), 1.0


def calibrate_cr(
    zv: np.ndarray, rv: np.ndarray, yv: np.ndarray, rule: str
) -> Tuple[Union[float, Tuple[float, float]], float]:
    """Fit calibration parameters strictly on validation split for the given predictive rule."""
    if rule == "radius_temperature":
        return fit_radius_temperature(zv, rv, yv)
    return 0.0, fit_temperature(cr_predictive_logit(zv, rv, rule), yv)


def val_cv_rule(
    z: np.ndarray, r: np.ndarray, y: np.ndarray, rule: str, ece_bins: int = 15
) -> Tuple[float, float]:
    """2-fold cross-validation on validation split for unbiased rule comparison (Table 2)."""
    idx = np.random.RandomState(0).permutation(len(y))
    halves = np.array_split(idx, 2)
    nlls, eces = [], []
    for a, b in ((0, 1), (1, 0)):
        ia, ib = halves[a], halves[b]
        k_, T_ = calibrate_cr(z[ia], r[ia], y[ia], rule)
        p_ = sigmoid_np(cr_predictive_logit(z[ib], r[ib], rule, k_) / T_)
        m_ = metrics_of(p_, y[ib], ece_bins=ece_bins)
        nlls.append(m_["NLL"])
        eces.append(m_["ECE"])
    return float(np.mean(nlls)), float(np.mean(eces))


def val_two_fold(
    arr: Dict[str, np.ndarray], rule: str = "radius_temperature", ece_bins: int = 15
) -> Dict[str, float]:
    """2-fold CV evaluation on validation split returning F1, NLL, ECE, and AUROC(radius -> error)."""
    z, r, y = arr["val_logit"], arr["val_radius"], arr["y_val"]
    nll, ece = val_cv_rule(z, r, y, rule, ece_bins=ece_bins)
    err = (z > 0).astype(int) != y
    return {
        "val_F1": metrics_of(sigmoid_np(z), y, ece_bins=ece_bins)["F1"],
        "val_NLL": nll,
        "val_ECE": ece,
        "val_AUROC_radius": float(roc_auc_score(err, r)) if 0 < err.sum() < len(err) else float("nan"),
    }


def radius_diagnostics(logit: np.ndarray, radius: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute mean radius for correct vs. wrong predictions and error-detection AUROC."""
    err = (sigmoid_np(logit) > 0.5).astype(int) != y
    out = {
        "radius_mean_correct": float(radius[~err].mean()) if (~err).any() else float("nan"),
        "radius_mean_wrong": float(radius[err].mean()) if err.any() else float("nan"),
    }
    out["radius_wrong_over_correct"] = out["radius_mean_wrong"] / max(out["radius_mean_correct"], 1e-12)
    out["radius_err_auroc"] = float(roc_auc_score(err, radius)) if 0 < err.sum() < len(err) else float("nan")
    return out


def radius_quality(arr: Optional[Dict[str, np.ndarray]]) -> Dict[str, float]:
    """Compute AUROC_r and AURC_r on test predictions."""
    if arr is None or "test_radius" not in arr:
        return {"AUROC_r": float("nan"), "AURC_r": float("nan")}
    p = sigmoid_np(arr["test_logit"])
    err = (p > 0.5).astype(int) != arr["y_test"]
    order = np.argsort(arr["test_radius"])
    c = (~err[order]).astype(float)
    k = np.arange(1, len(c) + 1)
    risk = 1.0 - np.cumsum(c) / k
    return {
        "AUROC_r": float(roc_auc_score(err, arr["test_radius"])) if 0 < err.sum() < len(err) else float("nan"),
        "AURC_r": float(np.mean(risk)),
    }


def paired_bootstrap_pvalue(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    metric: str = "F1",
    iters: int = 1000,
    seed: int = 42,
    ece_bins: int = 15,
) -> Tuple[float, float]:
    """Two-sided paired bootstrap test between probability arrays p_a and p_b (Table 8)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs = []
    for _ in range(iters):
        idx = rng.randint(0, n, size=n)
        ma = metrics_of(p_a[idx], y_true[idx], ece_bins=ece_bins)[metric]
        mb = metrics_of(p_b[idx], y_true[idx], ece_bins=ece_bins)[metric]
        diffs.append(ma - mb)
    diffs_arr = np.asarray(diffs)
    p_two = 2.0 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0))
    return float(diffs_arr.mean()), float(min(1.0, p_two))
