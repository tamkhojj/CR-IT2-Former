"""Training, inference, optimizer setup, disk-cached execution, and smoke test."""

import os
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.config import ExperimentConfig
from src.data.dataset import get_encoded, make_loader
from src.engine.cache import (
    get_predictive_rule,
    load_run,
    meta_path,
    run_done,
    run_path,
    save_run,
)
from src.engine.calibration import (
    cr_predictive_logit,
    fit_temperature,
    fit_vector_scaling,
    metrics_of,
    probs_of,
    radius_diagnostics,
    sigmoid_np,
)
from src.losses.objectives import compute_loss
from src.models.factory import build_model, count_params
from src.utils.runtime import Timer, cleanup_gpu, seed_everything

_NO_DECAY_KEYS = (
    "bias",
    "LayerNorm",
    "layernorm",
    ".ln.",
    "weight_r_param",
    "bias_r_param",
    "final_br",
    "gamma_param",
    "global_radius",
)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        batch["input_ids"].to(device, non_blocking=True),
        batch["attention_mask"].to(device, non_blocking=True),
        batch["label"].to(device, non_blocking=True).float(),
    )


def build_optimizer(model: nn.Module, kind: str, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """AdamW optimizer with separate LR for CR modules and no weight decay on biases/LN/radius params."""
    if kind != "cr":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    groups: Dict[Tuple[bool, bool], List[nn.Parameter]] = {
        (True, True): [],
        (True, False): [],
        (False, True): [],
        (False, False): [],
    }
    for name, param in model.named_parameters():
        is_bb = name.startswith("transformer.")
        decay = not any(k in name for k in _NO_DECAY_KEYS)
        groups[(is_bb, decay)].append(param)

    param_groups = []
    for (is_bb, decay), ps in groups.items():
        if ps:
            param_groups.append(
                {
                    "params": ps,
                    "lr": cfg.lr if is_bb else cfg.cr_head_lr,
                    "weight_decay": cfg.weight_decay if decay else 0.0,
                }
            )
    return torch.optim.AdamW(param_groups)


@torch.no_grad()
def predict(
    model: nn.Module,
    kind: str,
    loader: DataLoader,
    device: torch.device,
    mc_samples: int = 0,
) -> Dict[str, np.ndarray]:
    """Run batched inference (with optional MC Dropout sampling)."""
    model.eval()
    if mc_samples:
        for m in model.modules():
            if "Dropout" in m.__class__.__name__:
                m.train()

    out: Dict[str, List[torch.Tensor]] = {"logit": [], "radius": [], "prob": []}
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for batch in loader:
            ids, mask, _ = to_device(batch, device)
            if kind == "cr":
                lg, rd = model(ids, mask)
                out["logit"].append(lg.float().squeeze(-1).cpu())
                out["radius"].append(rd.float().squeeze(-1).cpu())
            elif kind == "edl":
                ev = model(ids, mask).float()
                alpha = ev + 1.0
                out["prob"].append((alpha[:, 1] / alpha.sum(-1)).cpu())
            elif mc_samples:
                ps = torch.stack(
                    [torch.sigmoid(model(ids, mask).float()).squeeze(-1) for _ in range(mc_samples)]
                )
                out["prob"].append(ps.mean(0).cpu())
            else:
                out["logit"].append(model(ids, mask).float().squeeze(-1).cpu())

    model.eval()
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def predict_cr(
    model: nn.Module,
    loader: DataLoader,
    cfg: ExperimentConfig,
    kappa: Union[float, Tuple[float, float]] = 0.0,
) -> Dict[str, np.ndarray]:
    """Predict with CR-IT2-Former and transform logits using the selected validation rule."""
    out = predict(model, "cr", loader, cfg.device)
    out["center_logit"] = out["logit"]
    out["logit"] = cr_predictive_logit(out["logit"], out["radius"], get_predictive_rule(cfg), kappa)
    return out


def train_model(
    kind: str,
    dataset: str,
    seed: int,
    cfg: ExperimentConfig,
    timer: Timer,
    backbone: Optional[str] = None,
    model_cfg: Optional[Dict[str, object]] = None,
    log_prefix: str = "",
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """Train a model with FP16 mixed precision, cosine warm-up, and best val Macro-F1 checkpointing."""
    bb = backbone or cfg.backbone
    merged_cfg = {**cfg.cr_default_dict(), **(model_cfg or {})} if kind == "cr" else (model_cfg or {})
    seed_everything(seed)

    enc = get_encoded(dataset, cfg, bb)
    tr_loader = make_loader(enc["train"], batch_size=cfg.batch_size, shuffle=True, seed=seed, drop_last=True)
    va_loader = make_loader(enc["val"], batch_size=cfg.batch_size, shuffle=False)

    model = build_model(kind, cfg, backbone=bb, model_cfg=merged_cfg).to(cfg.device)
    opt = build_optimizer(model, kind, cfg)
    total_steps = len(tr_loader) * cfg.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_steps), total_steps)
    use_amp = cfg.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    y_val = enc["val"].labels.numpy()
    best_state, best_key, history = None, None, []
    global_step = 0

    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        run_loss, n, n_nonfinite = 0.0, 0, 0
        for batch in tr_loader:
            ids, mask, y = to_device(batch, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=torch.float16, enabled=use_amp):
                loss = compute_loss(
                    kind, model, ids, mask, y, epoch, cfg, merged_cfg, global_step, total_steps
                )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if (not use_amp) or scaler.get_scale() >= scale_before:
                sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            if torch.isfinite(loss):
                run_loss += loss.item()
                n += 1
            else:
                n_nonfinite += 1

        pv = predict(model, kind, va_loader, cfg.device)
        m = metrics_of(probs_of(pv), y_val, pv.get("radius"), ece_bins=cfg.ece_bins)
        h: Dict[str, float] = {
            "epoch": epoch + 1,
            "train_loss": run_loss / max(n, 1),
            "nonfinite_steps": n_nonfinite,
            "epoch_time_s": time.time() - t0,
            **{f"val_{k}": v for k, v in m.items()},
        }
        if "radius" in pv:
            h.update(radius_diagnostics(pv["logit"], pv["radius"], y_val))
        history.append(h)

        auroc_str = f" | AUROC(r->err) {h['radius_err_auroc']:.3f}" if "radius_err_auroc" in h else ""
        print(
            f"   {log_prefix} ep {epoch + 1}/{cfg.epochs} | loss {run_loss / max(n, 1):.4f} | "
            f"val F1 {m['F1']:.4f} ECE {m['ECE']:.4f} NLL {m['NLL']:.4f} Rad {m['Rad']:.4f}"
            f"{auroc_str} | {time.time() - t0:.0f}s | total {timer.elapsed()}"
        )

        key = (m["F1"], -m["NLL"])
        if best_key is None or key > best_key:
            best_key = key
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    del opt, sched, scaler, best_state
    cleanup_gpu()
    return model, history


def execute_and_cache(
    run_id: str,
    kind: str,
    dataset: str,
    seed: int,
    cfg: ExperimentConfig,
    timer: Timer,
    backbone: Optional[str] = None,
    model_cfg: Optional[Dict[str, object]] = None,
    save_ckpt_name: Optional[str] = None,
    eval_mc: bool = False,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, object]]]:
    """Train and cache a run on disk, or skip immediately if already completed."""
    if run_done(cfg, run_id):
        arr, meta = load_run(cfg, run_id)
        if save_ckpt_name is None or os.path.exists(os.path.join(cfg.ckpt_dir, save_ckpt_name)):
            print(f"   [SKIP] {run_id}")
            return arr, meta

    bb = backbone or cfg.backbone
    model, history = train_model(
        kind, dataset, seed, cfg, timer, backbone=bb, model_cfg=model_cfg, log_prefix=run_id
    )
    enc = get_encoded(dataset, cfg, bb)
    va_loader = make_loader(enc["val"], batch_size=cfg.batch_size, shuffle=False)
    te_loader = make_loader(enc["test"], batch_size=cfg.batch_size, shuffle=False)
    pv = predict(model, kind, va_loader, cfg.device)
    pt = predict(model, kind, te_loader, cfg.device)
    y_val, y_test = enc["val"].labels.numpy(), enc["test"].labels.numpy()

    arrays: Dict[str, np.ndarray] = {"y_val": y_val, "y_test": y_test}
    for k, v in pv.items():
        arrays[f"val_{k}"] = v
    for k, v in pt.items():
        arrays[f"test_{k}"] = v

    meta: Dict[str, object] = {
        "run_id": run_id,
        "kind": kind,
        "dataset": dataset,
        "seed": seed,
        "backbone": bb,
        "cfg": ({**cfg.cr_default_dict(), **(model_cfg or {})} if kind == "cr" else (model_cfg or {})),
        "params": count_params(model),
        "history": history,
        "raw_metrics": metrics_of(probs_of(pt), y_test, pt.get("radius"), ece_bins=cfg.ece_bins),
    }
    if "val_logit" in arrays:
        T = fit_temperature(arrays["val_logit"], y_val)
        w, b = fit_vector_scaling(arrays["val_logit"], y_val)
        meta["T"] = T
        meta["vs_w"] = w
        meta["vs_b"] = b
        meta["ts_metrics"] = metrics_of(
            sigmoid_np(arrays["test_logit"] / T), y_test, pt.get("radius"), ece_bins=cfg.ece_bins
        )
        meta["vs_metrics"] = metrics_of(
            sigmoid_np(arrays["test_logit"] * w + b), y_test, pt.get("radius"), ece_bins=cfg.ece_bins
        )
    if kind == "cr":
        meta["radius_test"] = radius_diagnostics(arrays["test_logit"], arrays["test_radius"], y_test)
    if eval_mc and kind == "vanilla":
        pm = predict(model, kind, te_loader, cfg.device, mc_samples=cfg.mc_samples)
        arrays["mc_test_prob"] = pm["prob"]
        meta["mc_metrics"] = metrics_of(pm["prob"], y_test, ece_bins=cfg.ece_bins)

    if save_ckpt_name:
        torch.save(model.state_dict(), os.path.join(cfg.ckpt_dir, save_ckpt_name))
    save_run(cfg, run_id, arrays, meta)
    del model
    cleanup_gpu()
    return load_run(cfg, run_id)


def run_smoke_test(cfg: ExperimentConfig, timer: Timer) -> bool:
    """Fast 5–10 min verification of CR-IT2-Former on AirlineTwitter (seed 42)."""
    print(">>> SMOKE TEST: CR-IT2-Former on AirlineTwitter (seed 42)")
    sid = f"{cfg.cr_tag}_smoke_cr_AirlineTwitter_s42"
    for fpath in (run_path(cfg, sid), meta_path(cfg, sid)):
        if os.path.exists(fpath):
            os.remove(fpath)
    _, meta = execute_and_cache(sid, "cr", "AirlineTwitter", 42, cfg, timer)
    assert meta is not None
    print(pd.DataFrame(meta["history"]).round(4).to_string(index=False))
    print("RAW (w/o TS):", {k: round(v, 4) for k, v in meta["raw_metrics"].items()})  # type: ignore[union-attr]
    print(
        "TS  (+TS)   :",
        {k: round(v, 4) for k, v in meta["ts_metrics"].items()},  # type: ignore[union-attr]
        "| T =",
        round(float(meta["T"]), 4),
    )
    rd = meta["radius_test"]
    print(
        f"Radius test : correct {rd['radius_mean_correct']:.4f} | wrong {rd['radius_mean_wrong']:.4f} | "  # type: ignore[index]
        f"wrong/correct {rd['radius_wrong_over_correct']:.2f}x | AUROC(radius -> err) {rd['radius_err_auroc']:.3f}"  # type: ignore[index]
    )
    ok_loss = all(h["nonfinite_steps"] == 0 for h in meta["history"]) and all(  # type: ignore[union-attr]
        np.isfinite(h["train_loss"]) for h in meta["history"]  # type: ignore[union-attr]
    )
    ok_rad = rd["radius_err_auroc"] > 0.65 and rd["radius_wrong_over_correct"] > 1.2  # type: ignore[index]
    print(
        "CHECK:",
        "loss finite" if ok_loss else "NON-FINITE LOSS",
        "|",
        "radius separates errors" if ok_rad else "RADIUS SEPARATION WEAK",
    )
    passed = bool(ok_loss and ok_rad)
    print("=> PASSED. Ready for full run." if passed else "=> FAILED. Inspect logs before full run.")
    return passed
