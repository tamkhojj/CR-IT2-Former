"""Experiment A: Computational efficiency benchmark across all 9 models (Section 4.9, Table 15)."""

import os
import time
from typing import Iterator, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.data.dataset import get_encoded, make_loader
from src.engine.trainer import build_optimizer, to_device
from src.losses.objectives import compute_loss
from src.models.factory import build_model, count_params
from src.utils.runtime import Timer, cleanup_gpu


def _cycle(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def benchmark_train_kind(kind: str, dataset: str, cfg: ExperimentConfig) -> Tuple[float, float, float]:
    """Measure parameter count (M), wall-clock time per 1k training steps, and peak train VRAM (GB)."""
    enc = get_encoded(dataset, cfg, cfg.backbone)
    loader = make_loader(enc["train"], batch_size=cfg.batch_size, shuffle=True, seed=42, drop_last=True)
    it = _cycle(loader)
    model = build_model(kind, cfg, backbone=cfg.backbone).to(cfg.device)
    params_m = count_params(model) / 1e6
    opt = build_optimizer(model, kind, cfg)
    use_amp = cfg.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model_cfg = cfg.cr_default_dict() if kind == "cr" else {}

    model.train()
    if use_amp:
        torch.cuda.reset_peak_memory_stats(cfg.device)

    for s in range(cfg.eff_train_warmup):
        ids, mask, y = to_device(next(it), cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=torch.float16, enabled=use_amp):
            loss = compute_loss(kind, model, ids, mask, y, 0, cfg, model_cfg, s, cfg.eff_train_steps)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    if use_amp:
        torch.cuda.synchronize(cfg.device)
    t0 = time.perf_counter()
    for s in range(cfg.eff_train_steps):
        ids, mask, y = to_device(next(it), cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=torch.float16, enabled=use_amp):
            loss = compute_loss(kind, model, ids, mask, y, 1, cfg, model_cfg, s, cfg.eff_train_steps)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    if use_amp:
        torch.cuda.synchronize(cfg.device)

    dt_1k = (time.perf_counter() - t0) * (1000.0 / cfg.eff_train_steps)
    peak_train_gb = torch.cuda.max_memory_allocated(cfg.device) / (1024**3) if use_amp else 0.0
    del model, opt, scaler
    cleanup_gpu()
    return params_m, dt_1k, peak_train_gb


@torch.no_grad()
def benchmark_infer_mode(mode: str, dataset: str, cfg: ExperimentConfig) -> Tuple[float, float, float]:
    """Measure batch latency (ms), throughput (sent/s), and peak inference VRAM (GB)."""
    enc = get_encoded(dataset, cfg, cfg.backbone)
    loader = make_loader(enc["test"], batch_size=cfg.batch_size, shuffle=False, drop_last=True)
    it = _cycle(loader)
    cleanup_gpu()
    use_amp = cfg.device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(cfg.device)

    if mode == "ensemble":
        models = [build_model("vanilla", cfg, backbone=cfg.backbone).to(cfg.device).eval() for _ in range(cfg.ensemble_size)]

        def _step(ids, mask):
            return torch.stack([torch.sigmoid(m(ids, mask)) for m in models]).mean(0)
    else:
        kind = "vanilla" if mode in ("vanilla", "ts", "vs", "mc") else mode
        model = build_model(kind, cfg, backbone=cfg.backbone).to(cfg.device).eval()
        if mode == "mc":
            for m in model.modules():
                if "Dropout" in m.__class__.__name__:
                    m.train()

            def _step(ids, mask):
                return torch.stack([torch.sigmoid(model(ids, mask)) for _ in range(cfg.mc_samples)]).mean(0)
        elif mode == "ts":

            def _step(ids, mask):
                return model(ids, mask) / 1.25
        elif mode == "vs":

            def _step(ids, mask):
                return model(ids, mask) * 0.9 + 0.02
        else:

            def _step(ids, mask):
                return model(ids, mask)

    with torch.autocast(device_type=cfg.device.type, dtype=torch.float16, enabled=use_amp):
        for _ in range(cfg.eff_infer_warmup):
            ids, mask, _ = to_device(next(it), cfg.device)
            _step(ids, mask)
        if use_amp:
            torch.cuda.synchronize(cfg.device)
        t0 = time.perf_counter()
        for _ in range(cfg.eff_infer_batch):
            ids, mask, _ = to_device(next(it), cfg.device)
            _step(ids, mask)
        if use_amp:
            torch.cuda.synchronize(cfg.device)

    lat_ms = (time.perf_counter() - t0) * 1000.0 / cfg.eff_infer_batch
    thr = cfg.batch_size * 1000.0 / lat_ms
    peak_infer_gb = torch.cuda.max_memory_allocated(cfg.device) / (1024**3) if use_amp else 0.0
    del it
    if mode == "ensemble":
        del models
    else:
        del model
    cleanup_gpu()
    return lat_ms, thr, peak_infer_gb


def run_efficiency_benchmark(cfg: ExperimentConfig, timer: Timer) -> pd.DataFrame:
    """Run full 9-model efficiency benchmark across all datasets and save `efficiency_benchmark.csv`."""
    print(f"[{timer.elapsed()}] EXPERIMENT A: COMPUTATIONAL EFFICIENCY BENCHMARK (9 MODELS)")
    rows = []
    specs = [
        ("DeBERTa-v3 (Vanilla)", "vanilla", "vanilla", 1),
        ("+ Temperature Scaling", "vanilla", "ts", 1),
        ("+ Vector Scaling", "vanilla", "vs", 1),
        (f"MC Dropout (T={cfg.mc_samples})", "vanilla", "mc", 1),
        (f"Deep Ensemble (M={cfg.ensemble_size})", "vanilla", "ensemble", cfg.ensemble_size),
        ("Evidential DL (EDL)", "edl", "edl", 1),
        ("T1-Fuzzy Adapter", "t1", "t1", 1),
        ("IT2-Fuzzy (EKM)", "it2", "it2", 1),
        ("CR-IT2-Former", "cr", "cr", 1),
    ]
    for ds in cfg.datasets:
        tr_cache = {k: benchmark_train_kind(k, ds, cfg) for k in ("vanilla", "edl", "t1", "it2", "cr")}
        for label, tr_k, inf_m, mult in specs:
            pm, dt1k, v_tr = tr_cache[tr_k]
            lat, thr, v_inf = benchmark_infer_mode(inf_m, ds, cfg)
            row = {
                "Dataset": ds,
                "Method": label,
                "Params_M": round(pm * mult, 2),
                "Train_s_per_1k": round(dt1k * mult, 1),
                "Latency_ms_batch": round(lat, 2),
                "Throughput_sent_s": int(round(thr)),
                "Peak_Train_VRAM_GB": round(v_tr, 2),
                "Peak_Infer_VRAM_GB": round(v_inf, 2),
            }
            rows.append(row)
            print(
                f"   {ds:14s} | {label:24s} | {row['Params_M']:6.2f}M | {row['Train_s_per_1k']:5.1f} s/1k | "
                f"{row['Latency_ms_batch']:6.2f} ms | {row['Throughput_sent_s']:4d} sent/s | "
                f"{row['Peak_Train_VRAM_GB']:.2f}/{row['Peak_Infer_VRAM_GB']:.2f} GB"
            )
    eff_df = pd.DataFrame(rows)
    out_csv = os.path.join(cfg.tab_dir, "efficiency_benchmark.csv")
    eff_df.to_csv(out_csv, index=False)
    print("Saved:", out_csv)
    return eff_df
