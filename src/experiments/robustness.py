"""Experiment F: Character noise robustness, 12-pair OOD detection, stage-wise radius (L=2), and case study (Sections 4.8 & 4.10)."""

import os
import random
import string
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.config import ExperimentConfig
from src.data.dataset import get_encoded, loader_from_texts, subset_test
from src.data.loaders import get_splits
from src.engine.cache import ckpt_cr, load_ckpt, load_run, rid_cr
from src.engine.calibration import binary_entropy_np, metrics_of, sigmoid_np
from src.engine.trainer import predict, predict_cr
from src.utils.runtime import Timer, cleanup_gpu


def inject_typo_noise(text: str, level: float, rng: random.Random) -> str:
    """Perturb a fraction `level` of words longer than 3 chars via adjacent swap, deletion, or insertion."""
    if level <= 0:
        return text
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 3]
    k = min(int(round(len(words) * level)), len(cand))
    for i in rng.sample(cand, k):
        w = words[i]
        j = rng.randint(1, len(w) - 2)
        op = rng.choice(["swap", "drop", "insert"])
        if op == "swap":
            w = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
        elif op == "drop":
            w = w[:j] + w[j + 1 :]
        else:
            w = w[:j] + rng.choice(string.ascii_lowercase) + w[j:]
        words[i] = w
    return " ".join(words)


def ood_metrics(s_id: np.ndarray, s_ood: np.ndarray) -> Dict[str, float]:
    """Compute AUROC, AUPR, and FPR@95TPR for OOD detection."""
    lab = np.r_[np.zeros(len(s_id)), np.ones(len(s_ood))]
    sc = np.r_[s_id, s_ood]
    fpr, tpr, _ = roc_curve(lab, sc)
    idx = np.where(tpr >= 0.95)[0]
    return {
        "AUROC": float(roc_auc_score(lab, sc)),
        "AUPR": float(average_precision_score(lab, sc)),
        "FPR@95TPR": float(fpr[idx[0]]) if len(idx) else 1.0,
    }


def run_robustness_suite(cfg: ExperimentConfig, timer: Timer) -> None:
    """Run F1 (character noise), F2 (OOD detection), F3 (stage-wise radius), and F4 (case study)."""
    print(f"[{timer.elapsed()}] EXPERIMENT F: NOISE ROBUSTNESS, OOD, STAGE-WISE RADIUS, CASE STUDY")
    seed0 = cfg.seeds[0]
    noise_rows, ood_rows, stage_rows, case_rows = [], [], [], []
    use_amp = cfg.device.type == "cuda"

    for src in cfg.datasets:
        arr_c, meta_c = load_run(cfg, rid_cr(cfg, "main", src, seed0))
        arr_v, meta_v = load_run(cfg, f"main_vanilla_{src}_s{seed0}")
        cr = load_ckpt("cr", ckpt_cr(cfg, src, seed0), cfg)
        va = load_ckpt("vanilla", f"vanilla_{src}_s{seed0}.pt", cfg)
        if cr is None or va is None or meta_c is None or meta_v is None or arr_c is None or arr_v is None:
            print(f"   Skipping {src}: missing checkpoint or run outputs for seed {seed0}.")
            continue
        T_cr, T_va = float(meta_c["T"]), float(meta_v["T"])
        kappa_cr = meta_c.get("kappa", 0.0)

        # ---- F1. Character-level noise ----
        _, sub = subset_test(src, cfg.noise_max_samples, cfg, seed=0)
        y_sub = sub["label"].values
        for lv in cfg.noise_levels:
            rng = random.Random(1234)
            dl = loader_from_texts([inject_typo_noise(t, lv, rng) for t in sub["text"]], y_sub, cfg)
            pc = predict_cr(cr, dl, cfg, kappa_cr)  # type: ignore[arg-type]
            pv = predict(va, "vanilla", dl, cfg.device)
            mc = metrics_of(sigmoid_np(pc["logit"] / T_cr), y_sub, pc["radius"], ece_bins=cfg.ece_bins)
            mv = metrics_of(sigmoid_np(pv["logit"] / T_va), y_sub, ece_bins=cfg.ece_bins)
            noise_rows.append(
                {
                    "Dataset": src,
                    "Noise level": lv,
                    "CR Acc": mc["Acc"],
                    "CR F1": mc["F1"],
                    "CR ECE": mc["ECE"],
                    "CR NLL": mc["NLL"],
                    "CR Rad": mc["Rad"],
                    "Vanilla+TS Acc": mv["Acc"],
                    "Vanilla+TS F1": mv["F1"],
                    "Vanilla+TS ECE": mv["ECE"],
                    "Vanilla+TS NLL": mv["NLL"],
                }
            )
            print(
                f"   {src:14s} noise {lv:.1f}: CR Acc {mc['Acc']:.4f} ECE {mc['ECE']:.4f} Rad {mc['Rad']:.4f} | "
                f"Vanilla+TS Acc {mv['Acc']:.4f} ECE {mv['ECE']:.4f}"
            )

        # ---- F2. Cross-dataset OOD detection (all 12 pairs, including Deep Ensemble M=5) ----
        de_models = [
            f"vanilla_{src}_s{s}.pt"
            for s in cfg.de_seeds
            if os.path.exists(os.path.join(cfg.ckpt_dir, f"vanilla_{src}_s{s}.pt"))
        ]
        de_models = de_models if len(de_models) == cfg.ensemble_size else []

        def score_set(texts, labels):
            dl = loader_from_texts(texts, labels, cfg)
            pc = predict_cr(cr, dl, cfg, kappa_cr)  # type: ignore[arg-type]
            pv = predict(va, "vanilla", dl, cfg.device)
            pmc = predict(va, "vanilla", dl, cfg.device, mc_samples=cfg.mc_samples)["prob"]
            out = {
                "CR-IT2-Former radius": pc["radius"],
                "CR-IT2-Former predictive entropy": binary_entropy_np(sigmoid_np(pc["logit"] / T_cr)),
                "Vanilla + TS predictive entropy": binary_entropy_np(sigmoid_np(pv["logit"] / T_va)),
                f"MC Dropout entropy (T={cfg.mc_samples})": binary_entropy_np(pmc),
            }
            if de_models:
                ps = []
                for ck in de_models:
                    m_ = load_ckpt("vanilla", ck, cfg)
                    assert m_ is not None
                    ps.append(sigmoid_np(predict(m_, "vanilla", dl, cfg.device)["logit"]))
                    del m_
                    cleanup_gpu()
                out[f"Deep Ensemble entropy (M={cfg.ensemble_size})"] = binary_entropy_np(np.mean(ps, axis=0))
            return out, float(dl.dataset.mask.sum(1).float().mean())  # type: ignore[attr-defined]

        _, id_df = subset_test(src, cfg.ood_max_samples, cfg, seed=1)
        id_scores, id_len = score_set(id_df["text"].tolist(), id_df["label"].values)
        for tgt in cfg.datasets:
            if tgt == src:
                continue
            _, ood_df = subset_test(tgt, cfg.ood_max_samples, cfg, seed=2)
            ood_scores, ood_len = score_set(ood_df["text"].tolist(), ood_df["label"].values)
            for name in id_scores:
                if name in ood_scores:
                    ood_rows.append(
                        {
                            "ID (train)": src,
                            "OOD": tgt,
                            "Score": name,
                            **ood_metrics(id_scores[name], ood_scores[name]),
                            "Mean tokens ID": round(id_len, 1),
                            "Mean tokens OOD": round(ood_len, 1),
                        }
                    )
            print(
                f"   OOD {src} -> {tgt}: AUROC radius "
                f"{ood_metrics(id_scores['CR-IT2-Former radius'], ood_scores['CR-IT2-Former radius'])['AUROC']:.4f}"
            )

        # ---- F3. Stage-wise token radius & attention penalty (L=2) ----
        idx_st, _ = subset_test(src, cfg.stage_max_samples, cfg, seed=3)
        enc_te = get_encoded(src, cfg, cfg.backbone)["test"]
        p_st = sigmoid_np(arr_c["test_logit"][idx_st] / T_cr)
        correct = (p_st > 0.5).astype(int) == arr_c["y_test"][idx_st]
        tok_r, cls_r, pen_b = [], [], []
        with torch.no_grad(), torch.autocast(device_type=cfg.device.type, dtype=torch.float16, enabled=use_amp):
            for i0 in range(0, len(idx_st), cfg.batch_size):
                bi = torch.as_tensor(idx_st[i0 : i0 + cfg.batch_size])
                ids, mask = enc_te.ids[bi].to(cfg.device), enc_te.mask[bi].to(cfg.device)
                _, _, det = cr(ids, mask, return_details=True)
                mf = mask.float()
                tok_r.append(torch.stack([(r.float() * mf).sum(1) / mf.sum(1) for r in det["radius_per_layer"]], 1).cpu())
                cls_r.append(torch.stack([r.float()[:, 0] for r in det["radius_per_layer"]], 1).cpu())
                if det["penalty"]:
                    m2 = mf[:, None, :, None] * mf[:, None, None, :]
                    pen_b.append(
                        torch.stack(
                            [
                                (pn.float() * m2).sum((1, 2, 3)) / (m2.sum((1, 2, 3)) * pn.shape[1])
                                for pn in det["penalty"]
                            ],
                            1,
                        ).cpu()
                    )

        tok_r_np = torch.cat(tok_r).numpy()
        cls_r_np = torch.cat(cls_r).numpy()
        pen_b_np = torch.cat(pen_b).numpy() if pen_b else None
        stage_names = ["Radius Adapter output"] + [f"After CR block {b + 1}" for b in range(tok_r_np.shape[1] - 1)]
        for si, sname in enumerate(stage_names):
            for gname, gm in (("All", np.ones_like(correct)), ("Correct", correct), ("Wrong", ~correct)):
                if gm.sum() == 0:
                    continue
                row = {
                    "Dataset": src,
                    "Stage": sname,
                    "Group": gname,
                    "N": int(gm.sum()),
                    "Mean token radius": float(tok_r_np[gm, si].mean()),
                    "[CLS] radius": float(cls_r_np[gm, si].mean()),
                }
                if pen_b_np is not None and si >= 1:
                    row["Mean attention penalty"] = float(pen_b_np[gm, si - 1].mean())
                stage_rows.append(row)

        # ---- F4. Automatic qualitative case study from real test sentences ----
        te = get_splits(src, cfg)["test"]
        y = arr_c["y_test"]
        p = sigmoid_np(arr_c["test_logit"] / T_cr)
        r = arr_c["test_radius"]
        pv_all = sigmoid_np(arr_v["test_logit"] / T_va)
        pred = (p > 0.5).astype(int)
        conf = np.maximum(p, 1.0 - p)
        ok = pred == y
        groups = {
            "Confident and correct": np.where(ok)[0][np.argsort(-conf[ok])][:2],
            "Largest radius, correct": np.where(ok)[0][np.argsort(-r[ok])][:2],
            "Largest radius, wrong": np.where(~ok)[0][np.argsort(-r[~ok])][:2],
            "Confident but wrong": np.where(~ok)[0][np.argsort(-conf[~ok])][:2],
        }
        for g, idx in groups.items():
            for i in idx:
                case_rows.append(
                    {
                        "Dataset": src,
                        "Group": g,
                        "Test index": int(i),
                        "Text": str(te["text"][i])[:300],
                        "True": int(y[i]),
                        "CR pred": int(pred[i]),
                        "CR P(pos)": float(p[i]),
                        "CR radius": float(r[i]),
                        "Vanilla+TS P(pos)": float(pv_all[i]),
                    }
                )

        del cr, va
        cleanup_gpu()

    pd.DataFrame(noise_rows).to_csv(os.path.join(cfg.tab_dir, "noise_robustness.csv"), index=False)
    pd.DataFrame(ood_rows).to_csv(os.path.join(cfg.tab_dir, "ood_detection.csv"), index=False)
    pd.DataFrame(stage_rows).to_csv(os.path.join(cfg.tab_dir, "layerwise_radius.csv"), index=False)
    pd.DataFrame(case_rows).to_csv(os.path.join(cfg.tab_dir, "case_study.csv"), index=False)
    if stage_rows:
        print(pd.DataFrame(stage_rows).round(4).to_string(index=False))
    print(f"[{timer.elapsed()}] Finished Experiment F.")
