"""Generate all LaTeX tables, selective prediction / correlation CSVs, and paper configuration JSON."""

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from src.config import ExperimentConfig
from src.engine.cache import get_predictive_rule, load_run, rid_cr
from src.engine.calibration import sigmoid_np


def _fmt(v, s=None, d: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if s is None or (isinstance(s, float) and (np.isnan(s) or s == 0.0)):
        return f"{v:.{d}f}"
    return f"{v:.{d}f} $\\pm$ {s:.{d}f}"


def _tex_escape(t: object) -> str:
    s = str(t)
    for a, b in (
        ("\\", " "),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", " "),
        ("^", " "),
    ):
        s = s.replace(a, b)
    return s


def write_tex(
    path: str,
    caption: str,
    label: str,
    header: List[str],
    rows: List[str],
    colspec: str,
    star: bool = True,
) -> None:
    env = "table*" if star else "table"
    lines = [
        f"\\begin{{{env}}}[!htbp]",
        "    \\centering",
        f"    \\caption{{{caption}}}",
        f"    \\label{{{label}}}",
        "    \\footnotesize",
        "    \\resizebox{\\textwidth}{!}{%" if star else "    \\resizebox{\\linewidth}{!}{%",
        f"    \\begin{{tabular}}{{{colspec}}}",
        "        \\toprule",
        "        " + " & ".join(header) + " \\\\",
        "        \\midrule",
    ]
    for r in rows:
        lines.append("        " + r if r.startswith("\\") else "        " + r + " \\\\")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}%",
        "    }",
        f"\\end{{{env}}}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def grouped_rows(
    df: pd.DataFrame,
    group_col: str,
    name_col: str,
    cols: List[str],
    std_suffix: Optional[str] = None,
    ncols: Optional[int] = None,
) -> List[str]:
    out = []
    for g, sub in df.groupby(group_col, sort=False):
        out.append(f"\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{_tex_escape(g)}}}}} \\\\")
        for _, r in sub.iterrows():
            vals = [_fmt(r[c], r.get(f"{c}{std_suffix}") if std_suffix else None) for c in cols]
            out.append(_tex_escape(r[name_col]) + " & " + " & ".join(vals))
    return out


def cr_seed0(cfg: ExperimentConfig, ds: str) -> Optional[Dict[str, object]]:
    arr, meta = load_run(cfg, rid_cr(cfg, "main", ds, cfg.seeds[0]))
    if arr is None or meta is None:
        return None
    return {
        "y": arr["y_test"],
        "p": sigmoid_np(arr["test_logit"] / float(meta["T"])),
        "p_raw": sigmoid_np(arr["test_logit"]),
        "p_center": sigmoid_np(arr["test_center_logit"] / float(meta["center_T"])),
        "r": arr["test_radius"],
        "T": float(meta["T"]),
    }


def van_seed0(cfg: ExperimentConfig, ds: str) -> Optional[Dict[str, object]]:
    arr, meta = load_run(cfg, f"main_vanilla_{ds}_s{cfg.seeds[0]}")
    if arr is None or meta is None:
        return None
    return {
        "y": arr["y_test"],
        "p": sigmoid_np(arr["test_logit"] / float(meta["T"])),
        "p_raw": sigmoid_np(arr["test_logit"]),
        "p_mc": arr.get("mc_test_prob"),
        "T": float(meta["T"]),
    }


def de_probs(cfg: ExperimentConfig, ds: str) -> Optional[np.ndarray]:
    ps = []
    for s in cfg.de_seeds:
        arr, _ = load_run(cfg, f"main_vanilla_{ds}_s{s}")
        if arr is not None:
            ps.append(sigmoid_np(arr["test_logit"]))
    return np.mean(ps, axis=0) if len(ps) == cfg.ensemble_size else None


def _risk_coverage(score: np.ndarray, correct: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-score, kind="stable")
    c = correct[order].astype(float)
    k = np.arange(1, len(c) + 1)
    return k / len(c), 1.0 - np.cumsum(c) / k


def compute_selective_and_correlation(cfg: ExperimentConfig, valid_datasets: List[str]):
    """Compute selective prediction (AURC & Acc@coverage) and radius-error correlation tables."""
    sel_rows, corr_rows, rc_curves = [], [], {}
    for ds in valid_datasets:
        c = cr_seed0(cfg, ds)
        v = van_seed0(cfg, ds)
        pde = de_probs(cfg, ds)
        assert c is not None and v is not None
        cand = {
            "CR-IT2-Former (radius)": (c["p"], -c["r"]),
            "CR-IT2-Former (max-prob)": (c["p"], np.maximum(c["p"], 1.0 - c["p"])),
            "Vanilla + TS (max-prob)": (v["p"], np.maximum(v["p"], 1.0 - v["p"])),
        }
        if v["p_mc"] is not None:
            cand["MC Dropout (max-prob)"] = (v["p_mc"], np.maximum(v["p_mc"], 1.0 - v["p_mc"]))
        if pde is not None:
            cand["Deep Ensemble (max-prob)"] = (pde, np.maximum(pde, 1.0 - pde))

        rc_curves[ds] = {}
        for name, (p, sc) in cand.items():
            cor = (p > 0.5).astype(int) == c["y"]
            cov, risk = _risk_coverage(sc, cor)
            aurc = float(np.mean(risk))
            rc_curves[ds][name] = (cov, risk, aurc)
            row = {"Dataset": ds, "Method": name, "AURC": aurc}
            for cv in (0.9, 0.8, 0.7, 0.5):
                row[f"Acc@{int(cv * 100)}%"] = float(1.0 - risk[int(cv * len(risk)) - 1])
            sel_rows.append(row)

        err = ((c["p"] > 0.5).astype(int) != c["y"]).astype(int)
        has = 0 < err.sum() < len(err)
        pr, pp = sps.pearsonr(c["r"], err)
        sr, spp = sps.spearmanr(c["r"], err)
        corr_rows.append(
            {
                "Dataset": ds,
                "Point-biserial r": pr,
                "p (Pearson)": pp,
                "Spearman rho": sr,
                "p (Spearman)": spp,
                "AUROC radius -> error": roc_auc_score(err, c["r"]) if has else np.nan,
                "AUROC (1 - max-prob) -> error": (
                    roc_auc_score(err, 1.0 - np.maximum(c["p"], 1.0 - c["p"])) if has else np.nan
                ),
                "AUROC Vanilla+TS (1 - max-prob) -> error": roc_auc_score(
                    ((v["p"] > 0.5).astype(int) != c["y"]).astype(int),
                    1.0 - np.maximum(v["p"], 1.0 - v["p"]),
                ),
                "Mean radius correct": float(c["r"][err == 0].mean()),
                "Mean radius wrong": float(c["r"][err == 1].mean()) if err.sum() else np.nan,
            }
        )

    sel_df = pd.DataFrame(sel_rows)
    corr_df = pd.DataFrame(corr_rows)
    sel_df.to_csv(os.path.join(cfg.tab_dir, "selective_prediction.csv"), index=False)
    corr_df.to_csv(os.path.join(cfg.tab_dir, "radius_error_correlation.csv"), index=False)
    return sel_df, corr_df, rc_curves


def generate_all_tables(cfg: ExperimentConfig, env_info: Dict[str, object], valid_datasets: List[str]):
    """Write all LaTeX tables and `model_configuration_for_paper.json` into `results/tables/`."""
    # 1. Dataset statistics (Table 4)
    st_path = os.path.join(cfg.tab_dir, "dataset_statistics.csv")
    if os.path.exists(st_path):
        st = pd.read_csv(st_path)
        write_tex(
            os.path.join(cfg.tab_dir, "table_datasets.tex"),
            "Statistics of the four datasets after binarization, sampling (at most 200{,}000 sentences) and stratified 80/10/10 splitting.",
            "tab:datasets",
            ["Dataset", "Train", "Validation", "Test", "Positive (train)", "Mean tokens", "Truncated (\\%)"],
            [
                f"{_tex_escape(r['Dataset'])} & {r['Train']:,} & {r['Validation']:,} & {r['Test']:,} & "
                f"{r['Positive ratio (train)']:.4f} & {r['Mean tokens (test)']:.1f} & {r['Truncated at 128 (test, %)']:.2f}"
                for _, r in st.iterrows()
            ],
            "lcccccc",
            star=False,
        )

    # 2. Main results (Table 6)
    mp = os.path.join(cfg.tab_dir, "main_results.csv")
    if os.path.exists(mp):
        md = pd.read_csv(mp)
        cols = ["Acc", "F1", "ECE", "NLL", "Brier", "Rad"]
        write_tex(
            os.path.join(cfg.tab_dir, "table_main_results.tex"),
            f"Main results, mean $\\pm$ standard deviation over {len(cfg.seeds)} seeds. "
            f"Deep Ensemble is one ensemble of the {cfg.ensemble_size} Vanilla models. "
            f"ECE uses {cfg.ece_bins} equal-width bins. Calibration parameters are fitted on the validation set.",
            "tab:main_results",
            ["Method", "Accuracy", "Macro-F1", "ECE", "NLL", "Brier", "Rad"],
            [
                x
                for g, sub in md.groupby("Dataset", sort=False)
                for x in [f"\\multicolumn{{7}}{{l}}{{\\textit{{{_tex_escape(g)}}}}} \\\\"]
                + [
                    _tex_escape(r["Method"]) + " & " + " & ".join(_fmt(r[f"{c}_mean"], r[f"{c}_std"]) for c in cols)
                    for _, r in sub.iterrows()
                ]
            ],
            "lcccccc",
        )

    # 3. Calibration parameters (Table 7)
    tp = os.path.join(cfg.tab_dir, "temperatures_per_dataset.csv")
    if os.path.exists(tp):
        td = pd.read_csv(tp)
        has_ab = "CR_a_mean" in td.columns and td["CR_a_mean"].notna().all()
        if has_ab:
            write_tex(
                os.path.join(cfg.tab_dir, "table_temperatures.tex"),
                f"Calibration parameters fitted by minimizing the validation NLL (mean $\\pm$ standard deviation over {len(cfg.seeds)} seeds). "
                "Vanilla uses temperature scaling $p=\\sigma(z/T)$; CR-IT2-Former uses the radius-dependent temperature $p=\\sigma(y_c/(a+b\\,y_r))$.",
                "tab:temperatures",
                ["Dataset", "Vanilla $T$", "CR-IT2-Former $a$", "CR-IT2-Former $b$"],
                [
                    f"{_tex_escape(r['Dataset'])} & {_fmt(r['Vanilla_T_mean'], r['Vanilla_T_std'])} & "
                    f"{_fmt(r['CR_a_mean'], r['CR_a_std'])} & {_fmt(r['CR_b_mean'], r['CR_b_std'])}"
                    for _, r in td.iterrows()
                ],
                "lccc",
                star=False,
            )
        else:
            write_tex(
                os.path.join(cfg.tab_dir, "table_temperatures.tex"),
                f"Temperatures fitted by minimizing the validation NLL (mean $\\pm$ standard deviation over {len(cfg.seeds)} seeds).",
                "tab:temperatures",
                ["Dataset", "Vanilla", "CR-IT2-Former"],
                [
                    f"{_tex_escape(r['Dataset'])} & {_fmt(r['Vanilla_T_mean'], r['Vanilla_T_std'])} & {_fmt(r['CR_T_mean'], r['CR_T_std'])}"
                    for _, r in td.iterrows()
                ],
                "lcc",
                star=False,
            )

    # 4. Ablation study (Table 11)
    ap = os.path.join(cfg.tab_dir, "ablation_results.csv")
    if os.path.exists(ap):
        ad0 = pd.read_csv(ap)
        acols = [c_ for c_ in ["Acc", "F1", "ECE", "NLL", "Rad", "AUROC_r", "AURC_r"] if c_ in ad0]
        g_ = ad0.groupby(["Dataset", "Variant"], sort=False)[acols]
        ad = g_.mean().reset_index().merge(g_.std(ddof=0).add_suffix("_std").reset_index(), on=["Dataset", "Variant"])
        ad["Variant"] = [
            f"{v_} ({int(n_)} seeds)" if n_ > 1 and v_.startswith("CR-IT2-Former") else v_
            for v_, n_ in zip(ad["Variant"], ad0.groupby(["Dataset", "Variant"], sort=False).size().values)
        ]
        write_tex(
            os.path.join(cfg.tab_dir, "table_ablation.tex"),
            f"Ablation study, mean $\\pm$ standard deviation over seeds {', '.join(map(str, cfg.ablation_seeds))}. "
            "All variants except \\textit{w/o Temp Scaling} use calibration fitted on the validation set. "
            "AUROC$_r$ is the AUROC of the radius for detecting errors and AURC$_r$ is the area under the risk-coverage curve.",
            "tab:ablation",
            ["Variant", "Accuracy", "Macro-F1", "ECE", "NLL", "Rad", "AUROC$_r$", "AURC$_r$"][: len(acols) + 1],
            grouped_rows(ad, "Dataset", "Variant", acols, "_std", len(acols) + 1),
            "l" + "c" * len(acols),
        )

    # 5. Multi-backbone results (Tables 9-10)
    bp = os.path.join(cfg.tab_dir, "backbone_results.csv")
    if os.path.exists(bp):
        bd = pd.read_csv(bp)
        bd["Name"] = bd["Model"] + " (" + bd["Backbone"] + ")"
        write_tex(
            os.path.join(cfg.tab_dir, "table_backbones.tex"),
            f"Results with different backbones (seed {', '.join(map(str, cfg.backbone_seeds))}).",
            "tab:backbones",
            ["Model", "Accuracy", "Macro-F1", "ECE", "NLL"],
            grouped_rows(bd, "Dataset", "Name", ["Acc", "F1", "ECE", "NLL"], None, 5),
            "lcccc",
        )

    # 6. Selective prediction & radius-error correlation (Tables 12-13)
    sel_df, corr_df, rc_curves = compute_selective_and_correlation(cfg, valid_datasets)
    if not sel_df.empty:
        write_tex(
            os.path.join(cfg.tab_dir, "table_selective_prediction.tex"),
            "Selective prediction (seed 42): area under the risk-coverage curve (AURC, lower is better) and accuracy on the retained fraction.",
            "tab:selective",
            ["Method", "AURC", "Acc@90\\%", "Acc@80\\%", "Acc@70\\%", "Acc@50\\%"],
            grouped_rows(sel_df, "Dataset", "Method", ["AURC", "Acc@90%", "Acc@80%", "Acc@70%", "Acc@50%"], None, 6),
            "lccccc",
        )

    # 7. OOD detection (Table 14)
    ood_csv = os.path.join(cfg.tab_dir, "ood_detection.csv")
    if os.path.exists(ood_csv):
        od = pd.read_csv(ood_csv)
        if not od.empty:
            piv = od.pivot_table(index=["ID (train)", "OOD"], columns="Score", values="AUROC", sort=False).reset_index()
            piv.to_csv(os.path.join(cfg.tab_dir, "ood_auroc_pivot.csv"), index=False)
            scols = [c_ for c_ in piv.columns if c_ not in ("ID (train)", "OOD")]
            rows = []
            for _, r in piv.iterrows():
                vals = [r[c_] for c_ in scols]
                best = np.nanmax(vals)
                rows.append(
                    f"{_tex_escape(r['ID (train)'])} $\\rightarrow$ {_tex_escape(r['OOD'])} & "
                    + " & ".join("N/A" if np.isnan(x) else (f"\\textbf{{{x:.3f}}}" if x == best else f"{x:.3f}") for x in vals)
                )
            write_tex(
                os.path.join(cfg.tab_dir, "table_ood.tex"),
                "OOD detection AUROC (seed 42). The model is trained on the first dataset; in-distribution samples are its test set and OOD samples are the test set of the second dataset. The highest value in each row is in bold.",
                "tab:ood",
                ["ID $\\rightarrow$ OOD"] + [_tex_escape(c_) for c_ in scols],
                rows,
                "l" + "c" * len(scols),
            )

    # 8. Case study (Table 16)
    case_csv = os.path.join(cfg.tab_dir, "case_study.csv")
    if os.path.exists(case_csv):
        cd = pd.read_csv(case_csv)
        if not cd.empty:
            rows = []
            for ds, sub in cd.groupby("Dataset", sort=False):
                rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{_tex_escape(ds)}}}}} \\\\")
                for _, r in sub.iterrows():
                    txt = _tex_escape(r["Text"][:140] + ("..." if len(r["Text"]) > 140 else ""))
                    rows.append(
                        f"\\parbox[t]{{0.52\\textwidth}}{{{txt}}} & {_tex_escape(r['Group'])} & {int(r['True'])} & "
                        f"{r['CR P(pos)']:.3f} & {r['CR radius']:.3f} & {r['Vanilla+TS P(pos)']:.3f}"
                    )
            write_tex(
                os.path.join(cfg.tab_dir, "table_case_study.tex"),
                "Test sentences selected automatically from four groups (seed 42). P(pos) is the calibrated probability of the positive class.",
                "tab:case_study",
                ["Text", "Group", "Label", "CR P(pos)", "CR $y_r$", "Vanilla+TS P(pos)"],
                rows,
                "p{0.52\\textwidth}lcccc",
            )

    # 9. Computational efficiency (Table 15, if benchmarked)
    eff_csv = os.path.join(cfg.tab_dir, "efficiency_benchmark.csv")
    if os.path.exists(eff_csv):
        ef = pd.read_csv(eff_csv)
        rows = [
            x
            for g, sub in ef.groupby("Dataset", sort=False)
            for x in [f"\\multicolumn{{7}}{{l}}{{\\textit{{{_tex_escape(g)}}}}} \\\\"]
            + [
                f"{_tex_escape(r['Method'])} & {r['Params_M']:.1f} & {r['Train_s_per_1k']:.1f} & {r['Latency_ms_batch']:.2f} & "
                f"{int(r['Throughput_sent_s'])} & {r['Peak_Train_VRAM_GB']:.2f} & {r['Peak_Infer_VRAM_GB']:.2f}"
                for _, r in sub.iterrows()
            ]
        ]
        write_tex(
            os.path.join(cfg.tab_dir, "table_efficiency.tex"),
            "Computational cost under identical settings.",
            "tab:efficiency",
            ["Method", "Params (M)", "Train (s/1k steps)", "Latency (ms/batch)", "Throughput (sent./s)", "Peak train (GB)", "Peak infer (GB)"],
            rows,
            "lcccccc",
        )

    # 10. Configuration JSON for manuscript Section 4.1.4
    cr_def = cfg.cr_default_dict()
    cfg_note = {
        "environment": env_info,
        "backbone": cfg.backbone,
        "max_len": cfg.max_len,
        "batch_size": cfg.batch_size,
        "epochs": cfg.epochs,
        "optimizer": "AdamW",
        "lr_backbone": cfg.lr,
        "lr_cr_modules": cfg.cr_head_lr,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "schedule": "cosine with linear warm-up",
        "grad_clip_norm": 1.0,
        "precision": "FP16 mixed precision (loss in FP32)",
        "seeds": cfg.seeds,
        "model_selection": "best validation macro-F1 (ties broken by validation NLL)",
        "CR_DEFAULT": cr_def,
        "cr_predictive_rule": get_predictive_rule(cfg),
        "alpha_schedule": "alpha(t) = 1 - 0.5 t / (T_total - 1), from 1.0 to 0.5 over all training steps",
        "pua_target_logit": math.log((1.0 - cfg.label_smoothing) / cfg.label_smoothing),
        "baseline_label_smoothing": "{0.025, 0.975} with BCE (same as CR-IT2-Former)",
        "temperature_scaling": "baselines: single T; CR-IT2-Former: T_i = a + b*y_r when radius_temperature is selected; fitted on validation NLL",
        "ece_bins": cfg.ece_bins,
        "mc_samples": cfg.mc_samples,
        "ensemble_size": cfg.ensemble_size,
        "noise": "fraction of words longer than 3 characters perturbed by swap, deletion or insertion",
        "fuzzy_baselines": {
            "inputs": cfg.fuzzy_input_dim,
            "mf_per_input": cfg.fuzzy_num_mf,
            "rules": cfg.fuzzy_num_rules,
            "type_reduction": f"EKM, at most {cfg.ekm_max_iters} iterations",
            "fuzzy_precision": "FP32",
        },
    }
    if cfg.datasets:
        _, m0 = load_run(cfg, rid_cr(cfg, "main", cfg.datasets[0], cfg.seeds[0]))
        if m0 is not None:
            cfg_note["CR_params_total"] = m0.get("params")
            cfg_note["CR_epochs_selected_seed42"] = {
                ds: int(np.argmax([h["val_F1"] for h in load_run(cfg, rid_cr(cfg, "main", ds, cfg.seeds[0]))[1]["history"]]) + 1)  # type: ignore[index]
                for ds in valid_datasets
            }
    with open(os.path.join(cfg.tab_dir, "model_configuration_for_paper.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_note, f, indent=2, default=str)

    if not corr_df.empty:
        print("--- Radius vs. prediction error (seed 42) ---")
        print(corr_df.round(4).to_string(index=False))

    return sel_df, corr_df, rc_curves
