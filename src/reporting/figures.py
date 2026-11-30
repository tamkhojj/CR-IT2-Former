"""Generate all publication-quality PNG and PDF figures (Figures 2-7 and supplementary plots)."""

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import ExperimentConfig
from src.engine.calibration import ece_score
from src.reporting.latex_tables import cr_seed0, van_seed0


def _savefig(fig, fig_dir: str, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(cfg: ExperimentConfig, valid_datasets: List[str], rc_curves: Dict) -> None:
    """Render confusion matrices, sensitivity, reliability, risk-coverage, noise, and stage-wise radius figures."""
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})

    noise_csv = os.path.join(cfg.tab_dir, "noise_robustness.csv")
    stage_csv = os.path.join(cfg.tab_dir, "layerwise_radius.csv")
    sens_csv = os.path.join(cfg.tab_dir, "sensitivity_results.csv")
    nd = pd.read_csv(noise_csv) if os.path.exists(noise_csv) else pd.DataFrame()
    sg_all = pd.read_csv(stage_csv) if os.path.exists(stage_csv) else pd.DataFrame()

    colors = dict(zip(cfg.datasets, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))
    mcolors = {
        "CR-IT2-Former (radius)": "#1f77b4",
        "CR-IT2-Former (max-prob)": "#17becf",
        "Vanilla + TS (max-prob)": "#2ca02c",
        "MC Dropout (max-prob)": "#d62728",
        "Deep Ensemble (max-prob)": "#9467bd",
    }

    # 1. Confusion matrices (Figure 2)
    if valid_datasets:
        fig, axes = plt.subplots(1, len(valid_datasets), figsize=(3.0 * len(valid_datasets), 2.9), squeeze=False)
        for ax, ds in zip(axes[0], valid_datasets):
            c = cr_seed0(cfg, ds)
            assert c is not None
            cm = confusion_matrix(c["y"], (c["p"] > 0.5).astype(int), labels=[0, 1])
            cmn = cm / cm.sum(1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        f"{cm[i, j]:,}\n({cmn[i, j] * 100:.1f}%)",
                        ha="center",
                        va="center",
                        color="white" if cmn[i, j] > 0.6 else "black",
                        fontsize=8,
                    )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Negative", "Positive"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Negative", "Positive"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(ds)
        _savefig(fig, cfg.fig_dir, "fig2_confusion_matrices")

    # 2. Hyperparameter sensitivity (Figure 4 in manuscript)
    if os.path.exists(sens_csv):
        sd = pd.read_csv(sens_csv)
        panels = [
            ("init_bias", r"Initial radius bias $b_{init}$"),
            ("beta", r"Radius regularization $\beta$"),
            ("T_scale", "Multiplier of the fitted temperature"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), sharex="col")
        f1_all, ece_all = sd["F1"].values, sd["ECE"].values
        f1_lo, f1_hi = min(f1_all.min(), f1_all.max() - 0.03) - 0.002, f1_all.max() + 0.002
        ece_hi = max(ece_all.max() * 1.1, 0.03)
        for j, (prm, xl) in enumerate(panels):
            d = sd[sd["Param"] == prm].sort_values("Value")
            if d.empty:
                continue
            axes[0, j].plot(d["Value"], d["F1"], "o-", color="tab:blue")
            axes[0, j].set_ylim(f1_lo, f1_hi)
            axes[1, j].plot(d["Value"], d["ECE"], "s-", color="tab:red")
            axes[1, j].set_ylim(0, ece_hi)
            if "AUROC_r" in d and prm != "T_scale" and d["AUROC_r"].notna().any():
                ax2 = axes[1, j].twinx()
                ax2.plot(d["Value"], d["AUROC_r"], "^:", color="tab:green")
                ax2.set_ylim(0.5, 1.0)
                ax2.set_ylabel("AUROC (radius, error)", color="tab:green")
            default = {"init_bias": cfg.init_bias, "beta": cfg.radius_reg_beta}.get(prm)
            if prm == "T_scale":
                hits = d[d["Note"].fillna("") != ""]["Value"].tolist()
                default = hits[0] if hits else None
            for a in (axes[0, j], axes[1, j]):
                if default is not None:
                    a.axvline(default, color="gray", ls=":", lw=1)
                if prm in ("beta", "T_scale"):
                    a.set_xscale("log")
                if prm == "T_scale":
                    a.set_xticks([0.5, 0.67, 1.0, 1.5, 2.0])
                    a.set_xticklabels(["0.5x", "0.67x", "1x", "1.5x", "2x"])
                    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                a.grid(alpha=0.3)
            axes[1, j].set_xlabel(xl)
        axes[0, 0].set_ylabel("Macro-F1")
        axes[1, 0].set_ylabel("ECE")
        fig.suptitle(
            f"Sensitivity analysis on {cfg.sensitivity_dataset} (seed {cfg.sensitivity_seeds[0]}); dotted line: value used in the paper"
        )
        _savefig(fig, cfg.fig_dir, "fig3_sensitivity")

    def plot_rc(ax, ds, legend=True):
        for name, (cov, risk, aurc) in rc_curves[ds].items():
            m = cov >= 0.05
            ax.plot(cov[m] * 100, risk[m], lw=1.3, color=mcolors.get(name), label=f"{name}, AURC {aurc:.4f}")
        ax.set_xlim(5, 100)
        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel("Risk (error rate)")
        ax.grid(alpha=0.3)
        if legend:
            ax.legend(fontsize=6)

    def plot_radius_box(ax, dss):
        data, pos, cols_ = [], [], []
        for i, ds in enumerate(dss):
            c = cr_seed0(cfg, ds)
            assert c is not None
            ok = (c["p"] > 0.5).astype(int) == c["y"]
            data += [np.clip(c["r"][ok], 1e-4, None), np.clip(c["r"][~ok], 1e-4, None)]
            pos += [i * 3 + 1, i * 3 + 2]
            cols_ += ["#1f77b4", "#ff7f0e"]
            au = roc_auc_score((~ok).astype(int), c["r"]) if 0 < (~ok).sum() < len(ok) else np.nan
            ax.text(i * 3 + 1.5, 1.02, f"AUROC {au:.3f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
        bp_ = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
        for patch, col in zip(bp_["boxes"], cols_):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)
        ax.set_yscale("log")
        ax.set_xticks([i * 3 + 1.5 for i in range(len(dss))])
        ax.set_xticklabels(dss)
        ax.set_ylabel("Output radius $y_r$ (log scale)")
        ax.legend(
            [
                plt.Rectangle((0, 0), 1, 1, fc="#1f77b4", alpha=0.6),
                plt.Rectangle((0, 0), 1, 1, fc="#ff7f0e", alpha=0.6),
            ],
            ["Correct", "Wrong"],
            fontsize=7,
            loc="lower left",
        )

    def plot_rel_radius(ax):
        for ds, d in nd.groupby("Dataset", sort=False):
            r0 = d[d["Noise level"] == 0]["CR Rad"].values[0]
            ax.plot(d["Noise level"] * 100, d["CR Rad"] / r0, "o-", color=colors.get(ds), label=ds)
        ax.axhline(1, color="gray", ls=":", lw=1)
        ax.set_xlabel("Perturbed words (%)")
        ax.set_ylabel("Mean radius / radius without noise")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    def plot_penalty(ax, sg):
        dss = list(dict.fromkeys(sg["Dataset"]))
        x = np.arange(len(dss))
        last = [s_ for s_ in dict.fromkeys(sg["Stage"]) if s_.startswith("After CR block")][-1]
        for k, g in enumerate(["Correct", "Wrong"]):
            vals = [
                sg[(sg["Dataset"] == ds) & (sg["Stage"] == last) & (sg["Group"] == g)]["Mean attention penalty"].mean()
                for ds in dss
            ]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=g, color=["#1f77b4", "#ff7f0e"][k], alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(dss, rotation=20, ha="right")
        ax.set_ylabel(f"Mean attention penalty ({last.replace('After ', '')})")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis="y")

    # 3. Uncertainty analysis 4-panel (Figure 5 in manuscript) + risk-coverage + reliability + noise
    if valid_datasets:
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        if not nd.empty:
            plot_rel_radius(ax[0, 0])
        ax[0, 0].set_title("(a) Radius under character noise")
        a_ = ax[0, 1]
        if not nd.empty:
            for ds_, d_ in nd.groupby("Dataset", sort=False):
                a_.plot(d_["Noise level"] * 100, d_["CR ECE"], "o-", color=colors.get(ds_), label=f"{ds_}, CR-IT2-Former")
                a_.plot(d_["Noise level"] * 100, d_["Vanilla+TS ECE"], "x--", color=colors.get(ds_), alpha=0.6, label=f"{ds_}, Vanilla + TS")
            a_.set_xlabel("Perturbed words (%)")
            a_.set_ylabel("ECE")
            a_.grid(alpha=0.3)
            a_.legend(fontsize=6, ncol=2)
        a_.set_title("(b) Calibration under character noise")
        plot_radius_box(ax[1, 0], valid_datasets)
        ax[1, 0].set_title("(c) Radius of correct and wrong predictions", pad=14)
        if not sg_all.empty and sg_all["Mean attention penalty"].notna().any():
            plot_penalty(ax[1, 1], sg_all)
        ax[1, 1].set_title("(d) Radius penalty in attention")
        _savefig(fig, cfg.fig_dir, "fig4_uncertainty_analysis")

        # Risk-coverage across all datasets (Figure 6 in manuscript)
        fig, axes = plt.subplots(1, len(valid_datasets), figsize=(3.9 * len(valid_datasets), 3.3), squeeze=False)
        for a, ds in zip(axes[0], valid_datasets):
            plot_rc(a, ds)
            a.set_title(ds)
        _savefig(fig, cfg.fig_dir, "risk_coverage_all")

        # Standalone radius boxplot
        fig, a = plt.subplots(figsize=(1.9 * len(valid_datasets) + 2, 3.4))
        plot_radius_box(a, valid_datasets)
        _savefig(fig, cfg.fig_dir, "radius_correct_vs_wrong_all")

        # Noise accuracy, ECE, and relative radius
        if not nd.empty:
            fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
            for ds, d in nd.groupby("Dataset", sort=False):
                for a, key in ((axes[0], "Acc"), (axes[1], "ECE")):
                    a.plot(d["Noise level"] * 100, d[f"CR {key}"], "o-", color=colors.get(ds), label=f"{ds}, CR-IT2-Former")
                    a.plot(d["Noise level"] * 100, d[f"Vanilla+TS {key}"], "x--", color=colors.get(ds), alpha=0.6, label=f"{ds}, Vanilla + TS")
            axes[0].set_ylabel("Accuracy")
            axes[1].set_ylabel("ECE")
            for a in axes[:2]:
                a.set_xlabel("Perturbed words (%)")
                a.grid(alpha=0.3)
            axes[0].legend(fontsize=6, ncol=2)
            plot_rel_radius(axes[2])
            _savefig(fig, cfg.fig_dir, "noise_accuracy_ece_radius")

        # Reliability diagrams (Figure 3 in manuscript)
        def rel_points(p, y, n_bins=10):
            conf = np.maximum(p, 1.0 - p)
            cor = ((p > 0.5).astype(int) == y).astype(float)
            o = np.argsort(conf)
            chunks = np.array_split(o, n_bins)
            return np.array([conf[ch].mean() for ch in chunks]), np.array([cor[ch].mean() for ch in chunks])

        fig, axes = plt.subplots(1, len(valid_datasets), figsize=(3.7 * len(valid_datasets), 3.5), squeeze=False)
        for a, ds in zip(axes[0], valid_datasets):
            c = cr_seed0(cfg, ds)
            v = van_seed0(cfg, ds)
            assert c is not None and v is not None
            series = [
                (v["p_raw"], "Vanilla", "#7f7f7f"),
                (v["p"], "Vanilla + TS", "#2ca02c"),
                (c["p"], "CR-IT2-Former", "#1f77b4"),
            ]
            lo = 1.0
            for p, lab, col in series:
                xs, ys = rel_points(p, c["y"])
                lo = min(lo, xs.min(), ys.min())
                a.plot(xs, ys, "o-", ms=3.5, color=col, label=f"{lab} (ECE {ece_score(p, c['y'], cfg.ece_bins):.4f})")
            lo = max(0.5, np.floor(lo * 20) / 20 - 0.02)
            a.plot([lo, 1], [lo, 1], ":", color="gray")
            a.set_xlim(lo, 1.001)
            a.set_ylim(lo, 1.001)
            a.set_title(f"{ds} (10 equal-mass bins)")
            a.set_xlabel("Mean confidence")
            a.set_ylabel("Accuracy")
            a.legend(fontsize=6, loc="upper left")
            a.grid(alpha=0.3)
        _savefig(fig, cfg.fig_dir, "reliability_diagrams")

    # 4. Stage-wise radius (Figure 7 in manuscript)
    if not sg_all.empty:
        sg = sg_all[sg_all["Group"].isin(["Correct", "Wrong"])]
        dss = list(dict.fromkeys(sg["Dataset"]))
        fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 3.4), squeeze=False)
        for a, ds in zip(axes[0], dss):
            d = sg[sg["Dataset"] == ds]
            stages = list(dict.fromkeys(d["Stage"]))
            x = np.arange(len(stages))
            vals = {
                g: np.array([d[(d["Stage"] == s_) & (d["Group"] == g)]["Mean token radius"].mean() for s_ in stages])
                for g in ("Correct", "Wrong")
            }
            for k, g in enumerate(["Correct", "Wrong"]):
                a.bar(x + (k - 0.5) * 0.38, vals[g], 0.38, label=g, color=["#1f77b4", "#ff7f0e"][k], alpha=0.85)
            for i in range(len(stages)):
                a.text(
                    x[i],
                    max(vals["Correct"][i], vals["Wrong"][i]) * 1.25,
                    f"{vals['Wrong'][i] / max(vals['Correct'][i], 1e-12):.1f}x",
                    ha="center",
                    fontsize=7,
                )
            a.set_yscale("log")
            a.set_xticks(x)
            a.set_xticklabels([s_.replace("Radius Adapter output", "Adapter").replace("After CR block ", "Block ") for s_ in stages])
            a.set_title(ds)
            a.set_ylabel("Mean token radius (log)")
            a.grid(alpha=0.3, axis="y")
            a.set_ylim(top=a.get_ylim()[1] * 3)
        axes[0][0].legend(fontsize=7, loc="upper left")
        _savefig(fig, cfg.fig_dir, "fig5_stagewise_radius")
