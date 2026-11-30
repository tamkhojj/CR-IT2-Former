"""Experiment B: Main 9-model benchmark (3 seeds x 4 datasets), Deep Ensemble (M=5), and bootstrap tests (Tables 6–8)."""

import os
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.engine.cache import ckpt_cr, get_predictive_rule, load_run, rid_cr
from src.engine.calibration import metrics_of, paired_bootstrap_pvalue, sigmoid_np
from src.engine.trainer import execute_and_cache
from src.utils.runtime import Timer


def run_main_benchmark(cfg: ExperimentConfig, timer: Timer) -> pd.DataFrame:
    """Train/cache all 9 models across seeds and datasets, then export main, temperature, rank, and bootstrap CSVs."""
    print(f"[{timer.elapsed()}] EXPERIMENT B: MAIN RESULTS ({len(cfg.seeds)} SEEDS x {len(cfg.datasets)} DATASETS)")

    # 1. Core runs across primary seeds (save Vanilla checkpoints for all seeds so OOD Deep Ensemble covers all 4 datasets)
    for seed in cfg.seeds:
        for ds in cfg.datasets:
            for kind in ("vanilla", "edl", "t1", "it2", "cr"):
                if kind == "cr":
                    execute_and_cache(
                        rid_cr(cfg, "main", ds, seed),
                        "cr",
                        ds,
                        seed,
                        cfg,
                        timer,
                        backbone=cfg.backbone,
                        save_ckpt_name=ckpt_cr(cfg, ds, seed) if seed == cfg.seeds[0] else None,
                    )
                    continue
                run_id = f"main_{kind}_{ds}_s{seed}"
                ckpt = f"vanilla_{ds}_s{seed}.pt" if kind == "vanilla" else None
                execute_and_cache(
                    run_id,
                    kind,
                    ds,
                    seed,
                    cfg,
                    timer,
                    backbone=cfg.backbone,
                    save_ckpt_name=ckpt,
                    eval_mc=(kind == "vanilla"),
                )

    # 2. Additional Vanilla seeds for Deep Ensemble (M=5)
    for seed in [s for s in cfg.de_seeds if s not in cfg.seeds]:
        for ds in cfg.datasets:
            execute_and_cache(
                f"main_vanilla_{ds}_s{seed}",
                "vanilla",
                ds,
                seed,
                cfg,
                timer,
                backbone=cfg.backbone,
                save_ckpt_name=f"vanilla_{ds}_s{seed}.pt",
            )

    # 3. Select predictive rule strictly on validation (2-fold CV)
    get_predictive_rule(cfg)

    # 4. Aggregate main results, calibration parameters, and paired bootstrap tests
    main_rows, temp_rows, boot_rows = [], [], []
    de_label = f"Deep Ensemble (M={cfg.ensemble_size})"
    mc_label = f"MC Dropout (T={cfg.mc_samples})"
    order_methods = [
        "DeBERTa-v3 (Vanilla)",
        "+ Temperature Scaling",
        "+ Vector Scaling",
        mc_label,
        de_label,
        "Evidential DL (EDL)",
        "T1-Fuzzy Adapter",
        "IT2-Fuzzy (EKM)",
        "CR-IT2-Former (center only, +TS)",
        "CR-IT2-Former (w/o TS)",
        "CR-IT2-Former",
    ]

    for ds in cfg.datasets:
        by_method: Dict[str, List[Dict[str, float]]] = {m: [] for m in order_methods}
        cr_T_list, cr_a_list, cr_b_list, van_T_list = [], [], [], []
        y_test_ref = None
        cr_p_s0 = van_ts_p_s0 = it2_p_s0 = None

        for seed in cfg.seeds:
            arr_v, meta_v = load_run(cfg, f"main_vanilla_{ds}_s{seed}")
            _, meta_e = load_run(cfg, f"main_edl_{ds}_s{seed}")
            _, meta_1 = load_run(cfg, f"main_t1_{ds}_s{seed}")
            arr_2, meta_2 = load_run(cfg, f"main_it2_{ds}_s{seed}")
            arr_c, meta_c = load_run(cfg, rid_cr(cfg, "main", ds, seed))
            assert arr_v is not None and meta_v is not None and arr_c is not None and meta_c is not None
            assert meta_e is not None and meta_1 is not None and arr_2 is not None and meta_2 is not None

            y_test_ref = arr_v["y_test"]
            van_T_list.append(float(meta_v["T"]))
            cr_T_list.append(float(meta_c["T"]))
            cr_a_list.append(float(meta_c.get("rt_a", np.nan)))
            cr_b_list.append(float(meta_c.get("rt_b", np.nan)))

            by_method["DeBERTa-v3 (Vanilla)"].append(meta_v["raw_metrics"])  # type: ignore[arg-type]
            by_method["+ Temperature Scaling"].append(meta_v["ts_metrics"])  # type: ignore[arg-type]
            by_method["+ Vector Scaling"].append(meta_v["vs_metrics"])  # type: ignore[arg-type]
            by_method[mc_label].append(meta_v["mc_metrics"])  # type: ignore[arg-type]
            by_method["Evidential DL (EDL)"].append(meta_e["raw_metrics"])  # type: ignore[arg-type]
            by_method["T1-Fuzzy Adapter"].append(meta_1["raw_metrics"])  # type: ignore[arg-type]
            by_method["IT2-Fuzzy (EKM)"].append(meta_2["raw_metrics"])  # type: ignore[arg-type]
            by_method["CR-IT2-Former (center only, +TS)"].append(meta_c["center_ts_metrics"])  # type: ignore[arg-type]
            by_method["CR-IT2-Former (w/o TS)"].append(meta_c["raw_metrics"])  # type: ignore[arg-type]
            by_method["CR-IT2-Former"].append(meta_c["ts_metrics"])  # type: ignore[arg-type]

            if seed == cfg.seeds[0]:
                cr_p_s0 = sigmoid_np(arr_c["test_logit"] / float(meta_c["T"]))
                van_ts_p_s0 = sigmoid_np(arr_v["test_logit"] / float(meta_v["T"]))
                it2_p_s0 = sigmoid_np(arr_2["test_logit"])

        ens_prob = np.mean(
            [sigmoid_np(load_run(cfg, f"main_vanilla_{ds}_s{s}")[0]["test_logit"]) for s in cfg.de_seeds],  # type: ignore[index]
            axis=0,
        )
        assert y_test_ref is not None
        by_method[de_label] = [metrics_of(ens_prob, y_test_ref, ece_bins=cfg.ece_bins)]

        for mname in order_methods:
            ms = by_method[mname]
            row: Dict[str, object] = {"Dataset": ds, "Method": mname}
            for k in ("Acc", "F1", "ECE", "NLL", "Brier", "Rad"):
                vals = [x[k] for x in ms]
                row[f"{k}_mean"] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
                row[f"{k}_std"] = (
                    float(np.nanstd(vals)) if len(vals) > 1 and not np.all(np.isnan(vals)) else 0.0
                )
            main_rows.append(row)

        temp_rows.append(
            {
                "Dataset": ds,
                "Vanilla_T_mean": round(float(np.mean(van_T_list)), 4),
                "Vanilla_T_std": round(float(np.std(van_T_list)), 4),
                "CR_T_mean": round(float(np.mean(cr_T_list)), 4),
                "CR_T_std": round(float(np.std(cr_T_list)), 4),
                "CR_a_mean": round(float(np.mean(cr_a_list)), 4),
                "CR_a_std": round(float(np.std(cr_a_list)), 4),
                "CR_b_mean": round(float(np.mean(cr_b_list)), 4),
                "CR_b_std": round(float(np.std(cr_b_list)), 4),
            }
        )

        mc_p_s0 = load_run(cfg, f"main_vanilla_{ds}_s{cfg.seeds[0]}")[0].get("mc_test_prob")  # type: ignore[union-attr]
        assert cr_p_s0 is not None and van_ts_p_s0 is not None and it2_p_s0 is not None
        cmps = [("Vanilla+TS", van_ts_p_s0), ("IT2-Fuzzy", it2_p_s0), ("DeepEnsemble", ens_prob)]
        if mc_p_s0 is not None:
            cmps.append(("MCDropout", mc_p_s0))
        for cmp_name, p_ref in cmps:
            for met in ("F1", "ECE", "NLL"):
                d_mean, pval = paired_bootstrap_pvalue(
                    y_test_ref,
                    cr_p_s0,
                    p_ref,
                    metric=met,
                    iters=cfg.bootstrap_iters,
                    ece_bins=cfg.ece_bins,
                )
                boot_rows.append(
                    {
                        "Dataset": ds,
                        "Compare": f"CR vs {cmp_name}",
                        "Metric": met,
                        "Diff": round(d_mean, 5),
                        "p_value": round(pval, 5),
                    }
                )

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(os.path.join(cfg.tab_dir, "main_results.csv"), index=False)
    pd.DataFrame(temp_rows).to_csv(os.path.join(cfg.tab_dir, "temperatures_per_dataset.csv"), index=False)
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(os.path.join(cfg.tab_dir, "bootstrap_tests.csv"), index=False)

    print(main_df[["Dataset", "Method", "Acc_mean", "F1_mean", "ECE_mean", "NLL_mean", "Brier_mean", "Rad_mean"]].to_string(index=False))

    rank_rows = []
    for ds, sub in main_df.groupby("Dataset", sort=False):
        sub = sub[~sub["Method"].isin(["CR-IT2-Former (w/o TS)", "CR-IT2-Former (center only, +TS)"])]
        for met, asc in (("Acc", False), ("F1", False), ("ECE", True), ("NLL", True), ("Brier", True)):
            order = sub.sort_values(f"{met}_mean", ascending=asc)["Method"].tolist()
            rank_rows.append(
                {
                    "Dataset": ds,
                    "Metric": met,
                    "CR rank": order.index("CR-IT2-Former") + 1,
                    "of": len(order),
                    "Best": order[0],
                }
            )
    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(os.path.join(cfg.tab_dir, "cr_rank_per_metric.csv"), index=False)
    print("\n--- CR-IT2-Former Rank per Metric (1 = best) ---")
    print(rank_df.pivot(index="Dataset", columns="Metric", values="CR rank").to_string())
    return main_df
