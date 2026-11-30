"""Experiment C: 9-variant Ablation Study across datasets and seeds (Section 4.6, Table 11)."""

import os

import pandas as pd

from src.config import ExperimentConfig
from src.engine.cache import ckpt_cr, rid_cr
from src.engine.calibration import radius_quality
from src.engine.trainer import execute_and_cache
from src.utils.runtime import Timer

ABLATIONS = [
    ("wo_PUA", "w/o PUA Loss", {"use_pua": False}),
    ("Fixed_alpha", "Fixed alpha (0.5)", {"alpha_strategy": "fixed"}),
    ("wo_RadAdapter", "w/o Radius Adapter", {"radius_adapter": False}),
    ("ReLU_Adapter", "ReLU Adapter", {"adapter_act": "relu"}),
    ("wo_RadAttn", "w/o Radius Attention", {"n_cr_layers": 0}),
    ("wo_Gate", "w/o Learnable Gate", {"learnable_gate": False}),
]


def run_ablation_study(cfg: ExperimentConfig, timer: Timer) -> pd.DataFrame:
    """Run all 9 ablation variants and export `ablation_results.csv`."""
    print(f"[{timer.elapsed()}] EXPERIMENT C: ABLATION STUDY")
    abl_rows = []
    target_ds = [d for d in cfg.datasets if cfg.ablation_datasets is None or d in cfg.ablation_datasets]
    for ds in target_ds:
        for seed in cfg.ablation_seeds:
            arr_full, meta_full = execute_and_cache(
                rid_cr(cfg, "main", ds, seed),
                "cr",
                ds,
                seed,
                cfg,
                timer,
                backbone=cfg.backbone,
                save_ckpt_name=ckpt_cr(cfg, ds, seed) if seed == cfg.seeds[0] else None,
            )
            assert meta_full is not None
            rq = radius_quality(arr_full)
            abl_rows.append({"Dataset": ds, "Seed": seed, "Variant": "CR-IT2-Former (Full)", **meta_full["ts_metrics"], **rq})  # type: ignore[arg-type]
            abl_rows.append({"Dataset": ds, "Seed": seed, "Variant": "w/o Temp Scaling", **meta_full["raw_metrics"], **rq})  # type: ignore[arg-type]
            abl_rows.append(
                {
                    "Dataset": ds,
                    "Seed": seed,
                    "Variant": "w/o Radius Marginalization (center only)",
                    **meta_full["center_ts_metrics"],  # type: ignore[arg-type]
                    **rq,
                }
            )
            for tag, pretty, ov in ABLATIONS:
                arr_a, meta_a = execute_and_cache(
                    rid_cr(cfg, "ablation", ds, seed, tag),
                    "cr",
                    ds,
                    seed,
                    cfg,
                    timer,
                    backbone=cfg.backbone,
                    model_cfg=ov,
                )
                assert meta_a is not None
                abl_rows.append({"Dataset": ds, "Seed": seed, "Variant": pretty, **meta_a["ts_metrics"], **radius_quality(arr_a)})  # type: ignore[arg-type]

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(os.path.join(cfg.tab_dir, "ablation_results.csv"), index=False)
    print(abl_df.round(4).to_string(index=False))
    return abl_df
