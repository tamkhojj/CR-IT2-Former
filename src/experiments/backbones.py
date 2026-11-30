"""Experiment D: Multi-backbone generality across BERT, RoBERTa, and DeBERTa-v3 (Section 4.5, Tables 9–10)."""

import os

import pandas as pd

from src.config import ExperimentConfig
from src.engine.cache import bb_short, rid_cr
from src.engine.calibration import radius_quality
from src.engine.trainer import execute_and_cache
from src.utils.runtime import Timer


def run_backbone_study(cfg: ExperimentConfig, timer: Timer) -> pd.DataFrame:
    """Evaluate Vanilla, Vanilla + TS, and CR-IT2-Former across all configured backbones."""
    print(f"[{timer.elapsed()}] EXPERIMENT D: MULTI-BACKBONE GENERALITY (BERT, RoBERTa, DeBERTa-v3)")
    bb_rows = []
    target_ds = [d for d in cfg.datasets if cfg.backbone_datasets is None or d in cfg.backbone_datasets]
    for ds in target_ds:
        for seed in cfg.backbone_seeds:
            for bb in [cfg.backbone] + cfg.extra_backbones:
                for kind in ("vanilla", "cr"):
                    if kind == "cr":
                        rid = rid_cr(cfg, "main", ds, seed) if bb == cfg.backbone else rid_cr(cfg, "backbone", ds, seed, bb_short(bb))
                    else:
                        rid = f"main_{kind}_{ds}_s{seed}" if bb == cfg.backbone else f"backbone_{kind}_{bb_short(bb)}_{ds}_s{seed}"
                    arr_b, meta_b = execute_and_cache(rid, kind, ds, seed, cfg, timer, backbone=bb)
                    assert meta_b is not None
                    if kind == "vanilla":
                        bb_rows.append({"Dataset": ds, "Backbone": bb_short(bb), "Model": "Vanilla", **meta_b["raw_metrics"]})  # type: ignore[arg-type]
                        bb_rows.append({"Dataset": ds, "Backbone": bb_short(bb), "Model": "Vanilla + TS", **meta_b["ts_metrics"]})  # type: ignore[arg-type]
                    else:
                        bb_rows.append(
                            {
                                "Dataset": ds,
                                "Backbone": bb_short(bb),
                                "Model": "CR-IT2-Former",
                                **meta_b["ts_metrics"],  # type: ignore[arg-type]
                                **radius_quality(arr_b),
                            }
                        )

    bb_df = pd.DataFrame(bb_rows)
    bb_df.to_csv(os.path.join(cfg.tab_dir, "backbone_results.csv"), index=False)
    print(bb_df.round(4).to_string(index=False))
    return bb_df
