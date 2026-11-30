"""Experiment E: Hyperparameter sensitivity analysis (Section 4.7, Figure 4)."""

import os

import pandas as pd

from src.config import ExperimentConfig
from src.engine.cache import load_run, rid_cr
from src.engine.calibration import metrics_of, radius_quality, sigmoid_np
from src.engine.trainer import execute_and_cache
from src.utils.runtime import Timer

SENS_INIT_BIAS = [-8.0, -6.0, -4.0, -1.0]
SENS_BETA = [0.01, 0.05, 0.15, 0.50]
SENS_T_SCALES = [0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0]


def run_sensitivity_study(cfg: ExperimentConfig, timer: Timer) -> pd.DataFrame:
    """Sweep initial radius bias b_init, radius regularization beta, and temperature multiplier."""
    print(f"[{timer.elapsed()}] EXPERIMENT E: HYPERPARAMETER SENSITIVITY")
    ds, seed = cfg.sensitivity_dataset, cfg.sensitivity_seeds[0]
    sens_rows = []

    for b_init in SENS_INIT_BIAS:
        rid = rid_cr(cfg, "main", ds, seed) if b_init == cfg.init_bias else rid_cr(cfg, "sens", ds, seed, f"bias{b_init}")
        arr_s, meta_s = execute_and_cache(rid, "cr", ds, seed, cfg, timer, backbone=cfg.backbone, model_cfg={"init_bias": b_init})
        assert meta_s is not None
        sens_rows.append({"Param": "init_bias", "Value": b_init, **meta_s["ts_metrics"], **radius_quality(arr_s)})  # type: ignore[arg-type]

    for beta in SENS_BETA:
        rid = rid_cr(cfg, "main", ds, seed) if beta == cfg.radius_reg_beta else rid_cr(cfg, "sens", ds, seed, f"beta{beta}")
        arr_s, meta_s = execute_and_cache(rid, "cr", ds, seed, cfg, timer, backbone=cfg.backbone, model_cfg={"radius_reg_beta": beta})
        assert meta_s is not None
        sens_rows.append({"Param": "beta", "Value": beta, **meta_s["ts_metrics"], **radius_quality(arr_s)})  # type: ignore[arg-type]

    arr_f, meta_f = load_run(cfg, rid_cr(cfg, "main", ds, seed))
    assert arr_f is not None and meta_f is not None
    T_opt = float(meta_f["T"])
    for m in SENS_T_SCALES:
        m_t = metrics_of(
            sigmoid_np(arr_f["test_logit"] / (T_opt * m)),
            arr_f["y_test"],
            arr_f["test_radius"],
            ece_bins=cfg.ece_bins,
        )
        sens_rows.append({"Param": "T_scale", "Value": m, **m_t, "Note": "fitted on validation" if m == 1.0 else ""})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(cfg.tab_dir, "sensitivity_results.csv"), index=False)
    print(sens_df.round(4).to_string(index=False))
    return sens_df
