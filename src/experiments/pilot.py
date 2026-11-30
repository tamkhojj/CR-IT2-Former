"""Optional pilot selection comparing decoupled PUA (v4) vs. coupled PUA (v3) on validation via 2-fold CV."""

import json
import os

import pandas as pd

from src.config import ExperimentConfig
from src.engine.cache import ckpt_cr, load_raw_run, rid_cr, run_done
from src.engine.calibration import val_two_fold
from src.engine.trainer import execute_and_cache
from src.utils.runtime import Timer


def run_pilot_comparison(cfg: ExperimentConfig, timer: Timer) -> None:
    """Compare cfg.cr_tag against cfg.cr_tag_prev strictly on 2-fold validation CV and update cfg in place."""
    dec_path = os.path.join(cfg.tab_dir, "pilot_decision.json")
    if cfg.run_pilot and cfg.cr_tag != cfg.cr_tag_prev:
        prev_ok = all(
            run_done(cfg, f"{cfg.cr_tag_prev}_main_cr_{ds}_s{cfg.seeds[0]}")
            for ds in cfg.pilot_datasets
            if ds in cfg.datasets
        )
        if prev_ok:
            print(f"[{timer.elapsed()}] PILOT: {cfg.cr_tag} vs {cfg.cr_tag_prev} on VALIDATION (seed {cfg.seeds[0]})")
            prow = []
            for ds in [d for d in cfg.pilot_datasets if d in cfg.datasets]:
                execute_and_cache(
                    rid_cr(cfg, "main", ds, cfg.seeds[0]),
                    "cr",
                    ds,
                    cfg.seeds[0],
                    cfg,
                    timer,
                    backbone=cfg.backbone,
                    save_ckpt_name=ckpt_cr(cfg, ds, cfg.seeds[0]),
                )
                for tag in (cfg.cr_tag_prev, cfg.cr_tag):
                    arr, _ = load_raw_run(cfg, f"{tag}_main_cr_{ds}_s{cfg.seeds[0]}")
                    assert arr is not None
                    prow.append({"Dataset": ds, "Version": tag, **val_two_fold(arr, ece_bins=cfg.ece_bins)})

            pilot_df = pd.DataFrame(prow)
            pilot_df.to_csv(os.path.join(cfg.tab_dir, "pilot_version_comparison.csv"), index=False)
            print(pilot_df.round(4).to_string(index=False))

            mean = pilot_df.groupby("Version")[["val_F1", "val_NLL", "val_ECE", "val_AUROC_radius"]].mean()
            new_better = (
                (mean.loc[cfg.cr_tag, "val_NLL"] < mean.loc[cfg.cr_tag_prev, "val_NLL"])
                and (mean.loc[cfg.cr_tag, "val_AUROC_radius"] >= mean.loc[cfg.cr_tag_prev, "val_AUROC_radius"] - 0.02)
                and (mean.loc[cfg.cr_tag, "val_ECE"] <= mean.loc[cfg.cr_tag_prev, "val_ECE"] + 0.002)
            )
            print(mean.round(4).to_string())
            if new_better:
                print(f"=> Selected {cfg.cr_tag} for all CR-IT2-Former experiments.")
            else:
                print(f"=> {cfg.cr_tag} did not improve on validation. Keeping {cfg.cr_tag_prev}.")
                cfg.cr_tag = cfg.cr_tag_prev
                cfg.pua_decoupled = False

            with open(dec_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "chosen": cfg.cr_tag,
                        "criterion": "lower 2-fold validation NLL, radius AUROC not lower by >0.02, and val ECE not higher by >0.002",
                        "means": mean.round(6).to_dict(),
                    },
                    f,
                    indent=2,
                )
        else:
            print(f"   No cached {cfg.cr_tag_prev} runs found for pilot comparison; proceeding with {cfg.cr_tag}.")
    elif os.path.exists(dec_path) and cfg.run_pilot:
        with open(dec_path, encoding="utf-8") as f:
            dec = json.load(f)["chosen"]
        if dec != cfg.cr_tag:
            cfg.cr_tag = dec
            cfg.pua_decoupled = dec != cfg.cr_tag_prev
