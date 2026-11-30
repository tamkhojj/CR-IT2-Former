# CR-IT2-Former: A Center-Radius Parameterized Interval Type-2 Fuzzy Transformer for Robust Sentence-level Sentiment Analysis

Official PyTorch implementation of **CR-IT2-Former**, a Transformer architecture in which every token carries a semantic center and a learned, IT2FS-inspired uncertainty radius propagated through dense center-radius arithmetic, Radius-Propagating Self-Attention, logit-space Gaussian likelihood training (PUA loss), and a radius-dependent temperature predictive rule.

---

## Architecture Overview

![CR-IT2-Former Architecture](assets/method.png)

CR-IT2-Former augments a pre-trained language model backbone (`DeBERTa-v3-base`, `RoBERTa-base`, or `BERT-base`) with four core components:

1. **Uncertainty Injection (`Radius Adapter`):** Maps each contextualized token embedding $H_c$ to a strictly positive uncertainty radius $H_r = \text{Softplus}(\tanh(H_c W_1 + b_1) W_2 + b_2)$.
2. **Center-Radius Linear Arithmetic:** Replaces piecewise Min-Max fuzzy operations with smooth midpoint-radius propagation $y_c = W_c x_c + b_c$ and $y_r = |W_c| x_r + W_r |x_c| + W_r x_r + b_r$, providing dense gradients throughout deep layers.
3. **Radius-Propagating Self-Attention ($L=2$ blocks):** Penalizes attention scores involving uncertain token pairs via $E_{ij} = \frac{Q_{c,i} K_{c,j}^\top}{\sqrt{d_k}} - \gamma\,\text{Softplus}(\bar{Q}_{r,i} + \bar{K}_{r,j})$ and accumulates value uncertainty plus attention Shannon entropy into the output radius.
4. **Context-Aware Type Reduction & Radius-Dependent Temperature:** Produces a logit-space interval $[y_c - y_r, y_c + y_r]$ trained jointly with smoothed BCE and $\beta$-NLL weighted PUA loss, then converts it into a calibrated probability via $p = \sigma\!\left(\frac{y_c}{a + b\,y_r}\right)$ with $(a, b)$ fitted strictly on the validation set.

---

##  Experimental Results

### 1. Main Benchmark Results (DeBERTa-v3-base, mean over 3 seeds)

CR-IT2-Former achieves the **lowest ECE (#1/9) on all four datasets** and the **lowest NLL (#1/9) on three of four datasets**—outperforming post-hoc Temperature/Vector Scaling, MC Dropout ($T=10$), Deep Ensemble ($M=5$), EDL, and T1/IT2-Fuzzy baselines while requiring only a **single forward pass**.

| Dataset | Method | Acc | Macro-F1 | ECE (↓) | NLL (↓) | Brier (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Amazon** | DeBERTa-v3 (Vanilla) | 0.9682 | 0.9682 | 0.0253 | 0.1058 | 0.0262 |
| | + Temperature Scaling | 0.9682 | 0.9682 | 0.0194 | 0.1047 | 0.0264 |
| | MC Dropout ($T=10$) | 0.9682 | 0.9682 | 0.0261 | 0.1065 | 0.0254 |
| | Deep Ensemble ($M=5$) | **0.9696** | **0.9696** | 0.0222 | 0.1000 | **0.0245** |
| | IT2-Fuzzy Adapter (EKM) | 0.9676 | 0.9676 | 0.0830 | 0.1664 | 0.0337 |
| | **CR-IT2-Former (ours)** | 0.9684 | 0.9684 | **0.0052** | **0.0940** | **0.0245** |
| **Airline Twitter** | DeBERTa-v3 (Vanilla) | 0.9611 | 0.9401 | 0.0223 | 0.1293 | 0.0326 |
| | + Temperature Scaling | 0.9611 | 0.9401 | 0.0183 | 0.1297 | 0.0328 |
| | MC Dropout ($T=10$) | 0.9593 | 0.9367 | 0.0264 | 0.1312 | 0.0329 |
| | Deep Ensemble ($M=5$) | **0.9619** | **0.9411** | 0.0281 | 0.1230 | **0.0311** |
| | IT2-Fuzzy Adapter (EKM) | 0.9544 | 0.9294 | 0.2292 | 0.3539 | 0.0925 |
| | **CR-IT2-Former (ours)** | 0.9608 | 0.9396 | **0.0134** | **0.1176** | 0.0312 |
| **Sentiment140** | DeBERTa-v3 (Vanilla) | 0.8759 | 0.8759 | 0.0348 | 0.3021 | 0.0917 |
| | + Temperature Scaling | 0.8759 | 0.8759 | 0.0276 | 0.2994 | 0.0907 |
| | MC Dropout ($T=10$) | 0.8766 | 0.8766 | 0.0206 | 0.2960 | 0.0897 |
| | Deep Ensemble ($M=5$) | **0.8794** | **0.8794** | 0.0290 | **0.2925** | **0.0887** |
| | IT2-Fuzzy Adapter (EKM) | 0.8723 | 0.8723 | 0.0734 | 0.3492 | 0.1011 |
| | **CR-IT2-Former (ours)** | 0.8759 | 0.8759 | **0.0102** | 0.2942 | 0.0902 |
| **T4SA** | DeBERTa-v3 (Vanilla) | 0.9906 | 0.9893 | 0.0209 | 0.0440 | 0.0079 |
| | + Temperature Scaling | 0.9906 | 0.9893 | 0.0052 | 0.0357 | 0.0081 |
| | MC Dropout ($T=10$) | 0.9912 | 0.9900 | 0.0253 | 0.0475 | 0.0075 |
| | Deep Ensemble ($M=5$) | **0.9915** | **0.9903** | 0.0192 | 0.0407 | **0.0070** |
| | IT2-Fuzzy Adapter (EKM) | 0.9872 | 0.9853 | 0.0787 | 0.1162 | 0.0176 |
| | **CR-IT2-Former (ours)** | 0.9906 | 0.9893 | **0.0021** | **0.0289** | 0.0071 |

### 2. Key Takeaways

- **Calibration Gains:** Reduces ECE by **40%–90%** over Vanilla DeBERTa-v3 and by **27%–73%** over Temperature Scaling, and is significantly better calibrated than a 5-member Deep Ensemble on all 4 datasets ($p \le 0.028$, paired bootstrap).
- **Backbone Generality:** Achieves the **lowest ECE and lowest NLL across all 12/12 combinations** of 3 backbones (`BERT-base`, `RoBERTa-base`, `DeBERTa-v3-base`) × 4 datasets.
- **Noise Robustness & Error Detection:** Output radius grows monotonically by **1.30×–2.76×** under 0%→50% character noise while maintaining markedly lower ECE than Vanilla + TS at 50% noise (`0.033` vs `0.061` on Amazon; `0.022` vs `0.042` on Sentiment140; `0.076` vs `0.111` on T4SA). Misclassified samples exhibit **1.9×–20.6×** larger token radius after CR Block 2 (`AUROC 0.829–0.943`).
- **Computational Efficiency (RTX 3090 Ti, batch size 32, seq len 128):** Adds only **6.1% parameters** (`195.1M` vs `183.8M`) and runs at **32.5 ms/batch** (`984 sent./s`, `1.25 GB` inference VRAM)—**3.9× faster** than Deep Ensemble (`127.0 ms/batch`, `4.66 GB` VRAM) and **8.2× faster** than MC Dropout (`267.3 ms/batch`).

---

## Repository Structure

```text
CR-IT2-Former/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── run_all.py                         # Main CLI entrypoint for all experiments & reporting
├── assets/
│   └── architecture.jpg               # CR-IT2-Former architecture diagram
├── configs/
│   └── default_config.yaml            # Reference hyperparameters (Section 4.1.4)
├── scripts/
│   ├── run_smoke_test.sh              # Fast sanity check on AirlineTwitter (~5-10 min)
│   └── run_full_experiments.sh        # Full benchmark & report generation script
└── src/
    ├── config.py                      # ExperimentConfig dataclass, paths, defaults
    ├── data/
    │   ├── loaders.py                 # Direct loaders for Amazon, AirlineTwitter, Sentiment140, T4SA
    │   └── dataset.py                 # Tokenization cache, EncodedDataset, DataLoader helpers
    ├── models/
    │   ├── cr_it2_former.py           # CenterRadiusLinear, RadiusPropagatingAttention, CRBlock, CRIT2Former
    │   ├── baselines.py               # Vanilla, EDL, T1-Fuzzy, IT2-Fuzzy (batched GPU EKM)
    │   └── factory.py                 # Unified model factory & parameter counter
    ├── losses/
    │   └── objectives.py              # PUALoss (Eq. 18), Dual-Stream loss (Eq. 19), EDL loss
    ├── engine/
    │   ├── calibration.py             # Metrics (ECE/NLL/Brier), TS, VS, Eq. 20, 2-fold CV, bootstrap
    │   ├── cache.py                   # Disk caching (.npz/.json/.pt) with automatic resume/skip
    │   └── trainer.py                 # FP16 mixed-precision trainer, MC Dropout inference, smoke test
    ├── experiments/
    │   ├── efficiency.py              # Exp A: Computational cost benchmark (Table 15)
    │   ├── pilot.py                   # Optional v4 vs v3 2-fold validation pilot
    │   ├── main_benchmark.py          # Exp B: 9-model benchmark + Deep Ensemble + bootstrap (Tables 6-8)
    │   ├── ablation.py                # Exp C: 9-variant ablation study, 3 seeds (Table 11)
    │   ├── backbones.py               # Exp D: Multi-backbone study (Tables 9-10)
    │   ├── sensitivity.py             # Exp E: Hyperparameter sensitivity (Figure 4)
    │   └── robustness.py              # Exp F: Character noise, 12-pair OOD, stage-wise radius, case study
    ├── reporting/
    │   ├── latex_tables.py            # Generates all .tex tables & paper configuration JSON
    │   └── figures.py                 # Generates Figures 2-7 and diagnostic plots (PNG & PDF)
    └── utils/
        └── runtime.py                 # Deterministic seeding, CUDA setup, GPU cleanup, timer
```

---

## Installation

A CUDA-capable GPU is recommended (tested on NVIDIA RTX 3090 Ti / RTX 4090, 24 GB VRAM).

```bash
git clone <your-repo-url>
cd CR-IT2-Former
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on `huggingface_hub`:** `transformers` 4.x requires `huggingface_hub < 1.0`. This constraint is already enforced in `requirements.txt`.

### Datasets

All datasets are downloaded automatically on first run (without requiring the `datasets` library) and cached under `data/` and `cache_tokenized/`:
- **Amazon Polarity**, **Twitter US Airline**, and **Sentiment140** are fetched directly from HuggingFace Hub / Kaggle.
- **T4SA**: Place `raw_tweets_text.csv` and `t4sa_text_sentiment.tsv` inside `data/T4SA/`, or configure Kaggle credentials (`~/.kaggle/kaggle.json`) for automatic download from `sandeepkumarkushwaha/t4sa-dataset`.

---

## Usage

Every completed run is automatically cached in `results/runs/` and `results/checkpoints/`. Re-running any command safely skips already completed runs (`[SKIP]`).

### 1. Quick Smoke Test (~5–10 minutes on GPU)
Verify the environment, loss stability, and radius error separation on `AirlineTwitter`:
```bash
python3 run_all.py --smoke-test
# or: bash scripts/run_smoke_test.sh
```

### 2. Reproduce All Paper Experiments (Experiments B–F + Tables + Figures)
```bash
python3 run_all.py
# or: bash scripts/run_full_experiments.sh
```

### 3. Run Specific Stages or Subsets
```bash
# Run only computational efficiency benchmark (Table 15)
python3 run_all.py --stages efficiency report

# Re-run robustness/OOD evaluation and regenerate figures & LaTeX tables from cached checkpoints
python3 run_all.py --stages robustness report

# Evaluate on selected datasets or custom seeds
python3 run_all.py --datasets Amazon AirlineTwitter --seeds 42 43 44

# Run optional decoupled-PUA pilot comparison (v4 vs v3 on validation 2-fold CV)
python3 run_all.py --cr-tag v4 --pua-decoupled --run-pilot --stages main report
```

### Outputs
After completion, all artifacts are exported under `results/`:
- `results/tables/*.csv` & `results/tables/*.tex`: All quantitative tables, bootstrap tests, rankings, and LaTeX source tables.
- `results/figures/*.png` & `results/figures/*.pdf`: High-resolution (300 DPI) confusion matrices, reliability diagrams, sensitivity plots, uncertainty analysis, risk-coverage curves, and stage-wise radius propagation charts.
- `results/tables/model_configuration_for_paper.json`: Complete environment and hyperparameter record.

---

## Citation

If you find this code or methodology useful in your research, please cite:

```bibtex
@article{tran2026crit2former,
  title   = {A Center-Radius Parameterized Interval Type-2 Fuzzy Transformer for Robust Sentence-level Sentiment Analysis},
  author  = {Tran, Tam Khoi and Tran, Phuoc},
  journal = {Under review},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
# CR-IT2-Former
