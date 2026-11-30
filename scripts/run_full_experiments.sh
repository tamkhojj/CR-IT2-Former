#!/usr/bin/env bash
set -euo pipefail

# Run full experimental suite (Experiments B-F + LaTeX tables + figures)
python3 run_all.py --stages main ablation backbones sensitivity robustness report

# Uncomment below to also run Experiment A (Table 15 computational efficiency benchmark)
# python3 run_all.py --stages efficiency report
