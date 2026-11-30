"""Modular experiment suites corresponding to Sections 4.3–4.10 of the manuscript."""

from .ablation import run_ablation_study
from .backbones import run_backbone_study
from .efficiency import run_efficiency_benchmark
from .main_benchmark import run_main_benchmark
from .pilot import run_pilot_comparison
from .robustness import run_robustness_suite
from .sensitivity import run_sensitivity_study

__all__ = [
    "run_ablation_study",
    "run_backbone_study",
    "run_efficiency_benchmark",
    "run_main_benchmark",
    "run_pilot_comparison",
    "run_robustness_suite",
    "run_sensitivity_study",
]
