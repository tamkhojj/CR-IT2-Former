"""Publication-ready LaTeX table builders and Matplotlib figure generators."""

from .figures import generate_all_figures
from .latex_tables import generate_all_tables

__all__ = ["generate_all_figures", "generate_all_tables"]
