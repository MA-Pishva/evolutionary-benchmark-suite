"""Visualization, trajectory animation, and statistical significance testing."""

from .animations import animate_algorithm_2d, animate_algorithm_3d, generate_grid
from .plots import available_functions, load_summary_dataframe, save_all_results
from .stats_tests import run_stats

__all__ = [
    "generate_grid",
    "animate_algorithm_2d",
    "animate_algorithm_3d",
    "available_functions",
    "load_summary_dataframe",
    "save_all_results",
    "run_stats",
]
