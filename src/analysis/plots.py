"""Visualization and summary chart generation for benchmark experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..problems.functions import BenchmarkFunction, get_benchmark_functions

OUTPUT_DIR = Path("outputs")
RESULTS_DIR = OUTPUT_DIR / "results"
IMAGES_DIR = OUTPUT_DIR / "images"
ALGORITHMS = ("GA", "PSO", "CSO", "SFLA")
ALGO_COLORS = {
    "GA": "#e41a1c",
    "PSO": "#377eb8",
    "CSO": "#4daf4a",
    "SFLA": "#ff7f0e",
}
SUMMARY_TABLE_COLUMNS = [
    ("mean_best_value", "Mean"),
    ("std_best_value", "Std"),
    ("best_run_value", "Best"),
    ("median_best_value", "Median"),
    ("avg_runtime_sec", "Avg time"),
    ("success_rate", "Success %"),
    ("mean_time_to_threshold_fe", "Mean TTT"),
    ("ert_fe", "ERT"),
    ("mean_auc_fe", "AUC"),
]


def configure_output_dirs(output_dir: Path) -> None:
    global OUTPUT_DIR, RESULTS_DIR, IMAGES_DIR
    OUTPUT_DIR = Path(output_dir)
    RESULTS_DIR = OUTPUT_DIR / "results"
    IMAGES_DIR = OUTPUT_DIR / "images"


def ensure_images_dir() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def _with_dimension(meta: BenchmarkFunction, dim: int) -> BenchmarkFunction:
    if meta.identifier == "F7":
        return meta
    global_minimum = np.full(dim, meta.lower_bound) if meta.identifier == "F2" else np.zeros(dim)
    return BenchmarkFunction(
        identifier=meta.identifier,
        name=meta.name,
        function=meta.function,
        dimension=dim,
        lower_bound=meta.lower_bound,
        upper_bound=meta.upper_bound,
        global_minimum=global_minimum,
        global_minimum_value=meta.global_minimum_value,
        modality=meta.modality,
    )


def available_functions() -> List[BenchmarkFunction]:
    metas: List[BenchmarkFunction] = []
    registry = {meta.identifier: meta for meta in get_benchmark_functions()}
    if not RESULTS_DIR.exists():
        return metas
    for func_dir in RESULTS_DIR.iterdir():
        if not func_dir.is_dir():
            continue
        base_meta = registry.get(func_dir.name)
        if base_meta is None:
            continue
        for dim_dir in func_dir.glob("D*"):
            try:
                dim = int(dim_dir.name[1:])
            except ValueError:
                continue
            metas.append(_with_dimension(base_meta, dim))
    metas.sort(key=lambda item: (item.identifier, item.dimension))
    return metas


def load_summary_dataframe(metas: Iterable[BenchmarkFunction]) -> Optional[pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    for meta in metas:
        for algorithm in ALGORITHMS:
            summary_file = RESULTS_DIR / meta.identifier / f"D{meta.dimension}" / algorithm / "summary.csv"
            if summary_file.exists():
                df = pd.read_csv(summary_file)
                if not df.empty:
                    row = df.iloc[0].to_dict()
                    row["function_name"] = meta.name
                    row.setdefault("dimension", meta.dimension)
                    rows.append(row)
    return pd.DataFrame(rows) if rows else None


def load_runs_dataframe(meta: BenchmarkFunction, algorithm: str) -> Optional[pd.DataFrame]:
    runs_file = RESULTS_DIR / meta.identifier / f"D{meta.dimension}" / algorithm / "runs.csv"
    return pd.read_csv(runs_file) if runs_file.exists() else None


def load_convergence_curves(
    meta: BenchmarkFunction, algorithm: str
) -> List[Tuple[Optional[np.ndarray], np.ndarray]]:
    algo_dir = RESULTS_DIR / meta.identifier / f"D{meta.dimension}" / algorithm
    curves: List[Tuple[Optional[np.ndarray], np.ndarray]] = []
    for y_path in sorted(algo_dir.glob("convergence_y_run_*.npy")):
        run_id = y_path.stem.replace("convergence_y_run_", "")
        x_path = algo_dir / f"convergence_x_run_{run_id}.npy"
        y_vals = np.load(y_path)
        x_vals = np.load(x_path) if x_path.exists() else None
        curves.append((x_vals, y_vals))
    return curves


def compute_average_curve(
    curves: Sequence[Tuple[np.ndarray, np.ndarray]], target_len: Optional[int] = None
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not curves:
        return None
    lengths = [len(curve[1]) for curve in curves if curve[1].size > 0]
    if not lengths:
        return None
    min_len = min(lengths) if target_len is None else min(target_len, min(lengths))
    base_x = next((x[:min_len] for x, y in curves if y.size >= min_len), None)
    if base_x is None:
        return None

    stacked: List[np.ndarray] = []
    for x_vals, y_vals in curves:
        if y_vals.size < min_len:
            continue
        x_slice, y_slice = x_vals[:min_len], y_vals[:min_len]
        if np.array_equal(x_slice, base_x):
            stacked.append(y_slice)
        else:
            stacked.append(np.interp(base_x, x_slice, y_slice))
    if not stacked:
        return None
    return base_x, np.mean(np.vstack(stacked), axis=0)


def save_figure(fig: plt.Figure, filename: str) -> None:
    ensure_images_dir()
    fig.savefig(IMAGES_DIR / filename, dpi=200)


def _format_summary_value(column: str, value: float) -> str:
    if column == "success_rate" or "time_to_threshold" in column or "ert" in column or "fe_used" in column:
        return f"{value:.1f}"
    if "runtime" in column:
        return f"{value:.2f}"
    if "auc" in column:
        return f"{value:.3e}"
    if "value" in column:
        return f"{value:.4e}"
    return f"{value:.4f}"


def _available_summary_columns(summary_df: pd.DataFrame) -> List[Tuple[str, str]]:
    return [(col, label) for col, label in SUMMARY_TABLE_COLUMNS if col in summary_df.columns]


def show_table_figure(
    data: List[List[str]],
    columns: Sequence[str],
    title: str,
    filename: Optional[str] = None,
    show: bool = True,
    save: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.axis("off")
    table = ax.table(cellText=data, colLabels=columns, loc="center")
    table.scale(1, 1.5)
    fig.suptitle(title)
    fig.tight_layout()
    if save and filename:
        save_figure(fig, filename)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_algorithm_summary_table(
    meta: BenchmarkFunction, summary_df: pd.DataFrame, algorithm: str, show: bool = True, save: bool = False
) -> None:
    mask = (
        (summary_df["function"] == meta.identifier)
        & (summary_df["dimension"] == meta.dimension)
        & (summary_df["algorithm"] == algorithm)
    )
    subset = summary_df.loc[mask]
    if subset.empty:
        return
    cols = _available_summary_columns(summary_df)
    if not cols:
        return
    data = [[_format_summary_value(col, float(subset.iloc[0][col])) for col, _ in cols]]
    show_table_figure(
        data,
        [label for _, label in cols],
        f"{algorithm} summary for {meta.identifier} - {meta.name} (D{meta.dimension})",
        f"{meta.identifier}_D{meta.dimension}_{algorithm}_summary_table.png",
        show=show,
        save=save,
    )


def plot_algorithm_convergence(
    meta: BenchmarkFunction, algorithm: str, show: bool = True, save: bool = False
) -> None:
    curves = load_convergence_curves(meta, algorithm)
    if not curves:
        return
    runs_df = load_runs_dataframe(meta, algorithm)
    pop_size = int(runs_df.iloc[0]["pop_size"]) if runs_df is not None and "pop_size" in runs_df else 1
    fe_curves = [
        ((np.arange(len(y)) + 1) * pop_size if x is None or x.size == 0 else x, y)
        for x, y in curves
    ]
    avg = compute_average_curve(fe_curves)
    if avg is None:
        return
    x, avg_curve = avg
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, avg_curve, label=f"{algorithm} average best", color=ALGO_COLORS.get(algorithm))
    ax.set_title(f"{algorithm} convergence - {meta.identifier} (D{meta.dimension})")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best value")
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    if save:
        save_figure(fig, f"{meta.identifier}_D{meta.dimension}_{algorithm}_convergence.png")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_joint_convergence(
    meta: BenchmarkFunction, algorithms: Sequence[str] = ALGORITHMS, show: bool = True, save: bool = False
) -> None:
    curves_by_algo: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for algorithm in algorithms:
        curves = load_convergence_curves(meta, algorithm)
        if not curves:
            continue
        runs_df = load_runs_dataframe(meta, algorithm)
        pop_size = int(runs_df.iloc[0]["pop_size"]) if runs_df is not None and "pop_size" in runs_df else 1
        fe_curves = [
            ((np.arange(len(y)) + 1) * pop_size if x is None or x.size == 0 else x, y)
            for x, y in curves
        ]
        avg = compute_average_curve(fe_curves)
        if avg is not None:
            curves_by_algo[algorithm] = avg

    if len(curves_by_algo) < 2:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    for algorithm, (avg_x, avg_curve) in curves_by_algo.items():
        ax.plot(avg_x, avg_curve, label=algorithm, color=ALGO_COLORS.get(algorithm))
    ax.set_title(f"Algorithm convergence - {meta.identifier} (D{meta.dimension})")
    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best value")
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    if save:
        save_figure(fig, f"{meta.identifier}_D{meta.dimension}_convergence_comparison.png")
    if show:
        plt.show()
    else:
        plt.close(fig)


def show_per_function_comparisons(
    metas: Iterable[BenchmarkFunction], summary_df: pd.DataFrame, show: bool = True, save: bool = False
) -> None:
    for meta in metas:
        subset = summary_df[
            (summary_df["function"] == meta.identifier) & (summary_df["dimension"] == meta.dimension)
        ]
        available = [algo for algo in ALGORITHMS if algo in set(subset["algorithm"])]
        if len(available) < 2:
            continue
        cols = _available_summary_columns(summary_df)
        data = [
            [algo] + [_format_summary_value(col, float(subset[subset["algorithm"] == algo].iloc[0][col])) for col, _ in cols]
            for algo in available
        ]
        show_table_figure(
            data,
            ["Algorithm"] + [label for _, label in cols],
            f"Algorithm comparison - {meta.identifier} (D{meta.dimension})",
            f"{meta.identifier}_D{meta.dimension}_algorithm_comparison_table.png",
            show=show,
            save=save,
        )
        plot_joint_convergence(meta, algorithms=available, show=show, save=save)


def show_global_algorithm_comparison(
    summary_df: pd.DataFrame, algorithms: Sequence[str] = ALGORITHMS, show: bool = True, save: bool = False
) -> None:
    subset = summary_df[summary_df["algorithm"].isin(algorithms)]
    if subset.empty:
        return
    functions = sorted(subset["function"].unique())
    present_algos = [a for a in algorithms if a in set(subset["algorithm"])]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(functions))
    width = 0.8 / max(1, len(present_algos))
    offset_base = (len(present_algos) - 1) / 2.0

    for idx, algorithm in enumerate(present_algos):
        algo_subset = subset[subset["algorithm"] == algorithm].set_index("function")
        values = algo_subset.reindex(functions)["mean_best_value"].to_numpy()
        ax.bar(x + (idx - offset_base) * width, values, width, label=algorithm, color=ALGO_COLORS.get(algorithm))

    ax.set_xticks(x)
    ax.set_xticklabels(functions)
    ax.set_ylabel("Average best value")
    ax.set_title("Global algorithm performance comparison")
    ax.set_yscale("symlog", linthresh=1e-12)
    ax.legend()
    fig.tight_layout()
    if save:
        save_figure(fig, "global_algorithm_mean_comparison.png")
    if show:
        plt.show()
    else:
        plt.close(fig)


def save_all_results(
    metas: Sequence[BenchmarkFunction], summary_df: pd.DataFrame, output_dir: Path = Path("outputs")
) -> Path:
    configure_output_dirs(output_dir)
    ensure_images_dir()
    present_algos = [a for a in ALGORITHMS if a in set(summary_df["algorithm"])]
    for algorithm in present_algos:
        for meta in metas:
            plot_algorithm_summary_table(meta, summary_df, algorithm, show=False, save=True)
            plot_algorithm_convergence(meta, algorithm, show=False, save=True)
    show_per_function_comparisons(metas, summary_df, show=False, save=True)
    show_global_algorithm_comparison(summary_df, algorithms=present_algos, show=False, save=True)
    return IMAGES_DIR
