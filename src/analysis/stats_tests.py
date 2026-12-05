"""Non-parametric statistical comparison (Friedman & pairwise Wilcoxon with Holm correction)."""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

ALGORITHMS = ("GA", "PSO", "CSO", "SFLA")


def _discover_function_dims(results_dir: Path) -> List[Tuple[str, int]]:
    combos: List[Tuple[str, int]] = []
    if not results_dir.exists():
        return combos
    for func_dir in results_dir.iterdir():
        if not func_dir.is_dir():
            continue
        for dim_dir in func_dir.glob("D*"):
            try:
                dim = int(dim_dir.name[1:])
            except ValueError:
                continue
            combos.append((func_dir.name, dim))
    combos.sort()
    return combos


def _load_runs(results_dir: Path, func_id: str, dim: int, algorithm: str) -> Optional[pd.DataFrame]:
    path = results_dir / func_id / f"D{dim}" / algorithm / "runs.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "seed" not in df.columns or "best_value" not in df.columns:
        return None
    return df[["seed", "best_value"]].copy()


def _align_by_seed(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    merged = df_a.merge(df_b, on="seed", suffixes=("_a", "_b"))
    return merged["best_value_a"].to_numpy(), merged["best_value_b"].to_numpy()


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (x.size * y.size))


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = min(1.0, (m - rank) * pvals[idx])
    for i in range(1, m):
        adjusted[order[i]] = max(adjusted[order[i]], adjusted[order[i - 1]])
    return adjusted.tolist()


def _pairwise_tests(data: Dict[str, pd.DataFrame]) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for algo_a, algo_b in combinations(sorted(data.keys()), 2):
        a_vals, b_vals = _align_by_seed(data[algo_a], data[algo_b])
        if a_vals.size < 2:
            continue
        try:
            stat, p_value = wilcoxon(a_vals, b_vals, zero_method="pratt")
        except ValueError:
            stat, p_value = 0.0, 1.0
        delta = _cliffs_delta(a_vals, b_vals)
        mean_diff = float(np.mean(a_vals - b_vals))
        better = algo_a if mean_diff < 0 else (algo_b if mean_diff > 0 else "tie")
        results.append(
            {
                "algorithm_a": algo_a,
                "algorithm_b": algo_b,
                "n": int(a_vals.size),
                "statistic": float(stat),
                "p_value": float(p_value),
                "p_holm": float("nan"),
                "delta": delta,
                "better": better,
            }
        )
    adjusted = _holm_bonferroni([float(row["p_value"]) for row in results])
    for row, p_corr in zip(results, adjusted):
        row["p_holm"] = float(p_corr)
    return results


def _friedman_test(data: Dict[str, pd.DataFrame]) -> Optional[Dict[str, object]]:
    if len(data) < 3:
        return None
    seeds = None
    for df in data.values():
        seed_set = set(df["seed"].tolist())
        seeds = seed_set if seeds is None else seeds.intersection(seed_set)
    if not seeds or len(seeds) < 2:
        return None
    common_seeds = sorted(seeds)
    algos = sorted(data.keys())
    matrix = np.column_stack(
        [data[algo].set_index("seed").loc[common_seeds]["best_value"].to_numpy() for algo in algos]
    )
    stat, p_value = friedmanchisquare(*[matrix[:, i] for i in range(matrix.shape[1])])
    ranks = np.apply_along_axis(rankdata, 1, matrix)
    return {
        "algorithms": algos,
        "statistic": float(stat),
        "p_value": float(p_value),
        "avg_ranks": np.mean(ranks, axis=0),
        "n": int(matrix.shape[0]),
    }


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_stats(results_dir: Path, algorithms: Sequence[str] = ALGORITHMS) -> List[Path]:
    """Compute pairwise Wilcoxon and Friedman rank tests over saved runs."""
    generated: List[Path] = []
    combos = _discover_function_dims(results_dir)
    global_ranks: Dict[str, List[float]] = {}

    for func_id, dim in combos:
        data: Dict[str, pd.DataFrame] = {}
        for algo in algorithms:
            df = _load_runs(results_dir, func_id, dim, algo)
            if df is not None:
                data[algo] = df
        if len(data) < 2:
            continue

        pairwise = _pairwise_tests(data)
        if pairwise:
            out_path = results_dir / func_id / f"D{dim}" / "stats_pairwise.csv"
            _write_csv(
                out_path,
                pairwise,
                ["algorithm_a", "algorithm_b", "n", "statistic", "p_value", "p_holm", "delta", "better"],
            )
            generated.append(out_path)

        friedman = _friedman_test(data)
        if friedman is not None:
            rank_rows: List[Dict[str, object]] = []
            for algo, rank in zip(friedman["algorithms"], friedman["avg_ranks"]):
                rank_rows.append({"algorithm": algo, "avg_rank": float(rank)})
                global_ranks.setdefault(algo, []).append(float(rank))
            rank_rows.append({"algorithm": "statistic", "avg_rank": friedman["statistic"]})
            rank_rows.append({"algorithm": "p_value", "avg_rank": friedman["p_value"]})
            out_path = results_dir / func_id / f"D{dim}" / "stats_friedman.csv"
            _write_csv(out_path, rank_rows, ["algorithm", "avg_rank"])
            generated.append(out_path)

    if global_ranks:
        rows = [
            {"algorithm": algo, "average_rank": float(np.mean(ranks)), "groups": int(len(ranks))}
            for algo, ranks in sorted(global_ranks.items())
        ]
        out_path = results_dir / "global_ranks.csv"
        _write_csv(out_path, rows, ["algorithm", "average_rank", "groups"])
        generated.append(out_path)

    return generated
