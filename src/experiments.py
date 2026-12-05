"""FE-budgeted experiment runner comparing GA, PSO, CSO, and SFLA."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .algorithms.cso import configure_cso_parameters, run_cso
from .algorithms.ga import configure_ga_parameters, run_ga
from .algorithms.pso import configure_pso_parameters, run_pso
from .algorithms.sfla import configure_sfla_parameters, run_sfla
from .problems.functions import BenchmarkFunction, get_benchmark_functions

DEFAULT_FUNCTION_IDS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
DEFAULT_ALGORITHMS = ("GA", "PSO", "CSO", "SFLA")
DEFAULT_DIMS = (30,)
RUNS_PER_FUNCTION = 30
SUCCESS_EPS_DEFAULT = 1e-3
DEFAULT_FE_BUDGET = 20000
DEFAULT_FE_BUDGETS = {
    "F1": 80000,
    "F2": 200000,
    "F3": 500000,
    "F4": 500000,
    "F5": 500000,
    "F6": 500000,
    "F7": 200000,
}
SEED_BASE = 202401


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clear_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _resolve_sfla_population(config) -> int:
    m = max(1, int(config.memeplex_count))
    if config.memeplex_size is None:
        n = max(2, int(config.population_size // m))
    else:
        n = max(2, int(config.memeplex_size))
    return m * n


def _compute_iteration_budget(fe_budget: int, pop_size: int) -> int:
    if pop_size <= 0:
        return 1
    return max(1, int((fe_budget - pop_size) // max(1, pop_size)))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    trap = getattr(np, "trapezoid", None)
    if trap is None:
        return float(np.trapz(y, x))
    return float(trap(y, x))


def _compute_auc(fe_x: np.ndarray, fe_y: np.ndarray) -> float:
    if fe_x.size == 0 or fe_y.size == 0:
        return float("nan")
    return _trapz(fe_y, fe_x)


def _success_threshold(meta: BenchmarkFunction, success_eps: float) -> float:
    base = float(meta.global_minimum_value)
    return base + float(success_eps) * (1.0 + abs(base))


def _time_to_threshold(fe_x: np.ndarray, fe_y: np.ndarray, threshold: float) -> Optional[int]:
    if fe_x.size == 0 or fe_y.size == 0:
        return None
    hits = np.where(fe_y <= threshold)[0]
    if hits.size == 0:
        return None
    return int(fe_x[int(hits[0])])


def _parse_csv_list(raw: str) -> List[str]:
    return [token.strip() for token in raw.split(",") if token.strip()]


def _parse_int_list(raw: str) -> List[int]:
    return [int(token) for token in _parse_csv_list(raw)]


def _resolve_functions(function_ids: Sequence[str]) -> List[BenchmarkFunction]:
    registry = {meta.identifier: meta for meta in get_benchmark_functions()}
    metas: List[BenchmarkFunction] = []
    for func_id in function_ids:
        if func_id not in registry:
            raise KeyError(f"Unknown function identifier: {func_id}")
        metas.append(registry[func_id])
    return metas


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


def _resolve_dimensions(meta: BenchmarkFunction, dims: Sequence[int]) -> List[int]:
    return [2] if meta.identifier == "F7" else list(dims)


def _resolve_fe_budget(meta: BenchmarkFunction, dim: int, args: argparse.Namespace) -> int:
    if args.fe_budget is not None:
        if meta.identifier == "F7":
            return min(int(args.fe_budget), DEFAULT_FE_BUDGETS.get("F7", int(args.fe_budget)))
        return int(args.fe_budget)
    if args.fe_multiplier is not None:
        return int(args.fe_multiplier) * int(dim)
    base = int(DEFAULT_FE_BUDGETS.get(meta.identifier, DEFAULT_FE_BUDGET))
    if meta.identifier != "F7" and meta.dimension > 0:
        base = int(round(base * (float(dim) / float(meta.dimension))))
    return max(1, base)


def _get_algorithm_budget_params(
    meta: BenchmarkFunction, algorithm: str, fe_budget: int
) -> Tuple[Dict, int, int]:
    if algorithm == "GA":
        config = configure_ga_parameters(meta.identifier)
        pop_size = int(config.population_size)
        iterations = _compute_iteration_budget(fe_budget, pop_size)
        return {"max_generations": iterations}, pop_size, iterations
    if algorithm == "PSO":
        config = configure_pso_parameters(metadata=meta, func_name=meta.identifier)
        pop_size = int(config.swarm_size)
        iterations = _compute_iteration_budget(fe_budget, pop_size)
        return {"max_iterations": iterations}, pop_size, iterations
    if algorithm == "CSO":
        config = configure_cso_parameters(meta.identifier)
        pop_size = int(config.num_cats)
        iterations = _compute_iteration_budget(fe_budget, pop_size)
        return {"max_iterations": iterations}, pop_size, iterations

    config = configure_sfla_parameters(meta.identifier)
    pop_size = _resolve_sfla_population(config)
    iterations = _compute_iteration_budget(fe_budget, pop_size)
    return {"max_iterations": iterations}, pop_size, iterations


def _write_experiment_metadata(
    output_dir: Path,
    function_ids: Iterable[str],
    runs: int,
    seeds: List[int],
    dims: Sequence[int],
    algorithms: Sequence[str],
    args: argparse.Namespace,
) -> None:
    record = {
        "runs_per_function": runs,
        "seed_base": int(args.seed_base),
        "success_eps": float(args.success_eps),
        "seeds": seeds,
        "fe_budget": args.fe_budget,
        "fe_multiplier": args.fe_multiplier,
        "fe_checkpoint": args.fe_checkpoint,
        "function_ids": list(function_ids),
        "dimensions": list(dims),
        "algorithms": list(algorithms),
    }
    path = output_dir / "experiment_metadata.json"
    ensure_directory(path.parent)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def save_run_data(directory: Path, run_id: int, result: Dict, runtime: float, metrics: Dict) -> Dict:
    convergence_x = np.asarray(result.get("fe_curve_x", []), dtype=int)
    convergence_y = np.asarray(result.get("fe_curve_y", result.get("best_curve", [])), dtype=float)

    convergence_x_path = directory / f"convergence_x_run_{run_id:02d}.npy"
    convergence_y_path = directory / f"convergence_y_run_{run_id:02d}.npy"
    np.save(convergence_x_path, convergence_x)
    np.save(convergence_y_path, convergence_y)

    solution_path = directory / f"best_solution_run_{run_id:02d}.npy"
    np.save(solution_path, result["best_solution"])

    record = {
        "run": run_id,
        "best_value": result["best_value"],
        "curve_points": int(convergence_y.size),
        "runtime_sec": runtime,
        "best_solution_file": solution_path.name,
        "convergence_x_file": convergence_x_path.name,
        "convergence_y_file": convergence_y_path.name,
        "history_file": "",
    }
    record.update(metrics)
    return record


def summarize_runs(records: List[Dict], function_id: str, dimension: int, algorithm: str) -> Dict:
    values = np.array([row["best_value"] for row in records], dtype=float)
    curve_points = np.array([row["curve_points"] for row in records], dtype=float)
    runtimes = np.array([row["runtime_sec"] for row in records], dtype=float)
    fe_used = np.array([row["fe_used"] for row in records], dtype=float)
    success_flags = np.array([row["success"] for row in records], dtype=bool)
    aucs = np.array([row["auc_fe"] for row in records], dtype=float)
    time_to_threshold = np.array(
        [row["time_to_threshold_fe"] for row in records if row["time_to_threshold_fe"] is not None],
        dtype=float,
    )
    successes = int(np.sum(success_flags))
    fe_budget = int(records[0]["fe_budget"]) if records else 0
    return {
        "function": function_id,
        "dimension": int(dimension),
        "algorithm": algorithm,
        "mean_best_value": float(np.mean(values)),
        "std_best_value": float(np.std(values)),
        "median_best_value": float(np.median(values)),
        "best_run_value": float(np.min(values)),
        "worst_run_value": float(np.max(values)),
        "avg_curve_points": float(np.mean(curve_points)),
        "avg_runtime_sec": float(np.mean(runtimes)),
        "std_runtime_sec": float(np.std(runtimes)),
        "avg_fe_used": float(np.mean(fe_used)),
        "std_fe_used": float(np.std(fe_used)),
        "success_rate": float(100.0 * np.mean(success_flags)),
        "mean_auc_fe": float(np.mean(aucs)),
        "std_auc_fe": float(np.std(aucs)),
        "mean_time_to_threshold_fe": float(np.mean(time_to_threshold)) if time_to_threshold.size else np.nan,
        "std_time_to_threshold_fe": float(np.std(time_to_threshold)) if time_to_threshold.size else np.nan,
        "ert_fe": float(np.sum(fe_used) / successes) if successes > 0 else float("inf"),
        "fe_budget": fe_budget,
    }


def write_csv(path: Path, rows: List[Dict], fieldnames: Iterable[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiments_for_function(
    meta: BenchmarkFunction,
    dim: int,
    algorithms: Sequence[str],
    runs: int,
    seeds: List[int],
    output_dir: Path,
    fe_budget: int,
    fe_checkpoint: Optional[int],
    success_eps: float,
) -> None:
    print(f"\n=== {meta.identifier} - {meta.name} | D={dim} ===")
    threshold = _success_threshold(meta, success_eps)
    results_dir = output_dir / "results" / meta.identifier / f"D{dim}"
    ensure_directory(results_dir)

    runners = {"GA": run_ga, "PSO": run_pso, "CSO": run_cso, "SFLA": run_sfla}

    for algorithm in algorithms:
        algo_dir = results_dir / algorithm
        ensure_directory(algo_dir)
        print(f"Running {algorithm}...")

        run_records: List[Dict] = []
        overrides, pop_size, iter_budget = _get_algorithm_budget_params(meta, algorithm, fe_budget)
        runner = runners[algorithm]

        for run_id in range(runs):
            seed = int(seeds[run_id])
            start = time.perf_counter()
            result = runner(
                objective=meta.function,
                dim=dim,
                lower_bound=meta.lower_bound,
                upper_bound=meta.upper_bound,
                seed=seed,
                metadata=meta,
                func_name=meta.identifier,
                params=overrides,
                record_history=False,
                fe_budget=fe_budget,
                fe_checkpoint=fe_checkpoint,
            )
            runtime = time.perf_counter() - start

            fe_x = np.asarray(result.get("fe_curve_x", []), dtype=int)
            fe_y = np.asarray(result.get("fe_curve_y", result.get("best_curve", [])), dtype=float)
            if fe_x.size == 0 and fe_y.size > 0:
                fe_x = np.arange(1, fe_y.size + 1, dtype=int) * max(1, pop_size)

            auc = _compute_auc(fe_x, fe_y)
            ttt = _time_to_threshold(fe_x, fe_y, threshold)
            fe_used = int(result.get("fe_used", int(fe_x[-1]) if fe_x.size else 0))
            metrics = {
                "fe_budget": fe_budget,
                "fe_used": fe_used,
                "pop_size": pop_size,
                "iter_budget": iter_budget,
                "success": bool(ttt is not None),
                "time_to_threshold_fe": ttt,
                "auc_fe": auc,
                "threshold": threshold,
                "seed": seed,
            }
            record = save_run_data(algo_dir, run_id, result, runtime, metrics)
            run_records.append(record)
            print(f"{algorithm} run {run_id + 1}/{runs}: best={record['best_value']:.4e}, fe={fe_used}, t={runtime:.2f}s")

        runs_csv = algo_dir / "runs.csv"
        write_csv(
            runs_csv,
            run_records,
            fieldnames=[
                "run",
                "best_value",
                "curve_points",
                "runtime_sec",
                "fe_used",
                "fe_budget",
                "pop_size",
                "iter_budget",
                "success",
                "time_to_threshold_fe",
                "auc_fe",
                "threshold",
                "seed",
                "best_solution_file",
                "convergence_x_file",
                "convergence_y_file",
                "history_file",
            ],
        )

        summary_row = summarize_runs(run_records, meta.identifier, dim, algorithm)
        write_csv(algo_dir / "summary.csv", [summary_row], fieldnames=summary_row.keys())
        print(f"{algorithm} summary -> mean={summary_row['mean_best_value']:.4e}, std={summary_row['std_best_value']:.2e}")


def run_all_experiments(args: argparse.Namespace) -> None:
    function_ids = _parse_csv_list(args.functions) if args.functions else list(DEFAULT_FUNCTION_IDS)
    algorithms = _parse_csv_list(args.algorithms) if args.algorithms else list(DEFAULT_ALGORITHMS)
    dims = _parse_int_list(args.dims) if args.dims else list(DEFAULT_DIMS)

    unknown_algos = [algo for algo in algorithms if algo not in DEFAULT_ALGORITHMS]
    if unknown_algos:
        raise ValueError(f"Unknown algorithms requested: {unknown_algos}")

    output_dir = Path(args.out)
    results_dir = output_dir / "results"

    rng = np.random.default_rng(int(args.seed_base))
    seeds = rng.integers(0, 2**32 - 1, size=int(args.runs)).tolist()

    clear_directory(results_dir)
    ensure_directory(results_dir)
    _write_experiment_metadata(output_dir, function_ids, int(args.runs), seeds, dims, algorithms, args)

    for meta in _resolve_functions(function_ids):
        for dim in _resolve_dimensions(meta, dims):
            actual_meta = _with_dimension(meta, dim)
            fe_budget = _resolve_fe_budget(actual_meta, dim, args)
            run_experiments_for_function(
                actual_meta,
                dim,
                algorithms,
                int(args.runs),
                seeds,
                output_dir,
                fe_budget,
                args.fe_checkpoint,
                float(args.success_eps),
            )
