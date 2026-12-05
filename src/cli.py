"""Unified CLI for running benchmarks, generating plots/GIFs, and running statistical tests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .algorithms import run_cso, run_ga, run_pso, run_sfla
from .analysis.animations import animate_algorithm_2d, animate_algorithm_3d
from .analysis.plots import available_functions, configure_output_dirs, load_summary_dataframe, save_all_results
from .analysis.stats_tests import ALGORITHMS, run_stats
from .experiments import (
    DEFAULT_ALGORITHMS,
    DEFAULT_DIMS,
    DEFAULT_FUNCTION_IDS,
    RUNS_PER_FUNCTION,
    SEED_BASE,
    SUCCESS_EPS_DEFAULT,
    run_all_experiments,
)
from .problems.functions import get_function


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evolutionary Computation Benchmark Suite (GA, PSO, CSO, SFLA)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run FE-budgeted benchmark experiments.")
    p_run.add_argument("--functions", default=",".join(DEFAULT_FUNCTION_IDS))
    p_run.add_argument("--algorithms", default=",".join(DEFAULT_ALGORITHMS))
    p_run.add_argument("--dims", default=",".join(str(d) for d in DEFAULT_DIMS))
    p_run.add_argument("--runs", type=int, default=RUNS_PER_FUNCTION)
    p_run.add_argument("--seed_base", type=int, default=SEED_BASE)
    p_run.add_argument("--fe_budget", type=int, default=None)
    p_run.add_argument("--fe_multiplier", type=int, default=None)
    p_run.add_argument("--fe_checkpoint", type=int, default=None)
    p_run.add_argument("--success_eps", type=float, default=SUCCESS_EPS_DEFAULT)
    p_run.add_argument("--out", type=Path, default=Path("outputs"))

    p_plots = sub.add_parser("plots", help="Generate comparison tables and convergence plots.")
    p_plots.add_argument("--out", type=Path, default=Path("outputs"))

    p_stats = sub.add_parser("stats", help="Run Friedman and pairwise Wilcoxon statistical tests.")
    p_stats.add_argument("--out", type=Path, default=Path("outputs"))
    p_stats.add_argument("--algorithms", default=",".join(ALGORITHMS))

    p_anim = sub.add_parser("animate", help="Generate 2D/3D population trajectory GIFs for a run.")
    p_anim.add_argument("--function", default="F3", help="Benchmark function ID (F1-F7).")
    p_anim.add_argument("--algorithm", default="PSO", choices=DEFAULT_ALGORITHMS)
    p_anim.add_argument("--fe_budget", type=int, default=2000)
    p_anim.add_argument("--seed", type=int, default=42)
    p_anim.add_argument("--out", type=Path, default=Path("outputs"))
    p_anim.add_argument("--view", choices=["2d", "3d", "both"], default="both")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        run_all_experiments(args)
        return 0

    if args.command == "plots":
        configure_output_dirs(args.out)
        metas = available_functions()
        if not metas:
            print("No experimental results found. Run 'evo-bench run' first.")
            return 1
        summary_df = load_summary_dataframe(metas)
        if summary_df is None:
            print("No summary CSVs found. Run 'evo-bench run' first.")
            return 1
        images_dir = save_all_results(metas, summary_df, output_dir=args.out)
        print(f"Saved plots to {images_dir}")
        return 0

    if args.command == "stats":
        algo_list = [item.strip() for item in args.algorithms.split(",") if item.strip()]
        files = run_stats(Path(args.out) / "results", algorithms=algo_list)
        print(f"Generated {len(files)} statistical report files.")
        return 0

    if args.command == "animate":
        meta = get_function(args.function)
        runners = {"GA": run_ga, "PSO": run_pso, "CSO": run_cso, "SFLA": run_sfla}
        res = runners[args.algorithm](
            objective=meta.function,
            dim=meta.dimension,
            lower_bound=meta.lower_bound,
            upper_bound=meta.upper_bound,
            seed=args.seed,
            metadata=meta,
            func_name=meta.identifier,
            record_history=True,
            fe_budget=args.fe_budget,
        )
        history = res.get("position_history") or res.get("population_history")
        if not history:
            print("No trajectory history recorded.")
            return 1
        gif_dir = Path(args.out) / "gifs"
        if args.view in ("2d", "both"):
            p2 = animate_algorithm_2d(meta, history, args.algorithm, gif_dir=gif_dir, show=False, save=True)
            print(f"Saved 2D GIF: {p2}")
        if args.view in ("3d", "both"):
            p3 = animate_algorithm_3d(meta, history, args.algorithm, gif_dir=gif_dir, show=False, save=True)
            print(f"Saved 3D GIF: {p3}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
