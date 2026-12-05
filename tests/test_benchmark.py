"""Unit and integration tests for benchmark functions, algorithms, tracking, and analysis."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from src.algorithms import run_cso, run_ga, run_pso, run_sfla
from src.analysis.animations import animate_algorithm_2d, animate_algorithm_3d
from src.analysis.plots import available_functions, configure_output_dirs, load_summary_dataframe, save_all_results
from src.analysis.stats_tests import run_stats
from src.experiments import run_all_experiments
from src.problems import get_benchmark_functions, get_function, reflect_bounds
from src.tracking import FEBudgetExceeded, FECounter, FETracker


class TestEvolutionaryBenchmarkSuite(unittest.TestCase):
    def test_benchmark_functions_evaluate_global_minima(self) -> None:
        metas = list(get_benchmark_functions())
        self.assertEqual(len(metas), 7)
        for meta in metas:
            val = meta.function(meta.global_minimum)
            self.assertAlmostEqual(val, meta.global_minimum_value, places=6)

    def test_reflect_bounds_keeps_values_within_domain(self) -> None:
        arr = np.array([-8.0, -5.12, 0.0, 5.12, 9.0])
        reflected = reflect_bounds(arr, -5.12, 5.12)
        self.assertTrue(np.all(reflected >= -5.12))
        self.assertTrue(np.all(reflected <= 5.12))

    def test_fe_counter_enforces_budget(self) -> None:
        meta = get_function("F1")
        counter = FECounter(meta.function, max_fe=3)
        for _ in range(3):
            counter(np.ones(2))
        self.assertTrue(counter.exhausted())
        with self.assertRaises(FEBudgetExceeded):
            counter(np.ones(2))

        tracker = FETracker(meta.function, max_fe=2, checkpoint=1)
        vals, exhausted = tracker.evaluate_population(np.ones((4, 2)))
        self.assertTrue(exhausted)
        self.assertEqual(vals.size, 2)

    def test_all_four_algorithms_respect_fe_budget_and_record_history(self) -> None:
        meta = get_function("F1")
        budget = 400
        for name, runner in [("GA", run_ga), ("PSO", run_pso), ("CSO", run_cso), ("SFLA", run_sfla)]:
            res = runner(
                objective=meta.function,
                dim=5,
                lower_bound=meta.lower_bound,
                upper_bound=meta.upper_bound,
                seed=123,
                metadata=meta,
                func_name="F1",
                record_history=True,
                fe_budget=budget,
            )
            self.assertLessEqual(res["fe_used"], budget, f"{name} exceeded budget")
            self.assertTrue(np.isfinite(res["best_value"]))
            history = res.get("position_history") or res.get("population_history")
            self.assertIsNotNone(history)
            self.assertGreaterEqual(len(history), 1)

    def test_end_to_end_pipeline_plots_stats_and_animations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            args = Namespace(
                functions="F1,F7",
                algorithms="GA,PSO,CSO,SFLA",
                dims="5",
                runs=2,
                seed_base=42,
                fe_budget=300,
                fe_multiplier=None,
                fe_checkpoint=100,
                success_eps=1e-3,
                out=out_dir,
            )
            run_all_experiments(args)

            configure_output_dirs(out_dir)
            metas = available_functions()
            self.assertEqual(len(metas), 2)
            summary_df = load_summary_dataframe(metas)
            self.assertIsNotNone(summary_df)
            self.assertEqual(len(summary_df), 8)

            images_dir = save_all_results(metas, summary_df, output_dir=out_dir)
            self.assertTrue((images_dir / "global_algorithm_mean_comparison.png").exists())

            stat_files = run_stats(out_dir / "results", algorithms=["GA", "PSO", "CSO", "SFLA"])
            self.assertTrue((out_dir / "results" / "global_ranks.csv").exists())
            self.assertGreaterEqual(len(stat_files), 3)

            meta_f7 = get_function("F7")
            res = run_pso(
                objective=meta_f7.function,
                dim=2,
                lower_bound=meta_f7.lower_bound,
                upper_bound=meta_f7.upper_bound,
                seed=7,
                metadata=meta_f7,
                func_name="F7",
                record_history=True,
                fe_budget=210,
            )
            gif2d = animate_algorithm_2d(
                meta_f7, res["position_history"], "PSO", gif_dir=out_dir / "gifs", show=False, save=True
            )
            gif3d = animate_algorithm_3d(
                meta_f7, res["position_history"], "PSO", gif_dir=out_dir / "gifs", show=False, save=True
            )
            self.assertIsNotNone(gif2d)
            self.assertTrue(gif2d.exists())
            self.assertIsNotNone(gif3d)
            self.assertTrue(gif3d.exists())


if __name__ == "__main__":
    unittest.main()
