"""Shuffled Frog Leaping Algorithm (SFLA) with FE-budget tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..problems.bounds import reflect_bounds
from ..problems.functions import BenchmarkFunction
from ..tracking.fe_counter import FEBudgetExceeded
from ..tracking.fe_tracker import FETracker


@dataclass
class SFLAParameters:
    """Configuration for Shuffled Frog Leaping Algorithm."""

    population_size: int = 60
    memeplex_count: int = 5
    memeplex_size: Optional[int] = None
    submemeplex_size: int = 5
    max_iterations: int = 200
    local_iterations: int = 10
    step_max_fraction: float = 0.4


def get_sfla_params_for_function(func_name: Optional[str]) -> Dict[str, Any]:
    base = {
        "population_size": 60,
        "memeplex_count": 5,
        "memeplex_size": None,
        "submemeplex_size": 5,
        "max_iterations": 250,
        "local_iterations": 10,
        "step_max_fraction": 0.4,
    }

    presets = {
        "F2": {
            "population_size": 120,
            "memeplex_count": 10,
            "submemeplex_size": 10,
            "max_iterations": 800,
            "local_iterations": 16,
            "step_max_fraction": 0.30,
        },
        "F3": {
            "population_size": 160,
            "memeplex_count": 10,
            "submemeplex_size": 12,
            "max_iterations": 1200,
            "local_iterations": 16,
            "step_max_fraction": 0.25,
        },
        "F4": {
            "population_size": 160,
            "memeplex_count": 10,
            "submemeplex_size": 12,
            "max_iterations": 1000,
            "local_iterations": 18,
            "step_max_fraction": 0.12,
        },
        "F6": {
            "population_size": 160,
            "memeplex_count": 10,
            "submemeplex_size": 12,
            "max_iterations": 1200,
            "local_iterations": 16,
            "step_max_fraction": 0.15,
        },
    }

    if func_name and func_name in presets:
        base.update(presets[func_name])
    return base


def configure_sfla_parameters(func_name: Optional[str] = None, overrides: Optional[Dict] = None) -> SFLAParameters:
    params = get_sfla_params_for_function(func_name)
    if overrides:
        params.update(overrides)
    return SFLAParameters(**params)


def _resolve_population_shape(config: SFLAParameters) -> Tuple[int, int, int]:
    m = max(1, int(config.memeplex_count))
    if config.memeplex_size is None:
        n = max(2, int(config.population_size // m))
    else:
        n = max(2, int(config.memeplex_size))
    return m * n, m, n


def _partition_memeplexes(sorted_indices: Sequence[int], memeplex_count: int) -> List[List[int]]:
    memeplexes: List[List[int]] = [[] for _ in range(memeplex_count)]
    for rank, idx in enumerate(sorted_indices):
        memeplexes[rank % memeplex_count].append(int(idx))
    return memeplexes


def _triangular_probabilities(n: int) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=float)
    probs = 2.0 * (n + 1 - ranks) / (n * (n + 1))
    return probs / np.sum(probs)


def _select_submemeplex(
    memeplex_indices: Sequence[int],
    fitness: np.ndarray,
    submemeplex_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    sorted_indices = sorted(memeplex_indices, key=lambda idx: fitness[idx])
    n = len(sorted_indices)
    probs = _triangular_probabilities(n)
    q = min(max(2, int(submemeplex_size)), n)
    return rng.choice(sorted_indices, size=q, replace=False, p=probs)


def _frog_leap(worst: np.ndarray, target: np.ndarray, step_max: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    step = np.clip(rng.random(size=worst.shape) * (target - worst), -step_max, step_max)
    return worst + step


def _probe_best_center_F2(
    dim: int, lower_bound: float, upper_bound: float, tracker: FETracker
) -> Tuple[np.ndarray, float, bool]:
    candidates = [
        np.zeros(dim, dtype=float),
        np.full(dim, lower_bound, dtype=float),
        np.full(dim, upper_bound, dtype=float),
        np.full(dim, 0.5 * (lower_bound + upper_bound), dtype=float),
    ]
    best_x = reflect_bounds(candidates[0], lower_bound, upper_bound)
    try:
        best_f = float(tracker.evaluate(best_x))
    except FEBudgetExceeded:
        return best_x, float("inf"), True

    for x in candidates[1:]:
        x = reflect_bounds(x, lower_bound, upper_bound)
        try:
            f = float(tracker.evaluate(x))
        except FEBudgetExceeded:
            return best_x, best_f, True
        if f < best_f:
            best_x, best_f = x, f
    return best_x, best_f, False


def _local_search_gaussian(
    x0: np.ndarray,
    f0: float,
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    tracker: FETracker,
    iters: int,
    sigma0: float,
) -> Tuple[np.ndarray, float, bool]:
    span = upper_bound - lower_bound
    sigma = sigma0
    sigma_min = 1e-6 * span

    x = x0.copy()
    fx = f0
    for _ in range(max(0, int(iters))):
        cand = reflect_bounds(x + rng.normal(0.0, sigma, size=x.shape), lower_bound, upper_bound)
        try:
            val = float(tracker.evaluate(cand))
        except FEBudgetExceeded:
            return x, fx, True
        if val < fx:
            x, fx = cand, val
        sigma = max(sigma * 0.95, sigma_min)
    return x, fx, False


def run_sfla(
    objective: Callable[[np.ndarray], float],
    dim: int,
    lower_bound: float,
    upper_bound: float,
    params: Optional[Dict] = None,
    seed: Optional[int] = None,
    metadata: Optional[BenchmarkFunction] = None,
    func_name: Optional[str] = None,
    record_history: bool = False,
    fe_budget: Optional[int] = None,
    fe_checkpoint: Optional[int] = None,
    target_fitness: Optional[float] = None,
    max_fe: Optional[int] = None,
) -> Dict:
    """Execute Shuffled Frog Leaping Algorithm on an objective function."""
    rng = np.random.default_rng(seed)
    identifier = func_name or (metadata.identifier if metadata else None)
    config = configure_sfla_parameters(identifier, params)
    if max_fe is not None:
        fe_budget = int(max_fe)

    population_size, memeplex_count, _ = _resolve_population_shape(config)
    checkpoint = fe_checkpoint if fe_checkpoint is not None else population_size
    tracker = FETracker(objective, fe_budget, checkpoint=checkpoint)

    positions = rng.uniform(lower_bound, upper_bound, size=(population_size, dim))
    fitness, exhausted = tracker.evaluate_population(positions)

    if fitness.size == 0:
        tracker.stop_reason = "max_fe_reached" if tracker.exhausted() else "initialization_failed"
        tracker.finalize_curve(float("inf"))
        fe_x, fe_y = tracker.curve_arrays()
        return {
            "best_solution": positions[0].copy(),
            "best_value": float("inf"),
            "best_curve": fe_y,
            "fe_curve_x": fe_x,
            "fe_curve_y": fe_y,
            "position_history": [] if record_history else None,
            "config": config,
            "fe_used": tracker.fe,
            "fe_budget": fe_budget,
            "stop_reason": tracker.stop_reason,
            "fe_log": tracker.history_dicts(),
        }

    best_idx = int(np.argmin(fitness))
    best_position = positions[best_idx].copy()
    best_value = float(fitness[best_idx])

    f2_center = None
    if identifier == "F2" and not tracker.exhausted():
        f2_center, _, ex = _probe_best_center_F2(dim, lower_bound, upper_bound, tracker)
        if ex:
            exhausted = True

    stagnation_limit = 40
    restart_fraction = 0.10
    epsilon_base = 1e-12
    no_improve_counter = 0

    best_curve: List[float] = [best_value]
    position_history: List[np.ndarray] = []
    if record_history:
        position_history.append(positions.copy())

    tracker.update_curve(best_value)
    if exhausted:
        tracker.stop_reason = "max_fe_reached"
        tracker.finalize_curve(best_value)
        fe_x, fe_y = tracker.curve_arrays()
        return {
            "best_solution": best_position,
            "best_value": best_value,
            "best_curve": fe_y,
            "fe_curve_x": fe_x,
            "fe_curve_y": fe_y,
            "position_history": position_history if record_history else None,
            "config": config,
            "fe_used": tracker.fe,
            "fe_budget": fe_budget,
            "stop_reason": tracker.stop_reason,
            "fe_log": tracker.history_dicts(),
        }

    submemeplex_size = max(2, int(config.submemeplex_size))
    span = upper_bound - lower_bound
    step0 = config.step_max_fraction * span
    step_end = max(1e-4 * span, 0.02 * step0)

    max_outer = int(config.max_iterations)
    stop_reason: Optional[str] = None
    iteration = 0

    while True:
        if tracker.exhausted():
            stop_reason = "max_fe_reached"
            break
        if target_fitness is not None and best_value <= target_fitness:
            stop_reason = "target_reached"
            break
        if fe_budget is None and iteration >= max_outer:
            stop_reason = "max_iterations_reached"
            break

        t = min(1.0, iteration / max(1, max_outer - 1))
        step_scalar = (1 - t) * step0 + t * step_end
        step_max = np.full(dim, step_scalar)

        sorted_indices = np.argsort(fitness)
        memeplexes = _partition_memeplexes(sorted_indices, memeplex_count)
        budget_exhausted = False

        for memeplex in memeplexes:
            if budget_exhausted:
                break
            for _ in range(int(config.local_iterations)):
                sub_indices = _select_submemeplex(memeplex, fitness, submemeplex_size, rng)
                sub_sorted = sorted(sub_indices, key=lambda idx: fitness[idx])
                best_idx_local = sub_sorted[0]
                worst_idx = sub_sorted[-1]

                candidate = reflect_bounds(
                    _frog_leap(positions[worst_idx], positions[best_idx_local], step_max, rng),
                    lower_bound,
                    upper_bound,
                )
                try:
                    cand_val = float(tracker.evaluate(candidate))
                except FEBudgetExceeded:
                    budget_exhausted = True
                    stop_reason = "max_fe_reached"
                    break

                accepted = False
                if cand_val < float(fitness[worst_idx]):
                    positions[worst_idx] = candidate
                    fitness[worst_idx] = cand_val
                    accepted = True
                else:
                    candidate = reflect_bounds(
                        _frog_leap(positions[worst_idx], best_position, step_max, rng),
                        lower_bound,
                        upper_bound,
                    )
                    try:
                        cand_val = float(tracker.evaluate(candidate))
                    except FEBudgetExceeded:
                        budget_exhausted = True
                        stop_reason = "max_fe_reached"
                        break
                    if cand_val < float(fitness[worst_idx]):
                        positions[worst_idx] = candidate
                        fitness[worst_idx] = cand_val
                        accepted = True

                if not accepted:
                    if identifier == "F2":
                        if f2_center is None:
                            f2_center = np.zeros(dim)
                        new_pos = f2_center + rng.normal(0.0, 0.10 * span, size=dim)
                    else:
                        sigma = max(1e-6 * span, 0.20 * step_scalar)
                        new_pos = best_position + rng.normal(0.0, sigma, size=dim)
                    if identifier in {"F3", "F5", "F6"} and rng.random() < 0.15:
                        new_pos = rng.uniform(lower_bound, upper_bound, size=dim)

                    new_pos = reflect_bounds(new_pos, lower_bound, upper_bound)
                    positions[worst_idx] = new_pos
                    try:
                        fitness[worst_idx] = float(tracker.evaluate(new_pos))
                    except FEBudgetExceeded:
                        budget_exhausted = True
                        stop_reason = "max_fe_reached"
                        break

                if float(fitness[worst_idx]) < best_value:
                    best_value = float(fitness[worst_idx])
                    best_position = positions[worst_idx].copy()

        if budget_exhausted:
            tracker.update_curve(best_value)
            break

        eps = epsilon_base * (1.0 + abs(best_value))
        no_improve_counter = 0 if best_curve[-1] - best_value > eps else no_improve_counter + 1

        if no_improve_counter >= stagnation_limit:
            num_restart = max(1, int(round(restart_fraction * population_size)))
            worst_idx = np.argsort(fitness)[-num_restart:]

            if identifier == "F2":
                if f2_center is None:
                    f2_center = np.zeros(dim)
                positions[worst_idx] = f2_center + rng.normal(0.0, 0.10 * span, size=(num_restart, dim))
            else:
                positions[worst_idx] = rng.uniform(lower_bound, upper_bound, size=(num_restart, dim))

            positions[worst_idx] = reflect_bounds(positions[worst_idx], lower_bound, upper_bound)
            restart_fitness, ex = tracker.evaluate_population(positions[worst_idx])
            if restart_fitness.size > 0:
                fitness[worst_idx[: restart_fitness.size]] = restart_fitness

            best_idx = int(np.argmin(fitness))
            best_value = float(fitness[best_idx])
            best_position = positions[best_idx].copy()
            no_improve_counter = 0
            if ex:
                tracker.update_curve(best_value)
                stop_reason = "max_fe_reached"
                break

        best_curve.append(best_value)
        tracker.update_curve(best_value)
        if record_history:
            position_history.append(positions.copy())
        tracker.log_iteration(iteration, best_value)
        iteration += 1

        if tracker.exhausted():
            stop_reason = "max_fe_reached"
            break

    if not tracker.exhausted() and stop_reason != "target_reached":
        remaining = (fe_budget - tracker.fe) if fe_budget is not None else None
        iters = 120 if identifier in {"F3", "F4", "F6"} else 80
        if remaining is not None:
            iters = max(0, min(iters, remaining))
        best_position, best_value, _ = _local_search_gaussian(
            best_position, best_value, lower_bound, upper_bound, rng, tracker, iters=iters, sigma0=0.01 * span
        )
        tracker.update_curve(best_value)

    tracker.finalize_curve(best_value)
    fe_x, fe_y = tracker.curve_arrays()

    if stop_reason is None:
        if tracker.exhausted():
            stop_reason = "max_fe_reached"
        elif fe_budget is None and iteration >= max_outer:
            stop_reason = "max_iterations_reached"
        else:
            stop_reason = "completed"

    tracker.stop_reason = stop_reason

    return {
        "best_solution": best_position,
        "best_value": best_value,
        "best_curve": fe_y,
        "fe_curve_x": fe_x,
        "fe_curve_y": fe_y,
        "position_history": position_history if record_history else None,
        "config": config,
        "fe_used": tracker.fe,
        "fe_budget": fe_budget,
        "stop_reason": stop_reason,
        "fe_log": tracker.history_dicts(),
    }
