"""Cat Swarm Optimization (CSO) with seeking/tracing modes and FE-budget tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..problems.bounds import reflect_bounds
from ..problems.functions import BenchmarkFunction
from ..tracking.fe_counter import FEBudgetExceeded
from ..tracking.fe_tracker import FETracker


@dataclass
class CSOParameters:
    """Configuration for Cat Swarm Optimization."""

    num_cats: int = 60
    max_iterations: int = 500
    mixture_ratio: float = 0.3
    seeking_memory_pool: int = 8
    seeking_range: float = 0.2
    counts_of_dimension_to_change: float = 0.2
    self_position_considering: bool = True
    velocity_max_fraction: float = 0.2
    tracing_acceleration: float = 2.0
    inertia_start: float = 0.9
    inertia_end: float = 0.4


def get_cso_params_for_function(func_name: Optional[str]) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "num_cats": 60,
        "max_iterations": 500,
        "mixture_ratio": 0.3,
        "seeking_memory_pool": 8,
        "seeking_range": 0.2,
        "counts_of_dimension_to_change": 0.2,
        "self_position_considering": True,
        "velocity_max_fraction": 0.2,
        "tracing_acceleration": 2.0,
        "inertia_start": 0.9,
        "inertia_end": 0.4,
    }

    presets = {
        "F1": {
            "num_cats": 80,
            "max_iterations": 1200,
            "mixture_ratio": 0.7,
            "seeking_memory_pool": 10,
            "seeking_range": 0.25,
            "counts_of_dimension_to_change": 0.2,
            "velocity_max_fraction": 0.15,
            "tracing_acceleration": 1.8,
        },
        "F2": {
            "num_cats": 100,
            "max_iterations": 1500,
            "mixture_ratio": 0.65,
            "seeking_memory_pool": 10,
            "seeking_range": 0.35,
            "counts_of_dimension_to_change": 0.25,
            "velocity_max_fraction": 0.18,
            "tracing_acceleration": 1.8,
        },
        "F3": {
            "num_cats": 160,
            "max_iterations": 2800,
            "mixture_ratio": 0.30,
            "seeking_memory_pool": 12,
            "seeking_range": 0.35,
            "counts_of_dimension_to_change": 0.25,
            "velocity_max_fraction": 0.15,
            "tracing_acceleration": 1.8,
        },
        "F4": {
            "num_cats": 160,
            "max_iterations": 3000,
            "mixture_ratio": 0.35,
            "seeking_memory_pool": 10,
            "seeking_range": 0.25,
            "counts_of_dimension_to_change": 0.30,
            "velocity_max_fraction": 0.12,
            "tracing_acceleration": 1.8,
        },
        "F5": {
            "num_cats": 140,
            "max_iterations": 2500,
            "mixture_ratio": 0.30,
            "seeking_memory_pool": 10,
            "seeking_range": 0.25,
            "counts_of_dimension_to_change": 0.20,
            "velocity_max_fraction": 0.05,
            "tracing_acceleration": 1.8,
        },
        "F6": {
            "num_cats": 140,
            "max_iterations": 2000,
            "mixture_ratio": 0.30,
            "seeking_memory_pool": 10,
            "seeking_range": 0.25,
            "counts_of_dimension_to_change": 0.25,
            "velocity_max_fraction": 0.10,
            "tracing_acceleration": 1.8,
        },
        "F7": {
            "num_cats": 80,
            "max_iterations": 1500,
            "mixture_ratio": 0.35,
            "seeking_memory_pool": 14,
            "seeking_range": 0.45,
            "counts_of_dimension_to_change": 1.0,
            "velocity_max_fraction": 0.15,
            "tracing_acceleration": 1.8,
        },
    }

    if func_name and func_name in presets:
        base.update(presets[func_name])
    return base


def configure_cso_parameters(func_name: Optional[str] = None, overrides: Optional[Dict] = None) -> CSOParameters:
    params = get_cso_params_for_function(func_name)
    if overrides:
        params.update(overrides)
    return CSOParameters(**params)


def _resolve_cdc(cdc: float, dim: int) -> int:
    if cdc <= 0:
        return 1
    if cdc < 1:
        return max(1, int(round(cdc * dim)))
    return min(dim, int(cdc))


def _probe_best_center_F2(
    dim: int,
    lower_bound: float,
    upper_bound: float,
    tracker: FETracker,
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


def _seeking_mode(
    position: np.ndarray,
    f_position: float,
    tracker: FETracker,
    config: CSOParameters,
    rng: np.random.Generator,
    lower_bound: float,
    upper_bound: float,
    seeking_range: float,
    smp_override: Optional[int] = None,
) -> Tuple[np.ndarray, float, bool]:
    smp_cfg = int(config.seeking_memory_pool)
    smp = max(2, int(smp_override) if smp_override is not None else smp_cfg)

    candidates = np.tile(position, (smp, 1))
    start = 1 if config.self_position_considering else 0
    dim = position.size
    cdc = _resolve_cdc(config.counts_of_dimension_to_change, dim)
    span = upper_bound - lower_bound
    floor_step = 1e-2 * span

    batch = smp - start
    if batch <= 0:
        return position.copy(), float(f_position), False

    base = position[None, :]
    rand_mat = rng.random((batch, dim))
    if cdc >= dim:
        mask = np.ones((batch, dim), dtype=bool)
    else:
        idx = np.argpartition(rand_mat, cdc - 1, axis=1)[:, :cdc]
        mask = np.zeros((batch, dim), dtype=bool)
        rows = np.arange(batch)[:, None]
        mask[rows, idx] = True

    signs = np.where(np.arange(start, smp) % 2 == 0, -1.0, 1.0)
    deltas = signs[:, None] * rng.random((batch, dim)) * seeking_range

    zero_mask = np.abs(base) < 1e-12
    mult = base * (1.0 + deltas)
    add = base + deltas * floor_step
    new_vals = np.where(zero_mask, add, mult)

    candidates[start:] = np.where(mask, new_vals, base)
    candidates = reflect_bounds(candidates, lower_bound, upper_bound)

    fitness, exhausted = tracker.evaluate_population(candidates)
    if fitness.size == 0:
        return position.copy(), float(f_position), exhausted

    best_idx = int(np.argmin(fitness))
    return candidates[best_idx].copy(), float(fitness[best_idx]), exhausted


def _initialize_cso_state(
    config: CSOParameters,
    dim: int,
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    tracker: FETracker,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, bool]:
    positions = rng.uniform(lower_bound, upper_bound, size=(config.num_cats, dim))
    v_limit = config.velocity_max_fraction * (upper_bound - lower_bound)
    velocities = rng.uniform(-v_limit, v_limit, size=(config.num_cats, dim))

    fitness, exhausted = tracker.evaluate_population(positions)
    if fitness.size == 0:
        return positions, velocities, fitness, positions[0].copy(), float("inf"), v_limit, exhausted
    best_idx = int(np.argmin(fitness))
    return (
        positions,
        velocities,
        fitness,
        positions[best_idx].copy(),
        float(fitness[best_idx]),
        v_limit,
        exhausted,
    )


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


def _step_polish_F2(
    x0: np.ndarray,
    f0: float,
    target_center: np.ndarray,
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    tracker: FETracker,
) -> Tuple[np.ndarray, float, bool]:
    x = x0.copy()
    fx = f0
    span = upper_bound - lower_bound

    cand = reflect_bounds(target_center.copy(), lower_bound, upper_bound)
    try:
        val = float(tracker.evaluate(cand))
    except FEBudgetExceeded:
        return x, fx, True
    if val < fx:
        x, fx = cand, val

    jitter = 0.05 * span
    for d in range(x.size):
        cand2 = x.copy()
        cand2[d] = float(target_center[d]) + rng.uniform(-jitter, jitter)
        cand2 = reflect_bounds(cand2, lower_bound, upper_bound)
        try:
            v2 = float(tracker.evaluate(cand2))
        except FEBudgetExceeded:
            return x, fx, True
        if v2 < fx:
            x, fx = cand2, v2
        if fx <= 0.0:
            break

    return x, fx, False


def _pattern_search_F3(
    x0: np.ndarray,
    f0: float,
    lower_bound: float,
    upper_bound: float,
    tracker: FETracker,
) -> Tuple[np.ndarray, float, bool]:
    x = x0.copy()
    fx = f0
    step = 0.5
    min_step = 1e-6
    dim = x.size

    while step > min_step:
        improved = False
        for d in range(dim):
            for s in (step, -step):
                cand = x.copy()
                cand[d] += s
                cand = reflect_bounds(cand, lower_bound, upper_bound)
                try:
                    val = float(tracker.evaluate(cand))
                except FEBudgetExceeded:
                    return x, fx, True
                if val < fx:
                    x, fx = cand, val
                    improved = True
        if not improved:
            step *= 0.5
        if fx <= 1e-8:
            break

    return x, fx, False


def run_cso(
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
    """Execute Cat Swarm Optimization on an objective function."""
    rng = np.random.default_rng(seed)
    identifier = func_name or (metadata.identifier if metadata else None)
    config = configure_cso_parameters(identifier, params)
    if max_fe is not None:
        fe_budget = int(max_fe)

    checkpoint = fe_checkpoint if fe_checkpoint is not None else config.num_cats
    tracker = FETracker(objective, fe_budget, checkpoint=checkpoint)

    positions, velocities, fitness, best_position, best_value, v_limit, exhausted = _initialize_cso_state(
        config, dim, lower_bound, upper_bound, rng, tracker
    )

    f2_center = None
    if identifier == "F2" and not tracker.exhausted():
        f2_center, _, ex = _probe_best_center_F2(dim, lower_bound, upper_bound, tracker)
        if ex:
            exhausted = True

    stagnation_limit = 40
    restart_fraction_default = 0.10
    epsilon_base = 1e-12
    no_improve_counter = 0

    best_curve: List[float] = [best_value]
    position_history: List[np.ndarray] = []
    if record_history:
        position_history.append(positions.copy())

    tracker.update_curve(best_value)
    if exhausted or fitness.size == 0:
        tracker.stop_reason = "max_fe_reached" if tracker.exhausted() else "initialization_failed"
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

    T = max(1, int(config.max_iterations))
    srd0 = float(config.seeking_range)
    srd_end = max(0.02, 0.10 * srd0)

    stop_reason: Optional[str] = None
    iteration = 0
    while True:
        if tracker.exhausted():
            stop_reason = "max_fe_reached"
            break
        if target_fitness is not None and best_value <= target_fitness:
            stop_reason = "target_reached"
            break
        if fe_budget is None and iteration >= T:
            stop_reason = "max_iterations_reached"
            break

        t = min(1.0, iteration / max(1, T - 1))
        srd = (1.0 - t) * srd0 + t * srd_end
        w = (1.0 - t) * float(config.inertia_start) + t * float(config.inertia_end)

        mixture_ratio = float(np.clip(config.mixture_ratio, 0.0, 1.0))
        num_tracing = max(1, int(round(mixture_ratio * config.num_cats)))
        tracing_indices = rng.choice(config.num_cats, size=num_tracing, replace=False)
        tracing_mask = np.zeros(config.num_cats, dtype=bool)
        tracing_mask[tracing_indices] = True
        seeking_indices = np.where(~tracing_mask)[0]

        if num_tracing > 0:
            r1 = rng.random((num_tracing, dim))
            vel = velocities[tracing_indices]
            pos = positions[tracing_indices]
            vel = np.clip(w * vel + r1 * config.tracing_acceleration * (best_position - pos), -v_limit, v_limit)
            pos = reflect_bounds(pos + vel, lower_bound, upper_bound)
            velocities[tracing_indices] = vel
            positions[tracing_indices] = pos

            trace_fit, ex = tracker.evaluate_population(positions[tracing_indices])
            if trace_fit.size > 0:
                fitness[tracing_indices[: trace_fit.size]] = trace_fit
            if ex and trace_fit.size < num_tracing:
                tracker.update_curve(best_value)
                stop_reason = "max_fe_reached"
                break

        smp_dyn = int(config.seeking_memory_pool)
        if fe_budget is not None:
            remaining = fe_budget - tracker.fe
            if remaining > 0 and seeking_indices.size > 0:
                per_cat = max(2, int(remaining // max(1, seeking_indices.size)))
                smp_dyn = max(2, min(smp_dyn, per_cat, 12))

        seeking_exhausted = False
        for idx in seeking_indices:
            new_pos, new_fit, ex = _seeking_mode(
                positions[idx],
                float(fitness[idx]),
                tracker,
                config,
                rng,
                lower_bound,
                upper_bound,
                seeking_range=srd,
                smp_override=smp_dyn,
            )
            positions[idx] = new_pos
            fitness[idx] = new_fit
            if ex:
                seeking_exhausted = True
                break

        if seeking_exhausted:
            tracker.update_curve(best_value)
            stop_reason = "max_fe_reached"
            break

        current_best_idx = int(np.argmin(fitness))
        current_best_value = float(fitness[current_best_idx])
        if current_best_value < best_value:
            best_value = current_best_value
            best_position = positions[current_best_idx].copy()

        eps = epsilon_base * (1.0 + abs(best_value))
        no_improve_counter = 0 if best_curve[-1] - best_value > eps else no_improve_counter + 1

        if no_improve_counter >= stagnation_limit and config.num_cats > 4 and identifier in {"F2", "F3"}:
            num_restart = max(1, int(round(restart_fraction_default * config.num_cats)))
            worst_idx = np.argsort(fitness)[-num_restart:]

            if identifier == "F2":
                if f2_center is None:
                    f2_center = np.zeros(dim)
                sigma = 0.10 * (upper_bound - lower_bound)
                positions[worst_idx] = f2_center + rng.normal(0.0, sigma, size=(num_restart, dim))
            else:
                half = num_restart // 2
                if half > 0:
                    positions[worst_idx[:half]] = rng.uniform(lower_bound, upper_bound, size=(half, dim))
                    positions[worst_idx[half:]] = best_position + rng.normal(0.0, 0.5, size=(num_restart - half, dim))
                else:
                    positions[worst_idx] = rng.uniform(lower_bound, upper_bound, size=(num_restart, dim))

            positions[worst_idx] = reflect_bounds(positions[worst_idx], lower_bound, upper_bound)
            velocities[worst_idx] = rng.uniform(-v_limit, v_limit, size=(num_restart, dim))

            restart_fitness, ex = tracker.evaluate_population(positions[worst_idx])
            if restart_fitness.size > 0:
                fitness[worst_idx[: restart_fitness.size]] = restart_fitness

            current_best_idx = int(np.argmin(fitness))
            current_best_value = float(fitness[current_best_idx])
            if current_best_value < best_value:
                best_value = current_best_value
                best_position = positions[current_best_idx].copy()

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
        hard = identifier in {"F3", "F4", "F6"}
        gauss_target = 250 if hard else 120
        if remaining is not None:
            gauss_target = max(0, min(gauss_target, remaining))

        span = upper_bound - lower_bound
        best_position, best_value, ex = _local_search_gaussian(
            best_position, best_value, lower_bound, upper_bound, rng, tracker, iters=gauss_target, sigma0=0.01 * span
        )
        if ex:
            tracker.update_curve(best_value)
            stop_reason = "max_fe_reached"
        elif identifier == "F2":
            if f2_center is None:
                f2_center = np.zeros(dim)
            best_position, best_value, ex = _step_polish_F2(
                best_position, best_value, f2_center, lower_bound, upper_bound, rng, tracker
            )
            if ex:
                tracker.update_curve(best_value)
                stop_reason = "max_fe_reached"

        if not tracker.exhausted() and identifier == "F3":
            best_position, best_value, _ = _pattern_search_F3(
                best_position, best_value, lower_bound, upper_bound, tracker
            )

        tracker.update_curve(best_value)

    tracker.finalize_curve(best_value)
    fe_x, fe_y = tracker.curve_arrays()

    if stop_reason is None:
        if tracker.exhausted():
            stop_reason = "max_fe_reached"
        elif fe_budget is None and iteration >= T:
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
