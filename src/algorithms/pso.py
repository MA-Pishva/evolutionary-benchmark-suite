"""Real-valued Particle Swarm Optimization (PSO) with FE-budget tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..problems.functions import BenchmarkFunction
from ..tracking.fe_counter import (
    FEBudgetExceeded,
    FECounter,
    FECurveRecorder,
    evaluate_population as fe_evaluate_population,
)


@dataclass
class PSOParameters:
    """Configuration for Particle Swarm Optimization."""

    swarm_size: int = 60
    max_iterations: int = 200
    inertia_weight: float = 0.9
    inertia_min: float = 0.4
    cognitive_coeff: float = 1.5
    social_coeff: float = 1.5
    velocity_clamp_fraction: float = 0.5
    use_reflective_boundary: bool = False
    cognitive_coeff_initial: Optional[float] = None
    social_coeff_initial: Optional[float] = None


def get_pso_params_for_function(func_name: Optional[str]) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "swarm_size": 60,
        "max_iterations": 250,
        "inertia_weight": 0.9,
        "inertia_min": 0.4,
        "cognitive_coeff": 1.8,
        "social_coeff": 1.8,
        "velocity_clamp_fraction": 0.5,
        "use_reflective_boundary": False,
        "cognitive_coeff_initial": None,
        "social_coeff_initial": None,
    }

    presets: Dict[str, Dict[str, Any]] = {
        "F1": {
            "swarm_size": 40,
            "max_iterations": 200,
            "inertia_weight": 0.85,
            "inertia_min": 0.45,
            "cognitive_coeff": 1.7,
            "social_coeff": 1.5,
            "velocity_clamp_fraction": 0.4,
        },
        "F2": {
            "swarm_size": 80,
            "max_iterations": 400,
            "inertia_weight": 0.8,
            "inertia_min": 0.2,
            "cognitive_coeff": 1.2,
            "social_coeff": 2.3,
            "cognitive_coeff_initial": 2.0,
            "social_coeff_initial": 1.4,
            "velocity_clamp_fraction": 0.3,
            "use_reflective_boundary": False,
        },
        "F3": {
            "swarm_size": 360,
            "max_iterations": 5000,
            "inertia_weight": 0.9,
            "inertia_min": 0.3,
            "cognitive_coeff": 1.7,
            "social_coeff": 2.3,
            "cognitive_coeff_initial": 2.0,
            "social_coeff_initial": 1.4,
            "velocity_clamp_fraction": 0.4,
            "use_reflective_boundary": True,
        },
        "F4": {
            "swarm_size": 180,
            "max_iterations": 1000,
            "inertia_weight": 0.90,
            "inertia_min": 0.30,
            "cognitive_coeff": 1.5,
            "social_coeff": 2.3,
            "cognitive_coeff_initial": 2.0,
            "social_coeff_initial": 1.4,
            "velocity_clamp_fraction": 0.25,
            "use_reflective_boundary": True,
        },
        "F5": {
            "swarm_size": 80,
            "max_iterations": 320,
            "inertia_weight": 0.9,
            "inertia_min": 0.35,
            "velocity_clamp_fraction": 0.4,
        },
        "F6": {
            "swarm_size": 90,
            "max_iterations": 320,
            "inertia_weight": 0.95,
            "inertia_min": 0.4,
            "velocity_clamp_fraction": 0.35,
        },
        "F7": {
            "swarm_size": 70,
            "max_iterations": 380,
            "inertia_weight": 0.95,
            "inertia_min": 0.4,
            "cognitive_coeff": 2.2,
            "social_coeff": 1.8,
            "velocity_clamp_fraction": 0.4,
        },
    }

    if func_name and func_name in presets:
        base.update(presets[func_name])
    return base


def configure_pso_parameters(
    metadata: Optional[BenchmarkFunction] = None,
    func_name: Optional[str] = None,
    overrides: Optional[Dict] = None,
) -> PSOParameters:
    identifier = func_name or (metadata.identifier if metadata else None)
    params = get_pso_params_for_function(identifier)
    if overrides:
        params.update(overrides)
    return PSOParameters(**params)


def _apply_reflective_bounds(
    positions: np.ndarray,
    velocities: np.ndarray,
    lower_bound: float,
    upper_bound: float,
) -> Tuple[np.ndarray, np.ndarray]:
    below = positions < lower_bound
    if np.any(below):
        positions[below] = lower_bound + (lower_bound - positions[below])
        velocities[below] = -velocities[below]
    above = positions > upper_bound
    if np.any(above):
        positions[above] = upper_bound - (positions[above] - upper_bound)
        velocities[above] = -velocities[above]
    return np.clip(positions, lower_bound, upper_bound), velocities


def _initialize_pso_state(
    config: PSOParameters,
    dim: int,
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float, bool]:
    positions = rng.uniform(lower_bound, upper_bound, size=(config.swarm_size, dim))
    v_limit = config.velocity_clamp_fraction * (upper_bound - lower_bound)
    velocities = rng.uniform(-v_limit, v_limit, size=(config.swarm_size, dim))

    fitness, exhausted = fe_evaluate_population(positions, objective)
    if fitness.size == 0:
        return positions, velocities, positions.copy(), fitness, float("inf"), positions[0].copy(), v_limit, exhausted

    personal_best_positions = positions.copy()
    personal_best_values = fitness.copy()
    global_best_idx = int(np.argmin(fitness))
    return (
        positions,
        velocities,
        personal_best_positions,
        personal_best_values,
        float(fitness[global_best_idx]),
        positions[global_best_idx].copy(),
        v_limit,
        exhausted,
    )


def _calculate_adaptive_coefficients(
    iteration: int, max_iterations: int, config: PSOParameters
) -> Tuple[float, float, float]:
    progress = iteration / max(1, max_iterations - 1)
    inertia = config.inertia_weight - (config.inertia_weight - config.inertia_min) * progress
    c1_start = config.cognitive_coeff_initial or config.cognitive_coeff
    c2_start = config.social_coeff_initial or config.social_coeff
    c1 = c1_start + (config.cognitive_coeff - c1_start) * progress
    c2 = c2_start + (config.social_coeff - c2_start) * progress
    return inertia, c1, c2


def _update_velocities(
    velocities: np.ndarray,
    positions: np.ndarray,
    personal_best_positions: np.ndarray,
    global_best_position: np.ndarray,
    inertia: float,
    c1: float,
    c2: float,
    rng: np.random.Generator,
    v_limit: float,
) -> np.ndarray:
    r1 = rng.random(size=velocities.shape)
    r2 = rng.random(size=velocities.shape)
    velocities = (
        inertia * velocities
        + c1 * r1 * (personal_best_positions - positions)
        + c2 * r2 * (global_best_position - positions)
    )
    return np.clip(velocities, -v_limit, v_limit)


def _update_personal_best(
    positions: np.ndarray,
    personal_best_positions: np.ndarray,
    fitness: np.ndarray,
    personal_best_values: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    improved = fitness < personal_best_values
    personal_best_positions[improved] = positions[improved]
    personal_best_values[improved] = fitness[improved]
    return personal_best_positions, personal_best_values


def _update_global_best(
    personal_best_values: np.ndarray,
    personal_best_positions: np.ndarray,
    global_best_value: float,
    global_best_position: np.ndarray,
) -> Tuple[float, np.ndarray]:
    iteration_best_idx = int(np.argmin(personal_best_values))
    iteration_best_value = float(personal_best_values[iteration_best_idx])
    if iteration_best_value < global_best_value:
        return iteration_best_value, personal_best_positions[iteration_best_idx].copy()
    return global_best_value, global_best_position


def _check_stagnation_and_restart_pso(
    no_improve_counter: int,
    stagnation_limit: int,
    identifier: Optional[str],
    hard_pso_functions: set,
    positions: np.ndarray,
    velocities: np.ndarray,
    personal_best_positions: np.ndarray,
    personal_best_values: np.ndarray,
    global_best_value: float,
    global_best_position: np.ndarray,
    rng: np.random.Generator,
    lower_bound: float,
    upper_bound: float,
    dim: int,
    restart_fraction: float,
    v_limit: float,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, int, bool]:
    if identifier in hard_pso_functions and no_improve_counter >= stagnation_limit:
        num_restart = max(1, int(restart_fraction * len(positions)))
        restart_idx = rng.integers(0, len(positions), size=num_restart)
        positions[restart_idx] = rng.uniform(lower_bound, upper_bound, size=(num_restart, dim))
        velocities[restart_idx] = rng.uniform(-v_limit, v_limit, size=(num_restart, dim))
        fitness, exhausted = fe_evaluate_population(positions[restart_idx], objective)
        if fitness.size > 0:
            restart_slice = restart_idx[: fitness.size]
            personal_best_positions[restart_slice] = positions[restart_slice]
            personal_best_values[restart_slice] = fitness
        global_best_value, global_best_position = _update_global_best(
            personal_best_values, personal_best_positions, global_best_value, global_best_position
        )
        return (
            positions,
            velocities,
            personal_best_positions,
            personal_best_values,
            global_best_value,
            global_best_position,
            0,
            exhausted,
        )

    return (
        positions,
        velocities,
        personal_best_positions,
        personal_best_values,
        global_best_value,
        global_best_position,
        no_improve_counter,
        False,
    )


def _local_search_refinement_pso(
    global_best_position: np.ndarray,
    global_best_value: float,
    identifier: Optional[str],
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, float, bool]:
    if identifier in {"F2", "F3", "F4"}:
        local_iters = 200
        sigma0 = 0.02 * (upper_bound - lower_bound)
    else:
        local_iters = 80
        sigma0 = 0.05 * (upper_bound - lower_bound)

    refined = global_best_position.copy()
    refined_val = global_best_value
    sigma = sigma0

    for _ in range(local_iters):
        candidate = np.clip(refined + rng.normal(0, sigma, size=refined.shape), lower_bound, upper_bound)
        try:
            val = objective(candidate)
        except FEBudgetExceeded:
            return refined, refined_val, True
        if val < refined_val:
            refined = candidate
            refined_val = val
        sigma *= 0.98
    return refined, refined_val, False


def run_pso(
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
) -> Dict:
    """Execute Particle Swarm Optimization on an objective function."""
    rng = np.random.default_rng(seed)
    identifier = func_name or (metadata.identifier if metadata else None)
    config = configure_pso_parameters(metadata, func_name, params)
    counter = FECounter(objective, fe_budget)
    checkpoint = fe_checkpoint if fe_checkpoint is not None else config.swarm_size
    recorder = FECurveRecorder(checkpoint)

    (
        positions,
        velocities,
        personal_best_positions,
        personal_best_values,
        global_best_value,
        global_best_position,
        v_limit,
        exhausted,
    ) = _initialize_pso_state(config, dim, lower_bound, upper_bound, rng, counter)

    hard_pso_functions = {"F2", "F3", "F4"}
    easy_pso_functions = {"F1", "F5", "F6", "F7"}
    stagnation_limit = 20
    restart_fraction = 0.5
    epsilon_improve = 1e-5
    early_stop_threshold = 1e-6
    early_stop_patience = 40
    no_improve_counter = 0

    position_history: List[np.ndarray] = []
    if record_history:
        position_history.append(positions.copy())

    if personal_best_values.size == 0 or exhausted or personal_best_values.size < config.swarm_size:
        if personal_best_values.size > 0:
            recorder.update(counter.fe, global_best_value)
        recorder.finalize(counter.fe, global_best_value)
        fe_x, fe_y = recorder.arrays()
        return {
            "best_solution": global_best_position,
            "best_value": global_best_value,
            "best_curve": fe_y,
            "fe_curve_x": fe_x,
            "fe_curve_y": fe_y,
            "position_history": position_history if record_history else None,
            "config": config,
            "fe_used": counter.fe,
            "fe_budget": fe_budget,
        }

    recorder.update(counter.fe, global_best_value)

    for _ in range(config.max_iterations):
        inertia, c1, c2 = _calculate_adaptive_coefficients(_, config.max_iterations, config)
        velocities = _update_velocities(
            velocities,
            positions,
            personal_best_positions,
            global_best_position,
            inertia,
            c1,
            c2,
            rng,
            v_limit,
        )
        positions = positions + velocities
        if config.use_reflective_boundary:
            positions, velocities = _apply_reflective_bounds(positions, velocities, lower_bound, upper_bound)
        else:
            positions = np.clip(positions, lower_bound, upper_bound)

        fitness, exhausted = fe_evaluate_population(positions, counter)
        if fitness.size == 0:
            recorder.update(counter.fe, global_best_value)
            break
        if exhausted and fitness.size < positions.shape[0]:
            best_idx = int(np.argmin(fitness))
            cand_value = float(fitness[best_idx])
            if cand_value < global_best_value:
                global_best_value = cand_value
                global_best_position = positions[best_idx].copy()
            recorder.update(counter.fe, global_best_value)
            break

        personal_best_positions, personal_best_values = _update_personal_best(
            positions, personal_best_positions, fitness, personal_best_values
        )

        old_best_value = global_best_value
        global_best_value, global_best_position = _update_global_best(
            personal_best_values, personal_best_positions, global_best_value, global_best_position
        )
        no_improve_counter = (
            0 if global_best_value < old_best_value - epsilon_improve else no_improve_counter + 1
        )

        (
            positions,
            velocities,
            personal_best_positions,
            personal_best_values,
            global_best_value,
            global_best_position,
            no_improve_counter,
            exhausted,
        ) = _check_stagnation_and_restart_pso(
            no_improve_counter,
            stagnation_limit,
            identifier,
            hard_pso_functions,
            positions,
            velocities,
            personal_best_positions,
            personal_best_values,
            global_best_value,
            global_best_position,
            rng,
            lower_bound,
            upper_bound,
            dim,
            restart_fraction,
            v_limit,
            counter,
        )
        if exhausted:
            recorder.update(counter.fe, global_best_value)
            break

        recorder.update(counter.fe, global_best_value)
        if record_history:
            position_history.append(positions.copy())

        if (
            identifier in easy_pso_functions
            and global_best_value <= early_stop_threshold
            and no_improve_counter >= early_stop_patience
        ):
            break
        if counter.exhausted():
            break

    if not counter.exhausted():
        global_best_position, global_best_value, _ = _local_search_refinement_pso(
            global_best_position, global_best_value, identifier, lower_bound, upper_bound, rng, counter
        )
        recorder.update(counter.fe, global_best_value)

    recorder.finalize(counter.fe, global_best_value)
    fe_x, fe_y = recorder.arrays()

    return {
        "best_solution": global_best_position,
        "best_value": global_best_value,
        "best_curve": fe_y,
        "fe_curve_x": fe_x,
        "fe_curve_y": fe_y,
        "position_history": position_history if record_history else None,
        "config": config,
        "fe_used": counter.fe,
        "fe_budget": fe_budget,
    }
