"""Real-valued Genetic Algorithm (GA) with FE-budget tracking."""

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
class GAParameters:
    """Configuration for Real-Valued Genetic Algorithm."""

    population_size: int = 60
    max_generations: int = 200
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    mutation_sigma: float = 0.1
    elitism: int = 2
    tournament_size: int = 3
    crossover_type: str = "blend"
    selection_type: str = "tournament"
    blend_alpha: float = 0.5
    adaptive_mutation: bool = False
    mutation_rate_end: Optional[float] = None


def get_ga_params_for_function(func_name: Optional[str]) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "population_size": 60,
        "max_generations": 250,
        "crossover_rate": 0.9,
        "mutation_rate": 0.1,
        "mutation_sigma": 0.1,
        "elitism": 2,
        "tournament_size": 3,
        "crossover_type": "blend",
        "selection_type": "tournament",
        "blend_alpha": 0.5,
        "adaptive_mutation": False,
        "mutation_rate_end": None,
    }

    presets: Dict[str, Dict[str, Any]] = {
        "F1": {
            "population_size": 50,
            "max_generations": 180,
            "mutation_rate": 0.05,
            "mutation_sigma": 0.05,
            "crossover_type": "arithmetic",
            "selection_type": "tournament",
            "tournament_size": 3,
        },
        "F2": {
            "population_size": 80,
            "max_generations": 120,
            "mutation_rate": 0.2,
            "mutation_sigma": 0.15,
            "selection_type": "tournament",
            "tournament_size": 4,
            "crossover_type": "uniform",
        },
        "F3": {
            "population_size": 120,
            "max_generations": 850,
            "mutation_rate": 0.15,
            "mutation_sigma": 0.04,
            "selection_type": "tournament",
            "tournament_size": 10,
            "elitism": 10,
            "crossover_type": "blend",
            "blend_alpha": 0.15,
            "adaptive_mutation": True,
            "mutation_rate_end": 0.002,
        },
        "F4": {
            "population_size": 90,
            "max_generations": 5000,
            "mutation_rate": 0.12,
            "mutation_sigma": 0.03,
            "selection_type": "rank",
            "elitism": 2,
            "crossover_type": "arithmetic",
            "adaptive_mutation": True,
            "mutation_rate_end": 0.01,
        },
        "F5": {
            "population_size": 100,
            "max_generations": 400,
            "mutation_rate": 0.18,
            "mutation_sigma": 0.015,
            "selection_type": "tournament",
            "tournament_size": 3,
            "elitism": 2,
            "crossover_type": "blend",
            "blend_alpha": 0.5,
            "adaptive_mutation": True,
            "mutation_rate_end": 0.02,
        },
        "F6": {
            "population_size": 130,
            "max_generations": 450,
            "mutation_rate": 0.14,
            "mutation_sigma": 0.04,
            "selection_type": "tournament",
            "tournament_size": 3,
            "elitism": 3,
            "crossover_type": "arithmetic",
            "adaptive_mutation": True,
            "mutation_rate_end": 0.01,
        },
        "F7": {
            "population_size": 70,
            "max_generations": 400,
            "mutation_rate": 0.2,
            "mutation_sigma": 0.2,
            "selection_type": "tournament",
            "tournament_size": 4,
            "blend_alpha": 0.6,
        },
    }

    if func_name and func_name in presets:
        base.update(presets[func_name])
    return base


def configure_ga_parameters(
    func_name: Optional[str] = None, overrides: Optional[Dict] = None
) -> GAParameters:
    params = get_ga_params_for_function(func_name)
    if overrides:
        params.update(overrides)
    return GAParameters(**params)


def initialize_population(
    size: int, dim: int, lower: float, upper: float, rng: np.random.Generator
) -> np.ndarray:
    return rng.uniform(lower, upper, size=(size, dim))


def tournament_selection(
    fitness: np.ndarray, tournament_size: int, rng: np.random.Generator
) -> np.ndarray:
    pop_size = fitness.size
    selected = np.empty(pop_size, dtype=int)
    for i in range(pop_size):
        participants = rng.integers(0, pop_size, size=tournament_size)
        selected[i] = participants[np.argmin(fitness[participants])]
    return selected


def roulette_selection(fitness: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shifted = fitness - np.min(fitness)
    weights = 1.0 / (1.0 + shifted)
    probabilities = weights / np.sum(weights)
    pop_size = fitness.size
    return rng.choice(pop_size, size=pop_size, replace=True, p=probabilities)


def rank_selection(fitness: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pop_size = fitness.size
    ranks = np.argsort(np.argsort(fitness))
    weights = (pop_size - ranks).astype(float)
    probabilities = weights / np.sum(weights)
    return rng.choice(pop_size, size=pop_size, replace=True, p=probabilities)


def blend_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    min_vals = np.minimum(parent1, parent2)
    max_vals = np.maximum(parent1, parent2)
    diff = max_vals - min_vals
    lower = min_vals - alpha * diff
    upper = max_vals + alpha * diff
    return rng.uniform(lower, upper), rng.uniform(lower, upper)


def arithmetic_crossover(
    parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    weight = rng.random()
    return (
        weight * parent1 + (1 - weight) * parent2,
        (1 - weight) * parent1 + weight * parent2,
    )


def uniform_crossover(
    parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    mask = rng.random(size=parent1.shape) < 0.5
    return np.where(mask, parent1, parent2), np.where(mask, parent2, parent1)


def mutate(
    offspring: np.ndarray,
    mutation_rate: float,
    mutation_sigma: float,
    lower: float,
    upper: float,
    rng: np.random.Generator,
) -> np.ndarray:
    sigma = mutation_sigma * (upper - lower)
    mask = rng.random(size=offspring.shape) < mutation_rate
    noise = rng.normal(scale=sigma, size=offspring.shape)
    offspring = np.where(mask, offspring + noise, offspring)
    return np.clip(offspring, lower, upper)


def replacement(
    parents: np.ndarray,
    fitness_parents: np.ndarray,
    offspring: np.ndarray,
    fitness_offspring: np.ndarray,
    elitism: int,
) -> Tuple[np.ndarray, np.ndarray]:
    k = min(elitism, len(parents), len(offspring))
    if k <= 0:
        return offspring, fitness_offspring
    elite_idx = np.argsort(fitness_parents)[:k]
    worst_offspring_idx = np.argsort(fitness_offspring)[-k:]
    offspring[worst_offspring_idx] = parents[elite_idx]
    fitness_offspring[worst_offspring_idx] = fitness_parents[elite_idx]
    return offspring, fitness_offspring


def _initialize_ga_state(
    config: GAParameters,
    dim: int,
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, List[float], List[float], bool]:
    population = initialize_population(config.population_size, dim, lower_bound, upper_bound, rng)
    fitness, exhausted = fe_evaluate_population(population, objective)

    if fitness.size == 0:
        return population, fitness, population[0].copy(), float("inf"), [], [], exhausted

    best_idx = int(np.argmin(fitness))
    best_solution = population[best_idx].copy()
    best_value = float(fitness[best_idx])
    return population, fitness, best_solution, best_value, [best_value], [float(np.mean(fitness))], exhausted


def _update_best_from_fitness(
    population: np.ndarray,
    fitness: np.ndarray,
    best_solution: np.ndarray,
    best_value: float,
) -> Tuple[np.ndarray, float]:
    if fitness.size == 0:
        return best_solution, best_value
    best_idx = int(np.argmin(fitness))
    cand_value = float(fitness[best_idx])
    if cand_value < best_value:
        return population[best_idx].copy(), cand_value
    return best_solution, best_value


def _select_and_reproduce(
    population: np.ndarray,
    fitness: np.ndarray,
    config: GAParameters,
    rng: np.random.Generator,
) -> np.ndarray:
    if config.selection_type == "roulette":
        idx = roulette_selection(fitness, rng)
    elif config.selection_type == "rank":
        idx = rank_selection(fitness, rng)
    else:
        idx = tournament_selection(fitness, config.tournament_size, rng)
    mating_pool = population[idx]

    offspring = np.empty_like(mating_pool)
    for i in range(0, config.population_size, 2):
        parent1 = mating_pool[i]
        parent2 = mating_pool[(i + 1) % config.population_size]
        if rng.random() < config.crossover_rate:
            if config.crossover_type == "blend":
                child1, child2 = blend_crossover(parent1, parent2, rng, alpha=config.blend_alpha)
            elif config.crossover_type == "uniform":
                child1, child2 = uniform_crossover(parent1, parent2, rng)
            else:
                child1, child2 = arithmetic_crossover(parent1, parent2, rng)
        else:
            child1, child2 = parent1.copy(), parent2.copy()
        offspring[i] = child1
        if i + 1 < config.population_size:
            offspring[i + 1] = child2
    return offspring


def _apply_adaptive_mutation(generation: int, max_generations: int, config: GAParameters) -> float:
    if config.adaptive_mutation and config.mutation_rate_end is not None:
        progress = generation / max(1, max_generations - 1)
        return config.mutation_rate + (config.mutation_rate_end - config.mutation_rate) * progress
    return config.mutation_rate


def _check_stagnation_and_restart(
    no_improve_counter: int,
    stagnation_limit: int,
    identifier: Optional[str],
    hard_ga_functions: set,
    population: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
    lower_bound: float,
    upper_bound: float,
    dim: int,
    restart_fraction: float,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, bool]:
    if identifier in hard_ga_functions and no_improve_counter >= stagnation_limit:
        num_restart = max(1, int(restart_fraction * len(population)))
        worst_idx = np.argsort(fitness)[-num_restart:]
        population[worst_idx] = rng.uniform(lower_bound, upper_bound, size=(num_restart, dim))
        restarted_fitness, exhausted = fe_evaluate_population(population[worst_idx], objective)
        if restarted_fitness.size > 0:
            fitness[worst_idx[: restarted_fitness.size]] = restarted_fitness
        best_idx = int(np.argmin(fitness))
        return (
            population,
            fitness,
            population[best_idx].copy(),
            float(fitness[best_idx]),
            0,
            exhausted,
        )

    best_idx = int(np.argmin(fitness))
    return population, fitness, population[best_idx].copy(), float(fitness[best_idx]), no_improve_counter, False


def _local_search_refinement(
    best_solution: np.ndarray,
    best_value: float,
    identifier: Optional[str],
    lower_bound: float,
    upper_bound: float,
    rng: np.random.Generator,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, float, bool]:
    if identifier in {"F3", "F4", "F6"}:
        local_iters = 200
        sigma0 = 0.02 * (upper_bound - lower_bound)
    else:
        local_iters = 80
        sigma0 = 0.05 * (upper_bound - lower_bound)

    refined = best_solution.copy()
    refined_val = best_value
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


def run_ga(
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
    """Execute Real-Valued Genetic Algorithm on an objective function."""
    rng = np.random.default_rng(seed)
    identifier = func_name or (metadata.identifier if metadata else None)
    config = configure_ga_parameters(identifier, params)
    counter = FECounter(objective, fe_budget)
    checkpoint = fe_checkpoint if fe_checkpoint is not None else config.population_size
    recorder = FECurveRecorder(checkpoint)

    hard_ga_functions = {"F3", "F4", "F6"}
    easy_ga_functions = {"F1", "F2", "F5", "F7"}
    stagnation_limit = 20
    restart_fraction = 0.4
    epsilon_improve = 1e-5
    early_stop_threshold = 1e-6
    early_stop_patience = 40
    no_improve_counter = 0

    population, fitness, best_solution, best_value, best_curve, mean_curve, exhausted = _initialize_ga_state(
        config, dim, lower_bound, upper_bound, rng, counter
    )
    population_history: List[np.ndarray] = []
    if record_history:
        population_history.append(population.copy())

    if fitness.size == 0 or exhausted:
        if fitness.size > 0:
            recorder.update(counter.fe, best_value)
        recorder.finalize(counter.fe, best_value)
        fe_x, fe_y = recorder.arrays()
        return {
            "best_solution": best_solution,
            "best_value": best_value,
            "best_curve": fe_y,
            "fe_curve_x": fe_x,
            "fe_curve_y": fe_y,
            "mean_curve": np.array(mean_curve),
            "population_history": population_history if record_history else None,
            "position_history": population_history if record_history else None,
            "config": config,
            "fe_used": counter.fe,
            "fe_budget": fe_budget,
        }

    recorder.update(counter.fe, best_value)

    for generation in range(config.max_generations):
        offspring = _select_and_reproduce(population, fitness, config, rng)
        current_mutation_rate = _apply_adaptive_mutation(generation, config.max_generations, config)
        offspring = mutate(
            offspring=offspring,
            mutation_rate=current_mutation_rate,
            mutation_sigma=config.mutation_sigma,
            lower=lower_bound,
            upper=upper_bound,
            rng=rng,
        )
        fitness_offspring, exhausted = fe_evaluate_population(offspring, counter)
        if fitness_offspring.size == 0:
            recorder.update(counter.fe, best_value)
            break
        if exhausted and fitness_offspring.size < offspring.shape[0]:
            best_solution, best_value = _update_best_from_fitness(
                offspring[: fitness_offspring.size], fitness_offspring, best_solution, best_value
            )
            recorder.update(counter.fe, best_value)
            break

        population, fitness = replacement(
            parents=population,
            fitness_parents=fitness,
            offspring=offspring,
            fitness_offspring=fitness_offspring,
            elitism=config.elitism,
        )

        old_best_value = best_value
        best_solution, best_value = _update_best_from_fitness(population, fitness, best_solution, best_value)
        no_improve_counter = 0 if best_value < old_best_value - epsilon_improve else no_improve_counter + 1

        population, fitness, best_solution, best_value, no_improve_counter, exhausted = _check_stagnation_and_restart(
            no_improve_counter,
            stagnation_limit,
            identifier,
            hard_ga_functions,
            population,
            fitness,
            rng,
            lower_bound,
            upper_bound,
            dim,
            restart_fraction,
            counter,
        )
        if exhausted:
            recorder.update(counter.fe, best_value)
            break

        best_curve.append(best_value)
        mean_curve.append(float(np.mean(fitness)))
        recorder.update(counter.fe, best_value)

        if record_history:
            population_history.append(population.copy())

        if (
            identifier in easy_ga_functions
            and best_value <= early_stop_threshold
            and no_improve_counter >= early_stop_patience
        ):
            break
        if counter.exhausted():
            break

    if not counter.exhausted():
        best_solution, best_value, _ = _local_search_refinement(
            best_solution, best_value, identifier, lower_bound, upper_bound, rng, counter
        )
        recorder.update(counter.fe, best_value)

    recorder.finalize(counter.fe, best_value)
    fe_x, fe_y = recorder.arrays()

    return {
        "best_solution": best_solution,
        "best_value": best_value,
        "best_curve": fe_y,
        "fe_curve_x": fe_x,
        "fe_curve_y": fe_y,
        "mean_curve": np.array(mean_curve),
        "population_history": population_history if record_history else None,
        "position_history": population_history if record_history else None,
        "config": config,
        "fe_used": counter.fe,
        "fe_budget": fe_budget,
    }
