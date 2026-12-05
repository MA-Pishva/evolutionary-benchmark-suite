"""Standard continuous optimization benchmark functions (F1-F7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable

import numpy as np


@dataclass
class BenchmarkFunction:
    """Metadata and callable definition for a benchmark objective."""

    identifier: str
    name: str
    function: Callable[[np.ndarray], float]
    dimension: int
    lower_bound: float
    upper_bound: float
    global_minimum: np.ndarray
    global_minimum_value: float
    modality: str


def sphere(x: np.ndarray) -> float:
    """F1: Sphere unimodal function."""
    x = np.asarray(x)
    return float(np.sum(x ** 2))


def step(x: np.ndarray) -> float:
    """F2: Discontinuous Step function."""
    x = np.asarray(x)
    return float(6 * x.size + np.sum(np.floor(x)))


def rastrigin(x: np.ndarray) -> float:
    """F3: Rastrigin multimodal function."""
    x = np.asarray(x)
    n = x.size
    return float(10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def double_schwefel(x: np.ndarray) -> float:
    """F4: Schwefel 1.2 (Sum of Double Schwefel) unimodal function."""
    x = np.asarray(x)
    cumulative = np.cumsum(x)
    return float(np.sum(cumulative ** 2))


def griewank(x: np.ndarray) -> float:
    """F5: Griewank multimodal function."""
    x = np.asarray(x)
    part_a = np.sum(x ** 2) / 4000.0
    indices = np.arange(1, x.size + 1)
    part_b = np.prod(np.cos(x / np.sqrt(indices)))
    return float(part_a - part_b + 1)


def ackley(x: np.ndarray) -> float:
    """F6: Ackley multimodal function."""
    x = np.asarray(x)
    n = x.size
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    term1 = -20 * np.exp(-0.2 * np.sqrt(sum_sq / n))
    term2 = -np.exp(sum_cos / n)
    return float(20 + np.e + term1 + term2)


_A = np.array(
    [
        [-32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32],
        [-32, -32, -32, -32, -32, -16, -16, -16, -16, -16, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32],
    ],
    dtype=float,
)


def foxholes(x: np.ndarray) -> float:
    """F7: Shekel's Foxholes 2D multimodal function."""
    x = np.asarray(x)
    diffs = x.reshape(-1, 1) - _A
    powers = diffs ** 6
    denom = np.arange(1, 26, dtype=float) + np.sum(powers, axis=0)
    return float(1.0 / (0.002 + np.sum(1.0 / denom)))


_DEFAULT_DIM = 30


def _build_registry() -> Dict[str, BenchmarkFunction]:
    registry: Dict[str, BenchmarkFunction] = {}
    registry["F1"] = BenchmarkFunction(
        identifier="F1",
        name="Sphere",
        function=sphere,
        dimension=_DEFAULT_DIM,
        lower_bound=-5.12,
        upper_bound=5.12,
        global_minimum=np.zeros(_DEFAULT_DIM),
        global_minimum_value=0.0,
        modality="unimodal",
    )
    registry["F2"] = BenchmarkFunction(
        identifier="F2",
        name="Step",
        function=step,
        dimension=_DEFAULT_DIM,
        lower_bound=-5.12,
        upper_bound=5.12,
        global_minimum=np.full(_DEFAULT_DIM, -5.12),
        global_minimum_value=0.0,
        modality="unimodal",
    )
    registry["F3"] = BenchmarkFunction(
        identifier="F3",
        name="Rastrigin",
        function=rastrigin,
        dimension=_DEFAULT_DIM,
        lower_bound=-5.12,
        upper_bound=5.12,
        global_minimum=np.zeros(_DEFAULT_DIM),
        global_minimum_value=0.0,
        modality="multimodal",
    )
    registry["F4"] = BenchmarkFunction(
        identifier="F4",
        name="Sum of Double Schwefel",
        function=double_schwefel,
        dimension=_DEFAULT_DIM,
        lower_bound=-65.536,
        upper_bound=65.536,
        global_minimum=np.zeros(_DEFAULT_DIM),
        global_minimum_value=0.0,
        modality="unimodal",
    )
    registry["F5"] = BenchmarkFunction(
        identifier="F5",
        name="Griewank",
        function=griewank,
        dimension=_DEFAULT_DIM,
        lower_bound=-600.0,
        upper_bound=600.0,
        global_minimum=np.zeros(_DEFAULT_DIM),
        global_minimum_value=0.0,
        modality="multimodal",
    )
    registry["F6"] = BenchmarkFunction(
        identifier="F6",
        name="Ackley",
        function=ackley,
        dimension=_DEFAULT_DIM,
        lower_bound=-32.768,
        upper_bound=32.768,
        global_minimum=np.zeros(_DEFAULT_DIM),
        global_minimum_value=0.0,
        modality="multimodal",
    )
    registry["F7"] = BenchmarkFunction(
        identifier="F7",
        name="Foxholes",
        function=foxholes,
        dimension=2,
        lower_bound=-65.536,
        upper_bound=65.536,
        global_minimum=np.array([-32.0, -32.0]),
        global_minimum_value=foxholes(np.array([-32.0, -32.0])),
        modality="multimodal",
    )
    return registry


_REGISTRY = _build_registry()


def get_benchmark_functions() -> Iterable[BenchmarkFunction]:
    """Return all registered benchmark functions."""
    return _REGISTRY.values()


def get_function(identifier: str) -> BenchmarkFunction:
    """Look up a benchmark function by identifier (e.g. 'F1')."""
    if identifier not in _REGISTRY:
        raise KeyError(f"Unknown function identifier: {identifier}")
    return _REGISTRY[identifier]


def evaluate_function(identifier: str, x: np.ndarray) -> float:
    """Evaluate a registered benchmark function at vector x."""
    func = get_function(identifier)
    return func.function(np.asarray(x))
