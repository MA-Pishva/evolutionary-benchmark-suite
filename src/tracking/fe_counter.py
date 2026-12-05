"""Function evaluation (FE) budget enforcement and checkpoint recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np


class FEBudgetExceeded(RuntimeError):
    """Raised when an algorithm exhausts its allocated FE budget."""


class FECounter:
    """Objective wrapper that counts evaluations and enforces max_fe."""

    def __init__(self, objective: Callable[[np.ndarray], float], max_fe: Optional[int] = None) -> None:
        self._objective = objective
        self._max_fe = max_fe
        self._fe = 0

    def __call__(self, x: np.ndarray) -> float:
        if self._max_fe is not None and self._fe >= self._max_fe:
            raise FEBudgetExceeded("Function evaluation budget exhausted.")
        value = float(self._objective(np.asarray(x)))
        self._fe += 1
        return value

    @property
    def fe(self) -> int:
        return self._fe

    @property
    def max_fe(self) -> Optional[int]:
        return self._max_fe

    @property
    def remaining(self) -> Optional[int]:
        if self._max_fe is None:
            return None
        return max(0, self._max_fe - self._fe)

    def exhausted(self) -> bool:
        return self._max_fe is not None and self._fe >= self._max_fe


@dataclass
class FECurveRecorder:
    """Sample best-so-far objective values at uniform FE checkpoints."""

    checkpoint: int
    x: List[int] = field(default_factory=list)
    y: List[float] = field(default_factory=list)
    _next: int = field(init=False)

    def __post_init__(self) -> None:
        self.checkpoint = max(1, int(self.checkpoint))
        self._next = self.checkpoint

    def update(self, fe: int, best_value: float) -> None:
        while fe >= self._next:
            self.x.append(self._next)
            self.y.append(float(best_value))
            self._next += self.checkpoint

    def finalize(self, fe: int, best_value: float) -> None:
        if not self.x:
            self.x.append(max(1, int(fe)))
            self.y.append(float(best_value))
            return
        if fe > self.x[-1]:
            self.x.append(int(fe))
            self.y.append(float(best_value))

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.array(self.x, dtype=int), np.array(self.y, dtype=float)


def evaluate_population(
    population: np.ndarray,
    objective: Callable[[np.ndarray], float],
) -> Tuple[np.ndarray, bool]:
    """Evaluate a 2D population array until completion or FE exhaustion."""
    values = np.empty(population.shape[0], dtype=float)
    for idx, row in enumerate(population):
        try:
            values[idx] = objective(row)
        except FEBudgetExceeded:
            return values[:idx], True
    return values, False


def evaluate_candidates(
    candidates: Iterable[np.ndarray],
    objective: Callable[[np.ndarray], float],
) -> Tuple[List[float], bool]:
    """Evaluate a sequence of candidate vectors until FE exhaustion."""
    values: List[float] = []
    for cand in candidates:
        try:
            values.append(objective(cand))
        except FEBudgetExceeded:
            return values, True
    return values, False
