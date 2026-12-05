"""High-level FE budget tracker combining counter, curve recorder, and log."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .fe_counter import FECounter, FECurveRecorder, evaluate_population


class FETracker:
    """Unified FE tracker for population-based metaheuristics."""

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        max_fe: Optional[int] = None,
        checkpoint: int = 1,
    ) -> None:
        self._counter = FECounter(objective, max_fe)
        self._recorder = FECurveRecorder(checkpoint)
        self._history: List[Dict[str, float]] = []
        self.stop_reason: Optional[str] = None

    @property
    def fe(self) -> int:
        return self._counter.fe

    def exhausted(self) -> bool:
        return self._counter.exhausted()

    def evaluate(self, x: np.ndarray) -> float:
        return self._counter(x)

    def evaluate_population(self, population: np.ndarray) -> Tuple[np.ndarray, bool]:
        return evaluate_population(population, self._counter)

    def update_curve(self, best_value: float) -> None:
        self._recorder.update(self.fe, best_value)

    def finalize_curve(self, best_value: float) -> None:
        self._recorder.finalize(self.fe, best_value)

    def curve_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._recorder.arrays()

    def log_iteration(self, iteration: int, best_value: float) -> None:
        self._history.append(
            {"iteration": float(iteration), "fe": float(self.fe), "best_value": float(best_value)}
        )

    def history_dicts(self) -> List[Dict[str, float]]:
        return list(self._history)
