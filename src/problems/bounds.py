"""Boundary-handling utilities for continuous optimization."""

from __future__ import annotations

import numpy as np


def reflect_bounds(x: np.ndarray, lower_bound: float, upper_bound: float) -> np.ndarray:
    """Reflect coordinates back into [lower_bound, upper_bound] without clipping bias."""
    span = upper_bound - lower_bound
    if span <= 0:
        return np.clip(x, lower_bound, upper_bound)
    y = np.mod(x - lower_bound, 2.0 * span)
    y = np.where(y > span, 2.0 * span - y, y)
    return lower_bound + y
