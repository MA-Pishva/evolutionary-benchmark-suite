"""2D contour and 3D surface population trajectory animations for GA, PSO, CSO, and SFLA."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import FuncAnimation, PillowWriter

from ..problems.functions import BenchmarkFunction

ALGO_COLORS = {
    "GA": "#e41a1c",
    "PSO": "#377eb8",
    "CSO": "#4daf4a",
    "SFLA": "#ff7f0e",
}


def generate_grid(meta: BenchmarkFunction, points: int = 80) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 2D slice meshgrid over the first two dimensions for visualization."""
    limit = min(max(abs(meta.lower_bound), abs(meta.upper_bound), 5.0), 50.0)
    lower = max(meta.lower_bound, -limit)
    upper = min(meta.upper_bound, limit)
    xs = np.linspace(lower, upper, points)
    ys = np.linspace(lower, upper, points)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    template = np.zeros(meta.dimension)
    for i in range(points):
        for j in range(points):
            template[:] = 0.0
            template[0] = X[i, j]
            if meta.dimension > 1:
                template[1] = Y[i, j]
            Z[i, j] = meta.function(template)
    return X, Y, Z


def _prepare_history(history: np.ndarray, max_frames: int = 80) -> np.ndarray:
    frames = history.shape[0]
    if frames <= max_frames:
        return history
    indices = np.linspace(0, frames - 1, max_frames, dtype=int)
    return history[indices]


def _extract_xy(history_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = history_frame[:, 0]
    y = history_frame[:, 1] if history_frame.shape[1] > 1 else np.zeros_like(x)
    return x, y


def _save_animation(animation: FuncAnimation, path: Path, fps: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps))
    return path


def animate_algorithm_2d(
    meta: BenchmarkFunction,
    history: np.ndarray,
    algorithm: str,
    gif_dir: Path = Path("outputs/gifs"),
    show: bool = False,
    save: bool = True,
) -> Optional[Path]:
    """Render a 2D contour animation of population convergence."""
    if not show:
        matplotlib.use("Agg", force=False)

    reduced = _prepare_history(np.asarray(history))
    X, Y, Z = generate_grid(meta, points=60)
    color = ALGO_COLORS.get(algorithm, "#ff7f0e")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(X, Y, Z, levels=40, cmap="viridis")
    scatter = ax.scatter([], [], c=color, s=25, alpha=0.85, edgecolors="white", linewidths=0.4)

    def update(frame: int):
        x, y = _extract_xy(reduced[frame])
        scatter.set_offsets(np.column_stack((x, y)))
        ax.set_title(f"{algorithm} on {meta.identifier} ({meta.name}) - step {frame + 1}")
        return (scatter,)

    anim = FuncAnimation(fig, update, frames=reduced.shape[0], interval=100, blit=True)
    out_path: Optional[Path] = None
    if save:
        out_path = _save_animation(anim, gif_dir / f"{meta.identifier}_{algorithm}_2d.gif", fps=8)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path


def animate_algorithm_3d(
    meta: BenchmarkFunction,
    history: np.ndarray,
    algorithm: str,
    gif_dir: Path = Path("outputs/gifs"),
    show: bool = False,
    save: bool = True,
) -> Optional[Path]:
    """Render a 3D surface animation of population convergence."""
    if not show:
        matplotlib.use("Agg", force=False)

    reduced = _prepare_history(np.asarray(history), max_frames=50)
    X, Y, Z = generate_grid(meta, points=45)
    color = ALGO_COLORS.get(algorithm, "#ff7f0e")

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap=cm.coolwarm, linewidth=0, antialiased=True, alpha=0.5)
    scatter = ax.scatter([], [], [], c=color, s=22)

    def update(frame: int):
        coords = reduced[frame]
        x, y = _extract_xy(coords)
        lifted = np.zeros((coords.shape[0], meta.dimension))
        lifted[:, : coords.shape[1]] = coords
        z = np.apply_along_axis(meta.function, 1, lifted)
        scatter._offsets3d = (x, y, z)
        ax.set_title(f"{algorithm} on {meta.identifier} (3D) - step {frame + 1}")
        return (scatter,)

    anim = FuncAnimation(fig, update, frames=reduced.shape[0], interval=120, blit=False)
    out_path: Optional[Path] = None
    if save:
        out_path = _save_animation(anim, gif_dir / f"{meta.identifier}_{algorithm}_3d.gif", fps=6)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out_path
