# Evolutionary Benchmark Suite

FE-budgeted benchmarking framework comparing **GA**, **PSO**, **CSO**, and **SFLA** across seven standard continuous optimization functions (F1–F7), featuring non-parametric statistical analysis and 2D/3D population trajectory animations.

## Key Features

- **Four Metaheuristics (`src/algorithms/`):** Real-valued Genetic Algorithm (`ga.py`), Particle Swarm Optimization (`pso.py`), Cat Swarm Optimization (`cso.py`), and Shuffled Frog Leaping Algorithm (`sfla.py`) with adaptive control and stagnation restarts.
- **Fair FE-Budgeted Evaluation (`src/tracking/`):** Strict function-evaluation (`FE`) counting, checkpointed convergence curves, Area Under Curve (AUC), Time-to-Threshold (TTT), and Expected Running Time (ERT).
- **Benchmark Suite (`src/problems/`):** Sphere (F1), Step (F2), Rastrigin (F3), Double Schwefel (F4), Griewank (F5), Ackley (F6), and Shekel's Foxholes (F7) with reflective boundary handling.
- **Visualizations & Statistical Tests (`src/analysis/`):** Convergence curves, comparison bar/table plots, 2D contour & 3D surface GIF animations, Friedman ranking, and Holm-Bonferroni corrected pairwise Wilcoxon tests with Cliff's delta.

## Tech Stack

- **Language:** Python 3.10+
- **Libraries:** NumPy, Pandas, SciPy, Matplotlib, Pillow, imageio

## Project Structure

```text
evolutionary-benchmark-suite/
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── experiments.py
│   ├── algorithms/      # ga.py, pso.py, cso.py, sfla.py
│   ├── problems/        # functions.py, bounds.py
│   ├── tracking/        # fe_counter.py, fe_tracker.py
│   └── analysis/        # plots.py, animations.py, stats_tests.py
├── tests/
│   └── test_benchmark.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quickstart

```fish
python3 -m venv .venv
source .venv/bin/activate.fish
pip install -r requirements.txt
pip install -e ".[dev]"

# Run unit & integration tests
pytest -v

# Run a quick benchmark across F1,F3,F7
python3 -m src.cli run --functions F1,F3,F7 --algorithms GA,PSO,CSO,SFLA --dims 10 --runs 5 --fe_budget 5000

# Generate comparison plots, statistical tests, and 2D/3D trajectory GIFs
python3 -m src.cli plots --out outputs
python3 -m src.cli stats --out outputs
python3 -m src.cli animate --function F7 --algorithm CSO --fe_budget 2000 --view both
```
