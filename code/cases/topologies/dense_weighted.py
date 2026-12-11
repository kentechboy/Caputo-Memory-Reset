"""Dense directed graph. Off-diagonal weights are Uniform(0.15, 1) at the given seed."""

from __future__ import annotations

import numpy as np


def adjacency(n_nodes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(0.15, 1.0, size=(n_nodes, n_nodes))
    np.fill_diagonal(matrix, 0.0)
    return matrix
