"""Undirected star. Node 0 is the hub, and every spoke has weight 1."""

from __future__ import annotations

import numpy as np


def adjacency(n_nodes: int, seed: int) -> np.ndarray:
    del seed
    matrix = np.zeros((n_nodes, n_nodes), dtype=float)
    matrix[0, 1:] = 1.0
    matrix[1:, 0] = 1.0
    return matrix
