"""Undirected cycle. Every edge has weight 1 in both directions."""

from __future__ import annotations

import numpy as np


def adjacency(n_nodes: int, seed: int) -> np.ndarray:
    del seed
    matrix = np.zeros((n_nodes, n_nodes), dtype=float)
    for node in range(n_nodes):
        matrix[node, (node - 1) % n_nodes] = 1.0
        matrix[node, (node + 1) % n_nodes] = 1.0
    return matrix
