"""Kuramoto benchmark graphs. One module per topology."""

from __future__ import annotations

import numpy as np

from cases.topologies.dense_weighted import adjacency as dense_weighted
from cases.topologies.directed import adjacency as directed
from cases.topologies.ring import adjacency as ring
from cases.topologies.star import adjacency as star

_BUILDERS = {
    "ring": ring,
    "star": star,
    "directed": directed,
    "dense_weighted": dense_weighted,
}


def topology(name: str, n_nodes: int, seed: int) -> np.ndarray:
    try:
        build = _BUILDERS[name]
    except KeyError as error:
        raise ValueError(f"unknown topology: {name}") from error
    return build(n_nodes, seed)
