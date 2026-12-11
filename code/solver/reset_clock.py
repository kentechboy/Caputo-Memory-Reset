"""Vector-field-free fractional-order identification after a memory reset.

For an autonomous Caputo system ``D^alpha x = f(x)``, clearing the memory at
the current state creates a new fractional clock.  If ``y = Cx + b`` and the projected leading fractional drive is nonzero, then

    (y(2h) - y(0)) = 2**alpha * (y(h) - y(0)) + O(h**(2*alpha)).

The clock quotient below estimates ``2**alpha`` without knowing ``f``, the
network graph, coupling strength, or the sensor offset and scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gamma, log2
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
VectorField = Callable[[FloatArray], FloatArray]


def caputo_product_integrate(
    initial: ArrayLike,
    rhs: VectorField,
    alpha: float,
    dt: float,
    n_steps: int,
) -> FloatArray:
    """Integrate an autonomous Caputo system on a uniform grid.

    Fractional orders use the explicit product-integration rule obtained by
    holding the right-hand side constant on each time cell.  At ``alpha=1``
    we use RK4 so the Markov boundary is not contaminated by Euler error.
    """
    initial = np.asarray(initial, dtype=float)
    if initial.ndim != 1:
        raise ValueError("initial must be a one-dimensional state")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if not np.isfinite(initial).all():
        raise ValueError("initial must contain only finite values")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be positive")
    if (
        not isinstance(n_steps, (int, np.integer))
        or isinstance(n_steps, bool)
        or n_steps < 1
    ):
        raise ValueError("n_steps must be a positive integer")

    def evaluate(state: FloatArray) -> FloatArray:
        value = np.asarray(rhs(state), dtype=float)
        if value.shape != initial.shape:
            raise ValueError("rhs must return a vector matching initial")
        if not np.isfinite(value).all():
            raise ValueError("rhs must return only finite values")
        return value

    states = np.empty((n_steps + 1, initial.size), dtype=float)
    states[0] = initial

    if np.isclose(alpha, 1.0, rtol=0.0, atol=1e-14):
        for step in range(n_steps):
            state = states[step]
            k1 = evaluate(state)
            k2 = evaluate(state + 0.5 * dt * k1)
            k3 = evaluate(state + 0.5 * dt * k2)
            k4 = evaluate(state + dt * k3)
            next_state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            if not np.isfinite(next_state).all():
                raise FloatingPointError("integration produced a non-finite state")
            states[step + 1] = next_state
        return states

    rhs_history = np.empty((n_steps, initial.size), dtype=float)
    coefficient = dt**alpha / gamma(alpha + 1.0)
    rhs_history[0] = evaluate(initial)

    for step in range(1, n_steps + 1):
        lags = np.arange(step, 0, -1, dtype=float)
        weights = coefficient * (lags**alpha - (lags - 1.0) ** alpha)
        next_state = initial + weights @ rhs_history[:step]
        if not np.isfinite(next_state).all():
            raise FloatingPointError("integration produced a non-finite state")
        states[step] = next_state
        if step < n_steps:
            rhs_history[step] = evaluate(states[step])
    return states


def kuramoto_graph_rhs(
    state: ArrayLike,
    intrinsic_frequency: ArrayLike,
    coupling: float,
    adjacency: ArrayLike,
) -> FloatArray:
    """Evaluate a row-normalized weighted, possibly directed Kuramoto field."""
    state = np.asarray(state, dtype=float)
    intrinsic_frequency = np.asarray(intrinsic_frequency, dtype=float)
    adjacency = np.asarray(adjacency, dtype=float)
    if state.ndim != 1 or intrinsic_frequency.shape != state.shape:
        raise ValueError("state and intrinsic_frequency must be matching vectors")
    if adjacency.shape != (state.size, state.size):
        raise ValueError("adjacency must be square and match the state")
    if np.any(adjacency < 0.0):
        raise ValueError("adjacency weights must be nonnegative")
    if not np.isfinite(state).all() or not np.isfinite(intrinsic_frequency).all():
        raise ValueError("state and intrinsic_frequency must be finite")
    if not np.isfinite(adjacency).all() or not np.isfinite(coupling):
        raise ValueError("adjacency and coupling must be finite")
    degree = adjacency.sum(axis=1)
    if np.any(degree <= 0.0):
        raise ValueError("every node must have positive in-degree")
    phase_difference = state[None, :] - state[:, None]
    interaction = np.sum(adjacency * np.sin(phase_difference), axis=1) / degree
    return intrinsic_frequency + float(coupling) * interaction


def clock_quotient(y0: ArrayLike, yh: ArrayLike, y2h: ArrayLike) -> float:
    """Return the least-squares dyadic clock quotient.

    The quotient regresses the displacement at ``2h`` on that at ``h``.  It
    is translation invariant and invariant to a common nonzero sensor scale.
    """
    y0 = np.asarray(y0, dtype=float).reshape(-1)
    yh = np.asarray(yh, dtype=float).reshape(-1)
    y2h = np.asarray(y2h, dtype=float).reshape(-1)
    if y0.shape != yh.shape or y0.shape != y2h.shape:
        raise ValueError("the three observations must have matching shapes")
    if not (np.isfinite(y0).all() and np.isfinite(yh).all() and np.isfinite(y2h).all()):
        return float("nan")
    first = yh - y0
    second = y2h - y0
    denominator = float(first @ first)
    if not np.isfinite(denominator) or denominator <= np.finfo(float).tiny:
        return float("nan")
    return float(first @ second / denominator)


def alpha_from_quotient(quotient: float) -> float:
    """Map a positive dyadic quotient to a fractional order."""
    if not np.isfinite(quotient) or quotient <= 0.0:
        return float("nan")
    return float(log2(quotient))


def estimate_alpha_clock(y0: ArrayLike, yh: ArrayLike, y2h: ArrayLike) -> float:
    """Estimate the fractional order from three post-reset observations."""
    return alpha_from_quotient(clock_quotient(y0, yh, y2h))


def cross_replicate_clock(
    y0: ArrayLike,
    yh: ArrayLike,
    y2h: ArrayLike,
) -> float:
    """Errors-in-variables quotient using only cross-replicate products.

    Rows are independent repetitions of the same reset experiment.  Omitting
    within-replicate products removes additive zero-mean sensor-noise terms
    from the numerator and denominator expectations.
    """
    y0 = np.asarray(y0, dtype=float)
    yh = np.asarray(yh, dtype=float)
    y2h = np.asarray(y2h, dtype=float)
    if y0.shape != yh.shape or y0.shape != y2h.shape:
        raise ValueError("observations must have matching shapes")
    if y0.ndim == 1:
        y0 = y0[:, None]
        yh = yh[:, None]
        y2h = y2h[:, None]
    if y0.ndim != 2:
        raise ValueError("observations must be [replicate, sensor] arrays")
    if y0.shape[0] < 2:
        raise ValueError("at least two replicates are required")
    if not (np.isfinite(y0).all() and np.isfinite(yh).all() and np.isfinite(y2h).all()):
        return float("nan")

    first = yh - y0
    second = y2h - y0
    numerator = float(first.sum(axis=0) @ second.sum(axis=0) - np.sum(first * second))
    denominator = float(first.sum(axis=0) @ first.sum(axis=0) - np.sum(first * first))
    if (
        not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or denominator <= np.finfo(float).tiny
    ):
        return float("nan")
    return numerator / denominator


def estimate_alpha_cross_replicate(
    y0: ArrayLike,
    yh: ArrayLike,
    y2h: ArrayLike,
) -> float:
    """Estimate order with the cross-replicate corrected quotient."""
    return alpha_from_quotient(cross_replicate_clock(y0, yh, y2h))


@dataclass(frozen=True)
class ClockEstimate:
    alpha: float
    quotient: float
    signal_norm: float


def clock_estimate(y0: ArrayLike, yh: ArrayLike, y2h: ArrayLike) -> ClockEstimate:
    """Return the estimate together with diagnostics used for gating."""
    y0_array = np.asarray(y0, dtype=float).reshape(-1)
    yh_array = np.asarray(yh, dtype=float).reshape(-1)
    quotient = clock_quotient(y0_array, yh_array, y2h)
    return ClockEstimate(
        alpha=alpha_from_quotient(quotient),
        quotient=quotient,
        signal_norm=float(np.linalg.norm(yh_array - y0_array)),
    )
