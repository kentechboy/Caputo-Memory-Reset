"""Identification tools for the linearized Caputo--Kuramoto model.

The synchronized, identical-frequency Kuramoto network linearizes to

    D_t^alpha x(t) = -kappa L x(t),

where ``L`` is a symmetric normalized graph Laplacian.  In its eigenbasis each
excited mode follows a Mittag--Leffler relaxation.  This module keeps that
physics explicit so the order ``alpha`` and coupling ``kappa`` can be fitted
without differentiating noisy observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Iterable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pymittagleffler import mittag_leffler
from scipy.optimize import least_squares

FloatArray = NDArray[np.float64]


def graph_laplacian(
    adjacency: ArrayLike, *, normalized_by_degree: bool = False
) -> FloatArray:
    """Return a symmetric combinatorial (or degree-normalized) Laplacian."""
    adjacency = np.asarray(adjacency, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    if not np.allclose(adjacency, adjacency.T):
        raise ValueError("adjacency must be symmetric")
    if np.any(adjacency < 0):
        raise ValueError("adjacency weights must be nonnegative")
    degree = adjacency.sum(axis=1)
    laplacian = np.diag(degree) - adjacency
    if normalized_by_degree:
        if np.any(degree <= 0):
            raise ValueError("degree normalization requires no isolated vertices")
        inv_sqrt = np.diag(1.0 / np.sqrt(degree))
        laplacian = inv_sqrt @ laplacian @ inv_sqrt
    return np.asarray(laplacian, dtype=float)


def complete_mean_field_laplacian(n_nodes: int) -> FloatArray:
    """Laplacian matching the all-to-all Kuramoto mean-field convention."""
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least two")
    return np.eye(n_nodes) - np.ones((n_nodes, n_nodes)) / n_nodes


def spectral_basis(
    laplacian: ArrayLike, *, tol: float = 1e-10
) -> tuple[FloatArray, FloatArray]:
    """Return positive eigenvalues and corresponding orthonormal eigenvectors."""
    laplacian = np.asarray(laplacian, dtype=float)
    values, vectors = np.linalg.eigh(laplacian)
    keep = values > tol
    if not np.any(keep):
        raise ValueError("laplacian has no positive mode")
    return values[keep], vectors[:, keep]


def ml_relaxation(times: ArrayLike, alpha: float, rates: ArrayLike) -> FloatArray:
    """Evaluate E_alpha(-rate * t**alpha) for nonnegative times and rates."""
    times = np.asarray(times, dtype=float)
    rates = np.asarray(rates, dtype=float)
    if np.any(times < 0) or np.any(rates < 0):
        raise ValueError("times and rates must be nonnegative")
    if not (0 < alpha <= 1):
        raise ValueError("alpha must lie in (0, 1]")
    z = -rates[..., None] * times[None, ...] ** alpha
    values = mittag_leffler(z, alpha, 1.0)
    return np.asarray(np.real_if_close(values, tol=1000).real, dtype=float)


def mode_trajectory(
    times: ArrayLike,
    eigenvalues: ArrayLike,
    initial_modes: ArrayLike,
    alpha: float,
    coupling: float,
) -> FloatArray:
    """Return ``[time, positive_mode]`` trajectories."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    initial_modes = np.asarray(initial_modes, dtype=float)
    if eigenvalues.shape != initial_modes.shape:
        raise ValueError("eigenvalues and initial_modes must have the same shape")
    if coupling <= 0:
        raise ValueError("coupling must be positive")
    decay = ml_relaxation(times, alpha, coupling * eigenvalues)
    return (initial_modes[:, None] * decay).T


def phase_trajectory(
    times: ArrayLike,
    eigenvalues: ArrayLike,
    eigenvectors: ArrayLike,
    initial_phase: ArrayLike,
    alpha: float,
    coupling: float,
) -> FloatArray:
    """Return mean-centered phase trajectories under the linearized model."""
    eigenvectors = np.asarray(eigenvectors, dtype=float)
    initial_phase = np.asarray(initial_phase, dtype=float)
    initial_phase = initial_phase - initial_phase.mean()
    initial_modes = eigenvectors.T @ initial_phase
    modes = mode_trajectory(times, eigenvalues, initial_modes, alpha, coupling)
    return modes @ eigenvectors.T


def kuramoto_order_parameter(phases: ArrayLike) -> FloatArray:
    """Compute |N^{-1} sum exp(i theta)| along the last axis."""
    phases = np.asarray(phases, dtype=float)
    return np.abs(np.mean(np.exp(1j * phases), axis=-1))


def semigroup_defect(
    t: float,
    s: float,
    alpha: float,
    rates: ArrayLike,
) -> FloatArray:
    """S_alpha(t+s)-S_alpha(s)S_alpha(t) for independent spectral modes."""
    rates = np.asarray(rates, dtype=float)
    joined = ml_relaxation([t + s], alpha, rates)[:, 0]
    first = ml_relaxation([t], alpha, rates)[:, 0]
    second = ml_relaxation([s], alpha, rates)[:, 0]
    return joined - first * second


def finite_difference_jacobian(
    times: ArrayLike,
    eigenvalues: ArrayLike,
    initial_modes: ArrayLike,
    alpha: float,
    coupling: float,
    *,
    h_alpha: float = 2e-4,
    h_log_coupling: float = 2e-4,
) -> FloatArray:
    """Jacobian of modal observations with respect to (alpha, log coupling)."""
    if not (h_alpha < alpha < 1.0 - h_alpha):
        raise ValueError("alpha too close to a differentiation boundary")
    plus_a = mode_trajectory(
        times, eigenvalues, initial_modes, alpha + h_alpha, coupling
    )
    minus_a = mode_trajectory(
        times, eigenvalues, initial_modes, alpha - h_alpha, coupling
    )
    d_alpha = (plus_a - minus_a) / (2 * h_alpha)
    plus_k = mode_trajectory(
        times, eigenvalues, initial_modes, alpha, coupling * np.exp(h_log_coupling)
    )
    minus_k = mode_trajectory(
        times, eigenvalues, initial_modes, alpha, coupling * np.exp(-h_log_coupling)
    )
    d_log_k = (plus_k - minus_k) / (2 * h_log_coupling)
    return np.column_stack([d_alpha.ravel(), d_log_k.ravel()])


def fisher_information(
    times: ArrayLike,
    eigenvalues: ArrayLike,
    initial_modes: ArrayLike,
    alpha: float,
    coupling: float,
    noise_std: float,
) -> FloatArray:
    """Local Gaussian Fisher information for phase-resolved observations."""
    if noise_std <= 0:
        raise ValueError("noise_std must be positive")
    jacobian = finite_difference_jacobian(
        times, eigenvalues, initial_modes, alpha, coupling
    )
    return jacobian.T @ jacobian / noise_std**2


def robust_greedy_d_optimal_times(
    candidates: ArrayLike,
    budget: int,
    eigenvalues: ArrayLike,
    initial_modes: ArrayLike,
    prior: Iterable[tuple[float, float]],
    *,
    noise_std: float = 1.0,
    ridge: float = 1e-9,
) -> FloatArray:
    """Greedy Bayesian D-optimal snapshot schedule over a finite prior grid.

    Each candidate contributes the prior-average local Fisher information from
    one phase-resolved snapshot.  The returned schedule contains unique times.
    """
    candidates = np.asarray(candidates, dtype=float)
    if budget < 1 or budget > candidates.size:
        raise ValueError("budget must be between one and len(candidates)")
    prior = tuple(prior)
    if not prior:
        raise ValueError("prior must be nonempty")
    contributions = []
    for time in candidates:
        info = np.zeros((2, 2), dtype=float)
        for alpha, coupling in prior:
            info += fisher_information(
                [time], eigenvalues, initial_modes, alpha, coupling, noise_std
            )
        contributions.append(info / len(prior))

    selected: list[int] = []
    total = ridge * np.eye(2)
    available = set(range(candidates.size))
    for _ in range(budget):
        best_index = max(
            available,
            key=lambda idx: np.linalg.slogdet(total + contributions[idx])[1],
        )
        selected.append(best_index)
        available.remove(best_index)
        total += contributions[best_index]
    return np.sort(candidates[selected])


@dataclass(frozen=True)
class FitResult:
    alpha: float
    coupling: float
    cost: float
    success: bool
    fisher_condition: float


def fit_fractional_kuramoto(
    times: ArrayLike,
    observations: ArrayLike,
    eigenvalues: ArrayLike,
    eigenvectors: ArrayLike,
    initial_phase: ArrayLike,
    *,
    noise_std: float,
    modality: Literal["phase", "order"] = "phase",
    alpha_bounds: tuple[float, float] = (0.35, 0.995),
    coupling_bounds: tuple[float, float] = (0.05, 5.0),
) -> FitResult:
    """Fit order and coupling by bounded multi-start nonlinear least squares."""
    times = np.asarray(times, dtype=float)
    observations = np.asarray(observations, dtype=float)
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    eigenvectors = np.asarray(eigenvectors, dtype=float)
    initial_phase = np.asarray(initial_phase, dtype=float)
    if noise_std <= 0:
        raise ValueError("noise_std must be positive")

    def predict(parameters: FloatArray) -> FloatArray:
        alpha, log_coupling = parameters
        phase = phase_trajectory(
            times,
            eigenvalues,
            eigenvectors,
            initial_phase,
            float(alpha),
            float(np.exp(log_coupling)),
        )
        if modality == "phase":
            return phase
        if modality == "order":
            return kuramoto_order_parameter(phase)
        raise ValueError(f"unknown modality: {modality}")

    def residual(parameters: FloatArray) -> FloatArray:
        return ((predict(parameters) - observations) / noise_std).ravel()

    lower = np.array([alpha_bounds[0], log(coupling_bounds[0])])
    upper = np.array([alpha_bounds[1], log(coupling_bounds[1])])
    starts = [
        np.array([a, log(k)])
        for a in (0.45, 0.65, 0.85, 0.97)
        for k in (0.15, 0.6, 1.5, 4.0)
    ]
    fits = [
        least_squares(
            residual,
            np.clip(start, lower + 1e-8, upper - 1e-8),
            bounds=(lower, upper),
            method="trf",
            max_nfev=300,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        for start in starts
    ]
    best = min(fits, key=lambda fit: fit.cost)
    singular_values = np.linalg.svd(best.jac, compute_uv=False)
    if singular_values.size < 2 or singular_values[-1] <= 1e-14:
        condition = float("inf")
    else:
        condition = float((singular_values[0] / singular_values[-1]) ** 2)
    return FitResult(
        alpha=float(best.x[0]),
        coupling=float(np.exp(best.x[1])),
        cost=float(best.cost),
        success=bool(best.success),
        fisher_condition=condition,
    )


def fit_markovian_coupling(
    times: ArrayLike,
    observations: ArrayLike,
    eigenvalues: ArrayLike,
    eigenvectors: ArrayLike,
    initial_phase: ArrayLike,
    *,
    noise_std: float,
) -> FitResult:
    """Fit the misspecified alpha=1 (Markovian) relaxation baseline."""
    times = np.asarray(times, dtype=float)
    observations = np.asarray(observations, dtype=float)

    def residual(log_coupling: FloatArray) -> FloatArray:
        prediction = phase_trajectory(
            times,
            eigenvalues,
            eigenvectors,
            initial_phase,
            1.0,
            float(np.exp(log_coupling[0])),
        )
        return ((prediction - observations) / noise_std).ravel()

    fit = least_squares(
        residual,
        np.array([0.0]),
        bounds=(np.array([log(0.05)]), np.array([log(5.0)])),
        max_nfev=300,
    )
    return FitResult(
        alpha=1.0,
        coupling=float(np.exp(fit.x[0])),
        cost=float(fit.cost),
        success=bool(fit.success),
        fisher_condition=float("nan"),
    )
