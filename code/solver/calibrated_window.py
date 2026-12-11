"""Finite response allowances for a declared positive memory approximation.

Calibration functions take a prior interval and class bounds, never a true
order or field coefficients. The rate construction is used only by generators.
"""

from dataclasses import dataclass
import numpy as np
from .initialized_memory import rate_quadrature
from .observation_window import quotient, power_interval

GAMMA_FLOOR = 1 - np.exp(-1.0)  # Valid for every positive gamma-function argument.


@dataclass(frozen=True)
class Calibration:
    prior: tuple = (0.35, 0.95)
    rate_min: float = 1e-4
    rate_max: float = 1e8
    modes: int = 256
    M: float = 0.0062
    L: float = 0.0064
    radius: float = 0.2
    c: float = 1.3
    a0: float = 0.0049
    M_pre: float = 0.0062
    horizon: float = 0.125


def completed_rates(alpha, modes=256, rate_min=1e-4, rate_max=1e8):
    """Midpoint band plus a positive mode representing the omitted slow rates."""
    rates, weights = rate_quadrature(alpha, modes, rate_min, rate_max)
    slow_weight = np.sin(np.pi * alpha) / np.pi * rate_min ** (1 - alpha) / (1 - alpha)
    return np.r_[rate_min / 2, rates], np.r_[slow_weight, weights]


def constants(cal):
    lo, hi = cal.prior
    if not (0 < lo <= hi < 1 and 0 < cal.rate_min < cal.rate_max and cal.modes >= 2):
        raise ValueError("Invalid prior or memory family")
    step = np.log(cal.rate_max / cal.rate_min) / cal.modes
    return dict(
        step=step,
        midpoint=(1 - lo) * step**2 / 4,
        low_integral=1 / (4 * np.pi * (1 - hi)),
        low_point=1 / (2 * np.pi * lo * (1 - hi)),
        high=1 / (np.pi * lo),
    )


def kernel_boost(cal, horizon):
    if not 0 < horizon <= 1 or cal.rate_min * horizon > 1:
        raise ValueError("The uniform envelope uses normalized times up to one")
    k = constants(cal)
    return (
        1
        + k["midpoint"]
        + k["low_point"] * (cal.rate_min * horizon) ** (2 - cal.prior[1])
    )


def sensor_mismatch_bound(cal, tau):
    """Inherited sensor bound from the declared complete prehistory class.

    Prehistory is one time unit, begins with empty modes and an equilibrated
    sensor. The derivative bound follows a positive-kernel Volterra majorant.
    """
    if not 0 < tau <= 1e-3:
        raise ValueError("Sensor calibration example requires 0 < tau <= 1e-3")
    b = kernel_boost(cal, 1.0)
    if cal.L * b >= 1:
        raise ValueError("Geometric derivative majorant is unavailable")
    variation = cal.M_pre * b / (GAMMA_FLOOR * (1 - cal.L * b))
    speed = variation * 2 ** (1 - cal.prior[0])
    return cal.c * (tau * speed + variation * np.exp(-0.5 / tau))


def ball_bound(cal, retained):
    b = kernel_boost(cal, cal.horizon)
    return (
        (cal.M + retained * cal.M_pre) * b * cal.horizon ** cal.prior[0] / GAMMA_FLOOR
    )


def block_allowance(lags, cal, tau, retained=0.0, mismatch=None):
    """Uniform upper bound at every time in [h,4h] and every prior order."""
    if not 0 <= retained <= 1:
        raise ValueError("Retention must be bounded in [0,1]")
    h = np.asarray(lags, dtype=float)
    if np.any(h <= 0) or np.any(4 * h > cal.horizon):
        raise ValueError("Blocks must belong to the declared monitoring horizon")
    if np.any(cal.rate_max * h < 1):
        raise ValueError("High-rate power envelope requires rate_max*h >= 1")
    if mismatch is None:
        mismatch = sensor_mismatch_bound(cal, tau)
    if ball_bound(cal, retained) >= cal.radius:
        return np.full_like(h, np.inf)
    k = constants(cal)
    b = kernel_boost(cal, cal.horizon)
    kernel_error = (
        k["midpoint"]
        + k["low_integral"] * (4 * cal.rate_min * h) ** (2 - cal.prior[1])
        + k["high"] * (cal.rate_max * h) ** (-cal.prior[0])
    )
    initialized = cal.c / cal.a0 * retained * cal.M_pre * b
    curvature = (
        cal.c
        * cal.L
        * (cal.M + retained * cal.M_pre)
        / cal.a0
        * b
        * b
        / GAMMA_FLOOR
        * (4 * h) ** cal.prior[0]
    )
    return (
        tau / h
        + cal.c * cal.M / cal.a0 * kernel_error
        + initialized
        + curvature
        + mismatch / (cal.a0 * h ** cal.prior[1])
    )


def certify_blocks(lags, cal, tau, retained=0.0, budget=0.03):
    allowance = block_allowance(lags, cal, tau, retained)
    return allowance, np.isfinite(allowance) & (allowance <= budget)


def select_certified(
    mean_observations,
    indices,
    allowances,
    eligible,
    delta,
    prior=(0.35, 0.95),
    max_width=0.20,
):
    """Select using only observations and a previously computed certificate."""
    blocks = mean_observations[:, indices, :]
    displacements = blocks[:, :, 1:] - blocks[:, :, :1]
    safe_allowance = np.where(eligible, allowances, 0.99)
    lo, hi = power_interval(displacements, delta, safe_allowance, prior)
    slope = quotient(displacements[:, :, 0], displacements[:, :, 1])
    resolved = np.linalg.norm(displacements[:, :, 0], axis=-1) > 10 * delta
    accept = (
        eligible[None, :]
        & resolved
        & np.isfinite(slope)
        & (slope >= prior[0])
        & (slope <= prior[1])
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (lo <= hi)
        & ((hi - lo) <= max_width)
    )
    chosen = np.where(accept.any(axis=1), accept.argmax(axis=1), -1)
    return chosen, accept
