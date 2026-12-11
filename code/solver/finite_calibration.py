"""Finite-sample calibration limits and a response allowance for bounded timing error.

The sensor upper limit inverts simultaneous one-sided Gaussian response bands.
It does not use nonlinear-regression standard errors. Calibration errors are
allocated separately; the acquisition guarantee is conditional on all limits
covering their unknown values. A union bound then adds their assigned risks.
"""

from dataclasses import replace
import math
import numpy as np
from scipy.special import gamma
from scipy.stats import chi2, norm
from .guaranteed_return import allowance


def noise_scale_upper(blank_readings, risk):
    """Known-zero-mean, independent Gaussian blanks with common variance."""
    x = np.asarray(blank_readings, float).ravel()
    if not x.size or not 0 < risk < 1 or not np.all(np.isfinite(x)):
        raise ValueError(
            "Finite Gaussian blank samples and a risk in (0,1) are required"
        )
    return float(np.sqrt(np.sum(x * x) / chi2.ppf(risk, x.size)))


def sensor_time_upper(
    times,
    averaged_readings,
    sigma_upper,
    repeats,
    amplitude_upper,
    risk,
    paired_baseline=True,
):
    """Upper tau for A*(1-exp(-t/tau)), 0<A<=amplitude_upper.

    Each averaged ordinate has independent-conversion Gaussian error with
    variance 2*sigma**2/repeats when paired_baseline=True: each ordinate
    subtracts an independently converted initial equilibrium level. Otherwise
    the initial level must be known without error. Ordinates need not be independent for
    the union bound. The step starts from a separately established equilibrium.
    Any unknown offset/initialization must be bounded before using this model.
    Infinite output means that the observations do not give a usable upper
    limit; an inconsistent lower band also declines the design.
    """
    t = np.asarray(times, float)
    y = np.asarray(averaged_readings, float)
    if t.shape != y.shape or t.ndim != 1 or not len(t) or np.any(t <= 0):
        raise ValueError("Positive step times and matching ordinates are required")
    if sigma_upper < 0 or not repeats >= 1 or amplitude_upper <= 0 or not 0 < risk < 1:
        raise ValueError("Invalid sensor calibration specification")
    roundoff = 64 * np.finfo(float).eps * np.maximum(amplitude_upper, np.abs(y))
    noise_factor = math.sqrt(2.0) if paired_baseline else 1.0
    lower = (
        y
        - norm.isf(risk / len(t)) * noise_factor * sigma_upper / math.sqrt(repeats)
        - roundoff
    )
    if np.any(lower >= amplitude_upper):
        return math.inf
    # Saturated ordinates have ill-conditioned inverse logarithms; discard them.
    usable = (lower > 0) & (lower < amplitude_upper * (1 - 1e-6)) & np.isfinite(lower)
    if not np.any(usable):
        return math.inf
    upper = -t[usable] / np.log1p(-lower[usable] / amplitude_upper)
    return float(np.min(upper))


def uniform_mismatch_upper(
    averaged_differences, sigma_upper, reads_per_level, risk, held_level_error=0.0
):
    """Support limit for independent mismatch draws uniform on [-m,m].

    Each difference compares two stable analog levels, each converted afresh
    reads_per_level times. Re-reading a stored digital word is not this model.
    held_level_error bounds any additional common error in their difference.
    Half the risk covers readout noise and half the uniform-support sampling.
    """
    d = np.asarray(averaged_differences, float).ravel()
    if (
        not len(d)
        or reads_per_level < 1
        or sigma_upper < 0
        or held_level_error < 0
        or not 0 < risk < 1
    ):
        raise ValueError("Invalid mismatch calibration specification")
    one_risk = risk / 2
    noise = (
        norm.isf(one_risk / (2 * len(d))) * sigma_upper * math.sqrt(2 / reads_per_level)
    )
    return float(
        (np.max(np.abs(d)) + noise + held_level_error) / (one_risk ** (1 / len(d)))
    )


def uniform_timing_upper(quantized_offsets, resolution, risk):
    """Unknown support of iid uniform timing offsets, with rounding to nearest."""
    d = np.asarray(quantized_offsets, float).ravel()
    if not len(d) or resolution < 0 or not 0 < risk < 1:
        raise ValueError("Invalid timing calibration specification")
    return float((np.max(np.abs(d)) + resolution / 2) / (risk ** (1 / len(d))))


def jittered_allowance(lags, bounds, jitter):
    """Uniform allowance for sample times h+e1 and 4h+e4, |ei|<=jitter.

    The reset-origin sample is taken at exactly zero. All error terms are
    bounded on the enlarged window [h-jitter,4h+jitter], then rescaled to the
    nominal powers h**alpha and (4h)**alpha. No stochastic timing assumption
    or independence across repetitions is needed by this response bound.
    """
    h = np.asarray(lags, float)
    if not math.isfinite(jitter) or jitter < 0:
        raise ValueError("Finite nonnegative timing limit required")
    _, details = allowance(h, bounds)
    if details.get("reason") != "valid":
        return np.full_like(h, np.inf), details
    amin, amax = bounds.prior
    lower, upper = h - jitter, 4 * h + jitter
    valid = (
        (jitter <= h / 2) & (upper <= bounds.horizon) & (bounds.rate_max * lower >= 1)
    )
    b = bounds
    step = math.log(b.rate_max / b.rate_min) / b.modes
    mid = (1 - amin) * step**2 / 4
    boost = details["boost"]
    with np.errstate(invalid="ignore", divide="ignore"):
        kernel = (
            mid
            + (b.rate_min * upper) ** (2 - amax) / (4 * math.pi * (1 - amax))
            + (b.rate_max * lower) ** (-amin) / (math.pi * amin)
        )
        window = (
            b.sensor_time / lower
            + b.c * b.M / b.a0 * kernel
            + b.c * b.retained * b.M_pre * boost / b.a0
            + b.c
            * b.L
            * (b.M + b.retained * b.M_pre)
            * boost**2
            * gamma(1 + amin)
            * upper**amin
            / (b.a0 * gamma(1 + 2 * amin))
            + b.c * b.L * b.restoration * boost / b.a0
            + gamma(1 + amax) * b.sensor_mismatch / (b.a0 * lower**amax)
        )
        ratio = jitter / h
        factor = (1 + ratio) ** amax
        distortion = np.maximum(factor - 1, 1 - (1 - ratio) ** amax)
        eps = window * factor + distortion
    eps = np.where(valid, eps, np.inf)
    details.update(
        window_allowances=window.tolist(),
        power_factors=factor.tolist(),
        power_distortions=distortion.tolist(),
        timing_model="bounded shifts; exact enlarged-window rescaling",
    )
    return eps, details
