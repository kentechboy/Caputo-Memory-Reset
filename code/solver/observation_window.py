"""Output-only lag screening and conditional finite-noise intervals."""

from __future__ import annotations
import numpy as np
from scipy.stats import chi2


def radius(sigma, repetitions, channels, observations, eta=0.05):
    """Simultaneous radius for two independent groups of sample means."""
    return (
        sigma
        / np.sqrt(repetitions)
        * np.sqrt(chi2.ppf(1 - eta / (2 * observations), channels))
    )


def quotient(d1, d2):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.sum(d1 * d2, axis=-1) / np.sum(d1 * d1, axis=-1)
        return np.where(q > 0, np.log2(q), np.nan)


def power_interval(displacements, delta, epsilon=0.03, prior=(0.35, 0.95)):
    """Conditional order interval from times h, 2h, 3h, 4h.

    The calibration assumption is ||d_j-a*t_j**alpha|| <=
    epsilon*||a||*t_j**alpha for one nonzero vector a. The function
    does not certify that assumption from observed slope agreement.
    Observation errors have norm <= delta, hence displacement errors <=2delta.
    """
    norms = np.linalg.norm(displacements, axis=-1)
    shape = norms.shape[:-1]
    lower = np.full(shape, prior[0])
    upper = np.full(shape, prior[1])
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 3)):
        ratio = (j + 1) / (i + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.log(
                (norms[..., j] - 2 * delta) / (norms[..., i] + 2 * delta)
            ) / np.log(ratio)
            hi = np.log(
                (norms[..., j] + 2 * delta) / (norms[..., i] - 2 * delta)
            ) / np.log(ratio)
        bias = np.log((1 + epsilon) / (1 - epsilon)) / np.log(ratio)
        lower = np.maximum(lower, lo - bias)
        upper = np.minimum(upper, hi + bias)
    return lower, upper


def select_lags(
    mean_observations,
    indices,
    lags,
    delta,
    calibration,
    spread=0.04,
    max_width=0.20,
    epsilon=0.03,
):
    """First admissible four-lag block, with no true order or field access.

    mean_observations: (trials, unique_times, channels).
    indices: (lags, 5), for 0,h,2h,3h,4h.
    calibration includes sensor/rate bounds, trigger uncertainty,
    a lower bound on clearing, and an independent monitoring horizon.
    """
    triplets = mean_observations[:, indices, :]
    d = triplets[:, :, 1:] - triplets[:, :, :1]
    slopes = np.stack(
        [
            quotient(d[:, :, 0], d[:, :, 1]),
            quotient(d[:, :, 1], d[:, :, 3]),
            quotient(d[:, :, 0], d[:, :, 3]) / 2,
        ],
        axis=-1,
    )
    lo, hi = power_interval(d, delta, epsilon)
    finite = np.all(np.isfinite(slopes), axis=-1) & np.isfinite(lo) & np.isfinite(hi)
    admissible = lags >= 20 * max(calibration["tau"], calibration["trigger_bound"])
    admissible &= lags * calibration["rate_max"] >= 100
    admissible &= 4 * lags * calibration["rate_min"] <= 1e-5
    admissible &= 4 * lags <= calibration["horizon"]
    admissible &= calibration["cleared_lower"] >= 0.90
    resolved = np.linalg.norm(d[:, :, 0], axis=-1) > 10 * delta
    coherent = np.ptp(slopes, axis=-1) <= spread
    domain = np.all((slopes >= 0.35) & (slopes <= 0.95), axis=-1)
    accept = (
        admissible[None, :]
        & finite
        & resolved
        & coherent
        & domain
        & (lo <= hi)
        & ((hi - lo) <= max_width)
    )
    chosen = np.where(accept.any(axis=1), np.argmax(accept, axis=1), -1)
    # The resolution-only control receives exactly the same acquisition data.
    blind = resolved & np.isfinite(slopes[:, :, 0])
    first = np.where(blind.any(axis=1), np.argmax(blind, axis=1), -1)
    return chosen, first, accept


def estimates(observations):
    """Matched-data methods: input shape (trials, repetitions, 5, channels)."""
    d = observations[:, :, 1:] - observations[:, :, :1]
    avg = d.mean(axis=1)
    projection = quotient(avg[:, 0], avg[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        norms = np.linalg.norm(avg, axis=-1)
        norm = np.log2(norms[:, 1] / norms[:, 0])
        logt = np.log(np.arange(1, 5, dtype=float))
        center = logt - logt.mean()
        regression = np.sum(np.log(norms) * center[None, :], axis=-1) / np.sum(
            center * center
        )
        r = d.shape[1]
        numerator = np.sum(d[:, :, 0], axis=1) * np.sum(d[:, :, 1], axis=1)
        numerator = numerator.sum(axis=-1) - np.sum(
            d[:, :, 0] * d[:, :, 1], axis=(1, 2)
        )
        denominator = (np.sum(d[:, :, 0], axis=1) ** 2).sum(axis=-1) - np.sum(
            d[:, :, 0] ** 2, axis=(1, 2)
        )
        q = numerator / denominator
        cross = np.where((denominator > 0) & (q > 0), np.log2(q), np.nan)
    return dict(projection=projection, norm=norm, regression=regression, cross=cross)


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return np.nan, np.nan
    p = successes / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return max(0.0, min(p, center - half)), min(1.0, max(p, center + half))
