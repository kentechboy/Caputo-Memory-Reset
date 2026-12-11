"""Fixed-lag interval-midpoint protocol with a sufficient finite acquisition budget.

All certification inputs are declared class/initialization bounds. This module
never receives the actual field coefficients, true order, or clean trajectories.
Normalized times satisfy H <= exp(-EulerGamma). No slope or raw-point veto.
"""

from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.special import gamma
from scipy.stats import chi2


@dataclass(frozen=True)
class Bounds:
    prior: tuple
    M: float
    L: float
    a0: float
    c: float
    radius: float = 0.12
    horizon: float = 0.0128
    restoration: float = 0.0002
    M_pre: float = 1.0
    retained: float = 0.002
    sensor_time: float = 1e-6
    sensor_mismatch: float = 1e-7
    rate_min: float = 1e-4
    rate_max: float = 1e8
    modes: int = 256


def allowance(lags, b):
    h = np.asarray(lags, dtype=float)
    amin, amax = b.prior
    values = [
        b.M,
        b.L,
        b.a0,
        b.c,
        b.restoration,
        b.M_pre,
        b.retained,
        b.sensor_time,
        b.sensor_mismatch,
    ]
    if any(not math.isfinite(v) or v < 0 for v in values) or not 0 <= b.retained <= 1:
        raise ValueError(
            "Calibration bounds must be finite and nonnegative; retention lies in [0,1]"
        )
    if not (
        all(math.isfinite(v) for v in (b.radius, b.horizon, b.rate_min, b.rate_max))
        and 0 < b.radius
        and 0 < b.horizon
        and 0 < b.rate_min < b.rate_max
        and isinstance(b.modes, int)
        and b.modes >= 2
    ):
        raise ValueError("Invalid domain or memory-family parameters")
    if h.ndim != 1 or not h.size or not np.all(np.isfinite(h)):
        raise ValueError("A finite nonempty lag grid is required")
    if not 0 < amin <= amax < 1 or b.horizon > math.exp(-np.euler_gamma):
        raise ValueError(
            "Tight Gamma endpoint envelope requires the declared normalized-time domain"
        )
    if (
        np.any(h <= 0)
        or np.any(4 * h > b.horizon)
        or b.rate_min * b.horizon > 1
        or np.any(b.rate_max * h < 1)
    ):
        raise ValueError("Lag or kernel domain violation")
    step = math.log(b.rate_max / b.rate_min) / b.modes
    midpoint = (1 - amin) * step * step / 4
    boost = (
        1
        + midpoint
        + (b.rate_min * b.horizon) ** (2 - amax) / (2 * math.pi * amin * (1 - amax))
    )
    ball = b.restoration + (
        b.M + b.retained * b.M_pre
    ) * boost * b.horizon**amin / gamma(1 + amin)
    if b.a0 <= 0:
        return np.full_like(h, np.inf), {
            "ball": float(ball),
            "boost": boost,
            "reason": "zero supplied leading-drive lower bound",
        }
    kernel = (
        midpoint
        + (4 * b.rate_min * h) ** (2 - amax) / (4 * math.pi * (1 - amax))
        + (b.rate_max * h) ** (-amin) / (math.pi * amin)
    )
    terms = dict(
        sensor=b.sensor_time / h,
        kernel=b.c * b.M / b.a0 * kernel,
        retention=np.full_like(h, b.c * b.retained * b.M_pre * boost / b.a0),
        curvature=b.c
        * b.L
        * (b.M + b.retained * b.M_pre)
        * boost**2
        * gamma(1 + amin)
        * (4 * h) ** amin
        / (b.a0 * gamma(1 + 2 * amin)),
        restoration=np.full_like(h, b.c * b.L * b.restoration * boost / b.a0),
        mismatch=gamma(1 + amax) * b.sensor_mismatch / (b.a0 * h**amax),
    )
    eps = sum(terms.values())
    reason = "valid" if ball < b.radius else "trajectory ball safeguard failed"
    if ball >= b.radius:
        eps = np.full_like(h, np.inf)
    return eps, dict(
        ball=float(ball),
        boost=boost,
        reason=reason,
        terms={k: v.tolist() for k, v in terms.items()},
    )


def design(lags, b, width=0.1, eta=0.05, channels=1):
    if not (
        0 < eta < 1
        and isinstance(channels, int)
        and channels >= 1
        and 0 < width < b.prior[1] - b.prior[0]
    ):
        raise ValueError("Invalid risk, channel count, or target narrower than prior")
    h = np.asarray(lags, float)
    eps, detail = allowance(h, b)
    valid = np.isfinite(eps) & (eps < 1)
    dstar = np.zeros_like(h)
    B1 = np.zeros_like(h)
    B4 = np.zeros_like(h)
    for j in np.flatnonzero(valid):
        K = (1 + eps[j]) / (1 - eps[j])
        q = K * K * 4 ** (-width)
        if q >= 1:
            continue
        B1[j] = (1 - eps[j]) * b.a0 * h[j] ** b.prior[1] / gamma(1 + b.prior[1])
        B4[j] = B1[j] * 4 ** b.prior[1]
        disc = math.sqrt((B4[j] - B1[j]) ** 2 + 4 * q * B1[j] * B4[j])
        dstar[j] = (1 - q) * B1[j] * B4[j] / (2 * (B1[j] + B4[j] + disc))
    index = int(np.argmax(dstar)) if np.any(dstar > 0) else -1
    if index < 0 and detail["reason"] == "valid":
        detail["reason"] = "no lag passes the target noiseless-width requirement"
    return dict(
        bounds=asdict(b),
        target_width=width,
        eta=eta,
        channels=channels,
        lags=h.tolist(),
        allowances=eps.tolist(),
        delta_limits=dstar.tolist(),
        B1=B1.tolist(),
        B4=B4.tolist(),
        chosen=index,
        lag=float(h[index]) if index >= 0 else None,
        epsilon=float(eps[index]) if index >= 0 else None,
        delta_limit=float(dstar[index]) if index >= 0 else None,
        chi2_quantile=float(chi2.ppf(1 - eta / 3, channels)),
        **detail,
    )


def sufficient_repetitions(sigma, plan):
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Noise scale must be finite and nonnegative")
    if plan["chosen"] < 0:
        return None
    R = max(
        1,
        int(
            math.ceil(sigma * sigma * plan["chi2_quantile"] / plan["delta_limit"] ** 2)
        ),
    )
    while sigma * math.sqrt(plan["chi2_quantile"] / R) > plan["delta_limit"]:
        R += 1
    return R


def infer(means, delta, epsilon, prior, width):
    """means (...,3,p) at 0,h,4h; interval/prior/width tests only."""
    means = np.asarray(means, dtype=float)
    if means.ndim < 2 or means.shape[-2] != 3 or means.shape[-1] < 1:
        raise ValueError(
            "Exactly three time samples and at least one channel are required"
        )
    if not (np.ndim(delta) == 0 and math.isfinite(delta) and delta >= 0):
        raise ValueError("Observation radius must be a finite nonnegative scalar")
    if not (np.ndim(epsilon) == 0 and math.isfinite(epsilon) and 0 <= epsilon < 1):
        raise ValueError("Response allowance must lie in [0,1)")
    if len(prior) != 2 or not (
        0 < prior[0] <= prior[1] <= 1
        and math.isfinite(prior[0])
        and math.isfinite(prior[1])
    ):
        raise ValueError("Invalid prior")
    if not (math.isfinite(width) and 0 < width < prior[1] - prior[0]):
        raise ValueError("Target width must be positive and narrower than the prior")
    d = means[..., 1:, :] - means[..., :1, :]
    p1 = np.linalg.norm(d[..., 0, :], axis=-1)
    p4 = np.linalg.norm(d[..., 1, :], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bias = np.log((1 + epsilon) / (1 - epsilon))
        lo = (np.log((p4 - 2 * delta) / (p1 + 2 * delta)) - bias) / np.log(4)
        hi = (np.log((p4 + 2 * delta) / (p1 - 2 * delta)) + bias) / np.log(4)
    lo = np.maximum(lo, prior[0])
    hi = np.minimum(hi, prior[1])
    accepted = (
        (p1 > 2 * delta)
        & (p4 > 2 * delta)
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (lo <= hi)
        & (hi - lo <= width)
    )
    return (lo + hi) / 2, lo, hi, accepted
