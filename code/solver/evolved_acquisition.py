"""Class-conditional acquisition after evolved memory, from calibration snapshots.

No actual order, actual field coefficients, or post-reset outputs are accepted.
Only coefficient intervals, quantized state/sensor readings and device bounds
enter the design. The output is one fixed lag and count for a repetition pool.
"""

import math
import numpy as np
from scipy.special import gamma
from .guaranteed_return import Bounds, design, sufficient_repetitions

CENTER = np.array([0.4, 0.2])


def product_interval(a, b):
    v = [x * y for x in a for y in b]
    return min(v), max(v)


def field_box(rr, center, radius):
    """Outward algebraic component bounds on the containing coordinate box."""
    x, y = np.asarray(center, float)
    r = float(radius)
    if r < 0 or not np.all(np.isfinite([x, y, r])):
        raise ValueError("Invalid state box")
    for key in ("U", "k", "nu", "b", "g", "lam"):
        if (
            len(rr[key]) != 2
            or not 0 <= rr[key][0] <= rr[key][1]
            or not np.all(np.isfinite(rr[key]))
        ):
            raise ValueError("Nonnegative ordered coefficient bounds required")
    k = product_interval(rr["k"], [x - r, x + r])
    nu = product_interval(rr["nu"], [(x - r) ** 3, (x + r) ** 3])
    b = product_interval(rr["b"], [y - r, y + r])
    f1 = (rr["U"][0] - k[1] - nu[1] + b[0], rr["U"][1] - k[0] - nu[0] + b[1])
    g = product_interval(rr["g"], [x - r - 0.4, x + r - 0.4])
    lam = product_interval(rr["lam"], [y - r - 0.2, y + r - 0.2])
    f2 = (g[0] - lam[1], g[1] - lam[0])
    M = math.hypot(max(map(abs, f1)), max(map(abs, f2)))
    L = math.sqrt(
        (rr["k"][1] + 3 * rr["nu"][1] * max(abs(x - r), abs(x + r)) ** 2) ** 2
        + rr["b"][1] ** 2
        + rr["g"][1] ** 2
        + rr["lam"][1] ** 2
    )
    return {"f1": list(f1), "f2": list(f2), "M": M, "L": L}


def boost(prior, horizon, modes=256, rate_min=1e-4, rate_max=1e8):
    lo, hi = prior
    if (
        not 0 < lo <= hi < 1
        or not 0 < horizon <= math.exp(-np.euler_gamma)
        or not rate_min * horizon <= 1
    ):
        raise ValueError("Uniform prehistory envelope domain failed")
    step = math.log(rate_max / rate_min) / modes
    return (
        1
        + (1 - lo) * step**2 / 4
        + (rate_min * horizon) ** (2 - hi) / (2 * math.pi * lo * (1 - hi))
    )


def prehistory_enclosure(rr, prior, T=0.2, initial_radius=0.0002, radius=0.6, **family):
    cb = field_box(rr, CENTER, radius)
    b = boost(prior, T, **family)
    displacement = initial_radius + cb["M"] * b * T ** prior[0] / gamma(1 + prior[0])
    if displacement >= radius:
        raise ValueError("Prehistory first-exit enclosure failed")
    return dict(
        center=CENTER.tolist(),
        radius=radius,
        initial_radius=initial_radius,
        T=T,
        M_pre=cb["M"],
        L_pre=cb["L"],
        boost=b,
        first_exit_bound=displacement,
        first_exit_margin=radius - displacement,
        register_bound="norm(z_k(T)) <= M_pre*(1-exp(-r_k*T))/r_k <= M_pre/r_k",
    )


def quantize(a, step):
    if not math.isfinite(step) or step <= 0 or not np.all(np.isfinite(a)):
        raise ValueError("Invalid calibration reading")
    return np.round(np.asarray(a, float) / step) * step


def calibrate(
    snapshot,
    rr,
    prior,
    retention,
    prepared=False,
    *,
    tau=1e-6,
    horizon=0.0128,
    radius=0.12,
    prepared_step=1e-7,
    T=0.2,
    initial_radius=0.0002,
    modes=256,
    rate_min=1e-4,
    rate_max=1e8,
):
    """snapshot contains quantized x and q at T and their quantization steps.

    q is the scalar first-coordinate sensor. In the prepared branch it is
    reinitialized by rounding the current output to prepared_step; the dynamic
    time constant is unchanged. Full-state telemetry is an extra calibration
    resource, not information inferred from the three noisy observations.
    """
    xs = np.asarray(snapshot["state"], float)
    qs = np.asarray(snapshot["sensor"], float)
    sx = float(snapshot["state_step"])
    sq = float(snapshot["sensor_step"])
    if not math.isfinite(sx) or not math.isfinite(sq) or min(sx, sq) <= 0:
        raise ValueError("Invalid quantization steps")
    dx = sx / 2 + 1e-15
    dq = sq / 2 + 1e-15
    if xs.ndim != 2 or xs.shape[1] != 2 or qs.shape != (len(xs),) or not len(xs):
        raise ValueError("Snapshot shape")
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(qs)) or min(dx, dq) <= 0:
        raise ValueError("Invalid snapshot")
    reference = xs[0].copy()
    ex = float(np.max(np.linalg.norm(xs - reference, axis=1)) + math.sqrt(2) * dx)
    if prepared:
        if not prepared_step > 0:
            raise ValueError("Invalid prepared-output resolution")
        mismatch = prepared_step / 2 + 1e-15
    else:
        mismatch = float(np.max(np.abs(qs - xs[:, 0])) + dq + dx)
    family = dict(modes=modes, rate_min=rate_min, rate_max=rate_max)
    pre = prehistory_enclosure(rr, prior, T, initial_radius, **family)
    cb = field_box(rr, reference, radius)
    a0 = max(0.0, field_box(rr, reference, 0)["f1"][0])
    b = Bounds(
        tuple(prior),
        cb["M"],
        cb["L"],
        a0,
        1.0,
        radius=radius,
        horizon=horizon,
        restoration=ex,
        M_pre=pre["M_pre"],
        retained=retention,
        sensor_time=tau,
        sensor_mismatch=mismatch,
        **family,
    )
    return b, dict(
        reference=reference.tolist(),
        state_enclosure=ex,
        sensor_mismatch_bound=mismatch,
        prehistory=pre,
        local_field_box=cb,
        snapshot=snapshot,
        prepared=prepared,
    )


def acquisition(
    snapshot,
    rr,
    prior,
    lags,
    retention,
    prepared=False,
    sigma=1e-4,
    width=0.1,
    eta=0.05,
    **kwargs,
):
    b, cal = calibrate(snapshot, rr, prior, retention, prepared, **kwargs)
    lags = np.asarray(lags, float)
    if np.any(np.diff(lags) <= 0):
        raise ValueError("Lag grid must be strictly increasing")
    plan = design(lags, b, width, eta, channels=1)
    return {
        "calibration": cal,
        "plan": plan,
        "R_sufficient": sufficient_repetitions(sigma, plan),
        "sigma": sigma,
    }
