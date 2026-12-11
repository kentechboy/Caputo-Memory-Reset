"""Prospective clearing/input comparison under common class information.

The retained-input refinement uses a natural evolved endpoint: the state and
its registers are not independently reset at intervention. No actual order,
field coefficients, stored registers, or post-intervention outputs are inputs.
"""

from dataclasses import replace
from functools import lru_cache
import math
import json
import numpy as np
import mpmath as mp
from scipy.special import gamma
from scipy.stats import chi2
from .evolved_acquisition import field_box, prehistory_enclosure, calibrate
from .guaranteed_return import Bounds, allowance

mp.iv.dps = 50
V, GAIN = 1.01, 0.99
EX, MISMATCH = 2e-4, 2e-6 + 3e-15
RATES, MODES = (1e-4, 1e8), 256


def up(value):
    return math.nextafter(float(value.b if hasattr(value, "b") else value), math.inf)


def down(value):
    return math.nextafter(float(value.a if hasattr(value, "a") else value), -math.inf)


def interval_class(rr, center, radius):
    """Outward interval evaluation of the existing polynomial class bounds."""
    iv = mp.iv
    x, y = (iv.mpf(float(v)) for v in center)
    r = iv.mpf(radius)
    X, Y = x + iv.mpf([-1, 1]) * r, y + iv.mpf([-1, 1]) * r
    p = {k: iv.mpf(v) for k, v in rr.items()}
    f1 = p["U"] - p["k"] * X - p["nu"] * X**3 + p["b"] * Y
    f2 = p["g"] * (X - iv.mpf(0.4)) - p["lam"] * (Y - iv.mpf(0.2))
    Xabs = iv.mpf(up(abs(X)))
    m1, m2 = iv.mpf(up(abs(f1))), iv.mpf(up(abs(f2)))
    M = up(iv.sqrt(m1 * m1 + m2 * m2))
    L = up(
        iv.sqrt(
            (iv.mpf(rr["k"][1]) + 3 * rr["nu"][1] * Xabs**2) ** 2
            + iv.mpf(rr["b"][1]) ** 2
            + iv.mpf(rr["g"][1]) ** 2
            + iv.mpf(rr["lam"][1]) ** 2
        )
    )
    return dict(M=M, L=L, f1=[down(f1), up(f1)], f2=[down(f2), up(f2)])


@lru_cache(maxsize=1024)
def kernel_metrics(prior, h, H):
    iv = mp.iv
    a, b = map(iv.mpf, prior)
    h1 = iv.mpf(h)
    H1 = iv.mpf(H)
    step = iv.log(iv.mpf(RATES[1]) / RATES[0]) / MODES
    midpoint = (1 - a) * step**2 / 4
    boost = 1 + midpoint + (RATES[0] * H1) ** (2 - b) / (2 * iv.pi * a * (1 - b))
    D = (
        midpoint
        + (4 * RATES[0] * h1) ** (2 - b) / (4 * iv.pi * (1 - b))
        + (RATES[1] * h1) ** (-a) / (iv.pi * a)
    )
    kbar = boost * H1**a / iv.gamma(1 + a)
    Jcurv = boost**2 * iv.gamma(1 + a) / iv.gamma(1 + 2 * a) * (4 * h1) ** a
    return dict(boost=up(boost), D=up(D), kbar=up(kbar), Jcurv=up(Jcurv))


def positive_ml_upper(a, z, relative_tolerance=1e-35):
    """E_{a,a}(z), z>=0, using interval terms and a Wendel tail.

    For term_n=z^n/Gamma(a(n+1)), x=a(n+1), the next ratio is at
    most z*(x+a)^(1-a)/x. This bound decreases with n. Once below
    one it bounds the complete remaining positive series geometrically.
    """
    if not 0 < a < 1 or z < 0:
        raise ValueError("Need 0<a<1 and z>=0")
    iv = mp.iv
    av = iv.mpf(a)
    zv = iv.mpf(z)
    total = iv.mpf(0)
    for n in range(10000):
        term = zv**n / iv.gamma(av * (n + 1))
        total += term
        x = av * (n + 1)
        ratio = zv * (x + av) ** (1 - av) / x
        if up(ratio) < 1:
            tail = term * ratio / (1 - ratio)
            if up(tail) <= relative_tolerance * max(down(total), 1e-300):
                return dict(
                    upper=up(total + tail),
                    terms=n + 1,
                    tail_upper=up(tail),
                    ratio_upper=up(ratio),
                )
    raise RuntimeError("Positive resolvent series did not converge")


@lru_cache(maxsize=256)
def continuation_enclosure(rr_json, prior, T, H):
    """Certified no-input continuation over [T,T+H], empty memory at 0."""
    rr = json.loads(rr_json)
    S = math.nextafter(T + H, math.inf)
    if not 0 < T < S <= math.exp(-np.euler_gamma):
        raise ValueError("Normalized derivative-enclosure time range")
    cb = interval_class(rr, [0.4, 0.2], 0.6)
    iv = mp.iv
    a, b = map(iv.mpf, prior)
    Sv = iv.mpf(S)
    step = iv.log(iv.mpf(RATES[1]) / RATES[0]) / MODES
    bS = (
        1
        + (1 - a) * step**2 / 4
        + (RATES[0] * Sv) ** (2 - b) / (2 * iv.pi * a * (1 - b))
    )
    exit_bound = iv.mpf(0.0002) + cb["M"] * bS * Sv**a / iv.gamma(1 + a)
    valid = up(exit_bound) < 0.6
    kappa = up(bS * iv.gamma(a) / iv.gamma(b))
    z = up(iv.mpf(cb["L"]) * kappa * Sv**a)
    ml = positive_ml_upper(prior[0], z)
    J = up(iv.mpf(cb["M"]) * kappa * iv.mpf(T) ** (a - 1) * ml["upper"])
    return dict(
        valid=valid,
        extended_first_exit=up(exit_bound),
        prehistory_radius=0.6,
        M_pre=cb["M"],
        L_pre=cb["L"],
        T=T,
        S=S,
        kappa=kappa,
        J=J,
        **ml,
    )


@lru_cache(maxsize=256)
def continuation_partition(rr_json, prior, T, H, bins=12):
    """Union of bin-wise bounds over the same unchanged order prior."""
    edges = np.linspace(prior[0], prior[1], bins + 1)
    values = [
        continuation_enclosure(rr_json, (float(a), float(b)), T, H)
        for a, b in zip(edges[:-1], edges[1:])
    ]
    normalized = [
        up(
            mp.iv.mpf(v["J"])
            * mp.iv.gamma(1 + mp.iv.mpf(float(b)))
            * mp.iv.mpf(H) ** (1 - mp.iv.mpf(float(b)))
        )
        for v, b in zip(values, edges[1:])
    ]
    return dict(
        valid=all(v["valid"] for v in values),
        J=max(v["J"] for v in values),
        normalized_continuation=max(normalized),
        extended_first_exit=max(v["extended_first_exit"] for v in values),
        terms=max(v["terms"] for v in values),
        tail_upper=max(v["tail_upper"] for v in values),
        bins=bins,
    )


def case_information(receipt):
    """Only saved calibration and coefficient intervals, not generating truth."""
    rr = receipt["coefficient_intervals"]
    prior = tuple(receipt["prior"])
    b, cal = calibrate(receipt["snapshot"], rr, prior, 0.0, False)
    # Common declared gate covers the already observed evolved preparations.
    gate_ok = b.restoration <= EX and b.sensor_mismatch <= MISMATCH
    reference = cal["reference"]
    zero = interval_class(rr, reference, 0.0)
    if zero["f1"][0] <= 0:
        raise ValueError("The positive signed drive condition fails")
    pre = interval_class(rr, [0.4, 0.2], 0.6)
    return dict(
        reference=reference,
        rr=rr,
        rr_json=json.dumps(rr, sort_keys=True),
        prior=prior,
        a00=zero["f1"][0],
        M_pre=pre["M"],
        L_pre=pre["L"],
        gate_ok=gate_ok,
        observed_restoration=b.restoration,
        observed_mismatch=b.sensor_mismatch,
    )


def count_from_allowance(eps, a0, h, prior, sigma=1e-4, width=0.1, eta=0.05):
    """The manuscript's fixed-width root, applied to either proved allowance."""
    eps = float(eps)
    a0 = float(a0)
    if not 0 <= eps < math.tanh(width * math.log(4) / 4) or a0 <= 0:
        return dict(certified=False, delta=0.0, R=None)
    K = (1 + eps) / (1 - eps)
    Q = K * K * 4 ** (-width)
    B1 = (1 - eps) * a0 * h ** prior[1] / gamma(1 + prior[1])
    B4 = B1 * 4 ** prior[1]
    delta = (
        (1 - Q)
        * B1
        * B4
        / (2 * (B1 + B4 + math.sqrt((B4 - B1) ** 2 + 4 * Q * B1 * B4)))
    )
    quantile = float(chi2.ppf(1 - eta / 3, 1))
    R = max(1, math.ceil(sigma * sigma * quantile / (delta * delta)))
    while sigma * math.sqrt(quantile / R) > delta:
        R += 1
    return dict(certified=True, delta=float(delta), R=int(R))


def generic_candidate(info, radius, h, u, retention):
    H = 4 * h
    cb = interval_class(info["rr"], info["reference"], radius)
    b = Bounds(
        info["prior"],
        cb["M"] + V * u,
        cb["L"],
        info["a00"] + GAIN * u,
        1.0,
        radius=radius,
        horizon=H,
        restoration=EX,
        M_pre=info["M_pre"],
        retained=retention,
        sensor_time=1e-6,
        sensor_mismatch=MISMATCH,
        rate_min=RATES[0],
        rate_max=RATES[1],
        modes=MODES,
    )
    _, detail = allowance([h], b)
    terms = {k: float(v[0]) for k, v in detail["terms"].items()}
    eps = sum(terms.values())
    metrics = kernel_metrics(info["prior"], h, H)
    udom = ((radius - EX) / metrics["kbar"] - cb["M"] - retention * info["M_pre"]) / V
    domain_ok = detail["ball"] < radius and info["gate_ok"]
    result = (
        count_from_allowance(eps, b.a0, h, info["prior"])
        if domain_ok
        else dict(certified=False, delta=0.0, R=None)
    )
    # Derivative sign of (A(M0+Vu)+B)/(a00+GAIN*u), valid over all amplitudes.
    A = metrics["D"] + cb["L"] * metrics["Jcurv"]
    B = (
        (retention * info["M_pre"] + cb["L"] * EX) * metrics["boost"]
        + cb["L"] * retention * info["M_pre"] * metrics["Jcurv"]
        + gamma(1 + info["prior"][1]) * MISMATCH / h ** info["prior"][1]
    )
    derivative_numerator = A * (V * info["a00"] - GAIN * cb["M"]) - GAIN * B
    return dict(
        method="generic",
        retained=retention,
        input=u,
        radius=radius,
        h=h,
        H=H,
        M=b.M,
        L=b.L,
        a0=b.a0,
        M_pre=b.M_pre,
        domain_value=detail["ball"],
        domain_ok=domain_ok,
        input_domain_upper=udom,
        epsilon=eps,
        epsilon_derivative_numerator=derivative_numerator,
        reason=(
            "eligible"
            if result["certified"]
            else (
                "preparation gate not met"
                if not info["gate_ok"]
                else (
                    "local first-exit condition not met"
                    if not domain_ok
                    else "precision allowance not met"
                )
            )
        ),
        **terms,
        continuation=0.0,
        **result,
    )


def retained_input_candidate(info, radius, h, u):
    if u <= 0:
        raise ValueError("The input-leading refinement requires u>0")
    H = 4 * h
    cb = interval_class(info["rr"], info["reference"], radius)
    km = kernel_metrics(info["prior"], h, H)
    ce = continuation_partition(info["rr_json"], info["prior"], 0.2, H)
    q = up(mp.iv.mpf(cb["L"]) * km["kbar"])
    remainder_denom = down(mp.iv.mpf(1) - q)
    if remainder_denom <= 0:
        raise ValueError("Perturbation comparison needs L*kbar<1")
    iv = mp.iv
    a, b = info["prior"]
    av, bv = iv.mpf(a), iv.mpf(b)
    hv = iv.mpf(h)
    J = ce["J"]
    domain = up(
        iv.mpf(EX) + J * (4 * hv) + iv.mpf(u) * V * km["kbar"] / remainder_denom
    )
    terms = dict(
        sensor=up(iv.mpf(1e-6) / hv),
        kernel=up(iv.mpf(V) / GAIN * km["D"]),
        retention=0.0,
        restoration=0.0,
        curvature=up(iv.mpf(cb["L"]) * V * km["Jcurv"] / (GAIN * remainder_denom)),
        continuation=up(iv.mpf(ce["normalized_continuation"]) / (GAIN * u)),
        mismatch=up(iv.gamma(1 + bv) * MISMATCH / (GAIN * u * hv**bv)),
    )
    eps = up(sum((iv.mpf(x) for x in terms.values()), iv.mpf(0)))
    domain_ok = ce["valid"] and domain < radius and info["gate_ok"]
    result = (
        count_from_allowance(eps, GAIN * u, h, info["prior"])
        if domain_ok
        else dict(certified=False, delta=0.0, R=None)
    )
    udom = (radius - EX - J * H) * remainder_denom / (V * km["kbar"])
    return dict(
        method="evolved_continuation",
        retained=1.0,
        input=u,
        radius=radius,
        h=h,
        H=H,
        M=cb["M"] + V * u,
        L=cb["L"],
        a0=GAIN * u,
        M_pre=info["M_pre"],
        domain_value=domain,
        domain_ok=domain_ok,
        input_domain_upper=udom,
        epsilon=eps,
        epsilon_derivative_numerator=-(terms["continuation"] + terms["mismatch"]) * u,
        J=J,
        extended_first_exit=ce["extended_first_exit"],
        series_terms=ce["terms"],
        prior_bins=ce["bins"],
        series_tail_upper=ce["tail_upper"],
        reason=(
            "eligible"
            if result["certified"]
            else (
                "preparation gate not met"
                if not info["gate_ok"]
                else (
                    "extended prehistory first-exit condition not met"
                    if not ce["valid"]
                    else (
                        "local first-exit condition not met"
                        if not domain_ok
                        else "precision allowance not met"
                    )
                )
            )
        ),
        **terms,
        **result,
    )
