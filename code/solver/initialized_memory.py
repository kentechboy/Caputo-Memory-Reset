"""Initialized fractional integration and a first-order observation filter.

The scalar constant-drive solutions are analytic.  The nonlinear realization
uses independently integrated exponential memory states, rather than the
product-integration history update used by the other experiments.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import exprel, gamma, hyp1f1
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss


def rate_quadrature(alpha, modes=128, rate_min=1e-6, rate_max=1e6):
    if not (0 < alpha < 1 and 0 < rate_min < rate_max and modes >= 2):
        raise ValueError("Require a fractional order and positive finite rate band")
    edges = np.linspace(np.log(rate_min), np.log(rate_max), modes + 1)
    rates = np.exp((edges[:-1] + edges[1:]) / 2)
    weights = np.sin(np.pi * alpha) / np.pi * rates ** (1 - alpha) * np.diff(edges)
    return rates, weights


def power_filtered(t, alpha, tau):
    t = np.asarray(t, dtype=float)
    if tau == 0:
        return t**alpha
    if tau < 0:
        raise ValueError("Sensor time constant must be nonnegative")
    return t**alpha * (t / tau) / (alpha + 1) * hyp1f1(1, alpha + 2, -t / tau)


def constant_response(
    t,
    alpha,
    cleared=1.0,
    prehistory=1.0,
    tau=0.0,
    drive=1.0,
    mismatch=0.0,
    quadrature=160,
):
    """Exact initialized Caputo constant-drive displacement, optionally filtered.

    `cleared` is the fraction of history removed, with 0 meaning continuation.
    `mismatch` is sensor value minus state value at the intervention; this
    function returns displacement from the actual initial sensor value.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if np.any(t < 0) or not 0 <= cleared <= 1 or prehistory <= 0:
        raise ValueError("Invalid time, clearing fraction or prehistory")
    fresh = power_filtered(t, alpha, tau)
    if tau == 0:
        inherited = prehistory**alpha * np.expm1(alpha * np.log1p(t / prehistory))
        mismatch_term = 0.0
    else:
        nodes, weights = leggauss(quadrature)
        upper = np.minimum(t / tau, 48.0)
        u = upper[:, None] * (nodes[None, :] + 1) / 2
        s = np.maximum(t[:, None] - tau * u, 0)
        inherited = np.sum(
            np.exp(-u)
            * prehistory**alpha
            * np.expm1(alpha * np.log1p(s / prehistory))
            * weights[None, :]
            * upper[:, None]
            / 2,
            axis=1,
        )
        mismatch_term = mismatch * np.expm1(-t / tau)
    return (
        drive / gamma(1 + alpha) * (cleared * fresh + (1 - cleared) * inherited)
        + mismatch_term
    )


def cascade_step(t, rates, tau):
    """Step response of two relaxation factors; stable at short times.

    This is 1 - (b exp(-r t) - r exp(-b t))/(b-r), b=1/tau.
    A series removes cancellation when both scaled rates are small.
    """
    t = np.atleast_1d(t)[:, None]
    r = np.asarray(rates)[None, :]
    b = 1.0 / tau
    lo, hi = np.minimum(r, b), np.maximum(r, b)
    response = -np.expm1(-lo * t) - lo * t * np.exp(-lo * t) * exprel(-(hi - lo) * t)
    small = hi * t < 0.1
    if np.any(small):
        rt, bt = np.broadcast_arrays(r * t, b * t)
        homogeneous = np.ones_like(rt)
        series = homogeneous / 2
        bpower = np.ones_like(rt)
        for n in range(1, 13):
            bpower *= bt
            homogeneous = rt * homogeneous + bpower
            series += (-1) ** n * homogeneous / math.factorial(n + 2)
        response = np.where(small, rt * bt * series, response)
    return response


def mode_response(
    t,
    alpha,
    cleared=1.0,
    prehistory=1.0,
    tau=0.0,
    modes=128,
    rate_min=1e-6,
    rate_max=1e6,
    drive=1.0,
    mismatch=0.0,
):
    rates, weights = rate_quadrature(alpha, modes, rate_min, rate_max)
    amplitude = drive * (cleared + (1 - cleared) * np.exp(-rates * prehistory))
    t = np.atleast_1d(np.asarray(t, dtype=float))
    response = (
        -np.expm1(-t[:, None] * rates[None, :])
        if tau == 0
        else cascade_step(t, rates, tau)
    )
    return response @ (weights * amplitude / rates) + (
        mismatch * np.expm1(-t / tau) if tau > 0 else 0
    )


def estimate(displacement_h, displacement_2h):
    d1, d2 = np.broadcast_arrays(displacement_h, displacement_2h)
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = d2 / d1
        return np.where((d1 != 0) & (quotient > 0), np.log2(quotient), np.nan)


def relative_envelope(
    t, alpha, cleared, tau, prehistory=1.0, rate_min=1e-6, rate_max=1e6
):
    """Upper bound before logarithmic-rate quadrature and observation errors.

    Bounds the filtered continuous finite-band constant-drive response against
    the leading cleared fractional response.  It is deliberately conservative.
    """
    t = np.asarray(t)
    c = gamma(1 + alpha) * np.sin(np.pi * alpha) / np.pi
    kernel = (
        c
        / cleared
        * (
            (rate_min * t) ** (1 - alpha) / (1 - alpha)
            + (rate_max * t) ** (-alpha) / alpha
        )
    )
    inherited = (1 - cleared) / cleared * alpha * (t / prehistory) ** (1 - alpha)
    return tau / t + inherited + kernel


def nonlinear_realization(
    alpha,
    cleared,
    tau,
    lags,
    modes=128,
    rate_min=1e-6,
    rate_max=1e6,
    prehistory=1.0,
    rtol=2e-9,
    atol=2e-11,
    equilibrated_sensor=True,
):
    """Nonlinear scalar feedback with genuine nonzero prehistory in ODE modes."""
    rates, weights = rate_quadrature(alpha, modes, rate_min, rate_max)

    def field(x):
        return 1 - 0.8 * x - 0.2 * x**3

    def derivative(x):
        return -0.8 - 0.6 * x * x

    carry_sensor = tau > 0 and not equilibrated_sensor

    def before_rhs(t, z):
        x = weights @ z[:modes]
        dz = -rates * z[:modes] + field(x)
        return np.r_[dz, (x - z[-1]) / tau] if carry_sensor else dz

    def before_jac(t, z):
        block = (
            -np.diag(rates)
            + derivative(weights @ z[:modes]) * np.ones((modes, 1)) * weights
        )
        if not carry_sensor:
            return block
        jac = np.zeros((modes + 1, modes + 1))
        jac[:modes, :modes] = block
        jac[-1, :modes] = weights / tau
        jac[-1, -1] = -1 / tau
        return jac

    before = solve_ivp(
        before_rhs,
        (0, prehistory),
        np.zeros(modes + int(carry_sensor)),
        method="BDF",
        jac=before_jac,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not before.success:
        raise RuntimeError(before.message)
    previous = before.y[:modes, -1]
    xstar = float(weights @ previous)
    qstar = float(before.y[-1, -1]) if carry_sensor else xstar
    initial_modes = (1 - cleared) * previous
    # Integrate changes from the retained state.  The sensor error tolerance
    # then scales with its displacement, not with a large baseline offset.
    initial = np.zeros(modes + 1 if tau > 0 else modes)

    def after_rhs(t, z):
        displacement = weights @ z[:modes]
        x = xstar + displacement
        dz = -rates * (z[:modes] + initial_modes) + field(x)
        return (
            np.r_[dz, (xstar - qstar + displacement - z[-1]) / tau] if tau > 0 else dz
        )

    def after_jac(t, z):
        x = xstar + weights @ z[:modes]
        block = -np.diag(rates) + derivative(x) * np.ones((modes, 1)) * weights
        if tau == 0:
            return block
        jac = np.zeros((modes + 1, modes + 1))
        jac[:modes, :modes] = block
        jac[-1, :modes] = weights / tau
        jac[-1, -1] = -1 / tau
        return jac

    after = solve_ivp(
        after_rhs,
        (0, 2 * max(lags)),
        initial,
        method="BDF",
        jac=after_jac,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )
    if not after.success:
        raise RuntimeError(after.message)
    times = np.unique(np.r_[0, lags, 2 * np.asarray(lags)])
    states = after.sol(times)
    displacement = weights @ states[:modes]
    x = xstar + displacement
    dy = states[-1] if tau > 0 else displacement
    y = qstar + dy
    ih = np.searchsorted(times, lags)
    i2h = np.searchsorted(times, 2 * np.asarray(lags))
    return dict(
        times=times,
        state=x,
        output=y,
        estimate=estimate(dy[ih], dy[i2h]),
        reset_state=xstar,
        state_jump=float(x[0] - xstar),
        output_jump=float(y[0] - qstar),
        sensor_initial_value=qstar,
        sensor_mismatch=qstar - xstar,
        prehistory_nfev=before.nfev,
        postreset_nfev=after.nfev,
        field_at_reset=float(field(xstar)),
    )
