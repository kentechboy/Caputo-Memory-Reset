"""Continuous error enclosures for a positive Oustaloup realization.

Directed interval arithmetic, interpolation remainders and an analytical
near-zero estimate cover the order and time ranges. Binary64 upper endpoints
are rounded upward. The feedthrough is replaced by a positive roll-off mode;
Appendix B of the manuscript gives the derivation."""

import math
import time
import numpy as np
import mpmath as mp


def upper(x):
    return float(np.nextafter(float(x.b), math.inf))


def lower(x):
    return float(np.nextafter(float(x.a), -math.inf))


def ivnum(x):
    return mp.iv.mpf(str(x))


def interval_join(lo, hi):
    return mp.iv.mpf([lo.a, hi.b])


def poles_residues(alpha, low_power, high_power, per_decade=2):
    """Interval extension of the exact real-arithmetic pole/residue formulas."""
    iv = mp.iv
    n0 = max(1, round((high_power - low_power) * per_decade))
    n = 2 * ((n0 - 1) // 2) + 1
    logwb = low_power * iv.log(10)
    logwh = high_power * iv.log(10)
    L = logwh - logwb
    kap = L / (2 * n)
    poles = []
    res = []
    g = []
    gp = []
    for i in range(n):
        p = iv.exp(logwb + L * (iv.mpf(i) + iv.mpf("0.5") - alpha / 2) / n)
        c = iv.exp(-alpha * logwh) * p
        gg = iv.mpf(0)
        gpp = iv.mpf(0)
        for j in range(n):
            u = iv.exp(L * (j - i + alpha) / n)
            den = iv.exp(L * (j - i) / n) - 1 if j != i else iv.mpf(1)
            c *= (u - 1) / den
            gg += u / (u - 1)
            gpp += u / (u - 1) ** 2
        if lower(c) <= 0:
            raise ArithmeticError("Residue interval is not positive; subdivide alpha.")
        poles.append(p)
        res.append(c)
        g.append(-logwh - kap + 2 * kap * gg)
        gp.append(-4 * kap**2 * gpp)
    wh = iv.exp(logwh)
    poles.append(wh)
    res.append(iv.exp((1 - alpha) * logwh))
    g.append(-logwh)
    gp.append(iv.mpf(0))
    return poles, res, g, gp, kap, n


def time_nodes(lags, horizon, qstep, tmin):
    """Nodes have exact definitions; interval logs enclose any irrational ones."""
    iv = mp.iv
    with mp.workdps(60):
        qlo = mp.log(mp.mpf(str(tmin)))
        qhi = mp.log(mp.mpf(str(horizon)))
        n = math.ceil(float((qhi - qlo) / mp.mpf(str(qstep))))
        # Interior log-nodes are finite decimal rationals, not rounded exp values.
        vals = [ivnum(str(qlo + (qhi - qlo) * k / n)) for k in range(1, n)]
    vals += [iv.log(ivnum(tmin)), iv.log(ivnum(horizon))]
    vals += [iv.log(ivnum(float(h))) for h in lags]
    vals += [iv.log(ivnum(float(4 * h))) for h in lags]
    vals.sort(key=lambda x: float(x.mid))
    clean = []
    for v in vals:
        if not clean or abs(float(v.mid) - float(clean[-1].mid)) > 1e-13:
            clean.append(v)
        else:
            clean[-1] = interval_join(clean[-1], v)
    # Numeric duplication only merges nodes differing below 1e-13; retain the
    # interval hull so no undefined gap is introduced by a floating comparison.
    # All h boundaries are later checked explicitly against these nodes.
    dq = max(upper(clean[i + 1] - clean[i]) for i in range(len(clean) - 1))
    return clean, [iv.exp(q) for q in clean], dq


def continuous_constants(
    low_power,
    high_power,
    horizon,
    lags,
    alpha_cells=120,
    qstep=0.025,
    tmin="1e-14",
    dps=35,
    per_decade=2,
    progress=None,
):
    """Upper-bound b_H and D(h) for all alpha in [0.55,0.85].

    D(h)=sup_{alpha, 0<s<=4h} Gamma(1+alpha)*|I_N(s)-I_alpha(s)| /
          max(h,s)^alpha, exactly equivalent to the running-error envelope.
    """
    started = time.perf_counter()
    mp.iv.dps = dps
    iv = mp.iv
    amin = iv.mpf("0.55")
    amax = iv.mpf("0.85")
    lags = np.asarray(lags, dtype=float)
    if (
        not (0 < horizon <= 1)
        or np.any(lags <= 0)
        or np.any(4 * lags > horizon * (1 + 1e-14))
    ):
        raise ValueError("Require 0 < 4h <= H <= 1")
    qs, ts, dq = time_nodes(lags, horizon, qstep, tmin)
    a_nodes = [amin + (amax - amin) * k / alpha_cells for k in range(alpha_cells + 1)]
    da = upper((amax - amin) / alpha_cells)
    h_ivs = [ivnum(float(h)) for h in lags]
    qh = [iv.log(h) for h in h_ivs]
    # Inserted h nodes make both branches of the max(h,s) denominator smooth
    # within every time cell. Each h is an exact input decimal rational.
    for q in qh:
        if not any(abs(float(q.mid) - float(z.mid)) < 1e-13 for z in qs):
            raise ArithmeticError("Missing h breakpoint")
    max_nodes = [iv.mpf(0) for h in lags]
    bH = iv.mpf(1)
    tail_D = [iv.mpf(0) for h in lags]
    min_res = math.inf
    max_g = iv.mpf(0)
    max_gp = iv.mpf(0)
    kap_max = iv.mpf(0)
    t0 = ivnum(tmin)
    for k, a in enumerate(a_nodes):
        p, c, g, gp, kap, npoles = poles_residues(a, low_power, high_power, per_decade)
        ga = iv.gamma(1 + a)
        for q, t in zip(qs, ts):
            integ = iv.mpf(0)
            for pi, ci in zip(p, c):
                integ += ci / pi * (-iv.expm1(-pi * t))
            rel = ga * integ / iv.exp(a * q) - 1
            for j, (h, qhj) in enumerate(zip(h_ivs, qh)):
                # Include endpoints with interval comparisons; any boundary
                # ambiguity is included, never excluded.
                if lower(q - iv.log(4 * h)) > 0:
                    continue
                weight = iv.exp(a * (q - qhj)) if upper(q - qhj) <= 0 else iv.mpf(1)
                val = abs(rel) * weight
                if upper(val) > upper(max_nodes[j]):
                    max_nodes[j] = val
        if progress and k % 20 == 0:
            progress(f"alpha vertices {k}/{alpha_cells}")
    # Direct interval b_H enclosure on all alpha/log-time cells. This step
    # uses interval evaluation, not maximum interpolation without a remainder.
    for k in range(alpha_cells):
        a = interval_join(a_nodes[k], a_nodes[k + 1])
        p, c, g, gp, kap, npoles = poles_residues(a, low_power, high_power, per_decade)
        min_res = min(min_res, min(lower(v) for v in c))
        gam = iv.gamma(a)
        cs = sum(c, iv.mpf(0))
        tail = gam * cs * iv.exp((1 - a) * iv.log(t0))
        if upper(tail) > upper(bH):
            bH = tail
        for j, h in enumerate(h_ivs):
            td = iv.gamma(1 + a) * cs * t0 / iv.exp(a * iv.log(h)) + iv.exp(
                a * (iv.log(t0) - iv.log(h))
            )
            if upper(td) > upper(tail_D[j]):
                tail_D[j] = td
        for i in range(len(ts) - 1):
            t = interval_join(ts[i], ts[i + 1])
            q = interval_join(qs[i], qs[i + 1])
            ker = sum((ci * iv.exp(-pi * t) for pi, ci in zip(p, c)), iv.mpf(0))
            R = gam * iv.exp((1 - a) * q) * ker
            if upper(R) > upper(bH):
                bH = R
        for gi, gpi in zip(g, gp):
            if upper(abs(gi)) > upper(max_g):
                max_g = abs(gi)
            if upper(abs(gpi)) > upper(max_gp):
                max_gp = abs(gpi)
        if upper(kap) > upper(kap_max):
            kap_max = kap
        if progress and k % 20 == 0:
            progress(f"alpha cells {k}/{alpha_cells}")
    # For each positive integrated mode F_i, |d_a log F_i| <= A and
    # |d_aa log F_i| <= B. Bounds |psi(1+a)|<1, psi_1(1+a)<2,
    # 0<=v(z)=z/(exp(z)-1)<=1 and |z v'(z)|<=2 suffice.
    # F=sum F_i <= b_H follows by integrating the whole-time kernel bound.
    b = iv.mpf(upper(bH))
    G = iv.mpf(upper(max_g))
    Gp = iv.mpf(upper(max_gp))
    kap = iv.mpf(upper(kap_max))
    D = []
    inflations = []
    details = []
    for j, h in enumerate(h_ivs):
        A = 1 + G + 2 * kap + abs(iv.log(h))
        B = 2 + Gp + 2 * kap**2
        Maa = b * (A * A + B) + 4 / (iv.exp(2) * amin**2)
        Mqq = 3 * b + amax**2
        rem = Maa * iv.mpf(da) ** 2 / 8 + Mqq * iv.mpf(dq) ** 2 / 8
        enclosure = iv.mpf(upper(max_nodes[j])) + rem
        val = max(upper(enclosure), upper(tail_D[j]))
        D.append(val)
        inflations.append(upper(rem))
        details.append(
            dict(
                lag=float(lags[j]),
                vertex_max=upper(max_nodes[j]),
                interpolation_remainder=upper(rem),
                zero_tail_upper=upper(tail_D[j]),
                upper=val,
            )
        )
    meta = dict(
        method="directed interval cells plus analytic bilinear remainder",
        prior=[0.55, 0.85],
        alpha_cells=alpha_cells,
        qstep_upper=dq,
        time_nodes=len(ts),
        t_min=str(tmin),
        precision_decimal=dps,
        band_powers=[low_power, high_power],
        rational_poles=npoles,
        positive_modes=npoles + 1,
        min_residue_lower=min_res,
        b_H_upper=upper(bH),
        D=details,
        derivative_g_upper=upper(max_g),
        derivative_gp_upper=upper(max_gp),
        seconds=time.perf_counter() - started,
    )
    return upper(bH), np.array(D), min_res, meta
