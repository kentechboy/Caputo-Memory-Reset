"""Oustaloup realization studies with continuous kernel error enclosures.

Default: compute directed interval enclosures plus analytic interpolation
remainders for three predeclared plant-covering bands. The feedthrough is
replaced by one positive roll-off mode. The default does not use sampled maxima
as an upper bound. Historical sampled-menu experiments remain available only
with X41_EXPLORATORY=1 and are explicitly exploratory, not certificates.
"""

from pathlib import Path
import os
import sys
import math
import importlib.util
import numpy as np
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e36", ROOT / "experiments" / "36_remedy_validation.py"
)
e36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e36)
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
from solver.guaranteed_return import sufficient_repetitions
from scipy.stats import chi2

SIGMA = 1e-4
WIDTH = 0.10
ETA = 0.05
ALPHA_GRID = np.round(np.arange(0.55, 0.8501, 0.01), 4)
FAST = 1.0


def oustaloup(alpha, decades, per_decade, centre):
    n = max(1, int(round(decades * per_decade)))
    N = (n - 1) // 2
    n = 2 * N + 1
    wb, wh = 10.0 ** (centre - decades / 2), 10.0 ** (centre + decades / 2)
    k = np.arange(-N, N + 1)
    zeros = wb * (wh / wb) ** ((k + N + (1 + alpha) / 2) / n)
    poles = wb * (wh / wb) ** ((k + N + (1 - alpha) / 2) / n)
    K = wh ** (-alpha)
    res = np.array(
        [
            K * np.prod(zeros - p) / np.prod(np.delete(poles, i) - p)
            for i, p in enumerate(poles)
        ]
    )
    # feedthrough K as a fast positive mode: weight K*pf at rate pf
    pf = FAST * wh
    return np.r_[poles, pf], np.r_[res, K * pf]


def integrated(poles, res, t):
    return np.sum(
        res[None] * (-np.expm1(-poles[None] * t[:, None])) / poles[None], axis=1
    )


def pointwise(poles, res, t):
    return np.sum(res[None] * np.exp(-poles[None] * t[:, None]), axis=1)


def sampled_constants(decades, per_decade, centre, H, lags):
    bH = 1.0
    D = np.zeros(len(lags))
    minres = np.inf
    tH = np.geomspace(1e-12, H, 6000)
    for a in ALPHA_GRID:
        p, c = oustaloup(a, decades, per_decade, centre)
        minres = min(minres, c.min())
        bH = max(bH, float(np.max(pointwise(p, c, tH) * gamma(a) / tH ** (a - 1))))
        # running maximum of the signed integrated error, so the envelope is nondecreasing
        tt = np.geomspace(1e-12, 4 * lags.max(), 20000)
        run = np.maximum.accumulate(np.abs(integrated(p, c, tt) - tt**a / gamma(1 + a)))
        for j, h in enumerate(lags):
            sel = (tt >= h) & (tt <= 4 * h)
            D[j] = max(D[j], float(np.max(gamma(1 + a) * run[sel] / tt[sel] ** a)))
    return bH, D, minres


def allowance(h, b, bH, D):
    amin, amax = b.prior
    ball = b.restoration + (
        b.M + b.retained * b.M_pre
    ) * bH * b.horizon**amin / gamma(1 + amin)
    terms = dict(
        sensor=b.sensor_time / h,
        kernel=b.c * b.M / b.a0 * D,
        retention=np.full_like(h, b.c * b.retained * b.M_pre * bH / b.a0),
        curvature=b.c
        * b.L
        * (b.M + b.retained * b.M_pre)
        * bH**2
        * gamma(1 + amin)
        * (4 * h) ** amin
        / (b.a0 * gamma(1 + 2 * amin)),
        restoration=np.full_like(h, b.c * b.L * b.restoration * bH / b.a0),
        mismatch=gamma(1 + amax) * b.sensor_mismatch / (b.a0 * h**amax),
    )
    eps = sum(terms.values())
    if ball >= b.radius:
        eps = np.full_like(h, np.inf)
    return eps, terms


def design(h, b, eps, width=WIDTH):
    q = 1.0
    best = None
    for j, lag in enumerate(h):
        if not (np.isfinite(eps[j]) and eps[j] < 1):
            continue
        K = (1 + eps[j]) / (1 - eps[j])
        q = K * K * 4 ** (-width)
        if q >= 1:
            continue
        B1 = (1 - eps[j]) * b.a0 * lag ** b.prior[1] / gamma(1 + b.prior[1])
        B4 = B1 * 4 ** b.prior[1]
        disc = math.sqrt((B4 - B1) ** 2 + 4 * q * B1 * B4)
        d = (1 - q) * B1 * B4 / (2 * (B1 + B4 + disc))
        if best is None or d > best[1]:
            best = (j, d)
    if best is None:
        return None
    j, d = best
    Q = chi2.ppf(1 - ETA / 3, 1)
    R = max(1, math.ceil(SIGMA**2 * Q / d**2))
    return dict(lag=float(h[j]), epsilon=float(eps[j]), R=R)


def main():
    rows = []
    cache = {}
    for decades in (4, 5, 6):
        for per_decade in (1, 2, 4):
            best = None
            for radius in (0.12, 0.2, 0.3):
                for H in (0.0128, 0.00256):
                    for tau in (1e-6, 1e-7):
                        case = dict(e36.BASE, tau=tau)
                        b, lags, plan = e36.plan_for(case, radius, H, WIDTH)
                        for centre in np.arange(2.25, 4.51, 0.25):
                            key = (decades, per_decade, round(centre, 2), H)
                            if key not in cache:
                                cache[key] = sampled_constants(
                                    decades, per_decade, centre, H, lags
                                )
                            bH, D, minres = cache[key]
                            eps, terms = allowance(lags, b, bH, D)
                            r = design(lags, b, eps)
                            if r is None:
                                continue
                            cand = dict(
                                decades=decades,
                                poles_per_decade=per_decade,
                                poles=2
                                * ((max(1, round(decades * per_decade)) - 1) // 2)
                                + 1,
                                centre=float(centre),
                                radius=radius,
                                horizon=H,
                                sensor_time=tau,
                                b_H=bH,
                                min_residue=float(minres),
                                kernel_error=float(D[lags.tolist().index(r["lag"])]),
                                lag=r["lag"],
                                epsilon=r["epsilon"],
                                R_suff=r["R"],
                            )
                            if best is None or cand["R_suff"] < best["R_suff"]:
                                best = cand
            row = best or dict(
                decades=decades, poles_per_decade=per_decade, R_suff=None
            )
            rows.append(row)
            print(row, flush=True)
    e.write_csv("exp41_oustaloup.csv", rows)


def placement():
    """Bands fixed relative to the plant rate (order one), two poles per decade.

    The main study lets the band follow the observation window; a controller
    instead centres or extends its band around the plant rate.  Each band is
    evaluated for widths 0.10 and 0.20, with the same radius, horizon and sensor menu.
    """
    rows = []
    for lo, hi in (
        (-3, 3),
        (-2, 4),
        (-1, 5),
        (0, 6),
        (-1, 6),
        (-2, 6),
        (-1, 7),
        (-2, 7),
        (-3, 7),
    ):
        for width in (0.10, 0.20):
            best = None
            floor = np.inf
            for radius in (0.12, 0.2, 0.3):
                for H in (0.0128, 0.00256):
                    for tau in (1e-6, 1e-7):
                        b, lags, _ = e36.plan_for(
                            dict(e36.BASE, tau=tau), radius, H, width
                        )
                        key = (hi - lo, (lo + hi) / 2, H)
                        if key not in CACHE:
                            CACHE[key] = sampled_constants(
                                hi - lo, 2, (lo + hi) / 2, H, lags
                            )
                        bH, D, _m = CACHE[key]
                        eps, _t = allowance(lags, b, bH, D)
                        floor = min(floor, float(np.min(eps)))
                        d = design(lags, b, eps, width)
                        if d and (best is None or d["R"] < best["R"]):
                            best = dict(
                                d, radius=radius, horizon=H, sensor_time=tau, b_H=bH
                            )
            row = dict(
                band_low=10.0**lo,
                band_high=10.0**hi,
                poles=2 * ((2 * (hi - lo) - 1) // 2) + 1,
                width=width,
                smallest_epsilon=floor,
                lag=best and best["lag"],
                epsilon=best and best["epsilon"],
                R_suff=best and best["R"],
                sensor_time=best and best["sensor_time"],
                horizon=best and best["horizon"],
            )
            # gain and phase error against s^-alpha at the plant rate omega = 1, alpha = 0.70
            p, c = oustaloup(0.70, hi - lo, 2, (lo + hi) / 2)
            G = np.sum(c / (1j + p))
            row["phase_at_unit_rate_deg"] = float(np.degrees(np.angle(G)))
            row["gain_at_unit_rate"] = float(abs(G))
            rows.append(row)
            print(row, flush=True)
    e.write_csv("exp41_band_placement.csv", rows)


CACHE = {}


def verified():
    from solver.oustaloup_enclosure import continuous_constants
    import json
    import hashlib
    from project_paths import RESULTS_DIR as OUT

    rows = []
    # Fixed class/domain/sensor choices, supplied before any generating order.
    b, lags, _ = e36.plan_for(dict(e36.BASE, tau=1e-7), 0.12, 0.00256, 0.10)
    bands = [(-1, 5), (-1, 6), (-1, 7)]
    selector = os.environ.get("X41_BAND")
    if selector:
        bands = [tuple(map(int, selector.split(",")))]
    for lo, hi in bands:
        bH, D, minres, meta = continuous_constants(
            lo,
            hi,
            b.horizon,
            lags,
            alpha_cells=int(os.environ.get("X41_ALPHA_CELLS", "120")),
            qstep=float(os.environ.get("X41_LOG_STEP", ".025")),
            progress=lambda x: print((lo, hi), x, flush=True),
        )
        stem = f"exp41_verified_{lo}_{hi}"
        (OUT / (f"{stem}.json")).write_text(json.dumps(meta, indent=2) + "\n")
        eps, terms = allowance(lags, b, bH, D)
        for width in (0.10, 0.20):
            chosen = design(lags, b, eps, width)
            p, c = oustaloup(0.70, hi - lo, 2, (lo + hi) / 2)
            G = np.sum(c / (1j + p))
            row = dict(
                band_low=10.0**lo,
                band_high=10.0**hi,
                rational_poles=meta["rational_poles"],
                positive_modes=meta["positive_modes"],
                width=width,
                b_H_upper=bH,
                smallest_epsilon=float(np.min(eps)),
                lag=chosen and chosen["lag"],
                epsilon=chosen and chosen["epsilon"],
                R_suff=chosen and chosen["R"],
                radius=b.radius,
                horizon=b.horizon,
                sensor_time=b.sensor_time,
                phase_at_unit_rate_deg=float(np.degrees(np.angle(G))),
                certificate="continuous interval kernel enclosure",
                enclosure_file=f"{stem}.json",
            )
            rows.append(row)
            print(row, flush=True)
        e.write_csv("exp41_verified_band_placement.csv", rows)
    source = Path(__file__).resolve()
    (OUT / "exp41_verified_provenance.json").write_text(
        json.dumps(
            dict(
                script_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                helper_sha256=hashlib.sha256(
                    (ROOT / "solver" / "oustaloup_enclosure.py").read_bytes()
                ).hexdigest(),
                bands=bands,
                alpha_cells=int(os.environ.get("X41_ALPHA_CELLS", "120")),
                qstep=float(os.environ.get("X41_LOG_STEP", ".025")),
                scope="design calculation with continuous kernel enclosures; no new Monte Carlo acquisition",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    if os.environ.get("X41_EXPLORATORY") == "1":
        print("EXPLORATORY SAMPLED MAXIMA: NOT MATHEMATICAL CERTIFICATES", flush=True)
        if os.environ.get("X41_PLACEMENT") == "1":
            placement()
        else:
            main()
    else:
        verified()
