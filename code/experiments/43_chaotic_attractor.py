"""Legacy operating-trajectory generator and exploratory partial-retention study.

The sampled global prehistory boxes in this program do not prove confinement
for the entire class. Its partial-retention certification counts and ideal-
Caputo attractor interpretation are not manuscript claims. Experiment44 uses
only the saved operating-state coordinates and recomputes local acquisition
after complete clearing. The archived noise-free input/clearing control is
used separately with its actual retained fraction.
"""

from pathlib import Path
import os
import sys
import math
import time
import importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "e35", ROOT / "experiments" / "35_guaranteed_coupled.py"
)
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
from solver.guaranteed_return import Bounds, design, sufficient_repetitions, infer
from solver.calibrated_window import completed_rates
from project_paths import ensure_output_dirs

ensure_output_dirs()

SEED = 2026120401
SIGMA = 1e-4
DRAWS = 500
K0 = np.array([1.0, 0.2, 0.8, 3 / 35, 0, 0, 0])
TOL = 0.01  # last three: known excitation, zero in the prehistory
ALPHAS = [0.85, 0.90]
PRIOR = (0.75, 0.95)
WIDTH = 0.10
EX = 2e-4
MISMATCH = 1e-7
# scenarios: excitation amplitude u0 on the observed coordinate from the reset on, and retention theta
SCEN = [
    (0.0, 0.002),
    (0.0, 0.0005),
    (0.0, 0.0),
    (0.5, 0.002),
    (1.0, 0.002),
    (2.0, 0.002),
]
LAGS = 1e-5 * 2.0 ** np.arange(9)
MENU = [
    (r, H, tau)
    for tau in (1e-6, 1e-7)
    for r in (0.02, 0.05, 0.1, 0.2)
    for H in (0.00256, 0.0128)
]
NPTS = 60
DT = 0.01
T_TRANS = 300.0
T_END = 900.0
CHANNELS = dict(
    X=np.array([[1.0, 0, 0]]),
    Y=np.array([[0, 1.0, 0]]),
    Z=np.array([[0, 0, 1.0]]),
    full=np.eye(3),
)
X0 = np.array([-0.3, 0.0, 0.5])
OFFS = EX * np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
CORNERS = [
    1 + TOL * np.array(v)
    for v in ([0] * 7, [1, -1, 1, -1, 1, 1, 1], [-1, 1, -1, 1, -1, -1, -1])
]


def field(x, k=K0):
    X, Y, Z = x
    return np.array(
        [
            k[0] * (Y - X) + k[4],
            -k[1] * X - X * Z + k[2] * Y + k[5],
            X * Y - k[3] * Z + k[6],
        ]
    )


def jac(x, k=K0):
    X, Y, Z = x
    return np.array([[-k[0], k[0], 0], [-k[1] - Z, k[2], -X], [Y, X, -k[3]]])


def iv(c, r):
    return (c - r, c + r)


def add(*a):
    return (sum(x[0] for x in a), sum(x[1] for x in a))


def neg(a):
    return (-a[1], -a[0])


def mul(a, b):
    p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(p), max(p))


def mag(a):
    return max(abs(a[0]), abs(a[1]))


def mig(a):
    return 0.0 if a[0] <= 0 <= a[1] else min(abs(a[0]), abs(a[1]))


KI = [(k * (1 - TOL), k * (1 + TOL)) for k in K0[:4]]


def excite(name, u0):
    u = np.zeros(7)
    if u0:
        u[4 + "XYZ".index(name)] = u0
    return u


def field_iv(b, u):
    X, Y, Z = b
    f = [
        mul(KI[0], add(Y, neg(X))),
        add(neg(mul(KI[1], X)), neg(mul(X, Z)), mul(KI[2], Y)),
        add(mul(X, Y), neg(mul(KI[3], Z))),
    ]
    return [
        add(fi, (v * (1 - TOL), v * (1 + TOL))) for fi, v in zip(f, u[4:])
    ]  # amplitude known to +-1 %


def ML(b, u=np.zeros(7)):
    X, Y, Z = b
    M = math.sqrt(sum(mag(f) ** 2 for f in field_iv(b, u)))
    J = [KI[0], KI[0], add(KI[1], Z), KI[2], X, Y, X, KI[3]]
    return M * (1 + 1e-12), math.sqrt(sum(mag(j) ** 2 for j in J)) * (1 + 1e-12)


def a0_bound(xbar, C, u):
    f = field_iv([(v, v) for v in xbar], u)  # coefficients vary, reference state fixed
    return math.sqrt(sum(mig(f[i]) ** 2 for i in range(3) if np.any(C[:, i]))) * (
        1 - 1e-12
    )


def stepper(alpha, dt=DT):
    r, w = completed_rates(alpha, 256, 1e-4, 1e8)
    z = r * dt
    E = np.exp(-z)
    p1 = -np.expm1(-z) / r
    # weight of the linear part s/dt on (0,dt): (1/r)(1 - (1-E)/z)
    lin = np.where(z < 1e-5, dt / 2 - r * dt * dt / 6, (1 - (-np.expm1(-z)) / z) / r)
    return r, w, E, w * (p1 - lin), w * lin


def step(U, x0, f, E, wa, wb, k):
    base = E[:, None] * U + wa[:, None] * f[None]
    s = x0 + base.sum(0)
    B = wb.sum()
    x = s + B * f
    for _ in range(6):
        x = s + B * field(x, k)
    fn = field(x, k)
    U = base + wb[:, None] * fn[None]
    return U, fn, x0 + U.sum(0)


def evolve(alpha, k=K0, T=T_END, keep=None, dt=DT):
    r, w, E, wa, wb = stepper(alpha, dt)
    n = int(round(T / dt))
    U = np.zeros((len(r), 3))
    f = field(X0, k)
    path = np.empty((n + 1, 3))
    path[0] = X0
    saved = {}
    for i in range(1, n + 1):
        U, f, x = step(U, X0, f, E, wa, wb, k)
        path[i] = x
        if keep is not None and i in keep:
            saved[i] = U.copy()
    return path, saved, r, w


def lyapunov(alpha, d0=1e-7, block=200):
    """Largest exponent per normalized time unit, by renormalizing the register difference."""
    r, w, E, wa, wb = stepper(alpha)
    n = int(T_END / DT)
    n0 = int(T_TRANS / DT)
    U = np.zeros((len(r), 3))
    f = field(X0)
    for i in range(n0):
        U, f, x = step(U, X0, f, E, wa, wb, K0)
    V = U.copy()
    V[int(np.argmin(abs(r - 1)))] += d0
    g = field(X0 + V.sum(0))
    logs = []
    for i in range(n0, n):
        U, f, x = step(U, X0, f, E, wa, wb, K0)
        V, g, y = step(V, X0, g, E, wa, wb, K0)
        if (i - n0 + 1) % block == 0:
            d = np.linalg.norm(V - U)
            logs.append(math.log(d / d0))
            V = U + (V - U) * d0 / d
            g = field(X0 + V.sum(0))
    logs = np.array(logs[25:])
    half = len(logs) // 2
    s = block * DT
    return (
        float(logs.mean() / s),
        float(logs[:half].mean() / s),
        float(logs[half:].mean() / s),
    )


def response(alpha, xstar, inh, r, w, tau, times, k):
    n = len(r)

    def rhs(t, s):
        u = s[:-3].reshape(n, 3)
        x = xstar + u.sum(0)
        return np.r_[
            (-r[:, None] * (u + inh) + w[:, None] * field(x, k)).ravel(),
            (x - s[-3:]) / tau,
        ]

    def jc(t, s):
        x = xstar + s[:-3].reshape(n, 3).sum(0)
        m = 3 * n
        j = np.zeros((m + 3, m + 3))
        j[:m, :m] = np.kron(w[:, None] * np.ones((1, n)), jac(x, k))
        j[np.arange(m), np.arange(m)] -= np.repeat(r, 3)
        j[m:, :m] = np.tile(np.eye(3), (1, n)) / tau
        j[m:, m:] = -np.eye(3) / tau
        return j

    sol = solve_ivp(
        rhs,
        (0, float(times[-1])),
        np.r_[np.zeros(3 * n), xstar],
        t_eval=times,
        method="BDF",
        jac=jc,
        rtol=2e-9,
        atol=2e-12,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[-3:].T


def check(job):
    """Monte Carlo check of one certified reset point at one coefficient corner."""
    alpha, u0, theta, name, j, qi, xbar, regs, r, w, R, tau, p = job
    rng = np.random.default_rng(
        [
            SEED,
            int(1e4 * alpha),
            int(1e5 * theta),
            int(10 * u0),
            list(CHANNELS).index(name),
            j,
            qi,
        ]
    )
    C = CHANNELS[name]
    n = C.shape[0]
    k = (K0 + excite(name, u0)) * CORNERS[qi]
    h = p["lag"]
    tf = np.unique(np.r_[0.0, np.geomspace(h, 4 * h, 20)])
    pick = [0, 1, len(tf) - 1]
    lead = C @ field(xbar, k) / gamma(1 + alpha)
    d = np.ones(n) / math.sqrt(n)
    outs = []
    worst = 0.0
    mc = []
    for pool, off in enumerate(OFFS):
        y = (
            response(alpha, xbar + off, theta * regs, r, w, tau, tf, k) @ C.T
            + np.exp(-tf[:, None] / tau) * MISMATCH * (pool - 2) / 2 * d
        )
        rel = np.linalg.norm(y[1:] - y[0] - tf[1:, None] ** alpha * lead, axis=1) / (
            np.linalg.norm(lead) * tf[1:] ** alpha
        )
        worst = max(worst, float(rel.max()))
        outs.append(y[pick])
    outs = np.array(outs)
    for frac in (0.5, 1.0):
        Rf = max(1, math.ceil(frac * R))
        mean, _ = e.exact_cyclic_mean(outs, Rf)
        delta = SIGMA / math.sqrt(Rf) * math.sqrt(p["chi2_quantile"])
        meas = mean[None] + SIGMA / math.sqrt(Rf) * rng.normal(size=(DRAWS, 3, n))
        est, lo, hi, ret = infer(meas, delta, p["epsilon"], PRIOR, WIDTH)
        cov = (lo <= alpha) & (alpha <= hi)
        joint = ret & cov & (hi - lo <= WIDTH + 1e-12)
        mc.append(
            dict(
                alpha=alpha,
                u0=u0,
                theta=theta,
                channel=name,
                point=j,
                corner=qi,
                fraction=frac,
                R=Rf,
                draws=DRAWS,
                returned=int(ret.sum()),
                joint_success=int(joint.sum()),
                exclusions=int((ret & ~cov).sum()),
                realized_over_allowance=worst / p["epsilon"],
            )
        )
    return mc


def main():
    t0 = time.perf_counter()
    rows = []
    jobs = []
    info = []
    # This sampled history box is exploratory, not a confinement proof.
    ext = []
    for a in (0.75, 0.80, 0.85, 0.90, 0.95):
        for q in CORNERS:
            P = evolve(a, K0 * q)[0]
            ext.append(np.r_[P.min(0), P.max(0)])
            info.append(
                dict(
                    alpha=a,
                    k2=K0[1] * q[1],
                    k3=K0[2] * q[2],
                    kind="box",
                    v1=float(P[:, 0].std()),
                    v2=float(P[-20000:, 0].std()),
                    v3=float(abs(P).max()),
                )
            )
    ext = np.array(ext)
    lo, hi = ext[:, :3].min(0) - 0.05, ext[:, 3:].max(0) + 0.05
    Mpre = ML([(lo[i], hi[i]) for i in range(3)])[0]
    print("BOX", lo, hi, "Mpre", Mpre, round(time.perf_counter() - t0, 1), flush=True)
    for alpha in ALPHAS:
        lam = lyapunov(alpha)
        info.append(
            dict(
                alpha=alpha,
                k2=K0[1],
                k3=K0[2],
                kind="lyapunov",
                v1=lam[0],
                v2=lam[1],
                v3=lam[2],
            )
        )
        print("LYAPUNOV", alpha, lam, round(time.perf_counter() - t0, 1), flush=True)
        idx = np.linspace(
            int(T_TRANS / DT), int(T_END / DT), NPTS, endpoint=False
        ).astype(int)
        path, saved, r, w = evolve(alpha, keep=set(idx.tolist()))
        for u0, theta in SCEN:
            for name, C in CHANNELS.items():
                if u0 and name == "full":
                    continue
                u = excite(name, u0)
                p_ = C.shape[0]
                for j, i in enumerate(idx):
                    xbar = path[i]
                    a0 = a0_bound(xbar, C, u)
                    best = None
                    if a0 > 0:
                        for rad, H, tau in MENU:
                            M, L = ML([iv(v, rad) for v in xbar], u)
                            b = Bounds(
                                PRIOR,
                                M,
                                L,
                                a0,
                                1.0,
                                radius=rad,
                                horizon=H,
                                restoration=EX,
                                M_pre=Mpre,
                                retained=theta,
                                sensor_time=tau,
                                sensor_mismatch=MISMATCH,
                            )
                            try:
                                p = design(LAGS[4 * LAGS <= H], b, WIDTH, 0.05, p_)
                            except ValueError:
                                continue
                            if p["chosen"] < 0:
                                continue
                            R = sufficient_repetitions(SIGMA, p)
                            if best is None or R < best[0]:
                                best = (R, rad, H, tau, M, L, p)
                    row = dict(
                        alpha=alpha,
                        u0=u0,
                        theta=theta,
                        channel=name,
                        point=j,
                        time=i * DT,
                        X=xbar[0],
                        Y=xbar[1],
                        Z=xbar[2],
                        a0=a0,
                        certified=best is not None,
                    )
                    if best:
                        R, rad, H, tau, M, L, p = best
                        row.update(
                            R_suff=R,
                            radius=rad,
                            horizon=H,
                            sensor_time=tau,
                            M=M,
                            L=L,
                            lag=p["lag"],
                            epsilon=p["epsilon"],
                        )
                    rows.append(row)
                    if best and j % 6 == 0:
                        jobs += [
                            (
                                alpha,
                                u0,
                                theta,
                                name,
                                j,
                                qi,
                                xbar,
                                saved[i],
                                r,
                                w,
                                R,
                                tau,
                                p,
                            )
                            for qi in range(len(CORNERS))
                        ]
                sub = [
                    x
                    for x in rows
                    if x["alpha"] == alpha
                    and x["u0"] == u0
                    and x["theta"] == theta
                    and x["channel"] == name
                ]
                Rs = [x["R_suff"] for x in sub if x["certified"]]
                print(
                    "POINTS",
                    alpha,
                    u0,
                    theta,
                    name,
                    len(Rs),
                    "/",
                    NPTS,
                    "median R",
                    np.median(Rs) if Rs else None,
                    round(time.perf_counter() - t0, 1),
                    flush=True,
                )
    e.write_csv(
        "exp43_points.csv", [{k: x.get(k) for k in max(rows, key=len)} for x in rows]
    )
    print("JOBS", len(jobs), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("X43_WORKERS", 20))) as ex:
        mc = [m for ms in ex.map(check, jobs, chunksize=1) for m in ms]
    e.write_csv("exp43_montecarlo.csv", mc)
    e.write_csv("exp43_orbits.csv", info)
    print(
        "MC",
        len(mc),
        "trials",
        sum(m["draws"] for m in mc),
        "success",
        sum(m["joint_success"] for m in mc),
        "excl",
        sum(m["exclusions"] for m in mc),
        "ratio",
        min(m["realized_over_allowance"] for m in mc),
        max(m["realized_over_allowance"] for m in mc),
        round(time.perf_counter() - t0, 1),
    )


def control_job(job):
    alpha, name, j, xbar, regs, r, w = job
    i = "XYZ".index(name)
    h = 6.4e-4
    out = []
    for u0 in (0.0, 1.0):
        for theta in (0.002, 1.0):
            y = response(
                alpha,
                xbar,
                theta * regs,
                r,
                w,
                1e-7,
                np.array([0.0, h, 4 * h]),
                K0 + excite(name, u0),
            )[:, i]
            d1, d2 = y[1] - y[0], y[2] - y[0]
            out.append(
                dict(
                    alpha=alpha,
                    channel=name,
                    point=j,
                    u0=u0,
                    theta=theta,
                    lag=h,
                    apparent_order=(
                        math.log(abs(d2 / d1)) / math.log(4)
                        if d1 * d2 > 0
                        else float("nan")
                    ),
                )
            )
    return out


def control():
    """Noise-free apparent order at (h, 4h) with and without clearing, with and without excitation."""
    jobs = []
    idx = np.linspace(int(T_TRANS / DT), int(T_END / DT), NPTS, endpoint=False).astype(
        int
    )
    for alpha in ALPHAS:
        path, saved, r, w = evolve(alpha, keep=set(idx.tolist()))
        jobs += [
            (alpha, c, j, path[i], saved[i], r, w)
            for c in "XYZ"
            for j, i in enumerate(idx)
        ]
    with ProcessPoolExecutor(int(os.environ.get("X43_WORKERS", 8))) as ex:
        rows = [x for o in ex.map(control_job, jobs) for x in o]
    e.write_csv("exp43_uncleared_control.csv", rows)


if __name__ == "__main__":
    if os.environ.get("X43_CONTROL") == "1":
        control()
    else:
        main()
