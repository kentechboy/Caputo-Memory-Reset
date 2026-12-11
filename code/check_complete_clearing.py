"""Directed interval validation of every saved feasible local design.

mpmath.iv at 80 decimal digits encloses the entire local state box and the
stated coefficient intervals. Decimal/rational coefficient endpoints are
represented by directed intervals, not binary approximations. Stored reference
states and radii are interpreted as the binary floats used by the experiment.
The Euclidean ball is contained in its coordinate box. Frobenius norm bounds
the operator norm. Lower projected-field magnitudes use the fixed reference
state and whole coefficient intervals. No evolved-trajectory box is involved.
"""

from pathlib import Path
import argparse
import csv
import json
import hashlib
from mpmath import iv, mp

iv.dps = 80
mp.dps = 100
ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/revision/exp44_complete_clearing_points.csv"


def p(x):
    return iv.mpf(x)


def interval(lo, hi):
    return iv.mpf([lo, hi])


def lo(x):
    return mp.mpf(x.a)


def hi(x):
    return mp.mpf(x.b)


def mag(x):
    return p(max(abs(lo(x)), abs(hi(x))))


def mig(x):
    if lo(x) <= 0 <= hi(x):
        return p(0)
    return p(min(abs(lo(x)), abs(hi(x))))


def uncertain(k):
    return interval((k * p("0.99")).a, (k * p("1.01")).b)


def check(row):
    model = row["model"]
    n = 2 if model == "vdp" else 3
    x = [p(float(row[f"x{i+1}"])) for i in range(n)]
    radius = p(float(row["radius"]))
    X = [interval((t - radius).a, (t + radius).b) for t in x]
    ch = int(row["channel"])
    if model == "vdp":
        mu = interval("0.95", "1.05")
        xx, yy = X
        f = [yy, mu * (1 - xx**2) * yy - xx]
        J = [p(0), p(1), -1 - 2 * mu * xx * yy, mu * (1 - xx**2)]
        f0 = [x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]]
    else:
        K = [
            uncertain(p(1)),
            uncertain(p("0.2")),
            uncertain(p("0.8")),
            uncertain(p(3) / 35),
        ]
        inp = [p(0), p(0), p(0)]
        if float(row["u0"]):
            inp[ch] = uncertain(p(float(row["u0"])))

        def field(z):
            xx, yy, zz = z
            return [
                K[0] * (yy - xx) + inp[0],
                -K[1] * xx - xx * zz + K[2] * yy + inp[1],
                xx * yy - K[3] * zz + inp[2],
            ]

        xx, yy, zz = X
        f = field(X)
        f0 = field(x)
        J = [-K[0], K[0], p(0), -K[1] - zz, K[2], -xx, yy, xx, -K[3]]
    M = iv.sqrt(sum((mag(z) ** 2 for z in f), p(0)))
    L = iv.sqrt(sum((mag(z) ** 2 for z in J), p(0)))
    a0 = mig(f0[ch])
    vals = {k: mp.mpf(float(row[k])) for k in ["M", "L", "a0"]}
    test = {
        "M": vals["M"] >= hi(M),
        "L": vals["L"] >= hi(L),
        "a0": vals["a0"] <= lo(a0),
    }
    return dict(
        model=model,
        alpha=row["alpha"],
        point=int(row["point"]),
        channel=ch,
        u0=row["u0"],
        pass_M=bool(test["M"]),
        pass_L=bool(test["L"]),
        pass_a0=bool(test["a0"]),
        relative_M_margin=float((vals["M"] - hi(M)) / hi(M)),
        relative_L_margin=float((vals["L"] - hi(L)) / hi(L)),
        relative_a0_margin=(
            float((lo(a0) - vals["a0"]) / lo(a0)) if lo(a0) > 0 else None
        ),
        a0=float(vals["a0"]),
        directed_a0_lower=str(lo(a0)),
        directed_M_upper=str(hi(M)),
        directed_L_upper=str(hi(L)),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Check all local class bounds with directed interval arithmetic."
    )
    parser.add_argument("--output", type=Path, help="Optional new JSON result file")
    args = parser.parse_args()
    rows = [r for r in csv.DictReader(source.open()) if r["feasible"] == "True"]
    results = [check(r) for r in rows]
    fail = [r for r in results if not (r["pass_M"] and r["pass_L"] and r["pass_a0"])]
    out = dict(
        precision_decimal_digits=iv.dps,
        feasible_design_rows=len(results),
        failure_count=len(fail),
        all_M_cover=all(r["pass_M"] for r in results),
        all_L_cover=all(r["pass_L"] for r in results),
        all_a0_cover=all(r["pass_a0"] for r in results),
        min_relative_M_margin=min(r["relative_M_margin"] for r in results),
        min_relative_L_margin=min(r["relative_L_margin"] for r in results),
        min_relative_a0_margin=min(r["relative_a0_margin"] for r in results),
        coefficient_semantics="van der Pol mu in [0.95,1.05]; Chen four linear coefficients with relative 1% tolerance, exact unit quadratic coefficients, applied input with relative 1% tolerance",
        states="Stored binary-float reference states and radii, each treated as an exact supplied calibration input; no claim about errors in obtaining those states.",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rows=results,
    )
    archived = json.loads(
        (ROOT / "data/revision/complete_clearing_interval_validation.json").read_text()
    )
    for key, value in out.items():
        if key != "validator_sha256" and value != archived[key]:
            raise AssertionError(
                f"Interval validation differs from the manuscript: {key}"
            )
    if fail:
        raise AssertionError(f"Local design bounds failed for {len(fail)} rows")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(out, stream, indent=2)
            stream.write("\n")
    print(
        json.dumps(
            {key: value for key, value in out.items() if key != "rows"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
