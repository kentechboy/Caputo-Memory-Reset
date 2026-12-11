"""Replay the saved noise draws under alternative screening thresholds."""

from pathlib import Path
import sys
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.observation_window import radius, select_lags, estimates, power_interval
from project_paths import RESULTS_DIR as OUT, ensure_output_dirs

ensure_output_dirs()


def main():
    cfg = json.loads((OUT / "exp30_design.json").read_text())
    data = np.load(OUT / "exp30_clean_responses.npz")
    with (OUT / "exp30_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    variations = [(0.02, 0.03), (0.04, 0.03), (0.08, 0.03), (0.04, 0.01), (0.04, 0.05)]
    totals = [dict(accepted=0, successes=0, errors=[]) for _ in variations]
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["draws"]
    R = 16
    split = 8
    times = data["times"]
    indices = data["indices"]
    lags = np.array(cfg["lags"])
    gains = np.array(cfg["channels"])
    attempts = 0
    for case in cases:
        q = data["responses"][int(case["case"])]
        alpha = float(case["alpha"])
        for jitter in (False, True):
            if jitter:
                a = rng.integers(0, 3, (n, R))
                b = rng.integers(0, 3, (n, R))
            else:
                a = np.full((n, R), 1)
                b = np.zeros((n, R), int)
            clean = q[a, b][..., None] * gains
            cal = dict(
                tau=float(case["tau"]),
                trigger_bound=float(case["trigger_bound"]) if jitter else 0,
                rate_min=float(case["rate_min"]),
                rate_max=float(case["rate_max"]),
                cleared_lower=float(case["cleared_lower"]),
                horizon=cfg["horizon"],
            )
            for sigma in cfg["sigma"]:
                observations = clean + rng.normal(scale=sigma, size=clean.shape)
                attempts += n
                delta = radius(sigma, split, 3, len(times))
                selection = observations[:, :split].mean(axis=1)
                test = observations[:, split:]
                for k, (spread, epsilon) in enumerate(variations):
                    selected, _, _ = select_lags(
                        selection,
                        indices,
                        lags,
                        delta,
                        cal,
                        spread=spread,
                        epsilon=epsilon,
                    )
                    picked = np.take_along_axis(
                        test, indices[np.maximum(selected, 0)][:, None, :, None], axis=2
                    )
                    est = estimates(picked)["projection"]
                    avg = picked.mean(axis=1)
                    lo, hi = power_interval(avg[:, 1:] - avg[:, :1], delta, epsilon)
                    accepted = (
                        (selected >= 0)
                        & np.isfinite(lo)
                        & np.isfinite(hi)
                        & (lo <= hi)
                        & ((hi - lo) <= 0.20)
                        & np.isfinite(est)
                        & (est >= 0.35)
                        & (est <= 0.95)
                    )
                    error = np.abs(est - alpha)
                    totals[k]["accepted"] += int(accepted.sum())
                    totals[k]["successes"] += int(np.sum(accepted & (error <= 0.05)))
                    totals[k]["errors"].append(error[accepted])
    report = []
    for (spread, epsilon), total in zip(variations, totals):
        error = np.concatenate(total.pop("errors"))
        report.append(
            dict(
                spread=spread,
                epsilon=epsilon,
                attempts=attempts,
                acceptance=total["accepted"] / attempts,
                success=total["successes"] / attempts,
                median=float(np.median(error)),
                q90=float(np.quantile(error, 0.9)),
            )
        )
    primary = json.loads((OUT / "exp30_pooled_summary.json").read_text())["groups"][
        "all"
    ]["projection"]
    assert abs(report[1]["acceptance"] - primary["acceptance"]) < 1e-12
    assert abs(report[1]["success"] - primary["success"]) < 1e-12
    (OUT / "exp31_sensitivity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
