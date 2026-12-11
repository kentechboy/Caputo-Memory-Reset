"""Compare sampling rules on the same observations and declared thresholds."""

from pathlib import Path
import csv
import json
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / "code"))
from solver.observation_window import (
    radius,
    select_lags,
    quotient,
    power_interval,
    wilson,
)
from project_paths import RESULTS_DIR as DATA, ensure_output_dirs

ensure_output_dirs()


def main():
    config = json.loads((DATA / "exp30_design.json").read_text())
    clean_data = np.load(DATA / "exp30_clean_responses.npz")
    raw = np.load(DATA / "exp30_trials.npz")
    raw_accepted = raw["accepted"]
    raw_estimates = raw["estimates"]
    with (DATA / "exp30_cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    rng = np.random.default_rng(config["seed"])
    n = config["draws"]
    R = config["repetitions"]
    split = 8
    times = clean_data["times"]
    indices = clean_data["indices"]
    lags = np.array(config["lags"])
    gains = np.array(config["channels"])
    attempts = 0
    raw_offset = 0
    names = [
        "resolution_only",
        "resolution_prior_filter",
        "first_resolved_in_prior",
        "calibrated_first_resolved",
        "calibrated_first_with_interval",
        "full_screen",
    ]
    totals = {name: dict(accepted=0, successes=0, errors=[]) for name in names}
    raw_groups = []
    condition_rows = []
    for case in cases:
        q = clean_data["responses"][int(case["case"])]
        alpha = float(case["alpha"])
        for jitter in (False, True):
            if jitter:
                offsets = rng.integers(0, 3, size=(n, R))
                triggers = rng.integers(0, 3, size=(n, R))
            else:
                offsets = np.full((n, R), 1)
                triggers = np.zeros((n, R), int)
            clean = q[offsets, triggers][..., None] * gains
            cal = dict(
                tau=float(case["tau"]),
                rate_min=float(case["rate_min"]),
                rate_max=float(case["rate_max"]),
                trigger_bound=float(case["trigger_bound"]) if jitter else 0,
                cleared_lower=float(case["cleared_lower"]),
                horizon=config["horizon"],
            )
            physical = lags >= 20 * max(cal["tau"], cal["trigger_bound"])
            physical &= lags * cal["rate_max"] >= 100
            physical &= 4 * lags * cal["rate_min"] <= 1e-5
            physical &= 4 * lags <= cal["horizon"]
            physical &= cal["cleared_lower"] >= 0.90
            for sigma in config["sigma"]:
                observations = clean + rng.normal(scale=sigma, size=clean.shape)
                attempts += n
                delta = radius(sigma, split, len(gains), len(times))
                selection = observations[:, :split].mean(axis=1)
                evaluation = observations[:, split:].mean(axis=1)
                block = selection[:, indices, :]
                d = block[:, :, 1:] - block[:, :, :1]
                slope = quotient(d[:, :, 0], d[:, :, 1])
                resolved = np.linalg.norm(d[:, :, 0], axis=-1) > 10 * delta
                valid = resolved & np.isfinite(slope)
                in_prior = valid & (slope >= 0.35) & (slope <= 0.95)

                def first(mask):
                    return np.where(mask.any(axis=1), mask.argmax(axis=1), -1)

                screened, blind, _ = select_lags(selection, indices, lags, delta, cal)
                selection_lo, selection_hi = power_interval(
                    d, delta, config["relative_scaling_allowance"]
                )
                selection_slopes = np.stack(
                    [
                        slope,
                        quotient(d[:, :, 1], d[:, :, 3]),
                        quotient(d[:, :, 0], d[:, :, 3]) / 2,
                    ],
                    axis=-1,
                )
                selection_domain = np.all(
                    np.isfinite(selection_slopes)
                    & (selection_slopes >= 0.35)
                    & (selection_slopes <= 0.95),
                    axis=-1,
                )
                stage1 = resolved & physical[None, :]
                stage2 = stage1 & selection_domain
                stage3 = stage2 & (np.ptp(selection_slopes, axis=-1) <= 0.04)
                stage4 = (
                    stage3
                    & np.isfinite(selection_lo)
                    & np.isfinite(selection_hi)
                    & (selection_lo <= selection_hi)
                    & ((selection_hi - selection_lo) <= 0.20)
                )
                assert np.array_equal(first(stage4), screened)
                accepted_columns = []
                success_columns = []
                reason_columns = []
                choices = dict(
                    resolution_only=blind,
                    resolution_prior_filter=blind,
                    first_resolved_in_prior=first(in_prior),
                    calibrated_first_resolved=first(in_prior & physical[None, :]),
                    calibrated_first_with_interval=first(in_prior & physical[None, :]),
                    full_screen=screened,
                )
                for name, chosen in choices.items():
                    picked = np.take_along_axis(
                        observations[:, split:],
                        indices[np.maximum(chosen, 0)][:, None, :, None],
                        axis=2,
                    )
                    avg_displacements = (picked[:, :, 1:] - picked[:, :, :1]).mean(
                        axis=1
                    )
                    estimate = quotient(
                        avg_displacements[:, 0], avg_displacements[:, 1]
                    )
                    accepted = (chosen >= 0) & np.isfinite(estimate)
                    if name != "resolution_only":
                        accepted &= (estimate >= 0.35) & (estimate <= 0.95)
                    if name in ("full_screen", "calibrated_first_with_interval"):
                        avg = picked.mean(axis=1)
                        disp = avg[:, 1:] - avg[:, :1]
                        lo, hi = power_interval(
                            disp, delta, config["relative_scaling_allowance"]
                        )
                        accepted &= (
                            np.isfinite(lo)
                            & np.isfinite(hi)
                            & (lo <= hi)
                            & ((hi - lo) <= 0.20)
                        )
                    error = np.abs(estimate - alpha)
                    success = accepted & (error <= config["absolute_error_score"])
                    if name in ("resolution_only", "full_screen"):
                        column = 4 if name == "resolution_only" else 0
                        assert np.array_equal(
                            accepted, raw_accepted[raw_offset : raw_offset + n, column]
                        )
                        assert np.array_equal(
                            estimate.astype(np.float32),
                            raw_estimates[raw_offset : raw_offset + n, column],
                            equal_nan=True,
                        )
                    total = totals[name]
                    total["accepted"] += int(accepted.sum())
                    total["successes"] += int(success.sum())
                    total["errors"].append(error[accepted])
                    reason = np.ones(n, dtype=np.int8)
                    if name in (
                        "calibrated_first_resolved",
                        "calibrated_first_with_interval",
                        "full_screen",
                    ):
                        if not physical.any():
                            reason[:] = 0
                        elif name == "full_screen":
                            reason[stage1.any(axis=1)] = 2
                            reason[stage2.any(axis=1)] = 3
                            reason[stage3.any(axis=1)] = 4
                        else:
                            reason[(resolved & physical[None, :]).any(axis=1)] = 2
                    elif name == "first_resolved_in_prior":
                        reason[valid.any(axis=1)] = 2
                    reason[chosen >= 0] = 5
                    reason[accepted & ~success] = 7
                    reason[success] = 6
                    accepted_columns.append(accepted)
                    success_columns.append(success)
                    reason_columns.append(reason)
                    condition_rows.append(
                        dict(
                            case=int(case["case"]),
                            alpha=alpha,
                            tau=float(case["tau"]),
                            profile=case["profile"],
                            band=case["band"],
                            jitter=jitter,
                            sigma=sigma,
                            method=name,
                            attempts=n,
                            eligible=bool(physical.any()),
                            accepted=int(accepted.sum()),
                            successes=int(success.sum()),
                            success_low=wilson(int(success.sum()), n)[0],
                            success_high=wilson(int(success.sum()), n)[1],
                        )
                    )
                raw_groups.append(
                    dict(
                        case=int(case["case"]),
                        jitter=jitter,
                        sigma=sigma,
                        accepted=np.stack(accepted_columns, axis=-1),
                        success=np.stack(success_columns, axis=-1),
                        reason=np.stack(reason_columns, axis=-1),
                        eligible=bool(physical.any()),
                    )
                )
                raw_offset += n
        if int(case["case"]) % 30 == 29:
            print("Completed configurations:", int(case["case"]) + 1, flush=True)
    report = {}
    for name, total in totals.items():
        errors = np.concatenate(total.pop("errors"))
        report[name] = dict(
            attempts=attempts,
            accepted=total["accepted"],
            successes=total["successes"],
            acceptance=total["accepted"] / attempts,
            success=total["successes"] / attempts,
            false_returns=(total["accepted"] - total["successes"]) / attempts,
            median=float(np.median(errors)),
            q90=float(np.quantile(errors, 0.9)),
        )
    output = dict(
        date="2026-10-05",
        kind="Same-information revision comparison with unchanged design and thresholds",
        same_latent_responses_seeded_noise_and_split=True,
        stored_baseline_and_full_screen_exactly_reproduced=True,
        observations_per_attempt=1008,
        results=report,
        caution="All grid rates are descriptive. Calibrated baseline enforces time scales, clearing, resolution and prior; it does not supply a deterministic response certificate. No thresholds were optimized using the true order.",
    )
    (DATA / "exp32_comparison_summary.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    with (DATA / "exp32_comparison_conditions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(condition_rows[0]))
        w.writeheader()
        w.writerows(condition_rows)
    reason_names = [
        "Predeclared ineligible",
        "Unresolved displacement",
        "Quotient or prior",
        "Slope disagreement",
        "Selection interval",
        "Evaluation rejected",
        "Accurate return",
        "Inaccurate return",
    ]
    all_accepted = np.concatenate([g["accepted"] for g in raw_groups])
    all_success = np.concatenate([g["success"] for g in raw_groups])
    all_reason = np.concatenate([g["reason"] for g in raw_groups])
    eligible = np.repeat([g["eligible"] for g in raw_groups], n)
    eligible_report = {}
    rejections = {}
    # Per-condition medians are not pooled; exact pooled primary errors above.
    for j, name in enumerate(names):
        take = eligible
        count = int(np.sum(all_accepted[take, j]))
        hits = int(np.sum(all_success[take, j]))
        eligible_report[name] = dict(
            attempts=int(take.sum()),
            accepted=count,
            successes=hits,
            acceptance=count / int(take.sum()),
            success=hits / int(take.sum()),
            false_returns=(count - hits) / int(take.sum()),
        )
        rejections[name] = {
            label: int(np.sum(all_reason[:, j] == k))
            for k, label in enumerate(reason_names)
        }
        assert sum(rejections[name].values()) == attempts
    # Each case/jitter/draw is a cluster: the three sigma outcomes share latent jitter.
    differences = []
    jfull = names.index("full_screen")
    for other in ("calibrated_first_resolved", "calibrated_first_with_interval"):
        jo = names.index(other)
        for subset in ("all", "eligible"):
            blocks = []
            for i in range(0, len(raw_groups), 3):
                group = raw_groups[i : i + 3]
                if subset == "eligible" and not group[0]["eligible"]:
                    continue
                score = np.stack(
                    [
                        g["success"][:, jfull].astype(float)
                        - g["success"][:, jo].astype(float)
                        for g in group
                    ]
                ).mean(axis=0)
                blocks.append(score)
            mean = float(np.mean([x.mean() for x in blocks]))
            se = float(np.sqrt(sum(x.var(ddof=1) / n for x in blocks)) / len(blocks))
            differences.append(
                dict(
                    comparison=f"full_screen minus {other}",
                    subset=subset,
                    difference=mean,
                    mc_standard_error=se,
                    low=mean - 1.95996398454 * se,
                    high=mean + 1.95996398454 * se,
                    clusters_per_stratum=n,
                    strata=len(blocks),
                )
            )
    output.update(
        eligible_results=eligible_report,
        rejection_counts=rejections,
        paired_success_differences=differences,
        reason_names=reason_names,
        uncertainty="Paired fixed-grid Monte Carlo intervals; strata are case/jitter and draw clusters share all three noise levels. They are not population-effect confidence intervals.",
    )
    (DATA / "exp32_comparison_summary.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    np.savez_compressed(
        DATA / "exp32_comparison_trials.npz",
        methods=np.array(names),
        accepted=all_accepted,
        success=all_success,
        reason=all_reason,
        eligible=eligible,
        case=np.repeat([g["case"] for g in raw_groups], n),
        jitter=np.repeat([g["jitter"] for g in raw_groups], n),
        sigma=np.repeat([g["sigma"] for g in raw_groups], n),
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
