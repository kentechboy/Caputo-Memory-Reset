"""Prospective operational cost for one fixed evolved-history unit-input case.

This calibration-only experiment does not integrate trajectories, observe order
intervals, or establish a preparation-acceptance probability. It plans from the
same S000 reference/class as experiment 45. A separately specified high-accuracy
telemetry interface gates every preparation. Its characterization is an external
information cost, not inferred from averaging the acquisition sensor.

A single operational run makes one calibration attempt, then either declines or
requests R<=10000 accepted acquisitions, with at most A=20000 preparation attempts.
Write N<=R for the number actually accepted before completion or timeout. The
scalar cost is 1720+3*A+3*N. Each attempt clears after its T=.2 history and before
the telemetry gate, so A post-history clearing events are charged. Accepted
acquisitions add at most N*H normalized post-intervention model time, where
H=4*h+2*d is the selected horizon; this excludes unknown physical waiting time.
The 1000 independent simulated calibrations are repeated evaluations of that
predeclared protocol, not permission to retry until a favorable plan is obtained.

All scalar conversions, timing observations and intervention events retain their
own units. Source data are read-only. Use --output with a fresh directory.
"""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sys
import numpy as np
from scipy.special import gamma
from scipy.stats import chi2

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from solver.guaranteed_return import Bounds, sufficient_repetitions
from solver.finite_calibration import (
    noise_scale_upper,
    sensor_time_upper,
    uniform_timing_upper,
    jittered_allowance,
)

ROOT = CODE.parent
CASE = ROOT / "data/revision/exp45_cost_interface.json"
RECEIPT = ROOT / "data/reference/exp37_calibration_S000.json"
SEED = 2026120706
TRIALS = 1000
R_CAP, ATTEMPT_CAP = 10000, 20000
WIDTH = 0.10
ETA_OBS = 0.04
RISKS = dict(sigma=0.0025, sensor=0.0025, timing=0.0025)
N_BLANK = 300  # Three separate groups of independent zero-mean scalar readings.
N_STEP = 20
STEP_T = np.geomspace(2e-8, 2e-5, 40)
AMP_UPPER = 2.02e-3
N_TIMING = 50
CLOCK_RESOLUTION = 1e-9
PREHISTORY_DURATION = 0.2
SNAPSHOT_ERROR = 0.5e-6  # Total error specification, not quantization error alone.
HIDDEN = dict(sigma=1e-4, sensor_time=1e-6, step_amplitude=0.002, timing_support=2e-7)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_cost(nblank=N_BLANK, reads_per_mismatch_level=0):
    """Conversion counts never include unlike timing/initialization events."""
    if nblank < 1 or reads_per_mismatch_level < 0:
        raise ValueError("Positive blank count and nonnegative mismatch count required")
    return dict(
        blank_scalar_conversions=3 * nblank,
        sensor_step_scalar_conversions=N_STEP * (len(STEP_T) + 1),
        mismatch_scalar_conversions=2 * 20 * reads_per_mismatch_level,
        timing_observations=N_TIMING,
        sensor_step_starts=N_STEP,
        timing_trigger_events=N_TIMING,
        mismatch_preparation_resets=20 if reads_per_mismatch_level else 0,
    )


def preparation_gate(
    state_reading,
    sensor_reading,
    reference,
    restoration,
    mismatch,
    total_error=SNAPSHOT_ERROR,
):
    """Reference is a chosen numerical point, not an estimated unknown state.

    Two state and one sensor scalar readings each have supplied total absolute
    error <= total_error. C=(1,0) and b=0 are specified for this benchmark.
    Errors and gate decisions are independent of subsequent acquisition noise.
    """
    state = np.asarray(state_reading, float)
    reference = np.asarray(reference, float)
    if state.shape != (2,) or reference.shape != (2,) or total_error < 0:
        raise ValueError(
            "Two-state scalar-output benchmark and nonnegative errors required"
        )
    if not np.all(np.isfinite(state)) or not math.isfinite(sensor_reading):
        return False
    state_bound = np.linalg.norm(state - reference) + math.sqrt(2) * total_error
    mismatch_bound = abs(sensor_reading - state[0]) + 2 * total_error
    return bool(state_bound <= restoration and mismatch_bound <= mismatch)


def cap_status(required):
    if required is None:
        return "no_eligible_lag"
    if required < 1:
        raise ValueError("Positive sufficient count required")
    return "acquisition_cap_refusal" if required > R_CAP else "selected_plan"


def realized_cost(attempts, accepted, *, measured_calibration=True):
    """Cost once an operational run stops; accepted is N and need not equal target R.

    The caller must separately classify incomplete preparation as timeout and
    issue no interval. Each accepted attempt has three fresh output conversions;
    its initial output is not reused from the independent telemetry gate.
    """
    if not (0 <= accepted <= R_CAP and accepted <= attempts <= ATTEMPT_CAP):
        raise ValueError("Counts violate the declared caps or accepted<=attempted")
    cal = (
        calibration_cost()
        if measured_calibration
        else {k: 0 for k in calibration_cost()}
    )
    prep = 3 * attempts
    output = 3 * accepted
    scalar = (
        cal["blank_scalar_conversions"]
        + cal["sensor_step_scalar_conversions"]
        + cal["mismatch_scalar_conversions"]
        + prep
        + output
    )
    return dict(
        **cal,
        preparation_attempts=attempts,
        prehistory_empty_initializations=attempts,
        posthistory_memory_clearing_events=attempts,
        recreated_prehistory_normalized_time=PREHISTORY_DURATION * attempts,
        preparation_scalar_conversions=prep,
        accepted_acquisitions=accepted,
        acquisition_scalar_conversions=output,
        total_scalar_conversions=scalar,
    )


def design_timed(case, tau, jitter, eta=ETA_OBS):
    """Predeclared radii and lag menu; horizon 4h+2d encloses shifted samples.

    This is the cost-study timing extension to exp45's synchronized H=4h menu.
    It recomputes the complete kernel/domain safeguard at the enlarged horizon.
    Tie rule: maximize delta_star, then smaller radius, then smaller lag.
    """
    if not (math.isfinite(tau) and tau > 0 and math.isfinite(jitter) and jitter >= 0):
        return None
    best = None
    for local in case["unit_input_bounds"]:
        for h in sorted(case["lags"]):
            b = Bounds(
                tuple(case["prior"]),
                local["M"],
                local["L"],
                local["a0"],
                local["c"],
                radius=local["radius"],
                horizon=4 * h + 2 * jitter,
                restoration=case["restoration"],
                M_pre=case["M_pre"],
                retained=0.0,
                sensor_time=tau,
                sensor_mismatch=case["sensor_mismatch"],
                rate_min=case["rate_min"],
                rate_max=case["rate_max"],
                modes=case["modes"],
            )
            try:
                eps, details = jittered_allowance([h], b, jitter)
            except ValueError:
                continue
            e = float(eps[0])
            if not math.isfinite(e) or not 0 <= e < 1:
                continue
            K = (1 + e) / (1 - e)
            q = K * K * 4 ** (-WIDTH)
            if q >= 1:
                continue
            b1 = (1 - e) * b.a0 * h ** b.prior[1] / gamma(1 + b.prior[1])
            b4 = b1 * 4 ** b.prior[1]
            delta = (
                (1 - q)
                * b1
                * b4
                / (2 * (b1 + b4 + math.sqrt((b4 - b1) ** 2 + 4 * q * b1 * b4)))
            )
            plan = dict(
                chosen=0,
                lag=float(h),
                radius=b.radius,
                horizon=b.horizon,
                epsilon=e,
                delta_limit=float(delta),
                chi2_quantile=float(chi2.ppf(1 - eta / 3, 1)),
                bounds=asdict(b),
                ball=details["ball"],
                eta=eta,
                timing_bound=float(jitter),
            )
            key = (delta, -b.radius, -h)
            if best is None or key > best[0]:
                best = (key, plan)
    return best[1] if best else None


def calibrate(rng):
    """Current finite-event limits, with no empirical mismatch-support inference."""
    sb = noise_scale_upper(
        HIDDEN["sigma"] * rng.normal(size=3 * N_BLANK), RISKS["sigma"]
    )
    step_noise = (
        HIDDEN["sigma"]
        / math.sqrt(N_STEP)
        * (rng.normal(size=len(STEP_T)) - rng.normal())
    )
    y = (
        HIDDEN["step_amplitude"] * (1 - np.exp(-STEP_T / HIDDEN["sensor_time"]))
        + step_noise
    )
    tb = sensor_time_upper(STEP_T, y, sb, N_STEP, AMP_UPPER, RISKS["sensor"])
    offsets = rng.uniform(-HIDDEN["timing_support"], HIDDEN["timing_support"], N_TIMING)
    jb = uniform_timing_upper(
        np.round(offsets / CLOCK_RESOLUTION) * CLOCK_RESOLUTION,
        CLOCK_RESOLUTION,
        RISKS["timing"],
    )
    return sb, tb, jb


def snapshot_evidence(case):
    source = json.loads(RECEIPT.read_text())["snapshot"]
    decisions = []
    for i, (x, q) in enumerate(zip(source["state"], source["sensor"])):
        decisions.append(
            dict(
                index=i,
                state=x,
                sensor=q,
                certified_state_radius=float(
                    np.linalg.norm(np.asarray(x) - case["reference"])
                    + math.sqrt(2) * SNAPSHOT_ERROR
                ),
                certified_sensor_mismatch=abs(q - x[0]) + 2 * SNAPSHOT_ERROR,
                gate_accept=preparation_gate(
                    x,
                    q,
                    case["reference"],
                    case["restoration"],
                    case["sensor_mismatch"],
                ),
            )
        )
    return dict(
        source=str(RECEIPT.relative_to(ROOT)),
        source_sha256=sha(RECEIPT),
        decisions=decisions,
        checked=len(decisions),
        accepted=sum(x["gate_accept"] for x in decisions),
        scope="Five archived readout checks only. No population acceptance probability, new acquisition completion or restoration-time bound is inferred.",
    )


def historical_context():
    source = ROOT / "data/revision_corrected/calibration"
    totals = json.loads((source / "exp42_finite_summary_all.json").read_text())
    rows = []
    for tag, t in totals.items():
        records = list(csv.DictReader((source / f"exp42_finite_{tag}.csv").open()))
        maxima = [int(r["max_R"]) for r in records if r["max_R"] not in ("", "None")]
        rows.append(
            dict(
                protocol=tag,
                trials=t["trials"],
                selected=t["cert"],
                blank_scalar_conversions=t["blank_readings"],
                sensor_step_scalar_conversions=t["step_readings"],
                mismatch_scalar_conversions=t["mismatch_readings"],
                timing_observations=t["timing_readings"],
                mismatch_preparation_resets=0 if tag.startswith("declared") else 20,
                max_requested_R=max(maxima) if maxima else None,
                scope="Earlier programmed-state calibration campaign; not the S000 cost experiment. Maximum of saved per-device maxima is valid; no trial quantiles reconstructed.",
            )
        )
    return rows


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE)
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh directory for exp46 files"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(
            "Choose a new output directory; archived outputs are not overwritten"
        )
    case = json.loads(args.case.read_text())
    out.mkdir(parents=True)
    protocol = dict(
        seed=SEED,
        calibration_trials=TRIALS,
        calibrations_per_operational_run=1,
        case_source=str(args.case.resolve()),
        case_sha256=sha(args.case),
        representative_case="First archived evolved-history receipt S000, chosen before new outcomes",
        reference_definition="Chosen numerical center exactly equal to the first recorded state snapshot; not the unknown true first state.",
        fixed_input=1.0,
        input_gain_interval=[0.99, 1.01],
        hidden_instrument=HIDDEN,
        target_width=WIDTH,
        calibration_risks=RISKS,
        acquisition_risk=ETA_OBS,
        joint_risk_bound=sum(RISKS.values()) + ETA_OBS,
        accepted_acquisition_cap=R_CAP,
        preparation_attempt_cap=ATTEMPT_CAP,
        prehistory_duration_per_attempt=PREHISTORY_DURATION,
        prehistory_cost_model="Every attempted preparation recreates an empty-history evolution for T=.2 before the intervention. Count its initialization and post-history clearing separately. This known normalized duration is not a physical wall-clock bound.",
        calibration_counts=calibration_cost(),
        step_times=STEP_T.tolist(),
        step_amplitude_upper=AMP_UPPER,
        timing_clock_resolution=CLOCK_RESOLUTION,
        telemetry_total_error_per_scalar=SNAPSHOT_ERROR,
        telemetry_model="Distinct high-accuracy two-state plus scalar-sensor interface; bounded total error, not Gaussian acquisition readings or their average. Characterization externally supplied and not costed.",
        preparation_policy="Certify each accepted block with three independent telemetry scalar conversions; no reuse as acquired q(0). If fewer than R accepted by attempt cap, refuse with preparation timeout.",
        statistical_contract="Let D mean a budget-feasible plan AND completion of its preparation schedule, and G mean a covering returned interval of target width. P(D and not G)<=0.0475. No conditional-on-selection coverage or guaranteed preparation completion is claimed.",
        external_unquantified_costs=[
            "telemetry error characterization",
            "nonlinear and memory class validation",
            "actuator gain characterization",
            "state restoration and history generation time",
            "sensor equilibrium/settling time",
            "physical memory-clearing/reset duration",
        ],
        source_sha256={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__),
                CODE / "solver/finite_calibration.py",
                CODE / "solver/guaranteed_return.py",
            ]
        },
    )
    (out / "exp46_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    # Save protocol before any calibration outcomes are generated.
    known = design_timed(
        case, HIDDEN["sensor_time"], HIDDEN["timing_support"], eta=0.05
    )
    known_R = sufficient_repetitions(HIDDEN["sigma"], known) if known else None
    rng = np.random.default_rng(SEED)
    rows = []
    for i in range(TRIALS):
        sb, tb, jb = calibrate(rng)
        plan = design_timed(case, tb, jb)
        R = sufficient_repetitions(sb, plan) if plan else None
        status = cap_status(R)
        rows.append(
            dict(
                trial=i,
                sigma_upper=sb,
                sensor_time_upper=tb if math.isfinite(tb) else None,
                timing_upper=jb,
                sigma_limit_valid=sb >= HIDDEN["sigma"],
                sensor_limit_valid=tb >= HIDDEN["sensor_time"],
                timing_limit_valid=jb >= HIDDEN["timing_support"],
                all_calibration_valid=sb >= HIDDEN["sigma"]
                and tb >= HIDDEN["sensor_time"]
                and jb >= HIDDEN["timing_support"],
                status=status,
                requested_R=R,
                lag=plan and plan["lag"],
                radius=plan and plan["radius"],
                horizon=plan and plan["horizon"],
                epsilon=plan and plan["epsilon"],
                prospective_max_scalar_conversions=(
                    1720 + 3 * ATTEMPT_CAP + 3 * R
                    if status == "selected_plan"
                    else 1720
                ),
            )
        )
    write_csv(out / "exp46_calibration_trials.csv", rows)
    selected = [r for r in rows if r["status"] == "selected_plan"]
    counts = [r["requested_R"] for r in selected]
    eligible = [r["requested_R"] for r in rows if r["requested_R"] is not None]
    summary = dict(
        calibration_trials=TRIALS,
        selected_plans=len(selected),
        no_eligible_lag=sum(r["status"] == "no_eligible_lag" for r in rows),
        acquisition_cap_refusals=sum(
            r["status"] == "acquisition_cap_refusal" for r in rows
        ),
        all_calibration_valid=sum(r["all_calibration_valid"] for r in rows),
        selected_R_quantiles=(
            dict(
                zip(
                    ["min", "q25", "median", "q75", "max"],
                    np.quantile(counts, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                )
            )
            if counts
            else None
        ),
        maximum_uncapped_requested_R=max(eligible) if eligible else None,
        known_limit_design=known,
        known_limit_R=known_R,
        known_limit_status=cap_status(known_R),
        operational_maximum_cost=realized_cost(ATTEMPT_CAP, R_CAP),
        archived_snapshot_checks=snapshot_evidence(case),
        preparation_rejection_probability="Not bounded; five receipt checks are not a population model.",
        preparation_timeout_frequency="Not simulated or estimated.",
        interval_coverage_or_completion="No acquisition trajectories or intervals generated in this calibration-only study.",
        amortization="No division by future batches: the reported example pays full calibration for one operational run. Reuse requires stationary calibration and separate multi-run risk accounting.",
    )
    (out / "exp46_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    write_csv(out / "exp46_historical_context.csv", historical_context())
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "calibration_trials",
                    "selected_plans",
                    "no_eligible_lag",
                    "acquisition_cap_refusals",
                    "selected_R_quantiles",
                    "maximum_uncapped_requested_R",
                    "known_limit_R",
                    "known_limit_status",
                ]
            },
            indent=2,
        )
    )
    print("Output", out)


if __name__ == "__main__":
    main()
