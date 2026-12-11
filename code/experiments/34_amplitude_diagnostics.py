"""Post-selection amplitude diagnostics, separate from prior certification.

Assigned orders and clean responses are used here to score the stress study.
These checks do not enter its sampling decisions or the calibrated example.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import numpy as np
from scipy.special import gamma

from project_paths import RESULTS_DIR as DATA, ensure_output_dirs

ensure_output_dirs()


def main():
    with (DATA / "exp30_cases.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    raw = np.load(DATA / "exp30_trials.npz")
    accepted = raw["accepted"][:, 0]
    case_index = raw["case"]
    chosen = raw["selected"]
    nominal = accepted & (raw["jitter"] == 0)
    clean = np.load(DATA / "exp30_clean_responses.npz")
    indices = clean["indices"]
    responses = clean["responses"]
    groups = {}
    for caseid, case in enumerate(cases):
        take = np.flatnonzero(nominal & (case_index == caseid))
        if not len(take):
            continue
        alpha = float(case["alpha"])
        xstar = float(case["reset_state"])
        a = (1 - 0.8 * xstar - 0.2 * xstar**3) / gamma(1 + alpha)
        lag = 1e-4 * 2.0 ** chosen[take]
        block = indices[chosen[take]]
        q = responses[caseid, 1, 0]
        displacement = q[block[:, 1:]] - q[block[:, :1]]
        scaled = displacement / np.arange(1, 5)[None, :] ** alpha
        one_sign = np.all(scaled > 0, axis=1) | np.all(scaled < 0, axis=1)
        absolute = np.abs(scaled)
        minimum = (absolute.max(axis=1) - absolute.min(axis=1)) / (
            absolute.max(axis=1) + absolute.min(axis=1)
        )
        free = int(np.sum(one_sign & (minimum <= 0.03 + 1e-12)))
        relative = np.max(
            np.abs(
                displacement / (a * (lag[:, None] * np.arange(1, 5)[None, :]) ** alpha)
                - 1
            ),
            axis=1,
        )
        physical = int(np.sum(relative <= 0.03 + 1e-12))
        for key in ("all", case["profile"]):
            group = groups.setdefault(
                key,
                dict(
                    returned=0, adjustable_amplitude_holds=0, physical_amplitude_holds=0
                ),
            )
            group["returned"] += len(take)
            group["adjustable_amplitude_holds"] += free
            group["physical_amplitude_holds"] += physical
    output = dict(
        scope="Nominal returned stress trials only; retrospective diagnostic with assigned orders.",
        groups=groups,
        used_for_selection=False,
        interpretation="An existential power amplitude is weaker than a bound relative to the particular physical leading coefficient. Neither diagnostic supplies independent calibration.",
    )
    (DATA / "exp34_amplitude_diagnostics.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
