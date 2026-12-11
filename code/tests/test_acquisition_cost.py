"""Resource caps and independently certified preparation for experiment 46."""

from pathlib import Path
import importlib.util
import itertools
import json
import numpy as np

p = Path(__file__).resolve().parents[2] / "code/experiments/46_acquisition_cost.py"
spec = importlib.util.spec_from_file_location("acquisition_cost", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_operational_budget_counts_like_units_only():
    cost = m.realized_cost(20000, 10000)
    assert cost["total_scalar_conversions"] == 91720
    assert cost["preparation_scalar_conversions"] == 60000
    assert cost["acquisition_scalar_conversions"] == 30000
    assert cost["timing_observations"] == 50
    assert cost["sensor_step_starts"] == 20
    assert cost["timing_trigger_events"] == 50
    assert cost["prehistory_empty_initializations"] == 20000
    assert cost["posthistory_memory_clearing_events"] == 20000
    assert cost["recreated_prehistory_normalized_time"] == 4000
    assert (
        m.calibration_cost(reads_per_mismatch_level=1000000)[
            "mismatch_scalar_conversions"
        ]
        == 40000000
    )
    assert (
        m.calibration_cost(reads_per_mismatch_level=1000000)[
            "mismatch_preparation_resets"
        ]
        == 20
    )


def test_cost_cap_refuses_instead_of_truncating_required_repetitions():
    assert m.cap_status(None) == "no_eligible_lag"
    assert m.cap_status(10000) == "selected_plan"
    assert m.cap_status(10001) == "acquisition_cap_refusal"
    # A preparation timeout incurs actual work but supplies no completion claim.
    cost = m.realized_cost(20000, 170)
    assert cost["accepted_acquisitions"] == 170
    assert cost["total_scalar_conversions"] == 62230


def test_accepted_gate_implies_true_state_and_mismatch_bounds_at_error_corners():
    ref = np.array([0.773281, 0.212782])
    ex = 0.0002
    mb = 2e-6 + 3e-15
    err = m.SNAPSHOT_ERROR
    # Readouts at and inside the gate's limiting region; actual states and
    # sensor level vary independently over every corner of their error box.
    reads = [ref, ref + np.array([0.000198, 0]), ref + np.array([0, 0.000198])]
    for read in reads:
        for measured_diff in [-1e-6, 0, 1e-6]:
            q = read[0] + measured_diff
            assert m.preparation_gate(read, q, ref, ex, mb)
            for signs in itertools.product([-1, 1], repeat=3):
                true = read - err * np.array(signs[:2])
                true_q = q - err * signs[2]
                assert np.linalg.norm(true - ref) <= ex
                assert abs(true_q - true[0]) <= mb
    assert not m.preparation_gate(ref + [0.000201, 0], ref[0], ref, ex, mb)
    assert not m.preparation_gate(ref, ref[0] + 2e-6, ref, ex, mb)


def test_fixed_case_timing_design_encloses_actual_observation_times():
    case = json.loads(m.CASE.read_text())
    d = 2e-7
    plan = m.design_timed(case, 1e-6, d)
    assert plan is not None
    assert plan["lag"] - d > 0
    assert 4 * plan["lag"] + d < plan["horizon"]
    assert plan["ball"] < plan["radius"]
    assert plan["epsilon"] < np.tanh(m.WIDTH * np.log(4) / 4)
