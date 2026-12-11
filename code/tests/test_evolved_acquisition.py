import numpy as np
import pytest
from solver.evolved_acquisition import (
    field_box,
    prehistory_enclosure,
    quantize,
    calibrate,
    acquisition,
)

RR = {
    "U": [0.9, 0.94],
    "k": [0.08, 0.12],
    "nu": [0.15, 0.25],
    "b": [0.08, 0.12],
    "g": [0.08, 0.12],
    "lam": [0.12, 0.18],
}


def test_field_box_encloses_varied_signs_and_coefficients():
    rng = np.random.default_rng(3701)
    for center in ([0.4, 0.2], [0.7, 0.21], [-0.2, -0.1]):
        box = field_box(RR, center, 0.6)
        for _ in range(500):
            x = np.array(center) + rng.uniform(-0.6, 0.6, 2)
            p = {k: rng.uniform(*v) for k, v in RR.items()}
            f = [
                p["U"] - p["k"] * x[0] - p["nu"] * x[0] ** 3 + p["b"] * x[1],
                p["g"] * (x[0] - 0.4) - p["lam"] * (x[1] - 0.2),
            ]
            assert box["f1"][0] <= f[0] <= box["f1"][1]
            assert box["f2"][0] <= f[1] <= box["f2"][1]
            assert np.linalg.norm(f) <= box["M"]


def test_prehistory_first_exit_for_both_classes():
    for strength in [1, 2]:
        rr = {k: [x * (1 if k == "U" else strength) for x in v] for k, v in RR.items()}
        e = prehistory_enclosure(rr, (0.55, 0.85))
        assert 0 < e["first_exit_bound"] < 0.6


def test_snapshots_bound_actual_restoration_and_sensor_mismatch():
    rng = np.random.default_rng(3702)
    x = np.array([0.65, 0.21]) + rng.uniform(-0.0003, 0.0003, (5, 2))
    q = x[:, 0] + rng.uniform(-2e-6, 2e-6, 5)
    snap = dict(
        state=quantize(x, 1e-6).tolist(),
        sensor=quantize(q, 1e-6).tolist(),
        state_step=1e-6,
        sensor_step=1e-6,
    )
    b, c = calibrate(snap, RR, (0.55, 0.85), 0.002)
    assert np.max(np.linalg.norm(x - c["reference"], axis=1)) <= b.restoration
    assert np.max(abs(q - x[:, 0])) <= b.sensor_mismatch
    bp, cp = calibrate(snap, RR, (0.55, 0.85), 0.002, True)
    assert np.max(abs(quantize(x[:, 0], 1e-7) - x[:, 0])) <= bp.sensor_mismatch


def test_no_order_or_particular_coefficients_are_planner_arguments():
    import inspect

    args = set(inspect.signature(acquisition).parameters)
    assert not args.intersection(
        {"alpha", "true_order", "actual_params", "post_outputs"}
    )
    snap = dict(state=[[0.65, 0.21]], sensor=[0.65], state_step=1e-6, sensor_step=1e-6)
    with pytest.raises(ValueError):
        acquisition(snap, RR, (0.55, 0.85), [0.002, 0.001], 0.002)
    with pytest.raises(ValueError):
        quantize([np.nan], 1e-6)
