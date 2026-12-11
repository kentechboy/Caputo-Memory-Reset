"""Check the new stiff integrator against an exact constant-drive solution."""

import importlib.util
from pathlib import Path
import numpy as np


def test_constant_drive_with_inherited_modes_and_sensor(monkeypatch):
    p = Path(__file__).resolve().parents[2] / "code/experiments/36_shared_prehistory.py"
    spec = importlib.util.spec_from_file_location("shared_history", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    F = np.array([0.7, -0.2])
    monkeypatch.setattr(m.c, "field", lambda x, p: F)
    monkeypatch.setattr(m.c, "field_jac", lambda x, p: np.zeros((2, 2)))
    modes = 24
    tau = 1.3e-4
    rates, w = m.c.completed_rates(0.7, modes, 1e-4, 1e8)
    z0 = 0.04 * w[:, None] / rates[:, None] * np.array([0.5, -0.1])
    anchor = np.array([0.3, 0.2])
    x0 = anchor + z0.sum(axis=0)
    q0 = x0 + np.array([0.001, -0.002])
    times = np.r_[0.0, np.geomspace(1e-7, 0.01, 90)]
    x, q, _ = m.integrate(
        0.7, {}, tau, anchor, z0, q0, times, modes, rtol=2e-11, atol=2e-13
    )
    a = w[:, None] * F / rates[:, None] - z0
    er = np.exp(-times[:, None] * rates)
    es = np.exp(-times / tau)
    xe = x0 + (1 - er) @ a
    filtered = 1 - es[:, None] - (er - es[:, None]) / (1 - rates * tau)
    qe = x0 + es[:, None] * (q0 - x0) + filtered @ a
    assert np.max(abs(x - xe)) < 1e-8
    assert np.max(abs(q - qe)) < 1e-8
