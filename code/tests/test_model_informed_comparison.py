"""Tests for numerical confidence-set inversion across the declared prior."""

from pathlib import Path
import importlib.util
import numpy as np
from scipy.interpolate import CubicSpline

p = Path(__file__).resolve().parents[2] / "code/experiments/38_parametric_comparison.py"
spec = importlib.util.spec_from_file_location("model_comparison", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_confidence_set_between_grid_points():
    grid = np.linspace(0.55, 0.85, 7)
    spline = CubicSpline(grid, np.c_[grid, 2 * grid])
    target = 0.67321
    sd = 1e-5
    y = np.array([target, 2 * target])
    result = m.confidence_components(y, sd, spline)
    half = sd * np.sqrt(m.THRESHOLD) / np.linalg.norm(m.W @ np.array([1.0, 2.0]))
    assert len(result) == 1
    assert np.max(np.abs(result[0] - np.array([target - half, target + half]))) < 1e-10


def test_disconnected_components_are_kept():
    grid = np.linspace(0.55, 0.85, 7)
    spline = CubicSpline(
        grid, np.c_[(grid - 0.65) * (grid - 0.75), np.zeros(len(grid))]
    )
    result = m.confidence_components(np.zeros(2), 1e-5, spline)
    assert len(result) == 2
    assert m.contains(result, 0.65) and m.contains(result, 0.75)
    assert not m.contains(result, 0.70)


def test_wrong_model_can_return_empty_set():
    grid = np.linspace(0.55, 0.85, 7)
    spline = CubicSpline(grid, np.c_[grid, 2 * grid])
    result = m.confidence_components(np.array([2.0, -2.0]), 0.001, spline)
    assert result == []
