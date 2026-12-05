"""Unit tests for SDF primitives."""

import numpy as np
from src.physics_sanitizer.sdf import sdf_box, sdf_cylinder, sdf_sphere


def test_sdf_sphere():
    assert np.isclose(sdf_sphere(np.array([10.0, 0.0, 0.0]), radius=10.0)[0], 0.0)
    assert sdf_sphere(np.array([0.0, 0.0, 0.0]), radius=10.0)[0] < 0.0
    assert sdf_sphere(np.array([15.0, 0.0, 0.0]), radius=10.0)[0] > 0.0


def test_sdf_box():
    half_ext = np.array([10.0, 10.0, 10.0])
    assert sdf_box(np.array([0.0, 0.0, 0.0]), half_ext)[0] < 0.0
    assert np.isclose(sdf_box(np.array([10.0, 0.0, 0.0]), half_ext)[0], 0.0)
    assert sdf_box(np.array([20.0, 0.0, 0.0]), half_ext)[0] > 0.0


def test_sdf_cylinder():
    assert sdf_cylinder(np.array([0.0, 0.0, 0.0]), radius=10.0, half_height=10.0)[0] < 0.0
    assert sdf_cylinder(np.array([20.0, 0.0, 0.0]), radius=10.0, half_height=10.0)[0] > 0.0
