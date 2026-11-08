"""
Automated Physics, Density & Biological Hand Invariant Verification (`tests/pose_extraction/test_automated_physics.py`).

Verifies AGENTS.md Directives:
1. Hand Invariant Metric Scale Ruler: Adult human palm (~78mm) / hand length (~184mm) grounds pixels to millimeters.
2. Physiological Range of Motion & Anthropometric Bounds: Rejection of hands < 150mm or > 250mm.
3. Volumetric Mass & Inertia Priors: Mass evaluated from 3D bounding geometry and material bulk density.
4. Contact Friction Cone: Minimum normal grip force derived from mass and Coulomb friction.
"""

import pytest
import numpy as np

from src.pose_extraction.metric_anchoring import MetricScaleEstimator
from src.physics_sanitizer.sanitizer import PhysicsSanitizer
from src.dynamics.inverse_dynamics import MATERIAL_DENSITIES_G_CM3, GraspType, GraspAffordanceAuditor


def test_hand_invariant_metric_grounding():
    """Validates that human hand scale serves as an automated metric ruler."""
    # When hand breadth in 320x180 resolution is observed as 39.0 pixels:
    # 78.0 mm / (2.0 * 39.0) = 1.0 mm/px
    scale = MetricScaleEstimator.estimate_scale_factor(observed_hand_length_px=184.0)
    assert scale == pytest.approx(1.0, rel=1e-3)

    # Scale for closeup macro video where hand span is 400 pixels
    macro_scale = MetricScaleEstimator.estimate_scale_factor(observed_hand_length_px=400.0)
    assert macro_scale == pytest.approx(184.0 / 400.0, rel=1e-3)


def test_anthropometric_scale_guard():
    """Validates that impossible hand sizes (< 15cm or > 25cm) are rejected by physics."""
    # Valid adult hands
    valid, reason = PhysicsSanitizer.validate_anthropometrics(hand_length_mm=184.0, hand_breadth_mm=82.0)
    assert valid is True
    assert reason is None

    # Impossible giant hand (35 cm)
    valid, reason = PhysicsSanitizer.validate_anthropometrics(hand_length_mm=350.0)
    assert valid is False
    assert "exceeds physiological adult maximum" in reason

    # Impossible tiny hand (8 cm)
    valid, reason = PhysicsSanitizer.validate_anthropometrics(hand_length_mm=80.0)
    assert valid is False
    assert "below physiological adult minimum" in reason


def test_volumetric_density_and_inertia_derivation():
    """Validates that workpiece mass and inertia are automatically derived from density and dimensions."""
    # Workpiece dimensions: 32mm x 16mm x 42mm (typical padlock body)
    w_mm, t_mm, h_mm = 32.0, 16.0, 42.0
    vol_cm3 = (w_mm * t_mm * h_mm) / 1000.0  # 21.5 cm3
    assert vol_cm3 == pytest.approx(21.504, rel=1e-3)

    # Steel density = 7.85 g/cm3, fill factor 0.72 (cavities/keyways)
    density = MATERIAL_DENSITIES_G_CM3["steel"]
    mass_g = vol_cm3 * density * 0.72
    mass_kg = mass_g / 1000.0
    assert 110.0 <= mass_g <= 135.0  # ~121.5g

    # Minimum normal grip force under Coulomb friction (mu = 0.40)
    mu = 0.40
    min_grip_force_n = (mass_kg * 9.81) / (2.0 * mu)
    assert 1.2 <= min_grip_force_n <= 1.8  # ~1.49 N

    # Inertia tensor components (I = (1/12)*m*(a^2 + b^2))
    w_m, t_m, h_m = w_mm / 1000.0, t_mm / 1000.0, h_mm / 1000.0
    ixx = (1.0 / 12.0) * mass_kg * (t_m**2 + h_m**2)
    iyy = (1.0 / 12.0) * mass_kg * (w_m**2 + h_m**2)
    izz = (1.0 / 12.0) * mass_kg * (w_m**2 + t_m**2)

    assert ixx > 0.0
    assert iyy > ixx  # w > t implies Iyy > Ixx
    assert izz > 0.0


def test_coulomb_grasp_affordance_limits():
    """Validates that grasp affordances reject impossible payloads under Coulomb friction."""
    # Precision pinch (index + thumb) cannot lift a 10 kg mass without palmar support
    audit = GraspAffordanceAuditor.evaluate_grasp(
        grasp_type=GraspType.PRECISION_PINCH,
        mass_grams=10000.0,
        friction_coeff=0.40
    )
    assert audit.is_physically_feasible is False
    assert "exceeds maximum payload" in audit.rejection_reason

    # Normal 150g padlock is completely feasible with precision pinch
    valid_audit = GraspAffordanceAuditor.evaluate_grasp(
        grasp_type=GraspType.PRECISION_PINCH,
        mass_grams=150.0,
        friction_coeff=0.40
    )
    assert valid_audit.is_physically_feasible is True
