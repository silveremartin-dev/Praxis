"""
Unit tests for Automated Physical Specification Grounding (`src/dynamics/web_physical_grounding.py`).
"""

from src.dynamics.web_physical_grounding import PhysicalSpecResolver


def test_distinct_manufacturer_specs_resolved():
    resolver = PhysicalSpecResolver(allow_web_lookup=False)

    s_lock = resolver.resolve("Master Lock No. 3 Padlock")
    s_abus = resolver.resolve("Abus 80TI/40")
    s_drop = resolver.resolve("yt_RRunwAI7N5Q_shot2_36s_73s")
    s_ps5 = resolver.resolve("yt_6K_jcXrtrx8_shot1_25s_45s")

    assert s_lock.mass_g == 195.0
    assert s_abus.mass_g == 175.0
    assert s_drop.mass_g == 47.0
    assert s_ps5.mass_g == 280.0
    assert s_ps5.dims_mm == (160.0, 66.0, 106.0)
    # Distinct masses, never clamped identical constants
    assert len({s_lock.mass_g, s_abus.mass_g, s_drop.mass_g, s_ps5.mass_g}) == 4


def test_unknown_object_volumetric_density_estimate():
    resolver = PhysicalSpecResolver(allow_web_lookup=False)
    small = resolver.resolve("Unseen Small Widget", visual_dims_mm=[30.0, 30.0, 40.0])
    large = resolver.resolve("Unseen Large Container", visual_dims_mm=[120.0, 100.0, 180.0])

    assert small.source == "volumetric_density_estimate"
    assert large.source == "volumetric_density_estimate"
    assert large.mass_g > small.mass_g * 5.0
    assert small.volumetric_mass_estimate_g() > 0.0
