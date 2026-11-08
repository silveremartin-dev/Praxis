"""
Unit Tests for Web Object Physical Specs Resolver (`tests/ingestion/test_object_specs_resolver.py`).
"""

import pytest
from src.ingestion.object_specs_resolver import WebObjectPhysicalSpecsResolver, PhysicalObjectSpec


def test_resolver_catalog_lookups():
    resolver = WebObjectPhysicalSpecsResolver()

    # Query Master Lock No. 3
    spec_master = resolver.resolve_spec("LockPickingLawyer Master Lock No. 3 bypass")
    assert spec_master is not None
    assert spec_master.manufacturer == "Master Lock Company"
    assert spec_master.width_mm == 40.0
    assert spec_master.mass_grams == 185.0
    assert spec_master.min_coulomb_grip_force_n > 1.5

    # Query Abus 80TI/40
    spec_abus = resolver.resolve_spec("09_abus_shot2_spp_picking.mp4")
    assert spec_abus is not None
    assert "ABUS" in spec_abus.manufacturer
    assert spec_abus.width_mm == 40.0
    assert spec_abus.thickness_mm == 19.0
    assert spec_abus.mass_grams == 125.0

    # Query Drop Key Cylinder
    spec_drop = resolver.resolve_spec("01_LPL_DropKey_RRunwAI7N5Q")
    assert spec_drop is not None
    assert spec_drop.width_mm == 32.0
    assert spec_drop.mass_grams == 62.0


def test_resolver_validation_and_conformity():
    resolver = WebObjectPhysicalSpecsResolver()
    spec = resolver.resolve_spec("Master Lock No 3")
    assert spec is not None

    # Observed close to manufacturer specs
    obs_close = {"width": 39.0, "thickness": 18.5, "height": 41.0}
    report = resolver.validate_visual_dimensions(obs_close, spec, tolerance_ratio=0.15)
    assert report["is_physically_conformant"] is True
    assert report["conformity_score"] > 90.0

    # Gross mismatch
    obs_wrong = {"width": 100.0, "thickness": 50.0, "height": 90.0}
    report_bad = resolver.validate_visual_dimensions(obs_wrong, spec, tolerance_ratio=0.20)
    assert report_bad["is_physically_conformant"] is False
