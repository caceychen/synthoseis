"""Public physical rock-property model (rockphysics/rpm_physical.py)."""
from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from rockphysics.rpm_physical import PhysicalParams, RPMPhysical, end_member

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "physical_rpm_reference.json"


def _rpm(**overrides):
    return RPMPhysical(SimpleNamespace(physical_rpm=overrides))


def test_matches_rust_physical_kernel():
    """Python port == Rust ``end_member_f64`` (fixture written by the Rust
    ignored test ``tests_physical::write_python_parity_fixture``)."""
    rows = json.loads(FIXTURE.read_text())["rows"]
    assert len(rows) == 144
    defaults = PhysicalParams()
    worst = 0.0
    for r in rows:
        params = PhysicalParams(water_depth_m=r["w"])
        lith = defaults.shale if r["lith"] == "shale" else defaults.sand
        got = end_member(lith, r["fluid"], np.array([r["z"]]), params)
        for name, value in zip(("rho", "vp", "vs", "phi"), got):
            worst = max(worst, abs(float(value[0]) - r[name]) / abs(r[name]))
    assert worst < 1e-9, worst


def test_one_rock_state_per_voxel():
    """rho, vp and vs come from one depth (z_rho), as in the Rust model, so a
    voxel is one Gassmann-consistent rock, not three."""
    rpm = _rpm()
    z1, z2, z3 = np.array([1000.0]), np.array([1500.0]), np.array([2500.0])
    mixed = rpm.calc_brine_sand_properties(z1, z2, z3)
    same = rpm.calc_brine_sand_properties(z1, z1, z1)
    assert (mixed.rho[0], mixed.vp[0], mixed.vs[0]) == (same.rho[0], same.vp[0], same.vs[0])


def test_unique_depth_evaluation_keeps_shape_and_values():
    rpm = _rpm()
    z = np.array([[2000.0, 1000.0], [2000.0, 3000.0]])
    rho = rpm.calc_gas_sand_rho(z)
    assert rho.shape == z.shape
    assert rho[0, 0] == rho[1, 0]
    assert rho[0, 1] == rpm.calc_gas_sand_rho(np.array([1000.0]))[0]


def test_apply_gassman_saturation_and_porosity_shift():
    rpm = _rpm()
    z = np.array([2000.0])
    base = rpm.calc_brine_sand_properties(z, z, z)
    rho, vp, vs, ai = rpm.apply_gassman(z, z, z, "brine")
    assert (rho[0], vp[0], vs[0]) == (base.rho[0], base.vp[0], base.vs[0])
    assert ai[0] == pytest.approx(rho[0] * vp[0])

    # more porosity -> softer and lighter sand
    rho_s, vp_s, _, _ = rpm.apply_gassman(z, z, z, "brine", porosity_shift=0.05)
    assert vp_s[0] < vp[0] and rho_s[0] < rho[0]

    # default gas saturation equals PhysicalParams.gas_saturation; low gas
    # saturation already drops Vp (the classic fizz-gas effect), density keeps falling
    g_default = rpm.apply_gassman(z, z, z, "gas")
    g_08 = rpm.apply_gassman(z, z, z, "gas", gas_saturation=0.8)
    g_01 = rpm.apply_gassman(z, z, z, "gas", gas_saturation=0.1)
    np.testing.assert_array_equal(g_default[1], g_08[1])
    assert g_01[1][0] < vp[0]
    assert g_08[0][0] < g_01[0][0] < rho[0]


def test_config_overrides_and_validation():
    rpm = _rpm(salinity=0.08, sand={"phi0": 0.45})
    assert rpm.params.salinity == 0.08 and rpm.params.sand.phi0 == 0.45
    with pytest.raises(ValueError, match="unknown physical_rpm key"):
        _rpm(salinty=0.08)
    with pytest.raises(ValueError, match="gas_saturation"):
        _rpm(gas_saturation=1.5)


def test_set_water_depth_changes_hydrocarbon_not_frame():
    rpm = _rpm()
    z = np.array([1500.0])
    shallow = rpm.calc_gas_sand_rho(z)
    rpm.set_water_depth(3000.0)
    deep = rpm.calc_gas_sand_rho(z)
    assert deep[0] > shallow[0]  # higher pore pressure -> denser gas


def test_selected_by_project_physical():
    from rockphysics.RockPropertyModels import select_rpm

    rpm = select_rpm(SimpleNamespace(project="physical", cube_shape=(1, 1, 1), digi=1))
    assert isinstance(rpm, RPMPhysical)
    trends = rpm.create_1d_trends(z=np.array([500.0, 2000.0]), store_in_hdf=False)
    assert trends["shale_vp"][1] == pytest.approx(3006.56, abs=0.1)  # spec target ~3000 m/s at 2 km


def test_bad_lithology_overrides_are_rejected():
    with pytest.raises(ValueError, match="sand.coord"):
        _rpm(sand={"coord": 0.0})
    with pytest.raises(ValueError, match="must be an object"):
        _rpm(sand=0.45)
