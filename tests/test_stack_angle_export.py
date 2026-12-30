"""Angle stacks are written under the angle they hold, also with the 0/45 degree QC channels."""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from datagenerator.Seismic import SeismicVolume


def _volume(tmp_path, incident, qc):
    v = object.__new__(SeismicVolume)
    v.cfg = SimpleNamespace(
        incident_angles=tuple(incident), model_qc_volumes=qc, work_subfolder=str(tmp_path), date_stamp="0101_0000",
        digi=4, rpm_scaling_factors={"nearfactor": 1.0, "midfactor": 1.0, "farfactor": 1.0},
    )
    v.angles = tuple(sorted(set((0,) + v.cfg.incident_angles + (45,)))) if qc else v.cfg.incident_angles
    v.stack_idx = [v.angles.index(a) for a in v.cfg.incident_angles]
    return v


@pytest.mark.parametrize("incident, qc", [((7, 15, 24), True), ((7, 15, 24), False), ((24, 7, 15), True)])
def test_each_file_holds_its_own_angle(tmp_path, incident, qc):
    v = _volume(tmp_path, incident, qc)
    rng = np.random.default_rng(0)
    channels = {a: rng.standard_normal((4, 4, 32)) for a in v.angles}
    normed = v.write_final_cubes_to_disk(np.stack([channels[a] for a in v.angles]), "seismicCubes_RFC_")
    assert normed.shape[0] == len(incident)
    for ang in incident:
        out = xr.open_zarr(tmp_path / "seismic" / f"seismicCubes_RFC__{ang}_degrees_0101_0000.zarr")["amplitude"]
        assert out.attrs["angle_deg"] == ang
        corr = {a: abs(np.corrcoef(out.values.ravel(), c.ravel())[0, 1]) for a, c in channels.items()}
        assert max(corr, key=corr.get) == ang and corr[ang] > 0.999


def test_ava_final_channels_follow_self_angles(tmp_path):
    v = _volume(tmp_path, (24, 7, 15), qc=True)  # requested order differs from sorted self.angles
    final = np.stack([np.full((2, 2, 2), a, float) for a in v.cfg.incident_angles])
    idx = [i for i, a in enumerate(v.angles) if a in v.cfg.incident_angles]
    got = v._final_in_angle_order(final, idx)
    assert [g[0, 0, 0] for g in got] == [v.angles[i] for i in idx]
