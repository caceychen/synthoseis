"""Config validation endpoint + reuse in POST /api/runs (api/validation.py)."""
from __future__ import annotations

import copy
from unittest.mock import AsyncMock

import pytest

from tests.conftest import DASH_VALID_CONFIG


def _validate(client, **overrides):
    cfg = copy.deepcopy(DASH_VALID_CONFIG)
    cfg.update(overrides)
    resp = client.post("/api/config/validate", json=cfg)
    assert resp.status_code == 200
    return resp.json()


def test_valid_config_is_valid(dash_client):
    out = _validate(dash_client)
    assert out["valid"] is True
    assert out["errors"] == {}


def test_max_faults_below_min_is_attributed_to_max_field(dash_client):
    out = _validate(dash_client, min_number_faults=5, max_number_faults=2)
    assert out["valid"] is False
    assert list(out["errors"]) == ["max_number_faults"]
    assert ">= min_number_faults" in out["errors"]["max_number_faults"]


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"cube_shape": [20, 300, 1250]}, "cube_shape.0"),
        ({"cube_shape": [300, 300, 100]}, "cube_shape.2"),
        ({"cube_shape": [300, 300, 9999]}, "cube_shape.2"),
        ({"digi": 20}, "digi"),
        ({"infill_factor": 0}, "infill_factor"),
        ({"incident_angles": [7, 95]}, "incident_angles.1"),
        ({"thickness_min": 12, "thickness_max": 12}, "thickness_max"),
        ({"sand_layer_fraction": {"min": 0.4, "max": 0.2}}, "sand_layer_fraction.max"),
        ({"sand_layer_fraction": {"min": 0.0, "max": 0.2}}, "sand_layer_fraction.min"),
        ({"seabed_min_depth": [50, 50]}, "seabed_min_depth.1"),
        ({"signal_to_noise_ratio_db": [10, 5, 15]}, "signal_to_noise_ratio_db.1"),
        ({"signal_to_noise_ratio_db": [5, 20, 15]}, "signal_to_noise_ratio_db.2"),
        ({"bandwidth_high": [60, 30]}, "bandwidth_high.1"),
        ({"project": "no_such_model"}, "project"),
    ],
)
def test_field_level_errors(dash_client, overrides, field):
    out = _validate(dash_client, **overrides)
    assert out["valid"] is False
    assert field in out["errors"], out["errors"]
    assert out["errors"][field]  # non-empty message


def test_type_errors_come_from_schema_and_do_not_crash_range_checks(dash_client):
    out = _validate(dash_client, digi="four", cube_shape=[1, 2])
    assert out["valid"] is False
    assert "digi" in out["errors"]
    assert "cube_shape" in out["errors"]


def test_missing_required_fields_are_reported_for_half_filled_form(dash_client):
    resp = dash_client.post("/api/config/validate", json={"project": "example"})
    out = resp.json()
    assert resp.status_code == 200
    assert out["valid"] is False
    assert out["errors"]["cube_shape"] == "Field required"
    assert "project" not in out["errors"]


def test_non_object_body_is_reported_not_500(dash_client):
    resp = dash_client.post("/api/config/validate", json=[1, 2, 3])
    assert resp.status_code == 200
    assert resp.json()["errors"] == {"_": "Config must be a JSON object"}


def test_equal_fault_counts_are_an_error(dash_client):
    """rng.integers(n, n) always raises in Parameters._fault_settings, so min == max can never run."""
    for n in (0, 3):
        eq = _validate(dash_client, min_number_faults=n, max_number_faults=n)
        assert eq["valid"] is False
        assert "greater than min_number_faults" in eq["errors"]["max_number_faults"]
        assert f"use max = {n + 1}" in eq["errors"]["max_number_faults"]
        assert "max_number_faults" not in eq["warnings"]


def test_launch_rejects_equal_fault_counts(dash_client, dash_valid_config):
    resp = dash_client.post("/api/runs", json={**dash_valid_config, "min_number_faults": 6, "max_number_faults": 6})
    assert resp.status_code == 422
    assert "max_number_faults" in resp.json()["fields"]


def test_equal_fault_counts_are_allowed_when_fault_count_comes_from_config(dash_client):
    """With ``fault_count_from_config`` the range is inclusive, so min == max is a fixed count.

    The "min == max" error exists because the legacy draw ``integers(min, max)`` raises; the
    opt-in flag does not use that draw (integration of fix/dashboard-hardening and
    feat/fault-count-config-flag).
    """
    for n in (2, 4, 8):
        out = _validate(dash_client, fault_count_from_config=True, min_number_faults=n, max_number_faults=n)
        assert out["valid"] is True, out
        assert out["errors"] == {}
        # The legacy "integers(5, max)" stair-case warning does not apply to the inclusive draw.
        assert "max_number_faults" not in out["warnings"]


def test_fault_count_flag_rules_are_attributed_to_the_fields(dash_client):
    low_max = _validate(dash_client, fault_count_from_config=True, min_number_faults=1, max_number_faults=1)
    assert low_max["valid"] is False
    assert list(low_max["errors"]) == ["max_number_faults"]
    assert ">= 2" in low_max["errors"]["max_number_faults"]
    assert "stair_case" in low_max["errors"]["max_number_faults"]

    zero_min = _validate(dash_client, fault_count_from_config=True, min_number_faults=0, max_number_faults=4)
    assert zero_min["valid"] is False
    assert list(zero_min["errors"]) == ["min_number_faults"]
    assert ">= 1" in zero_min["errors"]["min_number_faults"]

    ok = _validate(dash_client, fault_count_from_config=True, min_number_faults=1, max_number_faults=2)
    assert ok["valid"] is True


def test_legacy_fault_rules_unchanged_when_flag_false(dash_client):
    eq = _validate(dash_client, fault_count_from_config=False, min_number_faults=3, max_number_faults=3)
    assert eq["valid"] is False
    assert "greater than min_number_faults" in eq["errors"]["max_number_faults"]
    ok = _validate(dash_client, fault_count_from_config=False, min_number_faults=0, max_number_faults=1)
    assert "min_number_faults" not in ok["errors"]


def test_launch_fault_count_rules_with_flag(dash_client, dash_valid_config):
    """POST /api/runs (same validator) must agree with /api/config/validate."""
    bad = {**dash_valid_config, "fault_count_from_config": True, "min_number_faults": 1, "max_number_faults": 1}
    resp = dash_client.post("/api/runs", json=bad)
    assert resp.status_code == 422
    assert "max_number_faults" in resp.json()["fields"]
    legacy_eq = {**dash_valid_config, "min_number_faults": 6, "max_number_faults": 6}
    assert dash_client.post("/api/runs", json=legacy_eq).status_code == 422


def test_warnings_for_known_fault_count_failure_modes(dash_client):
    low = _validate(dash_client, min_number_faults=1, max_number_faults=4)
    assert low["valid"] is True
    assert "stair-case" in low["warnings"]["max_number_faults"]
    ok = _validate(dash_client, min_number_faults=1, max_number_faults=6)
    assert "max_number_faults" not in ok["warnings"]


def test_missing_work_folder_warns_about_silent_tmp_fallback(dash_client, tmp_path, monkeypatch):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # what TMPDIR=<tmp_path> gives
    out = _validate(dash_client, work_folder="/definitely/not/a/dir")
    assert out["valid"] is True
    assert str(tmp_path) in out["warnings"]["work_folder"]


def test_missing_work_folder_falls_back_to_tmpdir(tmp_path, monkeypatch):
    import tempfile

    from datagenerator.Parameters import Parameters
    from tests.test_reproducibility import _base_config

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    p = Parameters(_base_config(tmp_path, work_folder=str(tmp_path / "missing")), test_mode=50)
    p._read_user_params()
    assert p.work_folder == str(tmp_path)


def test_ranges_endpoint_describes_fields(dash_client):
    r = dash_client.get("/api/config/ranges").json()
    assert r["digi"] == {"min": 1, "max": 8}
    assert r["cube_shape"]["items"][2] == {"min": 200, "max": 5000}
    assert r["incident_angles"]["max_length"] == 5


def test_launch_rejects_out_of_range_with_fields_map(dash_client, dash_valid_config, monkeypatch):
    import api.run_manager as rm

    monkeypatch.setattr(rm, "launch_run", AsyncMock())
    bad = {**dash_valid_config, "min_number_faults": 5, "max_number_faults": 2, "digi": 20}
    resp = dash_client.post("/api/runs", json=bad)
    assert resp.status_code == 422
    body = resp.json()
    assert "max_number_faults" in body["fields"]
    assert "digi" in body["fields"]
    assert isinstance(body["detail"], list)  # FastAPI-compatible detail is preserved


def test_launch_accepts_valid_config_records_seed_and_returns_warnings(dash_client, dash_valid_config, monkeypatch):
    import json

    import api.run_manager as rm

    mock = AsyncMock()
    monkeypatch.setattr(rm, "launch_run", mock)
    cfg = {**dash_valid_config, "min_number_faults": 1, "max_number_faults": 4, "seed": 1234}
    resp = dash_client.post("/api/runs", json=cfg)
    assert resp.status_code == 200
    data = resp.json()
    assert data["seed"] == 1234
    assert "max_number_faults" in data["warnings"]
    stored = json.loads(rm.get_run(data["run_id"])["config_json"])
    assert stored["seed"] == 1234


def test_launch_draws_a_seed_when_none_given(dash_client, dash_valid_config, monkeypatch):
    import api.run_manager as rm

    monkeypatch.setattr(rm, "launch_run", AsyncMock())
    resp = dash_client.post("/api/runs", json=dash_valid_config)
    assert isinstance(resp.json()["seed"], int)


def test_other_422_responses_also_carry_fields_map(dash_client):
    resp = dash_client.post("/api/runs", json={"project": "x"})
    assert resp.status_code == 422
    assert resp.json()["fields"]["cube_shape"] == "Field required"


def test_work_folder_equal_to_project_folder_is_not_warned(tmp_path):
    """POST /api/runs creates project_folder before the run, so it is a valid work_folder."""
    from api.validation import validate_config

    folder = str(tmp_path / "not_yet_created")
    res = validate_config({"project_folder": folder, "work_folder": folder})
    assert "work_folder" not in res["warnings"]
    res = validate_config({"project_folder": str(tmp_path), "work_folder": folder})
    assert "work_folder" in res["warnings"]
