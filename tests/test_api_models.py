"""``GET /api/models`` lists only RPM projects that ``select_rpm`` can run.

Before: the route listed every ``rockphysics/*.py`` stem (``abc``, ``example``,
``tagilsk_trends``); ``abc`` and ``tagilsk_trends`` make ``select_rpm`` call
``sys.exit(1)`` mid-run, and the real ``tagilsk`` project was missing.
"""
from __future__ import annotations

from api.previews.physics import supported_rpm_projects
from api.validation import validate_config


def test_models_match_select_rpm_projects(dash_client):
    resp = dash_client.get("/api/models")
    assert resp.status_code == 200
    models = resp.json()
    assert models == supported_rpm_projects()
    assert "example" in models
    assert "tagilsk" in models
    assert "abc" not in models
    assert "tagilsk_trends" not in models


def test_every_listed_model_passes_project_validation(dash_client, dash_valid_config):
    for name in dash_client.get("/api/models").json():
        result = validate_config({**dash_valid_config, "project": name})
        assert "project" not in result["errors"], (name, result["errors"])
