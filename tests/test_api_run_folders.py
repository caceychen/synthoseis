"""Run-folder lookup is exact: ids that are suffixes of other ids, or contain glob
metacharacters, never resolve to another run's ``seismic__<stamp>_<id>`` folder."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import api.run_manager as rm
from api.review import run_dir_for
from api.run_folders import find_run_dir, run_folder_regex


@pytest.fixture()
def proj(tmp_path: Path) -> Path:
    p = tmp_path / "proj"
    for name in (
        "seismic__0510_1200_my_test",   # suffix 'test' / 'my_test'
        "seismic__1201_2150_review_a",  # real name produced by the pipeline
        "seismic__20260517_legacy",     # legacy 8-digit stamp
        "seismic__0510_1200_a[b]",      # glob metacharacters in the id
        "seismic__0510_1200_ab",        # what the glob 'a[b]' would match
        "seismic__0510_1200_x_y_z",
    ):
        (p / name).mkdir(parents=True)
    return p


@pytest.mark.parametrize(
    "run_id, expected",
    [
        ("my_test", "seismic__0510_1200_my_test"),
        ("test", None),
        ("1200_my_test", None),
        ("review_a", "seismic__1201_2150_review_a"),
        ("a", None),
        ("legacy", "seismic__20260517_legacy"),
        ("a[b]", "seismic__0510_1200_a[b]"),
        ("ab", "seismic__0510_1200_ab"),
        ("*", None),
        ("z", None),
        ("y_z", None),
    ],
)
def test_find_run_dir_is_exact(proj, run_id, expected):
    found = find_run_dir(proj, run_id)
    assert (found.name if found else None) == expected


def test_regex_matches_real_pipeline_names():
    assert run_folder_regex("review_a").match("seismic__1201_2150_review_a")
    assert not run_folder_regex("a").match("seismic__1201_2150_review_a")


def test_find_run_dir_accepts_the_run_folder_itself(proj):
    d = proj / "seismic__0510_1200_my_test"
    assert find_run_dir(d, "my_test") == d


def test_folder_recorded_for_another_run_is_not_trusted(proj):
    """A DB row written by the old loose glob (run 'test' -> ..._my_test) resolves to None."""
    assert find_run_dir(proj / "seismic__0510_1200_my_test", "test") is None
    assert run_dir_for({"run_id": "test", "output_folder": str(proj / "seismic__0510_1200_my_test")}) is None


def test_find_run_dir_missing_base_is_none(tmp_path):
    assert find_run_dir(tmp_path / "nope", "x") is None


def test_newest_of_several_matching_folders_wins(proj):
    import os

    old, new = proj / "seismic__0101_0000_dup", proj / "seismic__0102_0000_dup"
    old.mkdir()
    new.mkdir()
    os.utime(old, (1, 1))
    assert find_run_dir(proj, "dup") == new


def test_run_dir_for_suffix_id_does_not_steal_folder(proj):
    assert run_dir_for({"run_id": "test", "output_folder": str(proj)}) is None
    assert run_dir_for({"run_id": "my_test", "output_folder": str(proj)}).name == "seismic__0510_1200_my_test"


def test_launch_run_records_only_its_own_folder(dash_db, tmp_path, monkeypatch, proj):
    """launch_run must not record ``seismic__0510_1200_my_test`` as the output of run ``test``."""
    from types import SimpleNamespace

    exe = tmp_path / "fake.sh"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    monkeypatch.setattr(rm, "sys", SimpleNamespace(executable=str(exe)))
    cfg = proj / "config_test.json"
    cfg.write_text(json.dumps({"project_folder": str(proj), "run_id": "test"}))
    rm.insert_run("test", cfg.read_text())
    asyncio.run(rm.launch_run("test", str(cfg), Path(__file__).parent.parent))
    assert rm.get_run("test")["output_folder"] == str(proj)  # project root fallback, not my_test
