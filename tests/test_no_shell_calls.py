"""No shell-outs in the Python pipeline (``os.system`` replaced).

``chmod -R 777 <work_subfolder>`` and friends were built from path strings, so a
folder name with a space broke them and one with ``;`` could run arbitrary
commands. The replacements use ``os``/``shutil``/``subprocess`` with argument
lists.
"""
from __future__ import annotations

import ast
import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from datagenerator._fsutil import SHARED_OUTPUT_MODE, chmod_recursive, mode_of

REPO = pathlib.Path(__file__).resolve().parent.parent
PIPELINE_FILES = [
    REPO / "main.py",
    *sorted((REPO / "datagenerator").glob("*.py")),
    *sorted((REPO / "rockphysics").glob("*.py")),
]


# --------------------------------------------------------------------------- #
# Static guard: nobody reintroduces os.system / shell=True
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("path", PIPELINE_FILES, ids=lambda p: p.name)
def test_no_os_system_or_shell_true(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in {"system", "popen"}:
                assert not (
                    isinstance(func.value, ast.Name) and func.value.id == "os"
                ), f"{path.name}:{node.lineno} uses os.{func.attr}"
            for kw in node.keywords:
                assert not (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ), f"{path.name}:{node.lineno} uses shell=True"


# --------------------------------------------------------------------------- #
# chmod_recursive
# --------------------------------------------------------------------------- #


def _make_tree(root: pathlib.Path):
    (root / "geology").mkdir(parents=True)
    (root / "geology" / "a.bin").write_text("a")
    (root / "top.txt").write_text("t")
    for p in (root, root / "geology", root / "geology" / "a.bin", root / "top.txt"):
        os.chmod(p, 0o700 if p.is_dir() else 0o600)


def test_chmod_recursive_matches_chmod_R_777(tmp_path):
    root = tmp_path / "work"
    _make_tree(root)
    assert chmod_recursive(root) == []
    for p in (root, root / "geology", root / "geology" / "a.bin", root / "top.txt"):
        assert mode_of(p) == 0o777 == SHARED_OUTPUT_MODE


def test_chmod_recursive_custom_mode(tmp_path):
    root = tmp_path / "work"
    _make_tree(root)
    assert chmod_recursive(str(root), 0o775) == []
    assert mode_of(root / "geology" / "a.bin") == 0o775


def test_chmod_recursive_handles_spaces_and_shell_metacharacters(tmp_path):
    """The old f-string `chmod -R 777 {path}` broke on spaces and executed `;`."""
    evil = tmp_path / "run one; touch INJECTED #$(touch INJECTED2)"
    _make_tree(evil)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert chmod_recursive(evil) == []
    finally:
        os.chdir(cwd)
    assert mode_of(evil / "top.txt") == 0o777
    assert not (tmp_path / "INJECTED").exists()
    assert not (tmp_path / "INJECTED2").exists()


def test_chmod_recursive_does_not_follow_or_change_symlinks(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    os.chmod(outside, 0o600)
    outside_dir = tmp_path / "outdir"
    outside_dir.mkdir()
    (outside_dir / "f").write_text("y")
    os.chmod(outside_dir / "f", 0o600)

    root = tmp_path / "work"
    _make_tree(root)
    (root / "link_file").symlink_to(outside)
    (root / "link_dir").symlink_to(outside_dir)

    assert chmod_recursive(root) == []
    assert mode_of(outside) == 0o600  # target of a link met in traversal untouched
    assert mode_of(outside_dir / "f") == 0o600  # not descended into


def test_chmod_recursive_missing_path_reports_instead_of_raising(tmp_path):
    missing = tmp_path / "nope"
    assert chmod_recursive(missing) == [str(missing)]


def test_chmod_recursive_continues_after_a_failure(tmp_path, monkeypatch):
    root = tmp_path / "work"
    _make_tree(root)
    real = os.chmod
    bad = str(root / "top.txt")

    def flaky(path, mode, *a, **k):
        if str(path) == bad:
            raise PermissionError("not owner")
        return real(path, mode, *a, **k)

    monkeypatch.setattr(os, "chmod", flaky)
    assert chmod_recursive(root) == [bad]
    assert mode_of(root / "geology" / "a.bin") == 0o777  # others still done


# --------------------------------------------------------------------------- #
# Call sites
# --------------------------------------------------------------------------- #


def test_make_directories_uses_chmod_recursive_and_handles_odd_names(tmp_path, monkeypatch):
    from datagenerator.Parameters import Parameters

    monkeypatch.chdir(tmp_path)  # a shell-injected `touch PWNED` would land here
    work = tmp_path / "work folder; touch PWNED"
    stub = SimpleNamespace(
        sqldict={},
        project_folder=str(tmp_path / "proj"),
        work_subfolder=str(work),
        temp_folder=str(tmp_path / "temp"),
    )
    Parameters.make_directories(stub)
    assert work.is_dir()
    assert mode_of(work) == 0o777
    assert not (tmp_path / "PWNED").exists()


def test_main_imports_chmod_helper():
    import main

    assert main.chmod_recursive is chmod_recursive


def test_make_gif_from_screenshots_builds_argument_list_without_shell(tmp_path, monkeypatch):
    from datagenerator import util

    temp = tmp_path / "tmp dir; touch X"
    temp.mkdir()
    for i in (2, 0, 1):
        (temp / f"screenshot_D_{i:03d}.png").write_bytes(b"png")
    (temp / "screenshot_OTHER_000.png").write_bytes(b"png")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = str(tmp_path / "out dir" / "x.gif")
    assert util.make_gif_from_screenshots(str(temp), "D", out, 30) is True

    (cmd, kwargs), = calls
    assert isinstance(cmd, list) and not kwargs.get("shell")
    assert cmd[:3] == ["convert", "-delay", "30"]
    frames = [c for c in cmd if c.endswith(".png")]
    assert frames == [str(temp / f"screenshot_D_{i:03d}.png") for i in (0, 1, 2)]
    assert cmd[-5:] == ["-loop", "0", "-dispose", "previous", out]


def test_make_gif_missing_convert_or_failure_only_warns(tmp_path, monkeypatch, capsys):
    from datagenerator import util

    (tmp_path / "screenshot_D_000.png").write_bytes(b"png")

    def missing(cmd, **kw):
        raise FileNotFoundError("convert")

    monkeypatch.setattr(subprocess, "run", missing)
    assert util.make_gif_from_screenshots(str(tmp_path), "D", "o.gif", 5) is False
    assert "Could not run convert" in capsys.readouterr().out

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1))
    assert util.make_gif_from_screenshots(str(tmp_path), "D", "o.gif", 5) is False
    assert util.make_gif_from_screenshots(str(tmp_path / "empty"), "D", "o.gif", 5) is False


def test_run_fluvsim_uses_argument_lists(tmp_path, monkeypatch):
    """run_fluvsim shells out to gfortran and the compiled binary; check argv, no shell."""
    from datagenerator import fluvsim

    work = tmp_path / "flu vsim; touch Y"
    work.mkdir()
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(fluvsim, "create_fluvsim_params", lambda **kw: None)
    monkeypatch.setattr(fluvsim, "read_fluvsim_output", lambda *a, **k: "facies")
    cwd = os.getcwd()
    try:
        assert fluvsim.run_fluvsim(nx=2, ny=2, maxthickness=2, work_folder=str(work), quiet=False) == "facies"
    finally:
        os.chdir(cwd)

    assert (work / "fluvsim.f90").exists()  # copied with shutil, spaces and all
    assert (work / "output").is_dir()
    compile_cmd, _ = calls[0]
    assert compile_cmd == ["gfortran", str(work / "fluvsim.f90"), "-o", "./fluvsim.o"]
    run_cmd, run_kwargs = calls[1]
    assert run_cmd == ["./fluvsim.o"] and not run_kwargs.get("shell")
    assert (work / "fluvsim_output.txt").exists()
    assert not (tmp_path / "Y").exists()
