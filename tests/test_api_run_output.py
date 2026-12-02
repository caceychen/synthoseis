"""Run output capture: long lines without '\\n' (tqdm '\\r' progress) must not strand a run."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

import api.run_manager as rm
from tests.test_api_run_status import _fake_python, _launch, _write_config


@pytest.fixture()
def fake_exe(dash_db, tmp_path, monkeypatch):
    def install(body: str) -> None:
        monkeypatch.setattr(rm, "sys", SimpleNamespace(executable=_fake_python(tmp_path, body)))
    return install


def test_line_longer_than_64k_without_newline_completes(fake_exe, tmp_path):
    """Regression: readline() raised ValueError past its 64 KiB limit and the run stayed RUNNING."""
    fake_exe("head -c 200000 /dev/zero | tr '\\0' x\necho\necho done\n")
    _launch("long_line", _write_config(tmp_path, "long_line"))
    run = rm.get_run("long_line")
    assert run["status"] == "COMPLETE" and run["exit_code"] == 0
    lines = Path(run["log_path"]).read_text().splitlines()
    assert lines == ["x" * 200000, "done"]


def test_carriage_return_progress_is_split_into_lines(fake_exe, tmp_path):
    fake_exe(
        "i=0; while [ $i -lt 3000 ]; do printf '\\r%5d%%|##########|' $i; i=$((i+1)); done\n"
        "printf '\\r\\nTraceback (most recent call last):\\r\\nValueError: boom\\n' >&2\nexit 2\n"
    )
    _launch("tqdm1", _write_config(tmp_path, "tqdm1"))
    run = rm.get_run("tqdm1")
    assert run["status"] == "FAILED" and run["exit_code"] == 2
    assert "ValueError: boom" in run["error_tail"]
    lines = Path(run["log_path"]).read_text().splitlines()
    assert lines[0] == "    0%|##########|" and lines[2999] == " 2999%|##########|"
    assert lines[-1] == "ValueError: boom" and "" not in lines


class _Chunks:
    """Minimal StreamReader stand-in returning the given chunks from read()."""

    def __init__(self, chunks):
        self.chunks = list(chunks)

    async def read(self, n):
        return self.chunks.pop(0) if self.chunks else b""


async def _lines(chunks):
    return [line async for line in rm._iter_lines(_Chunks(chunks))]


@pytest.mark.parametrize(
    "chunks, expected",
    [
        ([b"a\nb\n"], [b"a", b"b"]),
        ([b"one\r", b"\ntwo\r", b"three", b"\n"], [b"one", b"two", b"three"]),  # \r\n split across reads
        ([b"\r10%\r20%\r30%"], [b"10%", b"20%", b"30%"]),
        ([b"tail without newline"], [b"tail without newline"]),
        ([b"x\r"], [b"x"]),
        ([b"\n\n\r\n"], []),
    ],
)
def test_iter_lines_splitting(chunks, expected):
    assert asyncio.run(_lines(chunks)) == expected


def test_iter_lines_caps_unbroken_output(monkeypatch):
    monkeypatch.setattr(rm, "MAX_LINE_BYTES", 10)
    out = asyncio.run(_lines([b"0123456789abcdefghijXYZ", b"\nok\n"]))
    assert out == [b"0123456789", b"abcdefghij", b"XYZ", b"ok"]


def test_capture_failure_still_drains_the_pipe(fake_exe, tmp_path, monkeypatch):
    """Whatever breaks in the capture, the pipe is read to EOF and the run finishes."""
    calls = {"n": 0}
    real = rm._LiveLog.append

    async def flaky(self, line):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("boom")
        await real(self, line)

    monkeypatch.setattr(rm._LiveLog, "append", flaky)
    fake_exe('i=0; while [ $i -lt 20000 ]; do echo "line $i"; i=$((i+1)); done\n')
    _launch("flaky", _write_config(tmp_path, "flaky"))
    run = rm.get_run("flaky")
    assert run["status"] == "COMPLETE"
