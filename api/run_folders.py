"""Locating a run's output folder (``<project_folder>/seismic__<stamp>_<run_id>/``).

``Parameters.py`` names the folder ``seismic__{MMDD_HHMM}_{run_id}`` (legacy runs:
``seismic__{YYYYMMDD}_{run_id}``).  The run id may itself contain underscores, so a
glob such as ``seismic__*_<run_id>`` is ambiguous (``*`` matches ``0510_1200_my`` and run
``test`` would pick up ``seismic__0510_1200_my_test``) and treats ``[``/``*``/``?`` in
the id as wildcards.  Instead the directory is listed and every name is matched against
a regex anchored on the fixed-width datestamp with the run id escaped.
"""
from __future__ import annotations

import re
from pathlib import Path

#: Any run folder (run id captured in group 2).
RUN_FOLDER_RE = re.compile(r"^seismic__(\d{8}|\d{4}_\d{4})_(.+)$")


def run_folder_regex(run_id: str) -> re.Pattern[str]:
    """Regex matching exactly the output folder names of ``run_id``."""
    return re.compile(r"^seismic__(\d{8}|\d{4}_\d{4})_" + re.escape(run_id) + r"$")


def find_run_dir(base: str | Path, run_id: str) -> Path | None:
    """The newest ``seismic__<stamp>_<run_id>`` folder for ``run_id``, or ``None``.

    ``base`` is either the project folder or the run folder itself.  A recorded folder
    that belongs to a *different* run (possible with the old suffix glob) is not trusted:
    its parent project folder is searched instead.
    """
    base = Path(base).expanduser()
    rx = run_folder_regex(run_id)
    if rx.match(base.name) and base.is_dir():
        return base
    if RUN_FOLDER_RE.match(base.name):
        base = base.parent
    try:
        candidates = [p for p in base.iterdir() if rx.match(p.name) and p.is_dir()]
    except OSError:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.name))
