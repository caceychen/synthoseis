"""Small filesystem helpers that replace ``os.system`` shell-outs.

Building shell command lines from paths is fragile (spaces) and unsafe (a
work-folder name such as ``x; rm -rf ~`` would be executed). These helpers use
only ``os``/``pathlib``, so no shell is involved.
"""
from __future__ import annotations

import os
import stat

#: Mode historically applied with ``chmod -R 777`` to run output folders so a
#: shared project directory stays usable by every collaborator (and by the
#: service account that runs the dashboard). Kept as the default to preserve
#: behaviour; pass a tighter mode (e.g. ``0o775``) where that is acceptable.
SHARED_OUTPUT_MODE = 0o777


def chmod_recursive(path, mode: int = SHARED_OUTPUT_MODE) -> list[str]:
    """Equivalent of ``chmod -R <mode> path`` without a shell.

    Applies ``mode`` to ``path`` and everything below it. Like GNU ``chmod -R``,
    symbolic links met during traversal are neither followed nor modified.

    Never raises for per-path problems (missing path, not the owner, ...):
    ``chmod -R`` printed an error and carried on, so a permission tweak must not
    abort a pipeline whose outputs are already written.

    Returns
    -------
    list[str]
        Paths that could not be changed (empty on full success).
    """
    failed: list[str] = []

    def _apply(p: str) -> None:
        try:
            if os.path.islink(p):
                return
            os.chmod(p, mode)
        except OSError:
            failed.append(p)

    path = os.fspath(path)
    if not os.path.lexists(path):
        return [path]
    if os.path.islink(path):
        # chmod -R on a symlink given on the command line follows it
        path = os.path.realpath(path)
    _apply(path)
    if os.path.isdir(path):
        for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
            for name in dirnames + filenames:
                _apply(os.path.join(dirpath, name))
    return failed


def mode_of(path) -> int:
    """Permission bits of ``path`` (helper for tests / logging)."""
    return stat.S_IMODE(os.stat(path).st_mode)
