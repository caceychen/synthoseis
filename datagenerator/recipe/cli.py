"""``main.py --recipe`` workflow: load, resolve, print the plan, confirm, run.

Ported from geocrawler-datagenerator ``datagenerator/recipe/cli.py`` (Cacey
Chen, 37d55cd). Changes on port: runs go through ``main.run_builds`` (passed
in by ``main.main``, so there is no ``import main`` cycle and the RPM-factor
draws are exactly those of a ``-c`` run); the seed is passed as ``seed=``
(``-s`` on the command line wins over the recipe's ``seed``); the resolved
config is written to a temporary directory that is removed afterwards (it is
also recorded in every output store's ``synthoseis_run`` attrs); the
assume-yes environment variable is ``SYNTHOSEIS_ASSUME_YES``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

from .loader import load_recipe
from .preview import build_plan
from .resolver import resolve

ASSUME_YES_ENV = "SYNTHOSEIS_ASSUME_YES"


def confirm(prompt: str, assume_yes: bool = False) -> bool:
    """Ask for confirmation; True to proceed.

    Proceeds without asking when ``assume_yes`` is set, when stdin is not a
    terminal (batch jobs) or when ``SYNTHOSEIS_ASSUME_YES`` is 1/true/yes.
    """
    if assume_yes or not sys.stdin.isatty():
        return True
    if os.environ.get(ASSUME_YES_ENV, "").lower() in ("1", "true", "yes"):
        return True
    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes")


def run(args, run_builds) -> int:
    """Execute the recipe workflow for parsed ``main.py`` arguments. Returns an exit code.

    ``run_builds(config_file, num_runs, run_id, test_mode, seed)`` performs the
    actual model builds (``main.run_builds``).
    """
    recipe = load_recipe(args.recipe)
    plan = resolve(recipe)
    print(build_plan(plan))

    if args.preview_only:
        return 0

    if not confirm("\nProceed?", assume_yes=getattr(args, "yes", False)):
        print("Aborted.")
        return 1

    seed = args.seed if args.seed is not None else plan.seed
    with tempfile.TemporaryDirectory(prefix="synthoseis_recipe_") as tmp:
        config_file = os.path.join(tmp, "resolved_config.json")
        with open(config_file, "w", encoding="utf-8") as fh:
            json.dump(plan.config, fh, indent=2)
        run_builds(config_file, args.num_runs, args.run_id, args.test_mode, seed)
    return 0
