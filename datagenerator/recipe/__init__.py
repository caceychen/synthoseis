"""Recipe entry point — short YAML files that resolve onto a reference config.

Ported from geocrawler-datagenerator (Cacey Chen, 37d55cd). Only imported
when ``main.py --recipe`` is used; the default ``-c`` path never loads it.
"""
from .loader import load_recipe
from .preview import build_plan
from .resolver import ResolvedPlan, resolve
from .schema import Recipe

__all__ = ["Recipe", "ResolvedPlan", "load_recipe", "resolve", "build_plan"]
