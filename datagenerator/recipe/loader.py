"""Load and validate a recipe YAML file.

Ported unchanged in behaviour from geocrawler-datagenerator
``datagenerator/recipe/loader.py`` (Cacey Chen, 37d55cd).
"""
from __future__ import annotations

import pathlib

import yaml

from .schema import Recipe


def load_recipe(path: str | pathlib.Path) -> Recipe:
    """Load a recipe from a YAML file and return a validated Recipe object.

    Raises FileNotFoundError if the path does not exist, ValueError if the
    YAML is not a mapping, and pydantic.ValidationError for schema violations.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Recipe file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe YAML must be a mapping; got {type(raw).__name__}")
    return Recipe.model_validate(raw)
