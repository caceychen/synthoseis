"""Resolve a Recipe onto a reference config, producing a runnable config dict.

Ported from geocrawler-datagenerator ``datagenerator/recipe/resolver.py``
(Cacey Chen, 37d55cd). Changes on port, all because synthoseis's pipeline
differs from geocrawler's:

* the seed is **not** written into the config (synthoseis takes it via
  ``main.py -s`` / ``build_model(seed=...)``); it is carried on the plan;
* ``avo_distribution`` is not applied: AVA target control needs recipe-driven
  rock physics that synthoseis does not have yet. Resolving warns instead of
  silently enabling an ``ava_control`` block nothing reads;
* ``fluid_distribution`` other than the default warns (closure fluids are drawn
  uniformly in synthoseis; geocrawler only applied it when the reference config
  had ``closure_fluid_weights``, which no synthoseis config has);
* ``preview_mode: geometry`` warns and falls back to the quick preview;
* overrides of keys absent from the reference config warn (the pipeline would
  silently ignore a misspelt key);
* the resolved config is checked for what the pipeline needs to run: at least
  three incident angles (near/mid/far scaling) and a [low, mode, high] S/N.
"""
from __future__ import annotations

import copy
import json
import pathlib
from dataclasses import dataclass, field

from .schema import Recipe

_REPO_ROOT = pathlib.Path(__file__).parents[2]

#: Keys a recipe sets itself; an override of these is reported, not rejected.
_RECIPE_MANAGED_KEYS = ("cube_shape", "incident_angles", "signal_to_noise_ratio_db")


@dataclass
class ResolvedPlan:
    """Output of resolve(): the merged config + metadata needed for preview and execution."""
    config: dict
    recipe: Recipe
    angle_list: list[int]
    noise_db_range: list[float]
    avo_enabled: bool
    seed: int | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "angle_list": self.angle_list,
            "noise_db_range": self.noise_db_range,
            "avo_enabled": self.avo_enabled,
            "reference_rpm": self.recipe.reference_rpm,
            "seed": self.seed,
            "warnings": self.warnings,
        }

    def to_text(self) -> str:
        cs = self.config.get("cube_shape")
        lines = [
            f"synthoseis recipe: (reference RPM: {self.recipe.reference_rpm})",
            "",
            f"Seed         : {self.seed if self.seed is not None else 'random (none given)'}",
            f"Angle plan   : {len(self.angle_list)} angles, "
            f"{min(self.angle_list)} deg -> {max(self.angle_list)} deg",
        ]
        if cs:
            lines.append(
                f"Cube shape   : {cs[0]} x {cs[1]} x {cs[2]}  "
                f"(~{cs[0] * cs[1] * cs[2] / 1e6:.1f}M voxels/angle)"
            )
        noise = self.recipe.noise
        if isinstance(noise, str):
            label = noise
        elif noise is None:
            label = "medium"
        elif noise.signal_to_noise_ratio_db is None:
            label = noise.level
        else:
            label = "custom"
        lines.append(
            f"Noise level  : {label}"
            f"  (S/N {min(self.noise_db_range):g}-{max(self.noise_db_range):g} dB)"
        )
        if self.warnings:
            lines.append("")
            for w in self.warnings:
                lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


def _deep_merge(base: dict, overlay: dict, warns: list[str], reference_keys, prefix="") -> dict:
    for k, v in overlay.items():
        path = f"{prefix}{k}"
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v, warns, reference_keys=None, prefix=f"{path}.")
        else:
            if reference_keys is not None and k not in reference_keys:
                warns.append(
                    f"Override: '{path}' is not a key of the reference config "
                    "(misspelt? the pipeline ignores unknown keys)"
                )
            elif k in base and base[k] != v:
                warns.append(f"Override: '{path}' changed from {base[k]!r} to {v!r}")
            base[k] = v
    return base


def _check_runnable(cfg: dict) -> None:
    angles = cfg.get("incident_angles") or []
    if len(angles) < 3:
        raise ValueError(
            f"incident_angles must have at least 3 angles (near/mid/far scaling in the "
            f"pipeline); got {angles!r}"
        )
    snr = cfg.get("signal_to_noise_ratio_db")
    if not isinstance(snr, (list, tuple)) or len(snr) != 3 or not snr[0] <= snr[1] <= snr[2] or snr[0] >= snr[2]:
        raise ValueError(
            f"signal_to_noise_ratio_db must be [low, mode, high] with low < high; got {snr!r}"
        )


def resolve(recipe: Recipe, repo_root: str | pathlib.Path | None = None) -> ResolvedPlan:
    """Merge ``recipe`` onto its reference config and return a ResolvedPlan.

    Raises FileNotFoundError when the reference config is missing and
    ValueError when the merged config could not run.
    """
    root = pathlib.Path(repo_root) if repo_root else _REPO_ROOT
    config_path = root / recipe.config_path()
    if not config_path.exists():
        raise FileNotFoundError(f"Reference config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = copy.deepcopy(json.load(fh))
    reference_keys = set(cfg)

    warns: list[str] = []

    if recipe.cube_shape is not None:
        cfg["cube_shape"] = list(recipe.cube_shape)

    angle_list = recipe.angle_list()
    if angle_list:
        cfg["incident_angles"] = angle_list

    noise_db = recipe.noise_db_range()
    cfg["signal_to_noise_ratio_db"] = noise_db

    if recipe.avo_distribution is not None and recipe.avo_distribution.to_dict():
        warns.append(
            "avo_distribution is ignored: AVA target control (recipe-driven rock physics) "
            "is not available in synthoseis yet. Use overrides: {ava_labels: true} to "
            "write measured AVA labels instead."
        )

    fd = recipe.fluid_distribution
    if (fd.brine, fd.oil, fd.gas) != (1.0, 0.0, 0.0):
        warns.append(
            f"fluid_distribution (brine {fd.brine:g}, oil {fd.oil:g}, gas {fd.gas:g}) is "
            "ignored: synthoseis draws closure fluids uniformly and has no fluid-weight setting."
        )

    if recipe.preview_mode == "geometry":
        warns.append("preview_mode 'geometry' is not available in synthoseis; using the quick preview.")

    for key in _RECIPE_MANAGED_KEYS:
        if key in recipe.overrides:
            warns.append(f"Override of '{key}' replaces the value derived from the recipe.")
    _deep_merge(cfg, recipe.overrides, warns, reference_keys=reference_keys)

    _check_runnable(cfg)

    return ResolvedPlan(
        config=cfg,
        recipe=recipe,
        angle_list=list(cfg["incident_angles"]),
        noise_db_range=list(cfg["signal_to_noise_ratio_db"]),
        avo_enabled=False,
        seed=recipe.seed,
        warnings=warns,
    )
