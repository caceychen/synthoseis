"""Pydantic v2 schema for synthoseis recipe YAML files.

Ported from geocrawler-datagenerator ``datagenerator/recipe/schema.py``
(Cacey Chen, commit 37d55cd, 2026-05-14). Changes on port:

* reference RPMs map to synthoseis configs (``example`` ->
  ``config/example.json``); geocrawler's WATM/EGOM/... configs do not exist here;
* ``seed`` must be >= 0 (``numpy.random.SeedSequence`` rejects negatives);
* ``cube_shape`` must be three positive integers;
* an explicit noise range must be ``[low, mode, high]`` (the pipeline draws
  the S/N from a triangular distribution, so a single value cannot run).
"""
from __future__ import annotations

from typing import Literal

import pydantic


class AngleSpec(pydantic.BaseModel):
    """Angle specification — either explicit list or count/increment/start triple."""
    model_config = pydantic.ConfigDict(extra="forbid")

    # Explicit list form: angles: {explicit: [5, 10, 15, 20]}
    explicit: list[int] | None = None
    # Count form: {count: 10, increment: 4, start: 3}
    count: int | None = None
    increment: int | None = None
    start: int = 5

    @pydantic.model_validator(mode="after")
    def _validate(self):
        if self.explicit is not None:
            return self
        if self.count is not None and self.increment is not None:
            return self
        raise ValueError(
            "AngleSpec: provide either 'explicit' list or 'count'+'increment'[+'start']"
        )

    def to_list(self) -> list[int]:
        if self.explicit is not None:
            return list(self.explicit)
        return [self.start + i * self.increment for i in range(self.count)]


class NoiseSpec(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")
    level: Literal["low", "medium", "high"] | None = None
    signal_to_noise_ratio_db: list[float] | float | None = None

    @pydantic.model_validator(mode="after")
    def _validate(self):
        if self.level is None and self.signal_to_noise_ratio_db is None:
            raise ValueError("NoiseSpec: provide 'level' or 'signal_to_noise_ratio_db'")
        snr = self.signal_to_noise_ratio_db
        if snr is not None:
            values = [snr] if isinstance(snr, (int, float)) else list(snr)
            if len(values) != 3 or not values[0] <= values[1] <= values[2] or values[0] >= values[2]:
                raise ValueError(
                    "NoiseSpec: signal_to_noise_ratio_db must be [low, mode, high] with "
                    "low <= mode <= high and low < high (S/N is drawn from a triangular "
                    f"distribution); got {snr!r}"
                )
        return self


class FluidMix(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")
    brine: float = 1.0
    oil: float = 0.0
    gas: float = 0.0

    @pydantic.model_validator(mode="after")
    def _fluid_sum(self):
        total = self.brine + self.oil + self.gas
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"FluidMix fractions must sum to 1.0; got {total:.4f}")
        return self


class AVOMix(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")
    # AVO class keys: "I", "IIp", "II", "III", "IV"
    I: float = 0.0  # noqa: E741 - AVO class name
    IIp: float = 0.0
    II: float = 0.0
    III: float = 0.0
    IV: float = 0.0

    @pydantic.model_validator(mode="after")
    def _class_sum(self):
        total = self.I + self.IIp + self.II + self.III + self.IV
        if total > 0 and abs(total - 1.0) > 1e-6:
            raise ValueError(f"AVOMix fractions must sum to 1.0; got {total:.4f}")
        return self

    def to_dict(self) -> dict[str, float]:
        return {k: v for k, v in self.model_dump().items() if v > 0}


# Named noise levels -> [low, mode, high] S/N in dB (geocrawler values).
_NOISE_DB_PRESETS: dict[str, list[float]] = {
    "low": [10.0, 15.0, 20.0],
    "medium": [5.0, 7.0, 9.0],
    "high": [2.0, 3.0, 5.0],
}

# Reference RPM name -> base config, relative to the repository root.
_REFERENCE_RPMS = {
    "example": "config/example.json",
}


class Recipe(pydantic.BaseModel):
    """Top-level recipe model."""
    model_config = pydantic.ConfigDict(extra="forbid")

    reference_rpm: str
    seed: pydantic.NonNegativeInt | None = None
    cube_shape: list[pydantic.PositiveInt] | None = pydantic.Field(default=None, min_length=3, max_length=3)

    # Angles: either a list OR an AngleSpec dict
    angles: list[int] | AngleSpec | None = None

    # Noise: either a named level string or a NoiseSpec dict
    noise: Literal["low", "medium", "high"] | NoiseSpec | None = "medium"

    fluid_distribution: FluidMix = pydantic.Field(default_factory=FluidMix)
    avo_distribution: AVOMix | None = None

    preview_mode: Literal["quick", "geometry"] = "quick"
    overrides: dict = pydantic.Field(default_factory=dict)

    @pydantic.field_validator("reference_rpm")
    @classmethod
    def _valid_rpm(cls, v):
        if v not in _REFERENCE_RPMS:
            available = ", ".join(sorted(_REFERENCE_RPMS))
            raise ValueError(f"Unknown reference_rpm '{v}'. Available: {available}")
        return v

    def angle_list(self) -> list[int]:
        if self.angles is None:
            return []
        if isinstance(self.angles, list):
            return list(self.angles)
        return self.angles.to_list()

    def noise_db_range(self) -> list[float]:
        noise = self.noise
        if isinstance(noise, str):
            return list(_NOISE_DB_PRESETS[noise])
        if noise is None:
            return list(_NOISE_DB_PRESETS["medium"])
        if noise.signal_to_noise_ratio_db is not None:
            return [float(x) for x in noise.signal_to_noise_ratio_db]
        return list(_NOISE_DB_PRESETS[noise.level])

    def config_path(self) -> str:
        return _REFERENCE_RPMS[self.reference_rpm]
