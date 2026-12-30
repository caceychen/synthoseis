"""SimulationConfig Pydantic v2 model for the Synthoseis simulation launcher."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


#: Allowed run ids.  The id ends up in file names (``config_<id>.json``, ``run_<id>.log``),
#: the output folder name (``seismic__<stamp>_<id>``), a Content-Disposition header and
#: URLs, so only a conservative character set is accepted (no ``/``, spaces, quotes, globs).
RUN_ID_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"
RUN_ID_RE = re.compile(RUN_ID_PATTERN)
RUN_ID_RULE = "1-64 characters: letters, digits, '.', '_' or '-'"


class SandFraction(BaseModel):
    min: float = Field(ge=0, le=1)
    max: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def min_lt_max(self) -> "SandFraction":
        if self.min >= self.max:
            raise ValueError("sand_layer_fraction min must be less than max")
        return self


class AngleGathers(BaseModel):
    """Opt-in pre-stack angle gathers; ranges are checked in api.validation."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    angle_min: float = 5
    angle_max: float = 45
    angle_step: float = 2


class SimulationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: str
    project_folder: str
    work_folder: str
    run_id: str | None = None
    # Optional RNG seed.  If omitted the API draws one so every dashboard run is
    # reproducible and its seed can be shown on the run summary.
    seed: int | None = Field(default=None, ge=0, lt=2**32)
    cube_shape: list[int] = Field(min_length=3, max_length=3)
    incident_angles: list[int] = Field(min_length=1, max_length=5)
    digi: int = Field(gt=0)
    infill_factor: int = Field(gt=0)
    initial_layer_stdev: list[float] = Field(min_length=2, max_length=2)
    thickness_min: int = Field(gt=0)
    thickness_max: int = Field(gt=0)
    seabed_min_depth: list[int] = Field(min_length=2, max_length=2)
    signal_to_noise_ratio_db: list[float] = Field(min_length=3, max_length=3)
    bandwidth_low: list[float] = Field(min_length=2, max_length=2)
    bandwidth_high: list[float] = Field(min_length=2, max_length=2)
    bandwidth_ord: int = Field(gt=0)
    dip_factor_max: float = Field(ge=0)
    min_number_faults: int = Field(ge=0)
    max_number_faults: int = Field(ge=0)
    fault_count_from_config: bool = False
    pad_samples: int = Field(ge=0)
    max_column_height: list[float] = Field(min_length=2, max_length=2)
    closure_types: list[Literal["simple", "faulted", "onlap"]] = Field(min_length=1)
    min_closure_voxels_simple: int = Field(gt=0)
    min_closure_voxels_faulted: int = Field(gt=0)
    min_closure_voxels_onlap: int = Field(gt=0)
    sand_layer_thickness: int = Field(gt=0)
    sand_layer_fraction: SandFraction

    extra_qc_plots: bool = True
    verbose: bool = True
    partial_voxels: bool = True
    variable_shale_ng: bool = False
    basin_floor_fans: bool = False
    include_channels: bool = False
    include_salt: bool = True
    write_to_hdf: bool = False
    broadband_qc_volume: bool = False
    model_qc_volumes: bool = True
    multiprocess_bp: bool = True
    model_store_in_memory: bool = False
    cleanup_intermediates: bool = True
    seed_global_numpy_rng: bool = False
    ava_labels: bool = False
    #: Opt-in AVA target control and "physical" RPM overrides; validated in
    #: depth by datagenerator.Parameters. Omitted from the run config when unset.
    zoeppritz_form: Literal["legacy", "exact"] = "exact"
    angle_gathers: AngleGathers | None = None
    #: True reproduces stack noise from before the degree/radian fix.
    legacy_noise_angle_weights: bool = False
    #: True reproduces the noise level from before the seabed-mask fix.
    legacy_noise_seabed: bool = False
    #: Each True restores behaviour from before the 30 Dec 2026 physics fixes.
    legacy_partial_voxel_lithology: bool = False
    legacy_histogram_normalization: bool = False
    legacy_water_shear: bool = False
    legacy_postcritical_real_part: bool = False
    legacy_depth_as_time: bool = False
    legacy_augmentation_seabed: bool = False
    ava_control: dict | None = None
    physical_rpm: dict | None = None

    @model_validator(mode="after")
    def thickness_ordering(self) -> "SimulationConfig":
        if self.thickness_min >= self.thickness_max:
            raise ValueError(
                "thickness_min must be strictly less than thickness_max"
            )
        return self

    @model_validator(mode="after")
    def faults_ordering(self) -> "SimulationConfig":
        if self.min_number_faults > self.max_number_faults:
            raise ValueError(
                "min_number_faults must be less than or equal to max_number_faults"
            )
        if self.fault_count_from_config and self.min_number_faults < 1:
            raise ValueError(
                "min_number_faults must be >= 1 when fault_count_from_config is true"
            )
        if self.fault_count_from_config and self.max_number_faults < 2:
            raise ValueError(
                "max_number_faults must be >= 2 when fault_count_from_config is true "
                "(the stair_case and horst_and_graben fault modes need at least 2 faults)"
            )
        return self

    @field_validator("run_id")
    @classmethod
    def safe_run_id(cls, v: str | None) -> str | None:
        if v is not None and not RUN_ID_RE.fullmatch(v):
            raise ValueError(f"run_id must be {RUN_ID_RULE} (got {v!r})")
        return v

    @field_validator("cube_shape")
    @classmethod
    def positive_dimensions(cls, v: list[int]) -> list[int]:
        if any(dim <= 0 for dim in v):
            raise ValueError("All cube_shape dimensions must be positive integers")
        return v

    def to_config_json(self) -> dict:
        """Serialise to the exact dict structure Parameters.__init__ expects."""
        d = self.model_dump(exclude={"run_id", "seed"})
        for key in ("ava_control", "physical_rpm", "angle_gathers"):
            if d.get(key) is None:
                d.pop(key, None)
        d["sand_layer_fraction"] = {
            "min": self.sand_layer_fraction.min,
            "max": self.sand_layer_fraction.max,
        }
        return d
