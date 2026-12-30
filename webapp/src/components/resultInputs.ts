/**
 * Which inputs produce which result.
 *
 * One table drives both sides of the dashboard: the Design page groups the
 * inputs by the result they change, and the run viewer shows, for a selected
 * output, only the inputs and drawn values that produced it.
 */
import type { SimulationConfig } from "../types/simulation";

export type ResultId = "geology" | "traps" | "rock" | "stacks" | "gathers";

export interface ResultDefinition {
  id: ResultId;
  title: string;
  /** Output stores written by this step (relative to the run folder). */
  outputs: string[];
  /** Config keys (dotted paths) that change this result. */
  inputs: string[];
  /** parameters.db keys drawn or measured for this result during the run. */
  realised: RegExp[];
  /** Earlier results this one is built from. */
  builtFrom: ResultId[];
}

export const RESULTS: Record<ResultId, ResultDefinition> = {
  geology: {
    id: "geology",
    title: "Geological model",
    outputs: ["geology/geologic_age.zarr", "geology/faulted_lithology.zarr", "horizons/depth_maps.zarr"],
    inputs: [
      "cube_shape", "digi", "infill_factor", "initial_layer_stdev", "thickness_min", "thickness_max",
      "seabed_min_depth", "dip_factor_max", "min_number_faults", "max_number_faults", "fault_count_from_config",
      "sand_layer_thickness", "sand_layer_fraction", "include_salt", "basin_floor_fans",
      "legacy_partial_voxel_lithology", "legacy_depth_as_time",
    ],
    realised: [
      /^initial_layer_stdev$/, /^number_layers$/, /^number_faults$/, /^fault_mode$/, /^seabed_(min|mean|max)$/,
      /^number_(onlap|fan)_episodes$/, /^salt_(inserted|noise_stretch_factor)$/, /^sand_layer_percent_a_posteriori$/,
      /^sand_(layer|unit)_thickness_a_(priori|posteriori)$/, /^sand_voxel_pct$/,
    ],
    builtFrom: [],
  },
  traps: {
    id: "traps",
    title: "Traps and fluid fill",
    outputs: ["closures/gas.zarr", "closures/oil.zarr", "closures/brine.zarr", "closures/hc_labels.zarr"],
    inputs: [
      "closure_types", "min_closure_voxels_simple", "min_closure_voxels_faulted", "min_closure_voxels_onlap",
      "max_column_height",
    ],
    realised: [/closure/, /^top_sand_layers$/],
    builtFrom: ["geology"],
  },
  rock: {
    id: "rock",
    title: "Rock properties",
    outputs: ["seismic/qc_volume_vp|vs|rho (when QC volumes are on)"],
    inputs: ["project", "partial_voxels", "variable_shale_ng", "legacy_water_shear"],
    realised: [/^(layershiftsamples|RPshiftsamples)$/, /^(shale|sand)(rho|vp|vs)_factor$/],
    builtFrom: ["geology", "traps"],
  },
  stacks: {
    id: "stacks",
    title: "Angle stacks (post-stack)",
    outputs: ["seismic/seismicCubes_RFC_<angle>_degrees*.zarr", "seismic/seismicCubes_cumsum_<angle>_degrees*.zarr"],
    inputs: [
      "incident_angles", "bandwidth_low", "bandwidth_high", "bandwidth_ord", "signal_to_noise_ratio_db",
      "zoeppritz_form", "legacy_noise_angle_weights", "legacy_noise_seabed", "legacy_water_shear",
      "legacy_postcritical_real_part", "legacy_histogram_normalization", "legacy_depth_as_time",
      "legacy_augmentation_seabed",
    ],
    realised: [
      /^bandpass_bandlimit_(low|high)$/, /^sn_db$/, /^lateral_filter_size$/, /^(near|mid|far)factor$/,
    ],
    builtFrom: ["rock"],
  },
  gathers: {
    id: "gathers",
    title: "Pre-stack angle gathers",
    outputs: ["seismic/angle_gather_<stamp>.zarr"],
    inputs: [
      "angle_gathers", "bandwidth_low", "bandwidth_high", "bandwidth_ord", "signal_to_noise_ratio_db", "zoeppritz_form",
      "legacy_noise_angle_weights", "legacy_noise_seabed", "legacy_water_shear", "legacy_postcritical_real_part",
      "legacy_depth_as_time",
    ],
    realised: [/^angle_gather_angles$/, /^bandpass_bandlimit_(low|high)$/, /^sn_db$/, /^lateral_filter_size$/],
    builtFrom: ["rock"],
  },
};

/** Switches that reproduce runs made before the 30 Dec 2026 fixes (docs/new-baseline-validation.md). */
export const LEGACY_SWITCHES: Array<{ key: keyof SimulationConfig; label: string }> = [
  { key: "legacy_depth_as_time", label: "Depth samples used as time samples (no depth-to-time conversion)" },
  { key: "legacy_noise_angle_weights", label: "Noise angle weights with the angle in degrees" },
  { key: "legacy_noise_seabed", label: "Noise level measured partly above the seabed" },
  { key: "legacy_water_shear", label: "Seawater with shear velocity 1000 m/s" },
  { key: "legacy_postcritical_real_part", label: "Post-critical reflections without their phase" },
  { key: "legacy_histogram_normalization", label: "Histogram-equalised normalized volumes" },
  { key: "legacy_partial_voxel_lithology", label: "Partial-voxel lithology counted twice" },
  { key: "legacy_augmentation_seabed", label: "Augmentation seabed 4x too shallow" },
];

export const DEFAULT_CONFIG: SimulationConfig = {
  project: "example",
  project_folder: "~/synthoseis_output",
  work_folder: "~/synthoseis_output",
  cube_shape: [300, 300, 1250],
  incident_angles: [7, 15, 24],
  digi: 4,
  infill_factor: 10,
  initial_layer_stdev: [7.0, 25.0],
  thickness_min: 2,
  thickness_max: 12,
  seabed_min_depth: [20, 50],
  signal_to_noise_ratio_db: [7.5, 12.5, 17.5],
  bandwidth_low: [3.0, 6.0],
  bandwidth_high: [20.0, 35.0],
  bandwidth_ord: 4,
  dip_factor_max: 2.0,
  min_number_faults: 1,
  max_number_faults: 6,
  pad_samples: 10,
  max_column_height: [150.0, 150.0],
  closure_types: ["simple", "faulted", "onlap"],
  min_closure_voxels_simple: 500,
  min_closure_voxels_faulted: 2500,
  min_closure_voxels_onlap: 500,
  sand_layer_thickness: 2,
  sand_layer_fraction: { min: 0.05, max: 0.25 },
  extra_qc_plots: true,
  verbose: true,
  partial_voxels: true,
  variable_shale_ng: false,
  basin_floor_fans: false,
  include_channels: false,
  include_salt: true,
  write_to_hdf: false,
  broadband_qc_volume: false,
  model_qc_volumes: true,
  multiprocess_bp: true,
  model_store_in_memory: false,
  cleanup_intermediates: true,
  zoeppritz_form: "exact",
  angle_gathers: { enabled: false, angle_min: 5, angle_max: 45, angle_step: 2 },
  legacy_noise_angle_weights: false,
  legacy_noise_seabed: false,
  legacy_partial_voxel_lithology: false,
  legacy_histogram_normalization: false,
  legacy_water_shear: false,
  legacy_postcritical_real_part: false,
  legacy_depth_as_time: false,
  legacy_augmentation_seabed: false,
};

/** Value at a dotted path (`"sand_layer_fraction.max"`, `"bandwidth_low.0"`). */
export function getPath(obj: unknown, path: string): unknown {
  return path.split(".").reduce<unknown>((o, k) => (o == null ? undefined : (o as Record<string, unknown>)[k]), obj);
}

/** Copy of `obj` with the value at a dotted path replaced. */
export function setPath<T>(obj: T, path: string, value: unknown): T {
  const [head, ...rest] = path.split(".");
  const src = (obj ?? {}) as Record<string, unknown>;
  const copy = (Array.isArray(src) ? [...src] : { ...src }) as Record<string, unknown>;
  copy[head] = rest.length ? setPath(src[head], rest.join("."), value) : value;
  return copy as T;
}

/** Angles of a gather, matching datagenerator/angle_gathers.py:gather_angles. */
export function gatherAngles(min: number, max: number, step: number): number[] {
  if (!(step > 0) || max < min) return [];
  const n = Math.floor((max - min) / step + 1e-9) + 1;
  return Array.from({ length: n }, (_, i) => Math.round((min + i * step) * 1e6) / 1e6);
}

export function newSeed(): number {
  return Math.floor(Math.random() * 2 ** 31);
}
