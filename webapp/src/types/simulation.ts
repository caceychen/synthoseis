/**
 * Types for the Synthoseis simulation launcher API.
 */

export type RunStatus = "QUEUED" | "RUNNING" | "COMPLETE" | "FAILED";

export interface SandFraction {
  min: number;
  max: number;
}

/** Opt-in pre-stack angle gathers: one trace per angle from angle_min to angle_max. */
export interface AngleGatherSettings {
  enabled: boolean;
  angle_min: number;
  angle_max: number;
  angle_step: number;
}

export interface SimulationConfig {
  project: string;
  project_folder: string;
  work_folder: string;
  run_id?: string;
  /** Optional RNG seed; if omitted the API draws one and records it. */
  seed?: number;
  cube_shape: [number, number, number];
  incident_angles: number[];
  digi: number;
  infill_factor: number;
  initial_layer_stdev: [number, number];
  thickness_min: number;
  thickness_max: number;
  seabed_min_depth: [number, number];
  signal_to_noise_ratio_db: [number, number, number];
  bandwidth_low: [number, number];
  bandwidth_high: [number, number];
  bandwidth_ord: number;
  dip_factor_max: number;
  min_number_faults: number;
  max_number_faults: number;
  pad_samples: number;
  max_column_height: [number, number];
  closure_types: Array<"simple" | "faulted" | "onlap">;
  min_closure_voxels_simple: number;
  min_closure_voxels_faulted: number;
  min_closure_voxels_onlap: number;
  sand_layer_thickness: number;
  sand_layer_fraction: SandFraction;
  extra_qc_plots: boolean;
  verbose: boolean;
  partial_voxels: boolean;
  variable_shale_ng: boolean;
  basin_floor_fans: boolean;
  include_channels: boolean;
  include_salt: boolean;
  write_to_hdf: boolean;
  broadband_qc_volume: boolean;
  model_qc_volumes: boolean;
  multiprocess_bp: boolean;
  model_store_in_memory: boolean;
  cleanup_intermediates: boolean;
  zoeppritz_form?: "legacy" | "exact";
  angle_gathers?: AngleGatherSettings;
  /** true reproduces stack noise from before the degree/radian fix */
  legacy_noise_angle_weights?: boolean;
  /** true reproduces the noise level from before the seabed-mask fix */
  legacy_noise_seabed?: boolean;
  legacy_partial_voxel_lithology?: boolean;
  legacy_histogram_normalization?: boolean;
  legacy_water_shear?: boolean;
  legacy_postcritical_real_part?: boolean;
  legacy_depth_as_time?: boolean;
  legacy_augmentation_seabed?: boolean;
}

export interface RunRecord {
  run_id: string;
  status: RunStatus;
  /** Launch config.  GET /api/runs actually returns it as the `config_json` string. */
  config?: SimulationConfig;
  config_json?: string;
  /** SQLite `datetime('now')`: UTC without a zone, e.g. "2026-12-02 03:53:08". */
  started_at: string;
  ended_at: string | null;
  output_folder: string | null;
  /** Process exit code once finished (null while running / unknown). */
  exit_code?: number | null;
  /** FAILED runs: exit code + last log lines, "Cancelled by user", or a spawn error. */
  error_tail?: string | null;
  log_path?: string | null;
}
