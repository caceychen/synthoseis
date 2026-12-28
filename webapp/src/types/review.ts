/**
 * Types for the dashboard review API (contract: docs/dashboard-review-api.md).
 * Units: time ms, depth m, velocity m/s, density g/cc, angles degrees.
 */
import type { RunStatus, SimulationConfig } from "./simulation";

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/** Field path (e.g. "cube_shape.2", "sand_layer_fraction.max") -> message. */
export type FieldMessages = Record<string, string>;

// ---------------------------------------------------------------------------
// Config validation
// ---------------------------------------------------------------------------

export interface ValidationResult {
  valid: boolean;
  errors: FieldMessages;
  warnings: FieldMessages;
}

export interface Bounds {
  min: number;
  max: number;
}

/** GET /api/config/ranges — scalars `{min,max}`, lists `{items:[{min,max}]}`. */
export interface ConfigRanges {
  [field: string]:
    | Bounds
    | { items: Bounds[] }
    | { items_min: number; items_max: number; min_length: number; max_length: number }
    | { min: Bounds; max: Bounds };
}

// ---------------------------------------------------------------------------
// Run summary / review
// ---------------------------------------------------------------------------

export interface RunArray {
  /** Datestamp-free store path; the cross-run identity used by compare/inspect. */
  key: string;
  name: string;
  store_path: string;
  variable: string;
  group: string;
  shape: number[];
  dtype: string | null;
  dims: string[];
  attrs: Record<string, unknown>;
  /** "/api/zarr/<abs store path>" — zarrita FetchStore base. */
  url: string;
}

export interface QcPlot {
  name: string;
  type: string;
  url: string;
}

export interface Unavailable {
  item: string;
  reason: string;
}

export type SeedSource = "run_config" | "zarr_attrs" | "parameters_db" | "unavailable";

export interface RunSummary {
  run_id: string;
  status: RunStatus;
  started_at: string | null;
  ended_at: string | null;
  exit_code: number | null;
  error: { message: string; exit_code: number | null; tail: string | null } | null;
  seed: number | null;
  seed_source: SeedSource;
  config: Partial<SimulationConfig> & Record<string, unknown>;
  key_parameters: Array<{ key: string; label: string; value: unknown }>;
  realised_parameters: Record<string, unknown>;
  parameters_db: Record<string, string>;
  output: {
    folder: string | null;
    exists: boolean;
    cube_shape: number[];
    arrays: RunArray[];
    qc_plots: QcPlot[];
  };
  unavailable: Unavailable[];
}

// ---------------------------------------------------------------------------
// Compare
// ---------------------------------------------------------------------------

export interface DiffEntry {
  key: string;
  a: unknown;
  b: unknown;
}

export interface FlatDiff {
  changed: DiffEntry[];
  only_a: Array<{ key: string; value: unknown }>;
  only_b: Array<{ key: string; value: unknown }>;
  unchanged_count: number;
}

export interface CompareArray {
  key: string;
  in_a: boolean;
  in_b: boolean;
  shape_a: number[] | null;
  shape_b: number[] | null;
  aligned: boolean;
}

export type CompareSide =
  | {
      available: true;
      store_path: string;
      variable: string;
      shape: number[];
      dims: string[];
      dtype: string | null;
      attrs: Record<string, unknown>;
      url: string;
    }
  | { available: false; reason: string };

export interface CompareSlice {
  array: string;
  axis: string | null;
  index: number | null;
  a: CompareSide;
  b: CompareSide;
  aligned: boolean;
  problems: string[];
}

export interface CompareResponse {
  run_a: { run_id: string; status: RunStatus; seed: number | null };
  run_b: { run_id: string; status: RunStatus; seed: number | null };
  ignored_keys: string[];
  parameter_diff: FlatDiff;
  realised_diff: FlatDiff;
  arrays: CompareArray[];
  slice: CompareSlice | null;
}

// ---------------------------------------------------------------------------
// Click-to-inspect
// ---------------------------------------------------------------------------

export interface InspectValue {
  value: number | null;
  unit: string | null;
  description: string;
  array: string;
}

export interface InspectResponse {
  run_id: string;
  index: { i: number; j: number; k: number };
  axes: Array<{ dim: string; size: number }>;
  values: Record<string, InspectValue>;
  unavailable: Array<{ property: string; reason: string }>;
}

// ---------------------------------------------------------------------------
// Physics previews
// ---------------------------------------------------------------------------

export interface ElasticCurves {
  vp: number[];
  vs: number[];
  rho: number[];
}

export interface RpmTrendsResponse {
  rpm: string;
  depth_m: number[];
  curves: Record<"shale" | "brine_sand" | "oil_sand" | "gas_sand", ElasticCurves>;
  units: Record<string, string>;
}

export interface ElasticLayer {
  vp: number;
  vs: number;
  rho: number;
}

export interface AvoPoint {
  label: string;
  kind: "rpm_fluid" | "reference_class";
  fluid?: string;
  avo_class?: string;
  intercept: number;
  gradient: number;
  upper: ElasticLayer;
  lower: ElasticLayer;
  rpp: Array<{ angle_deg: number; rpp: number }>;
}

export interface AvoResponse {
  rpm: string;
  depth_m: number;
  incident_angles: number[];
  points: AvoPoint[];
  axes: { x: string; y: string };
  units: Record<string, string>;
}

export interface WedgeRequest {
  rpm?: string | null;
  depth_m?: number;
  fluid?: "gas" | "oil" | "brine";
  incident_angles?: number[];
  min_thickness_ms?: number;
  max_thickness_ms?: number;
  n_traces?: number;
  n_samples?: number;
  reservoir_top_sample?: number;
  digi?: number;
  wavelet_hz?: number;
  /** When all three are set the wedge uses the pipeline bandpass instead of a Ricker wavelet. */
  bandwidth_low?: number[];
  bandwidth_high?: number[];
  bandwidth_ord?: number;
}

export interface BandpassRequest {
  bandwidth_low: number[];
  bandwidth_high: number[];
  bandwidth_ord: number;
  digi: number;
}

export interface BandpassCase {
  low_hz: number;
  high_hz: number;
  time_ms: number[];
  amplitude: number[];
  frequency_hz: number[];
  gain: number[];
}

export interface BandpassResponse {
  order: number;
  digi_ms: number;
  nyquist_hz: number;
  cases: Record<"widest" | "typical" | "narrowest", BandpassCase>;
  description: string;
}

export interface GatherRequest {
  rpm: string;
  depth_m: number;
  fluid: "gas" | "oil" | "brine";
  thickness_ms: number;
  angle_min: number;
  angle_max: number;
  angle_step: number;
  bandwidth_low: number[];
  bandwidth_high: number[];
  bandwidth_ord: number;
  digi: number;
}

export interface GatherResponse {
  angles_deg: number[];
  time_ms: number[];
  /** [angle][sample] */
  traces: number[][];
  rc_top: number[];
  rc_base: number[];
  thickness_ms: number;
  reservoir_top_ms: number;
  layers: Record<"upper_shale" | "reservoir" | "lower_shale", ElasticLayer>;
  layer_source: string;
}

export interface WedgeResponse {
  angles_deg: number[];
  time_ms: number[];
  thickness_ms: number[];
  /** [angle][trace][sample] */
  synthetics: number[][][];
  rc_top: number[];
  rc_base: number[];
  wavelet: { time_ms: number[]; amplitude: number[] };
  layers: Record<"upper_shale" | "reservoir" | "lower_shale", ElasticLayer>;
  layer_source: string;
  axes: { x: string; y: string };
  units: Record<string, string>;
}

// ---------------------------------------------------------------------------
// Geometry preview (background job)
// ---------------------------------------------------------------------------

export type JobStatus = "queued" | "running" | "complete" | "failed" | "timeout" | "cancelled";

export const TERMINAL_JOB_STATUSES: JobStatus[] = ["complete", "failed", "timeout", "cancelled"];

export interface GeometryParams {
  digi?: number;
  infill_factor?: number;
  thickness_min?: number;
  thickness_max?: number;
  initial_layer_stdev?: number[];
  seabed_min_depth?: number[];
  dip_factor_max?: number;
  min_number_faults?: number;
  max_number_faults?: number;
  sand_layer_thickness?: number;
  sand_layer_fraction?: { min: number; max: number };
}

export interface GeometryPreviewRequest {
  geometry?: GeometryParams;
  seed?: number;
  include_faults?: boolean;
  grid_size?: number;
  n_samples?: number;
  timeout_s?: number;
}

export interface GeometryResult {
  seed: number;
  include_faults: boolean;
  digi_ms: number;
  infill_factor?: number;
  grid: { n_inline: number; n_crossline: number; n_time: number };
  section: {
    fixed_axis: string;
    fixed_index: number;
    x_axis: string;
    x: number[];
    /** [horizon][inline], horizon 0 = shallowest */
    horizons_ms: number[][];
    /** facies of the layer between horizon i and i+1: -1 water, 0 shale, 1 sand */
    layer_facies: number[];
    faults: { inline: number[]; time_ms: number[]; clipped_to_geology?: boolean; max_points?: number };
  };
  summary: Record<string, unknown>;
  warnings: string[];
  units?: Record<string, string>;
}

export interface GeometryJob {
  job_id: string;
  kind: string;
  status: JobStatus;
  message: string | null;
  timeout_s: number;
  created_at: number;
  started_at: number | null;
  ended_at: number | null;
  elapsed_s: number | null;
  exit_code: number | null;
  log_tail: string | null;
  meta: Record<string, unknown>;
  result?: GeometryResult;
}
