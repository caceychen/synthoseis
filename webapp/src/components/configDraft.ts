/**
 * Draft of the Configure form, shared with the Preview tab through
 * localStorage so the geometry preview uses the parameters being edited.
 */
import type { SimulationConfig } from "../types/simulation";
import type { GeometryParams } from "../types/review";

const KEY = "synthoseis_config_draft";

export const GEOMETRY_KEYS: Array<keyof GeometryParams> = [
  "digi",
  "infill_factor",
  "thickness_min",
  "thickness_max",
  "initial_layer_stdev",
  "seabed_min_depth",
  "dip_factor_max",
  "min_number_faults",
  "max_number_faults",
  "sand_layer_thickness",
  "sand_layer_fraction",
];

export function saveConfigDraft(cfg: SimulationConfig): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(cfg));
  } catch {
    /* storage unavailable: the preview falls back to defaults and says so */
  }
}

export function loadConfigDraft(): Partial<SimulationConfig> | null {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Partial<SimulationConfig>) : null;
  } catch {
    return null;
  }
}

/** The geometry-relevant subset of a config (what POST /api/preview/geometry accepts). */
export function geometryFromConfig(cfg: Partial<SimulationConfig> | null): GeometryParams {
  const out: Record<string, unknown> = {};
  if (!cfg) return out as GeometryParams;
  for (const k of GEOMETRY_KEYS) {
    const v = (cfg as Record<string, unknown>)[k];
    if (v !== undefined && v !== null) out[k] = v;
  }
  return out as GeometryParams;
}
