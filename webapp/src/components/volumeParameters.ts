/**
 * The parameters that produced one output volume: the inputs from the run's
 * config and the values drawn or measured for that step during the run.
 */
import type { ManifestEntry, VolumeInfo } from "../types/manifest";
import { RESULTS, getPath } from "./resultInputs";
import type { ResultDefinition } from "./resultInputs";

export interface VolumeParameters {
  result: ResultDefinition;
  /** Config inputs, [key, value]; only keys present in the run's config. */
  inputs: Array<[string, unknown]>;
  /** parameters.db values drawn or measured for this step. */
  realised: Array<[string, string]>;
}

/** Raw reflectivity QC volumes skip the filter and noise, so they depend on fewer inputs. */
const RAW_REFLECTIVITY = /qc_volume_rfc_raw/;

export function resultForVolume(v: VolumeInfo): ResultDefinition | null {
  const p = v.store_path;
  if (v.dims[0] === "angle" || /angle_gather/.test(p)) return RESULTS.gathers;
  if (/seismicCubes_/.test(p) || RAW_REFLECTIVITY.test(p)) return RESULTS.stacks;
  if (/qc_volume_(vp|vs|rho)_/.test(p)) return RESULTS.rock;
  if (v.group === "Closures" || p.startsWith("closures/")) return RESULTS.traps;
  if (v.group === "Geology" || v.group === "Horizons") return RESULTS.geology;
  return null;
}

export function parametersForVolume(entry: ManifestEntry, v: VolumeInfo): VolumeParameters | null {
  const result = resultForVolume(v);
  if (!result) return null;
  const raw = RAW_REFLECTIVITY.test(v.store_path);
  const inputKeys = raw ? ["incident_angles", "zoeppritz_form"] : result.inputs;
  const config = entry.config ?? {};
  const inputs: Array<[string, unknown]> = [];
  for (const key of inputKeys) {
    const value = getPath(config, key);
    if (value !== undefined && value !== null) inputs.push([key, value]);
  }
  const seed = entry.seed ?? (config as Record<string, unknown>).seed;
  if (seed !== undefined && seed !== null) inputs.push(["seed", seed]);
  const realised = raw
    ? []
    : Object.entries(entry.parameters).filter(([k]) => result.realised.some((re) => re.test(k)));
  return { result, inputs, realised };
}

export function formatValue(v: unknown): string {
  return typeof v === "string" ? v : JSON.stringify(v);
}
