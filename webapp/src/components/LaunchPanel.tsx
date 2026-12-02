/**
 * LaunchPanel — 5-section Blueprint.js form for submitting a new simulation.
 *
 * Sections:
 *   1. Output   — project, project_folder, work_folder, run_id
 *   2. Geometry — cube_shape, incident_angles, digi, infill_factor, pad_samples
 *   3. Geology  — layer / thickness / fault / closure params
 *   4. Seismic  — SNR, bandwidth
 *   5. Flags    — all boolean switches
 *
 * Inline validation: the config is POSTed (debounced) to /api/config/validate;
 * per-field errors/warnings appear under the inputs and Launch is disabled
 * while errors exist.  Input bounds come from GET /api/config/ranges.  The
 * form is saved as a draft for the Preview tab.
 */
import React from "react";
import {
  Button,
  Callout,
  Card,
  Checkbox,
  Elevation,
  FormGroup,
  HTMLSelect,
  InputGroup,
  Intent,
  NumericInput,
  Switch,
  Tag,
  Tooltip,
} from "@blueprintjs/core";
import {
  ApiError,
  browseDirectory,
  fetchConfigRanges,
  fetchModels,
  submitRun,
  validateConfig,
} from "../api/client";
import type { SimulationConfig } from "../types/simulation";
import type { Bounds, ConfigRanges, FieldMessages } from "../types/review";
import useDebounced from "../hooks/useDebounced";
import { saveConfigDraft } from "./configDraft";

export const VALIDATE_DEBOUNCE_MS = 400;

/** Messages whose key is `key` or nested under it (`cube_shape` matches `cube_shape.2`). */
export function messagesFor(map: FieldMessages, key: string): string[] {
  return Object.entries(map)
    .filter(([k]) => k === key || k.startsWith(key + "."))
    .map(([, v]) => v);
}

/** min/max for a scalar field, or for element `idx` of a list field. */
export function boundsFor(ranges: ConfigRanges | null, key: string, idx?: number): Partial<Bounds> {
  const r = ranges?.[key] as Record<string, unknown> | undefined;
  if (!r) return {};
  if (idx !== undefined && Array.isArray(r.items)) {
    const b = r.items[idx] as Bounds | undefined;
    return b ? { min: b.min, max: b.max } : {};
  }
  if (idx !== undefined && typeof r.items_min === "number") {
    return { min: r.items_min as number, max: r.items_max as number };
  }
  if (typeof r.min === "number" && typeof r.max === "number") return { min: r.min, max: r.max };
  return {};
}

function rangeText(b: Partial<Bounds>): string | undefined {
  return b.min !== undefined && b.max !== undefined ? `(${b.min}–${b.max})` : undefined;
}

// ---------------------------------------------------------------------------
// Defaults (hard-coded from config/example.json)
// ---------------------------------------------------------------------------

const DEFAULT_CONFIG: SimulationConfig = {
  // Must be a project select_rpm knows (GET /api/models).
  project: "example",
  project_folder: "",
  work_folder: "~/synthoseis_work",
  run_id: undefined,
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
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function Row({ children }: { children: React.ReactNode }) {
  return (
    <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>{children}</div>
  );
}

function SectionCard({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
      <h4 style={{ marginTop: 0, marginBottom: 12 }}>{title}</h4>
      {children}
    </Card>
  );
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

interface LaunchPanelProps {
  onNavigate?: (hash: string) => void;
}

export default function LaunchPanel({
  onNavigate,
}: LaunchPanelProps): React.ReactElement {
  // ---- State ---------------------------------------------------------------
  const [models, setModels] = React.useState<string[]>([]);
  const [modelsLoading, setModelsLoading] = React.useState(true);
  const [submitting, setSubmitting] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);

  const [project, setProject] = React.useState(DEFAULT_CONFIG.project);
  const [projectFolder, setProjectFolder] = React.useState(
    DEFAULT_CONFIG.project_folder
  );
  // work_folder is always derived: <project_folder>/work
  const workFolder = projectFolder.trim() ? `${projectFolder.trim()}/work` : "";
  const [runId, setRunId] = React.useState("");
  const [seed, setSeed] = React.useState<number | null>(null);

  // Server-side validation + ranges
  const [ranges, setRanges] = React.useState<ConfigRanges | null>(null);
  const [rangesError, setRangesError] = React.useState<string | null>(null);
  const [serverErrors, setServerErrors] = React.useState<FieldMessages>({});
  const [serverWarnings, setServerWarnings] = React.useState<FieldMessages>({});
  const [validationError, setValidationError] = React.useState<string | null>(null);
  const [validating, setValidating] = React.useState(false);

  // Geometry
  const [cubeX, setCubeX] = React.useState(DEFAULT_CONFIG.cube_shape[0]);
  const [cubeY, setCubeY] = React.useState(DEFAULT_CONFIG.cube_shape[1]);
  const [cubeZ, setCubeZ] = React.useState(DEFAULT_CONFIG.cube_shape[2]);
  const [incidentAngles, setIncidentAngles] = React.useState<number[]>(
    DEFAULT_CONFIG.incident_angles
  );
  const [angleInputStr, setAngleInputStr] = React.useState("");
  const [digi, setDigi] = React.useState(DEFAULT_CONFIG.digi);
  const [infillFactor, setInfillFactor] = React.useState(
    DEFAULT_CONFIG.infill_factor
  );
  const [padSamples, setPadSamples] = React.useState(DEFAULT_CONFIG.pad_samples);

  // Geology
  const [initLayerLow, setInitLayerLow] = React.useState(
    DEFAULT_CONFIG.initial_layer_stdev[0]
  );
  const [initLayerHigh, setInitLayerHigh] = React.useState(
    DEFAULT_CONFIG.initial_layer_stdev[1]
  );
  const [thicknessMin, setThicknessMin] = React.useState(
    DEFAULT_CONFIG.thickness_min
  );
  const [thicknessMax, setThicknessMax] = React.useState(
    DEFAULT_CONFIG.thickness_max
  );
  const [seabedMin, setSeabedMin] = React.useState(
    DEFAULT_CONFIG.seabed_min_depth[0]
  );
  const [seabedMax, setSeabedMax] = React.useState(
    DEFAULT_CONFIG.seabed_min_depth[1]
  );
  const [dipFactorMax, setDipFactorMax] = React.useState(
    DEFAULT_CONFIG.dip_factor_max
  );
  const [minFaults, setMinFaults] = React.useState(
    DEFAULT_CONFIG.min_number_faults
  );
  const [maxFaults, setMaxFaults] = React.useState(
    DEFAULT_CONFIG.max_number_faults
  );
  const [maxColLow, setMaxColLow] = React.useState(
    DEFAULT_CONFIG.max_column_height[0]
  );
  const [maxColHigh, setMaxColHigh] = React.useState(
    DEFAULT_CONFIG.max_column_height[1]
  );
  const [sandLayerThickness, setSandLayerThickness] = React.useState(
    DEFAULT_CONFIG.sand_layer_thickness
  );
  const [sandFracMin, setSandFracMin] = React.useState(
    DEFAULT_CONFIG.sand_layer_fraction.min
  );
  const [sandFracMax, setSandFracMax] = React.useState(
    DEFAULT_CONFIG.sand_layer_fraction.max
  );
  const [closureSimple, setClosureSimple] = React.useState(
    DEFAULT_CONFIG.closure_types.includes("simple")
  );
  const [closureFaulted, setClosureFaulted] = React.useState(
    DEFAULT_CONFIG.closure_types.includes("faulted")
  );
  const [closureOnlap, setClosureOnlap] = React.useState(
    DEFAULT_CONFIG.closure_types.includes("onlap")
  );
  const [minVoxelsSimple, setMinVoxelsSimple] = React.useState(
    DEFAULT_CONFIG.min_closure_voxels_simple
  );
  const [minVoxelsFaulted, setMinVoxelsFaulted] = React.useState(
    DEFAULT_CONFIG.min_closure_voxels_faulted
  );
  const [minVoxelsOnlap, setMinVoxelsOnlap] = React.useState(
    DEFAULT_CONFIG.min_closure_voxels_onlap
  );

  // Seismic
  const [snrLeft, setSnrLeft] = React.useState(
    DEFAULT_CONFIG.signal_to_noise_ratio_db[0]
  );
  const [snrMode, setSnrMode] = React.useState(
    DEFAULT_CONFIG.signal_to_noise_ratio_db[1]
  );
  const [snrRight, setSnrRight] = React.useState(
    DEFAULT_CONFIG.signal_to_noise_ratio_db[2]
  );
  const [bwLowLow, setBwLowLow] = React.useState(
    DEFAULT_CONFIG.bandwidth_low[0]
  );
  const [bwLowHigh, setBwLowHigh] = React.useState(
    DEFAULT_CONFIG.bandwidth_low[1]
  );
  const [bwHighLow, setBwHighLow] = React.useState(
    DEFAULT_CONFIG.bandwidth_high[0]
  );
  const [bwHighHigh, setBwHighHigh] = React.useState(
    DEFAULT_CONFIG.bandwidth_high[1]
  );
  const [bwOrd, setBwOrd] = React.useState(DEFAULT_CONFIG.bandwidth_ord);

  // Flags
  const [extraQcPlots, setExtraQcPlots] = React.useState(
    DEFAULT_CONFIG.extra_qc_plots
  );
  const [verbose, setVerbose] = React.useState(DEFAULT_CONFIG.verbose);
  const [partialVoxels, setPartialVoxels] = React.useState(
    DEFAULT_CONFIG.partial_voxels
  );
  const [variableShaleNg, setVariableShaleNg] = React.useState(
    DEFAULT_CONFIG.variable_shale_ng
  );
  const [basinFloorFans, setBasinFloorFans] = React.useState(
    DEFAULT_CONFIG.basin_floor_fans
  );
  const [includeChannels, setIncludeChannels] = React.useState(
    DEFAULT_CONFIG.include_channels
  );
  const [includeSalt, setIncludeSalt] = React.useState(
    DEFAULT_CONFIG.include_salt
  );
  const [writeToHdf, setWriteToHdf] = React.useState(DEFAULT_CONFIG.write_to_hdf);
  const [broadbandQcVolume, setBroadbandQcVolume] = React.useState(
    DEFAULT_CONFIG.broadband_qc_volume
  );
  const [modelQcVolumes, setModelQcVolumes] = React.useState(
    DEFAULT_CONFIG.model_qc_volumes
  );
  const [multiprocessBp, setMultiprocessBp] = React.useState(
    DEFAULT_CONFIG.multiprocess_bp
  );
  const [modelStoreInMemory, setModelStoreInMemory] = React.useState(
    DEFAULT_CONFIG.model_store_in_memory
  );
  const [cleanupIntermediates, setCleanupIntermediates] = React.useState(
    DEFAULT_CONFIG.cleanup_intermediates
  );

  // ---- Load models on mount ------------------------------------------------
  React.useEffect(() => {
    fetchModels()
      .then((ms) => {
        setModels(ms);
        if (ms.length > 0 && !ms.includes(project)) {
          setProject(ms[0]);
        }
      })
      .catch(() => setModels([]))
      .finally(() => setModelsLoading(false));
    fetchConfigRanges()
      .then((r) => setRanges(r))
      .catch((err) =>
        setRangesError(err instanceof Error ? err.message : String(err))
      );
  }, []);

  // ---- Derived validation --------------------------------------------------
  const thicknessError =
    thicknessMin >= thicknessMax
      ? "thickness_min must be less than thickness_max"
      : null;

  const selectedClosureTypes: Array<"simple" | "faulted" | "onlap"> = [
    ...(closureSimple ? (["simple"] as const) : []),
    ...(closureFaulted ? (["faulted"] as const) : []),
    ...(closureOnlap ? (["onlap"] as const) : []),
  ];
  const closureError =
    selectedClosureTypes.length === 0 ? "At least one closure type required" : null;

  const anglesError =
    incidentAngles.length === 0 ? "At least one incident angle required" : null;

  const sandFracError =
    sandFracMin >= sandFracMax
      ? "sand_layer_fraction min must be less than max"
      : null;

  const projectFolderError =
    projectFolder.trim() === "" ? "Project folder is required" : null;

  const hasErrors =
    !!thicknessError || !!closureError || !!anglesError || !!sandFracError || !!projectFolderError;

  // ---- Config object (used for validation, the Preview draft and launch) ---
  const config: SimulationConfig = {
    project,
    project_folder: projectFolder,
    work_folder: workFolder,
    run_id: runId || undefined,
    ...(seed !== null ? { seed } : {}),
    cube_shape: [cubeX, cubeY, cubeZ],
    incident_angles: incidentAngles,
    digi,
    infill_factor: infillFactor,
    initial_layer_stdev: [initLayerLow, initLayerHigh],
    thickness_min: thicknessMin,
    thickness_max: thicknessMax,
    seabed_min_depth: [seabedMin, seabedMax],
    signal_to_noise_ratio_db: [snrLeft, snrMode, snrRight],
    bandwidth_low: [bwLowLow, bwLowHigh],
    bandwidth_high: [bwHighLow, bwHighHigh],
    bandwidth_ord: bwOrd,
    dip_factor_max: dipFactorMax,
    min_number_faults: minFaults,
    max_number_faults: maxFaults,
    pad_samples: padSamples,
    max_column_height: [maxColLow, maxColHigh],
    closure_types: selectedClosureTypes,
    min_closure_voxels_simple: minVoxelsSimple,
    min_closure_voxels_faulted: minVoxelsFaulted,
    min_closure_voxels_onlap: minVoxelsOnlap,
    sand_layer_thickness: sandLayerThickness,
    sand_layer_fraction: { min: sandFracMin, max: sandFracMax },
    extra_qc_plots: extraQcPlots,
    verbose,
    partial_voxels: partialVoxels,
    variable_shale_ng: variableShaleNg,
    basin_floor_fans: basinFloorFans,
    include_channels: includeChannels,
    include_salt: includeSalt,
    write_to_hdf: writeToHdf,
    broadband_qc_volume: broadbandQcVolume,
    model_qc_volumes: modelQcVolumes,
    multiprocess_bp: multiprocessBp,
    model_store_in_memory: modelStoreInMemory,
    cleanup_intermediates: cleanupIntermediates,
  };
  const configKey = useDebounced(JSON.stringify(config), VALIDATE_DEBOUNCE_MS);

  // Debounced server validation; failures are reported, never ignored.
  React.useEffect(() => {
    let cancelled = false;
    const cfg = JSON.parse(configKey) as SimulationConfig;
    saveConfigDraft(cfg);
    setValidating(true);
    Promise.resolve()
      .then(() => validateConfig(cfg))
      .then((res) => {
        if (cancelled) return;
        setServerErrors(res?.errors ?? {});
        setServerWarnings(res?.warnings ?? {});
        setValidationError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setValidationError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setValidating(false);
      });
    return () => {
      cancelled = true;
    };
  }, [configKey]);

  /** FormGroup props showing local + server errors and server warnings for `keys`. */
  function fieldProps(keys: string[], local?: string | null) {
    const errs = local ? [local] : keys.flatMap((k) => messagesFor(serverErrors, k));
    const warns = keys.flatMap((k) => messagesFor(serverWarnings, k));
    if (errs.length === 0 && warns.length === 0) return {};
    return {
      intent: errs.length ? Intent.DANGER : Intent.WARNING,
      helperText: (
        <>
          {errs.map((m) => (
            <div key={m}>{m}</div>
          ))}
          {warns.map((m) => (
            <div key={m} style={{ color: "#fbb360" }}>
              ⚠ {m}
            </div>
          ))}
        </>
      ),
    };
  }
  const inputIntent = (keys: string[], local?: string | null) =>
    local || keys.some((k) => messagesFor(serverErrors, k).length > 0) ? Intent.DANGER : Intent.NONE;
  const b = (key: string, idx?: number) => boundsFor(ranges, key, idx);

  const serverErrorCount = Object.keys(serverErrors).length;
  const blocked = hasErrors || serverErrorCount > 0;

  // ---- Handlers ------------------------------------------------------------
  function handleLoadDefaults() {
    setSeed(null);
    setProject(DEFAULT_CONFIG.project);
    setProjectFolder("");
    setRunId("");
    setCubeX(DEFAULT_CONFIG.cube_shape[0]);
    setCubeY(DEFAULT_CONFIG.cube_shape[1]);
    setCubeZ(DEFAULT_CONFIG.cube_shape[2]);
    setIncidentAngles(DEFAULT_CONFIG.incident_angles);
    setDigi(DEFAULT_CONFIG.digi);
    setInfillFactor(DEFAULT_CONFIG.infill_factor);
    setPadSamples(DEFAULT_CONFIG.pad_samples);
    setInitLayerLow(DEFAULT_CONFIG.initial_layer_stdev[0]);
    setInitLayerHigh(DEFAULT_CONFIG.initial_layer_stdev[1]);
    setThicknessMin(DEFAULT_CONFIG.thickness_min);
    setThicknessMax(DEFAULT_CONFIG.thickness_max);
    setSeabedMin(DEFAULT_CONFIG.seabed_min_depth[0]);
    setSeabedMax(DEFAULT_CONFIG.seabed_min_depth[1]);
    setDipFactorMax(DEFAULT_CONFIG.dip_factor_max);
    setMinFaults(DEFAULT_CONFIG.min_number_faults);
    setMaxFaults(DEFAULT_CONFIG.max_number_faults);
    setMaxColLow(DEFAULT_CONFIG.max_column_height[0]);
    setMaxColHigh(DEFAULT_CONFIG.max_column_height[1]);
    setSandLayerThickness(DEFAULT_CONFIG.sand_layer_thickness);
    setSandFracMin(DEFAULT_CONFIG.sand_layer_fraction.min);
    setSandFracMax(DEFAULT_CONFIG.sand_layer_fraction.max);
    setClosureSimple(true);
    setClosureFaulted(true);
    setClosureOnlap(true);
    setMinVoxelsSimple(DEFAULT_CONFIG.min_closure_voxels_simple);
    setMinVoxelsFaulted(DEFAULT_CONFIG.min_closure_voxels_faulted);
    setMinVoxelsOnlap(DEFAULT_CONFIG.min_closure_voxels_onlap);
    setSnrLeft(DEFAULT_CONFIG.signal_to_noise_ratio_db[0]);
    setSnrMode(DEFAULT_CONFIG.signal_to_noise_ratio_db[1]);
    setSnrRight(DEFAULT_CONFIG.signal_to_noise_ratio_db[2]);
    setBwLowLow(DEFAULT_CONFIG.bandwidth_low[0]);
    setBwLowHigh(DEFAULT_CONFIG.bandwidth_low[1]);
    setBwHighLow(DEFAULT_CONFIG.bandwidth_high[0]);
    setBwHighHigh(DEFAULT_CONFIG.bandwidth_high[1]);
    setBwOrd(DEFAULT_CONFIG.bandwidth_ord);
    setExtraQcPlots(DEFAULT_CONFIG.extra_qc_plots);
    setVerbose(DEFAULT_CONFIG.verbose);
    setPartialVoxels(DEFAULT_CONFIG.partial_voxels);
    setVariableShaleNg(DEFAULT_CONFIG.variable_shale_ng);
    setBasinFloorFans(DEFAULT_CONFIG.basin_floor_fans);
    setIncludeChannels(DEFAULT_CONFIG.include_channels);
    setIncludeSalt(DEFAULT_CONFIG.include_salt);
    setWriteToHdf(DEFAULT_CONFIG.write_to_hdf);
    setBroadbandQcVolume(DEFAULT_CONFIG.broadband_qc_volume);
    setModelQcVolumes(DEFAULT_CONFIG.model_qc_volumes);
    setMultiprocessBp(DEFAULT_CONFIG.multiprocess_bp);
    setModelStoreInMemory(DEFAULT_CONFIG.model_store_in_memory);
    setCleanupIntermediates(DEFAULT_CONFIG.cleanup_intermediates);
  }

  async function handleSubmit() {
    if (blocked) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const result = await submitRun(config);
      const nav = onNavigate ?? ((h: string) => { window.location.hash = h; });
      nav(`#/runs/${result.run_id}/logs`);
    } catch (err) {
      if (err instanceof ApiError && Object.keys(err.fields).length > 0) {
        setServerErrors(err.fields);
      }
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  function handleAngleInputKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      const val = parseInt(angleInputStr.trim(), 10);
      if (!isNaN(val) && !incidentAngles.includes(val)) {
        setIncidentAngles([...incidentAngles, val]);
      }
      setAngleInputStr("");
    }
  }

  // ---- Render --------------------------------------------------------------
  const num = (
    key: string,
    value: number,
    onChange: (v: number) => void,
    opts: { idx?: number; width?: number; step?: number; label?: string; placeholder?: string } = {}
  ) => {
    const bb = b(key, opts.idx);
    const k = opts.idx !== undefined ? `${key}.${opts.idx}` : key;
    return (
      <NumericInput
        value={value}
        onValueChange={onChange}
        min={bb.min}
        max={bb.max}
        stepSize={opts.step}
        minorStepSize={opts.step && opts.step < 1 ? opts.step / 10 : undefined}
        intent={messagesFor(serverErrors, k).length ? Intent.DANGER : Intent.NONE}
        style={{ width: opts.width ?? 120 }}
        placeholder={opts.placeholder}
        aria-label={opts.label}
      />
    );
  };
  const listRange = (key: string) => {
    const items = (ranges?.[key] as { items?: Bounds[] } | undefined)?.items;
    return items ? `(${items.map((it) => `${it.min}–${it.max}`).join(" / ")})` : undefined;
  };

  // Warnings for keys without an input on this form would otherwise be invisible.
  const unshownWarnings = Object.entries(serverWarnings).filter(
    ([k]) => !SHOWN_FIELDS.some((f) => k === f || k.startsWith(f + "."))
  );

  return (
    <div style={{ padding: 24, maxWidth: 900, margin: "0 auto" }}>
      <h2 style={{ marginBottom: 4 }}>Launch Simulation</h2>
      <p style={{ color: "#a7b6c2", marginTop: 0 }}>
        Configure a run. Inputs are checked against the allowed ranges as you type; use the{" "}
        <a href="#/preview">Preview</a> tab to check rock physics and geometry before launching.
      </p>
      {rangesError && (
        <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginBottom: 12 }}>
          Input ranges could not be loaded ({rangesError}); values are still validated by the server.
        </Callout>
      )}

      {/* ── Section 1: Output ── */}
      <SectionCard title="1 · Output">
        <FormGroup
          label="Rock-physics model (project)"
          labelFor="project-select"
          {...fieldProps(["project"])}
        >
          {modelsLoading ? (
            <Tag minimal>Loading models…</Tag>
          ) : (
            <HTMLSelect
              id="project-select"
              value={project}
              onChange={(e) => setProject(e.target.value)}
              options={models.length > 0 ? models : [project]}
            />
          )}
        </FormGroup>
        <FormGroup
          label="Project folder"
          labelFor="project-folder"
          labelInfo="(required)"
          {...fieldProps(["project_folder", "work_folder"], projectFolderError)}
        >
          <InputGroup
            id="project-folder"
            value={projectFolder}
            onChange={(e) => setProjectFolder(e.target.value)}
            placeholder="Select or paste an output folder path…"
            intent={inputIntent(["project_folder"], projectFolderError)}
            rightElement={
              <Button
                icon="folder-open"
                minimal
                title="Browse for folder"
                onClick={async () => {
                  try {
                    const picked = await browseDirectory(projectFolder || undefined);
                    if (picked) setProjectFolder(picked);
                  } catch {
                    // tkinter unavailable — user can type the path manually
                  }
                }}
              />
            }
          />
        </FormGroup>
        <Row>
          <FormGroup label="Run ID (optional)" labelFor="run-id" {...fieldProps(["run_id"])}>
            <InputGroup
              id="run-id"
              value={runId}
              onChange={(e) => setRunId(e.target.value)}
              placeholder="auto-generated"
            />
          </FormGroup>
          <FormGroup
            label="Seed (optional)"
            labelFor="seed-input"
            labelInfo={
              <Tooltip content="Leave blank and the API draws one; either way the seed is recorded and shown on the run's review page.">
                <span style={{ borderBottom: "1px dotted #738694" }}>(blank = random)</span>
              </Tooltip>
            }
            {...fieldProps(["seed"])}
          >
            <NumericInput
              id="seed-input"
              value={seed ?? ""}
              min={0}
              placeholder="random"
              onValueChange={(v, str) => setSeed(str.trim() === "" || !isFinite(v) ? null : Math.floor(v))}
              style={{ width: 140 }}
            />
          </FormGroup>
        </Row>
      </SectionCard>

      {/* ── Section 2: Geometry ── */}
      <SectionCard title="2 · Geometry">
        <FormGroup label="Cube shape (inline / crossline / time samples)" labelInfo={listRange("cube_shape")} {...fieldProps(["cube_shape"])}>
          <Row>
            {num("cube_shape", cubeX, setCubeX, { idx: 0, width: 100, placeholder: "X", label: "Cube inlines" })}
            {num("cube_shape", cubeY, setCubeY, { idx: 1, width: 100, placeholder: "Y", label: "Cube crosslines" })}
            {num("cube_shape", cubeZ, setCubeZ, { idx: 2, width: 100, placeholder: "Z", label: "Cube time samples" })}
          </Row>
        </FormGroup>

        <FormGroup
          label="Incident angles (press Enter to add)"
          labelFor="angle-input"
          labelInfo="(degrees, 1–5 angles)"
          {...fieldProps(["incident_angles"], anglesError)}
        >
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 8 }}>
            {incidentAngles.map((a) => (
              <Tag
                key={a}
                onRemove={() =>
                  setIncidentAngles(incidentAngles.filter((x) => x !== a))
                }
                intent={inputIntent(["incident_angles"], anglesError)}
              >
                {a}°
              </Tag>
            ))}
          </div>
          <InputGroup
            id="angle-input"
            value={angleInputStr}
            onChange={(e) => setAngleInputStr(e.target.value)}
            onKeyDown={handleAngleInputKeyDown}
            placeholder="Type angle + Enter"
            style={{ width: 180 }}
          />
        </FormGroup>

        <Row>
          <FormGroup label="Sample interval (digi, ms)" labelInfo={rangeText(b("digi"))} {...fieldProps(["digi"])}>
            {num("digi", digi, setDigi)}
          </FormGroup>
          <FormGroup label="Infill factor" labelInfo={rangeText(b("infill_factor"))} {...fieldProps(["infill_factor"])}>
            {num("infill_factor", infillFactor, setInfillFactor)}
          </FormGroup>
          <FormGroup label="Pad samples" labelInfo={rangeText(b("pad_samples"))} {...fieldProps(["pad_samples"])}>
            {num("pad_samples", padSamples, setPadSamples)}
          </FormGroup>
        </Row>
      </SectionCard>

      {/* ── Section 3: Geology ── */}
      <SectionCard title="3 · Geology">
        <FormGroup label="Initial layer stdev (low / high)" labelInfo={listRange("initial_layer_stdev")} {...fieldProps(["initial_layer_stdev"])}>
          <Row>
            {num("initial_layer_stdev", initLayerLow, setInitLayerLow, { idx: 0, step: 0.1, label: "Initial layer stdev low" })}
            {num("initial_layer_stdev", initLayerHigh, setInitLayerHigh, { idx: 1, step: 0.1, label: "Initial layer stdev high" })}
          </Row>
        </FormGroup>

        <Row>
          <FormGroup
            label="Thickness min"
            labelInfo={rangeText(b("thickness_min"))}
            {...fieldProps(["thickness_min"], thicknessError)}
          >
            <NumericInput
              value={thicknessMin}
              onValueChange={setThicknessMin}
              {...b("thickness_min")}
              intent={inputIntent(["thickness_min"], thicknessError)}
              style={{ width: 120 }}
            />
          </FormGroup>
          <FormGroup label="Thickness max" labelInfo={rangeText(b("thickness_max"))} {...fieldProps(["thickness_max"])}>
            <NumericInput
              value={thicknessMax}
              onValueChange={setThicknessMax}
              {...b("thickness_max")}
              intent={inputIntent(["thickness_max"], thicknessError)}
              style={{ width: 120 }}
            />
          </FormGroup>
        </Row>

        <Row>
          <FormGroup label="Seabed depth (min / max)" labelInfo={listRange("seabed_min_depth")} {...fieldProps(["seabed_min_depth"])}>
            <Row>
              {num("seabed_min_depth", seabedMin, setSeabedMin, { idx: 0, label: "Seabed depth min" })}
              {num("seabed_min_depth", seabedMax, setSeabedMax, { idx: 1, label: "Seabed depth max" })}
            </Row>
          </FormGroup>
          <FormGroup label="Dip factor max" labelInfo={rangeText(b("dip_factor_max"))} {...fieldProps(["dip_factor_max"])}>
            {num("dip_factor_max", dipFactorMax, setDipFactorMax, { step: 0.1 })}
          </FormGroup>
        </Row>

        <FormGroup
          label="Number of faults (min / max)"
          labelInfo={
            <Tooltip content="Legacy draw: rng.integers(min, max) excludes max, so at most max − 1 faults are drawn in random mode.">
              <span style={{ borderBottom: "1px dotted #738694" }}>
                {`(${rangeText(b("min_number_faults")) ?? ""} / ${rangeText(b("max_number_faults")) ?? ""}; max is exclusive)`}
              </span>
            </Tooltip>
          }
          {...fieldProps(["min_number_faults", "max_number_faults"])}
        >
          <Row>
            {num("min_number_faults", minFaults, setMinFaults, { width: 100, label: "Min faults" })}
            {num("max_number_faults", maxFaults, setMaxFaults, { width: 100, label: "Max faults" })}
          </Row>
        </FormGroup>

        <FormGroup label="Max column height (low / high, m)" labelInfo={listRange("max_column_height")} {...fieldProps(["max_column_height"])}>
          <Row>
            {num("max_column_height", maxColLow, setMaxColLow, { idx: 0, step: 10, width: 130, label: "Max column height low" })}
            {num("max_column_height", maxColHigh, setMaxColHigh, { idx: 1, step: 10, width: 130, label: "Max column height high" })}
          </Row>
        </FormGroup>

        <Row>
          <FormGroup label="Sand layer thickness" labelInfo={rangeText(b("sand_layer_thickness"))} {...fieldProps(["sand_layer_thickness"])}>
            {num("sand_layer_thickness", sandLayerThickness, setSandLayerThickness, { width: 130 })}
          </FormGroup>
          <FormGroup
            label="Sand fraction min"
            labelInfo="(0.01–1)"
            {...fieldProps(["sand_layer_fraction.min"], sandFracError)}
          >
            <NumericInput
              value={sandFracMin}
              onValueChange={setSandFracMin}
              min={0.01}
              max={1}
              stepSize={0.01}
              minorStepSize={0.001}
              intent={inputIntent(["sand_layer_fraction.min"], sandFracError)}
              style={{ width: 130 }}
            />
          </FormGroup>
          <FormGroup label="Sand fraction max" labelInfo="(0.01–1)" {...fieldProps(["sand_layer_fraction.max"])}>
            <NumericInput
              value={sandFracMax}
              onValueChange={setSandFracMax}
              min={0.01}
              max={1}
              stepSize={0.01}
              minorStepSize={0.001}
              intent={inputIntent(["sand_layer_fraction.max"], sandFracError)}
              style={{ width: 130 }}
            />
          </FormGroup>
        </Row>

        <FormGroup
          label="Closure types"
          {...fieldProps(["closure_types"], closureError)}
        >
          <Row>
            <Checkbox
              label="Simple"
              checked={closureSimple}
              onChange={(e) =>
                setClosureSimple((e.target as HTMLInputElement).checked)
              }
            />
            <Checkbox
              label="Faulted"
              checked={closureFaulted}
              onChange={(e) =>
                setClosureFaulted((e.target as HTMLInputElement).checked)
              }
            />
            <Checkbox
              label="Onlap"
              checked={closureOnlap}
              onChange={(e) =>
                setClosureOnlap((e.target as HTMLInputElement).checked)
              }
            />
          </Row>
        </FormGroup>

        <Row>
          <FormGroup label="Min voxels (simple)" labelInfo={rangeText(b("min_closure_voxels_simple"))} {...fieldProps(["min_closure_voxels_simple"])}>
            {num("min_closure_voxels_simple", minVoxelsSimple, setMinVoxelsSimple, { width: 130 })}
          </FormGroup>
          <FormGroup label="Min voxels (faulted)" labelInfo={rangeText(b("min_closure_voxels_faulted"))} {...fieldProps(["min_closure_voxels_faulted"])}>
            {num("min_closure_voxels_faulted", minVoxelsFaulted, setMinVoxelsFaulted, { width: 130 })}
          </FormGroup>
          <FormGroup label="Min voxels (onlap)" labelInfo={rangeText(b("min_closure_voxels_onlap"))} {...fieldProps(["min_closure_voxels_onlap"])}>
            {num("min_closure_voxels_onlap", minVoxelsOnlap, setMinVoxelsOnlap, { width: 130 })}
          </FormGroup>
        </Row>
      </SectionCard>

      {/* ── Section 4: Seismic ── */}
      <SectionCard title="4 · Seismic">
        <FormGroup label="Signal-to-noise ratio, dB (min / mode / max)" labelInfo={listRange("signal_to_noise_ratio_db")} {...fieldProps(["signal_to_noise_ratio_db"])}>
          <Row>
            {num("signal_to_noise_ratio_db", snrLeft, setSnrLeft, { idx: 0, step: 0.5, placeholder: "Left", label: "SNR min" })}
            {num("signal_to_noise_ratio_db", snrMode, setSnrMode, { idx: 1, step: 0.5, placeholder: "Mode", label: "SNR mode" })}
            {num("signal_to_noise_ratio_db", snrRight, setSnrRight, { idx: 2, step: 0.5, placeholder: "Right", label: "SNR max" })}
          </Row>
        </FormGroup>

        <Row>
          <FormGroup label="Low-cut range (Hz)" labelInfo={listRange("bandwidth_low")} {...fieldProps(["bandwidth_low"])}>
            <Row>
              {num("bandwidth_low", bwLowLow, setBwLowLow, { idx: 0, step: 0.5, width: 100, label: "Low-cut min" })}
              {num("bandwidth_low", bwLowHigh, setBwLowHigh, { idx: 1, step: 0.5, width: 100, label: "Low-cut max" })}
            </Row>
          </FormGroup>
          <FormGroup label="High-cut range (Hz)" labelInfo={listRange("bandwidth_high")} {...fieldProps(["bandwidth_high"])}>
            <Row>
              {num("bandwidth_high", bwHighLow, setBwHighLow, { idx: 0, step: 0.5, width: 100, label: "High-cut min" })}
              {num("bandwidth_high", bwHighHigh, setBwHighHigh, { idx: 1, step: 0.5, width: 100, label: "High-cut max" })}
            </Row>
          </FormGroup>
          <FormGroup label="Bandwidth order" labelInfo={rangeText(b("bandwidth_ord"))} {...fieldProps(["bandwidth_ord"])}>
            {num("bandwidth_ord", bwOrd, setBwOrd, { width: 100 })}
          </FormGroup>
        </Row>
      </SectionCard>
      {/* ── Section 5: Flags ── */}
      <SectionCard title="5 · Flags">
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: "4px 24px",
          }}
        >
          <Switch
            label="Extra QC plots"
            checked={extraQcPlots}
            onChange={(e) => setExtraQcPlots((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Verbose"
            checked={verbose}
            onChange={(e) => setVerbose((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Partial voxels"
            checked={partialVoxels}
            onChange={(e) => setPartialVoxels((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Variable shale N:G"
            checked={variableShaleNg}
            onChange={(e) => setVariableShaleNg((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Basin floor fans"
            checked={basinFloorFans}
            onChange={(e) => setBasinFloorFans((e.target as HTMLInputElement).checked)}
          />
          <Tooltip content="Deprecated — channels are always disabled" placement="top">
            <Switch
              label="Include channels"
              checked={false}
              disabled
              onChange={() => { /* deprecated, always false */ }}
            />
          </Tooltip>
          <Switch
            label="Include salt"
            checked={includeSalt}
            onChange={(e) => setIncludeSalt((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Write to HDF"
            checked={writeToHdf}
            onChange={(e) => setWriteToHdf((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Broadband QC volume"
            checked={broadbandQcVolume}
            onChange={(e) => setBroadbandQcVolume((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Model QC volumes"
            checked={modelQcVolumes}
            onChange={(e) => setModelQcVolumes((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Multiprocess BP"
            checked={multiprocessBp}
            onChange={(e) => setMultiprocessBp((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Model store in memory"
            checked={modelStoreInMemory}
            onChange={(e) => setModelStoreInMemory((e.target as HTMLInputElement).checked)}
          />
          <Switch
            label="Cleanup intermediates"
            checked={cleanupIntermediates}
            onChange={(e) => setCleanupIntermediates((e.target as HTMLInputElement).checked)}
          />
        </div>
      </SectionCard>

      {/* ── Validation summary + actions ── */}
      {validationError && (
        <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginBottom: 12 }} title="Live validation unavailable">
          {validationError}. The server re-checks the config when you launch.
        </Callout>
      )}
      {serverErrorCount > 0 && (
        <Callout intent={Intent.DANGER} icon="error" style={{ marginBottom: 12 }} title={`${serverErrorCount} problem${serverErrorCount === 1 ? "" : "s"} to fix before launching`}>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {Object.entries(serverErrors).map(([k, m]) => (
              <li key={k}>
                {k !== "_" && <code>{k}</code>} {m}
              </li>
            ))}
          </ul>
        </Callout>
      )}
      {unshownWarnings.length > 0 && (
        <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginBottom: 12 }} title="Warnings (launch allowed)">
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {unshownWarnings.map(([k, m]) => (
              <li key={k}>
                <code>{k}</code> {m}
              </li>
            ))}
          </ul>
        </Callout>
      )}
      <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
        <Button icon="reset" onClick={handleLoadDefaults} disabled={submitting}>
          Load defaults
        </Button>
        <Tooltip
          content={blocked ? "Fix the errors above first" : "Launch the simulation"}
          disabled={!blocked}
        >
          <Button
            intent={Intent.SUCCESS}
            icon="play"
            large
            loading={submitting}
            disabled={blocked}
            onClick={handleSubmit}
          >
            Run simulation
          </Button>
        </Tooltip>
        {validating && <Tag minimal icon="refresh">Validating…</Tag>}
        {!validating && !validationError && !blocked && <Tag minimal intent={Intent.SUCCESS} icon="tick">Config valid</Tag>}
        {submitError && (
          <Tag intent={Intent.DANGER} minimal>
            {submitError}
          </Tag>
        )}
      </div>
    </div>
  );
}

/** Config keys that have an input on this form (others are listed in the summary only). */
const SHOWN_FIELDS = [
  "project", "project_folder", "work_folder", "run_id", "seed", "cube_shape", "incident_angles", "digi",
  "infill_factor", "pad_samples", "initial_layer_stdev", "thickness_min", "thickness_max", "seabed_min_depth",
  "dip_factor_max", "min_number_faults", "max_number_faults", "max_column_height", "sand_layer_thickness",
  "sand_layer_fraction", "closure_types", "min_closure_voxels_simple", "min_closure_voxels_faulted",
  "min_closure_voxels_onlap", "signal_to_noise_ratio_db", "bandwidth_low", "bandwidth_high", "bandwidth_ord",
];
