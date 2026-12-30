/**
 * Design & Generate — the one page for setting up a model.
 *
 * Inputs are grouped by the result they change (geology, traps, rock
 * properties, angle stacks, pre-stack gathers).  Each group's preview updates
 * automatically from exactly those inputs; controls that only steer a preview
 * are marked "Preview only".  Generate submits the same config (and seed) the
 * previews were drawn with.
 */
import React from "react";
import {
  Button,
  Callout,
  Card,
  Checkbox,
  Collapse,
  Elevation,
  FormGroup,
  HTMLSelect,
  InputGroup,
  Intent,
  NumericInput,
  Spinner,
  Switch,
  Tag,
} from "@blueprintjs/core";
import {
  ApiError,
  fetchModels,
  previewAvo,
  previewBandpass,
  previewGather,
  previewRpmTrends,
  previewWedge,
  submitRun,
  validateConfig,
} from "../api/client";
import useDebounced, { useDebouncedRequest } from "../hooks/useDebounced";
import type { SimulationConfig } from "../types/simulation";
import type { FieldMessages } from "../types/review";
import { AvoChart, RpmTrendsChart } from "./PhysicsPreview";
import { WedgeChart } from "./WedgePreview";
import GeometryPreview from "./GeometryPreview";
import { BandpassChart, GatherChart } from "./SeismicCharts";
import { geometryFromConfig, loadConfigDraft, saveConfigDraft } from "./configDraft";
import { DEFAULT_CONFIG, LEGACY_SWITCHES, RESULTS, gatherAngles, getPath, newSeed, setPath } from "./resultInputs";
import type { ResultDefinition, ResultId } from "./resultInputs";

type Fluid = "gas" | "oil" | "brine";
type Update = (path: string, value: unknown) => void;

const VALIDATE_DEBOUNCE_MS = 400;
const ANGLE_LABELS = ["Near", "Mid", "Far", "Angle 4", "Angle 5"];
export const PROJECT_FOLDER_KEY = "synthoseis_project_folder";

/** Draft from a previous visit merged over the defaults, always with a concrete seed. */
export function initialConfig(): SimulationConfig {
  const draft = (loadConfigDraft() ?? {}) as Partial<SimulationConfig>;
  const known = Object.fromEntries(
    Object.entries(draft).filter(([k, v]) => k in DEFAULT_CONFIG || (k === "seed" && typeof v === "number"))
  );
  const cfg = { ...DEFAULT_CONFIG, ...known } as SimulationConfig;
  if (!cfg.project_folder) cfg.project_folder = DEFAULT_CONFIG.project_folder;
  cfg.work_folder = cfg.project_folder;
  cfg.angle_gathers = { ...DEFAULT_CONFIG.angle_gathers!, ...(cfg.angle_gathers ?? {}) };
  if (typeof cfg.seed !== "number") cfg.seed = newSeed();
  return cfg;
}

/** Errors under any of `paths` (a path also covers its elements: "bandwidth_low" -> "bandwidth_low.1"). */
export function errorsFor(errors: FieldMessages, paths: string[]): string[] {
  return Object.entries(errors)
    .filter(([k]) => paths.some((p) => k === p || k.startsWith(p + ".")))
    .map(([, m]) => m);
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

interface NumProps {
  label: string;
  path: string;
  config: SimulationConfig;
  update: Update;
  errors: FieldMessages;
  unit?: string;
  step?: number;
  min?: number;
  max?: number;
  width?: number;
  /** Keep the label for screen readers only (inside a labelled min/max pair). */
  hideLabel?: boolean;
}

function Num({ label, path, config, update, errors, unit, step = 1, min, max, width = 90, hideLabel }: NumProps) {
  const msgs = errorsFor(errors, [path]);
  return (
    <FormGroup
      label={hideLabel ? undefined : label}
      labelInfo={unit}
      intent={msgs.length ? Intent.DANGER : Intent.NONE}
      helperText={msgs.length ? msgs.join("; ") : undefined}
      style={{ margin: 0 }}
    >
      <NumericInput
        aria-label={label}
        value={getPath(config, path) as number}
        onValueChange={(v) => isFinite(v) && update(path, v)}
        stepSize={step}
        majorStepSize={step * 10}
        minorStepSize={step < 1 ? step / 10 : null}
        min={min}
        max={max}
        intent={msgs.length ? Intent.DANGER : Intent.NONE}
        style={{ width }}
      />
    </FormGroup>
  );
}

/** A min / max pair stored at two config paths; `group` also collects errors on the parent key. */
function RangeNum({ paths, group, ...props }: Omit<NumProps, "path"> & { paths: [string, string]; group?: string }) {
  const msgs = errorsFor(props.errors, group ? [group] : paths);
  return (
    <FormGroup
      label={props.label}
      labelInfo={props.unit}
      intent={msgs.length ? Intent.DANGER : Intent.NONE}
      helperText={msgs.length ? msgs.join("; ") : undefined}
      style={{ margin: 0 }}
    >
      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
        <Num {...props} label={`${props.label} min`} path={paths[0]} errors={{}} unit={undefined} hideLabel />
        <span style={{ color: "#a7b6c2" }}>to</span>
        <Num {...props} label={`${props.label} max`} path={paths[1]} errors={{}} unit={undefined} hideLabel />
      </div>
    </FormGroup>
  );
}

function Inputs({ children }: { children: React.ReactNode }) {
  return <div style={{ display: "flex", flexWrap: "wrap", gap: "12px 16px", alignItems: "flex-start" }}>{children}</div>;
}

function PreviewOnly() {
  return (
    <Tag minimal intent={Intent.WARNING} style={{ marginLeft: 6 }}>
      Preview only — not used by the run
    </Tag>
  );
}

function ResultCard({
  index,
  result,
  inputs,
  preview,
  previewNote,
  off,
}: {
  index: number;
  result: ResultDefinition;
  inputs: React.ReactNode;
  preview: React.ReactNode;
  previewNote?: React.ReactNode;
  off?: boolean;
}) {
  return (
    <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }} aria-label={result.title}>
      <div style={{ display: "flex", gap: 8, alignItems: "baseline", flexWrap: "wrap" }}>
        <h3 className="bp5-heading" style={{ margin: 0 }}>
          {index} · {result.title}
        </h3>
        {off && <Tag intent={Intent.NONE}>Off — not generated</Tag>}
      </div>
      <p style={{ fontSize: 12, color: "#a7b6c2", margin: "4px 0 12px" }}>
        Writes {result.outputs.map((o) => <code key={o} style={{ marginRight: 6 }}>{o}</code>)}
        {result.builtFrom.length > 0 && <> · built from {result.builtFrom.map((id) => RESULTS[id].title.toLowerCase()).join(" and ")}</>}
      </p>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 20 }}>
        <div style={{ flex: "1 1 300px", minWidth: 260 }}>
          <h5 className="bp5-heading" style={{ marginTop: 0 }}>Inputs</h5>
          {inputs}
        </div>
        <div style={{ flex: "2 1 520px", minWidth: 0 }}>
          <h5 className="bp5-heading" style={{ marginTop: 0 }}>Preview</h5>
          {previewNote && <p style={{ fontSize: 12, color: "#a7b6c2", marginTop: -4 }}>{previewNote}</p>}
          {preview}
        </div>
      </div>
    </Card>
  );
}

function RequestState({ loading, error, blocked }: { loading: boolean; error: string | null; blocked?: string[] }) {
  if (blocked && blocked.length > 0) {
    return (
      <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginBottom: 8 }}>
        Fix the highlighted inputs to update this preview.
      </Callout>
    );
  }
  return (
    <>
      {loading && <Spinner size={16} />}
      {error && (
        <Callout intent={Intent.DANGER} icon="error" style={{ marginBottom: 8 }}>
          {error}
        </Callout>
      )}
    </>
  );
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function DesignPanel({ onNavigate }: { onNavigate?: (hash: string) => void }): React.ReactElement {
  const [config, setConfig] = React.useState<SimulationConfig>(initialConfig);
  const [runId, setRunId] = React.useState("");
  const [models, setModels] = React.useState<string[]>([]);
  const [errors, setErrors] = React.useState<FieldMessages>({});
  const [warnings, setWarnings] = React.useState<FieldMessages>({});
  const [validating, setValidating] = React.useState(false);
  const [validationError, setValidationError] = React.useState<string | null>(null);
  const [submitting, setSubmitting] = React.useState(false);
  const [submitError, setSubmitError] = React.useState<string | null>(null);
  const [showOptions, setShowOptions] = React.useState(false);

  // Preview-only controls (never sent to the run).
  const [depthM, setDepthM] = React.useState(2000);
  const [trendMaxM, setTrendMaxM] = React.useState(5000);
  const [fluid, setFluid] = React.useState<Fluid>("gas");
  const [wedgeMaxMs, setWedgeMaxMs] = React.useState(60);
  const [wedgeAngleIdx, setWedgeAngleIdx] = React.useState(0);
  const [gatherThicknessMs, setGatherThicknessMs] = React.useState(20);

  const update: Update = React.useCallback((path, value) => {
    setConfig((c) => {
      const next = setPath(c, path, value);
      return path === "project_folder" ? { ...next, work_folder: value as string } : next;
    });
  }, []);

  React.useEffect(() => {
    fetchModels()
      .then(setModels)
      .catch((err) => setValidationError(`Could not load rock-physics models: ${err instanceof Error ? err.message : String(err)}`));
  }, []);

  // Validate (and remember) the config once typing settles.
  const configKey = useDebounced(JSON.stringify(config), VALIDATE_DEBOUNCE_MS);
  React.useEffect(() => {
    const cfg = JSON.parse(configKey) as SimulationConfig;
    saveConfigDraft(cfg);
    let cancelled = false;
    setValidating(true);
    validateConfig({ ...cfg, run_id: runId || undefined })
      .then((res) => {
        if (cancelled) return;
        setErrors(res?.errors ?? {});
        setWarnings(res?.warnings ?? {});
        setValidationError(null);
      })
      .catch((err) => !cancelled && setValidationError(err instanceof Error ? err.message : String(err)))
      .finally(() => !cancelled && setValidating(false));
    return () => {
      cancelled = true;
    };
  }, [configKey, runId]);

  const blockedBy = (id: ResultId, extra: string[] = []) => errorsFor(errors, [...RESULTS[id].inputs, ...extra]);
  const common = { config, update, errors };
  const gather = config.angle_gathers ?? DEFAULT_CONFIG.angle_gathers!;
  const gAngles = gatherAngles(gather.angle_min, gather.angle_max, gather.angle_step);
  const filter = { bandwidth_low: config.bandwidth_low, bandwidth_high: config.bandwidth_high, bandwidth_ord: config.bandwidth_ord };
  const filterBlocked = errorsFor(errors, ["bandwidth_low", "bandwidth_high", "bandwidth_ord", "digi"]);

  // ---- Previews -----------------------------------------------------------
  const trends = useDebouncedRequest(
    JSON.stringify(["trends", config.project, trendMaxM]),
    () => previewRpmTrends({ rpm: config.project, z_min: 0, z_max: trendMaxM, z_step: Math.max(5, trendMaxM / 200) }),
    400,
    !!config.project
  );
  const avoBlocked = errorsFor(errors, ["project", "incident_angles"]);
  const avo = useDebouncedRequest(
    JSON.stringify(["avo", config.project, depthM, config.incident_angles]),
    () => previewAvo({ rpm: config.project, depth_m: depthM, incident_angles: config.incident_angles, include_reference_classes: true }),
    400,
    avoBlocked.length === 0
  );
  const bandpass = useDebouncedRequest(
    JSON.stringify(["bandpass", filter, config.digi]),
    () => previewBandpass({ ...filter, digi: config.digi }),
    400,
    filterBlocked.length === 0
  );
  const wedgeBlocked = [...filterBlocked, ...avoBlocked];
  const wedge = useDebouncedRequest(
    JSON.stringify(["wedge", config.project, depthM, fluid, wedgeMaxMs, config.incident_angles, filter, config.digi]),
    () =>
      previewWedge({
        rpm: config.project, depth_m: depthM, fluid, incident_angles: config.incident_angles.slice(0, 5),
        min_thickness_ms: 0, max_thickness_ms: wedgeMaxMs, digi: config.digi, ...filter,
      }),
    400,
    wedgeBlocked.length === 0
  );
  const gatherBlocked = [...filterBlocked, ...errorsFor(errors, ["angle_gathers", "project"])];
  const gatherPreview = useDebouncedRequest(
    JSON.stringify(["gather", config.project, depthM, fluid, gatherThicknessMs, gather.angle_min, gather.angle_max, gather.angle_step, filter, config.digi]),
    () =>
      previewGather({
        rpm: config.project, depth_m: depthM, fluid, thickness_ms: gatherThicknessMs,
        angle_min: gather.angle_min, angle_max: gather.angle_max, angle_step: gather.angle_step,
        ...filter, digi: config.digi,
      }),
    400,
    gatherBlocked.length === 0 && gAngles.length > 0
  );

  // ---- Generate -----------------------------------------------------------
  const errorCount = Object.keys(errors).length;
  async function handleGenerate() {
    setSubmitting(true);
    setSubmitError(null);
    try {
      const res = await submitRun({ ...config, run_id: runId || undefined });
      try {
        localStorage.setItem(PROJECT_FOLDER_KEY, config.project_folder);
      } catch {
        /* the Results page just starts empty */
      }
      (onNavigate ?? ((h: string) => { window.location.hash = h; }))(`#/runs/${encodeURIComponent(res.run_id)}/logs`);
    } catch (err) {
      if (err instanceof ApiError && Object.keys(err.fields).length > 0) setErrors(err.fields);
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  const [nx, ny, nt] = config.cube_shape;
  const canGenerate = errorCount === 0 && !validating && !!config.project_folder.trim();
  const status = validating ? "Checking inputs…" : errorCount ? `${errorCount} input problem${errorCount > 1 ? "s" : ""}` : "Inputs OK";
  const gatherBytes = gAngles.length * nx * ny * nt * 4;

  return (
    <div style={{ padding: 16, maxWidth: 1400, margin: "0 auto" }}>
      <h2 style={{ margin: "0 0 4px" }}>Design &amp; Generate</h2>
      <p style={{ color: "#a7b6c2", marginTop: 0 }}>
        Each card is one result: its inputs on the left, a live preview on the right. Previews update by themselves.
        <strong> Generate</strong> builds the full model with exactly these inputs and this seed.
      </p>

      {/* ── Slim sticky bar: always one click from Generate ── */}
      <div
        style={{
          position: "sticky", top: 0, zIndex: 5, display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap",
          padding: "8px 12px", marginBottom: 8, background: "#252a31", borderBottom: "1px solid #394b59",
        }}
      >
        <Button intent={Intent.PRIMARY} icon="play" onClick={handleGenerate} loading={submitting} disabled={!canGenerate}>
          Generate
        </Button>
        <span style={{ fontSize: 12, color: errorCount ? "#ff7373" : "#a7b6c2" }} aria-live="polite">
          {status} · seed {config.seed} · {nx} × {ny} × {nt}
          {gather.enabled ? ` · stacks + ${gAngles.length}-angle gathers` : " · stacks"}
        </span>
      </div>

      {/* ── Run settings ── */}
      <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }} aria-label="Run settings">
        <Inputs>
          <FormGroup
            label="Output folder"
            labelFor="project-folder"
            intent={errorsFor(errors, ["project_folder"]).length ? Intent.DANGER : Intent.NONE}
            helperText={errorsFor(errors, ["project_folder", "work_folder"]).join("; ") || undefined}
            style={{ margin: 0, flex: "1 1 260px" }}
          >
            <InputGroup id="project-folder" value={config.project_folder} onChange={(e) => update("project_folder", e.target.value)} />
          </FormGroup>
          <FormGroup label="Run ID" labelInfo="(optional)" labelFor="run-id" helperText={errors.run_id} intent={errors.run_id ? Intent.DANGER : Intent.NONE} style={{ margin: 0 }}>
            <InputGroup id="run-id" value={runId} placeholder="auto" onChange={(e) => setRunId(e.target.value)} style={{ width: 140 }} />
          </FormGroup>
          <FormGroup label="Seed" helperText={errors.seed} style={{ margin: 0 }}>
            <div style={{ display: "flex", gap: 4 }}>
              <NumericInput
                aria-label="Seed"
                value={config.seed ?? 0}
                min={0}
                onValueChange={(v) => isFinite(v) && update("seed", Math.floor(v))}
                style={{ width: 120 }}
              />
              <Button icon="random" title="New random realization" aria-label="New seed" onClick={() => update("seed", newSeed())} />
            </div>
          </FormGroup>
          <FormGroup label="Cube size" labelInfo="(inlines × crosslines × samples)" style={{ margin: 0 }}>
            <div style={{ display: "flex", gap: 4 }}>
              {[0, 1, 2].map((i) => (
                <Num key={i} {...common} label={["Inlines", "Crosslines", "Time samples"][i]} path={`cube_shape.${i}`} width={80} />
              ))}
            </div>
          </FormGroup>
          <Num {...common} label="Sample interval" unit="(ms)" path="digi" width={70} />
        </Inputs>
        {submitError && (
          <Callout intent={Intent.DANGER} icon="error" style={{ marginTop: 8 }} title="Could not start the run">
            {submitError}
          </Callout>
        )}
        {validationError && (
          <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginTop: 8 }}>
            Inputs could not be checked: {validationError}
          </Callout>
        )}
        {errorCount > 0 && (
          <Callout intent={Intent.DANGER} icon="error" style={{ marginTop: 8 }} title="Fix before generating">
            <ul style={{ margin: 0, paddingLeft: 18 }}>
              {Object.entries(errors).map(([k, m]) => (
                <li key={k}>
                  <code>{k}</code>: {m}
                </li>
              ))}
            </ul>
          </Callout>
        )}
        {Object.keys(warnings).length > 0 && (
          <Callout intent={Intent.WARNING} icon="warning-sign" style={{ marginTop: 8 }}>
            {Object.entries(warnings).map(([k, m]) => (
              <div key={k}>
                <code>{k}</code>: {m}
              </div>
            ))}
          </Callout>
        )}
      </Card>

      {/* ── 1 Geology ── */}
      <ResultCard
        index={1}
        result={RESULTS.geology}
        inputs={
          <Inputs>
            <RangeNum {...common} label="Layer thickness" unit="(samples)" paths={["thickness_min", "thickness_max"]} />
            <RangeNum {...common} label="Base horizon roughness" unit="(std dev)" group="initial_layer_stdev" paths={["initial_layer_stdev.0", "initial_layer_stdev.1"]} step={0.5} />
            <RangeNum {...common} label="Seabed depth" unit="(samples)" group="seabed_min_depth" paths={["seabed_min_depth.0", "seabed_min_depth.1"]} />
            <Num {...common} label="Max dip factor" path="dip_factor_max" step={0.1} />
            <RangeNum {...common} label="Number of faults" paths={["min_number_faults", "max_number_faults"]} />
            <Num {...common} label="Sand layer thickness" unit="(layers)" path="sand_layer_thickness" />
            <RangeNum {...common} label="Sand fraction" group="sand_layer_fraction" paths={["sand_layer_fraction.min", "sand_layer_fraction.max"]} step={0.01} />
            <Switch label="Salt bodies" checked={config.include_salt} onChange={(e) => update("include_salt", (e.target as HTMLInputElement).checked)} />
            <Switch label="Basin-floor fans" checked={config.basin_floor_fans} onChange={(e) => update("basin_floor_fans", (e.target as HTMLInputElement).checked)} />
          </Inputs>
        }
        previewNote={<>A representative small cube drawn with the run's seed ({config.seed}). The full run uses the cube size above, so its realization differs in detail but follows the same settings.</>}
        preview={
          blockedBy("geology").length > 0 ? (
            <RequestState loading={false} error={null} blocked={blockedBy("geology")} />
          ) : (
            <GeometryPreview geometry={geometryFromConfig(config)} seed={config.seed} autoRun />
          )
        }
      />

      {/* ── 2 Traps ── */}
      <ResultCard
        index={2}
        result={RESULTS.traps}
        inputs={
          <Inputs>
            <FormGroup label="Closure types" helperText={errorsFor(errors, ["closure_types"]).join("; ") || undefined} intent={errorsFor(errors, ["closure_types"]).length ? Intent.DANGER : Intent.NONE} style={{ margin: 0 }}>
              {(["simple", "faulted", "onlap"] as const).map((t) => (
                <Checkbox
                  key={t}
                  inline
                  label={{ simple: "4-way (simple)", faulted: "Fault (3-way)", onlap: "Stratigraphic (onlap)" }[t]}
                  checked={config.closure_types.includes(t)}
                  onChange={(e) =>
                    update(
                      "closure_types",
                      (e.target as HTMLInputElement).checked
                        ? [...config.closure_types, t]
                        : config.closure_types.filter((x) => x !== t)
                    )
                  }
                />
              ))}
            </FormGroup>
            <Num {...common} label="Min size, 4-way" unit="(voxels)" path="min_closure_voxels_simple" step={100} />
            <Num {...common} label="Min size, fault" unit="(voxels)" path="min_closure_voxels_faulted" step={100} />
            <Num {...common} label="Min size, onlap" unit="(voxels)" path="min_closure_voxels_onlap" step={100} />
            <RangeNum {...common} label="Max column height" unit="(m)" group="max_column_height" paths={["max_column_height.0", "max_column_height.1"]} step={10} />
          </Inputs>
        }
        preview={
          <Callout icon="info-sign">
            No fast preview: traps are found by flood-filling the full 3-D model during the run. Their counts and sizes are
            recorded with the run and shown next to the closure outputs in Results.
          </Callout>
        }
      />

      {/* ── 3 Rock properties ── */}
      <ResultCard
        index={3}
        result={RESULTS.rock}
        inputs={
          <Inputs>
            <FormGroup label="Rock-physics model" labelFor="rpm" helperText={errors.project} intent={errors.project ? Intent.DANGER : Intent.NONE} style={{ margin: 0 }}>
              <HTMLSelect id="rpm" value={config.project} onChange={(e) => update("project", e.target.value)} options={models.length ? models : [config.project]} />
            </FormGroup>
            <Switch label="Mix properties in voxels that span layers" checked={config.partial_voxels} onChange={(e) => update("partial_voxels", (e.target as HTMLInputElement).checked)} />
            <Switch label="Laterally varying shale net-to-gross" checked={config.variable_shale_ng} onChange={(e) => update("variable_shale_ng", (e.target as HTMLInputElement).checked)} />
            <div style={{ width: "100%", borderTop: "1px solid #394b59", paddingTop: 8 }}>
              <FormGroup label={<>Reservoir depth for AVO, wedge and gather<PreviewOnly /></>} labelInfo="(m)" style={{ margin: 0 }}>
                <NumericInput aria-label="Preview depth (m)" value={depthM} min={0} max={20000} stepSize={100} majorStepSize={1000} onValueChange={(v) => isFinite(v) && setDepthM(v)} style={{ width: 100 }} />
              </FormGroup>
              <FormGroup label={<>Trend plot depth<PreviewOnly /></>} labelInfo="(m)" style={{ margin: "8px 0 0" }}>
                <NumericInput aria-label="Trend max depth (m)" value={trendMaxM} min={100} max={20000} stepSize={500} majorStepSize={5000} onValueChange={(v) => isFinite(v) && v > 0 && setTrendMaxM(v)} style={{ width: 100 }} />
              </FormGroup>
            </div>
          </Inputs>
        }
        previewNote={<>Depth trends of model “{config.project}”, and shale over brine/oil/gas sand at {depthM} m for the stack angles {config.incident_angles.join(", ")}°.</>}
        preview={
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: 12 }}>
            <div>
              <RequestState loading={trends.loading} error={trends.error} />
              {trends.data && <RpmTrendsChart data={trends.data} />}
            </div>
            <div>
              <RequestState loading={avo.loading} error={avo.error} blocked={avoBlocked} />
              {avo.data && <AvoChart data={avo.data} />}
            </div>
          </div>
        }
      />

      {/* ── 4 Angle stacks ── */}
      <ResultCard
        index={4}
        result={RESULTS.stacks}
        inputs={
          <Inputs>
            <FormGroup label="Stack angles" labelInfo="(°)" helperText={errorsFor(errors, ["incident_angles"]).join("; ") || undefined} intent={errorsFor(errors, ["incident_angles"]).length ? Intent.DANGER : Intent.NONE} style={{ margin: 0, width: "100%" }}>
              <div style={{ display: "flex", gap: 6 }}>
                {config.incident_angles.map((_, i) => (
                  <Num key={i} {...common} label={ANGLE_LABELS[i]} path={`incident_angles.${i}`} width={70} errors={{}} />
                ))}
              </div>
            </FormGroup>
            <RangeNum {...common} label="Low-cut" unit="(Hz)" group="bandwidth_low" paths={["bandwidth_low.0", "bandwidth_low.1"]} step={0.5} width={75} />
            <RangeNum {...common} label="High-cut" unit="(Hz)" group="bandwidth_high" paths={["bandwidth_high.0", "bandwidth_high.1"]} step={0.5} width={75} />
            <Num {...common} label="Filter order" path="bandwidth_ord" width={70} />
            <FormGroup label="Signal-to-noise" labelInfo="(dB: min / most likely / max)" helperText={errorsFor(errors, ["signal_to_noise_ratio_db"]).join("; ") || undefined} intent={errorsFor(errors, ["signal_to_noise_ratio_db"]).length ? Intent.DANGER : Intent.NONE} style={{ margin: 0 }}>
              <div style={{ display: "flex", gap: 6 }}>
                {[0, 1, 2].map((i) => (
                  <Num key={i} {...common} label={["SNR min", "SNR mode", "SNR max"][i]} path={`signal_to_noise_ratio_db.${i}`} step={0.5} width={75} errors={{}} />
                ))}
              </div>
            </FormGroup>
            <div style={{ width: "100%", borderTop: "1px solid #394b59", paddingTop: 8, display: "flex", gap: 12, flexWrap: "wrap" }}>
              <FormGroup label={<>Wedge fluid<PreviewOnly /></>} style={{ margin: 0 }}>
                <HTMLSelect aria-label="Wedge fluid" value={fluid} onChange={(e) => setFluid(e.target.value as Fluid)} options={["gas", "oil", "brine"]} />
              </FormGroup>
              <FormGroup label="Wedge max thickness" labelInfo="(ms)" style={{ margin: 0 }}>
                <NumericInput aria-label="Wedge max thickness (ms)" value={wedgeMaxMs} min={1} max={500} onValueChange={(v) => isFinite(v) && v > 0 && setWedgeMaxMs(v)} style={{ width: 80 }} />
              </FormGroup>
              <FormGroup label="Wedge angle shown" style={{ margin: 0 }}>
                <HTMLSelect
                  aria-label="Wedge angle shown"
                  value={Math.min(wedgeAngleIdx, config.incident_angles.length - 1)}
                  onChange={(e) => setWedgeAngleIdx(Number(e.target.value))}
                  options={config.incident_angles.map((a, n) => ({ value: n, label: `${ANGLE_LABELS[n]} ${a}°` }))}
                />
              </FormGroup>
            </div>
          </Inputs>
        }
        previewNote={
          <>
            The bandpass filter every stack goes through: each run draws its low-cut and high-cut from the ranges, so all runs
            lie between “widest” and “narrowest”. The wedge uses the typical filter (noise is not shown).
          </>
        }
        preview={
          <>
            <RequestState loading={bandpass.loading} error={bandpass.error} blocked={filterBlocked} />
            {bandpass.data && <BandpassChart data={bandpass.data} />}
            <RequestState loading={wedge.loading} error={wedge.error} blocked={filterBlocked.length ? [] : avoBlocked} />
            {wedge.data && <WedgeChart data={wedge.data} angleIdx={Math.min(wedgeAngleIdx, wedge.data.angles_deg.length - 1)} />}
          </>
        }
      />

      {/* ── 5 Pre-stack gathers ── */}
      <ResultCard
        index={5}
        result={RESULTS.gathers}
        off={!gather.enabled}
        inputs={
          <Inputs>
            <Switch
              label="Generate pre-stack angle gathers"
              checked={gather.enabled}
              onChange={(e) => update("angle_gathers.enabled", (e.target as HTMLInputElement).checked)}
            />
            <Num {...common} label="First angle" unit="(°)" path="angle_gathers.angle_min" step={1} width={75} />
            <Num {...common} label="Last angle" unit="(°)" path="angle_gathers.angle_max" step={1} width={75} />
            <Num {...common} label="Angle interval" unit="(°)" path="angle_gathers.angle_step" step={0.5} width={75} />
            <p style={{ fontSize: 12, color: "#a7b6c2", margin: 0, width: "100%" }}>
              {gAngles.length} angles
              {gAngles.length > 0 && <>: {gAngles.length > 8 ? `${gAngles.slice(0, 3).join(", ")}, …, ${gAngles[gAngles.length - 1]}` : gAngles.join(", ")}°</>}.
              {gather.enabled && <> About {(gatherBytes / 1e9).toFixed(1)} GB uncompressed for this cube.</>} Uses the same
              filter and noise level as the angle stacks (card 4).
            </p>
            <div style={{ width: "100%", borderTop: "1px solid #394b59", paddingTop: 8 }}>
              <FormGroup label={<>Reservoir thickness<PreviewOnly /></>} labelInfo="(ms)" style={{ margin: 0 }}>
                <NumericInput aria-label="Gather reservoir thickness (ms)" value={gatherThicknessMs} min={0} max={200} onValueChange={(v) => isFinite(v) && v >= 0 && setGatherThicknessMs(v)} style={{ width: 80 }} />
              </FormGroup>
            </div>
          </Inputs>
        }
        previewNote={<>Shale / {fluid} sand / shale at {depthM} m, one trace per gather angle, typical filter, no noise.</>}
        preview={
          <>
            <RequestState loading={gatherPreview.loading} error={gatherPreview.error} blocked={gatherBlocked} />
            {gatherPreview.data && (
              <GatherChart angles={gatherPreview.data.angles_deg} timeMs={gatherPreview.data.time_ms} traces={gatherPreview.data.traces} height={360} zoomToSignal />
            )}
          </>
        }
      />

      {/* ── Output options ── */}
      <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
        <Button minimal icon={showOptions ? "chevron-down" : "chevron-right"} onClick={() => setShowOptions((v) => !v)}>
          Extra outputs and advanced settings
        </Button>
        <Collapse isOpen={showOptions}>
          <div style={{ paddingTop: 8 }}>
            <Inputs>
              <Switch label="QC volumes (Vp, Vs, density, raw reflectivity, 0° and 45° stacks)" checked={config.model_qc_volumes} onChange={(e) => update("model_qc_volumes", (e.target as HTMLInputElement).checked)} />
              <Switch label="Broadband (4–90 Hz) QC stacks" checked={config.broadband_qc_volume} onChange={(e) => update("broadband_qc_volume", (e.target as HTMLInputElement).checked)} />
              <Switch label="Extra QC plots" checked={config.extra_qc_plots} onChange={(e) => update("extra_qc_plots", (e.target as HTMLInputElement).checked)} />
            </Inputs>
            <h5 className="bp5-heading" style={{ marginTop: 12 }}>Advanced</h5>
            <Inputs>
              <Num {...common} label="Horizon oversampling" unit="(infill factor)" path="infill_factor" />
              <Num {...common} label="Edge padding" unit="(samples)" path="pad_samples" />
              <FormGroup label="Zoeppritz form" style={{ margin: 0 }}>
                <HTMLSelect
                  aria-label="Zoeppritz form"
                  value={config.zoeppritz_form ?? "exact"}
                  onChange={(e) => update("zoeppritz_form", e.target.value)}
                  options={[{ value: "exact", label: "exact (Aki & Richards)" }, { value: "legacy", label: "legacy (reproduces earlier runs)" }]}
                />
              </FormGroup>
              <Switch label="Parallel bandpass" checked={config.multiprocess_bp} onChange={(e) => update("multiprocess_bp", (e.target as HTMLInputElement).checked)} />
              <Switch label="Keep working arrays in memory" checked={config.model_store_in_memory} onChange={(e) => update("model_store_in_memory", (e.target as HTMLInputElement).checked)} />
              <Switch label="Delete intermediate files" checked={config.cleanup_intermediates} onChange={(e) => update("cleanup_intermediates", (e.target as HTMLInputElement).checked)} />
              <Switch label="Verbose log" checked={config.verbose} onChange={(e) => update("verbose", (e.target as HTMLInputElement).checked)} />
            </Inputs>
            <h5 className="bp5-heading" style={{ marginTop: 12 }}>Reproduce runs made before 30 Dec 2026</h5>
            <p style={{ fontSize: 12, color: "#a7b6c2", marginTop: 0 }}>
              Each switch restores one old behaviour. All on (with Zoeppritz form &quot;legacy&quot;) reproduces older runs byte for byte.
            </p>
            <Inputs>
              {LEGACY_SWITCHES.map(({ key, label }) => (
                <Switch key={key} label={label} checked={!!config[key]} onChange={(e) => update(key, (e.target as HTMLInputElement).checked)} />
              ))}
            </Inputs>
          </div>
        </Collapse>
      </Card>
    </div>
  );
}
