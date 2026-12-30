/**
 * Geometry preview as a background job (POST/GET/DELETE /api/preview/geometry).
 *
 * Runs the real Horizons + Faults pipeline on a small square cube.  The job is
 * polled every second; its status (queued / running / complete / failed /
 * timeout / cancelled), elapsed time against the timeout and the worker's log
 * tail are always visible, and it can be cancelled.  Failures and timeouts
 * are reported explicitly; nothing falls back silently.
 */
import React from "react";
import {
  Button,
  Callout,
  FormGroup,
  HTMLTable,
  Intent,
  NumericInput,
  ProgressBar,
  Switch,
  Tag,
  Tooltip,
} from "@blueprintjs/core";
import { ApiError, cancelGeometryPreview, getGeometryPreview, startGeometryPreview } from "../api/client";
import { TERMINAL_JOB_STATUSES } from "../types/review";
import type { GeometryJob, GeometryParams, GeometryResult, JobStatus } from "../types/review";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import { geometryFromConfig, loadConfigDraft } from "./configDraft";
import { formatParam, scrollToEnd } from "./format";

export const POLL_MS = 1000;

const FACIES: Record<number, { name: string; color: string }> = {
  [-1]: { name: "Water", color: "#2b5d8c" },
  0: { name: "Shale", color: "#8d7b68" },
  1: { name: "Sand", color: "#f2d16b" },
};

export function jobIntent(status: JobStatus): Intent {
  switch (status) {
    case "complete":
      return Intent.SUCCESS;
    case "failed":
    case "timeout":
      return Intent.DANGER;
    case "cancelled":
      return Intent.WARNING;
    case "running":
      return Intent.PRIMARY;
    default:
      return Intent.NONE;
  }
}

export function GeometrySectionChart({ result }: { result: GeometryResult }) {
  const { section } = result;
  const traces: Plotly.Data[] = [];
  for (let n = 0; n + 1 < section.horizons_ms.length; n++) {
    const fac = FACIES[section.layer_facies[n]] ?? FACIES[0];
    traces.push(
      { type: "scatter", mode: "lines", x: section.x, y: section.horizons_ms[n], line: { width: 0 }, hoverinfo: "skip", showlegend: false } as Plotly.Data,
      {
        type: "scatter",
        mode: "lines",
        x: section.x,
        y: section.horizons_ms[n + 1],
        fill: "tonexty",
        fillcolor: fac.color,
        line: { width: 0.4, color: "rgba(0,0,0,0.45)" },
        name: `layer ${n} (${fac.name.toLowerCase()})`,
        hoverinfo: "name",
        showlegend: false,
      } as Plotly.Data
    );
  }
  // Legend entries for the facies colours.
  for (const fac of Object.values(FACIES)) {
    traces.push({
      type: "scatter",
      mode: "markers",
      x: [null],
      y: [null],
      marker: { symbol: "square", size: 12, color: fac.color },
      name: fac.name,
    } as Plotly.Data);
  }
  if (section.faults.inline.length > 0) {
    traces.push({
      type: "scatter",
      mode: "markers",
      x: section.faults.inline,
      y: section.faults.time_ms,
      marker: { size: 3, color: "#ff1744" },
      name: "Fault",
      hovertemplate: "fault<br>inline %{x}<br>%{y} ms<extra></extra>",
    } as Plotly.Data);
  }
  return (
    <Plot
      data={traces}
      layout={{
        ...DARK_LAYOUT,
        height: 460,
        margin: { t: 32, l: 64, r: 12, b: 48 },
        title: {
          text: `Inline section at ${section.fixed_axis} ${section.fixed_index} (seed ${result.seed}${result.include_faults ? "" : ", unfaulted"})`,
          font: { size: 13 },
        },
        legend: { orientation: "h", y: -0.14 },
        xaxis: { ...AXIS_STYLE, title: { text: `${section.x_axis} (trace no.)` } },
        yaxis: { ...AXIS_STYLE, title: { text: "Depth (m); the run converts to two-way time" }, autorange: "reversed" },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 460 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}

export interface GeometryPreviewProps {
  /** Geometry inputs to preview; without it the Configure draft (localStorage) is used. */
  geometry?: GeometryParams;
  /** Fixed seed (the run's seed); hides the seed input. */
  seed?: number;
  /** Start a new preview automatically (debounced) whenever geometry or seed changes. */
  autoRun?: boolean;
}

/** Delay between the last input change and an automatic preview start. */
export const AUTO_RUN_DELAY_MS = 1200;

export default function GeometryPreview({ geometry: geometryProp, seed: seedProp, autoRun = false }: GeometryPreviewProps = {}): React.ReactElement {
  const [seedInput, setSeed] = React.useState<number | null>(null);
  const seed = seedProp ?? seedInput;
  const [gridSize, setGridSize] = React.useState(50);
  const [nSamples, setNSamples] = React.useState(500);
  const [includeFaults, setIncludeFaults] = React.useState(true);
  const [timeoutS, setTimeoutS] = React.useState(180);
  const [job, setJob] = React.useState<GeometryJob | null>(null);
  const [startError, setStartError] = React.useState<string | null>(null);
  const [pollError, setPollError] = React.useState<string | null>(null);
  const [lost, setLost] = React.useState(false);
  const [starting, setStarting] = React.useState(false);
  const [draftInfo, setDraftInfo] = React.useState<string | null>(null);

  const active = !!job && !TERMINAL_JOB_STATUSES.includes(job.status) && !lost;

  /**
   * Apply a server record of the *current* job.  Records for another job (one
   * started earlier) are ignored, and a job the page already shows as finished
   * or cancelled is never brought back by a late "running" response.
   */
  const applyJob = React.useCallback((next: GeometryJob) => {
    setJob((prev) =>
      !prev || prev.job_id !== next.job_id || TERMINAL_JOB_STATUSES.includes(prev.status) ? prev : next
    );
  }, []);

  // Poll the active job.  The next request is scheduled only after the previous
  // one has returned, so a slow server never gets overlapping polls.
  React.useEffect(() => {
    if (!job || !active) return;
    const id = job.job_id;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await getGeometryPreview(id);
        if (stopped) return;
        applyJob(next);
        setPollError(null);
      } catch (err) {
        if (stopped) return;
        if (err instanceof ApiError && err.status === 404) {
          setLost(true);
          setPollError(
            "The job no longer exists on the server (results are kept for 1 h, and an API restart forgets all jobs). Start it again."
          );
          return;
        }
        setPollError(`Could not poll the job: ${err instanceof Error ? err.message : String(err)} (retrying)`);
      }
      if (!stopped) timer = setTimeout(poll, POLL_MS);
    };
    timer = setTimeout(poll, POLL_MS);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [job?.job_id, active, applyJob]);

  // Leaving the page cancels a job that is still queued/running (it would
  // otherwise hold one of the server's few preview slots for nothing).
  const jobRef = React.useRef<GeometryJob | null>(null);
  jobRef.current = lost ? null : job;
  React.useEffect(
    () => () => {
      const j = jobRef.current;
      if (j && !TERMINAL_JOB_STATUSES.includes(j.status)) {
        void (async () => {
          try {
            await cancelGeometryPreview(j.job_id);
          } catch {
            /* best effort: the page is gone, nobody to tell */
          }
        })();
      }
    },
    []
  );

  async function handleStart() {
    setStarting(true);
    setStartError(null);
    setPollError(null);
    setLost(false);
    const draft = geometryProp ? null : loadConfigDraft();
    const geometry = geometryProp ?? geometryFromConfig(draft);
    setDraftInfo(
      geometryProp
        ? null
        : draft
        ? `Geometry parameters from the Configure tab: ${Object.entries(geometry)
            .map(([k, v]) => `${k}=${formatParam(v)}`)
            .join(", ")}`
        : "No Configure draft found: using the example-config geometry defaults."
    );
    try {
      const j = await startGeometryPreview({
        geometry,
        seed: seed ?? undefined,
        include_faults: includeFaults,
        grid_size: gridSize,
        n_samples: nSamples,
        timeout_s: timeoutS,
      });
      setJob(j);
    } catch (err) {
      setJob(null);
      if (err instanceof ApiError && err.status === 429) {
        setStartError(`The preview queue is full (2 running, 6 waiting). Wait for a job to finish or cancel one. ${err.message}`);
      } else {
        setStartError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setStarting(false);
    }
  }

  async function handleCancel() {
    if (!job) return;
    try {
      applyJob(await cancelGeometryPreview(job.job_id));
    } catch (err) {
      setPollError(`Cancel failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  // Auto mode: restart the preview once the inputs have settled (the previous job is cancelled).
  const autoKey = autoRun ? JSON.stringify([geometryProp, seed, includeFaults, gridSize, nSamples]) : null;
  React.useEffect(() => {
    if (!autoKey) return;
    const t = setTimeout(() => {
      if (job && active) void cancelGeometryPreview(job.job_id).catch(() => undefined);
      void handleStart();
    }, AUTO_RUN_DELAY_MS);
    return () => clearTimeout(t);
  }, [autoKey]);

  const elapsed = job?.elapsed_s ?? 0;
  const result = job?.status === "complete" ? job.result : undefined;

  return (
    <div>
      <p style={{ fontSize: 12, color: "#a7b6c2", marginTop: 0 }}>
        {autoRun
          ? "Runs the real horizon and fault code and updates when these inputs change. Salt and fans are not drawn in the preview."
          : "Runs the real Horizons + Faults pipeline on a small square cube in a background job and shows one inline section. Geometry parameters come from the Configure tab; salt, channels and fans are off."}
      </p>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-end" }}>
        {seedProp === undefined && (
          <FormGroup label="Seed" labelInfo="(blank = random)" style={{ margin: 0 }}>
            <NumericInput
              aria-label="Preview seed"
              value={seed ?? ""}
              min={0}
              placeholder="random"
              onValueChange={(v, s) => setSeed(s.trim() === "" || !isFinite(v) ? null : Math.floor(v))}
              style={{ width: 110 }}
            />
          </FormGroup>
        )}
        <FormGroup label="Grid" labelInfo="(traces, 30–100)" style={{ margin: 0 }}>
          <NumericInput aria-label="Grid size" value={gridSize} min={30} max={100} onValueChange={(v) => setGridSize(v)} style={{ width: 80 }} />
        </FormGroup>
        <FormGroup label="Samples" labelInfo="(300–1000)" style={{ margin: 0 }}>
          <NumericInput aria-label="Time samples" value={nSamples} min={300} max={1000} stepSize={50} majorStepSize={500} onValueChange={(v) => setNSamples(v)} style={{ width: 90 }} />
        </FormGroup>
        <FormGroup label="Timeout" labelInfo="(s)" style={{ margin: 0 }}>
          <NumericInput aria-label="Timeout seconds" value={timeoutS} min={1} max={900} onValueChange={(v) => setTimeoutS(v)} style={{ width: 80 }} />
        </FormGroup>
        <Switch
          label="Include faults"
          checked={includeFaults}
          onChange={(e) => setIncludeFaults((e.target as HTMLInputElement).checked)}
          style={{ marginBottom: 8 }}
        />
        <Button intent={Intent.PRIMARY} icon="play" onClick={handleStart} loading={starting} disabled={active}>
          {autoRun ? "Run again" : "Run geometry preview"}
        </Button>
        <Button intent={Intent.DANGER} icon="stop" onClick={handleCancel} disabled={!active}>
          Cancel
        </Button>
      </div>

      {draftInfo && <p style={{ fontSize: 11, color: "#a7b6c2", margin: "8px 0 0" }}>{draftInfo}</p>}

      {startError && (
        <Callout intent={Intent.DANGER} icon="error" title="Could not start the preview" style={{ marginTop: 12 }}>
          {startError}
        </Callout>
      )}
      {pollError && (
        <Callout intent={lost ? Intent.DANGER : Intent.WARNING} icon="warning-sign" style={{ marginTop: 12 }}>
          {pollError}
        </Callout>
      )}

      {job && (
        <div style={{ marginTop: 12 }} aria-label="Geometry preview job">
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <Tag large intent={jobIntent(job.status)} aria-label="Job status">
              {job.status}
            </Tag>
            <span style={{ fontSize: 12, color: "#a7b6c2" }}>
              job <code>{job.job_id}</code> · seed {String(job.meta?.seed ?? "?")} ·{" "}
              {job.status === "queued"
                ? "waiting for a free worker (2 run at once)"
                : `${elapsed.toFixed(1)} s elapsed of ${job.timeout_s} s timeout`}
            </span>
          </div>
          {active && (
            <ProgressBar
              intent={Intent.PRIMARY}
              value={job.status === "running" ? Math.min(1, elapsed / job.timeout_s) : undefined}
              animate
              stripes
              className="geometry-progress"
            />
          )}
          {job.status === "failed" && (
            <Callout intent={Intent.DANGER} icon="error" title="Geometry preview failed" style={{ marginTop: 8 }}>
              {job.message ?? "The worker failed without a message."} Try another seed, or a larger sample count.
            </Callout>
          )}
          {job.status === "timeout" && (
            <Callout intent={Intent.DANGER} icon="time" title={`Timed out after ${job.timeout_s} s`} style={{ marginTop: 8 }}>
              {job.message ?? "The job exceeded its timeout and was killed."} Increase the timeout or reduce the grid
              size / samples.
            </Callout>
          )}
          {job.status === "cancelled" && (
            <Callout intent={Intent.WARNING} icon="disable" title="Cancelled" style={{ marginTop: 8 }}>
              {job.message ?? "The job was cancelled."}
            </Callout>
          )}
          {job.log_tail && (job.status === "failed" || job.status === "timeout") && (
            <pre aria-label="Worker log tail" ref={scrollToEnd} style={{ maxHeight: 200, overflow: "auto", fontSize: 11, whiteSpace: "pre-wrap" }}>
              {job.log_tail}
            </pre>
          )}
        </div>
      )}

      {result && (
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 12 }}>
          <div style={{ flex: "1 1 560px", minWidth: 0 }}>
            <GeometrySectionChart result={result} />
          </div>
          <div style={{ flex: "0 0 300px" }}>
            {result.warnings.map((w) => (
              <Callout key={w} intent={Intent.WARNING} icon="warning-sign" style={{ marginBottom: 8 }}>
                {w}
              </Callout>
            ))}
            <h6 className="bp5-heading">Summary</h6>
            <HTMLTable compact striped style={{ fontSize: 12, width: "100%" }}>
              <tbody>
                <tr>
                  <td>Grid</td>
                  <td>
                    {result.grid.n_inline} × {result.grid.n_crossline} × {result.grid.n_time} ({result.digi_ms} ms)
                  </td>
                </tr>
                {Object.entries(result.summary).map(([k, v]) => (
                  <tr key={k}>
                    <td>
                      <Tooltip content={k}>
                        <span>{k.replace(/_/g, " ")}</span>
                      </Tooltip>
                    </td>
                    <td>{formatParam(v)}</td>
                  </tr>
                ))}
              </tbody>
            </HTMLTable>
          </div>
        </div>
      )}
    </div>
  );
}
