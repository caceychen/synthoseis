/**
 * RunReview — one page per run for reviewers (GET /api/runs/{id}/summary).
 *
 * Status / exit code / error tail (explicit banner, never silent), seed and
 * where it came from, key + realised parameters, available arrays, QC plots,
 * the full launch config, and the interactive slice explorer.  Anything the
 * run did not produce is listed under "Not available" with the reason.
 */
import React from "react";
import {
  AnchorButton,
  Button,
  Callout,
  Card,
  Collapse,
  Elevation,
  HTMLTable,
  Intent,
  NonIdealState,
  Spinner,
  Tag,
  Tooltip,
} from "@blueprintjs/core";
import { ApiError, exportParametersUrl, fetchRunSummary } from "../api/client";
import type { RunArray, RunSummary, SeedSource } from "../types/review";
import type { VolumeInfo } from "../types/manifest";
import SliceExplorer from "./SliceExplorer";
import GatherViewer, { isGather } from "./GatherViewer";
import { preferredVolume } from "./sliceUtils";
import { statusIntent } from "./status";
import { formatParam, formatTimestamp as formatDate, scrollToEnd } from "./format";

const SEED_SOURCE_TEXT: Record<SeedSource, string> = {
  run_config: "recorded at launch (run config)",
  zarr_attrs: "read from the zarr output attributes",
  parameters_db: "read from parameters.db",
  unavailable: "not recorded",
};

const REALISED_LABELS: Record<string, string> = {
  number_faults: "Faults drawn",
  fault_mode: "Fault mode",
  noise_level: "Noise level",
  lateral_filter_size: "Lateral filter size (traces)",
  sn_db: "Signal-to-noise (dB)",
  bandpass_bandlimit_low: "Band-pass low cut (Hz)",
  bandpass_bandlimit_high: "Band-pass high cut (Hz)",
  initial_layer_stdev: "Initial layer stdev",
  number_layers: "Layers",
  number_onlap_episodes: "Onlap episodes",
  salt_inserted: "Salt inserted",
  sand_voxel_pct: "Sand voxels (%)",
  number_hc_closures: "Hydrocarbon closures",
  closure_voxel_pct: "Closure voxels (%)",
  elapsed_time: "Run time",
  sha: "Git commit",
};

export function arrayToVolume(a: RunArray): VolumeInfo {
  return {
    name: a.name,
    store_path: a.store_path,
    variable: a.variable,
    group: a.group,
    shape: [...a.shape],
    dtype: a.dtype ?? "",
    dims: a.dims,
    chunks: [],
    compressor: "",
    attrs: a.attrs ?? {},
  };
}

function KeyValueTable({ rows }: { rows: Array<[React.ReactNode, React.ReactNode, string?]> }) {
  return (
    <HTMLTable compact striped style={{ width: "100%", fontSize: 12 }}>
      <tbody>
        {rows.map(([k, v, key], n) => (
          <tr key={key ?? n}>
            <td style={{ width: "50%", color: "#a7b6c2" }}>{k}</td>
            <td style={{ wordBreak: "break-word" }}>{v}</td>
          </tr>
        ))}
      </tbody>
    </HTMLTable>
  );
}

/** Refresh interval while a run is RUNNING/QUEUED. */
export const POLL_MS = 5000;

interface RunReviewProps {
  runId: string;
}

export default function RunReview({ runId }: RunReviewProps): React.ReactElement {
  const [summary, setSummary] = React.useState<RunSummary | null>(null);
  const [error, setError] = React.useState<{ message: string; notFound: boolean } | null>(null);
  const [loading, setLoading] = React.useState(true);
  const [showConfig, setShowConfig] = React.useState(false);
  const [showArrays, setShowArrays] = React.useState(false);

  // Only the newest request may update state: a response for a previous run id
  // (or an older poll) arriving late is dropped, and switching runs aborts it.
  const latestRequest = React.useRef(0);
  const load = React.useCallback(
    async (signal?: AbortSignal) => {
      const seq = ++latestRequest.current;
      const current = () => seq === latestRequest.current && !signal?.aborted;
      try {
        const s = await fetchRunSummary(runId, signal);
        if (!current()) return;
        setSummary(s);
        setError(null);
      } catch (err) {
        if (!current()) return;
        setError({
          message: err instanceof Error ? err.message : String(err),
          notFound: err instanceof ApiError && err.status === 404,
        });
      } finally {
        if (current()) setLoading(false);
      }
    },
    [runId]
  );

  React.useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setSummary(null);
    setError(null);
    void load(ctrl.signal);
    return () => ctrl.abort();
  }, [load]);

  // Keep a running run's page fresh: the next poll is scheduled only after the
  // previous one has finished, so slow responses never overlap.
  const running = summary?.status === "RUNNING" || summary?.status === "QUEUED";
  React.useEffect(() => {
    if (!running) return;
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      await load(ctrl.signal);
      if (!ctrl.signal.aborted) timer = setTimeout(tick, POLL_MS);
    };
    timer = setTimeout(tick, POLL_MS);
    return () => {
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [running, load]);

  if (loading) {
    return (
      <div style={{ display: "flex", justifyContent: "center", marginTop: 80 }}>
        <Spinner />
      </div>
    );
  }

  if (error || !summary) {
    return (
      <NonIdealState
        icon={error?.notFound ? "search" : "error"}
        title={error?.notFound ? "Run not found" : "Could not load the run summary"}
        description={
          error?.notFound
            ? `No dashboard run record "${runId}". Runs launched from the command line have no record; open them from the Viewer instead.`
            : error?.message
        }
        action={
          <Button icon="refresh" onClick={() => void load()}>
            Retry
          </Button>
        }
      />
    );
  }

  const volumes = summary.output.arrays.filter((a) => a.shape.length === 3).map(arrayToVolume);
  const gathers = summary.output.arrays.map(arrayToVolume).filter(isGather);
  const digi = typeof summary.config.digi === "number" ? summary.config.digi : undefined;
  const byGroup = summary.output.arrays.reduce<Record<string, number>>((acc, a) => {
    acc[a.group] = (acc[a.group] ?? 0) + 1;
    return acc;
  }, {});
  const pngs = summary.output.qc_plots.filter((q) => q.type === "png");
  const htmls = summary.output.qc_plots.filter((q) => q.type !== "png");
  const realised = Object.entries(summary.realised_parameters);

  return (
    <div style={{ padding: 24, maxWidth: 1400, margin: "0 auto" }}>
      {/* Header */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
        <AnchorButton icon="arrow-left" minimal href="#/runs">
          All runs
        </AnchorButton>
        <AnchorButton icon="document" minimal href={`#/runs/${encodeURIComponent(summary.run_id)}/logs`}>
          View logs
        </AnchorButton>
        <AnchorButton icon="comparison" minimal href={`#/compare?a=${encodeURIComponent(summary.run_id)}`}>
          Compare with another run
        </AnchorButton>
        <Tooltip content="Config, launch config (reproduces this run), seed and realised parameters">
          <AnchorButton icon="download" minimal href={exportParametersUrl(summary.run_id)} download>
            Parameters JSON
          </AnchorButton>
        </Tooltip>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <h2 className="bp5-heading" style={{ margin: 0 }}>
          Run review: <code>{summary.run_id}</code>
        </h2>
        <Tag large intent={statusIntent(summary.status)} aria-label="Run status">
          {summary.status}
        </Tag>
        {summary.exit_code !== null && summary.exit_code !== undefined && (
          <Tag minimal intent={summary.exit_code === 0 ? Intent.SUCCESS : Intent.DANGER}>
            exit code {summary.exit_code}
          </Tag>
        )}
      </div>
      <p style={{ color: "#a7b6c2", margin: "6px 0 16px", fontSize: 12 }}>
        Started {formatDate(summary.started_at)} · Ended {formatDate(summary.ended_at)}
        {summary.output.folder && (
          <>
            {" "}
            · Output <code>{summary.output.folder}</code>
          </>
        )}
      </p>

      {/* Status banners — failures are never silent */}
      {summary.error && (
        <Callout
          intent={Intent.DANGER}
          icon="error"
          title={`Run failed${summary.error.exit_code !== null ? ` (exit code ${summary.error.exit_code})` : ""}`}
          style={{ marginBottom: 16 }}
        >
          <p style={{ fontWeight: 600 }}>{summary.error.message}</p>
          {summary.error.tail && (
            <pre
              aria-label="Error log tail" ref={scrollToEnd}
              style={{ maxHeight: 260, overflow: "auto", fontSize: 11, whiteSpace: "pre-wrap", margin: 0 }}
            >
              {summary.error.tail}
            </pre>
          )}
        </Callout>
      )}
      {running && (
        <Callout intent={Intent.PRIMARY} icon="time" title="Run in progress" style={{ marginBottom: 16 }}>
          This page refreshes every 5 s. Outputs appear once the pipeline writes them.
        </Callout>
      )}
      {summary.unavailable.length > 0 && (
        <Callout intent={Intent.WARNING} icon="warning-sign" title="Not available for this run" style={{ marginBottom: 16 }}>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {summary.unavailable.map((u) => (
              <li key={u.item}>
                <strong>{u.item.replace(/_/g, " ")}</strong>: {u.reason}
              </li>
            ))}
          </ul>
        </Callout>
      )}

      {/* Summary cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
          gap: 16,
          marginBottom: 16,
        }}
      >
        <Card elevation={Elevation.ONE}>
          <h4 className="bp5-heading">Seed &amp; reproducibility</h4>
          <div style={{ fontSize: 28, fontFamily: "monospace" }} aria-label="Seed">
            {summary.seed ?? "—"}
          </div>
          <Tag minimal intent={summary.seed_source === "unavailable" ? Intent.WARNING : Intent.NONE}>
            {SEED_SOURCE_TEXT[summary.seed_source] ?? summary.seed_source}
          </Tag>
          <p style={{ fontSize: 12, color: "#a7b6c2", marginTop: 8 }}>
            Re-running the launch config from <em>Parameters JSON</em> with this seed reproduces the run.
          </p>
          <h5 className="bp5-heading" style={{ marginTop: 12 }}>
            Outputs
          </h5>
          {summary.output.exists ? (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
              <Tag minimal intent={Intent.PRIMARY}>
                cube {summary.output.cube_shape.join(" × ") || "?"}
              </Tag>
              {Object.entries(byGroup).map(([g, n]) => (
                <Tag key={g} minimal>
                  {g}: {n}
                </Tag>
              ))}
              <Tag minimal>QC plots: {summary.output.qc_plots.length}</Tag>
            </div>
          ) : (
            <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>No output folder.</p>
          )}
        </Card>

        <Card elevation={Elevation.ONE}>
          <h4 className="bp5-heading">Key parameters (as launched)</h4>
          {summary.key_parameters.length > 0 ? (
            <KeyValueTable
              rows={summary.key_parameters.map((p) => [
                <Tooltip content={p.key} key={p.key}>
                  <span>{p.label}</span>
                </Tooltip>,
                formatParam(p.value),
                p.key,
              ])}
            />
          ) : (
            <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>No config recorded.</p>
          )}
        </Card>

        <Card elevation={Elevation.ONE}>
          <h4 className="bp5-heading">Realised parameters (drawn during the run)</h4>
          {realised.length > 0 ? (
            <KeyValueTable
              rows={realised.map(([k, v]) => [
                <Tooltip content={k} key={k}>
                  <span>{REALISED_LABELS[k] ?? k}</span>
                </Tooltip>,
                k === "sha" && typeof v === "string" ? <code>{v.slice(0, 10)}</code> : formatParam(v),
                k,
              ])}
            />
          ) : (
            <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>
              None recorded (parameters.db is written at the end of a successful run).
            </p>
          )}
        </Card>
      </div>

      {/* QC plots */}
      <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
        <h4 className="bp5-heading">QC plots</h4>
        {summary.output.qc_plots.length === 0 ? (
          <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>No QC plots in the output folder.</p>
        ) : (
          <>
            <div
              style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: 12 }}
            >
              {pngs.map((q) => (
                <a key={q.url} href={q.url} target="_blank" rel="noreferrer" title={`Open ${q.name} full size`}>
                  <figure style={{ margin: 0 }}>
                    <img
                      src={q.url}
                      alt={q.name}
                      loading="lazy"
                      style={{ width: "100%", height: 160, objectFit: "contain", background: "#fff", borderRadius: 3 }}
                    />
                    <figcaption style={{ fontSize: 11, color: "#a7b6c2", wordBreak: "break-all" }}>{q.name}</figcaption>
                  </figure>
                </a>
              ))}
            </div>
            {htmls.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12 }}>
                Interactive 3-D QC (opens in a new tab):{" "}
                {htmls.map((q, n) => (
                  <React.Fragment key={q.url}>
                    {n > 0 && " · "}
                    <a href={q.url} target="_blank" rel="noreferrer">
                      {q.name}
                    </a>
                  </React.Fragment>
                ))}
              </div>
            )}
          </>
        )}
      </Card>

      {/* Slice explorer */}
      {summary.output.folder && volumes.length > 0 && (
        <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
          <h4 className="bp5-heading">Slices</h4>
          <SliceExplorer
            folderPath={summary.output.folder}
            volumes={volumes}
            runId={summary.run_id}
            sampleRateMs={digi}
            initialStorePath={preferredVolume(volumes)?.store_path}
            startAtCentre
          />
        </Card>
      )}

      {summary.output.folder &&
        gathers.map((g) => (
          <Card key={g.store_path} elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
            <h4 className="bp5-heading">Pre-stack angle gather</h4>
            <GatherViewer folderPath={summary.output.folder!} volume={g} sampleRateMs={digi} />
          </Card>
        ))}

      {/* Arrays + full config */}
      <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
        <div style={{ display: "flex", gap: 8 }}>
          <Button
            minimal
            icon={showArrays ? "chevron-down" : "chevron-right"}
            onClick={() => setShowArrays((v) => !v)}
            disabled={summary.output.arrays.length === 0}
          >
            Arrays available ({summary.output.arrays.length})
          </Button>
          <Button minimal icon={showConfig ? "chevron-down" : "chevron-right"} onClick={() => setShowConfig((v) => !v)}>
            Full launch config
          </Button>
        </div>
        <Collapse isOpen={showArrays}>
          <HTMLTable compact striped style={{ width: "100%", fontSize: 12 }}>
            <thead>
              <tr>
                <th>Group</th>
                <th>Array</th>
                <th>Variable</th>
                <th>Shape</th>
                <th>Dims</th>
                <th>dtype</th>
              </tr>
            </thead>
            <tbody>
              {summary.output.arrays.map((a) => (
                <tr key={a.key + a.variable}>
                  <td>{a.group}</td>
                  <td>
                    <code>{a.key}</code>
                  </td>
                  <td>{a.variable}</td>
                  <td>{a.shape.join(" × ")}</td>
                  <td>{a.dims.join(", ")}</td>
                  <td>{a.dtype}</td>
                </tr>
              ))}
            </tbody>
          </HTMLTable>
        </Collapse>
        <Collapse isOpen={showConfig}>
          <pre aria-label="Full launch config" style={{ fontSize: 11, maxHeight: 400, overflow: "auto" }}>
            {JSON.stringify(summary.config, null, 2)}
          </pre>
        </Collapse>
      </Card>
    </div>
  );
}
