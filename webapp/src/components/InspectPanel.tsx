/**
 * InspectPanel — values at one voxel from GET /api/runs/{id}/inspect (BL-5).
 *
 * Shows every property the run wrote at (i, j, k) with its unit and source
 * array; properties the run did not write are listed separately with the
 * API's reason.  Nothing is filled in or guessed on the client.
 */
import React from "react";
import {
  Button,
  Callout,
  Card,
  Elevation,
  HTMLTable,
  Intent,
  NumericInput,
  Spinner,
  Tooltip,
} from "@blueprintjs/core";
import { inspectPoint } from "../api/client";
import type { InspectResponse } from "../types/review";
import type { Voxel } from "./sliceUtils";

interface InspectPanelProps {
  runId: string;
  voxel: Voxel;
  /** Sample interval to show the time of sample k (ms). */
  sampleRateMs?: number;
  onVoxelChange?: (v: Voxel) => void;
  onClose: () => void;
}

export function formatValue(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(3);
  return a >= 100 ? v.toFixed(1) : v.toPrecision(4);
}

export default function InspectPanel({
  runId,
  voxel,
  sampleRateMs,
  onVoxelChange,
  onClose,
}: InspectPanelProps): React.ReactElement {
  const [result, setResult] = React.useState<InspectResponse | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [draft, setDraft] = React.useState<Voxel>(voxel);

  React.useEffect(() => setDraft(voxel), [voxel.i, voxel.j, voxel.k]);

  React.useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    inspectPoint(runId, voxel.i, voxel.j, voxel.k)
      .then((r) => {
        if (!cancelled) setResult(r);
      })
      .catch((err) => {
        if (cancelled) return;
        setResult(null);
        setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, voxel.i, voxel.j, voxel.k]);

  const timeMs = sampleRateMs ? ` (t = ${voxel.k * sampleRateMs} ms)` : "";

  return (
    <Card elevation={Elevation.TWO} style={{ padding: 12 }} aria-label="Inspect point">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h5 className="bp5-heading" style={{ margin: 0 }}>
          Point inspector
        </h5>
        <Button icon="cross" minimal small aria-label="Close inspector" onClick={onClose} />
      </div>
      <p style={{ fontSize: 12, color: "#a7b6c2", margin: "4px 0 8px" }}>
        Inline {voxel.i}, crossline {voxel.j}, sample {voxel.k}
        {timeMs}
      </p>

      {onVoxelChange && (
        <div style={{ display: "flex", gap: 4, alignItems: "center", marginBottom: 8 }}>
          {(["i", "j", "k"] as const).map((key) => (
            <Tooltip
              key={key}
              content={key === "i" ? "inline index" : key === "j" ? "crossline index" : "time-sample index"}
            >
              <NumericInput
                aria-label={`${key} index`}
                value={draft[key]}
                min={0}
                onValueChange={(n) => setDraft((d) => ({ ...d, [key]: isFinite(n) ? n : 0 }))}
                buttonPosition="none"
                style={{ width: 54 }}
                small
              />
            </Tooltip>
          ))}
          <Button small icon="search" onClick={() => onVoxelChange(draft)}>
            Inspect
          </Button>
        </div>
      )}

      {loading && <Spinner size={20} />}
      {error && (
        <Callout intent={Intent.DANGER} icon="error" title="Inspect failed">
          {error}
        </Callout>
      )}
      {result && !loading && (
        <>
          <HTMLTable compact striped style={{ width: "100%", fontSize: 12 }}>
            <thead>
              <tr>
                <th>Property</th>
                <th>Value</th>
                <th>Unit</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(result.values).map(([name, v]) => (
                <tr key={name}>
                  <td>
                    <Tooltip content={`${v.description} — from ${v.array}`}>
                      <span style={{ borderBottom: "1px dotted #738694" }}>{name}</span>
                    </Tooltip>
                  </td>
                  <td style={{ fontFamily: "monospace" }}>{formatValue(v.value)}</td>
                  <td>{v.unit ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </HTMLTable>
          {Object.keys(result.values).length === 0 && (
            <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>No values available at this point.</p>
          )}
          {result.unavailable.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <strong style={{ fontSize: 12 }}>Not available ({result.unavailable.length})</strong>
              <ul style={{ fontSize: 11, color: "#a7b6c2", paddingLeft: 18, margin: "4px 0" }}>
                {result.unavailable.map((u) => (
                  <li key={u.property}>
                    <code>{u.property}</code>: {u.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </Card>
  );
}
