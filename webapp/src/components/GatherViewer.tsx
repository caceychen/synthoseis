/**
 * Viewer for a pre-stack angle gather store ([angle, inline, crossline, time]):
 * pick an inline/crossline position and see its gather (angle across, time down).
 */
import React from "react";
import { Callout, FormGroup, Intent, NumericInput, Spinner } from "@blueprintjs/core";
import * as zarr from "zarrita";
import type { VolumeInfo } from "../types/manifest";
import { storeUrlFor } from "../hooks/zarrSlice";
import { GatherChart } from "./SeismicCharts";
import { gatherAngles } from "./resultInputs";

/** Pre-stack gather stores are 4-D: [angle, inline, crossline, time]. */
export function isGather(v: VolumeInfo): boolean {
  return v.shape.length === 4 && v.dims[0] === "angle";
}

export interface GatherData {
  /** [angle][sample] */
  traces: Float32Array[];
}

/** Read the gather at (inline, crossline): one zarr chunk per angle. */
export async function loadGather(storeUrl: string, variable: string, inline: number, crossline: number): Promise<GatherData> {
  const location = zarr.root(new zarr.FetchStore(storeUrl)).resolve("/" + variable);
  const arr =
    typeof zarr.open.v3 === "function"
      ? await zarr.open.v3(location, { kind: "array" })
      : await zarr.open(location, { kind: "array" });
  const chunk = await zarr.get(arr, [null, inline, crossline, null]);
  const [nAngles, nt] = chunk.shape as [number, number];
  const data = chunk.data instanceof Float32Array ? chunk.data : new Float32Array(chunk.data as ArrayLike<number>);
  return { traces: Array.from({ length: nAngles }, (_, a) => data.subarray(a * nt, (a + 1) * nt)) };
}

/** Gather angles from the store attrs (angle_min/max/step), else the angle indices. */
export function anglesOf(volume: VolumeInfo): number[] {
  const { angle_min, angle_max, angle_step } = volume.attrs as Record<string, number>;
  const n = volume.shape[0];
  const fromAttrs = typeof angle_step === "number" ? gatherAngles(angle_min, angle_max, angle_step) : [];
  return fromAttrs.length === n ? fromAttrs : Array.from({ length: n }, (_, i) => i);
}

export default function GatherViewer({
  folderPath,
  volume,
  sampleRateMs = 4,
}: {
  folderPath: string;
  volume: VolumeInfo;
  sampleRateMs?: number;
}): React.ReactElement {
  const [, ni, nj, nt] = volume.shape;
  const [inline, setInline] = React.useState(Math.floor(ni / 2));
  const [crossline, setCrossline] = React.useState(Math.floor(nj / 2));
  const [state, setState] = React.useState<{ data: GatherData | null; loading: boolean; error: string | null }>({
    data: null,
    loading: true,
    error: null,
  });
  const sr = typeof volume.attrs.sample_rate_ms === "number" ? (volume.attrs.sample_rate_ms as number) : sampleRateMs;
  const storeUrl = storeUrlFor(folderPath, volume.store_path);

  React.useEffect(() => {
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    loadGather(storeUrl, volume.variable, inline, crossline)
      .then((data) => !cancelled && setState({ data, loading: false, error: null }))
      .catch((err) => !cancelled && setState({ data: null, loading: false, error: err instanceof Error ? err.message : String(err) }));
    return () => {
      cancelled = true;
    };
  }, [storeUrl, volume.variable, inline, crossline]);

  const timeMs = React.useMemo(() => Array.from({ length: nt }, (_, k) => k * sr), [nt, sr]);
  const clamp = (v: number, n: number) => Math.max(0, Math.min(n - 1, Math.floor(v)));

  return (
    <div>
      <div style={{ display: "flex", gap: 16, alignItems: "flex-end", flexWrap: "wrap", marginBottom: 8 }}>
        <FormGroup label="Inline" labelInfo={`(0–${ni - 1})`} style={{ margin: 0 }}>
          <NumericInput aria-label="Gather inline" value={inline} min={0} max={ni - 1} onValueChange={(v) => isFinite(v) && setInline(clamp(v, ni))} style={{ width: 90 }} />
        </FormGroup>
        <FormGroup label="Crossline" labelInfo={`(0–${nj - 1})`} style={{ margin: 0 }}>
          <NumericInput aria-label="Gather crossline" value={crossline} min={0} max={nj - 1} onValueChange={(v) => isFinite(v) && setCrossline(clamp(v, nj))} style={{ width: 90 }} />
        </FormGroup>
        {state.loading && <Spinner size={18} />}
      </div>
      {state.error && (
        <Callout intent={Intent.DANGER} icon="error" title="Could not load the gather">
          {state.error}
        </Callout>
      )}
      {state.data && (
        <GatherChart
          angles={anglesOf(volume)}
          timeMs={timeMs}
          traces={state.data.traces}
          title={`Gather at inline ${inline}, crossline ${crossline}`}
        />
      )}
    </div>
  );
}
