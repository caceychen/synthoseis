/**
 * Wedge chart (POST /api/preview/wedge): a reservoir between two shales,
 * thinning across the section, bandlimited like the pipeline.  Shows the
 * section for one angle and the tuning curve (peak |amplitude| per trace).
 */
import React from "react";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import { resolveColorscale } from "./ColormapSelector";
import type { WedgeResponse } from "../types/review";

/** Peak |amplitude| of each trace (tuning curve). */
export function tuningCurve(traces: number[][]): number[] {
  return traces.map((tr) => tr.reduce((m, v) => Math.max(m, Math.abs(v)), 0));
}

/** Time window (ms) holding the response: samples above 1 % of the peak, padded by 40 ms. */
export function activeTimeWindow(time: number[], traces: number[][], padMs = 40): [number, number] | null {
  let peak = 0;
  for (const tr of traces) for (const v of tr) peak = Math.max(peak, Math.abs(v));
  if (peak === 0 || time.length === 0) return null;
  let lo = -1;
  let hi = -1;
  for (let s = 0; s < time.length; s++) {
    if (traces.some((tr) => Math.abs(tr[s]) > 0.01 * peak)) {
      if (lo < 0) lo = s;
      hi = s;
    }
  }
  return [Math.max(time[0], time[lo] - padMs), Math.min(time[time.length - 1], time[hi] + padMs)];
}

export function WedgeChart({ data, angleIdx }: { data: WedgeResponse; angleIdx: number }) {
  const traces = data.synthetics[angleIdx] ?? [];
  // z[sample][trace] for Plotly (time down the y axis).
  const z = data.time_ms.map((_, s) => traces.map((tr) => tr[s]));
  let absMax = 0;
  for (const tr of traces) for (const v of tr) absMax = Math.max(absMax, Math.abs(v));
  if (absMax === 0) absMax = 1;
  const win = activeTimeWindow(data.time_ms, traces);
  return (
    <Plot
      data={[
        {
          type: "heatmap",
          x: data.thickness_ms,
          y: data.time_ms,
          z,
          zmin: -absMax,
          zmax: absMax,
          colorscale: resolveColorscale("seismics", false),
          colorbar: { title: { text: "amplitude" }, thickness: 10 },
          hovertemplate: "thickness %{x:.1f} ms<br>time %{y} ms<br>amp %{z:.4f}<extra></extra>",
        } as Plotly.Data,
        {
          type: "scatter",
          mode: "lines",
          x: data.thickness_ms,
          y: tuningCurve(traces),
          xaxis: "x2",
          yaxis: "y2",
          line: { color: "#ffd54f" },
          name: "tuning curve",
          hovertemplate: "thickness %{x:.1f} ms<br>max |amp| %{y:.4f}<extra></extra>",
        } as Plotly.Data,
      ]}
      layout={{
        ...DARK_LAYOUT,
        height: 420,
        showlegend: false,
        margin: { t: 8, l: 64, r: 12, b: 48 },
        xaxis: { ...AXIS_STYLE, domain: [0, 1], anchor: "y" },
        yaxis: {
          ...AXIS_STYLE,
          domain: [0.36, 1],
          title: { text: "Time (ms)" },
          // zoom to the reservoir response (reversed: time increases downward)
          ...(win ? { range: [win[1], win[0]] } : { autorange: "reversed" }),
        },
        xaxis2: { ...AXIS_STYLE, domain: [0, 1], anchor: "y2", matches: "x", title: { text: "Reservoir thickness (ms TWT)" } },
        yaxis2: { ...AXIS_STYLE, domain: [0, 0.24], anchor: "x2", title: { text: "max |amp|" } },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 420 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}
