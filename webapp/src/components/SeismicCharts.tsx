/**
 * Charts for the seismic previews and results: the pipeline bandpass filter
 * and pre-stack angle gathers (angle across, time down).
 */
import React from "react";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import { resolveColorscale } from "./ColormapSelector";
import type { BandpassResponse } from "../types/review";
import { activeTimeWindow } from "./WedgePreview";

const CASE_STYLE = {
  widest: { color: "#40c4ff", dash: "dot", label: "Widest" },
  typical: { color: "#ffd54f", dash: "solid", label: "Typical (middle of ranges)" },
  narrowest: { color: "#ff6e40", dash: "dash", label: "Narrowest" },
} as const;

export function BandpassChart({ data }: { data: BandpassResponse }) {
  const typical = data.cases.typical;
  const traces: Plotly.Data[] = [
    {
      type: "scatter",
      mode: "lines",
      x: typical.time_ms,
      y: typical.amplitude,
      name: "Impulse response (typical)",
      line: { color: CASE_STYLE.typical.color },
      showlegend: false,
    } as Plotly.Data,
  ];
  for (const name of ["widest", "typical", "narrowest"] as const) {
    const c = data.cases[name];
    traces.push({
      type: "scatter",
      mode: "lines",
      x: c.frequency_hz,
      y: c.gain,
      xaxis: "x2",
      yaxis: "y2",
      name: `${CASE_STYLE[name].label}: ${c.low_hz}–${c.high_hz} Hz`,
      line: { color: CASE_STYLE[name].color, dash: CASE_STYLE[name].dash },
    } as Plotly.Data);
  }
  return (
    <Plot
      data={traces}
      layout={{
        ...DARK_LAYOUT,
        height: 340,
        margin: { t: 8, l: 56, r: 12, b: 110 },
        legend: { orientation: "h", y: -0.38, x: 0 },
        xaxis: { ...AXIS_STYLE, domain: [0, 0.42], title: { text: "Time (ms)" } },
        yaxis: { ...AXIS_STYLE, title: { text: "Amplitude" } },
        xaxis2: { ...AXIS_STYLE, domain: [0.55, 1], title: { text: "Frequency (Hz)" }, anchor: "y2" },
        yaxis2: { ...AXIS_STYLE, anchor: "x2", title: { text: "Gain" }, range: [0, 1.05] },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 340 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}

export interface GatherChartProps {
  angles: number[];
  timeMs: number[];
  /** [angle][sample] */
  traces: ArrayLike<number>[];
  height?: number;
  title?: string;
  /** Zoom the time axis to where the gather has signal. */
  zoomToSignal?: boolean;
}

/** Variable-density gather display: incidence angle across, time down. */
export function GatherChart({ angles, timeMs, traces, height = 420, title, zoomToSignal = false }: GatherChartProps) {
  let absMax = 0;
  for (const tr of traces) for (let s = 0; s < tr.length; s++) absMax = Math.max(absMax, Math.abs(tr[s]));
  if (absMax === 0) absMax = 1;
  const z = timeMs.map((_, s) => traces.map((tr) => tr[s]));
  const win = zoomToSignal ? activeTimeWindow(timeMs, traces.map((tr) => Array.from(tr))) : null;
  return (
    <Plot
      data={[
        {
          type: "heatmap",
          x: angles,
          y: timeMs,
          z,
          zmin: -absMax,
          zmax: absMax,
          colorscale: resolveColorscale("seismics", false),
          colorbar: { title: { text: "amplitude" }, thickness: 10 },
          hovertemplate: "angle %{x}°<br>time %{y} ms<br>amp %{z:.4f}<extra></extra>",
        } as Plotly.Data,
      ]}
      layout={{
        ...DARK_LAYOUT,
        height,
        margin: { t: title ? 32 : 8, l: 64, r: 12, b: 48 },
        title: title ? { text: title, font: { size: 13 } } : undefined,
        xaxis: { ...AXIS_STYLE, title: { text: "Incidence angle (°)" } },
        yaxis: { ...AXIS_STYLE, title: { text: "Time (ms)" }, ...(win ? { range: [win[1], win[0]] } : { autorange: "reversed" }) },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}
