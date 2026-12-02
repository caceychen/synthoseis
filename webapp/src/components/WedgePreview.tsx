/**
 * Wedge preview (POST /api/preview/wedge): a reservoir between two shales,
 * thinning across the section, convolved with a Ricker wavelet.  Shows the
 * gather for one angle and the tuning curve (peak |amplitude| per trace).
 */
import React from "react";
import { Callout, FormGroup, HTMLSelect, HTMLTable, Intent, NumericInput, Spinner } from "@blueprintjs/core";
import { previewWedge } from "../api/client";
import { useDebouncedRequest } from "../hooks/useDebounced";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import { resolveColorscale } from "./ColormapSelector";
import type { WedgeResponse } from "../types/review";
import type { PhysicsInputs } from "./PhysicsPreview";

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

export default function WedgePreview({ inputs }: { inputs: PhysicsInputs }): React.ReactElement {
  const [fluid, setFluid] = React.useState<"gas" | "oil" | "brine">("gas");
  const [maxThickness, setMaxThickness] = React.useState(60);
  const [angleIdx, setAngleIdx] = React.useState(0);
  const { rpm, depthM, angles, peakHz, digi } = inputs;

  const req = {
    rpm,
    depth_m: depthM,
    fluid,
    incident_angles: angles.slice(0, 5),
    min_thickness_ms: 0,
    max_thickness_ms: maxThickness,
    digi,
    wavelet_hz: peakHz,
  };
  const wedge = useDebouncedRequest(JSON.stringify(req), () => previewWedge(req), 400, !!rpm && angles.length > 0);
  const idx = Math.min(angleIdx, Math.max(0, (wedge.data?.angles_deg.length ?? 1) - 1));

  return (
    <div>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-end" }}>
        <FormGroup label="Reservoir fluid" labelFor="wedge-fluid" style={{ margin: 0 }}>
          <HTMLSelect
            id="wedge-fluid"
            value={fluid}
            onChange={(e) => setFluid(e.target.value as "gas" | "oil" | "brine")}
            options={["gas", "oil", "brine"]}
          />
        </FormGroup>
        <FormGroup label="Max thickness" labelInfo="(ms TWT)" style={{ margin: 0 }}>
          <NumericInput value={maxThickness} min={1} max={1000} onValueChange={(v) => isFinite(v) && v > 0 && setMaxThickness(v)} style={{ width: 90 }} />
        </FormGroup>
        <FormGroup label="Angle shown" labelFor="wedge-angle" style={{ margin: 0 }}>
          <HTMLSelect
            id="wedge-angle"
            value={idx}
            onChange={(e) => setAngleIdx(Number(e.target.value))}
            options={(wedge.data?.angles_deg ?? angles).map((a, n) => ({ value: n, label: `${a}°` }))}
          />
        </FormGroup>
        {wedge.loading && <Spinner size={18} />}
      </div>
      {angles.length > 5 && (
        <Callout intent={Intent.WARNING} style={{ marginTop: 8 }}>
          The wedge uses the first 5 incident angles only.
        </Callout>
      )}
      {wedge.error && (
        <Callout intent={Intent.DANGER} icon="error" title="Wedge preview failed" style={{ marginTop: 8 }}>
          {wedge.error}
        </Callout>
      )}
      {wedge.data && (
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 8 }}>
          <div style={{ flex: "1 1 520px", minWidth: 0 }}>
            <WedgeChart data={wedge.data} angleIdx={idx} />
          </div>
          <div style={{ flex: "0 0 300px" }}>
            <h6 className="bp5-heading">Layers ({wedge.data.layer_source})</h6>
            <HTMLTable compact striped style={{ fontSize: 12, width: "100%" }}>
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Vp (m/s)</th>
                  <th>Vs (m/s)</th>
                  <th>ρ (g/cc)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(wedge.data.layers).map(([name, l]) => (
                  <tr key={name}>
                    <td>{name.replace("_", " ")}</td>
                    <td>{Math.round(l.vp)}</td>
                    <td>{Math.round(l.vs)}</td>
                    <td>{l.rho.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </HTMLTable>
            <p style={{ fontSize: 12, color: "#a7b6c2" }}>
              Reflection coefficients at {wedge.data.angles_deg[idx]}°: top {wedge.data.rc_top[idx]?.toFixed(4)}, base{" "}
              {wedge.data.rc_base[idx]?.toFixed(4)}.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
