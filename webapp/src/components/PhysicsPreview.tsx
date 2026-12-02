/**
 * Physics preview charts (synchronous /api/preview/* endpoints):
 * RPM depth trends, AVO intercept–gradient crossplot (with reference AVO
 * classes) and the Ricker wavelet with its spectrum.
 */
import React from "react";
import { Callout, Card, Elevation, Intent, Spinner } from "@blueprintjs/core";
import { previewAvo, previewRpmTrends, previewWavelet } from "../api/client";
import { useDebouncedRequest } from "../hooks/useDebounced";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import type { AvoResponse, RpmTrendsResponse, WaveletResponse } from "../types/review";

export interface PhysicsInputs {
  rpm: string;
  depthM: number;
  angles: number[];
  zMax: number;
  peakHz: number;
  digi: number;
}

export const FLUID_COLORS: Record<string, string> = {
  shale: "#a7b6c2",
  brine: "#40c4ff",
  brine_sand: "#40c4ff",
  oil: "#69f0ae",
  oil_sand: "#69f0ae",
  gas: "#ff5252",
  gas_sand: "#ff5252",
};

const CURVE_LABEL: Record<string, string> = {
  shale: "Shale",
  brine_sand: "Brine sand",
  oil_sand: "Oil sand",
  gas_sand: "Gas sand",
};

function ChartCard({
  title,
  subtitle,
  loading,
  error,
  children,
}: {
  title: string;
  subtitle?: string;
  loading: boolean;
  error: string | null;
  children: React.ReactNode;
}) {
  return (
    <Card elevation={Elevation.ONE} style={{ padding: 12, minWidth: 0 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h5 className="bp5-heading" style={{ margin: 0 }}>
          {title}
        </h5>
        {loading && <Spinner size={16} />}
      </div>
      {subtitle && <p style={{ fontSize: 11, color: "#a7b6c2", margin: "2px 0 4px" }}>{subtitle}</p>}
      {error && (
        <Callout intent={Intent.DANGER} icon="error" style={{ marginBottom: 6 }}>
          {error}
        </Callout>
      )}
      {children}
    </Card>
  );
}

export function RpmTrendsChart({ data }: { data: RpmTrendsResponse }) {
  const props = [
    ["vp", "Vp (m/s)"],
    ["vs", "Vs (m/s)"],
    ["rho", "Density (g/cc)"],
  ] as const;
  const traces: Plotly.Data[] = [];
  props.forEach(([prop], n) => {
    for (const [name, curves] of Object.entries(data.curves)) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: curves[prop],
        y: data.depth_m,
        name: CURVE_LABEL[name] ?? name,
        legendgroup: name,
        showlegend: n === 0,
        line: { color: FLUID_COLORS[name] ?? "#fff", width: 2 },
        xaxis: n === 0 ? "x" : `x${n + 1}`,
        yaxis: "y",
      } as Plotly.Data);
    }
  });
  return (
    <Plot
      data={traces}
      layout={{
        ...DARK_LAYOUT,
        height: 380,
        margin: { t: 8, l: 64, r: 12, b: 96 },
        legend: { orientation: "h", y: -0.32, x: 0 },
        yaxis: { ...AXIS_STYLE, title: { text: "Depth (m)" }, autorange: "reversed" },
        xaxis: { ...AXIS_STYLE, domain: [0, 0.31], nticks: 4, tickangle: 0, title: { text: props[0][1] } },
        xaxis2: { ...AXIS_STYLE, domain: [0.345, 0.655], nticks: 4, tickangle: 0, title: { text: props[1][1] } },
        xaxis3: { ...AXIS_STYLE, domain: [0.69, 1], nticks: 4, tickangle: 0, title: { text: props[2][1] } },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 380 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}

export function AvoChart({ data }: { data: AvoResponse }) {
  const fluids = data.points.filter((p) => p.kind === "rpm_fluid");
  const refs = data.points.filter((p) => p.kind === "reference_class");
  const hover = (p: AvoResponse["points"][number]) =>
    `${p.label}<br>A = ${p.intercept.toFixed(3)}, B = ${p.gradient.toFixed(3)}<br>` +
    p.rpp.map((r) => `R(${r.angle_deg}°) = ${r.rpp.toFixed(3)}`).join("<br>");
  const traces: Plotly.Data[] = fluids.map(
    (p) =>
      ({
        type: "scatter",
        mode: "markers",
        x: [p.intercept],
        y: [p.gradient],
        name: p.label,
        marker: { size: 13, color: FLUID_COLORS[p.fluid ?? ""] ?? "#fff", line: { width: 1, color: "#000" } },
        hovertext: [hover(p)],
        hoverinfo: "text",
      }) as Plotly.Data
  );
  if (refs.length) {
    traces.push({
      type: "scatter",
      mode: "text+markers",
      x: refs.map((p) => p.intercept),
      y: refs.map((p) => p.gradient),
      text: refs.map((p) => p.label),
      textposition: "top center",
      textfont: { size: 10, color: "#a7b6c2" },
      name: "Reference AVO classes",
      marker: { symbol: "diamond-open", size: 10, color: "#a7b6c2" },
      hovertext: refs.map(hover),
      hoverinfo: "text",
    } as Plotly.Data);
  }
  return (
    <Plot
      data={traces}
      layout={{
        ...DARK_LAYOUT,
        height: 380,
        margin: { t: 8, l: 64, r: 12, b: 96 },
        legend: { orientation: "h", y: -0.32, x: 0 },
        xaxis: { ...AXIS_STYLE, title: { text: "Intercept A (Rpp at 0°)" }, zeroline: true, zerolinewidth: 2 },
        yaxis: { ...AXIS_STYLE, title: { text: "Gradient B" }, zeroline: true, zerolinewidth: 2 },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 380 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}

export function WaveletChart({ data }: { data: WaveletResponse }) {
  return (
    <Plot
      data={[
        { type: "scatter", mode: "lines", x: data.time_ms, y: data.amplitude, name: "Wavelet", line: { color: "#8abbff" } },
        {
          type: "scatter",
          mode: "lines",
          x: data.spectrum.frequency_hz,
          y: data.spectrum.amplitude,
          name: "Amplitude spectrum",
          xaxis: "x2",
          yaxis: "y2",
          line: { color: "#ffd54f" },
        } as Plotly.Data,
      ]}
      layout={{
        ...DARK_LAYOUT,
        height: 380,
        margin: { t: 8, l: 56, r: 12, b: 96 },
        showlegend: false,
        xaxis: { ...AXIS_STYLE, domain: [0, 0.46], title: { text: "Time (ms)" } },
        yaxis: { ...AXIS_STYLE, title: { text: "Amplitude (normalised)" } },
        xaxis2: { ...AXIS_STYLE, domain: [0.56, 1], title: { text: "Frequency (Hz)" }, anchor: "y2" },
        yaxis2: { ...AXIS_STYLE, anchor: "x2", title: { text: "Spectrum (normalised)" } },
      } as Partial<Plotly.Layout>}
      useResizeHandler
      style={{ width: "100%", height: 380 }}
      config={{ responsive: true, displaylogo: false }}
    />
  );
}

export default function PhysicsPreview({ inputs }: { inputs: PhysicsInputs }): React.ReactElement {
  const { rpm, depthM, angles, zMax, peakHz, digi } = inputs;
  const trends = useDebouncedRequest(
    JSON.stringify(["trends", rpm, zMax]),
    () => previewRpmTrends({ rpm, z_min: 0, z_max: zMax, z_step: Math.max(5, zMax / 200) }),
    400,
    !!rpm
  );
  const avo = useDebouncedRequest(
    JSON.stringify(["avo", rpm, depthM, angles]),
    () => previewAvo({ rpm, depth_m: depthM, incident_angles: angles, include_reference_classes: true }),
    400,
    !!rpm && angles.length > 0
  );
  const wavelet = useDebouncedRequest(
    JSON.stringify(["wavelet", peakHz, digi]),
    () => previewWavelet({ peak_hz: peakHz, digi }),
    400
  );

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(380px, 1fr))", gap: 12 }}>
      <ChartCard
        title="Rock-physics trends"
        subtitle={`Model "${rpm}": shale and brine/oil/gas sand vs depth`}
        loading={trends.loading}
        error={trends.error}
      >
        {trends.data && <RpmTrendsChart data={trends.data} />}
      </ChartCard>
      <ChartCard
        title="AVO crossplot"
        subtitle={`Sand under shale at ${depthM} m; angles ${angles.join(", ")}°; Shuey A/B, exact Zoeppritz R(θ) on hover`}
        loading={avo.loading}
        error={angles.length === 0 ? "Add at least one incident angle." : avo.error}
      >
        {avo.data && <AvoChart data={avo.data} />}
      </ChartCard>
      <ChartCard
        title="Wavelet"
        subtitle={`Zero-phase Ricker, ${peakHz} Hz peak, ${digi} ms sampling`}
        loading={wavelet.loading}
        error={wavelet.error}
      >
        {wavelet.data && <WaveletChart data={wavelet.data} />}
      </ChartCard>
    </div>
  );
}
