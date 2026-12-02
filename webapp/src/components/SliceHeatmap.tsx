/**
 * SliceHeatmap — pure renderer for one 2-D slice of a 3-D volume.
 *
 * Takes already-loaded slice data (see hooks/zarrSlice.ts) and draws it with
 * labelled, unit-annotated axes, an optional colour range override (used for a
 * shared range in the run comparison), outline overlays (closures, faults,
 * labels) and an inspected-voxel marker.  Clicking a cell reports the voxel
 * (i, j, k) it corresponds to.
 */
import React from "react";
import { Plot, DARK_LAYOUT, AXIS_STYLE } from "./plotly";
import { resolveColorscale } from "./ColormapSelector";
import type { SliceType } from "../hooks/zarrSlice";
import { axisInfo, cellFromVoxel, sliceRange, voxelFromCell } from "./sliceUtils";
import type { RangeMode, Voxel } from "./sliceUtils";

export type { RangeMode, Voxel } from "./sliceUtils";

export interface OverlayData {
  id: string;
  label: string;
  color: string;
  data: Float32Array;
  shape: [number, number];
}

/** Transpose [rows, cols] row-major data to z[col][row] (Plotly: z[y][x]). */
function transpose(data: Float32Array, rows: number, cols: number, maxRows = rows, maxCols = cols, mask = false): number[][] {
  const z: number[][] = [];
  for (let c = 0; c < maxCols; c++) {
    const line: number[] = new Array(maxRows);
    for (let r = 0; r < maxRows; r++) {
      const v = data[r * cols + c];
      line[r] = mask ? (isFinite(v) && v > 0 ? 1 : 0) : v;
    }
    z.push(line);
  }
  return z;
}

function range(n: number, scale = 1): number[] {
  return Array.from({ length: n }, (_, k) => k * scale);
}

export interface SliceHeatmapProps {
  data: Float32Array;
  shape: [number, number];
  sliceType: SliceType;
  sliceIndex: number;
  dims: string[];
  colormap: string;
  reversed: boolean;
  /** Seismic volumes default to symmetric, everything else to min–max. */
  rangeMode: RangeMode;
  /** Overrides the computed range (e.g. shared across two slices). */
  zRange?: [number, number];
  sampleRateMs?: number;
  colorbarTitle?: string;
  title?: string;
  overlays?: OverlayData[];
  marker?: Voxel | null;
  onVoxelClick?: (v: Voxel) => void;
  onGraphReady?: (gd: HTMLElement) => void;
  height?: number;
}

export default function SliceHeatmap({
  data,
  shape,
  sliceType,
  sliceIndex,
  dims,
  colormap,
  reversed,
  rangeMode,
  zRange,
  sampleRateMs,
  colorbarTitle,
  title,
  overlays = [],
  marker,
  onVoxelClick,
  onGraphReady,
  height = 460,
}: SliceHeatmapProps): React.ReactElement {
  const [rows, cols] = shape;
  const ax = axisInfo(sliceType, dims, sampleRateMs);
  const x = range(rows);
  const y = range(cols, ax.yScale);
  const z = transpose(data, rows, cols);
  const [zmin, zmax] = zRange ?? sliceRange(data, rangeMode);

  // Plain `heatmap` (raster image in SVG) rather than `heatmapgl`: gl2d draws its
  // axes in WebGL (y tick labels vanish with a reversed range), has no SVG drag
  // layer for click events / overlays, and is removed in Plotly 3.
  const traces: Plotly.Data[] = [
    {
      type: "heatmap",
      zsmooth: false,
      x,
      y,
      z,
      colorscale: resolveColorscale(colormap, reversed),
      zmin,
      zmax,
      showscale: true,
      colorbar: { title: { text: colorbarTitle ?? "" }, thickness: 12 },
      hoverinfo: "x+y+z",
      name: colorbarTitle ?? "value",
    } as Plotly.Data,
  ];

  for (const ov of overlays) {
    // Overlays can be one time sample longer/shorter (seismic vs geology cube);
    // draw the overlapping part only.
    const r = Math.min(rows, ov.shape[0]);
    const c = Math.min(cols, ov.shape[1]);
    traces.push({
      type: "contour",
      x: x.slice(0, r),
      y: y.slice(0, c),
      z: transpose(ov.data, ov.shape[0], ov.shape[1], r, c, true),
      contours: { start: 0.5, end: 0.5, size: 1, coloring: "lines" },
      line: { color: ov.color, width: 1.5 },
      colorscale: [[0, ov.color], [1, ov.color]],
      showscale: false,
      hoverinfo: "skip",
      name: ov.label,
      showlegend: true,
    } as Plotly.Data);
  }

  const cell = marker ? cellFromVoxel(sliceType, sliceIndex, marker) : null;
  if (cell) {
    traces.push({
      type: "scatter",
      mode: "markers",
      x: [cell[0]],
      y: [cell[1] * ax.yScale],
      marker: { symbol: "x-thin", size: 14, line: { width: 3, color: "#ffffff" }, color: "#ffffff" },
      hoverinfo: "skip",
      name: "inspected point",
      showlegend: false,
    } as Plotly.Data);
  }

  const isTimeslice = sliceType === "timeslice";

  return (
    <Plot
      data={traces}
      layout={{
        ...DARK_LAYOUT,
        title: title ? { text: title, font: { size: 13 } } : undefined,
        margin: { t: title ? 36 : 16, l: 64, r: 16, b: 52 },
        showlegend: overlays.length > 0,
        legend: { orientation: "h", y: -0.18, bgcolor: "rgba(0,0,0,0)" },
        xaxis: { ...AXIS_STYLE, title: { text: ax.xTitle }, showgrid: false },
        yaxis: {
          ...AXIS_STYLE,
          title: { text: ax.yTitle },
          showgrid: false,
          // Time/depth increases downward; timeslices keep normal orientation.
          autorange: isTimeslice ? true : "reversed",
        },
      }}
      onInitialized={(_fig: unknown, gd: HTMLElement) => onGraphReady?.(gd)}
      onClick={(ev: Readonly<Plotly.PlotMouseEvent>) => {
        if (!onVoxelClick) return;
        const pt = ev.points?.[0];
        if (!pt || typeof pt.x !== "number" || typeof pt.y !== "number") return;
        const row = Math.round(pt.x);
        const col = Math.round(pt.y / ax.yScale);
        if (row < 0 || row >= rows || col < 0 || col >= cols) return;
        onVoxelClick(voxelFromCell(sliceType, sliceIndex, row, col));
      }}
      useResizeHandler
      style={{ width: "100%", height }}
      config={{ responsive: true, displayModeBar: true, displaylogo: false }}
    />
  );
}
