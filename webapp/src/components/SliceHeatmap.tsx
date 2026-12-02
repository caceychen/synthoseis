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

const PLOT_CONFIG = { responsive: true, displayModeBar: true, displaylogo: false } as const;
const NO_OVERLAY_DATA: OverlayData[] = [];

/**
 * Memoised: traces and layout are rebuilt only when their inputs change, so an
 * unrelated parent re-render (inspector, export state, ...) does not transpose
 * the slice again or make react-plotly call Plotly.react.
 */
function SliceHeatmap({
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
  overlays = NO_OVERLAY_DATA,
  marker,
  onVoxelClick,
  onGraphReady,
  height = 460,
}: SliceHeatmapProps): React.ReactElement {
  const [rows, cols] = shape;
  const ax = React.useMemo(() => axisInfo(sliceType, dims, sampleRateMs), [sliceType, dims, sampleRateMs]);
  const x = React.useMemo(() => range(rows), [rows]);
  const y = React.useMemo(() => range(cols, ax.yScale), [cols, ax.yScale]);
  const z = React.useMemo(() => transpose(data, rows, cols), [data, rows, cols]);
  const zLo = zRange?.[0];
  const zHi = zRange?.[1];
  const [zmin, zmax] = React.useMemo(
    () => (zLo !== undefined && zHi !== undefined ? [zLo, zHi] : sliceRange(data, rangeMode)),
    [data, rangeMode, zLo, zHi]
  );

  // Plain `heatmap` (raster image in SVG) rather than `heatmapgl`: gl2d draws its
  // axes in WebGL (y tick labels vanish with a reversed range), has no SVG drag
  // layer for click events / overlays, and is removed in Plotly 3.
  const heatmap = React.useMemo(
    () =>
      ({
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
      }) as Plotly.Data,
    [x, y, z, colormap, reversed, zmin, zmax, colorbarTitle]
  );

  const overlayTraces = React.useMemo(
    () =>
      overlays.map((ov) => {
        // Overlays can be one time sample longer/shorter (seismic vs geology cube);
        // draw the overlapping part only.
        const r = Math.min(rows, ov.shape[0]);
        const c = Math.min(cols, ov.shape[1]);
        return {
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
        } as Plotly.Data;
      }),
    [overlays, rows, cols, x, y]
  );

  const cell = marker ? cellFromVoxel(sliceType, sliceIndex, marker) : null;
  const markerX = cell ? cell[0] : null;
  const markerY = cell ? cell[1] * ax.yScale : null;
  const traces = React.useMemo(() => {
    const out = [heatmap, ...overlayTraces];
    if (markerX !== null && markerY !== null) {
      out.push({
        type: "scatter",
        mode: "markers",
        x: [markerX],
        y: [markerY],
        marker: { symbol: "x-thin", size: 14, line: { width: 3, color: "#ffffff" }, color: "#ffffff" },
        hoverinfo: "skip",
        name: "inspected point",
        showlegend: false,
      } as Plotly.Data);
    }
    return out;
  }, [heatmap, overlayTraces, markerX, markerY]);

  const isTimeslice = sliceType === "timeslice";
  const hasOverlays = overlays.length > 0;
  const layout = React.useMemo(
    () => ({
      ...DARK_LAYOUT,
      title: title ? { text: title, font: { size: 13 } } : undefined,
      margin: { t: title ? 36 : 16, l: 64, r: 16, b: 52 },
      showlegend: hasOverlays,
      legend: { orientation: "h" as const, y: -0.18, bgcolor: "rgba(0,0,0,0)" },
      xaxis: { ...AXIS_STYLE, title: { text: ax.xTitle }, showgrid: false },
      yaxis: {
        ...AXIS_STYLE,
        title: { text: ax.yTitle },
        showgrid: false,
        // Time/depth increases downward; timeslices keep normal orientation.
        autorange: isTimeslice ? true : ("reversed" as const),
      },
    }),
    [title, hasOverlays, ax.xTitle, ax.yTitle, isTimeslice]
  );
  const style = React.useMemo(() => ({ width: "100%", height }), [height]);

  // react-plotly skips re-binding handlers when data/layout are unchanged, so the
  // click handler is stable and reads the latest props from a ref.
  const latest = React.useRef({ onVoxelClick, sliceType, sliceIndex, rows, cols, yScale: ax.yScale });
  latest.current = { onVoxelClick, sliceType, sliceIndex, rows, cols, yScale: ax.yScale };
  const handleClick = React.useCallback((ev: Readonly<Plotly.PlotMouseEvent>) => {
    const { onVoxelClick: cb, sliceType: st, sliceIndex: si, rows: nr, cols: nc, yScale } = latest.current;
    if (!cb) return;
    const pt = ev.points?.[0];
    if (!pt || typeof pt.x !== "number" || typeof pt.y !== "number") return;
    const row = Math.round(pt.x);
    const col = Math.round(pt.y / yScale);
    if (row < 0 || row >= nr || col < 0 || col >= nc) return;
    cb(voxelFromCell(st, si, row, col));
  }, []);

  // Plotly wipes every listener on the graph div when it re-plots from scratch
  // (Plots.purge), but react-plotly attaches `onClick` only once -- so after such a
  // re-plot the slice silently stopped reporting clicks (click-to-inspect worked only
  // some of the time).  Re-bind the (stable) handler after every initialise/update;
  // removing it first keeps it at exactly one listener.
  const bindClick = React.useCallback(
    (gd: HTMLElement) => {
      const g = gd as unknown as {
        on?: (name: string, fn: (ev: Readonly<Plotly.PlotMouseEvent>) => void) => void;
        removeListener?: (name: string, fn: (ev: Readonly<Plotly.PlotMouseEvent>) => void) => void;
      };
      if (typeof g.on !== "function" || typeof g.removeListener !== "function") return;
      g.removeListener("plotly_click", handleClick);
      g.on("plotly_click", handleClick);
    },
    [handleClick]
  );

  return (
    <Plot
      data={traces}
      layout={layout}
      onInitialized={(_fig: unknown, gd: HTMLElement) => {
        bindClick(gd);
        onGraphReady?.(gd);
      }}
      onUpdate={(_fig: unknown, gd: HTMLElement) => bindClick(gd)}
      onClick={handleClick}
      useResizeHandler
      style={style}
      config={PLOT_CONFIG}
    />
  );
}

export default React.memo(SliceHeatmap);
