/**
 * Pure helpers for slice display: axis labels/units, colour ranges and the
 * mapping between slice cells and voxel indices (i = inline, j = crossline,
 * k = time sample).  Kept free of React/Plotly so they are easy to test and
 * are not hidden by component mocks.
 */
import type { SliceType } from "../hooks/zarrSlice";
import type { VolumeInfo } from "../types/manifest";

export type RangeMode = "symmetric" | "minmax";

export interface Voxel {
  i: number;
  j: number;
  k: number;
}

export interface AxisInfo {
  /** dimension name along plot x (slice rows) and y (slice cols) */
  xDim: string;
  yDim: string;
  xTitle: string;
  yTitle: string;
  /** multiply the y index by this to get the plotted y coordinate (ms for time) */
  yScale: number;
}

const DIM_LABEL: Record<string, string> = {
  inline: "Inline",
  crossline: "Crossline",
  time: "Time",
  horizon: "Horizon",
};

function dimTitle(dim: string, sampleRateMs?: number): string {
  const name = DIM_LABEL[dim] ?? dim.charAt(0).toUpperCase() + dim.slice(1);
  if (dim === "inline" || dim === "crossline") return `${name} (trace no.)`;
  if (dim === "time") return sampleRateMs ? `${name} (ms)` : `${name} (sample no.)`;
  return `${name} (index)`;
}

/**
 * Axis layout for a slice.  zarrita returns [rows, cols]; rows go along x and
 * cols along y (the time/horizon axis is vertical for inline/crossline slices).
 */
export function axisInfo(sliceType: SliceType, dims: string[], sampleRateMs?: number): AxisInfo {
  const d0 = dims[0] ?? "inline";
  const d1 = dims[1] ?? "crossline";
  const d2 = dims[2] ?? "time";
  const [xDim, yDim] =
    sliceType === "inline" ? [d1, d2] : sliceType === "crossline" ? [d0, d2] : [d0, d1];
  const yScale = yDim === "time" && sampleRateMs ? sampleRateMs : 1;
  return {
    xDim,
    yDim,
    xTitle: dimTitle(xDim, sampleRateMs),
    yTitle: dimTitle(yDim, sampleRateMs),
    yScale,
  };
}

/** Colour range of a slice: ±max|v| (zero at the colormap centre) or [min, max]. */
export function sliceRange(data: ArrayLike<number>, mode: RangeMode): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  let absMax = 0;
  for (let n = 0; n < data.length; n++) {
    const v = data[n];
    if (!isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    const a = Math.abs(v);
    if (a > absMax) absMax = a;
  }
  if (mode === "symmetric") {
    const m = absMax === 0 ? 1 : absMax;
    return [-m, m];
  }
  if (!isFinite(lo) || !isFinite(hi)) return [0, 1];
  if (lo === hi) return [lo - 0.5, hi + 0.5];
  return [lo, hi];
}

/** Union of several ranges (for a shared colour scale). */
export function unionRange(ranges: Array<[number, number]>): [number, number] | undefined {
  if (ranges.length === 0) return undefined;
  return [Math.min(...ranges.map((r) => r[0])), Math.max(...ranges.map((r) => r[1]))];
}

/** Voxel (i, j, k) of slice cell (row, col) for a slice at `sliceIndex`. */
export function voxelFromCell(sliceType: SliceType, sliceIndex: number, row: number, col: number): Voxel {
  if (sliceType === "inline") return { i: sliceIndex, j: row, k: col };
  if (sliceType === "crossline") return { i: row, j: sliceIndex, k: col };
  return { i: row, j: col, k: sliceIndex };
}

/** Slice cell (row, col) of a voxel, or null if the voxel is not on this slice. */
export function cellFromVoxel(sliceType: SliceType, sliceIndex: number, v: Voxel): [number, number] | null {
  if (sliceType === "inline") return v.i === sliceIndex ? [v.j, v.k] : null;
  if (sliceType === "crossline") return v.j === sliceIndex ? [v.i, v.k] : null;
  return v.k === sliceIndex ? [v.i, v.j] : null;
}

/** Default colour range for a volume group: amplitudes are symmetric about zero. */
export function defaultRangeMode(group: string): RangeMode {
  return group === "Seismic" ? "symmetric" : "minmax";
}

/** Sample interval of a volume: its own `sample_rate_ms` attr first, then the run's digi. */
export function volumeSampleRate(volume: VolumeInfo, fallback?: number): number | undefined {
  const sr = Number(volume.attrs?.sample_rate_ms);
  return isFinite(sr) && sr > 0 ? sr : fallback;
}

/** A reviewer-friendly first volume: the near-angle cumulative-sum stack, else any amplitude cube. */
export function preferredVolume(volumes: VolumeInfo[]): VolumeInfo | undefined {
  const stack = /^seismic\/seismicCubes_cumsum__(\d+)_degrees(_\d{4}_\d{4})?\.zarr$/;
  const stacks = volumes
    .filter((v) => stack.test(v.store_path))
    .sort((a, b) => Number(stack.exec(a.store_path)![1]) - Number(stack.exec(b.store_path)![1]));
  return stacks[0] ?? volumes.find((v) => v.group === "Seismic" && v.variable === "amplitude") ?? volumes[0];
}
