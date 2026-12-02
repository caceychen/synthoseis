/** Tests for the pure slice helpers (axis units, colour ranges, voxel mapping). */
import { describe, it, expect } from "vitest";
import {
  axisInfo,
  cellFromVoxel,
  defaultRangeMode,
  preferredVolume,
  sliceRange,
  unionRange,
  volumeSampleRate,
  voxelFromCell,
} from "../components/sliceUtils";
import type { VolumeInfo } from "../types/manifest";

const DIMS = ["inline", "crossline", "time"];

describe("axisInfo", () => {
  it("inline slice: crossline traces along x, time (ms) down y", () => {
    const ax = axisInfo("inline", DIMS, 4);
    expect(ax.xTitle).toBe("Crossline (trace no.)");
    expect(ax.yTitle).toBe("Time (ms)");
    expect(ax.yScale).toBe(4);
  });

  it("falls back to sample numbers when the sample interval is unknown", () => {
    const ax = axisInfo("crossline", DIMS);
    expect(ax.xTitle).toBe("Inline (trace no.)");
    expect(ax.yTitle).toBe("Time (sample no.)");
    expect(ax.yScale).toBe(1);
  });

  it("timeslice: inline along x, crossline along y (matches the data transpose)", () => {
    const ax = axisInfo("timeslice", DIMS, 4);
    expect([ax.xDim, ax.yDim]).toEqual(["inline", "crossline"]);
    expect(ax.yScale).toBe(1);
  });

  it("horizon volumes label the third axis as an index", () => {
    expect(axisInfo("inline", ["inline", "crossline", "horizon"], 4).yTitle).toBe("Horizon (index)");
  });
});

describe("sliceRange", () => {
  const data = new Float32Array([-2, 1, 3, NaN]);

  it("symmetric range is ±max|v| ignoring NaN", () => {
    expect(sliceRange(data, "symmetric")).toEqual([-3, 3]);
  });

  it("min–max range ignores NaN", () => {
    expect(sliceRange(data, "minmax")).toEqual([-2, 3]);
  });

  it("degenerate slices still give a usable range", () => {
    expect(sliceRange(new Float32Array([0, 0]), "symmetric")).toEqual([-1, 1]);
    expect(sliceRange(new Float32Array([5, 5]), "minmax")).toEqual([4.5, 5.5]);
  });

  it("unionRange spans all inputs", () => {
    expect(unionRange([[-1, 2], [-3, 1]])).toEqual([-3, 2]);
    expect(unionRange([])).toBeUndefined();
  });
});

describe("voxel mapping", () => {
  it.each([
    ["inline", { i: 7, j: 2, k: 9 }],
    ["crossline", { i: 2, j: 7, k: 9 }],
    ["timeslice", { i: 2, j: 9, k: 7 }],
  ] as const)("%s slice cell (2, 9) at index 7", (st, voxel) => {
    expect(voxelFromCell(st, 7, 2, 9)).toEqual(voxel);
    expect(cellFromVoxel(st, 7, voxel)).toEqual([2, 9]);
  });

  it("a voxel off the current slice has no cell", () => {
    expect(cellFromVoxel("inline", 3, { i: 4, j: 0, k: 0 })).toBeNull();
  });
});

describe("defaults", () => {
  it("seismic amplitudes are symmetric, everything else min–max", () => {
    expect(defaultRangeMode("Seismic")).toBe("symmetric");
    expect(defaultRangeMode("Geology")).toBe("minmax");
    expect(defaultRangeMode("Closures")).toBe("minmax");
  });

  it("sample interval prefers the volume attr, then the run digi", () => {
    const vol = { attrs: { sample_rate_ms: 2 } } as unknown as VolumeInfo;
    expect(volumeSampleRate(vol, 4)).toBe(2);
    expect(volumeSampleRate({ attrs: {} } as unknown as VolumeInfo, 4)).toBe(4);
    expect(volumeSampleRate({ attrs: {} } as unknown as VolumeInfo)).toBeUndefined();
  });
});

describe("preferredVolume", () => {
  const v = (store_path: string, group = "Seismic", variable = "amplitude") =>
    ({ store_path, group, variable }) as unknown as VolumeInfo;

  it("picks the smallest-angle cumulative-sum stack", () => {
    const vols = [v("seismic/qc_volume_rho.zarr", "Seismic", "data"), v("seismic/seismicCubes_cumsum__24_degrees_1201_2150.zarr"), v("seismic/seismicCubes_cumsum__7_degrees_1201_2150.zarr")];
    expect(preferredVolume(vols)?.store_path).toBe("seismic/seismicCubes_cumsum__7_degrees_1201_2150.zarr");
  });

  it("falls back to any amplitude cube, then the first volume", () => {
    expect(preferredVolume([v("a.zarr", "QC", "data"), v("seismic/x.zarr")])?.store_path).toBe("seismic/x.zarr");
    expect(preferredVolume([v("a.zarr", "QC", "data")])?.store_path).toBe("a.zarr");
    expect(preferredVolume([])).toBeUndefined();
  });
});
