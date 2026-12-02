/**
 * Tests for RunCompare: run pickers, parameter diff (changed only / all),
 * realised diff, side-by-side slices with a shared colour range, and
 * explicit alignment problems.
 */
import React from "react";
import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";
import type { CompareResponse } from "../types/review";

vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return {
    default: () =>
      function MockPlot(props: any) {
        const t = props.data[0];
        return <div data-testid="plot" data-zmin={t.zmin} data-zmax={t.zmax} data-title={props.layout?.title?.text} />;
      },
  };
});

// Slices: A spans ±2, B spans ±4.
const sliceFor = (url: string | null) =>
  url
    ? {
        data: url.includes("runA") ? new Float32Array([-2, 1, 2, 0]) : new Float32Array([-4, 1, 4, 0]),
        shape: [2, 2] as [number, number],
        loading: false,
        error: null,
      }
    : { data: null, shape: null, loading: false, error: null };
const mockUseSliceAt = vi.fn();
vi.mock("../hooks/zarrSlice", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../hooks/zarrSlice")>()),
  useSliceAt: (...a: unknown[]) => mockUseSliceAt(...a),
}));

const mockListRuns = vi.fn();
const mockCompare = vi.fn();
vi.mock("../api/client", () => ({
  listRuns: (...a: unknown[]) => mockListRuns(...a),
  fetchCompare: (...a: unknown[]) => mockCompare(...a),
}));

import RunCompare, { allRows, diffRows, flattenConfig } from "../components/RunCompare";

const RUNS = [
  { run_id: "A", status: "COMPLETE", config: { digi: 4, max_number_faults: 6, sand_layer_fraction: { min: 0.05, max: 0.25 }, project_folder: "/p" }, started_at: "", ended_at: null, output_folder: "/p" },
  // as served by GET /api/runs: config_json string
  { run_id: "B", status: "COMPLETE", config_json: JSON.stringify({ digi: 4, max_number_faults: 8, sand_layer_fraction: { min: 0.05, max: 0.3 }, project_folder: "/q" }), started_at: "", ended_at: null, output_folder: "/q" },
];

const SIDE = (run: string) => ({
  available: true as const,
  store_path: "seismic/seismicCubes_cumsum__7_degrees_1201_2150.zarr",
  variable: "amplitude",
  shape: [50, 50, 509],
  dims: ["inline", "crossline", "time"],
  dtype: "float32",
  attrs: { sample_rate_ms: 4 },
  url: `/api/zarr/out/${run}/seismic/near.zarr`,
});

const BASE: CompareResponse = {
  run_a: { run_id: "A", status: "COMPLETE", seed: 42 },
  run_b: { run_id: "B", status: "COMPLETE", seed: 7 },
  ignored_keys: ["run_id", "project_folder", "work_folder"],
  parameter_diff: {
    changed: [
      { key: "max_number_faults", a: 6, b: 8 },
      { key: "sand_layer_fraction.max", a: 0.25, b: 0.3 },
    ],
    only_a: [],
    only_b: [],
    unchanged_count: 2,
  },
  realised_diff: { changed: [{ key: "number_faults", a: 1, b: 3 }], only_a: [], only_b: [], unchanged_count: 5 },
  arrays: [
    { key: "geology/faulted_lithology.zarr", in_a: true, in_b: true, shape_a: [50, 50, 510], shape_b: [50, 50, 510], aligned: true },
    { key: "seismic/seismicCubes_cumsum__24_degrees.zarr", in_a: true, in_b: true, shape_a: [50, 50, 509], shape_b: [50, 50, 509], aligned: true },
    { key: "seismic/seismicCubes_cumsum__7_degrees.zarr", in_a: true, in_b: true, shape_a: [50, 50, 509], shape_b: [50, 50, 509], aligned: true },
  ],
  slice: null,
};

function withSlice(problems: string[] = []): CompareResponse {
  return {
    ...BASE,
    slice: { array: "seismic/seismicCubes_cumsum__7_degrees.zarr", axis: "inline", index: 25, a: SIDE("runA"), b: SIDE("runB"), aligned: problems.length === 0, problems },
  };
}

describe("diff helpers", () => {
  it("flattens nested config like the API", () => {
    expect(flattenConfig({ a: 1, s: { min: 1, max: 2 }, l: [1, 2] })).toEqual({ a: 1, "s.min": 1, "s.max": 2, l: [1, 2] });
  });

  it("allRows lists changed first, then every other key, minus ignored keys", () => {
    const rows = allRows(BASE.parameter_diff, RUNS[0].config!, JSON.parse(RUNS[1].config_json!), BASE.ignored_keys);
    expect(rows.map((r) => [r.key, r.kind])).toEqual([
      ["max_number_faults", "changed"],
      ["sand_layer_fraction.max", "changed"],
      ["digi", "same"],
      ["sand_layer_fraction.min", "same"],
    ]);
    expect(diffRows(BASE.parameter_diff)).toHaveLength(2);
  });
});

describe("RunCompare", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    mockListRuns.mockResolvedValue(RUNS);
    mockUseSliceAt.mockImplementation((url: string | null) => sliceFor(url));
    mockCompare.mockImplementation((_a: string, _b: string, opts?: { array?: string }) =>
      Promise.resolve(opts?.array ? withSlice() : BASE)
    );
  });

  it("asks for two runs until both are picked", async () => {
    render(<RunCompare />);
    expect(screen.getByText("Pick two different runs")).toBeInTheDocument();
    await waitFor(() => expect(screen.getAllByRole("option", { name: "A · COMPLETE" })).toHaveLength(2));
    fireEvent.change(screen.getByLabelText("Run A"), { target: { value: "A" } });
    fireEvent.change(screen.getByLabelText("Run B"), { target: { value: "B" } });
    await waitFor(() => expect(mockCompare).toHaveBeenCalledWith("A", "B"));
  });

  it("shows changed parameters only, and every parameter when toggled", async () => {
    render(<RunCompare initialA="A" initialB="B" />);
    const table = await screen.findByRole("table", { name: "Parameter differences" });
    expect(within(table).getByText("max_number_faults")).toBeInTheDocument();
    expect(within(table).queryByText("digi")).not.toBeInTheDocument();
    expect(screen.getByText(/2 changed · 2 unchanged/)).toBeInTheDocument();
    await waitFor(() => expect(mockListRuns).toHaveBeenCalled());
    await userEvent.click(screen.getByRole("checkbox", { name: /show all parameters/i }));
    expect(within(screen.getByRole("table", { name: "Parameter differences" })).getByText("digi")).toBeInTheDocument();
    expect(within(screen.getByRole("table", { name: "Realised differences" })).getByText("number_faults")).toBeInTheDocument();
    expect(screen.getByText("A seed 42")).toBeInTheDocument();
  });

  it("defaults to the nearest-angle stack and loads the same slice from both runs with a shared colour range", async () => {
    render(<RunCompare initialA="A" initialB="B" />);
    await waitFor(() =>
      expect(mockCompare).toHaveBeenCalledWith("A", "B", { array: "seismic/seismicCubes_cumsum__7_degrees.zarr", axis: "inline", index: 25 })
    );
    await waitFor(() => expect(screen.getAllByTestId("plot")).toHaveLength(2));
    const [pa, pb] = screen.getAllByTestId("plot");
    expect(pa).toHaveAttribute("data-title", "A: A");
    expect(pb).toHaveAttribute("data-title", "B: B");
    // seismic -> symmetric; shared range = union of ±2 and ±4
    expect([pa.getAttribute("data-zmin"), pa.getAttribute("data-zmax")]).toEqual(["-4", "4"]);
    expect([pb.getAttribute("data-zmin"), pb.getAttribute("data-zmax")]).toEqual(["-4", "4"]);
    const urls = mockUseSliceAt.mock.calls.map((c) => c[0]).filter(Boolean);
    expect(urls.some((u: string) => u.endsWith("/api/zarr/out/runA/seismic/near.zarr"))).toBe(true);

    await userEvent.click(screen.getByRole("checkbox", { name: /shared colour range/i }));
    const [qa, qb] = screen.getAllByTestId("plot");
    expect(qa.getAttribute("data-zmax")).toBe("2");
    expect(qb.getAttribute("data-zmax")).toBe("4");
  });

  it("changing axis requests the middle of that axis", async () => {
    render(<RunCompare initialA="A" initialB="B" />);
    await waitFor(() => expect(screen.getAllByTestId("plot")).toHaveLength(2));
    fireEvent.change(screen.getByLabelText("Slice axis"), { target: { value: "time" } });
    await waitFor(() =>
      expect(mockCompare).toHaveBeenCalledWith("A", "B", expect.objectContaining({ axis: "time", index: 254 }))
    );
  });

  it("shows alignment problems from the API verbatim", async () => {
    mockCompare.mockImplementation((_a: string, _b: string, opts?: { array?: string }) =>
      Promise.resolve(opts?.array ? withSlice(["shapes/dims differ: A [50, 50, 509] vs B [60, 60, 509]"]) : BASE)
    );
    render(<RunCompare initialA="A" initialB="B" />);
    expect(await screen.findByText("Slices are not fully aligned")).toBeInTheDocument();
    expect(screen.getByText(/shapes\/dims differ/)).toBeInTheDocument();
  });

  it("an array missing in one run says so for that side", async () => {
    mockCompare.mockImplementation((_a: string, _b: string, opts?: { array?: string }) =>
      Promise.resolve(
        opts?.array
          ? { ...withSlice(["array is missing in one run"]), slice: { ...withSlice().slice!, b: { available: false, reason: "run B has no array 'x'" }, aligned: false, problems: ["array is missing in one run"] } }
          : BASE
      )
    );
    render(<RunCompare initialA="A" initialB="B" />);
    expect(await screen.findByText(/B: not available/)).toBeInTheDocument();
    expect(screen.getByText("run B has no array 'x'")).toBeInTheDocument();
  });

  it("reports a failed comparison", async () => {
    mockCompare.mockRejectedValue(new Error("GET /api/compare: 404 — Run B 'B' not found"));
    render(<RunCompare initialA="A" initialB="B" />);
    expect(await screen.findByText("Comparison failed")).toBeInTheDocument();
    expect(screen.getByText(/Run B 'B' not found/)).toBeInTheDocument();
  });
});
