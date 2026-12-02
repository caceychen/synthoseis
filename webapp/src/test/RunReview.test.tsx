/**
 * Tests for RunReview (one page per run): status, seed, parameters, QC plots,
 * explicit error banner for failed runs, unavailable items, not-found state.
 */
import React from "react";
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";
import type { RunSummary } from "../types/review";

vi.mock("../components/SliceExplorer", () => ({
  default: (props: any) => (
    <div data-testid="slice-explorer" data-run-id={props.runId} data-folder={props.folderPath} data-n={props.volumes.length} data-sr={props.sampleRateMs} />
  ),
}));

const mockSummary = vi.fn();
vi.mock("../api/client", async (importOriginal) => {
  const orig = await importOriginal<typeof import("../api/client")>();
  return {
    ApiError: orig.ApiError,
    exportParametersUrl: orig.exportParametersUrl,
    fetchRunSummary: (...a: unknown[]) => mockSummary(...a),
  };
});

import RunReview, { POLL_MS } from "../components/RunReview";
import { ApiError } from "../api/client";

const arr = (key: string, group: string, shape = [50, 50, 510]) => ({
  key,
  name: key.split("/").pop()!.replace(".zarr", ""),
  store_path: key,
  variable: "data",
  group,
  shape,
  dtype: "float32",
  dims: shape.length === 3 ? ["inline", "crossline", "time"] : ["x"],
  attrs: {},
  url: `/api/zarr/out/run/${key}`,
});

const COMPLETE: RunSummary = {
  run_id: "review_a",
  status: "COMPLETE",
  started_at: "2026-12-01T21:50:00",
  ended_at: "2026-12-01T21:51:00",
  exit_code: 0,
  error: null,
  seed: 42,
  seed_source: "run_config",
  config: { digi: 4, cube_shape: [50, 50, 500] },
  key_parameters: [
    { key: "cube_shape", label: "Cube shape (inline, crossline, time samples)", value: [50, 50, 500] },
    { key: "sand_layer_fraction", label: "Sand layer fraction", value: { min: 0.05, max: 0.25 } },
    { key: "include_salt", label: "Salt", value: false },
  ],
  realised_parameters: { number_faults: 3, fault_mode: "random", sn_db: 10.365346, sha: "ab3dba439b72cff0" },
  parameters_db: {},
  output: {
    folder: "/out/run",
    exists: true,
    cube_shape: [50, 50, 510],
    arrays: [arr("seismic/near.zarr", "Seismic"), arr("closures/hc_labels.zarr", "Closures"), arr("x1d.zarr", "QC", [10])],
    qc_plots: [
      { name: "QC_RPM_vs_Depth.png", type: "png", url: "/api/zarr/out/run/QC_RPM_vs_Depth.png" },
      { name: "qcplot_3D.html", type: "html", url: "/api/zarr/out/run/qcplot_3D.html" },
    ],
  },
  unavailable: [],
};

describe("RunReview", () => {
  beforeEach(() => vi.clearAllMocks());

  it("shows status, seed with source, key and realised parameters", async () => {
    mockSummary.mockResolvedValue(COMPLETE);
    render(<RunReview runId="review_a" />);
    expect(await screen.findByLabelText("Run status")).toHaveTextContent("COMPLETE");
    expect(screen.getByLabelText("Seed")).toHaveTextContent("42");
    expect(screen.getByText(/recorded at launch/)).toBeInTheDocument();
    expect(screen.getByText("Cube shape (inline, crossline, time samples)")).toBeInTheDocument();
    expect(screen.getByText("50, 50, 500")).toBeInTheDocument();
    expect(screen.getByText("0.05 – 0.25")).toBeInTheDocument();
    expect(screen.getByText("Faults drawn")).toBeInTheDocument();
    expect(screen.getByText("10.37")).toBeInTheDocument();
    expect(screen.getByText("exit code 0")).toBeInTheDocument();
  });

  it("renders QC plots as images and HTML QC as links", async () => {
    mockSummary.mockResolvedValue(COMPLETE);
    render(<RunReview runId="review_a" />);
    const img = await screen.findByAltText("QC_RPM_vs_Depth.png");
    expect(img).toHaveAttribute("src", "/api/zarr/out/run/QC_RPM_vs_Depth.png");
    expect(screen.getByRole("link", { name: "qcplot_3D.html" })).toHaveAttribute("href", "/api/zarr/out/run/qcplot_3D.html");
  });

  it("hands the 3-D arrays, folder, run id and digi to the slice explorer", async () => {
    mockSummary.mockResolvedValue(COMPLETE);
    render(<RunReview runId="review_a" />);
    const ex = await screen.findByTestId("slice-explorer");
    expect(ex).toHaveAttribute("data-run-id", "review_a");
    expect(ex).toHaveAttribute("data-folder", "/out/run");
    expect(ex).toHaveAttribute("data-n", "2");
    expect(ex).toHaveAttribute("data-sr", "4");
  });

  it("links the parameters download, logs and compare", async () => {
    mockSummary.mockResolvedValue(COMPLETE);
    render(<RunReview runId="review_a" />);
    await screen.findByLabelText("Run status");
    expect(screen.getByRole("button", { name: /parameters json/i }).closest("a")).toHaveAttribute(
      "href",
      "/api/runs/review_a/export/parameters"
    );
    expect(screen.getByRole("button", { name: /compare with another run/i }).closest("a")).toHaveAttribute(
      "href",
      "#/compare?a=review_a"
    );
  });

  it("failed run: clear error banner with exit code, message and log tail", async () => {
    mockSummary.mockResolvedValue({
      ...COMPLETE,
      status: "FAILED",
      exit_code: 1,
      error: {
        message: "Process exited with code 1",
        exit_code: 1,
        tail: "Process exited with code 1\nTraceback...\nValueError: zero-size array to reduction operation",
      },
      output: { folder: null, exists: false, cube_shape: [], arrays: [], qc_plots: [] },
      unavailable: [{ item: "outputs", reason: "output folder not found (run failed before writing output)" }],
    });
    render(<RunReview runId="review_b" />);
    expect(await screen.findByText("Run failed (exit code 1)")).toBeInTheDocument();
    expect(screen.getByLabelText("Error log tail")).toHaveTextContent("ValueError: zero-size array");
    expect(screen.getByText("Not available for this run")).toBeInTheDocument();
    expect(screen.getByText(/run failed before writing output/)).toBeInTheDocument();
    expect(screen.queryByTestId("slice-explorer")).not.toBeInTheDocument();
  });

  it("warns when no seed was recorded", async () => {
    mockSummary.mockResolvedValue({ ...COMPLETE, seed: null, seed_source: "unavailable" });
    render(<RunReview runId="cli" />);
    expect(await screen.findByText("not recorded")).toBeInTheDocument();
    expect(screen.getByLabelText("Seed")).toHaveTextContent("—");
  });

  it("running run shows the in-progress banner", async () => {
    mockSummary.mockResolvedValue({ ...COMPLETE, status: "RUNNING", exit_code: null });
    render(<RunReview runId="r" />);
    expect(await screen.findByText("Run in progress")).toBeInTheDocument();
  });

  it("404 shows a not-found state with an explanation", async () => {
    mockSummary.mockRejectedValue(new ApiError("GET /api/runs/x/summary: 404 — Run 'x' not found", 404, {}));
    render(<RunReview runId="x" />);
    expect(await screen.findByText("Run not found")).toBeInTheDocument();
    expect(screen.getByText(/Runs launched from the command line have no record/)).toBeInTheDocument();
  });

  it("other errors show the message and a retry", async () => {
    mockSummary.mockRejectedValueOnce(new Error("boom")).mockResolvedValueOnce(COMPLETE);
    render(<RunReview runId="review_a" />);
    expect(await screen.findByText("Could not load the run summary")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /retry/i }));
    expect(await screen.findByLabelText("Run status")).toHaveTextContent("COMPLETE");
  });

  it("can expand the full array list and launch config", async () => {
    mockSummary.mockResolvedValue(COMPLETE);
    render(<RunReview runId="review_a" />);
    await userEvent.click(await screen.findByRole("button", { name: /arrays available \(3\)/i }));
    expect(screen.getByText("closures/hc_labels.zarr")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /full launch config/i }));
    expect(screen.getByLabelText("Full launch config")).toHaveTextContent('"digi": 4');
  });

  it("drops a late response for the previous run and aborts its request", async () => {
    let resolveA: (v: RunSummary) => void = () => {};
    const signals: Record<string, AbortSignal> = {};
    mockSummary.mockImplementation((id: string, signal: AbortSignal) => {
      signals[id] = signal;
      return id === "run_a"
        ? new Promise<RunSummary>((r) => (resolveA = r))
        : Promise.resolve({ ...COMPLETE, run_id: "run_b", seed: 7 });
    });
    const { rerender } = render(<RunReview runId="run_a" />);
    rerender(<RunReview runId="run_b" />);
    expect(await screen.findByLabelText("Seed")).toHaveTextContent("7");
    expect(signals.run_a.aborted).toBe(true);
    await act(async () => resolveA({ ...COMPLETE, run_id: "run_a", seed: 1111 }));
    expect(screen.getByLabelText("Seed")).toHaveTextContent("7"); // run A's response is ignored
  });

  it("polls a running run without overlapping requests", async () => {
    vi.useFakeTimers();
    try {
      const running = { ...COMPLETE, status: "RUNNING" as const };
      let release: () => void = () => {};
      mockSummary.mockResolvedValueOnce(running); // initial load
      mockSummary.mockImplementation(
        () => new Promise<RunSummary>((r) => (release = () => r(running))) // slow polls
      );
      render(<RunReview runId="review_a" />);
      await act(async () => {});
      expect(mockSummary).toHaveBeenCalledTimes(1);

      await act(async () => vi.advanceTimersByTime(POLL_MS));
      expect(mockSummary).toHaveBeenCalledTimes(2); // first poll, still in flight
      await act(async () => vi.advanceTimersByTime(POLL_MS * 5));
      expect(mockSummary).toHaveBeenCalledTimes(2); // no new poll while it is pending

      await act(async () => release());
      await act(async () => vi.advanceTimersByTime(POLL_MS));
      expect(mockSummary).toHaveBeenCalledTimes(3); // next poll only after the previous finished
    } finally {
      vi.useRealTimers();
    }
  });
});
