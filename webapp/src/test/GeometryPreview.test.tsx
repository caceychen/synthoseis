/**
 * Geometry preview job lifecycle: start (with the Configure draft geometry),
 * poll every second showing status + elapsed time, render the section when
 * complete, explicit failed / timeout / cancelled / 429 / lost-job messages,
 * and Cancel.
 */
import React from "react";
import { render, screen, act, fireEvent, waitFor } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach, afterEach } from "vitest";
import type { GeometryJob } from "../types/review";

vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return {
    default: () =>
      function MockPlot(props: any) {
        return <div data-testid="plot" data-traces={JSON.stringify(props.data)} data-title={props.layout?.title?.text} />;
      },
  };
});

const api = { start: vi.fn(), get: vi.fn(), cancel: vi.fn() };
vi.mock("../api/client", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api/client")>()).ApiError,
  startGeometryPreview: (...a: unknown[]) => api.start(...a),
  getGeometryPreview: (...a: unknown[]) => api.get(...a),
  cancelGeometryPreview: (...a: unknown[]) => api.cancel(...a),
}));

import GeometryPreview, { AUTO_RUN_DELAY_MS, POLL_MS } from "../components/GeometryPreview";
import { ApiError } from "../api/client";

const job = (over: Partial<GeometryJob>): GeometryJob => ({
  job_id: "j1",
  kind: "geometry_preview",
  status: "queued",
  message: null,
  timeout_s: 180,
  created_at: 0,
  started_at: null,
  ended_at: null,
  elapsed_s: null,
  exit_code: null,
  log_tail: null,
  meta: { seed: 7 },
  ...over,
});

const RESULT = {
  seed: 7,
  include_faults: true,
  digi_ms: 4,
  grid: { n_inline: 30, n_crossline: 30, n_time: 500 },
  section: {
    fixed_axis: "crossline",
    fixed_index: 15,
    x_axis: "inline",
    x: [0, 1, 2],
    horizons_ms: [[0, 0, 0], [40, 42, 44], [80, 81, 82], [120, 120, 121]],
    layer_facies: [-1, 1, 0],
    faults: { inline: [1, 1], time_ms: [50, 60] },
  },
  summary: { n_horizons: 4, n_faults: 2, fault_mode: "random" },
  warnings: ["2 faults were drawn but only 1 crosses the middle crossline."],
};

async function tick(ms = POLL_MS) {
  await act(async () => {
    vi.advanceTimersByTime(ms);
  });
}

async function start() {
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: /run geometry preview/i }));
  });
}

describe("GeometryPreview", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    vi.useFakeTimers({ shouldAdvanceTime: true });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("starts a job with the Configure draft geometry and preview options", async () => {
    localStorage.setItem(
      "synthoseis_config_draft",
      JSON.stringify({ digi: 4, max_number_faults: 8, min_number_faults: 2, cube_shape: [300, 300, 1250], project: "example" })
    );
    api.start.mockResolvedValue(job({}));
    render(<GeometryPreview />);
    fireEvent.change(screen.getByLabelText("Preview seed"), { target: { value: "7" } });
    await start();
    expect(api.start).toHaveBeenCalledWith({
      geometry: { digi: 4, max_number_faults: 8, min_number_faults: 2 },
      seed: 7,
      include_faults: true,
      grid_size: 50,
      n_samples: 500,
      timeout_s: 180,
    });
    expect(screen.getByText(/Geometry parameters from the Configure tab/)).toBeInTheDocument();
    expect(screen.getByLabelText("Job status")).toHaveTextContent("queued");
    expect(screen.getByText(/waiting for a free worker/)).toBeInTheDocument();
  });

  it("polls: running with elapsed time, then complete renders the section", async () => {
    api.start.mockResolvedValue(job({}));
    api.get
      .mockResolvedValueOnce(job({ status: "running", elapsed_s: 3.2 }))
      .mockResolvedValueOnce(job({ status: "complete", elapsed_s: 6.5, result: RESULT }));
    render(<GeometryPreview />);
    await start();
    expect(screen.getByText(/No Configure draft found/)).toBeInTheDocument();
    await tick();
    expect(api.get).toHaveBeenCalledWith("j1");
    expect(screen.getByLabelText("Job status")).toHaveTextContent("running");
    expect(screen.getByText(/3\.2 s elapsed of 180 s timeout/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^cancel$/i })).not.toBeDisabled();
    expect(screen.getByRole("button", { name: /run geometry preview/i })).toBeDisabled();
    await tick();
    expect(screen.getByLabelText("Job status")).toHaveTextContent("complete");
    const plot = screen.getByTestId("plot");
    expect(plot.getAttribute("data-title")).toMatch(/crossline 15 \(seed 7\)/);
    const traces = JSON.parse(plot.getAttribute("data-traces")!);
    expect(traces.filter((t: any) => t.fill === "tonexty").map((t: any) => t.fillcolor)).toEqual(["#2b5d8c", "#f2d16b", "#8d7b68"]);
    expect(traces.find((t: any) => t.name === "Fault").x).toEqual([1, 1]);
    expect(screen.getByText(/only 1 crosses the middle crossline/)).toBeInTheDocument();
    // polling stops once terminal
    await tick(3 * POLL_MS);
    expect(api.get).toHaveBeenCalledTimes(2);
  });

  it("failed: explicit message and worker log tail", async () => {
    api.start.mockResolvedValue(job({}));
    api.get.mockResolvedValue(
      job({ status: "failed", exit_code: 1, message: "Worker exited with code 1: IndexError: index 12 is out of bounds", log_tail: "Traceback ...\nIndexError: index 12" })
    );
    render(<GeometryPreview />);
    await start();
    await tick();
    expect(screen.getByText("Geometry preview failed")).toBeInTheDocument();
    expect(screen.getByText(/IndexError: index 12 is out of bounds/)).toBeInTheDocument();
    expect(screen.getByLabelText("Worker log tail")).toHaveTextContent("Traceback");
  });

  it("timeout: explicit message", async () => {
    api.start.mockResolvedValue(job({ timeout_s: 5 }));
    api.get.mockResolvedValue(job({ status: "timeout", timeout_s: 5, elapsed_s: 5, message: "Job exceeded its 5s timeout and was killed." }));
    render(<GeometryPreview />);
    await start();
    await tick();
    expect(screen.getByText("Timed out after 5 s")).toBeInTheDocument();
    expect(screen.getByText(/exceeded its 5s timeout and was killed/)).toBeInTheDocument();
  });

  it("Cancel calls DELETE and shows the cancelled state", async () => {
    api.start.mockResolvedValue(job({ status: "running", elapsed_s: 1 }));
    api.cancel.mockResolvedValue(job({ status: "cancelled", message: "Cancelled by user" }));
    render(<GeometryPreview />);
    await start();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /^cancel$/i }));
    });
    expect(api.cancel).toHaveBeenCalledWith("j1");
    expect(screen.getByLabelText("Job status")).toHaveTextContent("cancelled");
    expect(screen.getByText("Cancelled by user")).toBeInTheDocument();
  });

  it("a full queue (429) is explained", async () => {
    api.start.mockRejectedValue(new ApiError("POST /api/preview/geometry: 429 — queue full", 429, {}));
    render(<GeometryPreview />);
    await start();
    expect(screen.getByText("Could not start the preview")).toBeInTheDocument();
    expect(screen.getByText(/preview queue is full/i)).toBeInTheDocument();
  });

  it("a job that vanished (404 while polling) stops polling and says why", async () => {
    api.start.mockResolvedValue(job({}));
    api.get.mockRejectedValue(new ApiError("GET /api/preview/geometry/j1: 404", 404, {}));
    render(<GeometryPreview />);
    await start();
    await tick();
    await waitFor(() => expect(screen.getByText(/no longer exists on the server/)).toBeInTheDocument());
    await tick(3 * POLL_MS);
    expect(api.get).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: /run geometry preview/i })).not.toBeDisabled();
  });

  it("never overlaps polls while a status request is slow", async () => {
    api.start.mockResolvedValue(job({ status: "running", elapsed_s: 1 }));
    let release: () => void = () => {};
    api.get.mockImplementation(() => new Promise((r) => (release = () => r(job({ status: "running", elapsed_s: 2 })))));
    render(<GeometryPreview />);
    await start();
    await tick();
    expect(api.get).toHaveBeenCalledTimes(1);
    await tick(5 * POLL_MS);
    expect(api.get).toHaveBeenCalledTimes(1); // still waiting for the first one
    await act(async () => release());
    await tick();
    expect(api.get).toHaveBeenCalledTimes(2);
  });

  it("a late 'running' poll cannot overwrite the cancelled state", async () => {
    api.start.mockResolvedValue(job({ status: "running", elapsed_s: 1 }));
    let release: () => void = () => {};
    api.get.mockImplementation(() => new Promise((r) => (release = () => r(job({ status: "running", elapsed_s: 3 })))));
    api.cancel.mockResolvedValue(job({ status: "cancelled", message: "Cancelled by user" }));
    render(<GeometryPreview />);
    await start();
    await tick(); // poll in flight
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /^cancel$/i }));
    });
    expect(screen.getByLabelText("Job status")).toHaveTextContent("cancelled");
    await act(async () => release()); // the old poll answers "running" afterwards
    await tick(3 * POLL_MS);
    expect(screen.getByLabelText("Job status")).toHaveTextContent("cancelled");
    expect(api.get).toHaveBeenCalledTimes(1); // and polling did not restart
  });

  it("leaving the page cancels an active job", async () => {
    api.start.mockResolvedValue(job({ status: "running", elapsed_s: 1 }));
    api.get.mockResolvedValue(job({ status: "running", elapsed_s: 2 }));
    api.cancel.mockResolvedValue(job({ status: "cancelled" }));
    const { unmount } = render(<GeometryPreview />);
    await start();
    unmount();
    expect(api.cancel).toHaveBeenCalledWith("j1");
  });

  it("leaving the page does not cancel a finished job", async () => {
    api.start.mockResolvedValue(job({ status: "running", elapsed_s: 1 }));
    api.get.mockResolvedValue(job({ status: "complete", elapsed_s: 2, result: RESULT } as Partial<GeometryJob>));
    const { unmount } = render(<GeometryPreview />);
    await start();
    await tick();
    await waitFor(() => expect(screen.getByLabelText("Job status")).toHaveTextContent("complete"));
    unmount();
    expect(api.cancel).not.toHaveBeenCalled();
  });

  it("auto mode restarts the preview with the given geometry and seed when they change", async () => {
    api.start.mockResolvedValueOnce(job({ status: "running", elapsed_s: 1 })).mockResolvedValueOnce(job({ job_id: "j2" }));
    api.get.mockResolvedValue(job({ status: "running", elapsed_s: 2 }));
    api.cancel.mockResolvedValue(job({ status: "cancelled" }));
    const { rerender } = render(<GeometryPreview geometry={{ thickness_min: 2 }} seed={11} autoRun />);
    expect(screen.queryByLabelText("Preview seed")).toBeNull(); // the run's seed is used
    expect(api.start).not.toHaveBeenCalled();
    await tick(AUTO_RUN_DELAY_MS);
    expect(api.start).toHaveBeenLastCalledWith(expect.objectContaining({ geometry: { thickness_min: 2 }, seed: 11 }));

    rerender(<GeometryPreview geometry={{ thickness_min: 3 }} seed={11} autoRun />);
    await tick(AUTO_RUN_DELAY_MS);
    expect(api.cancel).toHaveBeenCalledWith("j1");
    expect(api.start).toHaveBeenCalledTimes(2);
    expect(api.start).toHaveBeenLastCalledWith(expect.objectContaining({ geometry: { thickness_min: 3 }, seed: 11 }));
  });
});
