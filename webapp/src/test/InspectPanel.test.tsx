/** Tests for InspectPanel (click-to-inspect, BL-5): values, unavailable list, errors. */
import React from "react";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";

const mockInspect = vi.fn();
vi.mock("../api/client", () => ({
  inspectPoint: (...a: unknown[]) => mockInspect(...a),
}));

import InspectPanel, { formatValue } from "../components/InspectPanel";

const RESPONSE = {
  run_id: "r1",
  index: { i: 4, j: 5, k: 6 },
  axes: [],
  values: {
    lithology: { value: 0.75, unit: null, description: "-1 = water column; 0..1 = sand fraction", array: "geology/faulted_lithology.zarr" },
    rho: { value: 2.2345678, unit: "g/cc", description: "density", array: "seismic/qc_volume_rho.zarr" },
    hc_closure: { value: 0, unit: null, description: "hydrocarbon closure label", array: "closures/hc_labels.zarr" },
  },
  unavailable: [
    { property: "porosity", reason: "not written by this run (no matching array in the output folder)" },
    { property: "amplitude_7deg", reason: "index outside this array's shape [50, 50, 509]" },
  ],
};

describe("InspectPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockInspect.mockResolvedValue(RESPONSE);
  });

  it("fetches and lists the values with units", async () => {
    render(<InspectPanel runId="r1" voxel={{ i: 4, j: 5, k: 6 }} sampleRateMs={4} onClose={() => {}} />);
    expect(mockInspect).toHaveBeenCalledWith("r1", 4, 5, 6);
    expect(await screen.findByText("lithology")).toBeInTheDocument();
    expect(screen.getByText("0.7500")).toBeInTheDocument();
    expect(screen.getByText("2.235")).toBeInTheDocument();
    expect(screen.getByText("g/cc")).toBeInTheDocument();
    expect(screen.getByText(/inline 4, crossline 5, sample 6 \(t = 24 ms\)/i)).toBeInTheDocument();
  });

  it("lists unavailable properties with the API's reason (nothing invented)", async () => {
    render(<InspectPanel runId="r1" voxel={{ i: 4, j: 5, k: 6 }} onClose={() => {}} />);
    expect(await screen.findByText("Not available (2)")).toBeInTheDocument();
    expect(screen.getByText("porosity")).toBeInTheDocument();
    expect(screen.getByText(/no matching array in the output folder/)).toBeInTheDocument();
    // porosity is not shown as a value row
    expect(screen.queryAllByRole("row").some((r) => r.textContent?.startsWith("porosity"))).toBe(false);
  });

  it("shows the API error instead of values", async () => {
    mockInspect.mockRejectedValue(new Error("GET /api/runs/r1/inspect: 422 — k: k=900 is outside the cube (0..509)"));
    render(<InspectPanel runId="r1" voxel={{ i: 0, j: 0, k: 900 }} onClose={() => {}} />);
    expect(await screen.findByText("Inspect failed")).toBeInTheDocument();
    expect(screen.getByText(/outside the cube/)).toBeInTheDocument();
  });

  it("manual i/j/k entry requests another voxel; close button closes", async () => {
    const onVoxelChange = vi.fn();
    const onClose = vi.fn();
    render(<InspectPanel runId="r1" voxel={{ i: 4, j: 5, k: 6 }} onVoxelChange={onVoxelChange} onClose={onClose} />);
    await waitFor(() => expect(mockInspect).toHaveBeenCalled());
    fireEvent.change(screen.getByLabelText("k index"), { target: { value: "10" } });
    await userEvent.click(screen.getByRole("button", { name: /^inspect$/i }));
    expect(onVoxelChange).toHaveBeenCalledWith({ i: 4, j: 5, k: 10 });
    await userEvent.click(screen.getByRole("button", { name: /close inspector/i }));
    expect(onClose).toHaveBeenCalled();
  });

  it("formatValue keeps integers and formats small/large numbers", () => {
    expect(formatValue(3)).toBe("3");
    expect(formatValue(null)).toBe("—");
    expect(formatValue(0.0001234)).toBe("1.234e-4");
    expect(formatValue(3456.78)).toBe("3456.8");
  });
});
