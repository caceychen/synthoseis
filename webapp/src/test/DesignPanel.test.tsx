/**
 * Design & Generate: previews get exactly the inputs of their result, preview-only
 * controls never reach the run, and Generate submits the previewed config and seed.
 */
import React from "react";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach } from "vitest";

vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return { default: () => function MockPlot() { return <div data-testid="plot" />; } };
});

const api = {
  models: vi.fn(), validate: vi.fn(), trends: vi.fn(), avo: vi.fn(), bandpass: vi.fn(),
  wedge: vi.fn(), gather: vi.fn(), submit: vi.fn(),
};
vi.mock("../api/client", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api/client")>()).ApiError,
  fetchModels: () => api.models(),
  validateConfig: (c: unknown) => api.validate(c),
  previewRpmTrends: (r: unknown) => api.trends(r),
  previewAvo: (r: unknown) => api.avo(r),
  previewBandpass: (r: unknown) => api.bandpass(r),
  previewWedge: (r: unknown) => api.wedge(r),
  previewGather: (r: unknown) => api.gather(r),
  submitRun: (c: unknown) => api.submit(c),
}));
vi.mock("../components/GeometryPreview", () => ({
  default: (p: Record<string, unknown>) => <div data-testid="geometry-preview" data-props={JSON.stringify(p)} />,
}));

import DesignPanel from "../components/DesignPanel";

const OK = { valid: true, errors: {}, warnings: {} };
const geometryProps = () => JSON.parse(screen.getByTestId("geometry-preview").dataset.props!);

describe("DesignPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    api.models.mockResolvedValue(["example", "physical"]);
    api.validate.mockResolvedValue(OK);
    for (const f of [api.trends, api.avo, api.bandpass, api.wedge, api.gather]) f.mockReturnValue(new Promise(() => {}));
    api.submit.mockResolvedValue({ run_id: "r1", status: "RUNNING" });
  });

  it("Generate submits the previewed config and the seed the geometry preview used", async () => {
    const nav = vi.fn();
    render(<DesignPanel onNavigate={nav} />);
    const seed = Number((screen.getByLabelText("Seed") as HTMLInputElement).value);
    expect(geometryProps()).toMatchObject({ seed, autoRun: true, geometry: { thickness_min: 2, thickness_max: 12 } });
    const generate = screen.getByRole("button", { name: /generate/i });
    await waitFor(() => expect(generate).not.toBeDisabled());
    await act(async () => fireEvent.click(generate));
    expect(api.submit).toHaveBeenCalledWith(
      expect.objectContaining({ seed, project_folder: "~/synthoseis_output", work_folder: "~/synthoseis_output" })
    );
    expect(nav).toHaveBeenCalledWith("#/runs/r1/logs");
    expect(localStorage.getItem("synthoseis_project_folder")).toBe("~/synthoseis_output");
  });

  it("previews follow their own inputs; preview-only controls are not sent to the run", async () => {
    render(<DesignPanel onNavigate={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Low-cut min"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("Wedge fluid"), { target: { value: "oil" } });
    fireEvent.click(screen.getByLabelText("Generate pre-stack angle gathers"));
    fireEvent.change(screen.getByLabelText("Angle interval"), { target: { value: "5" } });

    await waitFor(() => expect(api.bandpass).toHaveBeenLastCalledWith({ bandwidth_low: [4, 6], bandwidth_high: [20, 35], bandwidth_ord: 4, digi: 4 }));
    await waitFor(() => expect(api.wedge).toHaveBeenLastCalledWith(expect.objectContaining({ fluid: "oil", bandwidth_low: [4, 6], incident_angles: [7, 15, 24] })));
    await waitFor(() => expect(api.gather).toHaveBeenLastCalledWith(expect.objectContaining({ angle_min: 5, angle_max: 45, angle_step: 5, bandwidth_low: [4, 6] })));
    expect(screen.getByText(/9 angles/)).toBeInTheDocument();

    const generate = screen.getByRole("button", { name: /generate/i });
    await waitFor(() => expect(generate).not.toBeDisabled());
    await act(async () => fireEvent.click(generate));
    const sent = api.submit.mock.calls[0][0];
    expect(sent.bandwidth_low).toEqual([4, 6]);
    expect(sent.angle_gathers).toEqual({ enabled: true, angle_min: 5, angle_max: 45, angle_step: 5 });
    expect(sent).not.toHaveProperty("fluid");
    expect(sent).not.toHaveProperty("depth_m");
  });

  it("input errors block Generate, show under the field and pause the affected preview", async () => {
    api.validate.mockResolvedValue({
      valid: false,
      errors: { "angle_gathers.angle_max": "angle_gathers.angle_max must be >= angle_gathers.angle_min" },
      warnings: {},
    });
    render(<DesignPanel onNavigate={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/1 input problem/)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
    expect(screen.getAllByText(/angle_max must be >= /).length).toBeGreaterThanOrEqual(2); // field + summary
    await waitFor(() => expect(screen.getAllByText(/Fix the highlighted inputs/).length).toBeGreaterThanOrEqual(1));
    const calls = api.gather.mock.calls.length;
    fireEvent.change(screen.getByLabelText("Last angle"), { target: { value: "50" } });
    await act(async () => new Promise((r) => setTimeout(r, 700)));
    expect(api.gather).toHaveBeenCalledTimes(calls); // no request while its inputs are invalid
  });
});
