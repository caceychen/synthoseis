/**
 * Tests for SliceExplorer: overlay toggles, colour-range modes, PNG export,
 * parameters JSON link and click-to-inspect wiring.  SliceViewer is stubbed
 * (no Plotly / zarrita); the inspect API and PNG download are mocked.
 */
import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";
import type { VolumeInfo } from "../types/manifest";

const lastViewerProps: { current: any } = { current: null };
vi.mock("../components/SliceViewer", () => ({
  default: (props: any) => {
    lastViewerProps.current = props;
    return (
      <div data-testid="slice-viewer" data-range={props.rangeMode} data-overlays={props.overlays.map((o: any) => o.label).join(",")}>
        <button onClick={() => props.onGraphReady?.(document.createElement("div"))}>graph-ready</button>
        <button onClick={() => props.onVoxelClick?.({ i: 1, j: 2, k: 3 })}>click-voxel</button>
      </div>
    );
  },
}));

const mockDownload = vi.fn();
vi.mock("../components/plotly", () => ({
  downloadPlotPng: (...a: unknown[]) => mockDownload(...a),
}));

const mockInspect = vi.fn();
vi.mock("../api/client", () => ({
  inspectPoint: (...a: unknown[]) => mockInspect(...a),
  exportParametersUrl: (id: string) => `/api/runs/${id}/export/parameters`,
}));

import SliceExplorer, { isOverlayCandidate, overlayCompatible } from "../components/SliceExplorer";

const mk = (o: Partial<VolumeInfo>): VolumeInfo => ({
  name: "x",
  store_path: "x.zarr",
  variable: "data",
  group: "QC",
  shape: [10, 10, 50],
  dtype: "float32",
  dims: ["inline", "crossline", "time"],
  chunks: [],
  compressor: "",
  attrs: {},
  ...o,
});

const SEIS = mk({ name: "seismicCubes_cumsum__7_degrees", store_path: "seismic/near.zarr", group: "Seismic", variable: "amplitude", shape: [10, 10, 49], attrs: { sample_rate_ms: 4 } });
const LITH = mk({ name: "faulted_lithology", store_path: "geology/lith.zarr", group: "Geology", variable: "lithology" });
const HC = mk({ name: "hc_labels", store_path: "closures/hc_labels.zarr", group: "Closures", variable: "label" });
const FAULT = mk({ name: "fault_segments", store_path: "fault_segments.zarr" });
const THROW = mk({ name: "fault_segments_throw", store_path: "fault_segments_throw.zarr" });
const DEPTH = mk({ name: "depth_maps", store_path: "horizons/depth_maps.zarr", group: "Horizons", dims: ["inline", "crossline", "horizon"], shape: [10, 10, 8] });

const VOLS = [SEIS, LITH, HC, FAULT, THROW, DEPTH];

describe("overlay helpers", () => {
  it("offers closures, fault segments and labels but not continuous attributes", () => {
    expect(isOverlayCandidate(HC)).toBe(true);
    expect(isOverlayCandidate(FAULT)).toBe(true);
    expect(isOverlayCandidate(mk({ name: "trap_label" }))).toBe(true);
    expect(isOverlayCandidate(THROW)).toBe(false);
    expect(isOverlayCandidate(LITH)).toBe(false);
  });

  it("requires the same inline/crossline footprint and dims", () => {
    expect(overlayCompatible(SEIS, HC)).toBe(true); // time length may differ by a sample
    expect(overlayCompatible(SEIS, mk({ shape: [11, 10, 50] }))).toBe(false);
    expect(overlayCompatible(SEIS, DEPTH)).toBe(false);
  });
});

describe("SliceExplorer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    mockInspect.mockResolvedValue({
      run_id: "r1",
      index: { i: 1, j: 2, k: 3 },
      axes: [],
      values: { vp: { value: 2500.5, unit: "m/s", description: "P-wave velocity", array: "seismic/qc_volume_vp.zarr" } },
      unavailable: [{ property: "porosity", reason: "not written by this run" }],
    });
  });

  it("lists overlay toggles and passes the enabled ones to the viewer", async () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    expect(screen.getByRole("checkbox", { name: "hc_labels" })).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "fault_segments" })).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "fault_segments_throw" })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("checkbox", { name: "hc_labels" }));
    expect(screen.getByTestId("slice-viewer")).toHaveAttribute("data-overlays", "hc_labels");
    expect(lastViewerProps.current.overlays[0].storeUrl).toMatch(/\/api\/zarr\/out\/run\/closures\/hc_labels\.zarr$/);
  });

  it("defaults the colour range by group and allows an override", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    expect(screen.getByTestId("slice-viewer")).toHaveAttribute("data-range", "symmetric");
    fireEvent.change(screen.getByLabelText("Colour range"), { target: { value: "minmax" } });
    expect(screen.getByTestId("slice-viewer")).toHaveAttribute("data-range", "minmax");
  });

  it("keeps the seismics colormap as default", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    expect(lastViewerProps.current.colormap).toBe("seismics");
  });

  it("exports PNG once the graph is ready, with a descriptive filename", async () => {
    mockDownload.mockResolvedValue(undefined);
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    const btn = screen.getByRole("button", { name: /export png/i });
    expect(btn).toBeDisabled();
    fireEvent.click(screen.getByText("graph-ready"));
    await userEvent.click(btn);
    expect(mockDownload).toHaveBeenCalledWith(expect.any(HTMLElement), "r1_seismicCubes_cumsum__7_degrees_inline_0");
  });

  it("shows a clear error when PNG export fails", async () => {
    mockDownload.mockRejectedValue(new Error("Plotly is not loaded"));
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    fireEvent.click(screen.getByText("graph-ready"));
    await userEvent.click(screen.getByRole("button", { name: /export png/i }));
    expect(await screen.findByText("PNG export failed")).toBeInTheDocument();
    expect(screen.getByText("Plotly is not loaded")).toBeInTheDocument();
  });

  it("links the parameters JSON download", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    expect(screen.getByRole("button", { name: /parameters json/i }).closest("a")).toHaveAttribute(
      "href",
      "/api/runs/r1/export/parameters"
    );
  });

  it("clicking the slice opens the inspector with the API values", async () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" />);
    fireEvent.click(screen.getByText("click-voxel"));
    await waitFor(() => expect(mockInspect).toHaveBeenCalledWith("r1", 1, 2, 3));
    expect(await screen.findByText("vp")).toBeInTheDocument();
    expect(screen.getByText("2500.5")).toBeInTheDocument();
    expect(screen.getByText(/t = 12 ms/)).toBeInTheDocument();
    expect(lastViewerProps.current.marker).toEqual({ i: 1, j: 2, k: 3 });
  });

  it("without a run id, inspection is disabled and says why", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId={null} />);
    expect(lastViewerProps.current.onVoxelClick).toBeUndefined();
    expect(screen.getByText(/needs a dashboard run record/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /parameters json/i })).not.toBeInTheDocument();
  });

  it("can start on a chosen volume in the middle of the cube", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={VOLS} runId="r1" initialStorePath={HC.store_path} startAtCentre />);
    expect(lastViewerProps.current.volume.name).toBe("hc_labels");
    expect(lastViewerProps.current.sliceIndex).toBe(5);
    expect(screen.getByText(/index: 5/i)).toBeInTheDocument();
  });
});
