/**
 * Render cost of the slice viewer: dragging the crossline slider must not
 * re-render the viewer on every tick, and SliceHeatmap must not rebuild its
 * traces (or hand Plotly new data) when nothing it draws has changed.
 */
import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach } from "vitest";
import type { VolumeInfo } from "../types/manifest";

const viewerRenders: { props: any[] } = { props: [] };
vi.mock("../components/SliceViewer", () => ({
  default: (props: any) => {
    viewerRenders.props.push(props);
    return <div data-testid="slice-viewer" />;
  },
}));

const plotRenders: { props: any[] } = { props: [] };
vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return {
    default: () =>
      function MockPlot(props: any) {
        plotRenders.props.push(props);
        return (
          <div data-testid="plot">
            <button onClick={() => props.onClick?.({ points: [{ x: 1, y: 8 }] })}>click-cell</button>
          </div>
        );
      },
  };
});

import SliceExplorer from "../components/SliceExplorer";
import SliceHeatmap from "../components/SliceHeatmap";

const VOL: VolumeInfo = {
  name: "seismicCubes_cumsum__7_degrees",
  store_path: "seismic/near.zarr",
  variable: "amplitude",
  group: "Seismic",
  shape: [10, 40, 49],
  dtype: "float32",
  dims: ["inline", "crossline", "time"],
  chunks: [],
  compressor: "",
  attrs: { sample_rate_ms: 4 },
};

const last = (a: any[]) => a[a.length - 1];

beforeEach(() => {
  viewerRenders.props = [];
  plotRenders.props = [];
  localStorage.clear();
});

describe("SliceExplorer slider", () => {
  function openCrossline() {
    render(<SliceExplorer folderPath="/out/run" volumes={[VOL]} runId="r1" />);
    fireEvent.click(screen.getByRole("tab", { name: "Crossline" }));
    return screen.getByRole("slider");
  }

  it("dragging the crossline thumb does not re-render the viewer until release", () => {
    const slider = openCrossline();
    const before = viewerRenders.props.length;
    for (const v of [3, 9, 17, 25, 30]) fireEvent.change(slider, { target: { value: String(v) } });
    expect(viewerRenders.props.length).toBe(before);
    expect(screen.getByText(/Index: 30/)).toBeInTheDocument(); // the label follows the thumb
    fireEvent.mouseUp(slider);
    expect(viewerRenders.props.length).toBe(before + 1);
    expect(last(viewerRenders.props).sliceIndex).toBe(30);
  });

  it.each([
    ["keyUp", (el: HTMLElement) => fireEvent.keyUp(el, { key: "ArrowRight" })],
    ["touchEnd", (el: HTMLElement) => fireEvent.touchEnd(el)],
  ])("commits the crossline index on %s", (_name, release) => {
    const slider = openCrossline();
    fireEvent.change(slider, { target: { value: "12" } });
    release(slider);
    expect(last(viewerRenders.props).sliceIndex).toBe(12);
  });

  it("inline still commits on every change and shows ms on timeslices", () => {
    render(<SliceExplorer folderPath="/out/run" volumes={[VOL]} runId="r1" />);
    fireEvent.change(screen.getByRole("slider"), { target: { value: "4" } });
    expect(last(viewerRenders.props).sliceIndex).toBe(4);
    fireEvent.click(screen.getByRole("tab", { name: "Timeslice" }));
    fireEvent.change(screen.getByRole("slider"), { target: { value: "10" } });
    expect(screen.getByText(/Index: 10 \(40 ms\)/)).toBeInTheDocument();
  });
});

describe("SliceHeatmap memoisation", () => {
  const DATA = new Float32Array([1, -2, 3, 0, 0, 0, 0, 0, 4, 0, 0, -1]);
  const DIMS = ["inline", "crossline", "time"];
  const base = {
    data: DATA, shape: [3, 4] as [number, number], sliceType: "inline" as const, sliceIndex: 5, dims: DIMS,
    colormap: "seismics", reversed: false, rangeMode: "symmetric" as const, sampleRateMs: 4,
  };

  it("a parent re-render with equal props does not re-render the plot", () => {
    const { rerender } = render(<SliceHeatmap {...base} />);
    const n = plotRenders.props.length;
    rerender(<SliceHeatmap {...base} />);
    expect(plotRenders.props.length).toBe(n);
  });

  it("moving the marker keeps the heatmap trace (no re-transpose) and the layout", () => {
    const { rerender } = render(<SliceHeatmap {...base} marker={{ i: 5, j: 0, k: 0 }} />);
    const first = last(plotRenders.props);
    rerender(<SliceHeatmap {...base} marker={{ i: 5, j: 2, k: 3 }} />);
    const second = last(plotRenders.props);
    expect(second.data).not.toBe(first.data);
    expect(second.data[0]).toBe(first.data[0]);
    expect(second.layout).toBe(first.layout);
    expect(second.config).toBe(first.config);
  });

  it("new slice data rebuilds the heatmap; the stable click handler sees the latest props", () => {
    const onVoxelClick = vi.fn();
    const { rerender } = render(<SliceHeatmap {...base} onVoxelClick={onVoxelClick} />);
    const first = last(plotRenders.props);
    rerender(<SliceHeatmap {...base} sliceIndex={7} data={new Float32Array(DATA)} onVoxelClick={onVoxelClick} />);
    const second = last(plotRenders.props);
    expect(second.data[0]).not.toBe(first.data[0]);
    expect(second.onClick).toBe(first.onClick);
    fireEvent.click(screen.getByText("click-cell"));
    expect(onVoxelClick).toHaveBeenCalledWith({ i: 7, j: 1, k: 2 });
  });
});
