/**
 * Tests for SliceHeatmap: unit-annotated axes, colour range override,
 * outline overlays, the inspected-voxel marker and click-to-voxel mapping.
 */
import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";
import { vi, describe, it, expect, afterEach } from "vitest";

vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return {
    default: () =>
      function MockPlot(props: any) {
        return (
          <div data-testid="plot" data-traces={JSON.stringify(props.data)} data-layout={JSON.stringify(props.layout)}>
            <button onClick={() => props.onClick?.({ points: [{ x: 1, y: 8 }] })}>click-cell</button>
            <button onClick={() => props.onInitialized?.({}, ((globalThis as any).__gd ?? document.createElement("div")))}>init</button>
            <button onClick={() => props.onUpdate?.({}, ((globalThis as any).__gd ?? document.createElement("div")))}>update</button>
          </div>
        );
      },
  };
});

import SliceHeatmap from "../components/SliceHeatmap";

// slice shape [rows=3 (crossline), cols=4 (time samples)]
const DATA = new Float32Array([1, -2, 3, 0, 0, 0, 0, 0, 4, 0, 0, -1]);

function traces() {
  return JSON.parse(screen.getByTestId("plot").getAttribute("data-traces")!);
}
function layout() {
  return JSON.parse(screen.getByTestId("plot").getAttribute("data-layout")!);
}

describe("SliceHeatmap", () => {
  it("puts time in ms on y (index × sample interval) with unit labels", () => {
    render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={5} dims={["inline", "crossline", "time"]}
        colormap="seismics" reversed={false} rangeMode="symmetric" sampleRateMs={4} />
    );
    const t = traces()[0];
    expect(t.type).toBe("heatmap");
    expect(t.y).toEqual([0, 4, 8, 12]);
    expect(t.x).toEqual([0, 1, 2]);
    // transposed: z[time][crossline]
    expect(t.z[0]).toEqual([1, 0, 4]);
    expect([t.zmin, t.zmax]).toEqual([-4, 4]);
    expect(layout().xaxis.title.text).toBe("Crossline (trace no.)");
    expect(layout().yaxis.title.text).toBe("Time (ms)");
    expect(layout().yaxis.autorange).toBe("reversed");
  });

  it("uses min–max range for property volumes and honours an explicit zRange", () => {
    const { rerender } = render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={0} dims={["inline", "crossline", "time"]}
        colormap="Viridis" reversed={false} rangeMode="minmax" />
    );
    expect([traces()[0].zmin, traces()[0].zmax]).toEqual([-2, 4]);
    rerender(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={0} dims={["inline", "crossline", "time"]}
        colormap="Viridis" reversed={false} rangeMode="minmax" zRange={[-10, 10]} />
    );
    expect([traces()[0].zmin, traces()[0].zmax]).toEqual([-10, 10]);
  });

  it("draws overlays as outline contours of non-zero voxels, clipped to the shared extent", () => {
    render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={0} dims={["inline", "crossline", "time"]}
        colormap="seismics" reversed={false} rangeMode="symmetric"
        overlays={[{ id: "c", label: "hc_labels", color: "#ff0", data: new Float32Array([0, 2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), shape: [3, 5] }]}
      />
    );
    const ov = traces()[1];
    expect(ov.type).toBe("contour");
    expect(ov.name).toBe("hc_labels");
    expect(ov.contours.coloring).toBe("lines");
    expect(ov.z.length).toBe(4); // overlay has 5 samples, main slice 4
    expect(ov.z[1]).toEqual([1, 0, 0]); // binary mask, transposed
    expect(layout().showlegend).toBe(true);
  });

  it("maps a click back to the voxel (inline slice: i = slice index)", () => {
    const onVoxelClick = vi.fn();
    render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={5} dims={["inline", "crossline", "time"]}
        colormap="seismics" reversed={false} rangeMode="symmetric" sampleRateMs={4} onVoxelClick={onVoxelClick} />
    );
    fireEvent.click(screen.getByText("click-cell")); // x=1 (crossline), y=8 ms -> sample 2
    expect(onVoxelClick).toHaveBeenCalledWith({ i: 5, j: 1, k: 2 });
  });

  it("marks the inspected voxel when it lies on the slice", () => {
    render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={5} dims={["inline", "crossline", "time"]}
        colormap="seismics" reversed={false} rangeMode="symmetric" sampleRateMs={4} marker={{ i: 5, j: 2, k: 3 }} />
    );
    const m = traces().find((t: any) => t.name === "inspected point");
    expect(m.x).toEqual([2]);
    expect(m.y).toEqual([12]);
  });

  it("reports the graph div for PNG export", () => {
    const onGraphReady = vi.fn();
    render(
      <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={0} dims={["inline", "crossline", "time"]}
        colormap="seismics" reversed={false} rangeMode="symmetric" onGraphReady={onGraphReady} />
    );
    fireEvent.click(screen.getByText("init"));
    expect(onGraphReady).toHaveBeenCalledWith(expect.any(HTMLElement));
  });

  // Regression: Plotly drops every graph-div listener when it re-plots from scratch
  // (Plots.purge), and react-plotly attaches `onClick` only once, so click-to-inspect
  // intermittently stopped working in real browsers (found by the live smoke test).
  describe("click listener survives a Plotly purge", () => {
    function fakeGraphDiv() {
      const listeners = new Map<string, Array<(ev: unknown) => void>>();
      return {
        on: (name: string, fn: (ev: unknown) => void) => listeners.set(name, [...(listeners.get(name) ?? []), fn]),
        removeListener: (name: string, fn: (ev: unknown) => void) => {
          const list = [...(listeners.get(name) ?? [])];
          const at = list.lastIndexOf(fn);
          if (at >= 0) list.splice(at, 1);
          listeners.set(name, list);
        },
        emit: (name: string, ev: unknown) => [...(listeners.get(name) ?? [])].forEach((fn) => fn(ev)),
        purge: () => listeners.clear(), // what Plotly.newPlot / Plots.purge does to gd._ev
        count: (name: string) => (listeners.get(name) ?? []).length,
      };
    }
    afterEach(() => {
      delete (globalThis as Record<string, unknown>).__gd;
    });

    function renderWithGraph(onVoxelClick: () => void) {
      const gd = fakeGraphDiv();
      (globalThis as Record<string, unknown>).__gd = gd;
      render(
        <SliceHeatmap data={DATA} shape={[3, 4]} sliceType="inline" sliceIndex={5} dims={["inline", "crossline", "time"]}
          colormap="seismics" reversed={false} rangeMode="symmetric" sampleRateMs={4} onVoxelClick={onVoxelClick} />
      );
      return gd;
    }

    it("binds exactly one plotly_click listener, however often the graph initialises/updates", () => {
      const gd = renderWithGraph(vi.fn());
      fireEvent.click(screen.getByText("init"));
      fireEvent.click(screen.getByText("update"));
      fireEvent.click(screen.getByText("update"));
      expect(gd.count("plotly_click")).toBe(1);
    });

    it("re-binds after Plotly purged the listeners, and the listener reports the voxel", () => {
      const onVoxelClick = vi.fn();
      const gd = renderWithGraph(onVoxelClick);
      fireEvent.click(screen.getByText("init"));
      gd.purge();
      expect(gd.count("plotly_click")).toBe(0);
      fireEvent.click(screen.getByText("update"));
      expect(gd.count("plotly_click")).toBe(1);
      gd.emit("plotly_click", { points: [{ x: 1, y: 8 }] });
      expect(onVoxelClick).toHaveBeenCalledTimes(1);
      expect(onVoxelClick).toHaveBeenCalledWith({ i: 5, j: 1, k: 2 });
    });
  });
});
