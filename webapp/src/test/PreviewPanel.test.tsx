/**
 * Preview tab: BL-4 mutually exclusive model toggle + active indicator,
 * input parsing/defaults, and the physics charts (RPM trends, AVO crossplot
 * with reference classes, wavelet) and wedge gather against a mocked API.
 */
import React from "react";
import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";

vi.mock("react-plotly.js/factory", () => {
  (globalThis as Record<string, unknown>).Plotly = {};
  return {
    default: () =>
      function MockPlot(props: any) {
        return <div data-testid="plot" data-traces={JSON.stringify(props.data)} data-layout={JSON.stringify(props.layout)} />;
      },
  };
});

vi.mock("../components/GeometryPreview", () => ({
  default: () => <div data-testid="geometry-preview">geometry job panel</div>,
}));

const api = {
  fetchModels: vi.fn(),
  previewRpmTrends: vi.fn(),
  previewAvo: vi.fn(),
  previewWavelet: vi.fn(),
  previewWedge: vi.fn(),
};
vi.mock("../api/client", () => ({
  fetchModels: (...a: unknown[]) => api.fetchModels(...a),
  previewRpmTrends: (...a: unknown[]) => api.previewRpmTrends(...a),
  previewAvo: (...a: unknown[]) => api.previewAvo(...a),
  previewWavelet: (...a: unknown[]) => api.previewWavelet(...a),
  previewWedge: (...a: unknown[]) => api.previewWedge(...a),
}));

import PreviewPanel, { parseAngles } from "../components/PreviewPanel";
import { tuningCurve } from "../components/WedgePreview";

const curves = { vp: [2000, 3000], vs: [1000, 1500], rho: [2.0, 2.3] };
const TRENDS = { rpm: "example", depth_m: [0, 5000], curves: { shale: curves, brine_sand: curves, oil_sand: curves, gas_sand: curves }, units: {} };
const pt = (label: string, kind: string, extra: object) => ({
  label, kind, intercept: -0.1, gradient: 0.05, upper: { vp: 1, vs: 1, rho: 1 }, lower: { vp: 1, vs: 1, rho: 1 },
  rpp: [{ angle_deg: 7, rpp: -0.1 }], ...extra,
});
const AVO = {
  rpm: "example", depth_m: 2000, incident_angles: [7, 15, 24], axes: { x: "intercept (A)", y: "gradient (B)" }, units: {},
  points: [pt("gas sand @ 2000 m", "rpm_fluid", { fluid: "gas" }), pt("Class I", "reference_class", { avo_class: "I" }), pt("Class III", "reference_class", { avo_class: "III" })],
};
const WAVELET = { kind: "ricker", peak_hz: 30, digi_ms: 4, time_ms: [-4, 0, 4], amplitude: [-0.3, 1, -0.3], spectrum: { frequency_hz: [0, 30], amplitude: [0, 1] } };
const WEDGE = {
  angles_deg: [7, 15], time_ms: [0, 4, 8], thickness_ms: [0, 30, 60],
  synthetics: [[[0, 1, 0], [0, -2, 1], [0, 0.5, 0]], [[0, 1, 0], [0, 1, 0], [0, 1, 0]]],
  rc_top: [-0.15, -0.14], rc_base: [0.15, 0.14], wavelet: { time_ms: [0], amplitude: [1] },
  layers: { upper_shale: { vp: 3320, vs: 1799, rho: 2.4666 }, reservoir: { vp: 2942, vs: 1824, rho: 2.033 }, lower_shale: { vp: 3320, vs: 1799, rho: 2.4666 } },
  layer_source: "rpm:example@2000m", axes: { x: "", y: "" }, units: {},
};

describe("parseAngles", () => {
  it("parses comma/space separated angles and rejects bad ones", () => {
    expect(parseAngles("7, 15 24")).toEqual({ angles: [7, 15, 24], error: null });
    expect(parseAngles("7, 95").error).toMatch(/between 0 and 89/);
    expect(parseAngles("").error).toMatch(/at least one/);
  });

  it("tuningCurve is the peak |amplitude| per trace", () => {
    expect(tuningCurve([[0, -2, 1], [0.5, 0]])).toEqual([2, 0.5]);
  });
});

describe("PreviewPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    api.fetchModels.mockResolvedValue(["example", "tagilsk"]);
    api.previewRpmTrends.mockResolvedValue(TRENDS);
    api.previewAvo.mockResolvedValue(AVO);
    api.previewWavelet.mockResolvedValue(WAVELET);
    api.previewWedge.mockResolvedValue(WEDGE);
  });

  it("BL-4: 3-D geometry vs wedge is a radio-style choice with an active indicator", async () => {
    render(<PreviewPanel />);
    const group = screen.getByRole("radiogroup", { name: "Preview model type" });
    const geo = within(group).getByRole("radio", { name: /3-D geometry/ });
    const wedge = within(group).getByRole("radio", { name: /wedge/i });
    expect(geo).toHaveAttribute("aria-checked", "true");
    expect(wedge).toHaveAttribute("aria-checked", "false");
    expect(screen.getByLabelText("Active preview model")).toHaveTextContent("Active preview model: 3-D geometry");
    expect(screen.getByTestId("geometry-preview-section")).toBeVisible();

    await userEvent.click(wedge);
    expect(wedge).toHaveAttribute("aria-checked", "true");
    expect(geo).toHaveAttribute("aria-checked", "false");
    expect(screen.getByLabelText("Active preview model")).toHaveTextContent("Active preview model: Wedge");
    // geometry stays mounted (a running job keeps polling) but is hidden
    expect(screen.getByTestId("geometry-preview-section")).not.toBeVisible();
    await waitFor(() => expect(api.previewWedge).toHaveBeenCalled());
  });

  it("loads the three physics charts with the inputs", async () => {
    render(<PreviewPanel />);
    await waitFor(() => {
      expect(api.previewRpmTrends).toHaveBeenCalledWith(expect.objectContaining({ rpm: "example", z_max: 5000 }));
      expect(api.previewAvo).toHaveBeenCalledWith({ rpm: "example", depth_m: 2000, incident_angles: [7, 15, 24], include_reference_classes: true });
      expect(api.previewWavelet).toHaveBeenCalledWith({ peak_hz: 30, digi: 4 });
    });
    await waitFor(() => expect(screen.getAllByTestId("plot")).toHaveLength(3));
    const [trends, avo, wav] = screen.getAllByTestId("plot").map((p) => JSON.parse(p.getAttribute("data-traces")!));
    expect(trends).toHaveLength(12); // 4 lithologies x (vp, vs, rho)
    expect(avo.map((t: any) => t.name)).toEqual(["gas sand @ 2000 m", "Reference AVO classes"]);
    expect(avo[1].text).toEqual(["Class I", "Class III"]);
    expect(wav[0].x).toEqual([-4, 0, 4]);
    const avoLayout = JSON.parse(screen.getAllByTestId("plot")[1].getAttribute("data-layout")!);
    expect(avoLayout.xaxis.title.text).toMatch(/Intercept A/);
  });

  it("takes RPM, angles and digi defaults from the Configure draft", async () => {
    localStorage.setItem("synthoseis_config_draft", JSON.stringify({ project: "tagilsk", incident_angles: [5, 30], digi: 2 }));
    render(<PreviewPanel />);
    await waitFor(() =>
      expect(api.previewAvo).toHaveBeenCalledWith(expect.objectContaining({ rpm: "tagilsk", incident_angles: [5, 30] }))
    );
    expect(api.previewWavelet).toHaveBeenCalledWith({ peak_hz: 30, digi: 2 });
  });

  it("invalid angles show an inline error and do not hit the AVO endpoint", async () => {
    render(<PreviewPanel />);
    await waitFor(() => expect(api.previewAvo).toHaveBeenCalledTimes(1));
    const input = screen.getByLabelText(/incident angles/i);
    await userEvent.clear(input);
    await userEvent.type(input, "7, 120");
    expect(screen.getByText(/"120" is not an angle/)).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 500));
    expect(api.previewAvo).toHaveBeenCalledTimes(1);
  });

  it("shows physics endpoint errors explicitly", async () => {
    api.previewRpmTrends.mockRejectedValue(new Error("POST /api/preview/rpm-trends: 422 — rpm: unknown rpm 'abc'"));
    render(<PreviewPanel />);
    expect(await screen.findByText(/unknown rpm 'abc'/)).toBeInTheDocument();
  });

  it("wedge: gather heatmap + tuning curve for the chosen angle and the layer table", async () => {
    render(<PreviewPanel />);
    await userEvent.click(screen.getByRole("radio", { name: /wedge/i }));
    await waitFor(() =>
      expect(api.previewWedge).toHaveBeenCalledWith(expect.objectContaining({ rpm: "example", fluid: "gas", incident_angles: [7, 15, 24], max_thickness_ms: 60 }))
    );
    expect(await screen.findByText(/Layers \(rpm:example@2000m\)/)).toBeInTheDocument();
    const plots = screen.getAllByTestId("plot");
    const wedgeTraces = JSON.parse(plots[plots.length - 1].getAttribute("data-traces")!);
    expect(wedgeTraces[0].type).toBe("heatmap");
    expect(wedgeTraces[0].z[1]).toEqual([1, -2, 0.5]); // time sample 1 across traces, angle 7°
    expect(wedgeTraces[1].y).toEqual([1, 2, 0.5]);
    fireEvent.change(screen.getByLabelText("Angle shown"), { target: { value: "1" } });
    const after = screen.getAllByTestId("plot");
    expect(JSON.parse(after[after.length - 1].getAttribute("data-traces")!)[0].z[1]).toEqual([1, 1, 1]);
    fireEvent.change(screen.getByLabelText("Reservoir fluid"), { target: { value: "brine" } });
    await waitFor(() => expect(api.previewWedge).toHaveBeenCalledWith(expect.objectContaining({ fluid: "brine" })));
  });
});

describe("activeTimeWindow", () => {
  it("brackets samples above 1 % of the peak, padded and clipped to the trace", async () => {
    const { activeTimeWindow } = await import("../components/WedgePreview");
    const time = [0, 4, 8, 12, 16, 20];
    expect(activeTimeWindow(time, [[0, 0, 1, -0.5, 0, 0]], 4)).toEqual([4, 16]);
    expect(activeTimeWindow(time, [[0, 0, 0, 0, 0, 1]], 40)).toEqual([0, 20]);
    expect(activeTimeWindow(time, [[0, 0, 0, 0, 0, 0]])).toBeNull();
  });
});
