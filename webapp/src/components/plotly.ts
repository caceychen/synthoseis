/**
 * Shared Plotly binding.
 *
 * plotly.js-dist-min is externalised (loaded from the CDN in index.html), so
 * react-plotly.js is bound to the `window.Plotly` global via its factory.
 * Tests mock "react-plotly.js/factory".
 */
import createPlotlyComponent from "react-plotly.js/factory";

type PlotlyGlobal = Parameters<typeof createPlotlyComponent>[0] & {
  downloadImage?: (
    gd: HTMLElement,
    opts: { format: "png"; filename: string; width?: number; height?: number; scale?: number }
  ) => Promise<string>;
};

function plotlyGlobal(): PlotlyGlobal | undefined {
  return (globalThis as unknown as { Plotly?: PlotlyGlobal }).Plotly;
}

export const Plot = createPlotlyComponent(plotlyGlobal() as PlotlyGlobal);

/** Shared dark-theme layout defaults (Blueprint dark palette). */
export const DARK_LAYOUT = {
  paper_bgcolor: "transparent",
  plot_bgcolor: "transparent",
  font: { color: "#f5f8fa", size: 12 },
  margin: { t: 32, l: 64, r: 24, b: 52 },
  legend: { bgcolor: "rgba(0,0,0,0)" },
  autosize: true,
} as const;

export const AXIS_STYLE = { color: "#a7b6c2", gridcolor: "#394b59", zerolinecolor: "#5c7080" } as const;

/**
 * Download a rendered Plotly graph as PNG (2x scale, current on-screen size).
 * Throws a clear error when Plotly is not available (e.g. CDN script blocked).
 */
export async function downloadPlotPng(gd: HTMLElement, filename: string): Promise<void> {
  const P = plotlyGlobal();
  if (!P || typeof P.downloadImage !== "function") {
    throw new Error("Plotly is not loaded (CDN script blocked?), so the PNG cannot be exported.");
  }
  await P.downloadImage(gd, {
    format: "png",
    filename: filename.replace(/[^\w.-]+/g, "_"),
    width: gd.clientWidth || 1000,
    height: gd.clientHeight || 600,
    scale: 2,
  });
}
