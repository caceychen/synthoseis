/**
 * Tests for the review/preview/validation functions in api/client.ts:
 * URLs, request bodies, and ApiError (status + per-field `fields` map).
 */
import { vi, describe, it, expect, beforeEach, afterEach } from "vitest";
import {
  ApiError,
  cancelGeometryPreview,
  deleteRun,
  exportParametersUrl,
  fetchCompare,
  fetchConfigRanges,
  fetchRunSummary,
  getGeometryPreview,
  inspectPoint,
  previewAvo,
  previewRpmTrends,
  previewBandpass,
  previewGather,
  previewWedge,
  startGeometryPreview,
  submitRun,
  validateConfig,
} from "../api/client";
import type { SimulationConfig } from "../types/simulation";

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
  } as Response;
}

let fetchSpy: ReturnType<typeof vi.spyOn>;

beforeEach(() => {
  fetchSpy = vi.spyOn(globalThis, "fetch");
});
afterEach(() => {
  fetchSpy.mockRestore();
});

function lastCall(): [string, RequestInit | undefined] {
  const c = fetchSpy.mock.calls[fetchSpy.mock.calls.length - 1];
  return [c[0] as string, c[1] as RequestInit | undefined];
}

describe("review client", () => {
  it("fetchRunSummary GETs the summary of an encoded run id", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ run_id: "a b" }));
    await fetchRunSummary("a b");
    expect(lastCall()[0]).toBe("/api/runs/a%20b/summary");
  });

  it("fetchCompare builds the query with optional array/axis/index", async () => {
    fetchSpy.mockResolvedValue(jsonResponse({}));
    await fetchCompare("A", "B");
    expect(lastCall()[0]).toBe("/api/compare?run_a=A&run_b=B");
    await fetchCompare("A", "B", { array: "seismic/x.zarr", axis: "inline", index: 0 });
    expect(lastCall()[0]).toBe("/api/compare?run_a=A&run_b=B&array=seismic%2Fx.zarr&axis=inline&index=0");
  });

  it("inspectPoint passes i/j/k", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ values: {}, unavailable: [] }));
    await inspectPoint("r1", 1, 2, 3);
    expect(lastCall()[0]).toBe("/api/runs/r1/inspect?i=1&j=2&k=3");
  });

  it("deleteRun surfaces the 409 'not running' message and status", async () => {
    fetchSpy.mockResolvedValueOnce(
      jsonResponse({ detail: "Run 'r1' is not running (status COMPLETE); nothing to cancel.", status: "COMPLETE" }, 409)
    );
    const err = await deleteRun("r1").catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(409);
    expect(err.message).toContain("status COMPLETE");
  });

  it("exportParametersUrl points at the download endpoint", () => {
    expect(exportParametersUrl("r/1")).toBe("/api/runs/r%2F1/export/parameters");
  });

  it("404 becomes an ApiError with status and detail text", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ detail: "Run 'x' not found" }, 404));
    const err = await fetchRunSummary("x").catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(404);
    expect(err.message).toContain("Run 'x' not found");
  });
});

describe("validation client", () => {
  it("validateConfig POSTs the raw config as JSON", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ valid: true, errors: {}, warnings: {} }));
    const res = await validateConfig({ digi: 4 });
    const [url, init] = lastCall();
    expect(url).toBe("/api/config/validate");
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual({ digi: 4 });
    expect(res.valid).toBe(true);
  });

  it("fetchConfigRanges GETs the range table", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ digi: { min: 1, max: 8 } }));
    expect(await fetchConfigRanges()).toEqual({ digi: { min: 1, max: 8 } });
    expect(lastCall()[0]).toBe("/api/config/ranges");
  });

  it("submitRun 422 exposes the per-field `fields` map", async () => {
    fetchSpy.mockResolvedValueOnce(
      jsonResponse(
        { detail: [{ loc: ["body", "digi"], msg: "bad" }], fields: { digi: "digi must be between 1 and 8 (got 20)" } },
        422
      )
    );
    const err = await submitRun({} as SimulationConfig).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(422);
    expect(err.fields).toEqual({ digi: "digi must be between 1 and 8 (got 20)" });
    expect(err.message).toMatch(/^POST \/api\/runs: 422 — digi: digi must be between 1 and 8/);
  });
});

describe("preview client", () => {
  it.each([
    ["rpm-trends", () => previewRpmTrends({ rpm: "example" }), { rpm: "example" }],
    ["avo", () => previewAvo({ depth_m: 1500 }), { depth_m: 1500 }],
    ["bandpass", () => previewBandpass({ bandwidth_low: [3, 6], bandwidth_high: [20, 35], bandwidth_ord: 4, digi: 4 }), { bandwidth_low: [3, 6], bandwidth_high: [20, 35], bandwidth_ord: 4, digi: 4 }],
    ["wedge", () => previewWedge({ fluid: "oil" }), { fluid: "oil" }],
    [
      "gather",
      () => previewGather({ rpm: "example", depth_m: 2000, fluid: "gas", thickness_ms: 20, angle_min: 5, angle_max: 45, angle_step: 2, bandwidth_low: [3, 6], bandwidth_high: [20, 35], bandwidth_ord: 4, digi: 4 }),
      { rpm: "example", depth_m: 2000, fluid: "gas", thickness_ms: 20, angle_min: 5, angle_max: 45, angle_step: 2, bandwidth_low: [3, 6], bandwidth_high: [20, 35], bandwidth_ord: 4, digi: 4 },
    ],
  ])("POSTs /api/preview/%s", async (name, call, body) => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({}));
    await call();
    const [url, init] = lastCall();
    expect(url).toBe(`/api/preview/${name}`);
    expect(init?.method).toBe("POST");
    expect(JSON.parse(init?.body as string)).toEqual(body);
  });

  it("geometry job: start, poll and cancel use the job endpoints", async () => {
    fetchSpy.mockResolvedValue(jsonResponse({ job_id: "j1", status: "queued" }, 202));
    await startGeometryPreview({ seed: 3 });
    expect(lastCall()[0]).toBe("/api/preview/geometry");
    await getGeometryPreview("j1");
    expect(lastCall()[0]).toBe("/api/preview/geometry/j1");
    await cancelGeometryPreview("j1");
    expect(lastCall()).toEqual(["/api/preview/geometry/j1", expect.objectContaining({ method: "DELETE" })]);
  });

  it("429 on a full queue surfaces as ApiError 429", async () => {
    fetchSpy.mockResolvedValueOnce(jsonResponse({ detail: "queue full" }, 429));
    const err = await startGeometryPreview({}).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(429);
    expect(err.message).toContain("queue full");
  });
});
