/**
 * Typed fetch wrappers for all Synthoseis launcher API endpoints.
 *
 * In development the Vite dev server proxies /api → http://localhost:8000.
 * In production the FastAPI server serves the built frontend from /,
 * so relative URLs work in both environments.
 */
import type { RunRecord, SimulationConfig, RunStatus } from "../types/simulation";
import type {
  AvoResponse,
  BandpassRequest,
  BandpassResponse,
  CompareResponse,
  ConfigRanges,
  FieldMessages,
  GatherRequest,
  GatherResponse,
  GeometryJob,
  GeometryPreviewRequest,
  InspectResponse,
  RpmTrendsResponse,
  RunSummary,
  ValidationResult,
  WedgeRequest,
  WedgeResponse,
} from "../types/review";

const BASE = "";

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/**
 * HTTP error carrying the status and, for 422s, the API's per-field `fields`
 * map (dotted path -> message) so forms can show inline errors.
 */
export class ApiError extends Error {
  status: number;
  fields: FieldMessages;
  detail: unknown;

  constructor(message: string, status: number, detail: unknown, fields: FieldMessages = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.fields = fields;
  }
}

/** Human-readable text for a FastAPI error body (`detail` string or list). */
function describeDetail(body: unknown): string {
  if (body && typeof body === "object") {
    const b = body as { detail?: unknown; fields?: FieldMessages };
    if (b.fields && Object.keys(b.fields).length > 0) {
      return Object.entries(b.fields)
        .map(([k, v]) => (k === "_" ? v : `${k}: ${v}`))
        .join("; ");
    }
    if (typeof b.detail === "string") return b.detail;
    if (b.detail !== undefined) return JSON.stringify(b.detail);
  }
  return "";
}

async function toApiError(label: string, res: Response): Promise<ApiError> {
  const body = await res.json().catch(() => ({}));
  const text = describeDetail(body);
  const fields = (body as { fields?: FieldMessages })?.fields ?? {};
  return new ApiError(`${label}: ${res.status}${text ? ` — ${text}` : ""}`, res.status, body, fields);
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${BASE}${path}`, signal ? { signal } : undefined);
  if (!res.ok) throw await toApiError(`GET ${path.split("?")[0]}`, res);
  return res.json();
}

async function sendJson<T>(method: "POST" | "DELETE", path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw await toApiError(`${method} ${path}`, res);
  return res.json();
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/** List available rock-physics model names. */
export async function fetchModels(): Promise<string[]> {
  const res = await fetch(`${BASE}/api/models`);
  if (!res.ok) throw new Error(`GET /api/models: ${res.status}`);
  return res.json();
}

/**
 * Open a native OS folder-picker dialog on the server machine.
 * Returns the selected absolute path, or null if the user cancelled.
 * Throws if tkinter is unavailable (headless server).
 */
export async function browseDirectory(
  initialDir?: string
): Promise<string | null> {
  const params = initialDir
    ? `?initial_dir=${encodeURIComponent(initialDir)}`
    : "";
  const res = await fetch(`${BASE}/api/browse-directory${params}`);
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(`GET /api/browse-directory: ${res.status} — ${JSON.stringify(detail)}`);
  }
  const { path } = await res.json();
  return path ?? null;
}

// ---------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------

/** List all simulation runs. */
export async function listRuns(): Promise<RunRecord[]> {
  const res = await fetch(`${BASE}/api/runs`);
  if (!res.ok) throw new Error(`GET /api/runs: ${res.status}`);
  return res.json();
}

/** Get a single run by ID. Returns null if not found (404). */
export async function getRun(runId: string): Promise<RunRecord | null> {
  const res = await fetch(`${BASE}/api/runs/${encodeURIComponent(runId)}`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`GET /api/runs/${runId}: ${res.status}`);
  return res.json();
}

/**
 * Submit a new simulation run.  Returns {run_id, status, seed, warnings}.
 * Throws ApiError; on 422 `err.fields` maps config paths to messages.
 */
export async function submitRun(
  config: SimulationConfig
): Promise<{ run_id: string; status: RunStatus; seed?: number; warnings?: FieldMessages }> {
  return sendJson("POST", "/api/runs", config);
}

/**
 * Cancel (DELETE) a running simulation.  A run that is no longer live is a 409
 * whose message carries its current status (the run is left unchanged).
 */
export async function deleteRun(runId: string): Promise<void> {
  const res = await fetch(`${BASE}/api/runs/${encodeURIComponent(runId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw await toApiError(`DELETE /api/runs/${runId}`, res);
}

// ---------------------------------------------------------------------------
// SSE log streaming
// ---------------------------------------------------------------------------

/**
 * Open an SSE connection for live log output from a run.
 *
 * Usage:
 *   const es = streamLogs(runId);
 *   es.onmessage = (e) => console.log(e.data);
 *   es.addEventListener("status", (e) => console.log("Status:", e.data));
 *   // Close when done:
 *   es.close();
 */
export function streamLogs(runId: string): EventSource {
  return new EventSource(`${BASE}/api/runs/${encodeURIComponent(runId)}/logs`);
}

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

/** Fetch the zarr manifest for a completed run. */
export async function fetchRunManifest(runId: string): Promise<unknown> {
  const res = await fetch(
    `${BASE}/api/runs/${encodeURIComponent(runId)}/manifest`
  );
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`GET /api/runs/${runId}/manifest: ${res.status}`);
  return res.json();
}

// ---------------------------------------------------------------------------
// Config validation (docs/dashboard-review-api.md §3)
// ---------------------------------------------------------------------------

/** Validate a (possibly partial) config. Always 200: {valid, errors, warnings}. */
export async function validateConfig(config: unknown): Promise<ValidationResult> {
  return sendJson("POST", "/api/config/validate", config);
}

/** Allowed min/max per config field, for input bounds and hints. */
export async function fetchConfigRanges(): Promise<ConfigRanges> {
  return getJson("/api/config/ranges");
}

// ---------------------------------------------------------------------------
// Run review (§4–§7)
// ---------------------------------------------------------------------------

/** One-page run review: status/error, seed, config, parameters, arrays, QC plots. */
export async function fetchRunSummary(runId: string, signal?: AbortSignal): Promise<RunSummary> {
  return getJson(`/api/runs/${encodeURIComponent(runId)}/summary`, signal);
}

export interface CompareOptions {
  array?: string;
  axis?: string;
  index?: number;
}

/** Parameter diff of two runs (+ aligned slice metadata when `array` is given). */
export async function fetchCompare(
  runA: string,
  runB: string,
  opts: CompareOptions = {}
): Promise<CompareResponse> {
  const q = new URLSearchParams({ run_a: runA, run_b: runB });
  if (opts.array !== undefined) q.set("array", opts.array);
  if (opts.axis !== undefined) q.set("axis", opts.axis);
  if (opts.index !== undefined) q.set("index", String(opts.index));
  return getJson(`/api/compare?${q.toString()}`);
}

/** URL of the parameters JSON download (served with Content-Disposition: attachment). */
export function exportParametersUrl(runId: string): string {
  return `${BASE}/api/runs/${encodeURIComponent(runId)}/export/parameters`;
}

/** Values of every available property at voxel (i, j, k); absent ones under `unavailable`. */
export async function inspectPoint(
  runId: string,
  i: number,
  j: number,
  k: number
): Promise<InspectResponse> {
  const q = new URLSearchParams({ i: String(i), j: String(j), k: String(k) });
  return getJson(`/api/runs/${encodeURIComponent(runId)}/inspect?${q.toString()}`);
}

// ---------------------------------------------------------------------------
// Physics previews (§1, synchronous)
// ---------------------------------------------------------------------------

export async function previewRpmTrends(req: {
  rpm?: string;
  z_min?: number;
  z_max?: number;
  z_step?: number;
}): Promise<RpmTrendsResponse> {
  return sendJson("POST", "/api/preview/rpm-trends", req);
}

export async function previewAvo(req: {
  rpm?: string;
  depth_m?: number;
  incident_angles?: number[];
  include_reference_classes?: boolean;
}): Promise<AvoResponse> {
  return sendJson("POST", "/api/preview/avo", req);
}

export async function previewWedge(req: WedgeRequest): Promise<WedgeResponse> {
  return sendJson("POST", "/api/preview/wedge", req);
}

/** Impulse response and gain of the pipeline bandpass (widest / typical / narrowest cuts). */
export async function previewBandpass(req: BandpassRequest): Promise<BandpassResponse> {
  return sendJson("POST", "/api/preview/bandpass", req);
}

/** Pre-stack angle gather (one trace per angle) of one reservoir. */
export async function previewGather(req: GatherRequest): Promise<GatherResponse> {
  return sendJson("POST", "/api/preview/gather", req);
}

// ---------------------------------------------------------------------------
// Geometry preview (§2, background job)
// ---------------------------------------------------------------------------

/** Start a geometry preview job (202). Throws ApiError 429 when the queue is full. */
export async function startGeometryPreview(req: GeometryPreviewRequest): Promise<GeometryJob> {
  return sendJson("POST", "/api/preview/geometry", req);
}

/** Job status; includes `result` once status is "complete". 404 once expired (1 h). */
export async function getGeometryPreview(jobId: string): Promise<GeometryJob> {
  return getJson(`/api/preview/geometry/${encodeURIComponent(jobId)}`);
}

/** Cancel a queued/running job (idempotent). */
export async function cancelGeometryPreview(jobId: string): Promise<GeometryJob> {
  return sendJson("DELETE", `/api/preview/geometry/${encodeURIComponent(jobId)}`);
}
