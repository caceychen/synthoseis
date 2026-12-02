/**
 * Core zarr v3 slice loader (zarrita FetchStore) shared by the slice viewer,
 * its overlays and the run comparison view.
 *
 * Stores are addressed by an absolute URL (`<origin>/api/zarr/<abs store path>`);
 * the API serves the store files from disk.  A module-level LRU cache keeps the
 * last few slices so tab/axis toggles do not re-fetch.
 */
import React from "react";
import * as zarr from "zarrita";

export type SliceType = "inline" | "crossline" | "timeslice";

export interface Slice2D {
  data: Float32Array;
  /** [rows, cols] as returned by zarrita for the selection. */
  shape: [number, number];
}

export interface SliceState {
  data: Float32Array | null;
  shape: [number, number] | null;
  loading: boolean;
  error: string | null;
}

/** Simple LRU cache with a fixed capacity. */
class LRUCache<K, V> {
  private capacity: number;
  private map = new Map<K, V>();

  constructor(capacity: number) {
    this.capacity = capacity;
  }

  get(key: K): V | undefined {
    const value = this.map.get(key);
    if (value !== undefined) {
      this.map.delete(key);
      this.map.set(key, value);
    }
    return value;
  }

  set(key: K, value: V): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.capacity) {
      const firstKey = this.map.keys().next().value!;
      this.map.delete(firstKey);
    }
    this.map.set(key, value);
  }
}

// 8 slices: main view + a couple of overlays + the two sides of a comparison.
const sliceCache = new LRUCache<string, Slice2D>(8);

function cacheKey(storeUrl: string, variable: string, sliceType: SliceType, index: number): string {
  return `${storeUrl}|${variable}|${sliceType}|${index}`;
}

/** Absolute store URL for a run folder path + store path relative to it. */
export function storeUrlFor(folderPath: string, storePath: string): string {
  return window.location.origin + "/api/zarr" + folderPath.replace(/\/$/, "") + "/" + storePath;
}

/** Absolute store URL for an API-relative `url` field (e.g. `/api/zarr/abs/path.zarr`). */
export function absoluteUrl(apiUrl: string): string {
  return apiUrl.startsWith("http") ? apiUrl : window.location.origin + apiUrl;
}

/**
 * zarrita selection for a slice:  null = full axis, number = scalar index
 * (that dimension is dropped from the result).
 */
export function buildSelection(sliceType: SliceType, index: number): (null | number)[] {
  switch (sliceType) {
    case "inline":
      return [index, null, null];
    case "crossline":
      return [null, index, null];
    case "timeslice":
    default:
      return [null, null, index];
  }
}

/** Map a dimension position (0, 1, 2) to the slice type that fixes it. */
export function sliceTypeForAxis(axisPos: number): SliceType {
  return axisPos === 0 ? "inline" : axisPos === 1 ? "crossline" : "timeslice";
}

export function getCachedSlice(
  storeUrl: string,
  variable: string,
  sliceType: SliceType,
  index: number
): Slice2D | undefined {
  return sliceCache.get(cacheKey(storeUrl, variable, sliceType, index));
}

/** Read one 2-D slice of `variable` from the zarr v3 store at `storeUrl`. */
export async function loadSlice(
  storeUrl: string,
  variable: string,
  sliceType: SliceType,
  index: number
): Promise<Slice2D> {
  const key = cacheKey(storeUrl, variable, sliceType, index);
  const cached = sliceCache.get(key);
  if (cached) return cached;

  const store = new zarr.FetchStore(storeUrl);
  const location = zarr.root(store).resolve("/" + variable);
  // Outputs are zarr v3: open.v3 skips zarrita's parallel v2 probes (.zarray/.zattrs 404s).
  // Open the variable array directly — no consolidated metadata needed.
  const arr =
    typeof zarr.open.v3 === "function"
      ? await zarr.open.v3(location, { kind: "array" })
      : await zarr.open(location, { kind: "array" });
  const chunk = await zarr.get(arr, buildSelection(sliceType, index));
  const raw = chunk.data;
  const data = raw instanceof Float32Array ? raw : new Float32Array(raw as ArrayLike<number>);
  const slice: Slice2D = { data, shape: chunk.shape as [number, number] };
  sliceCache.set(key, slice);
  return slice;
}

const EMPTY_SLICE: SliceState = { data: null, shape: null, loading: false, error: null };
const LOADING_SLICE: SliceState = { data: null, shape: null, loading: true, error: null };

/**
 * React hook: load a slice from an absolute store URL.  Pass `storeUrl = null`
 * to load nothing (state stays empty, not loading).
 *
 * Results are tagged with the request they answer: after the URL, variable,
 * axis or index changes, the previous slice is never returned for the new
 * request (cached slices are returned at once, otherwise `loading`).
 */
export function useSliceAt(
  storeUrl: string | null,
  variable: string,
  sliceType: SliceType,
  index: number
): SliceState {
  const key = storeUrl && variable ? cacheKey(storeUrl, variable, sliceType, index) : null;
  const [state, setState] = React.useState<{ key: string | null; value: SliceState }>({
    key: null,
    value: EMPTY_SLICE,
  });

  React.useEffect(() => {
    if (!key || !storeUrl) return;
    let cancelled = false;
    loadSlice(storeUrl, variable, sliceType, index)
      .then((s) => {
        if (!cancelled) setState({ key, value: { data: s.data, shape: s.shape, loading: false, error: null } });
      })
      .catch((err) => {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "Could not load volume chunk";
        setState({ key, value: { data: null, shape: null, loading: false, error: msg } });
      });
    return () => {
      cancelled = true;
    };
    // `key` encodes storeUrl, variable, sliceType and index.
  }, [key]);

  if (!key || !storeUrl) return EMPTY_SLICE;
  if (state.key === key) return state.value;
  const cached = getCachedSlice(storeUrl, variable, sliceType, index);
  return cached ? { data: cached.data, shape: cached.shape, loading: false, error: null } : LOADING_SLICE;
}

export interface SliceRequest {
  id: string;
  storeUrl: string;
  variable: string;
}

export interface SlicesState {
  slices: Record<string, Slice2D>;
  errors: Record<string, string>;
  loading: boolean;
}

/**
 * Load the same slice from several stores (used for overlays).  Returns a map
 * id -> slice; failures are reported per id in `errors` (never silently dropped).
 *
 * Like `useSliceAt`, results are tagged with their request: overlays of the
 * previous index/axis are never returned for a new one (no outlines from
 * slice 10 drawn on slice 11 while it loads).
 */
const NO_SLICES: SlicesState = { slices: {}, errors: {}, loading: false };

export function useSlices(requests: SliceRequest[], sliceType: SliceType, index: number): SlicesState {
  const key = JSON.stringify([requests.map((r) => [r.id, r.storeUrl, r.variable]), sliceType, index]);
  const [state, setState] = React.useState<{ key: string | null; value: SlicesState }>({
    key: null,
    value: { slices: {}, errors: {}, loading: false },
  });

  React.useEffect(() => {
    const [ids, st, idx] = JSON.parse(key) as [[string, string, string][], SliceType, number];
    if (ids.length === 0) return;
    let cancelled = false;
    Promise.allSettled(ids.map(([, url, variable]) => loadSlice(url, variable, st, idx))).then((results) => {
      if (cancelled) return;
      const slices: Record<string, Slice2D> = {};
      const errors: Record<string, string> = {};
      results.forEach((res, n) => {
        const id = ids[n][0];
        if (res.status === "fulfilled") slices[id] = res.value;
        else errors[id] = res.reason instanceof Error ? res.reason.message : String(res.reason);
      });
      setState({ key, value: { slices, errors, loading: false } });
    });
    return () => {
      cancelled = true;
    };
  }, [key]);

  if (requests.length === 0) return NO_SLICES;
  if (state.key === key) return state.value;
  const slices: Record<string, Slice2D> = {};
  for (const r of requests) {
    const cached = getCachedSlice(r.storeUrl, r.variable, sliceType, index);
    if (!cached) return { slices: {}, errors: {}, loading: true };
    slices[r.id] = cached;
  }
  return { slices, errors: {}, loading: false };
}
