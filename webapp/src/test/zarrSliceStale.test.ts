/**
 * zarrSlice hooks never return the slice/overlays of a previous request for a
 * new index/axis (regression: overlays of slice N were drawn on slice N+1
 * while it loaded, and useSliceAt returned the old slice for one render).
 */
import { act, renderHook, waitFor } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach } from "vitest";

const { mockZarrGet } = vi.hoisted(() => ({ mockZarrGet: vi.fn() }));

vi.mock("zarrita", () => ({
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  FetchStore: class FetchStore { constructor(_url: string) {} },
  root: vi.fn().mockReturnValue({ resolve: (p: string) => p }),
  open: vi.fn().mockResolvedValue({}),
  get: (...args: unknown[]) => mockZarrGet(...args),
}));

import { useSliceAt, useSlices } from "../hooks/zarrSlice";
import type { SliceType } from "../hooks/zarrSlice";

/** Every get() returns a promise the test resolves explicitly, in call order. */
let pending: Array<{ sel: unknown; resolve: (v: unknown) => void }> = [];
function slice(value: number) {
  return { data: new Float32Array([value, value, value, value]), shape: [2, 2] };
}
async function resolveCall(n: number, value: number) {
  await waitFor(() => expect(pending.length).toBeGreaterThan(n));
  await act(async () => {
    pending[n].resolve(slice(value));
  });
}

let urlSeq = 0;
beforeEach(() => {
  pending = [];
  mockZarrGet.mockReset();
  mockZarrGet.mockImplementation((_arr: unknown, sel: unknown) => new Promise((resolve) => pending.push({ sel, resolve })));
  urlSeq += 1; // fresh store URLs per test: the slice LRU cache is module-level
});

describe("useSlices (overlays)", () => {
  it("drops overlays of the previous index while the new one loads", async () => {
    const reqs = [{ id: "ov", storeUrl: `http://x/ov${urlSeq}.zarr`, variable: "label" }];
    const { result, rerender } = renderHook(({ index }) => useSlices(reqs, "inline", index), {
      initialProps: { index: 1 },
    });
    await resolveCall(0, 1);
    expect(result.current.slices.ov.data[0]).toBe(1);

    rerender({ index: 2 });
    expect(result.current.slices).toEqual({}); // not slice 1's outline
    expect(result.current.loading).toBe(true);

    await resolveCall(1, 2);
    expect(result.current.slices.ov.data[0]).toBe(2);
    expect(result.current.loading).toBe(false);
  });

  it("drops overlays when the axis changes", async () => {
    const reqs = [{ id: "ov", storeUrl: `http://x/ov${urlSeq}.zarr`, variable: "label" }];
    const { result, rerender } = renderHook(({ st }: { st: SliceType }) => useSlices(reqs, st, 1), {
      initialProps: { st: "inline" as SliceType },
    });
    await resolveCall(0, 1);
    rerender({ st: "timeslice" });
    expect(result.current.slices).toEqual({});
  });

  it("ignores a late response for an old index", async () => {
    const reqs = [{ id: "ov", storeUrl: `http://x/ov${urlSeq}.zarr`, variable: "label" }];
    const { result, rerender } = renderHook(({ index }) => useSlices(reqs, "inline", index), {
      initialProps: { index: 1 },
    });
    await waitFor(() => expect(pending.length).toBe(1));
    rerender({ index: 2 });
    await resolveCall(1, 2);
    await resolveCall(0, 1); // slice 1 arrives last
    expect(result.current.slices.ov.data[0]).toBe(2);
  });

  it("returns cached overlays immediately for a revisited index", async () => {
    const reqs = [{ id: "ov", storeUrl: `http://x/ov${urlSeq}.zarr`, variable: "label" }];
    const { result, rerender } = renderHook(({ index }) => useSlices(reqs, "inline", index), {
      initialProps: { index: 1 },
    });
    await resolveCall(0, 1);
    rerender({ index: 2 });
    await resolveCall(1, 2);
    rerender({ index: 1 });
    expect(result.current.slices.ov.data[0]).toBe(1);
    expect(result.current.loading).toBe(false);
  });
});

describe("useSliceAt", () => {
  it("never returns the previous slice for a new index", async () => {
    const seen: Array<{ index: number; data: number | null }> = [];
    const url = `http://x/main${urlSeq}.zarr`;
    const { rerender } = renderHook(
      ({ index }) => {
        const s = useSliceAt(url, "amplitude", "inline", index);
        seen.push({ index, data: s.data ? s.data[0] : null });
        return s;
      },
      { initialProps: { index: 1 } }
    );
    await resolveCall(0, 1);
    rerender({ index: 2 });
    await resolveCall(1, 2);
    const wrong = seen.filter((r) => r.data !== null && r.data !== r.index);
    expect(wrong).toEqual([]);
    expect(seen[seen.length - 1]).toEqual({ index: 2, data: 2 });
  });
});
