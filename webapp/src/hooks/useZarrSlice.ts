/**
 * Load a 2-D slice of a zarr v3 store inside a run folder.
 *
 * Thin wrapper over `useSliceAt` (hooks/zarrSlice.ts), which owns the zarrita
 * FetchStore access and the shared LRU slice cache.  The crossline slider
 * debounce is handled in the viewer (mouseUp), not here.
 */
import { storeUrlFor, useSliceAt } from "./zarrSlice";
import type { SliceState, SliceType } from "./zarrSlice";

export default function useZarrSlice(
  folderPath: string,
  storePath: string,
  variable: string,
  sliceType: SliceType,
  sliceIndex: number
): SliceState {
  // folderPath is an absolute filesystem path; /api/zarr serves it over HTTP.
  const url = folderPath && storePath ? storeUrlFor(folderPath, storePath) : null;
  return useSliceAt(url, variable, sliceType, sliceIndex);
}
