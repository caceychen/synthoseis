/**
 * SliceViewer — loads one slice of a run volume (plus optional outline
 * overlays) from zarr and renders it with SliceHeatmap.
 */
import React from "react";
import { NonIdealState, Spinner, Tag, Intent } from "@blueprintjs/core";
import type { VolumeInfo } from "../types/manifest";
import useZarrSlice from "../hooks/useZarrSlice";
import { useSlices } from "../hooks/zarrSlice";
import type { SliceRequest } from "../hooks/zarrSlice";
import SliceHeatmap from "./SliceHeatmap";
import type { OverlayData } from "./SliceHeatmap";
import { defaultRangeMode, volumeSampleRate } from "./sliceUtils";
import type { RangeMode, Voxel } from "./sliceUtils";

export interface OverlaySpec extends SliceRequest {
  label: string;
  color: string;
}

interface SliceViewerProps {
  folderPath: string;
  volume: VolumeInfo;
  sliceType: "inline" | "crossline" | "timeslice";
  sliceIndex: number;
  colormap: string;
  reversed: boolean;
  /** Default: symmetric for Seismic volumes, min–max otherwise. */
  rangeMode?: RangeMode;
  /** Sample interval (ms) for the time axis when the volume has no `sample_rate_ms` attr. */
  sampleRateMs?: number;
  overlays?: OverlaySpec[];
  marker?: Voxel | null;
  onVoxelClick?: (v: Voxel) => void;
  onGraphReady?: (gd: HTMLElement) => void;
}

const NO_OVERLAYS: OverlaySpec[] = [];

function SliceViewer({
  folderPath,
  volume,
  sliceType,
  sliceIndex,
  colormap,
  reversed,
  rangeMode,
  sampleRateMs,
  overlays = NO_OVERLAYS,
  marker,
  onVoxelClick,
  onGraphReady,
}: SliceViewerProps): React.ReactElement {
  const { data, shape, loading, error } = useZarrSlice(
    folderPath,
    volume.store_path,
    volume.variable,
    sliceType,
    sliceIndex
  );
  const requests = React.useMemo(
    () => overlays.map(({ id, storeUrl, variable }) => ({ id, storeUrl, variable })),
    [overlays]
  );
  const ov = useSlices(requests, sliceType, sliceIndex);
  const overlayData: OverlayData[] = React.useMemo(
    () =>
      overlays
        .filter((o) => ov.slices[o.id])
        .map((o) => ({ id: o.id, label: o.label, color: o.color, ...ov.slices[o.id] })),
    [overlays, ov.slices]
  );

  if (loading) {
    return (
      <div style={{ display: "flex", justifyContent: "center", alignItems: "center", minHeight: 400 }}>
        <Spinner />
      </div>
    );
  }

  if (error || !data || !shape) {
    return (
      <NonIdealState
        icon="error"
        title="Could not load volume chunk"
        description={error ?? "Unknown error loading zarr slice."}
      />
    );
  }

  const overlayErrors = Object.entries(ov.errors);

  return (
    <div>
      <SliceHeatmap
        data={data}
        shape={shape}
        sliceType={sliceType}
        sliceIndex={sliceIndex}
        dims={volume.dims}
        colormap={colormap}
        reversed={reversed}
        rangeMode={rangeMode ?? defaultRangeMode(volume.group)}
        sampleRateMs={volumeSampleRate(volume, sampleRateMs)}
        colorbarTitle={volume.variable}
        overlays={overlayData}
        marker={marker}
        onVoxelClick={onVoxelClick}
        onGraphReady={onGraphReady}
      />
      {overlayErrors.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {overlayErrors.map(([id, msg]) => (
            <Tag key={id} intent={Intent.WARNING} minimal>
              Overlay {overlays.find((o) => o.id === id)?.label ?? id} failed to load: {msg}
            </Tag>
          ))}
        </div>
      )}
    </div>
  );
}

/** Memoised so parent state changes that do not affect the slice skip re-rendering it. */
export default React.memo(SliceViewer);
