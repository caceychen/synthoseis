/**
 * SliceExplorer — interactive slice viewer for one run.
 *
 * Volume picker, colormap + colour-range controls, inline/crossline/time
 * tabs, index slider, toggleable outline overlays (closures, faults, labels),
 * PNG export, parameters-JSON download and click-to-inspect (BL-5).
 * Used by RunViewer (manifest-based) and RunReview (summary-based).
 */
import React from "react";
import {
  AnchorButton,
  Button,
  Callout,
  Checkbox,
  HTMLSelect,
  Intent,
  NonIdealState,
  Tooltip,
} from "@blueprintjs/core";
import type { VolumeInfo } from "../types/manifest";
import VolumeSelector from "./VolumeSelector";
import SliceViewer from "./SliceViewer";
import type { OverlaySpec } from "./SliceViewer";
import ColormapSelector from "./ColormapSelector";
import InspectPanel from "./InspectPanel";
import { defaultRangeMode, volumeSampleRate } from "./sliceUtils";
export { preferredVolume } from "./sliceUtils";
import type { RangeMode, Voxel } from "./sliceUtils";
import { downloadPlotPng } from "./plotly";
import { storeUrlFor } from "../hooks/zarrSlice";
import { exportParametersUrl } from "../api/client";

type SliceType = "inline" | "crossline" | "timeslice";
type RangeChoice = "auto" | RangeMode;

const OVERLAY_COLORS = ["#ffd54f", "#ff6e40", "#40c4ff", "#b2ff59", "#ea80fc", "#ffffff", "#ff4081", "#64ffda"];

/** Label/closure/fault volumes that make sense as outline overlays. */
export function isOverlayCandidate(v: VolumeInfo): boolean {
  const name = v.name.toLowerCase();
  if (/throw|azimuth|voxelcount|depth/.test(name)) return false;
  return v.group === "Closures" || /closure|fault_segments|fault_intersection|_label|onlap_segments/.test(name);
}

/** Overlays must share the cube's inline/crossline footprint and dimension names. */
export function overlayCompatible(main: VolumeInfo, ov: VolumeInfo): boolean {
  return (
    ov.store_path !== main.store_path &&
    ov.shape.length === 3 &&
    ov.shape[0] === main.shape[0] &&
    ov.shape[1] === main.shape[1] &&
    ov.dims.join() === main.dims.join()
  );
}

function shortName(v: VolumeInfo): string {
  return v.name.replace(/_\d{4}_\d{4}$/, "").replace(/_\d{8}$/, "");
}

interface SliceSliderProps {
  value: number;
  max: number;
  /** Sample interval: when set the label also shows the index in ms. */
  sampleMs?: number;
  /** Move the thumb freely and commit only on release (crossline: avoids a fetch per tick). */
  commitOnRelease: boolean;
  onCommit: (index: number) => void;
}

/**
 * Index slider.  The thumb's draft position lives here, so dragging re-renders
 * only this row, never the (expensive) slice viewer above it.
 */
export function SliceSlider({ value, max, sampleMs, commitOnRelease, onCommit }: SliceSliderProps): React.ReactElement {
  const [draft, setDraft] = React.useState(value);
  React.useEffect(() => setDraft(value), [value]);
  const commit = (e: React.SyntheticEvent<HTMLInputElement>) => {
    if (commitOnRelease) onCommit(Number(e.currentTarget.value));
  };
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 12 }}>
      <label className="bp5-label" style={{ minWidth: 60, margin: 0 }}>
        Index: {draft}
        {sampleMs ? ` (${draft * sampleMs} ms)` : ""}
      </label>
      <input
        type="range"
        aria-label="Slice index"
        min={0}
        max={max}
        value={draft}
        onChange={(e) => {
          const v = Number(e.target.value);
          setDraft(v);
          if (!commitOnRelease) onCommit(v);
        }}
        onMouseUp={commit}
        onTouchEnd={commit}
        onKeyUp={commit}
        style={{ flex: 1 }}
      />
      <span style={{ minWidth: 40, textAlign: "right", fontSize: 12, color: "#8a9ba8" }}>/ {max}</span>
    </div>
  );
}

interface SliceExplorerProps {
  folderPath: string;
  volumes: VolumeInfo[];
  /** Dashboard run id; enables click-to-inspect and the parameters download. */
  runId?: string | null;
  /** Run sample interval (config.digi) used when a volume has no sample_rate_ms attr. */
  sampleRateMs?: number;
  /** Store path of the volume to select first (default: the first volume). */
  initialStorePath?: string;
  /** Start in the middle of the cube instead of at index 0. */
  startAtCentre?: boolean;
  renderAside?: (selected: VolumeInfo | null) => React.ReactNode;
}

export default function SliceExplorer({
  folderPath,
  volumes,
  runId,
  sampleRateMs,
  initialStorePath,
  startAtCentre = false,
  renderAside,
}: SliceExplorerProps): React.ReactElement {
  const [selectedVolume, setSelectedVolume] = React.useState<VolumeInfo | null>(null);
  const [sliceType, setSliceType] = React.useState<SliceType>("inline");
  const [sliceIndex, setSliceIndex] = React.useState(0);
  const [colormap, setColormap] = React.useState<string>(() => {
    try {
      return localStorage.getItem("synthoseis_colormap") ?? "seismics";
    } catch {
      return "seismics";
    }
  });
  const [colormapReversed, setColormapReversed] = React.useState<boolean>(() => {
    try {
      return localStorage.getItem("synthoseis_colormap_reversed") === "true";
    } catch {
      return false;
    }
  });
  const [rangeChoice, setRangeChoice] = React.useState<RangeChoice>("auto");
  const [overlayPaths, setOverlayPaths] = React.useState<string[]>([]);
  const [voxel, setVoxel] = React.useState<Voxel | null>(null);
  const [graphDiv, setGraphDiv] = React.useState<HTMLElement | null>(null);
  const [exportError, setExportError] = React.useState<string | null>(null);

  const handleColormapChange = (value: string) => {
    setColormap(value);
    try {
      localStorage.setItem("synthoseis_colormap", value);
    } catch {
      /* ignore */
    }
  };
  const handleReversedChange = (value: boolean) => {
    setColormapReversed(value);
    try {
      localStorage.setItem("synthoseis_colormap_reversed", String(value));
    } catch {
      /* ignore */
    }
  };

  // Auto-select the requested (or first) volume once volumes are known.
  React.useEffect(() => {
    if (volumes.length > 0 && !selectedVolume) {
      const first = volumes.find((v) => v.store_path === initialStorePath) ?? volumes[0];
      setSelectedVolume(first);
      if (startAtCentre) setSliceIndex(Math.floor(first.shape[0] / 2));
    }
  }, [volumes, initialStorePath]);

  const axisMax = (vol: VolumeInfo | null, st: SliceType): number =>
    vol ? (st === "inline" ? vol.shape[0] : st === "crossline" ? vol.shape[1] : vol.shape[2]) - 1 : 0;

  // Clamp the index when the volume/slice type changes (keep the user's position otherwise).
  React.useEffect(() => {
    if (!selectedVolume) return;
    const max = axisMax(selectedVolume, sliceType);
    setSliceIndex((prev) => Math.min(prev, max));
  }, [selectedVolume, sliceType]);

  const overlayCandidates = React.useMemo(
    () =>
      selectedVolume
        ? volumes.filter((v) => isOverlayCandidate(v) && overlayCompatible(selectedVolume, v))
        : [],
    [volumes, selectedVolume]
  );

  const overlays: OverlaySpec[] = React.useMemo(
    () =>
      overlayCandidates
        .filter((v) => overlayPaths.includes(v.store_path))
        .map((v) => ({
          id: v.store_path,
          storeUrl: storeUrlFor(folderPath, v.store_path),
          variable: v.variable,
          label: shortName(v),
          color: OVERLAY_COLORS[overlayPaths.indexOf(v.store_path) % OVERLAY_COLORS.length],
        })),
    [overlayCandidates, overlayPaths, folderPath]
  );

  if (volumes.length === 0) {
    return <NonIdealState icon="layers" title="No volumes" description="This run has no zarr arrays to display." />;
  }

  const sliderMax = axisMax(selectedVolume, sliceType);
  const thirdTabLabel = selectedVolume?.dims[2] === "horizon" ? "Horizon slice" : "Timeslice";
  const sr = selectedVolume ? volumeSampleRate(selectedVolume, sampleRateMs) : sampleRateMs;
  const rangeMode: RangeMode =
    rangeChoice === "auto" ? defaultRangeMode(selectedVolume?.group ?? "") : rangeChoice;
  const canInspect = !!runId && selectedVolume?.dims[2] !== "horizon";

  async function handleExportPng() {
    if (!graphDiv || !selectedVolume) return;
    setExportError(null);
    try {
      await downloadPlotPng(
        graphDiv,
        `${runId ?? "run"}_${shortName(selectedVolume)}_${sliceType}_${sliceIndex}`
      );
    } catch (err) {
      setExportError(err instanceof Error ? err.message : String(err));
    }
  }

  function openInspectorAtCentre() {
    if (!selectedVolume) return;
    const [ni, nj, nk] = selectedVolume.shape;
    const mid = { i: Math.floor(ni / 2), j: Math.floor(nj / 2), k: Math.floor(nk / 2) };
    if (sliceType === "inline") mid.i = sliceIndex;
    else if (sliceType === "crossline") mid.j = sliceIndex;
    else mid.k = sliceIndex;
    setVoxel(mid);
  }

  return (
    <div>
      {/* Controls row */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-end", marginBottom: 12 }}>
        <div>
          <label className="bp5-label" style={{ marginBottom: 4 }}>
            Volume
          </label>
          <VolumeSelector
            volumes={volumes}
            selected={selectedVolume}
            onChange={(v) => {
              setSelectedVolume(v);
              setOverlayPaths([]);
            }}
          />
        </div>
        <div>
          <label className="bp5-label" style={{ marginBottom: 4 }}>
            Colormap
          </label>
          <ColormapSelector
            value={colormap}
            onChange={handleColormapChange}
            reversed={colormapReversed}
            onReverseChange={handleReversedChange}
          />
        </div>
        <div>
          <label className="bp5-label" style={{ marginBottom: 4 }} htmlFor="range-mode">
            Colour range
          </label>
          <HTMLSelect
            id="range-mode"
            value={rangeChoice}
            onChange={(e) => setRangeChoice(e.target.value as RangeChoice)}
            options={[
              { value: "auto", label: "Auto (±max for seismic, min–max otherwise)" },
              { value: "symmetric", label: "Symmetric ±max" },
              { value: "minmax", label: "Data min–max" },
            ]}
          />
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          <Tooltip content="Download the current slice view as PNG (2× resolution)">
            <Button icon="media" onClick={handleExportPng} disabled={!graphDiv}>
              Export PNG
            </Button>
          </Tooltip>
          {runId && (
            <Tooltip content="Download config, seed and realised parameters as JSON">
              <AnchorButton icon="download" href={exportParametersUrl(runId)} download>
                Parameters JSON
              </AnchorButton>
            </Tooltip>
          )}
        </div>
      </div>

      {exportError && (
        <Callout intent={Intent.DANGER} icon="error" style={{ marginBottom: 12 }} title="PNG export failed">
          {exportError}
        </Callout>
      )}

      {/* Overlays */}
      {overlayCandidates.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0 14px", alignItems: "center", marginBottom: 8 }}>
          <Tooltip content="Outline of non-zero voxels drawn on top of the slice">
            <span className="bp5-label" style={{ margin: 0, borderBottom: "1px dotted #738694" }}>
              Overlays:
            </span>
          </Tooltip>
          {overlayCandidates.map((v) => (
            <Checkbox
              key={v.store_path}
              inline
              style={{ margin: 0, fontSize: 12 }}
              label={shortName(v)}
              checked={overlayPaths.includes(v.store_path)}
              onChange={(e) => {
                const on = (e.target as HTMLInputElement).checked;
                setOverlayPaths((prev) =>
                  on ? [...prev, v.store_path] : prev.filter((p) => p !== v.store_path)
                );
              }}
            />
          ))}
        </div>
      )}

      {/* Slice-type tabs */}
      <div role="tablist" style={{ display: "flex", marginBottom: 12, borderBottom: "1px solid #394b59" }}>
        {(["inline", "crossline", "timeslice"] as const).map((st) => {
          const label = st === "timeslice" ? thirdTabLabel : st.charAt(0).toUpperCase() + st.slice(1);
          return (
            <button
              key={st}
              role="tab"
              aria-selected={sliceType === st}
              onClick={() => setSliceType(st)}
              style={{
                background: "none",
                border: "none",
                color: sliceType === st ? "#8abbff" : "#8a9ba8",
                borderBottom: sliceType === st ? "2px solid #8abbff" : "2px solid transparent",
                padding: "8px 16px",
                cursor: "pointer",
                fontFamily: "inherit",
                fontSize: 14,
              }}
            >
              {label}
            </button>
          );
        })}
      </div>

      {/* Slice index slider */}
      {selectedVolume && (
        <SliceSlider
          value={sliceIndex}
          max={sliderMax}
          sampleMs={sliceType === "timeslice" && selectedVolume.dims[2] === "time" ? sr : undefined}
          commitOnRelease={sliceType === "crossline"}
          onCommit={setSliceIndex}
        />
      )}

      <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
        <div style={{ flex: "1 1 600px", minWidth: 300 }}>
          {selectedVolume ? (
            <SliceViewer
              folderPath={folderPath}
              volume={selectedVolume}
              sliceType={sliceType}
              sliceIndex={sliceIndex}
              colormap={colormap}
              reversed={colormapReversed}
              rangeMode={rangeMode}
              sampleRateMs={sampleRateMs}
              overlays={overlays}
              marker={canInspect ? voxel : null}
              onVoxelClick={canInspect ? setVoxel : undefined}
              onGraphReady={setGraphDiv}
            />
          ) : (
            <NonIdealState icon="layers" title="Select a volume" />
          )}
          <p style={{ fontSize: 12, color: "#8a9ba8", margin: "4px 0 0" }}>
            {canInspect ? (
              <>
                Click the slice to inspect a point, or{" "}
                <a role="button" onClick={openInspectorAtCentre}>
                  inspect the slice centre
                </a>
                .
              </>
            ) : runId ? (
              "Point inspection works on inline/crossline/time volumes (not horizon maps)."
            ) : (
              "Point inspection needs a dashboard run record (open this run from the Runs page)."
            )}
          </p>
        </div>
        {(voxel && canInspect) || renderAside ? (
          <div style={{ flex: "0 0 360px", minWidth: 280, display: "flex", flexDirection: "column", gap: 12 }}>
            {voxel && canInspect && runId && (
              <InspectPanel
                runId={runId}
                voxel={voxel}
                sampleRateMs={sr}
                onVoxelChange={setVoxel}
                onClose={() => setVoxel(null)}
              />
            )}
            {renderAside?.(selectedVolume)}
          </div>
        ) : null}
      </div>
    </div>
  );
}
