/**
 * RunCompare — two runs side by side (GET /api/compare).
 *
 * Parameter diff (changed only, or every parameter), realised-parameter diff,
 * and the same slice of the same array from both runs, read client-side from
 * zarr with an optional shared colour range.  Problems reported by the API
 * (missing arrays, differing shapes, index out of range) are shown verbatim.
 */
import React from "react";
import {
  Button,
  Callout,
  Card,
  Elevation,
  FormGroup,
  HTMLSelect,
  HTMLTable,
  Intent,
  NonIdealState,
  Spinner,
  Switch,
  Tag,
  Tooltip,
} from "@blueprintjs/core";
import { fetchCompare, listRuns } from "../api/client";
import type { CompareResponse, CompareSide, FlatDiff } from "../types/review";
import type { RunRecord } from "../types/simulation";
import { absoluteUrl, sliceTypeForAxis, useSliceAt } from "../hooks/zarrSlice";
import type { SliceState } from "../hooks/zarrSlice";
import SliceHeatmap from "./SliceHeatmap";
import ColormapSelector from "./ColormapSelector";
import { sliceRange, unionRange } from "./sliceUtils";
import type { RangeMode } from "./sliceUtils";
import { formatParam, runConfigOf } from "./format";

/** Flatten nested objects to dotted keys (lists stay whole), like the API does. */
export function flattenConfig(obj: Record<string, unknown>, prefix = ""): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj ?? {})) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v)) Object.assign(out, flattenConfig(v as Record<string, unknown>, key));
    else out[key] = v;
  }
  return out;
}

interface DiffRow {
  key: string;
  a: unknown;
  b: unknown;
  kind: "changed" | "only_a" | "only_b" | "same";
}

const MISSING = Symbol("missing");

export function diffRows(diff: FlatDiff): DiffRow[] {
  return [
    ...diff.changed.map((d) => ({ key: d.key, a: d.a, b: d.b, kind: "changed" as const })),
    ...diff.only_a.map((d) => ({ key: d.key, a: d.value, b: MISSING, kind: "only_a" as const })),
    ...diff.only_b.map((d) => ({ key: d.key, a: MISSING, b: d.value, kind: "only_b" as const })),
  ];
}

/** Every parameter of both configs; rows the API reported as different keep their kind. */
export function allRows(
  diff: FlatDiff,
  cfgA: Record<string, unknown>,
  cfgB: Record<string, unknown>,
  ignored: string[]
): DiffRow[] {
  const changed = new Map(diffRows(diff).map((r) => [r.key, r]));
  const fa = flattenConfig(cfgA);
  const fb = flattenConfig(cfgB);
  const keys = Array.from(new Set([...Object.keys(fa), ...Object.keys(fb), ...changed.keys()]))
    .filter((k) => !ignored.includes(k))
    .sort();
  const rows = keys.map(
    (k) => changed.get(k) ?? { key: k, a: k in fa ? fa[k] : MISSING, b: k in fb ? fb[k] : MISSING, kind: "same" as const }
  );
  // Differences first, then the rest alphabetically.
  return [...rows.filter((r) => r.kind !== "same"), ...rows.filter((r) => r.kind === "same")];
}

function cell(v: unknown): React.ReactNode {
  return v === MISSING ? <span style={{ color: "#738694", fontStyle: "italic" }}>not set</span> : formatParam(v);
}

const KIND_TAG: Record<DiffRow["kind"], React.ReactNode> = {
  changed: <Tag minimal intent={Intent.WARNING}>changed</Tag>,
  only_a: <Tag minimal intent={Intent.PRIMARY}>only A</Tag>,
  only_b: <Tag minimal intent={Intent.PRIMARY}>only B</Tag>,
  same: null,
};

function DiffTable({ rows, empty, label }: { rows: DiffRow[]; empty: string; label: string }) {
  if (rows.length === 0) return <p style={{ fontStyle: "italic", color: "#a7b6c2" }}>{empty}</p>;
  return (
    <HTMLTable compact striped style={{ width: "100%", fontSize: 12 }} aria-label={label}>
      <thead>
        <tr>
          <th>Parameter</th>
          <th>Run A</th>
          <th>Run B</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.key} style={r.kind !== "same" ? { background: "rgba(200,118,25,0.12)" } : undefined}>
            <td>
              <code>{r.key}</code>
            </td>
            <td>{cell(r.a)}</td>
            <td>{cell(r.b)}</td>
            <td>{KIND_TAG[r.kind]}</td>
          </tr>
        ))}
      </tbody>
    </HTMLTable>
  );
}

function sideUrl(side: CompareSide | undefined): string | null {
  return side && side.available ? absoluteUrl(side.url) : null;
}

function SidePlot({
  label,
  side,
  state,
  ...rest
}: {
  label: string;
  side: CompareSide | undefined;
  state: SliceState;
} & Omit<React.ComponentProps<typeof SliceHeatmap>, "data" | "shape" | "dims">) {
  if (side && !side.available) {
    return <NonIdealState icon="disable" title={`${label}: not available`} description={side.reason} />;
  }
  if (state.loading || !side) {
    return (
      <div style={{ display: "flex", justifyContent: "center", alignItems: "center", minHeight: 300 }}>
        <Spinner />
      </div>
    );
  }
  if (state.error || !state.data || !state.shape) {
    return (
      <NonIdealState
        icon="error"
        title={`${label}: could not load slice`}
        description={state.error ?? "No data (index outside this run's array?)"}
      />
    );
  }
  return <SliceHeatmap data={state.data} shape={state.shape} dims={side.dims} title={label} {...rest} height={420} />;
}

interface RunCompareProps {
  initialA?: string;
  initialB?: string;
}

export default function RunCompare({ initialA = "", initialB = "" }: RunCompareProps): React.ReactElement {
  const [runs, setRuns] = React.useState<RunRecord[] | null>(null);
  const [runsError, setRunsError] = React.useState<string | null>(null);
  const [runA, setRunA] = React.useState(initialA);
  const [runB, setRunB] = React.useState(initialB);
  const [base, setBase] = React.useState<CompareResponse | null>(null);
  const [baseError, setBaseError] = React.useState<string | null>(null);
  const [baseLoading, setBaseLoading] = React.useState(false);
  const [showAll, setShowAll] = React.useState(false);

  const [arrayKey, setArrayKey] = React.useState<string>("");
  const [axis, setAxis] = React.useState("inline");
  const [index, setIndex] = React.useState(0);
  const [indexDraft, setIndexDraft] = React.useState(0);
  const [sliceMeta, setSliceMeta] = React.useState<CompareResponse["slice"]>(null);
  const [sliceError, setSliceError] = React.useState<string | null>(null);
  const [sharedRange, setSharedRange] = React.useState(true);
  const [colormap, setColormap] = React.useState<string>(() => {
    try {
      return localStorage.getItem("synthoseis_colormap") ?? "seismics";
    } catch {
      return "seismics";
    }
  });
  const [reversed, setReversed] = React.useState(false);

  React.useEffect(() => {
    listRuns()
      .then(setRuns)
      .catch((err) => setRunsError(err instanceof Error ? err.message : String(err)));
  }, []);

  // Keep the URL shareable without triggering a re-route.
  React.useEffect(() => {
    if (!runA && !runB) return;
    const q = new URLSearchParams();
    if (runA) q.set("a", runA);
    if (runB) q.set("b", runB);
    try {
      window.history.replaceState(null, "", `#/compare?${q.toString()}`);
    } catch {
      /* ignore */
    }
  }, [runA, runB]);

  const ready = !!runA && !!runB && runA !== runB;

  // Base comparison: parameter diff + array list.
  React.useEffect(() => {
    if (!ready) {
      setBase(null);
      return;
    }
    let cancelled = false;
    setBaseLoading(true);
    setBaseError(null);
    fetchCompare(runA, runB)
      .then((r) => {
        if (cancelled) return;
        setBase(r);
        const both = r.arrays.filter((a) => a.in_a && a.in_b && (a.shape_a?.length ?? 0) === 3);
        const stack = /^seismic\/seismicCubes_cumsum__(\d+)_degrees\.zarr$/;
        const angle = (k: string) => Number(stack.exec(k)?.[1] ?? Infinity);
        const pick =
          [...both].filter((a) => a.aligned && stack.test(a.key)).sort((x, y) => angle(x.key) - angle(y.key))[0] ??
          both.find((a) => a.aligned && a.key.startsWith("seismic/")) ??
          both.find((a) => a.aligned) ??
          both[0];
        setArrayKey((prev) => (prev && r.arrays.some((a) => a.key === prev) ? prev : pick?.key ?? ""));
      })
      .catch((err) => {
        if (cancelled) return;
        setBase(null);
        setBaseError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setBaseLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runA, runB, ready]);

  const arrayInfo = base?.arrays.find((a) => a.key === arrayKey);
  const refShape = arrayInfo?.shape_a ?? arrayInfo?.shape_b ?? null;

  // Reset axis/index to the middle of the cube when the array changes.
  React.useEffect(() => {
    if (!refShape) return;
    const mid = Math.floor(refShape[0] / 2);
    setAxis("inline");
    setIndex(mid);
    setIndexDraft(mid);
  }, [arrayKey, refShape?.join()]);

  // Slice metadata (urls, dims, problems) for the chosen array/axis/index.
  React.useEffect(() => {
    if (!ready || !arrayKey) {
      setSliceMeta(null);
      return;
    }
    let cancelled = false;
    setSliceError(null);
    fetchCompare(runA, runB, { array: arrayKey, axis, index })
      .then((r) => {
        if (!cancelled) setSliceMeta(r.slice);
      })
      .catch((err) => {
        if (cancelled) return;
        setSliceMeta(null);
        setSliceError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [runA, runB, ready, arrayKey, axis, index]);

  const dims = sliceMeta
    ? sliceMeta.a.available
      ? sliceMeta.a.dims
      : sliceMeta.b.available
        ? sliceMeta.b.dims
        : []
    : [];
  const axisPos = Math.max(0, dims.indexOf(axis));
  const sliceType = sliceTypeForAxis(axisPos);
  const sizes = [arrayInfo?.shape_a, arrayInfo?.shape_b]
    .filter((s): s is number[] => !!s)
    .map((s) => s[axisPos]);
  const indexMax = sizes.length ? Math.min(...sizes) - 1 : 0;

  const stA = useSliceAt(sideUrl(sliceMeta?.a), sliceMeta?.a.available ? sliceMeta.a.variable : "", sliceType, index);
  const stB = useSliceAt(sideUrl(sliceMeta?.b), sliceMeta?.b.available ? sliceMeta.b.variable : "", sliceType, index);

  const rangeMode: RangeMode = arrayKey.startsWith("seismic/") && !/qc_volume/.test(arrayKey) ? "symmetric" : "minmax";
  const ranges = [stA, stB].filter((s) => s.data).map((s) => sliceRange(s.data!, rangeMode));
  const shared = sharedRange ? unionRange(ranges) : undefined;
  const sampleRate = (side: CompareSide | undefined): number | undefined => {
    if (!side || !side.available) return undefined;
    const sr = Number(side.attrs?.sample_rate_ms);
    if (isFinite(sr) && sr > 0) return sr;
    const run = runs?.find((r) => r.run_id === (side === sliceMeta?.a ? runA : runB));
    const digi = Number(runConfigOf(run).digi);
    return isFinite(digi) && digi > 0 ? digi : undefined;
  };

  const runOptions = [
    { value: "", label: "Select a run…" },
    ...(runs ?? []).map((r) => ({ value: r.run_id, label: `${r.run_id} · ${r.status}` })),
  ];
  const cfgA = runConfigOf(runs?.find((r) => r.run_id === runA));
  const cfgB = runConfigOf(runs?.find((r) => r.run_id === runB));
  const paramRows = base
    ? showAll
      ? allRows(base.parameter_diff, cfgA, cfgB, base.ignored_keys)
      : diffRows(base.parameter_diff)
    : [];
  const pd = base?.parameter_diff;

  return (
    <div style={{ padding: 24, maxWidth: 1500, margin: "0 auto" }}>
      <h2 style={{ marginTop: 0 }}>Compare runs</h2>

      {runsError && (
        <Callout intent={Intent.DANGER} icon="error" title="Could not load runs" style={{ marginBottom: 12 }}>
          {runsError}
        </Callout>
      )}

      <div style={{ display: "flex", gap: 16, alignItems: "flex-end", flexWrap: "wrap", marginBottom: 16 }}>
        <FormGroup label="Run A" labelFor="run-a" style={{ margin: 0 }}>
          <HTMLSelect id="run-a" value={runA} onChange={(e) => setRunA(e.target.value)} options={runOptions} />
        </FormGroup>
        <Tooltip content="Swap A and B">
          <Button
            icon="swap-horizontal"
            aria-label="Swap runs"
            onClick={() => {
              setRunA(runB);
              setRunB(runA);
            }}
          />
        </Tooltip>
        <FormGroup label="Run B" labelFor="run-b" style={{ margin: 0 }}>
          <HTMLSelect id="run-b" value={runB} onChange={(e) => setRunB(e.target.value)} options={runOptions} />
        </FormGroup>
        {base && (
          <div style={{ display: "flex", gap: 6 }}>
            <Tag minimal>A seed {base.run_a.seed ?? "unknown"}</Tag>
            <Tag minimal>B seed {base.run_b.seed ?? "unknown"}</Tag>
          </div>
        )}
      </div>

      {!ready && (
        <NonIdealState
          icon="comparison"
          title="Pick two different runs"
          description={runA && runA === runB ? "Run A and run B are the same run." : "Choose run A and run B above."}
        />
      )}
      {ready && baseLoading && <Spinner />}
      {ready && baseError && (
        <Callout intent={Intent.DANGER} icon="error" title="Comparison failed">
          {baseError}
        </Callout>
      )}

      {ready && base && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))", gap: 16, marginBottom: 16 }}>
            <Card elevation={Elevation.ONE}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <h4 className="bp5-heading" style={{ margin: 0 }}>
                  Launch parameters
                </h4>
                <Switch
                  label="Show all parameters"
                  checked={showAll}
                  onChange={(e) => setShowAll((e.target as HTMLInputElement).checked)}
                  style={{ margin: 0 }}
                />
              </div>
              <p style={{ fontSize: 12, color: "#a7b6c2" }}>
                {pd!.changed.length} changed · {pd!.unchanged_count} unchanged · {pd!.only_a.length} only in A ·{" "}
                {pd!.only_b.length} only in B. Ignored: {base.ignored_keys.join(", ")}.
              </p>
              <DiffTable rows={paramRows} empty="The launch parameters are identical." label="Parameter differences" />
            </Card>
            <Card elevation={Elevation.ONE}>
              <h4 className="bp5-heading" style={{ marginTop: 0 }}>
                Realised parameters (drawn during the run)
              </h4>
              <DiffTable
                rows={diffRows(base.realised_diff)}
                empty={`No differences (${base.realised_diff.unchanged_count} identical).`}
                label="Realised differences"
              />
            </Card>
          </div>

          <Card elevation={Elevation.ONE}>
            <h4 className="bp5-heading" style={{ marginTop: 0 }}>
              Same slice, side by side
            </h4>
            {base.arrays.length === 0 ? (
              <NonIdealState icon="disable" title="Neither run has output arrays" />
            ) : (
              <>
                <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-end", marginBottom: 12 }}>
                  <FormGroup label="Array" labelFor="cmp-array" style={{ margin: 0 }}>
                    <HTMLSelect
                      id="cmp-array"
                      value={arrayKey}
                      onChange={(e) => setArrayKey(e.target.value)}
                      options={base.arrays
                        .filter((a) => (a.shape_a ?? a.shape_b ?? []).length === 3)
                        .map((a) => ({
                          value: a.key,
                          label: `${a.key}${a.in_a && a.in_b ? (a.aligned ? "" : " (shapes differ)") : a.in_a ? " (only A)" : " (only B)"}`,
                        }))}
                    />
                  </FormGroup>
                  <FormGroup label="Slice axis" labelFor="cmp-axis" style={{ margin: 0 }}>
                    <HTMLSelect
                      id="cmp-axis"
                      value={axis}
                      onChange={(e) => {
                        const ax = e.target.value;
                        const pos = Math.max(0, dims.indexOf(ax));
                        const mid = refShape ? Math.floor(refShape[pos] / 2) : 0;
                        setAxis(ax);
                        setIndex(mid);
                        setIndexDraft(mid);
                      }}
                      options={(dims.length ? dims : ["inline", "crossline", "time"]).map((d) => ({ value: d, label: d }))}
                    />
                  </FormGroup>
                  <FormGroup label={`Index: ${indexDraft} / ${indexMax}`} labelFor="cmp-index" style={{ margin: 0, minWidth: 260 }}>
                    <input
                      id="cmp-index"
                      type="range"
                      aria-label="Comparison slice index"
                      min={0}
                      max={Math.max(0, indexMax)}
                      value={indexDraft}
                      onChange={(e) => setIndexDraft(Number(e.target.value))}
                      onMouseUp={(e) => setIndex(Number((e.target as HTMLInputElement).value))}
                      onTouchEnd={(e) => setIndex(Number((e.target as HTMLInputElement).value))}
                      onKeyUp={(e) => setIndex(Number((e.target as HTMLInputElement).value))}
                      style={{ width: "100%" }}
                    />
                  </FormGroup>
                  <div>
                    <label className="bp5-label" style={{ marginBottom: 4 }}>
                      Colormap
                    </label>
                    <ColormapSelector value={colormap} onChange={setColormap} reversed={reversed} onReverseChange={setReversed} />
                  </div>
                  <Tooltip content="Use one colour scale for both slices so amplitudes are directly comparable">
                    <Switch
                      label="Shared colour range"
                      checked={sharedRange}
                      onChange={(e) => setSharedRange((e.target as HTMLInputElement).checked)}
                      style={{ margin: 0 }}
                    />
                  </Tooltip>
                </div>

                {sliceError && (
                  <Callout intent={Intent.DANGER} icon="error" title="Slice request rejected" style={{ marginBottom: 12 }}>
                    {sliceError}
                  </Callout>
                )}
                {sliceMeta && sliceMeta.problems.length > 0 && (
                  <Callout intent={Intent.WARNING} icon="warning-sign" title="Slices are not fully aligned" style={{ marginBottom: 12 }}>
                    <ul style={{ margin: 0, paddingLeft: 18 }}>
                      {sliceMeta.problems.map((p) => (
                        <li key={p}>{p}</li>
                      ))}
                    </ul>
                  </Callout>
                )}

                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(420px, 1fr))", gap: 16 }}>
                  {(["a", "b"] as const).map((tag) => (
                    <div key={tag} data-testid={`compare-side-${tag}`}>
                      <SidePlot
                        label={`${tag.toUpperCase()}: ${tag === "a" ? runA : runB}`}
                        side={sliceMeta?.[tag]}
                        state={tag === "a" ? stA : stB}
                        sliceType={sliceType}
                        sliceIndex={index}
                        colormap={colormap}
                        reversed={reversed}
                        rangeMode={rangeMode}
                        zRange={shared}
                        sampleRateMs={sampleRate(sliceMeta?.[tag])}
                        colorbarTitle={sliceMeta?.[tag]?.available ? (sliceMeta[tag] as { variable: string }).variable : undefined}
                      />
                    </div>
                  ))}
                </div>
              </>
            )}
          </Card>
        </>
      )}
    </div>
  );
}
