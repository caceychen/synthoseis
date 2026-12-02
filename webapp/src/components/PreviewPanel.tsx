/**
 * PreviewPanel — the "Preview" tab.
 *
 *  1. Physics: RPM depth trends, AVO crossplot with reference classes, wavelet.
 *  2. Model preview: 3-D geometry (background job) OR wedge gather.  The two
 *     model types are mutually exclusive (BL-4): a radio-style segmented
 *     control plus an "Active preview model" indicator.
 *
 * Defaults (RPM, angles, sample interval) come from the Configure tab draft.
 */
import React from "react";
import {
  Callout,
  Card,
  Elevation,
  FormGroup,
  HTMLSelect,
  InputGroup,
  Intent,
  NumericInput,
  SegmentedControl,
  Tag,
} from "@blueprintjs/core";
import { fetchModels } from "../api/client";
import PhysicsPreview from "./PhysicsPreview";
import type { PhysicsInputs } from "./PhysicsPreview";
import WedgePreview from "./WedgePreview";
import GeometryPreview from "./GeometryPreview";
import { loadConfigDraft } from "./configDraft";

export type ModelType = "geometry" | "wedge";

export const MODEL_LABEL: Record<ModelType, string> = {
  geometry: "3-D geometry",
  wedge: "Wedge",
};

/** Parse "7, 15 24" into [7, 15, 24]; returns an error for invalid entries. */
export function parseAngles(text: string): { angles: number[]; error: string | null } {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  const angles: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!isFinite(n) || n < 0 || n > 89) return { angles: [], error: `"${p}" is not an angle between 0 and 89°` };
    angles.push(n);
  }
  if (angles.length === 0) return { angles, error: "Enter at least one incident angle" };
  return { angles, error: null };
}

export default function PreviewPanel(): React.ReactElement {
  const draft = React.useMemo(() => loadConfigDraft(), []);
  const [models, setModels] = React.useState<string[]>([]);
  const [modelsError, setModelsError] = React.useState<string | null>(null);
  const [rpm, setRpm] = React.useState<string>(draft?.project ?? "example");
  const [depthM, setDepthM] = React.useState(2000);
  const [zMax, setZMax] = React.useState(5000);
  const [anglesText, setAnglesText] = React.useState((draft?.incident_angles ?? [7, 15, 24]).join(", "));
  const [peakHz, setPeakHz] = React.useState(30);
  const [digi, setDigi] = React.useState<number>(draft?.digi ?? 4);
  const [modelType, setModelType] = React.useState<ModelType>("geometry");

  React.useEffect(() => {
    fetchModels()
      .then((ms) => {
        setModels(ms);
        if (ms.length > 0 && !ms.includes(rpm)) setRpm(ms[0]);
      })
      .catch((err) => setModelsError(err instanceof Error ? err.message : String(err)));
  }, []);

  const { angles, error: anglesError } = parseAngles(anglesText);
  const inputs: PhysicsInputs = React.useMemo(
    () => ({ rpm, depthM, angles, zMax, peakHz, digi }),
    [rpm, depthM, anglesText, zMax, peakHz, digi]
  );

  return (
    <div style={{ padding: 24, maxWidth: 1500, margin: "0 auto" }}>
      <h2 style={{ marginTop: 0 }}>Preview</h2>
      <p style={{ color: "#a7b6c2", marginTop: -8 }}>
        Check the rock physics, wavelet and model geometry before launching a full run.
        {draft ? " Defaults are taken from the Configure tab." : ""}
      </p>

      <Card elevation={Elevation.ONE} style={{ marginBottom: 16 }}>
        <h4 className="bp5-heading" style={{ marginTop: 0 }}>
          Physics
        </h4>
        {modelsError && (
          <Callout intent={Intent.DANGER} icon="error" title="Could not load rock-physics models" style={{ marginBottom: 8 }}>
            {modelsError}
          </Callout>
        )}
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-start", marginBottom: 8 }}>
          <FormGroup label="Rock-physics model" labelFor="preview-rpm" style={{ margin: 0 }}>
            <HTMLSelect
              id="preview-rpm"
              value={rpm}
              onChange={(e) => setRpm(e.target.value)}
              options={models.length ? models : [rpm]}
            />
          </FormGroup>
          <FormGroup label="AVO / wedge depth" labelInfo="(m)" style={{ margin: 0 }}>
            <NumericInput aria-label="AVO depth (m)" value={depthM} min={0} max={20000} stepSize={100} majorStepSize={1000} onValueChange={(v) => isFinite(v) && setDepthM(v)} style={{ width: 100 }} />
          </FormGroup>
          <FormGroup label="Trend max depth" labelInfo="(m)" style={{ margin: 0 }}>
            <NumericInput aria-label="Trend max depth (m)" value={zMax} min={100} max={20000} stepSize={500} majorStepSize={5000} onValueChange={(v) => isFinite(v) && v > 0 && setZMax(v)} style={{ width: 100 }} />
          </FormGroup>
          <FormGroup
            label="Incident angles"
            labelInfo="(°)"
            labelFor="preview-angles"
            intent={anglesError ? Intent.DANGER : Intent.NONE}
            helperText={anglesError ?? undefined}
            style={{ margin: 0 }}
          >
            <InputGroup
              id="preview-angles"
              value={anglesText}
              onChange={(e) => setAnglesText(e.target.value)}
              intent={anglesError ? Intent.DANGER : Intent.NONE}
              style={{ width: 140 }}
            />
          </FormGroup>
          <FormGroup label="Wavelet peak" labelInfo="(Hz)" style={{ margin: 0 }}>
            <NumericInput aria-label="Wavelet peak (Hz)" value={peakHz} min={1} max={200} onValueChange={(v) => isFinite(v) && v > 0 && setPeakHz(v)} style={{ width: 80 }} />
          </FormGroup>
          <FormGroup label="Sample interval" labelInfo="(ms)" style={{ margin: 0 }}>
            <NumericInput aria-label="Sample interval (ms)" value={digi} min={1} max={16} onValueChange={(v) => isFinite(v) && v > 0 && setDigi(v)} style={{ width: 70 }} />
          </FormGroup>
        </div>
        <PhysicsPreview inputs={inputs} />
      </Card>

      <Card elevation={Elevation.ONE}>
        <div style={{ display: "flex", gap: 16, alignItems: "center", flexWrap: "wrap", marginBottom: 12 }}>
          <h4 className="bp5-heading" style={{ margin: 0 }}>
            Model preview
          </h4>
          <SegmentedControl
            aria-label="Preview model type"
            intent={Intent.PRIMARY}
            options={[
              { label: MODEL_LABEL.geometry, value: "geometry", icon: "cube" },
              { label: MODEL_LABEL.wedge, value: "wedge", icon: "chart" },
            ]}
            value={modelType}
            onValueChange={(v) => setModelType(v as ModelType)}
          />
          <Tag large intent={Intent.SUCCESS} icon="tick-circle" aria-label="Active preview model">
            Active preview model: {MODEL_LABEL[modelType]}
          </Tag>
        </div>
        {/* Geometry stays mounted while hidden so a running job keeps being polled. */}
        <div hidden={modelType !== "geometry"} data-testid="geometry-preview-section">
          <GeometryPreview />
        </div>
        {modelType === "wedge" && <WedgePreview inputs={inputs} />}
      </Card>
    </div>
  );
}
