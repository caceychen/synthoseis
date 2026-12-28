import React from "react";
import { AnchorButton, Card, Elevation, NonIdealState, Spinner, Button } from "@blueprintjs/core";
import useManifest from "../hooks/useManifest";
import type { ManifestEntry } from "../types/manifest";
import SliceExplorer from "./SliceExplorer";
import MetadataPanel from "./MetadataPanel";
import GatherViewer, { isGather } from "./GatherViewer";

interface RunViewerProps {
  folderId: string;
}

export default function RunViewer({ folderId }: RunViewerProps): React.ReactElement {
  // Re-use the project folder the user last loaded in ProjectDashboard so the
  // manifest fetch is scoped to the same folder (avoids a DB-only fallback).
  const projectFolder = React.useMemo(() => {
    try {
      return localStorage.getItem("synthoseis_project_folder") || null;
    } catch {
      return null;
    }
  }, []);
  const { data: manifest, loading, error } = useManifest(projectFolder);

  const entry: ManifestEntry | undefined = React.useMemo(() => {
    if (!manifest) return undefined;
    // Match by exact folder name first, then by run_id suffix (handles legacy
    // DB rows where output_folder was stored as the project root instead of
    // the seismic__ subfolder).
    return (
      manifest.find((e) => e.folder === folderId) ??
      manifest.find((e) => e.run_id && folderId.endsWith(e.run_id))
    );
  }, [manifest, folderId]);

  // Build the absolute folder path used for slice serving.
  // Guard: if projectFolder already ends with the run folder name (user entered
  // the run subfolder directly instead of the parent), don't double it.
  const runFolderPath = React.useMemo(() => {
    if (!entry) return "";
    if (!projectFolder) return entry.folder;
    const suffix = "/" + entry.folder;
    return projectFolder.endsWith(suffix) ? projectFolder : projectFolder + suffix;
  }, [projectFolder, entry]);

  if (loading) {
    return (
      <div style={{ display: "flex", justifyContent: "center", marginTop: 80 }}>
        <Spinner />
      </div>
    );
  }

  if (error) {
    return (
      <NonIdealState
        icon="error"
        title="Could not load manifest.json"
        description={error}
      />
    );
  }

  if (!entry) {
    return (
      <NonIdealState
        icon="search"
        title="Run not found"
        description={`No run with folder "${folderId}" found in the manifest.`}
      />
    );
  }

  return (
    <div style={{ padding: 24 }}>
      <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
        <Button
          icon="arrow-left"
          minimal
          onClick={() => {
            window.location.hash = "#/results";
          }}
        >
          All Runs
        </Button>
        <AnchorButton
          icon="clipboard"
          minimal
          href={`#/runs/${encodeURIComponent(entry.run_id)}/review`}
          title="Config, seed, parameters, QC plots and errors on one page"
        >
          Review page
        </AnchorButton>
      </div>

      <h2 className="bp5-heading" style={{ marginBottom: 4 }}>
        {entry.run_id}
      </h2>
      <p style={{ color: "#8a9ba8", marginBottom: 16 }}>
        {entry.folder} &nbsp;·&nbsp; {entry.datestamp}
      </p>

      <SliceExplorer
        folderPath={runFolderPath}
        volumes={entry.volumes.filter((v) => v.shape.length === 3)}
        runId={entry.run_id}
        renderAside={(selected) => <MetadataPanel entry={entry} selectedVolume={selected} />}
      />

      {entry.volumes.filter(isGather).map((g) => (
        <Card key={g.store_path} elevation={Elevation.ONE} style={{ marginTop: 16 }} aria-label="Pre-stack angle gather">
          <h4 className="bp5-heading">Pre-stack angle gather</h4>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
            <div style={{ flex: "1 1 600px", minWidth: 300 }}>
              <GatherViewer folderPath={runFolderPath} volume={g} />
            </div>
            <div style={{ flex: "0 0 360px", minWidth: 280 }}>
              <MetadataPanel entry={entry} selectedVolume={g} />
            </div>
          </div>
        </Card>
      ))}
    </div>
  );
}
