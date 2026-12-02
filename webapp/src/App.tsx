import React from "react";
import {
  Alignment,
  AnchorButton,
  Navbar,
  NavbarDivider,
  NavbarGroup,
  NavbarHeading,
} from "@blueprintjs/core";
import ProjectDashboard from "./components/ProjectDashboard";
import RunViewer from "./components/RunViewer";
import LaunchPanel from "./components/LaunchPanel";
import RunsPanel from "./components/RunsPanel";
import LogViewer from "./components/LogViewer";
import RunReview from "./components/RunReview";
import RunCompare from "./components/RunCompare";
import PreviewPanel from "./components/PreviewPanel";

/**
 * Hash-based router:
 *   #/                       → ProjectDashboard
 *   #/run/:folderId          → RunViewer
 *   #/launch                 → LaunchPanel (configure + launch)
 *   #/preview                → PreviewPanel (physics + geometry preview)
 *   #/runs                   → RunsPanel
 *   #/runs/:runId/logs       → LogViewer
 *   #/runs/:runId/review     → RunReview
 *   #/compare[?a=&b=]        → RunCompare
 */
function App(): React.ReactElement {
  const [hash, setHash] = React.useState(window.location.hash);

  React.useEffect(() => {
    const handler = () => setHash(window.location.hash);
    window.addEventListener("hashchange", handler);
    return () => window.removeEventListener("hashchange", handler);
  }, []);

  // Parse #/runs/:runId/logs
  const logsMatch = hash.match(/^#\/runs\/([^/]+)\/logs$/);
  // Parse #/runs/:runId/review
  const reviewMatch = hash.match(/^#\/runs\/([^/]+)\/review$/);
  // Parse #/compare?a=..&b=..
  const compareMatch = hash.match(/^#\/compare(?:\?(.*))?$/);
  // Parse #/run/:folderId (original viewer route)
  const runMatch = hash.match(/^#\/run\/(.+)$/);

  function renderContent(): React.ReactElement {
    if (logsMatch) {
      const runId = decodeURIComponent(logsMatch[1]);
      return <LogViewer runId={runId} />;
    }
    if (reviewMatch) {
      return <RunReview runId={decodeURIComponent(reviewMatch[1])} />;
    }
    if (compareMatch) {
      const q = new URLSearchParams(compareMatch[1] ?? "");
      return <RunCompare initialA={q.get("a") ?? ""} initialB={q.get("b") ?? ""} />;
    }
    if (hash === "#/preview") {
      return <PreviewPanel />;
    }
    if (hash === "#/launch") {
      return <LaunchPanel />;
    }
    if (hash === "#/runs") {
      return <RunsPanel />;
    }
    if (runMatch) {
      const folderId = decodeURIComponent(runMatch[1]);
      return <RunViewer folderId={folderId} />;
    }
    // Default
    return <ProjectDashboard />;
  }

  return (
    <>
      <Navbar>
        <NavbarGroup align={Alignment.LEFT}>
          <NavbarHeading>Synthoseis</NavbarHeading>
          <NavbarDivider />
        </NavbarGroup>
        <NavbarGroup align={Alignment.RIGHT}>
          <AnchorButton href="#/" minimal icon="eye-open">
            Viewer
          </AnchorButton>
          <AnchorButton href="#/runs" minimal icon="history">
            Runs
          </AnchorButton>
          <AnchorButton href="#/compare" minimal icon="comparison">
            Compare
          </AnchorButton>
          <AnchorButton href="#/preview" minimal icon="predictive-analysis">
            Preview
          </AnchorButton>
          <AnchorButton href="#/launch" minimal icon="settings">
            Configure &amp; Launch
          </AnchorButton>
        </NavbarGroup>
      </Navbar>

      {renderContent()}
    </>
  );
}

export default App;
