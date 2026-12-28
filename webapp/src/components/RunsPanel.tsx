/**
 * RunsPanel — polls GET /api/runs every 5 seconds and displays a table.
 *
 * Status badges with exit codes; failed runs show their error (exception line
 * + expandable log tail) inline, never silently.  Two runs can be selected
 * for side-by-side comparison.
 */
import React from "react";
import {
  AnchorButton,
  Button,
  Callout,
  Checkbox,
  HTMLTable,
  Intent,
  NonIdealState,
  Spinner,
  Tag,
  Tooltip,
} from "@blueprintjs/core";
import { deleteRun, listRuns } from "../api/client";
import type { RunRecord } from "../types/simulation";
import { firstLine, lastLine, statusIntent } from "./status";
import { formatTimestamp as formatDate, runConfigOf, scrollToEnd } from "./format";

/** One-line error summary: the exception line of a traceback, else the first line. */
export function errorHeadline(tail: string | null | undefined): string | null {
  const last = lastLine(tail);
  if (last && /^[\w.]*(Error|Exception|Interrupt)\b/.test(last)) return last;
  return firstLine(tail);
}

export default function RunsPanel(): React.ReactElement {
  const [runs, setRuns] = React.useState<RunRecord[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [actionError, setActionError] = React.useState<string | null>(null);
  const [expanded, setExpanded] = React.useState<Record<string, boolean>>({});
  const [selected, setSelected] = React.useState<string[]>([]);

  const fetchRuns = React.useCallback(async () => {
    try {
      const data = await listRuns();
      setRuns(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  React.useEffect(() => {
    fetchRuns();
    const interval = setInterval(fetchRuns, 5000);
    return () => clearInterval(interval);
  }, [fetchRuns]);

  async function handleCancel(runId: string) {
    setActionError(null);
    try {
      await deleteRun(runId);
      await fetchRuns();
    } catch (err) {
      setActionError(`Failed to cancel run ${runId}: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  function toggleSelected(runId: string, on: boolean) {
    // Keep at most two (the most recent picks).
    setSelected((prev) => (on ? [...prev.filter((r) => r !== runId), runId].slice(-2) : prev.filter((r) => r !== runId)));
  }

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
        title="Could not load runs"
        description={error}
        action={<Button onClick={fetchRuns}>Retry</Button>}
      />
    );
  }

  if (runs.length === 0) {
    return (
      <NonIdealState
        icon="history"
        title="No simulation runs yet"
        description='Design a model and click "Generate" to start your first run.'
        action={
          <AnchorButton href="#/" intent={Intent.PRIMARY} icon="build">
            Design &amp; Generate
          </AnchorButton>
        }
      />
    );
  }

  return (
    <div style={{ padding: 24 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
        <h2 style={{ margin: 0 }}>Simulation Runs</h2>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <Tooltip content="Tick two runs in the table, then compare their parameters and slices">
            <AnchorButton
              icon="comparison"
              intent={selected.length === 2 ? Intent.PRIMARY : Intent.NONE}
              disabled={selected.length !== 2}
              href={
                selected.length === 2
                  ? `#/compare?a=${encodeURIComponent(selected[0])}&b=${encodeURIComponent(selected[1])}`
                  : undefined
              }
            >
              Compare selected ({selected.length}/2)
            </AnchorButton>
          </Tooltip>
          <Button icon="refresh" minimal onClick={fetchRuns}>
            Refresh
          </Button>
        </div>
      </div>

      {actionError && (
        <Callout intent={Intent.DANGER} icon="error" style={{ marginBottom: 12 }}>
          {actionError}
        </Callout>
      )}

      <HTMLTable striped style={{ width: "100%" }}>
        <thead>
          <tr>
            <th aria-label="Select for comparison" />
            <th>Run ID</th>
            <th>Status</th>
            <th>Started</th>
            <th>Ended</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => {
            const outputBasename = run.output_folder
              ? run.output_folder.split("/").pop() ?? run.output_folder
              : null;
            const failed = run.status === "FAILED";
            const headline = failed ? errorHeadline(run.error_tail) : null;
            const isOpen = !!expanded[run.run_id];
            const seed = runConfigOf(run).seed;
            return (
              <React.Fragment key={run.run_id}>
              <tr>
                <td>
                  <Checkbox
                    aria-label={`Select ${run.run_id} for comparison`}
                    style={{ margin: 0 }}
                    checked={selected.includes(run.run_id)}
                    onChange={(e) => toggleSelected(run.run_id, (e.target as HTMLInputElement).checked)}
                  />
                </td>
                <td>
                  <code style={{ fontSize: 12 }}>{run.run_id}</code>
                  {seed !== undefined && seed !== null && (
                    <div style={{ fontSize: 11, color: "#8a9ba8" }}>seed {String(seed)}</div>
                  )}
                </td>
                <td>
                  <div style={{ display: "flex", gap: 4, alignItems: "center", flexWrap: "wrap" }}>
                    <Tag
                      intent={statusIntent(run.status)}
                      minimal={run.status === "QUEUED"}
                    >
                      {run.status}
                    </Tag>
                    {run.exit_code !== null && run.exit_code !== undefined && (
                      <Tag minimal intent={run.exit_code === 0 ? Intent.NONE : Intent.DANGER}>
                        exit {run.exit_code}
                      </Tag>
                    )}
                  </div>
                  {failed && (
                    <div style={{ fontSize: 11, color: "#ff7373", marginTop: 4, maxWidth: 420, wordBreak: "break-word" }}>
                      {headline ?? "Failed (no error output was captured)"}
                      {run.error_tail && (
                        <Button
                          minimal
                          small
                          icon={isOpen ? "chevron-up" : "chevron-down"}
                          onClick={() => setExpanded((p) => ({ ...p, [run.run_id]: !isOpen }))}
                          style={{ marginLeft: 4 }}
                        >
                          {isOpen ? "Hide error log" : "Show error log"}
                        </Button>
                      )}
                    </div>
                  )}
                </td>
                <td>{formatDate(run.started_at)}</td>
                <td>{formatDate(run.ended_at)}</td>
                <td>
                  <div style={{ display: "flex", gap: 6 }}>
                    <AnchorButton
                      href={`#/runs/${run.run_id}/logs`}
                      icon="document"
                      small
                      minimal
                    >
                      View logs
                    </AnchorButton>

                    <AnchorButton
                      href={`#/runs/${encodeURIComponent(run.run_id)}/review`}
                      icon="clipboard"
                      small
                      minimal
                      intent={failed ? Intent.DANGER : Intent.NONE}
                    >
                      Review
                    </AnchorButton>

                    {run.status === "COMPLETE" && outputBasename && (
                      <AnchorButton
                        href={`#/run/${encodeURIComponent(outputBasename)}`}
                        icon="eye-open"
                        intent={Intent.SUCCESS}
                        small
                        minimal
                      >
                        Open in viewer
                      </AnchorButton>
                    )}

                    {run.status === "RUNNING" && (
                      <Button
                        icon="stop"
                        intent={Intent.DANGER}
                        small
                        minimal
                        onClick={() => handleCancel(run.run_id)}
                      >
                        Cancel
                      </Button>
                    )}
                  </div>
                </td>
              </tr>
              {failed && isOpen && run.error_tail && (
                <tr>
                  <td colSpan={6}>
                    <pre
                      aria-label={`Error log for ${run.run_id}`} ref={scrollToEnd}
                      style={{ maxHeight: 240, overflow: "auto", fontSize: 11, whiteSpace: "pre-wrap", margin: 0 }}
                    >
                      {run.error_tail}
                    </pre>
                  </td>
                </tr>
              )}
              </React.Fragment>
            );
          })}
        </tbody>
      </HTMLTable>
    </div>
  );
}
