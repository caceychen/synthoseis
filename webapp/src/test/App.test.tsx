/**
 * Tests for App.tsx — hash-based router.
 *
 * Every child component is replaced with a lightweight stub so this file
 * only tests routing logic, not component implementation.
 */
import React from "react";
import { render, screen, act } from "@testing-library/react";
import { vi, describe, it, expect, beforeEach, afterEach } from "vitest";

// Stub every routed component — must be declared before importing App.
vi.mock("../components/ProjectDashboard", () => ({
  default: () => <div data-testid="project-dashboard" />,
}));
vi.mock("../components/RunViewer", () => ({
  default: ({ folderId }: { folderId: string }) => (
    <div data-testid="run-viewer" data-folder-id={folderId} />
  ),
}));
vi.mock("../components/DesignPanel", () => ({
  default: () => <div data-testid="design-panel" />,
}));
vi.mock("../components/RunsPanel", () => ({
  default: () => <div data-testid="runs-panel" />,
}));
vi.mock("../components/LogViewer", () => ({
  default: ({ runId }: { runId: string }) => (
    <div data-testid="log-viewer" data-run-id={runId} />
  ),
}));

vi.mock("../components/RunReview", () => ({
  default: ({ runId }: { runId: string }) => <div data-testid="run-review" data-run-id={runId} />,
}));
vi.mock("../components/RunCompare", () => ({
  default: ({ initialA, initialB }: { initialA: string; initialB: string }) => (
    <div data-testid="run-compare" data-a={initialA} data-b={initialB} />
  ),
}));

import App from "../App";

describe("App — hash-based router", () => {
  afterEach(() => {
    window.location.hash = "";
  });

  it.each(["", "#/", "#/launch", "#/preview"])("renders DesignPanel for %j", (hash) => {
    window.location.hash = hash;
    render(<App />);
    expect(screen.getByTestId("design-panel")).toBeInTheDocument();
  });

  it("renders ProjectDashboard (results) for #/results", () => {
    window.location.hash = "#/results";
    render(<App />);
    expect(screen.getByTestId("project-dashboard")).toBeInTheDocument();
  });

  it("renders RunsPanel for #/runs", () => {
    window.location.hash = "#/runs";
    render(<App />);
    expect(screen.getByTestId("runs-panel")).toBeInTheDocument();
  });

  it("renders LogViewer for #/runs/:runId/logs with decoded runId", () => {
    window.location.hash = "#/runs/my-run-abc-123/logs";
    render(<App />);
    const viewer = screen.getByTestId("log-viewer");
    expect(viewer).toBeInTheDocument();
    expect(viewer).toHaveAttribute("data-run-id", "my-run-abc-123");
  });

  it("renders RunViewer for #/run/:folderId with decoded folderId", () => {
    window.location.hash = "#/run/seismic__20260517_abc";
    render(<App />);
    const viewer = screen.getByTestId("run-viewer");
    expect(viewer).toBeInTheDocument();
    expect(viewer).toHaveAttribute("data-folder-id", "seismic__20260517_abc");
  });

  it("switches page on hashchange event", () => {
    window.location.hash = "#/runs";
    render(<App />);
    expect(screen.getByTestId("runs-panel")).toBeInTheDocument();

    act(() => {
      window.location.hash = "#/results";
      window.dispatchEvent(new Event("hashchange"));
    });

    expect(screen.getByTestId("project-dashboard")).toBeInTheDocument();
  });

  it("has Design & Generate / Results / Runs / Compare nav links", () => {
    window.location.hash = "";
    render(<App />);
    expect(screen.getByText("Synthoseis")).toBeInTheDocument();
    // Blueprint AnchorButton renders as <a role="button">, not role="link"
    const link = (name: RegExp) => screen.getByRole("button", { name }).closest("a");
    expect(link(/design & generate/i)).toHaveAttribute("href", "#/");
    expect(link(/^results$/i)).toHaveAttribute("href", "#/results");
    expect(link(/^runs$/i)).toHaveAttribute("href", "#/runs");
    expect(link(/^compare$/i)).toHaveAttribute("href", "#/compare");
  });

  it("renders RunReview for #/runs/:runId/review", () => {
    window.location.hash = "#/runs/run%20a/review";
    render(<App />);
    expect(screen.getByTestId("run-review")).toHaveAttribute("data-run-id", "run a");
  });

  it("renders RunCompare for #/compare with optional a/b", () => {
    window.location.hash = "#/compare?a=r1&b=r2";
    render(<App />);
    const cmp = screen.getByTestId("run-compare");
    expect(cmp).toHaveAttribute("data-a", "r1");
    expect(cmp).toHaveAttribute("data-b", "r2");
  });

  it("renders RunCompare with no runs for bare #/compare", () => {
    window.location.hash = "#/compare";
    render(<App />);
    expect(screen.getByTestId("run-compare")).toHaveAttribute("data-a", "");
  });

});
