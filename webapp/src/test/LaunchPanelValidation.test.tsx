/**
 * Inline validation on the Configure/Launch form: debounced POST
 * /api/config/validate, per-field errors/warnings, Launch disabled on errors,
 * input bounds from GET /api/config/ranges, 422 field errors on submit, and
 * the draft shared with the Preview tab.
 */
import React from "react";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi, describe, it, expect, beforeEach } from "vitest";

const mockValidate = vi.fn();
const mockRanges = vi.fn();
const mockSubmit = vi.fn();
vi.mock("../api/client", async (importOriginal) => ({
  ApiError: (await importOriginal<typeof import("../api/client")>()).ApiError,
  fetchModels: vi.fn().mockResolvedValue(["example", "tagilsk"]),
  browseDirectory: vi.fn(),
  submitRun: (...a: unknown[]) => mockSubmit(...a),
  validateConfig: (...a: unknown[]) => mockValidate(...a),
  fetchConfigRanges: (...a: unknown[]) => mockRanges(...a),
}));

import LaunchPanel, { boundsFor, messagesFor } from "../components/LaunchPanel";
import { ApiError } from "../api/client";

const RANGES = {
  digi: { min: 1, max: 8 },
  max_number_faults: { min: 0, max: 30 },
  min_number_faults: { min: 0, max: 20 },
  cube_shape: { items: [{ min: 50, max: 2000 }, { min: 50, max: 2000 }, { min: 200, max: 5000 }] },
  incident_angles: { items_min: 0, items_max: 89, min_length: 1, max_length: 5 },
};

const OK = { valid: true, errors: {}, warnings: {} };

async function fillFolder() {
  await userEvent.type(screen.getByLabelText(/project folder/i), "/tmp/out");
}

describe("helpers", () => {
  it("messagesFor matches the key and nested keys", () => {
    const m = { cube_shape: "a", "cube_shape.2": "b", cube: "c" };
    expect(messagesFor(m, "cube_shape")).toEqual(["a", "b"]);
  });

  it("boundsFor reads scalar, list-item and per-angle ranges", () => {
    expect(boundsFor(RANGES, "digi")).toEqual({ min: 1, max: 8 });
    expect(boundsFor(RANGES, "cube_shape", 2)).toEqual({ min: 200, max: 5000 });
    expect(boundsFor(RANGES, "incident_angles", 0)).toEqual({ min: 0, max: 89 });
    expect(boundsFor(null, "digi")).toEqual({});
  });
});

describe("LaunchPanel — inline validation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    mockRanges.mockResolvedValue(RANGES);
    mockValidate.mockResolvedValue(OK);
    mockSubmit.mockResolvedValue({ run_id: "r1", status: "RUNNING" });
  });

  it("defaults to a project select_rpm supports and lists only served models", async () => {
    render(<LaunchPanel />);
    const select = (await screen.findByRole("combobox")) as HTMLSelectElement;
    expect(select.value).toBe("example");
    expect(Array.from(select.options).map((o) => o.value)).toEqual(["example", "tagilsk"]);
  });

  it("posts the whole config for validation (debounced) and saves the Preview draft", async () => {
    render(<LaunchPanel />);
    await waitFor(() => expect(mockValidate).toHaveBeenCalled());
    const cfg = mockValidate.mock.calls[mockValidate.mock.calls.length - 1][0];
    expect(cfg).toMatchObject({ project: "example", cube_shape: [300, 300, 1250], digi: 4 });
    expect(JSON.parse(localStorage.getItem("synthoseis_config_draft")!)).toMatchObject({ digi: 4 });
  });

  it("debounces: rapid typing triggers a single validation for the final value", async () => {
    render(<LaunchPanel />);
    await waitFor(() => expect(mockValidate).toHaveBeenCalledTimes(1));
    const folder = screen.getByLabelText(/project folder/i);
    await userEvent.type(folder, "/abc", { delay: 1 });
    await waitFor(() => expect(mockValidate).toHaveBeenCalledTimes(2));
    expect(mockValidate.mock.calls[1][0].project_folder).toBe("/abc");
  });

  it("shows server errors under the field and disables Launch", async () => {
    mockValidate.mockResolvedValue({
      valid: false,
      errors: { max_number_faults: "max_number_faults (2) must be >= min_number_faults (5)" },
      warnings: {},
    });
    render(<LaunchPanel />);
    await fillFolder();
    const msgs = await screen.findAllByText("max_number_faults (2) must be >= min_number_faults (5)");
    expect(msgs.length).toBeGreaterThanOrEqual(2); // under the input + in the summary
    expect(screen.getByText("1 problem to fix before launching")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run simulation/i })).toBeDisabled();
  });

  it("shows warnings without blocking Launch", async () => {
    mockValidate.mockResolvedValue({
      valid: true,
      errors: {},
      warnings: { max_number_faults: "max_number_faults <= 5: the stair-case fault mode can fail" },
    });
    render(<LaunchPanel />);
    await fillFolder();
    expect(await screen.findByText(/stair-case fault mode can fail/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run simulation/i })).not.toBeDisabled();
  });

  it("lists errors for fields without an input (e.g. model-level '_') in the summary", async () => {
    mockValidate.mockResolvedValue({ valid: false, errors: { _: "something global is wrong" }, warnings: {} });
    render(<LaunchPanel />);
    expect(await screen.findByText(/something global is wrong/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run simulation/i })).toBeDisabled();
  });

  it("reports when live validation is unavailable", async () => {
    mockValidate.mockRejectedValue(new Error("POST /api/config/validate: 500"));
    render(<LaunchPanel />);
    expect(await screen.findByText("Live validation unavailable")).toBeInTheDocument();
  });

  it("applies ranges as input bounds and hints", async () => {
    render(<LaunchPanel />);
    expect(await screen.findByText("(1–8)")).toBeInTheDocument();
    expect(screen.getByText("(50–2000 / 50–2000 / 200–5000)")).toBeInTheDocument();
    expect(screen.getByText(/max is exclusive/)).toBeInTheDocument();
  });

  it("422 on submit puts the field errors inline", async () => {
    mockSubmit.mockRejectedValue(
      new ApiError("POST /api/runs: 422 — digi: digi must be between 1 and 8 (got 20)", 422, {}, {
        digi: "digi must be between 1 and 8 (got 20)",
      })
    );
    render(<LaunchPanel />);
    await fillFolder();
    await waitFor(() => expect(mockValidate).toHaveBeenCalled());
    await userEvent.click(screen.getByRole("button", { name: /run simulation/i }));
    expect((await screen.findAllByText("digi must be between 1 and 8 (got 20)")).length).toBeGreaterThan(0);
  });

  it("sends an optional seed", async () => {
    const nav = vi.fn();
    render(<LaunchPanel onNavigate={nav} />);
    await fillFolder();
    fireEvent.change(screen.getByLabelText(/seed/i), { target: { value: "123" } });
    await userEvent.click(screen.getByRole("button", { name: /run simulation/i }));
    await waitFor(() => expect(mockSubmit).toHaveBeenCalledWith(expect.objectContaining({ seed: 123 })));
  });
});
