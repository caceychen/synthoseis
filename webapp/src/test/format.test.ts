/** Tests for display helpers: parameter formatting, UTC timestamps, run config parsing. */
import { describe, it, expect } from "vitest";
import { formatParam, formatTimestamp, runConfigOf, scrollToEnd } from "../components/format";

describe("format helpers", () => {
  it("formatParam renders lists, ranges, booleans and rounds floats", () => {
    expect(formatParam([7, 15, 24])).toBe("7, 15, 24");
    expect(formatParam({ min: 0.05, max: 0.25 })).toBe("0.05 – 0.25");
    expect(formatParam(true)).toBe("yes");
    expect(formatParam(10.365346904)).toBe("10.37");
    expect(formatParam(null)).toBe("—");
  });

  it("treats zone-less SQLite timestamps as UTC", () => {
    const utc = formatTimestamp("2026-12-02 03:53:08");
    expect(utc).toBe(new Date(Date.UTC(2026, 11, 2, 3, 53, 8)).toLocaleString());
    expect(formatTimestamp("2026-12-02T03:53:08+00:00")).toBe(utc);
    expect(formatTimestamp(null)).toBe("—");
    expect(formatTimestamp("not a date")).toBe("not a date");
  });

  it("runConfigOf reads `config` or parses `config_json`", () => {
    expect(runConfigOf({ config: { seed: 1 } as never })).toEqual({ seed: 1 });
    expect(runConfigOf({ config_json: '{"seed": 2}' })).toEqual({ seed: 2 });
    expect(runConfigOf({ config_json: "{broken" })).toEqual({});
    expect(runConfigOf(undefined)).toEqual({});
  });

  it("scrollToEnd scrolls a log box to the bottom", () => {
    const el = document.createElement("pre");
    Object.defineProperty(el, "scrollHeight", { value: 500 });
    scrollToEnd(el);
    expect(el.scrollTop).toBe(500);
    expect(() => scrollToEnd(null)).not.toThrow();
  });
});
