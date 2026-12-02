/** Display formatting shared by the review and comparison pages. */

/** Compact human-readable rendering of a config/parameter value. */
export function formatParam(v: unknown): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(4)));
  if (Array.isArray(v)) return v.map(formatParam).join(", ");
  if (typeof v === "object") {
    const o = v as Record<string, unknown>;
    if ("min" in o && "max" in o && Object.keys(o).length === 2) return `${formatParam(o.min)} – ${formatParam(o.max)}`;
    return JSON.stringify(v);
  }
  return String(v);
}

/**
 * Local date/time for an API timestamp.  The run database stores SQLite
 * `datetime('now')` values, which are UTC without a zone marker; parsing them
 * as-is would show UTC as if it were local time.
 */
export function formatTimestamp(ts: string | null | undefined): string {
  if (!ts) return "—";
  const hasZone = /([zZ]|[+-]\d\d:?\d\d)$/.test(ts);
  const d = new Date(hasZone ? ts : ts.replace(" ", "T") + "Z");
  return isNaN(d.getTime()) ? ts : d.toLocaleString();
}

/** Launch config of a run record: the `config` object, or the API's `config_json` string. */
export function runConfigOf(run: { config?: unknown; config_json?: string } | undefined): Record<string, unknown> {
  if (!run) return {};
  if (run.config && typeof run.config === "object") return run.config as Record<string, unknown>;
  if (typeof run.config_json === "string") {
    try {
      const parsed = JSON.parse(run.config_json);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }
  return {};
}

/** Ref callback: keep a log box scrolled to its end (tracebacks are at the bottom). */
export function scrollToEnd(el: HTMLElement | null): void {
  if (el) el.scrollTop = el.scrollHeight;
}
