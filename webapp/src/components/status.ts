import { Intent } from "@blueprintjs/core";
import type { RunStatus } from "../types/simulation";

/** Blueprint intent for a run status badge. */
export function statusIntent(status: RunStatus | string): Intent {
  switch (status) {
    case "RUNNING":
      return Intent.PRIMARY;
    case "COMPLETE":
      return Intent.SUCCESS;
    case "FAILED":
      return Intent.DANGER;
    default:
      return Intent.NONE;
  }
}

/** First non-empty line of a log/error text. */
export function firstLine(text: string | null | undefined): string | null {
  if (!text) return null;
  const line = text.split("\n").find((l) => l.trim().length > 0);
  return line ? line.trim() : null;
}

/** Last non-empty line (for Python tracebacks the exception is at the end). */
export function lastLine(text: string | null | undefined): string | null {
  if (!text) return null;
  const lines = text.split("\n").filter((l) => l.trim().length > 0);
  return lines.length ? lines[lines.length - 1].trim() : null;
}
