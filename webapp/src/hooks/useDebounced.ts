import React from "react";

/** `value`, updated only after it has stopped changing for `delayMs`. */
export default function useDebounced<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = React.useState(value);
  React.useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(t);
  }, [value, delayMs]);
  return debounced;
}

/**
 * Run an async request whenever `key` (a serialisable description of the
 * request) changes, debounced.  Keeps the last good data while reloading and
 * reports errors explicitly.
 */
export function useDebouncedRequest<T>(
  key: string,
  request: () => Promise<T>,
  delayMs = 400,
  enabled = true
): { data: T | null; loading: boolean; error: string | null } {
  // Debounce the enabled flag together with the key so a transiently valid
  // input (e.g. while typing) never fires a request.
  const debouncedKey = useDebounced(enabled ? key : null, delayMs);
  const [state, setState] = React.useState<{ data: T | null; loading: boolean; error: string | null }>({
    data: null,
    loading: enabled,
    error: null,
  });
  const requestRef = React.useRef(request);
  requestRef.current = request;

  React.useEffect(() => {
    if (debouncedKey === null) {
      setState((s) => ({ ...s, loading: false }));
      return;
    }
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    requestRef
      .current()
      .then((data) => {
        if (!cancelled) setState({ data, loading: false, error: null });
      })
      .catch((err) => {
        if (!cancelled) setState((s) => ({ ...s, loading: false, error: err instanceof Error ? err.message : String(err) }));
      });
    return () => {
      cancelled = true;
    };
  }, [debouncedKey]);

  return state;
}
