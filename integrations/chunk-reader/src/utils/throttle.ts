export interface DebouncedFunction<Args extends unknown[]> {
  (...args: Args): void;
  cancel(): void;
  flush(): void;
}

/** Coalesces calls into one invocation per animation frame. */
export function rafThrottle<Args extends unknown[]>(
  callback: (...args: Args) => void
): (...args: Args) => void {
  let frame: number | null = null;
  let latestArgs: Args | null = null;

  return (...args: Args): void => {
    latestArgs = args;
    if (frame !== null) return;

    frame = window.requestAnimationFrame(() => {
      frame = null;
      const pending = latestArgs;
      latestArgs = null;
      if (pending) callback(...pending);
    });
  };
}

/** Trailing-edge debounce with cancel/flush helpers. */
export function debounce<Args extends unknown[]>(
  callback: (...args: Args) => void,
  waitMs: number
): DebouncedFunction<Args> {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let latestArgs: Args | null = null;

  const invoke = (): void => {
    timer = null;
    const pending = latestArgs;
    latestArgs = null;
    if (pending) callback(...pending);
  };

  const debounced = ((...args: Args): void => {
    latestArgs = args;
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(invoke, waitMs);
  }) as DebouncedFunction<Args>;

  debounced.cancel = (): void => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    latestArgs = null;
  };

  debounced.flush = (): void => {
    if (timer !== null) {
      clearTimeout(timer);
      invoke();
    }
  };

  return debounced;
}

/** Small helper for "ignore repeated identical errors within N ms" logging. */
export function createThrottledLogger(waitMs: number): (key: string, log: () => void) => void {
  const lastLoggedAt = new Map<string, number>();

  return (key: string, log: () => void): void => {
    const now = Date.now();
    const previous = lastLoggedAt.get(key) ?? 0;
    if (now - previous < waitMs) return;
    lastLoggedAt.set(key, now);
    log();
  };
}
