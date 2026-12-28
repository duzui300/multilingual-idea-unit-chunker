import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_SETTINGS, type ExtensionSettings, type TextChunk } from '../src/chunker/types';

interface Deferred<T> { promise: Promise<T>; resolve: (value: T) => void; reject: (error: unknown) => void; }
function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

const state = {
  settings: structuredClone(DEFAULT_SETTINGS) as ExtensionSettings,
  blocks: [] as any[],
  chunkHandler: null as null | ((text: string, options: any) => Promise<any>),
  hitTest: null as null | ((x: number, y: number) => any),
  hitOffset: 0,
  activeEngineId: 'local-rule' as string,
  viewportIndex: 0,
  savedPatches: [] as any[],
  storageChangeListeners: [] as Array<(changes: any, areaName: string) => void>,
  keydownHandlers: [] as Array<(e: any) => void>,
  mousemoveHandlers: [] as Array<(e: any) => void>,
  clickHandlers: [] as Array<(e: any) => void>,
};

function makeBlock(id: string, text: string) {
  const element = { id, isConnected: true } as any;
  const safeRect = { top: 300, bottom: 350, width: 100, height: 50, left: 10, right: 110 };
  const map = {
    text,
    toRanges(start: number, end: number) {
      if (end <= start) return [];
      return [{ blockId: id, startOffset: start, endOffset: end, getClientRects: () => [safeRect], getBoundingClientRect: () => safeRect }];
    },
    offsetFor(_node: any, _offset: number) { return state.hitOffset; },
    locate() { return null; },
  };
  return { element, text, map };
}

const widgetInstances: any[] = [];
const rendererInstances: any[] = [];
const pacerInstances: any[] = [];

vi.mock('../src/content/dom-locator', () => {
  class DomLocator {
    refresh = vi.fn();
    getBlocks() { return state.blocks; }
    findViewportBlockIndex() { return state.viewportIndex; }
    hitTest(x: number, y: number) { return state.hitTest ? state.hitTest(x, y) : null; }
    blockForNode() { return null; }
  }
  return { DomLocator };
});

vi.mock('../src/content/renderer', () => {
  class ChunkHighlightRenderer {
    isSupported = true;
    renders: any[] = [];
    cleared = 0;
    surface: any = null;
    constructor() { rendererInstances.push(this); }
    setThemeColor() {}
    setHighlightStyle() {}
    setSpotlight() {}
    setPreviewNext() {}
    setSurfaceElement(el: any) { this.surface = el; }
    render(active: any, dim: any, next: any) { this.renders.push({ active, dim, next }); }
    clear() { this.cleared += 1; }
    destroy() {}
  }
  return { ChunkHighlightRenderer };
});

vi.mock('../src/content/float-widget', () => {
  class FloatWidget {
    callbacks: any;
    state: any;
    playing: any[] = [];
    progress: any[] = [];
    statuses: any[] = [];
    constructor(initial: any, callbacks: any) { this.state = initial; this.callbacks = callbacks; widgetInstances.push(this); }
    mount() {}
    hide() {}
    show() {}
    setPlaying(v: boolean) { this.playing.push(v); this.state.playing = v; }
    setWpm(v: number) { this.state.wpm = v; }
    setGranularity(v: any) { this.state.granularity = v; }
    setSpotlight(v: boolean) { this.state.spotlight = v; }
    setProgress(v: any) { this.progress.push(v); this.state.progress = v; }
    setEngineStatus(...args: any[]) { this.statuses.push(args); }
    destroy() {}
  }
  return { FloatWidget };
});

vi.mock('../src/content/pacer', () => {
  class Pacer {
    running = false;
    starts: any[] = [];
    scheduled: any[] = [];
    constructor(public wpm: number, public onAdvance: () => void, public onStateChange?: (r: boolean) => void, public natural = true) { pacerInstances.push(this); }
    get isRunning() { return this.running; }
    get wordsPerMinute() { return this.wpm; }
    setWpm(v: number) { this.wpm = v; }
    setNaturalPacing(v: boolean) { this.natural = v; }
    start(chunk: any) { this.running = true; this.starts.push(chunk); this.onStateChange?.(true); }
    schedule(chunk: any) { this.scheduled.push(chunk); }
    pause() { if (!this.running) return; this.running = false; this.onStateChange?.(false); }
    stop() { this.pause(); }
    destroy() { this.pause(); }
  }
  return { Pacer };
});

vi.mock('../src/chunker/registry', () => {
  return {
    createDefaultRegistry: vi.fn(() => ({
      getActiveEngineId: () => state.activeEngineId,
      chunk: (text: string, options: any) => {
        if (!state.chunkHandler) throw new Error('no chunk handler');
        return state.chunkHandler(text, options);
      },
      setActiveEngine: () => {},
      listEngines: () => [],
    })),
  };
});

vi.mock('../src/utils/storage', () => {
  const normalizeHostname = (value: unknown) => {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim().toLowerCase().replace(/^www\./, '');
    return trimmed && !/\s/.test(trimmed) ? trimmed : null;
  };
  return {
    getSettings: vi.fn(async () => structuredClone(state.settings)),
    saveSettings: vi.fn(async (patch: Partial<ExtensionSettings>) => {
      state.savedPatches.push(patch);
      state.settings = { ...state.settings, ...patch };
      return structuredClone(state.settings);
    }),
    normalizeSettings: vi.fn((raw: any) => ({ ...state.settings, ...(raw ?? {}) })),
    normalizeHostname,
    isHostDisabled: (settings: ExtensionSettings, hostname: string) => {
      const h = normalizeHostname(hostname);
      return h ? settings.disabledHosts.includes(h) : false;
    },
  };
});

async function flush() {
  for (let i = 0; i < 10; i += 1) await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));
}

async function loadContent() {
  vi.resetModules();
  await import('../src/content/content');
  await flush();
}

function keyEvent(key: string, opts: Record<string, any> = {}) {
  return {
    key,
    code: opts.code ?? '',
    altKey: opts.altKey ?? false,
    ctrlKey: false,
    metaKey: false,
    shiftKey: opts.shiftKey ?? false,
    repeat: false,
    defaultPrevented: false,
    composedPath: () => [],
    preventDefault: vi.fn(),
    stopPropagation: vi.fn(),
  };
}

function chunks(...specs: Array<[string, number, number]>): TextChunk[] {
  return specs.map(([text, startOffset, endOffset]) => ({ text, startOffset, endOffset, wordCount: 1 }));
}

beforeEach(() => {
  vi.spyOn(console, 'info').mockImplementation(() => {});
  state.settings = structuredClone(DEFAULT_SETTINGS);
  state.blocks = [];
  state.chunkHandler = null;
  state.hitTest = null;
  state.hitOffset = 0;
  state.activeEngineId = 'local-rule';
  state.viewportIndex = 0;
  state.savedPatches = [];
  state.storageChangeListeners = [];
  state.keydownHandlers = [];
  state.mousemoveHandlers = [];
  state.clickHandlers = [];
  widgetInstances.length = 0;
  rendererInstances.length = 0;
  pacerInstances.length = 0;
  (globalThis as any).document = {
    body: {},
    documentElement: {},
    hidden: false,
    addEventListener: (type: string, fn: any) => {
      if (type === 'keydown') state.keydownHandlers.push(fn);
      else if (type === 'mousemove') state.mousemoveHandlers.push(fn);
      else if (type === 'click') state.clickHandlers.push(fn);
    },
    getSelection: () => ({ isCollapsed: true, toString: () => '' }),
  };
  (globalThis as any).window = {
    location: { hostname: 'example.com' },
    innerHeight: 1000,
    requestAnimationFrame: (cb: any) => { queueMicrotask(() => cb(0)); return 1; },
    getSelection: () => ({ isCollapsed: true, toString: () => '' }),
    scrollBy: vi.fn(),
    matchMedia: () => ({ matches: true }),
  };
  (globalThis as any).MutationObserver = class {
    observe() {}
    disconnect() {}
  };
  (globalThis as any).HTMLElement = class {};
  (globalThis as any).Element = class {};
  delete (globalThis as any).chrome;
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('content harness', () => {
  it('ignores an in-flight hover response after keyboard navigation locks hover', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    state.blocks = [b0, b1];
    const b1Deferred = deferred<any>();
    state.chunkHandler = async (text: string) => {
      if (text === b0.text) {
        return { chunks: chunks(['Block zero', 0, 10], ['text long', 11, 20]), engineId: 'local-rule', engineName: 'Local' };
      }
      if (text === b1.text) return b1Deferred.promise;
      throw new Error('unexpected block ' + text);
    };
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
    const rendersBefore = rendererInstances[0].renders.length;

    state.hitTest = () => ({ block: b1, node: {}, offset: 0 });
    state.hitOffset = 0;
    // First move after a keyboard step records the origin; a deliberate move unlocks hover.
    state.mousemoveHandlers[0]({ clientX: 20, clientY: 20 });
    await flush();
    state.mousemoveHandlers[0]({ clientX: 60, clientY: 60 });
    await flush();

    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.length).toBe(rendersBefore + 1);
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ blockId: 'b0', startOffset: 11, endOffset: 20 });

    b1Deferred.resolve({ chunks: chunks(['Block one', 0, 9]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
  });

  it('does not render a navigation result after reading mode is turned off mid-navigation', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    state.blocks = [b0];
    const blockDeferred = deferred<any>();
    state.chunkHandler = async () => blockDeferred.promise;
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    state.keydownHandlers[0](keyEvent('c', { altKey: true, code: 'KeyC' }));
    await flush();
    expect(rendererInstances[0].cleared).toBe(1);
    const rendersAfterDisable = rendererInstances[0].renders.length;

    blockDeferred.resolve({ chunks: chunks(['Block zero', 0, 10]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.length).toBe(rendersAfterDisable);
  });

  it('keeps the latest granularity when an older rechunk response resolves later', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    state.blocks = [b0];
    const shortDeferred = deferred<any>();
    const longDeferred = deferred<any>();
    state.chunkHandler = async (_text: string, options: any) => {
      if (options.granularity === 'standard') {
        return { chunks: chunks(['Block zero', 0, 10], ['text long', 11, 20]), engineId: 'local-rule', engineName: 'Local' };
      }
      if (options.granularity === 'short') return shortDeferred.promise;
      if (options.granularity === 'long') return longDeferred.promise;
      throw new Error('unexpected granularity ' + options.granularity);
    };
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ startOffset: 0, endOffset: 10 });

    widgetInstances[0].callbacks.onGranularityChange('short');
    await flush();
    widgetInstances[0].callbacks.onGranularityChange('long');
    await flush();

    longDeferred.resolve({ chunks: chunks(['Block zero text', 0, 15]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ startOffset: 0, endOffset: 15 });

    shortDeferred.resolve({ chunks: chunks(['Block', 0, 5]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ startOffset: 0, endOffset: 15 });
  });

  it('does not apply a paragraph jump after reading mode is turned off mid-navigation', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    state.blocks = [b0, b1];
    const blockDeferred = deferred<any>();
    state.chunkHandler = async (text: string) => {
      if (text === b0.text) return { chunks: chunks(['Block zero', 0, 10]), engineId: 'local-rule', engineName: 'Local' };
      return blockDeferred.promise;
    };
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
    state.keydownHandlers[0](keyEvent('ArrowRight', { shiftKey: true }));
    await flush();
    state.keydownHandlers[0](keyEvent('c', { altKey: true, code: 'KeyC' }));
    await flush();
    expect(rendererInstances[0].cleared).toBe(1);
    const rendersAfterDisable = rendererInstances[0].renders.length;

    blockDeferred.resolve({ chunks: chunks(['Block one', 0, 9]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.length).toBe(rendersAfterDisable);
  });

  it('cancels a pending pacer start when Space is pressed again', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    state.blocks = [b0];
    const blockDeferred = deferred<any>();
    state.chunkHandler = async () => blockDeferred.promise;
    await loadContent();
    state.keydownHandlers[0](keyEvent(' '));
    await flush();
    state.keydownHandlers[0](keyEvent(' '));
    await flush();

    blockDeferred.resolve({ chunks: chunks(['Block zero', 0, 10]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(pacerInstances[0].starts).toHaveLength(0);
  });

  it('jumps to the next paragraph from the viewport block when nothing is active', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    const b2 = makeBlock('b2', 'Block two text long enough for english readers here.');
    state.blocks = [b0, b1, b2];
    state.viewportIndex = 1;
    state.chunkHandler = async (_text: string) => ({
      chunks: chunks(['Block', 0, 5]),
      engineId: 'local-rule',
      engineName: 'Local',
    });
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight', { shiftKey: true }));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b2');
  });

  it('jumps to the previous paragraph from the viewport block when nothing is active', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    const b2 = makeBlock('b2', 'Block two text long enough for english readers here.');
    state.blocks = [b0, b1, b2];
    state.viewportIndex = 1;
    state.chunkHandler = async (_text: string) => ({
      chunks: chunks(['Block', 0, 5]),
      engineId: 'local-rule',
      engineName: 'Local',
    });
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowLeft', { shiftKey: true }));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
  });

  it('does not apply an in-flight pacer tick after Escape clears the highlight', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    state.blocks = [b0, b1];
    const b1Deferred = deferred<any>();
    state.chunkHandler = async (text: string) => {
      if (text === b0.text) {
        return { chunks: chunks(['Block zero', 0, 10]), engineId: 'local-rule', engineName: 'Local' };
      }
      if (text === b1.text) return b1Deferred.promise;
      throw new Error('unexpected block ' + text);
    };
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
    state.keydownHandlers[0](keyEvent(' '));
    await flush();
    expect(pacerInstances[0].starts).toHaveLength(1);

    pacerInstances[0].onAdvance();
    await flush();
    state.keydownHandlers[0](keyEvent('Escape'));
    await flush();
    expect(rendererInstances[0].cleared).toBe(1);
    const rendersAfterEscape = rendererInstances[0].renders.length;

    b1Deferred.resolve({ chunks: chunks(['Block one', 0, 9]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.length).toBe(rendersAfterEscape);
    expect(pacerInstances[0].scheduled).toHaveLength(0);
  });

  it('does not apply an in-flight pacer tick after Space pauses pacing', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    const b1 = makeBlock('b1', 'Block one text long enough for english readers here.');
    state.blocks = [b0, b1];
    const b1Deferred = deferred<any>();
    state.chunkHandler = async (text: string) => {
      if (text === b0.text) {
        return { chunks: chunks(['Block zero', 0, 10]), engineId: 'local-rule', engineName: 'Local' };
      }
      if (text === b1.text) return b1Deferred.promise;
      throw new Error('unexpected block ' + text);
    };
    await loadContent();
    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(rendererInstances[0].renders.at(-1).active[0].blockId).toBe('b0');
    state.keydownHandlers[0](keyEvent(' '));
    await flush();
    expect(pacerInstances[0].starts).toHaveLength(1);

    pacerInstances[0].onAdvance();
    await flush();
    state.keydownHandlers[0](keyEvent(' '));
    await flush();
    expect(pacerInstances[0].isRunning).toBe(false);
    const rendersAfterPause = rendererInstances[0].renders.length;

    b1Deferred.resolve({ chunks: chunks(['Block one', 0, 9]), engineId: 'local-rule', engineName: 'Local' });
    await flush();
    expect(rendererInstances[0].renders.length).toBe(rendersAfterPause);
  });

  it('keeps a debounced WPM change when an immediate settings save echoes the old WPM', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    state.blocks = [b0];
    state.chunkHandler = async () => ({
      chunks: chunks(['Block zero', 0, 10]),
      engineId: 'local-rule',
      engineName: 'Local',
    });
    (globalThis as any).chrome = {
      storage: {
        onChanged: {
          addListener: (fn: (changes: any, areaName: string) => void) => {
            state.storageChangeListeners.push(fn);
          },
        },
      },
    };
    await loadContent();
    expect(state.storageChangeListeners).toHaveLength(1);

    vi.useFakeTimers();
    try {
      widgetInstances[0].callbacks.onWpmChange(350);
      expect(widgetInstances[0].state.wpm).toBe(350);
      expect(pacerInstances[0].wpm).toBe(350);

      widgetInstances[0].callbacks.onGranularityChange('short');
      state.storageChangeListeners[0](
        { settings: { newValue: structuredClone(state.settings) } },
        'local'
      );

      expect(widgetInstances[0].state.wpm).toBe(350);
      expect(pacerInstances[0].wpm).toBe(350);
    } finally {
      vi.clearAllTimers();
      vi.useRealTimers();
    }
  });

  it('rechunks active block and updates badge when localOnnxConfig changes', async () => {
    const b0 = makeBlock('b0', 'Block zero text long enough for english readers here.');
    state.blocks = [b0];
    state.activeEngineId = 'local-onnx';
    state.settings = { ...structuredClone(DEFAULT_SETTINGS), engine: 'local-onnx' };

    let callCount = 0;
    state.chunkHandler = async () => {
      callCount += 1;
      return {
        chunks:
          callCount === 1
            ? chunks(['Block zero', 0, 10], ['text long', 11, 20])
            : chunks(['Block zero text long', 0, 20]),
        engineId: 'local-onnx',
        engineName: 'Local Chunk Model (ONNX)'
      };
    };

    (globalThis as any).chrome = {
      storage: {
        onChanged: {
          addListener: (fn: (changes: any, areaName: string) => void) => {
            state.storageChangeListeners.push(fn);
          }
        }
      }
    };

    await loadContent();
    expect(widgetInstances[0].state.engineLabel).toBe('ONNX');

    state.keydownHandlers[0](keyEvent('ArrowRight'));
    await flush();
    expect(callCount).toBe(1);
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ startOffset: 0, endOffset: 10 });

    const nextSettings = structuredClone(state.settings);
    nextSettings.localOnnxConfig.levelMode = 'coarse';
    state.storageChangeListeners[0]({ settings: { newValue: nextSettings } }, 'local');
    await flush();

    expect(callCount).toBe(2);
    expect(rendererInstances[0].renders.at(-1).active[0]).toMatchObject({ startOffset: 0, endOffset: 20 });
  });
});
