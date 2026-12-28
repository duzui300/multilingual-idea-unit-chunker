import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_SETTINGS, type ExtensionSettings } from '../src/chunker/types';

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (error: unknown) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const mockState = {
  settings: structuredClone(DEFAULT_SETTINGS) as ExtensionSettings,
  saveImpl: null as null | ((patch: Partial<ExtensionSettings>) => Promise<ExtensionSettings>)
};

vi.mock('../src/utils/storage', () => ({
  getSettings: vi.fn(async () => structuredClone(mockState.settings)),
  saveSettings: vi.fn((patch: Partial<ExtensionSettings>) => {
    if (mockState.saveImpl) return mockState.saveImpl(patch);
    mockState.settings = { ...mockState.settings, ...patch };
    return Promise.resolve(structuredClone(mockState.settings));
  }),
  normalizeHostname: (value: unknown) =>
    typeof value === 'string' ? value.trim().toLowerCase().replace(/^www\./, '') : null,
  normalizeSettings: (raw: any) => ({ ...structuredClone(DEFAULT_SETTINGS), ...(raw ?? {}) }),
  isHostDisabled: () => false,
  isEngineType: (value: unknown) =>
    value === 'local-onnx' ||
    value === 'local-rule' ||
    value === 'openai-compatible' ||
    value === 'spacy',
  isOnnxLevelMode: (value: unknown) =>
    value === 'auto' || value === 'fine' || value === 'coarse',
  isOnnxLang: (value: unknown) =>
    typeof value === 'string' &&
    ['auto', 'en', 'es', 'fr', 'ja', 'ko', 'de', 'zh', 'it', 'pt'].includes(value),
  isGranularity: (value: unknown) =>
    value === 'short' || value === 'standard' || value === 'long',
  isHexColor: (value: unknown) => typeof value === 'string' && /^#/.test(value),
  isHighlightStyle: (value: unknown) => value === 'background' || value === 'underline'
}));

interface FakeElement {
  id?: string;
  value: string;
  checked: boolean;
  textContent: string;
  hidden: boolean;
  disabled: boolean;
  type: string;
  dataset: Record<string, string>;
  classList: { toggle: (name: string, active?: boolean) => void };
  setAttribute: (name: string, value: string) => void;
  addEventListener: (type: string, handler: () => void) => void;
  dispatch: (type: string) => void;
}

function createFakeElement(id?: string, value = ''): FakeElement {
  const listeners = new Map<string, Array<() => void>>();
  return {
    id,
    value,
    checked: false,
    textContent: '',
    hidden: false,
    disabled: false,
    type: '',
    dataset: {},
    classList: { toggle: () => {} },
    setAttribute: () => {},
    addEventListener: (type, handler) => {
      const handlers = listeners.get(type) ?? [];
      handlers.push(handler);
      listeners.set(type, handlers);
    },
    dispatch: (type) => {
      for (const handler of listeners.get(type) ?? []) handler();
    }
  };
}

interface PopupDom {
  byId: (id: string) => FakeElement;
}

function createPopupDom(): PopupDom {
  const elements = new Map<string, FakeElement>();
  const ids = [
    'enabled',
    'site-bar',
    'site-label',
    'toggle-site',
    'onnx-panel',
    'onnx-base-url',
    'onnx-level-mode',
    'onnx-lang',
    'test-onnx-server',
    'onnx-test-result',
    'openai-panel',
    'base-url',
    'api-key',
    'model',
    'timeout-ms',
    'toggle-key',
    'test-connection',
    'test-result',
    'wpm',
    'wpm-value',
    'spotlight',
    'preview-next',
    'natural-pacing',
    'hover-highlight',
    'keyboard-navigation',
    'save-state'
  ];
  for (const id of ids) elements.set(id, createFakeElement(id));

  const engineInputs = ['local-onnx', 'local-rule', 'openai-compatible', 'spacy'].map((value) =>
    createFakeElement('', value)
  );
  const granularityInputs = ['short', 'standard', 'long'].map((value) =>
    createFakeElement('', value)
  );
  const highlightStyleInputs = ['background', 'underline'].map((value) =>
    createFakeElement('', value)
  );
  const swatches = ['#ffe58f', '#b9f5d0', '#bae6fd', '#ddd6fe', '#fecdd3'].map((color) => {
    const swatch = createFakeElement();
    swatch.dataset.color = color;
    return swatch;
  });

  (globalThis as any).document = {
    activeElement: null,
    getElementById: (id: string) => elements.get(id) ?? null,
    querySelectorAll: (selector: string) => {
      if (selector === 'input[name="engine"]') return engineInputs;
      if (selector === 'input[name="granularity"]') return granularityInputs;
      if (selector === 'input[name="highlight-style"]') return highlightStyleInputs;
      if (selector === '.swatch') return swatches;
      return [];
    }
  };

  return {
    byId: (id: string) => {
      const element = elements.get(id);
      if (!element) throw new Error(`Missing fake element #${id}`);
      return element;
    }
  };
}

async function flushMicrotasks(): Promise<void> {
  for (let index = 0; index < 20; index += 1) await Promise.resolve();
}

async function loadPopup(): Promise<void> {
  vi.resetModules();
  await import('../src/popup/popup');
  await flushMicrotasks();
  await new Promise((resolve) => setTimeout(resolve, 0));
}

beforeEach(() => {
  vi.useRealTimers();
  vi.spyOn(console, 'error').mockImplementation(() => {});
  mockState.settings = structuredClone(DEFAULT_SETTINGS);
  mockState.saveImpl = null;
  delete (globalThis as any).chrome;
});

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('popup settings saving', () => {
  it('keeps a newer queued UI change when an earlier save resolves', async () => {
    const dom = createPopupDom();
    const firstSave = deferred<ExtensionSettings>();
    const secondSave = deferred<ExtensionSettings>();
    const patches: Partial<ExtensionSettings>[] = [];
    mockState.saveImpl = (patch) => {
      patches.push(patch);
      return patches.length === 1 ? firstSave.promise : secondSave.promise;
    };

    await loadPopup();
    const wpmInput = dom.byId('wpm');
    const spotlightInput = dom.byId('spotlight');
    const saveState = dom.byId('save-state');

    vi.useFakeTimers();
    wpmInput.value = '350';
    wpmInput.dispatch('input');
    vi.advanceTimersByTime(300);
    expect(patches).toHaveLength(1);
    expect(patches[0]).toEqual({ wpm: 350 });

    // Queue a newer change while the first save is still in flight.
    spotlightInput.checked = true;
    spotlightInput.dispatch('change');

    firstSave.resolve({ ...structuredClone(DEFAULT_SETTINGS), wpm: 350 });
    await flushMicrotasks();

    expect(spotlightInput.checked).toBe(true);
    expect(saveState.textContent).not.toBe('Saved');

    vi.advanceTimersByTime(0);
    expect(patches).toHaveLength(2);
    secondSave.resolve({
      ...structuredClone(DEFAULT_SETTINGS),
      wpm: 350,
      spotlightMode: true
    });
    await flushMicrotasks();

    expect(spotlightInput.checked).toBe(true);
    expect(saveState.textContent).toBe('Saved');
  });

  it('shows the ONNX panel for local-onnx and displays live health check results', async () => {
    const dom = createPopupDom();
    const sentMessages: unknown[] = [];
    (globalThis as any).chrome = {
      runtime: {
        lastError: undefined,
        sendMessage: (message: unknown, callback: (resp: unknown) => void) => {
          sentMessages.push(message);
          callback({
            ok: true,
            latencyMs: 7,
            data: {
              status: 'ok',
              model: 'multilingual-chunker-onnx',
              languages: ['en', 'zh', 'ja', 'ko', 'es', 'fr', 'de', 'it', 'pt']
            }
          });
        }
      }
    };

    await loadPopup();

    expect(dom.byId('onnx-panel').hidden).toBe(false);
    expect(dom.byId('openai-panel').hidden).toBe(true);
    expect(dom.byId('onnx-base-url').value).toBe('http://127.0.0.1:8765');
    expect(dom.byId('onnx-level-mode').value).toBe('auto');
    expect(dom.byId('onnx-lang').value).toBe('auto');

    dom.byId('test-onnx-server').dispatch('click');
    await flushMicrotasks();

    expect(sentMessages).toEqual([
      { type: 'chunk-reader:onnx-health', baseUrl: 'http://127.0.0.1:8765' }
    ]);
    expect(dom.byId('onnx-test-result').dataset.tone).toBe('ok');
    expect(dom.byId('onnx-test-result').textContent).toContain('multilingual-chunker-onnx');
    expect(dom.byId('onnx-test-result').textContent).toContain('7 ms');
  });
});
