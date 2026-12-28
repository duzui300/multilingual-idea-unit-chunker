import type { OnnxHealthMessageResponse } from '../chunker/engines/local-onnx-chunker';
import { OpenAICompatibleChunker } from '../chunker/engines/openai-compatible-chunker';
import {
  clampWpm,
  type ExtensionSettings,
  type LocalOnnxConfig,
  type OpenAIConfig
} from '../chunker/types';
import { toErrorMessage } from '../chunker/utils/text';
import {
  getSettings,
  isEngineType,
  isGranularity,
  isHexColor,
  isHighlightStyle,
  isHostDisabled,
  isOnnxLang,
  isOnnxLevelMode,
  normalizeHostname,
  normalizeSettings,
  saveSettings
} from '../utils/storage';

type TestTone = 'pending' | 'ok' | 'error';

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing element #${id}`);
  return element as T;
}

const enabledInput = byId<HTMLInputElement>('enabled');
const siteBar = byId<HTMLDivElement>('site-bar');
const siteLabel = byId<HTMLSpanElement>('site-label');
const toggleSiteButton = byId<HTMLButtonElement>('toggle-site');
const engineInputs = [
  ...document.querySelectorAll<HTMLInputElement>('input[name="engine"]')
];
const granularityInputs = [
  ...document.querySelectorAll<HTMLInputElement>('input[name="granularity"]')
];
const highlightStyleInputs = [
  ...document.querySelectorAll<HTMLInputElement>('input[name="highlight-style"]')
];
const onnxPanel = byId<HTMLDivElement>('onnx-panel');
const onnxBaseUrlInput = byId<HTMLInputElement>('onnx-base-url');
const onnxLevelModeSelect = byId<HTMLSelectElement>('onnx-level-mode');
const onnxLangSelect = byId<HTMLSelectElement>('onnx-lang');
const testOnnxButton = byId<HTMLButtonElement>('test-onnx-server');
const onnxTestResult = byId<HTMLParagraphElement>('onnx-test-result');
const openAIPanel = byId<HTMLDivElement>('openai-panel');
const baseUrlInput = byId<HTMLInputElement>('base-url');
const apiKeyInput = byId<HTMLInputElement>('api-key');
const modelInput = byId<HTMLInputElement>('model');
const timeoutMsInput = byId<HTMLInputElement>('timeout-ms');
const toggleKeyButton = byId<HTMLButtonElement>('toggle-key');
const testButton = byId<HTMLButtonElement>('test-connection');
const testResult = byId<HTMLParagraphElement>('test-result');
const wpmInput = byId<HTMLInputElement>('wpm');
const wpmValue = byId<HTMLOutputElement>('wpm-value');
const spotlightInput = byId<HTMLInputElement>('spotlight');
const previewNextInput = byId<HTMLInputElement>('preview-next');
const naturalPacingInput = byId<HTMLInputElement>('natural-pacing');
const hoverHighlightInput = byId<HTMLInputElement>('hover-highlight');
const keyboardNavigationInput = byId<HTMLInputElement>('keyboard-navigation');
const swatchButtons = [...document.querySelectorAll<HTMLButtonElement>('.swatch')];
const saveState = byId<HTMLSpanElement>('save-state');

let settings: ExtensionSettings;
let activeHostname: string | null = null;
let pendingPatch: Partial<ExtensionSettings> = {};
let saveTimer: ReturnType<typeof setTimeout> | null = null;
let saveRevision = 0;
let testInProgress = false;
let onnxTestInProgress = false;

function setSaveState(text: string): void {
  saveState.textContent = text;
}

function setTestResult(message: string, tone: TestTone): void {
  testResult.textContent = message;
  testResult.dataset.tone = tone;
}

function setOnnxTestResult(message: string, tone: TestTone): void {
  onnxTestResult.textContent = message;
  onnxTestResult.dataset.tone = tone;
}

function readLocalOnnxConfig(): LocalOnnxConfig {
  const levelMode = isOnnxLevelMode(onnxLevelModeSelect.value)
    ? onnxLevelModeSelect.value
    : settings.localOnnxConfig.levelMode;
  const lang = isOnnxLang(onnxLangSelect.value)
    ? onnxLangSelect.value
    : settings.localOnnxConfig.lang;

  return {
    baseUrl: onnxBaseUrlInput.value.trim(),
    levelMode,
    lang,
    timeoutMs: settings.localOnnxConfig.timeoutMs
  };
}

function readTimeoutMs(): number {
  const parsed = Number(timeoutMsInput.value);
  if (!Number.isFinite(parsed) || parsed <= 0) return settings.openAIConfig.timeoutMs ?? 8000;
  return Math.min(30000, Math.max(1000, Math.round(parsed)));
}

function readOpenAIConfig(): OpenAIConfig {
  return {
    baseUrl: baseUrlInput.value.trim(),
    apiKey: apiKeyInput.value,
    model: modelInput.value.trim(),
    timeoutMs: readTimeoutMs()
  };
}

function selectedEngine(): string | undefined {
  return engineInputs.find((input) => input.checked)?.value;
}

function updateEnginePanel(): void {
  const engine = selectedEngine();
  onnxPanel.hidden = engine !== 'local-onnx';
  openAIPanel.hidden = engine !== 'openai-compatible';
}

function renderSwatches(activeColor: string): void {
  for (const button of swatchButtons) {
    const active = button.dataset.color === activeColor;
    button.classList.toggle('is-active', active);
    button.setAttribute('aria-pressed', String(active));
  }
}

function renderSiteBar(): void {
  if (!activeHostname) {
    siteBar.hidden = true;
    return;
  }

  siteBar.hidden = false;
  const paused = isHostDisabled(settings, activeHostname);
  siteBar.classList.toggle('is-paused', paused);
  siteLabel.textContent = paused ? `Paused on ${activeHostname}` : `Active on ${activeHostname}`;
  toggleSiteButton.textContent = paused ? 'Resume site' : 'Pause site';
}

function hydrate(): void {
  enabledInput.checked = settings.enabled;

  for (const input of engineInputs) input.checked = input.value === settings.engine;
  for (const input of granularityInputs) input.checked = input.value === settings.granularity;
  for (const input of highlightStyleInputs) {
    input.checked = input.value === settings.highlightStyle;
  }

  if (document.activeElement !== onnxBaseUrlInput) {
    onnxBaseUrlInput.value = settings.localOnnxConfig.baseUrl;
  }
  onnxLevelModeSelect.value = settings.localOnnxConfig.levelMode;
  onnxLangSelect.value = settings.localOnnxConfig.lang;

  if (document.activeElement !== baseUrlInput) baseUrlInput.value = settings.openAIConfig.baseUrl;
  if (document.activeElement !== apiKeyInput) apiKeyInput.value = settings.openAIConfig.apiKey;
  if (document.activeElement !== modelInput) modelInput.value = settings.openAIConfig.model;
  if (document.activeElement !== timeoutMsInput) {
    timeoutMsInput.value = String(settings.openAIConfig.timeoutMs ?? 8000);
  }

  wpmInput.value = String(settings.wpm);
  wpmValue.textContent = `${settings.wpm} WPM`;
  spotlightInput.checked = settings.spotlightMode;
  previewNextInput.checked = settings.previewNextChunk;
  naturalPacingInput.checked = settings.naturalPacing;
  hoverHighlightInput.checked = settings.hoverHighlight;
  keyboardNavigationInput.checked = settings.keyboardNavigation;

  renderSwatches(settings.themeColor);
  updateEnginePanel();
  renderSiteBar();
}

function mergePatch(
  current: Partial<ExtensionSettings>,
  patch: Partial<ExtensionSettings>
): Partial<ExtensionSettings> {
  const merged: Partial<ExtensionSettings> = { ...current, ...patch };
  const localOnnxConfig = patch.localOnnxConfig ?? current.localOnnxConfig;
  if (localOnnxConfig) merged.localOnnxConfig = localOnnxConfig;
  const openAIConfig = patch.openAIConfig ?? current.openAIConfig;
  if (openAIConfig) merged.openAIConfig = openAIConfig;
  return merged;
}

function queueSave(patch: Partial<ExtensionSettings>, delayMs = 200): void {
  pendingPatch = mergePatch(pendingPatch, patch);
  saveRevision += 1;
  if (saveTimer !== null) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    void flushSave();
  }, delayMs);
}

async function flushSave(): Promise<void> {
  if (saveTimer !== null) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }

  const patch = pendingPatch;
  pendingPatch = {};
  if (Object.keys(patch).length === 0) return;

  const revision = saveRevision;
  setSaveState('Saving…');
  try {
    const saved = await saveSettings(patch);
    if (revision !== saveRevision) return;
    settings = saved;
    hydrate();
    setSaveState('Saved');
  } catch (error) {
    if (revision !== saveRevision) return;
    setSaveState('Save failed');
    console.error('[Chunk Reader] Failed to save settings:', toErrorMessage(error));
  }
}

function requestOnnxHealth(baseUrl: string): Promise<OnnxHealthMessageResponse> {
  return new Promise<OnnxHealthMessageResponse>((resolve, reject) => {
    if (typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) {
      reject(new Error('Extension runtime is unavailable'));
      return;
    }

    try {
      chrome.runtime.sendMessage(
        { type: 'chunk-reader:onnx-health', baseUrl },
        (response: unknown) => {
          const runtimeError = chrome.runtime.lastError;
          if (runtimeError) {
            reject(new Error(runtimeError.message ?? 'Health check request failed'));
            return;
          }
          if (!response || typeof response !== 'object') {
            reject(new Error('Invalid response from service worker'));
            return;
          }
          resolve(response as OnnxHealthMessageResponse);
        }
      );
    } catch (error) {
      reject(new Error(toErrorMessage(error)));
    }
  });
}

async function testOnnxServer(): Promise<void> {
  if (onnxTestInProgress) return;

  onnxTestInProgress = true;
  testOnnxButton.disabled = true;
  setOnnxTestResult('Checking local ONNX server…', 'pending');

  try {
    await flushSave();
    const config = readLocalOnnxConfig();
    const response = await requestOnnxHealth(config.baseUrl);
    if (response.ok) {
      const modelLabel = response.data.model ?? response.data.model_file ?? response.data.status;
      const langCount = response.data.languages?.length;
      const langSuffix = typeof langCount === 'number' && langCount > 0 ? ` · ${langCount} langs` : '';
      setOnnxTestResult(
        `OK (${response.latencyMs} ms) — ${modelLabel}${langSuffix}`,
        'ok'
      );
    } else {
      setOnnxTestResult(response.error, 'error');
    }
  } catch (error) {
    setOnnxTestResult(toErrorMessage(error), 'error');
  } finally {
    onnxTestInProgress = false;
    testOnnxButton.disabled = false;
  }
}

async function testConnection(): Promise<void> {
  if (testInProgress) return;

  testInProgress = true;
  testButton.disabled = true;
  setTestResult('Testing connection…', 'pending');

  try {
    await flushSave();
    const chunker = new OpenAICompatibleChunker(readOpenAIConfig());
    const result = await chunker.testConnection();
    setTestResult(result.message, result.ok ? 'ok' : 'error');
  } catch (error) {
    setTestResult(toErrorMessage(error), 'error');
  } finally {
    testInProgress = false;
    testButton.disabled = false;
  }
}

async function detectActiveHostname(): Promise<string | null> {
  if (typeof chrome === 'undefined' || !chrome.tabs?.query) return null;
  return new Promise<string | null>((resolve) => {
    try {
      chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (chrome.runtime.lastError) {
          resolve(null);
          return;
        }
        const url = tabs[0]?.url;
        if (!url) {
          resolve(null);
          return;
        }
        try {
          const parsed = new URL(url);
          if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
            resolve(null);
            return;
          }
          resolve(normalizeHostname(parsed.hostname));
        } catch {
          resolve(null);
        }
      });
    } catch {
      resolve(null);
    }
  });
}

function bindEvents(): void {
  enabledInput.addEventListener('change', () => {
    queueSave({ enabled: enabledInput.checked }, 0);
  });

  toggleSiteButton.addEventListener('click', () => {
    if (!activeHostname) return;
    const paused = isHostDisabled(settings, activeHostname);
    const disabledHosts = paused
      ? settings.disabledHosts.filter((host) => host !== activeHostname)
      : [...settings.disabledHosts, activeHostname];
    settings = { ...settings, disabledHosts };
    renderSiteBar();
    queueSave({ disabledHosts }, 0);
  });

  for (const input of engineInputs) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      if (!isEngineType(input.value)) return;
      queueSave({ engine: input.value }, 0);
      updateEnginePanel();
    });
  }

  for (const input of granularityInputs) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      if (!isGranularity(input.value)) return;
      queueSave({ granularity: input.value }, 0);
    });
  }

  for (const input of highlightStyleInputs) {
    input.addEventListener('change', () => {
      if (!input.checked) return;
      if (!isHighlightStyle(input.value)) return;
      queueSave({ highlightStyle: input.value }, 0);
    });
  }

  const onOnnxConfigInput = (): void => {
    setOnnxTestResult('', 'pending');
    queueSave({ localOnnxConfig: readLocalOnnxConfig() }, 350);
  };
  const onOnnxSelectChange = (): void => {
    setOnnxTestResult('', 'pending');
    queueSave({ localOnnxConfig: readLocalOnnxConfig() }, 0);
  };
  onnxBaseUrlInput.addEventListener('input', onOnnxConfigInput);
  onnxLevelModeSelect.addEventListener('change', onOnnxSelectChange);
  onnxLangSelect.addEventListener('change', onOnnxSelectChange);

  testOnnxButton.addEventListener('click', () => {
    void testOnnxServer();
  });

  const onAIConfigInput = (): void => {
    setTestResult('', 'pending');
    queueSave({ openAIConfig: readOpenAIConfig() }, 400);
  };
  baseUrlInput.addEventListener('input', onAIConfigInput);
  apiKeyInput.addEventListener('input', onAIConfigInput);
  modelInput.addEventListener('input', onAIConfigInput);
  timeoutMsInput.addEventListener('input', onAIConfigInput);

  toggleKeyButton.addEventListener('click', () => {
    const show = apiKeyInput.type === 'password';
    apiKeyInput.type = show ? 'text' : 'password';
    toggleKeyButton.textContent = show ? 'Hide' : 'Show';
    toggleKeyButton.setAttribute('aria-pressed', String(show));
  });

  testButton.addEventListener('click', () => {
    void testConnection();
  });

  wpmInput.addEventListener('input', () => {
    const value = clampWpm(Number(wpmInput.value));
    wpmValue.textContent = `${value} WPM`;
    queueSave({ wpm: value }, 300);
  });

  spotlightInput.addEventListener('change', () => {
    queueSave({ spotlightMode: spotlightInput.checked }, 0);
  });

  previewNextInput.addEventListener('change', () => {
    queueSave({ previewNextChunk: previewNextInput.checked }, 0);
  });

  naturalPacingInput.addEventListener('change', () => {
    queueSave({ naturalPacing: naturalPacingInput.checked }, 0);
  });

  hoverHighlightInput.addEventListener('change', () => {
    queueSave({ hoverHighlight: hoverHighlightInput.checked }, 0);
  });

  keyboardNavigationInput.addEventListener('change', () => {
    queueSave({ keyboardNavigation: keyboardNavigationInput.checked }, 0);
  });

  for (const button of swatchButtons) {
    button.addEventListener('click', () => {
      const color = button.dataset.color;
      if (!color || !isHexColor(color)) return;
      settings = { ...settings, themeColor: color };
      renderSwatches(color);
      queueSave({ themeColor: color }, 0);
    });
  }
}

async function init(): Promise<void> {
  const [loadedSettings, hostname] = await Promise.all([getSettings(), detectActiveHostname()]);
  settings = loadedSettings;
  activeHostname = hostname;
  hydrate();
  bindEvents();
  setSaveState('Saved');

  if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {
    chrome.storage.onChanged.addListener((changes, areaName) => {
      if (areaName !== 'local' || !changes.settings) return;
      if (Object.keys(pendingPatch).length > 0 || saveTimer !== null) return;
      settings = normalizeSettings(changes.settings.newValue);
      hydrate();
    });
  }
}

void init().catch((error: unknown) => {
  console.error('[Chunk Reader] Failed to initialize popup:', toErrorMessage(error));
  setSaveState('Load failed');
});
