import {
  clampWpm,
  DEFAULT_SETTINGS,
  ONNX_LANGUAGES,
  type EngineType,
  type ExtensionSettings,
  type Granularity,
  type HighlightStyle,
  type OnnxLang,
  type OnnxLevelMode
} from '../chunker/types';
import { isRecord } from '../chunker/utils/text';

const SETTINGS_KEY = 'settings';
const DEFAULT_TIMEOUT_MS = 8000;
const MIN_TIMEOUT_MS = 1000;
const MAX_TIMEOUT_MS = 30000;
const MAX_DISABLED_HOSTS = 200;

const HEX_COLOR = /^#(?:[0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;

let memorySettings: ExtensionSettings = cloneSettings(DEFAULT_SETTINGS);
let saveQueue: Promise<ExtensionSettings> = Promise.resolve(cloneSettings(DEFAULT_SETTINGS));

function cloneSettings(settings: ExtensionSettings): ExtensionSettings {
  return {
    ...settings,
    disabledHosts: [...settings.disabledHosts],
    localOnnxConfig: { ...settings.localOnnxConfig },
    openAIConfig: { ...settings.openAIConfig }
  };
}

function getStorageArea(): chrome.storage.StorageArea | null {
  try {
    if (typeof chrome !== 'undefined' && chrome.storage?.local) {
      return chrome.storage.local;
    }
  } catch {
    // Not running in an extension context.
  }
  return null;
}

export function isEngineType(value: unknown): value is EngineType {
  return (
    value === 'local-onnx' ||
    value === 'local-rule' ||
    value === 'openai-compatible' ||
    value === 'spacy'
  );
}

export function isOnnxLevelMode(value: unknown): value is OnnxLevelMode {
  return value === 'auto' || value === 'fine' || value === 'coarse';
}

export function isOnnxLang(value: unknown): value is OnnxLang {
  return typeof value === 'string' && (ONNX_LANGUAGES as readonly string[]).includes(value);
}

export function isGranularity(value: unknown): value is Granularity {
  return value === 'short' || value === 'standard' || value === 'long';
}

export function isHighlightStyle(value: unknown): value is HighlightStyle {
  return value === 'background' || value === 'underline';
}

export function isHexColor(value: unknown): value is string {
  return typeof value === 'string' && HEX_COLOR.test(value);
}

export function normalizeHostname(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim().toLowerCase().replace(/^www\./, '');
  if (!trimmed || /\s/.test(trimmed)) return null;
  return trimmed;
}

export function isHostDisabled(settings: ExtensionSettings, hostname: string): boolean {
  const normalized = normalizeHostname(hostname);
  if (!normalized) return false;
  return settings.disabledHosts.includes(normalized);
}

function normalizeDisabledHosts(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  const result: string[] = [];
  for (const item of raw) {
    const normalized = normalizeHostname(item);
    if (!normalized || seen.has(normalized)) continue;
    seen.add(normalized);
    result.push(normalized);
    if (result.length >= MAX_DISABLED_HOSTS) break;
  }
  return result;
}

function clampTimeout(value: unknown): number {
  const numeric = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(numeric)) return DEFAULT_TIMEOUT_MS;
  return Math.min(MAX_TIMEOUT_MS, Math.max(MIN_TIMEOUT_MS, Math.round(numeric)));
}

/** Validates and fills defaults for anything read from chrome.storage. */
export function normalizeSettings(raw: unknown): ExtensionSettings {
  const input = isRecord(raw) ? raw : {};
  const localOnnx = isRecord(input.localOnnxConfig) ? input.localOnnxConfig : {};
  const openAI = isRecord(input.openAIConfig) ? input.openAIConfig : {};

  const onnxBaseUrl =
    typeof localOnnx.baseUrl === 'string' && localOnnx.baseUrl.trim().length > 0
      ? localOnnx.baseUrl.trim()
      : DEFAULT_SETTINGS.localOnnxConfig.baseUrl;

  const baseUrl =
    typeof openAI.baseUrl === 'string' && openAI.baseUrl.trim().length > 0
      ? openAI.baseUrl.trim()
      : DEFAULT_SETTINGS.openAIConfig.baseUrl;
  const model =
    typeof openAI.model === 'string' && openAI.model.trim().length > 0
      ? openAI.model.trim()
      : DEFAULT_SETTINGS.openAIConfig.model;

  return {
    enabled: typeof input.enabled === 'boolean' ? input.enabled : DEFAULT_SETTINGS.enabled,
    engine: isEngineType(input.engine) ? input.engine : DEFAULT_SETTINGS.engine,
    granularity: isGranularity(input.granularity)
      ? input.granularity
      : DEFAULT_SETTINGS.granularity,
    themeColor: isHexColor(input.themeColor) ? input.themeColor : DEFAULT_SETTINGS.themeColor,
    highlightStyle: isHighlightStyle(input.highlightStyle)
      ? input.highlightStyle
      : DEFAULT_SETTINGS.highlightStyle,
    spotlightMode:
      typeof input.spotlightMode === 'boolean'
        ? input.spotlightMode
        : DEFAULT_SETTINGS.spotlightMode,
    previewNextChunk:
      typeof input.previewNextChunk === 'boolean'
        ? input.previewNextChunk
        : DEFAULT_SETTINGS.previewNextChunk,
    naturalPacing:
      typeof input.naturalPacing === 'boolean'
        ? input.naturalPacing
        : DEFAULT_SETTINGS.naturalPacing,
    hoverHighlight:
      typeof input.hoverHighlight === 'boolean'
        ? input.hoverHighlight
        : DEFAULT_SETTINGS.hoverHighlight,
    keyboardNavigation:
      typeof input.keyboardNavigation === 'boolean'
        ? input.keyboardNavigation
        : DEFAULT_SETTINGS.keyboardNavigation,
    wpm: clampWpm(input.wpm ?? DEFAULT_SETTINGS.wpm),
    disabledHosts: normalizeDisabledHosts(input.disabledHosts),
    localOnnxConfig: {
      baseUrl: onnxBaseUrl,
      levelMode: isOnnxLevelMode(localOnnx.levelMode)
        ? localOnnx.levelMode
        : DEFAULT_SETTINGS.localOnnxConfig.levelMode,
      lang: isOnnxLang(localOnnx.lang) ? localOnnx.lang : DEFAULT_SETTINGS.localOnnxConfig.lang,
      timeoutMs: clampTimeout(localOnnx.timeoutMs)
    },
    openAIConfig: {
      baseUrl,
      apiKey: typeof openAI.apiKey === 'string' ? openAI.apiKey : '',
      model,
      timeoutMs: clampTimeout(openAI.timeoutMs)
    }
  };
}

export async function getSettings(): Promise<ExtensionSettings> {
  const area = getStorageArea();
  if (!area) return cloneSettings(memorySettings);

  const stored = await new Promise<unknown>((resolve) => {
    try {
      area.get(SETTINGS_KEY, (items) => {
        if (chrome.runtime.lastError) {
          console.warn('[Chunk Reader] Failed to read settings:', chrome.runtime.lastError.message);
          resolve(undefined);
          return;
        }
        resolve((items as Record<string, unknown> | undefined)?.[SETTINGS_KEY]);
      });
    } catch (error) {
      console.warn('[Chunk Reader] Failed to read settings:', error);
      resolve(undefined);
    }
  });

  memorySettings = normalizeSettings(stored);
  return cloneSettings(memorySettings);
}

export function saveSettings(
  patch: Partial<ExtensionSettings>
): Promise<ExtensionSettings> {
  const run = saveQueue.then(
    () => performSaveSettings(patch),
    () => performSaveSettings(patch)
  );
  saveQueue = run.catch(() => cloneSettings(memorySettings));
  return run;
}

async function performSaveSettings(
  patch: Partial<ExtensionSettings>
): Promise<ExtensionSettings> {
  const current = await getSettings();
  const updated = normalizeSettings({
    ...current,
    ...patch,
    localOnnxConfig: {
      ...current.localOnnxConfig,
      ...(patch.localOnnxConfig ?? {})
    },
    openAIConfig: {
      ...current.openAIConfig,
      ...(patch.openAIConfig ?? {})
    }
  });

  memorySettings = updated;

  const area = getStorageArea();
  if (!area) return cloneSettings(updated);

  await new Promise<void>((resolve, reject) => {
    try {
      area.set({ [SETTINGS_KEY]: updated }, () => {
        if (chrome.runtime.lastError) {
          reject(new Error(chrome.runtime.lastError.message ?? 'Failed to save settings'));
          return;
        }
        resolve();
      });
    } catch (error) {
      reject(error instanceof Error ? error : new Error('Failed to save settings'));
    }
  });

  return cloneSettings(updated);
}
