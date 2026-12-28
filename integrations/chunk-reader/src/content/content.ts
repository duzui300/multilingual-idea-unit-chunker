import {
  parseOnnxChunkResponse,
  type OnnxChunkResponse,
  type OnnxChunkTransport
} from '../chunker/engines/local-onnx-chunker';
import type { CompletionResponse, CompletionTransport } from '../chunker/engines/openai-transport';
import { createDefaultRegistry, type ChunkerRegistry, type ChunkResult } from '../chunker/registry';
import {
  clampWpm,
  type ExtensionSettings,
  type Granularity,
  type LocalOnnxConfig,
  type OpenAIConfig,
  type TextChunk
} from '../chunker/types';
import { hashString, LRUCache } from '../chunker/utils/lru-cache';
import { toErrorMessage } from '../chunker/utils/text';
import {
  getSettings,
  isHostDisabled,
  normalizeHostname,
  normalizeSettings,
  saveSettings
} from '../utils/storage';
import { createThrottledLogger, debounce, rafThrottle } from '../utils/throttle';
import { DomLocator, type TextBlock } from './dom-locator';
import { FloatWidget, type WidgetTone } from './float-widget';
import { Pacer, type PacingChunk } from './pacer';
import { ChunkHighlightRenderer } from './renderer';

const CHUNK_CACHE_LIMIT = 400;
const TOGGLE_GUARD_MS = 250;
const FALLBACK_NOTICE_MS = 5000;
const RESCAN_DEBOUNCE_MS = 600;
const DEFAULT_TIMEOUT_MS = 8000;
const HOVER_UNLOCK_DISTANCE_PX = 12;

const INTERACTIVE_ROLES = new Set([
  'button',
  'link',
  'menuitem',
  'tab',
  'slider',
  'switch',
  'checkbox',
  'radio'
]);

interface ActiveChunk {
  block: TextBlock;
  chunks: TextChunk[];
  index: number;
}

function findChunkIndex(chunks: TextChunk[], offset: number): number {
  if (chunks.length === 0) return -1;
  if (offset <= chunks[0].startOffset) return 0;

  let candidate = 0;
  for (let index = 0; index < chunks.length; index += 1) {
    const chunk = chunks[index];
    if (offset >= chunk.startOffset && offset < chunk.endOffset) return index;
    if (chunk.startOffset <= offset) candidate = index;
    else break;
  }
  return candidate;
}

function sameOpenAIConfig(left: OpenAIConfig, right: OpenAIConfig): boolean {
  return (
    left.baseUrl === right.baseUrl &&
    left.apiKey === right.apiKey &&
    left.model === right.model &&
    (left.timeoutMs ?? DEFAULT_TIMEOUT_MS) === (right.timeoutMs ?? DEFAULT_TIMEOUT_MS)
  );
}

function sameLocalOnnxConfig(left: LocalOnnxConfig, right: LocalOnnxConfig): boolean {
  return (
    left.baseUrl === right.baseUrl &&
    left.levelMode === right.levelMode &&
    left.lang === right.lang &&
    left.timeoutMs === right.timeoutMs
  );
}

function sanitizeSettingsForRegistry(settings: ExtensionSettings): ExtensionSettings {
  return {
    ...settings,
    openAIConfig: {
      ...settings.openAIConfig,
      apiKey: ''
    }
  };
}

function currentHostname(): string {
  try {
    return window.location.hostname || '';
  } catch {
    return '';
  }
}

function isEditableEvent(event: Event): boolean {
  for (const entry of event.composedPath()) {
    if (!(entry instanceof HTMLElement)) continue;
    if (entry.isContentEditable) return true;

    const tag = entry.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  }
  return false;
}

function isInteractiveControlEvent(event: Event): boolean {
  for (const entry of event.composedPath()) {
    if (!(entry instanceof HTMLElement)) continue;

    const tag = entry.tagName;
    if (
      tag === 'BUTTON' ||
      tag === 'SUMMARY' ||
      tag === 'VIDEO' ||
      tag === 'AUDIO' ||
      tag === 'LABEL'
    ) {
      return true;
    }
    if (tag === 'A' && entry.hasAttribute('href')) return true;

    const role = entry.getAttribute('role')?.toLowerCase();
    if (role && INTERACTIVE_ROLES.has(role)) return true;
  }
  return false;
}

function isCompletionResponse(value: unknown): value is CompletionResponse {
  if (!value || typeof value !== 'object') return false;
  const record = value as Record<string, unknown>;

  if (record.ok === true) return typeof record.content === 'string';
  if (record.ok === false) return typeof record.error === 'string';
  return false;
}

/**
 * The AI request is executed in the background service worker. Only prompt
 * messages and parameters travel from the page; baseUrl/apiKey/model are read
 * directly by the service worker from chrome.storage.local.
 */
function createBackgroundTransport(): CompletionTransport {
  return (request) =>
    new Promise<string>((resolve, reject) => {
      if (typeof chrome === 'undefined' || !chrome.runtime?.id) {
        reject(new Error('Extension runtime is unavailable'));
        return;
      }

      try {
        chrome.runtime.sendMessage(
          {
            type: 'chunk-reader:completion',
            request: {
              messages: request.messages,
              timeoutMs: request.timeoutMs,
              temperature: request.temperature,
              maxTokens: request.maxTokens
            }
          },
          (response: unknown) => {
            const runtimeError = chrome.runtime.lastError;
            if (runtimeError) {
              reject(new Error(runtimeError.message ?? 'Background request failed'));
              return;
            }
            if (!isCompletionResponse(response)) {
              reject(new Error('Invalid response from the background service worker'));
              return;
            }
            if (response.ok) resolve(response.content);
            else reject(new Error(response.error));
          }
        );
      } catch (error) {
        reject(new Error(toErrorMessage(error)));
      }
    });
}

function createBackgroundOnnxTransport(): OnnxChunkTransport {
  return (request) =>
    new Promise<OnnxChunkResponse>((resolve, reject) => {
      if (typeof chrome === 'undefined' || !chrome.runtime?.id) {
        reject(new Error('Extension runtime is unavailable'));
        return;
      }

      try {
        chrome.runtime.sendMessage(
          {
            type: 'chunk-reader:onnx-chunk',
            request: {
              text: request.text,
              lang: request.lang,
              level_mode: request.level_mode,
              granularity: request.granularity
            }
          },
          (response: unknown) => {
            const runtimeError = chrome.runtime.lastError;
            if (runtimeError) {
              reject(new Error(runtimeError.message ?? 'Background ONNX request failed'));
              return;
            }
            if (!response || typeof response !== 'object') {
              reject(new Error('Invalid ONNX response from the background service worker'));
              return;
            }
            const record = response as Record<string, unknown>;
            if (record.ok === true) {
              const parsed = parseOnnxChunkResponse(record.data);
              if (!parsed) {
                reject(new Error('Invalid ONNX chunk payload from the background service worker'));
                return;
              }
              resolve(parsed);
              return;
            }
            if (record.ok === false && typeof record.error === 'string') {
              reject(new Error(record.error));
              return;
            }
            reject(new Error('Invalid ONNX response from the background service worker'));
          }
        );
      } catch (error) {
        reject(new Error(toErrorMessage(error)));
      }
    });
}

class ChunkReaderContent {
  private readonly locator = new DomLocator();
  private readonly chunkCache = new LRUCache<string, Promise<ChunkResult>>(CHUNK_CACHE_LIMIT);
  private readonly throttledLog = createThrottledLogger(FALLBACK_NOTICE_MS);

  private settings!: ExtensionSettings;
  private registry: ChunkerRegistry | null = null;
  private renderer: ChunkHighlightRenderer | null = null;
  private widget: FloatWidget | null = null;
  private pacer: Pacer | null = null;
  private runtimeInitialized = false;
  private active: ActiveChunk | null = null;
  private enabled = false;
  private pendingWpm: number | null = null;
  private pacingStartPending = false;
  private pacingStartId = 0;
  private rechunkGeneration = 0;
  private navigationGeneration = 0;
  private navChain: Promise<void> = Promise.resolve();
  private mutationObserver: MutationObserver | null = null;
  private pointRequestId = 0;
  private lastToggleAt = 0;

  /**
   * Prevents accidental tiny mouse jitter from hijacking the active chunk
   * right after keyboard navigation; unlocks once the pointer moves deliberately.
   */
  private hoverLockedByKeyboard = false;
  private hoverLockOrigin: { x: number; y: number } | null = null;

  private readonly scheduleRescan = debounce((): void => {
    this.rescan();
  }, RESCAN_DEBOUNCE_MS);

  private readonly saveWpm = debounce((): void => {
    const wpm = this.pendingWpm;
    if (wpm === null) return;
    this.pendingWpm = null;
    this.persistSettings({ wpm }, 'save reading speed');
  }, 500);

  private readonly handleMouseMove = rafThrottle((event: MouseEvent): void => {
    if (!this.enabled || !this.settings.hoverHighlight || this.pacer?.isRunning) return;

    if (this.hoverLockedByKeyboard) {
      if (!this.hoverLockOrigin) {
        this.hoverLockOrigin = { x: event.clientX, y: event.clientY };
        return;
      }
      const dx = event.clientX - this.hoverLockOrigin.x;
      const dy = event.clientY - this.hoverLockOrigin.y;
      if (Math.hypot(dx, dy) < HOVER_UNLOCK_DISTANCE_PX) return;
      this.hoverLockedByKeyboard = false;
      this.hoverLockOrigin = null;
    }

    void this.highlightAtPoint(event.clientX, event.clientY, false);
  });

  private readonly handleClick = (event: MouseEvent): void => {
    if (!this.enabled || event.button !== 0 || event.defaultPrevented) return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (this.widget && event.composedPath().includes(this.widget.host)) return;
    if (isEditableEvent(event) || isInteractiveControlEvent(event)) return;

    const selection = window.getSelection();
    if (selection && !selection.isCollapsed && selection.toString().trim().length > 0) return;

    this.hoverLockedByKeyboard = false;
    this.hoverLockOrigin = null;
    void this.highlightAtPoint(event.clientX, event.clientY, true);
  };

  private readonly handleVisibilityChange = (): void => {
    if (document.hidden) {
      this.cancelPendingPacingStart();
      this.pacer?.pause();
    }
  };

  private readonly handleStorageChanged = (
    changes: { [key: string]: chrome.storage.StorageChange },
    areaName: string
  ): void => {
    if (areaName !== 'local' || !changes.settings) return;
    const next = normalizeSettings(changes.settings.newValue);
    this.applySettings(next);
  };

  private readonly handleRuntimeMessage = (message: unknown): void => {
    if (!message || typeof message !== 'object') return;
    const record = message as Record<string, unknown>;
    if (record.type === 'chunk-reader:toggle') this.toggleEnabled();
  };

  private readonly handleMutations = (mutations: MutationRecord[]): void => {
    if (!this.enabled) return;

    const relevant = mutations.some((mutation) => {
      const target = mutation.target;
      return !(target instanceof Element && target.closest('chunk-reader-widget'));
    });
    if (relevant) this.scheduleRescan();
  };

  private readonly handleKeyDown = (event: KeyboardEvent): void => {
    if (event.defaultPrevented) return;
    if (isEditableEvent(event)) return;

    const isToggleKey =
      event.altKey &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.shiftKey &&
      (event.code === 'KeyC' || event.key.toLowerCase() === 'c');

    if (isToggleKey) {
      if (event.repeat) return;
      event.preventDefault();
      event.stopPropagation();
      this.toggleEnabled();
      return;
    }

    if (!this.enabled || !this.runtimeInitialized) return;
    if (this.widget && event.composedPath().includes(this.widget.host)) return;

    // Never hijack browser shortcuts using Alt, Ctrl, or Meta.
    if (event.altKey || event.ctrlKey || event.metaKey) return;

    if (event.key === 'Escape' && !event.shiftKey) {
      this.cancelPendingPacingStart();
      this.cancelInFlightNavigation();
      this.pacer?.pause();
      this.active = null;
      this.renderer?.clear();
      this.widget?.setProgress(null);
      return;
    }

    if (!this.settings.keyboardNavigation) return;

    if (event.shiftKey) {
      if (event.key === 'ArrowRight') {
        event.preventDefault();
        this.lockHoverAfterKeyboard();
        this.pacer?.pause();
        void this.navigateBlock(1);
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault();
        this.lockHoverAfterKeyboard();
        this.pacer?.pause();
        void this.navigateBlock(-1);
      }
      return;
    }

    switch (event.key) {
      case 'ArrowRight':
        event.preventDefault();
        this.lockHoverAfterKeyboard();
        this.pacer?.pause();
        void this.navigate(1);
        break;
      case 'ArrowLeft':
        event.preventDefault();
        this.lockHoverAfterKeyboard();
        this.pacer?.pause();
        void this.navigate(-1);
        break;
      case 'ArrowUp':
        if (this.pacer?.isRunning) {
          event.preventDefault();
          this.changeWpm(this.settings.wpm + 25);
        }
        break;
      case 'ArrowDown':
        if (this.pacer?.isRunning) {
          event.preventDefault();
          this.changeWpm(this.settings.wpm - 25);
        }
        break;
      case ']':
        if ((this.active || this.pacer?.isRunning) && !isInteractiveControlEvent(event)) {
          event.preventDefault();
          this.changeWpm(this.settings.wpm + 25);
        }
        break;
      case '[':
        if ((this.active || this.pacer?.isRunning) && !isInteractiveControlEvent(event)) {
          event.preventDefault();
          this.changeWpm(this.settings.wpm - 25);
        }
        break;
      case 's':
      case 'S':
        if (
          !event.repeat &&
          (this.active || this.pacer?.isRunning) &&
          !isInteractiveControlEvent(event)
        ) {
          event.preventDefault();
          this.toggleSpotlight();
        }
        break;
      case ' ':
      case 'Spacebar':
        if (event.repeat || isInteractiveControlEvent(event)) return;
        event.preventDefault();
        this.togglePacer();
        break;
      default:
        break;
    }
  };

  async init(): Promise<void> {
    this.settings = await getSettings();
    this.installGlobalListeners();

    if (this.shouldBeActive(this.settings)) this.activate();
    else this.reportState();
  }

  private shouldBeActive(settings: ExtensionSettings): boolean {
    return settings.enabled && !isHostDisabled(settings, currentHostname());
  }

  private lockHoverAfterKeyboard(): void {
    this.hoverLockedByKeyboard = true;
    this.hoverLockOrigin = null;
    this.pointRequestId += 1;
    this.cancelPendingPacingStart();
  }

  private cancelInFlightNavigation(): void {
    this.navigationGeneration += 1;
  }

  private installGlobalListeners(): void {
    document.addEventListener('keydown', this.handleKeyDown, true);

    if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {
      chrome.storage.onChanged.addListener(this.handleStorageChanged);
    }
    if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
      chrome.runtime.onMessage.addListener(this.handleRuntimeMessage);
    }
  }

  private ensureRuntimeInitialized(): void {
    if (this.runtimeInitialized) return;
    this.runtimeInitialized = true;

    this.registry = createDefaultRegistry(
      sanitizeSettingsForRegistry(this.settings),
      createBackgroundTransport(),
      createBackgroundOnnxTransport()
    );

    this.renderer = new ChunkHighlightRenderer();
    this.renderer.setThemeColor(this.settings.themeColor);
    this.renderer.setHighlightStyle(this.settings.highlightStyle);
    this.renderer.setSpotlight(this.settings.spotlightMode);
    this.renderer.setPreviewNext(this.settings.previewNextChunk);

    this.pacer = new Pacer(
      this.settings.wpm,
      () => {
        void this.handlePacerTick();
      },
      (running) => {
        this.widget?.setPlaying(running);
        if (!running) this.cancelInFlightNavigation();
      },
      this.settings.naturalPacing
    );

    const presentation = this.enginePresentation();
    this.widget = new FloatWidget(
      {
        playing: false,
        wpm: this.settings.wpm,
        granularity: this.settings.granularity,
        spotlight: this.settings.spotlightMode,
        collapsed: false,
        progress: null,
        engineLabel: presentation.label,
        engineTone: presentation.tone
      },
      {
        onTogglePacer: () => this.togglePacer(),
        onWpmChange: (wpm) => this.changeWpm(wpm),
        onGranularityChange: (granularity) => this.changeGranularity(granularity),
        onToggleSpotlight: () => this.toggleSpotlight(),
        onDisable: () => {
          if (this.enabled) this.toggleEnabled();
        }
      }
    );

    this.widget.mount();
    this.widget.hide();

    document.addEventListener('mousemove', this.handleMouseMove, { passive: true });
    document.addEventListener('click', this.handleClick);
    document.addEventListener('visibilitychange', this.handleVisibilityChange);
    this.mutationObserver = new MutationObserver(this.handleMutations);
  }

  private activate(): void {
    this.ensureRuntimeInitialized();
    this.enabled = true;
    this.locator.refresh();

    const root = document.body ?? document.documentElement;
    if (root && this.mutationObserver) {
      this.mutationObserver.observe(root, {
        childList: true,
        subtree: true,
        characterData: true
      });
    }

    this.widget?.show();
    this.widget?.setWpm(this.settings.wpm);
    this.widget?.setGranularity(this.settings.granularity);
    this.widget?.setSpotlight(this.settings.spotlightMode);
    this.widget?.setPlaying(this.pacer?.isRunning ?? false);

    if (this.renderer && !this.renderer.isSupported) {
      this.widget?.setEngineStatus(
        'Unsupported',
        'error',
        'This browser does not support the CSS Custom Highlight API (Chrome/Edge 105+ required).'
      );
    } else {
      const presentation = this.enginePresentation();
      this.widget?.setEngineStatus(presentation.label, presentation.tone);
    }

    this.reportState();
  }

  private deactivate(): void {
    this.enabled = false;
    this.scheduleRescan.cancel();
    this.mutationObserver?.disconnect();
    this.cancelPendingPacingStart();
    this.pacer?.pause();
    this.active = null;
    this.renderer?.clear();
    this.widget?.setProgress(null);
    this.widget?.hide();
    this.reportState();
  }

  private toggleEnabled(): void {
    const now = Date.now();
    if (now - this.lastToggleAt < TOGGLE_GUARD_MS) return;
    this.lastToggleAt = now;

    const host = normalizeHostname(currentHostname());

    // If this specific site is paused, Alt+C resumes it without toggling global off.
    if (!this.enabled && this.settings.enabled && host && isHostDisabled(this.settings, host)) {
      const disabledHosts = this.settings.disabledHosts.filter((entry) => entry !== host);
      this.settings = { ...this.settings, disabledHosts };
      this.activate();
      this.persistSettings({ disabledHosts }, 'update paused sites');
      return;
    }

    const enabled = !this.settings.enabled;
    this.settings = { ...this.settings, enabled };

    if (this.shouldBeActive(this.settings)) this.activate();
    else this.deactivate();

    this.persistSettings({ enabled }, 'save enabled state');
  }

  private toggleSpotlight(): void {
    const spotlightMode = !this.settings.spotlightMode;
    this.settings = { ...this.settings, spotlightMode };
    this.renderer?.setSpotlight(spotlightMode);
    this.widget?.setSpotlight(spotlightMode);
    this.refreshActiveRender();

    this.persistSettings({ spotlightMode }, 'save spotlight setting');
  }

  private applySettings(next: ExtensionSettings): void {
    const previous = this.settings;
    this.settings = next;

    const nextActive = this.shouldBeActive(next);

    if (!this.runtimeInitialized) {
      if (nextActive) this.activate();
      return;
    }

    const openAIConfigChanged = !sameOpenAIConfig(next.openAIConfig, previous.openAIConfig);
    const onnxConfigChanged = !sameLocalOnnxConfig(
      next.localOnnxConfig,
      previous.localOnnxConfig
    );
    const engineChanged =
      next.engine !== previous.engine ||
      (openAIConfigChanged &&
        (next.engine === 'openai-compatible' || previous.engine === 'openai-compatible')) ||
      (onnxConfigChanged &&
        (next.engine === 'local-onnx' || previous.engine === 'local-onnx'));
    const granularityChanged = next.granularity !== previous.granularity;

    if (engineChanged) {
      this.registry = createDefaultRegistry(
        sanitizeSettingsForRegistry(next),
        createBackgroundTransport(),
        createBackgroundOnnxTransport()
      );
      this.chunkCache.clear();
      const presentation = this.enginePresentation();
      this.widget?.setEngineStatus(presentation.label, presentation.tone);
    }

    if (granularityChanged) {
      this.chunkCache.clear();
      this.widget?.setGranularity(next.granularity);
    }

    if (engineChanged || granularityChanged) {
      void this.rechunkActive();
    }

    if (next.themeColor !== previous.themeColor) {
      this.renderer?.setThemeColor(next.themeColor);
    }

    if (next.highlightStyle !== previous.highlightStyle) {
      this.renderer?.setHighlightStyle(next.highlightStyle);
    }

    if (next.spotlightMode !== previous.spotlightMode) {
      this.renderer?.setSpotlight(next.spotlightMode);
      this.widget?.setSpotlight(next.spotlightMode);
      this.refreshActiveRender();
    }

    if (next.previewNextChunk !== previous.previewNextChunk) {
      this.renderer?.setPreviewNext(next.previewNextChunk);
      this.refreshActiveRender();
    }

    if (next.naturalPacing !== previous.naturalPacing) {
      this.pacer?.setNaturalPacing(next.naturalPacing);
    }

    if (next.wpm !== previous.wpm) {
      this.pacer?.setWpm(next.wpm);
      this.widget?.setWpm(next.wpm);
    }

    if (nextActive !== this.enabled) {
      if (nextActive) this.activate();
      else this.deactivate();
    }
  }

  private enginePresentation(): { label: string; tone: WidgetTone } {
    if (this.settings.engine === 'local-onnx') return { label: 'ONNX', tone: 'ok' };
    if (this.settings.engine === 'openai-compatible') return { label: 'AI', tone: 'ok' };
    if (this.settings.engine === 'spacy') return { label: 'spaCy', tone: 'warn' };
    return { label: 'Local', tone: 'ok' };
  }

  private changeWpm(wpm: number): void {
    const value = clampWpm(wpm);
    if (value !== this.settings.wpm) {
      this.settings = { ...this.settings, wpm: value };
      this.pacer?.setWpm(value);
      this.pendingWpm = value;
      this.saveWpm();
    }
    this.widget?.setWpm(value);
  }

  private persistSettings(patch: Partial<ExtensionSettings>, label: string): void {
    let payload = patch;
    if (this.pendingWpm !== null) {
      payload = { ...patch, wpm: this.pendingWpm };
      this.pendingWpm = null;
      this.saveWpm.cancel();
    }
    void saveSettings(payload).catch((error: unknown) => {
      console.warn(`[Chunk Reader] Failed to ${label}:`, toErrorMessage(error));
    });
  }

  private changeGranularity(granularity: Granularity): void {
    if (granularity === this.settings.granularity) {
      this.widget?.setGranularity(granularity);
      return;
    }

    this.settings = { ...this.settings, granularity };
    this.chunkCache.clear();
    this.widget?.setGranularity(granularity);
    void this.rechunkActive();

    this.persistSettings({ granularity }, 'save granularity');
  }

  private async rechunkActive(): Promise<void> {
    const active = this.active;
    if (!active) return;

    const generation = ++this.rechunkGeneration;
    const element = active.block.element;

    let chunks: TextChunk[];
    try {
      chunks = await this.getChunks(active.block);
    } catch {
      return;
    }

    if (generation !== this.rechunkGeneration) return;

    const current = this.active;
    if (!current || current.block.element !== element) return;

    const offset = current.chunks[current.index]?.startOffset ?? 0;
    const index = findChunkIndex(chunks, offset);
    if (index < 0) {
      this.active = null;
      this.renderer?.clear();
      this.widget?.setProgress(null);
      return;
    }
    this.setActive(current.block, chunks, index, false);
  }

  private getChunks(block: TextBlock): Promise<TextChunk[]> {
    if (!this.registry) return Promise.resolve([]);

    const granularity = this.settings.granularity;
    const engineId = this.registry.getActiveEngineId();
    const key = `${engineId}:${granularity}:${hashString(block.text)}`;

    const cached = this.chunkCache.get(key);
    if (cached) {
      return cached.then((result) => {
        this.handleEngineResult(result);
        return result.chunks;
      });
    }

    const promise = this.registry
      .chunk(block.text, { granularity })
      .then((result: ChunkResult) => {
        // Do not cache transient AI fallback results so recovery restores AI chunking.
        if (result.fallbackFrom) {
          this.chunkCache.delete(key);
        }
        return result;
      })
      .catch((error: unknown) => {
        this.chunkCache.delete(key);
        this.handleChunkFailure(error);
        throw error;
      });

    this.chunkCache.set(key, promise);
    return promise.then((result) => {
      this.handleEngineResult(result);
      return result.chunks;
    });
  }

  private async tryGetChunks(block: TextBlock): Promise<TextChunk[]> {
    try {
      return await this.getChunks(block);
    } catch {
      return [];
    }
  }

  private handleEngineResult(result: ChunkResult): void {
    if (result.fallbackFrom) {
      const detail = result.error ?? 'AI engine unavailable';
      this.throttledLog('engine-fallback', () => {
        console.warn(`[Chunk Reader] Falling back to local rules. ${detail}`);
      });
      this.widget?.setEngineStatus(
        'Fallback',
        'warn',
        `${result.engineName} unavailable — using local rules. ${detail}`
      );
      return;
    }

    const labels: Record<string, string> = {
      'local-onnx': 'ONNX',
      'local-rule': 'Local',
      'openai-compatible': 'AI',
      spacy: 'spaCy'
    };
    this.widget?.setEngineStatus(
      labels[result.engineId] ?? result.engineName,
      'ok',
      result.engineName
    );
  }

  private handleChunkFailure(error: unknown): void {
    const message = toErrorMessage(error);
    this.throttledLog('chunk-failure', () => {
      console.error('[Chunk Reader] Chunking failed:', message);
    });
    this.widget?.setEngineStatus('Error', 'error', message);
  }

  private async highlightAtPoint(x: number, y: number, fromClick: boolean): Promise<void> {
    if (!this.enabled) return;
    if (!fromClick && (!this.settings.hoverHighlight || this.pacer?.isRunning)) return;

    const granularity = this.settings.granularity;
    const hit = this.locator.hitTest(x, y);
    if (!hit) return;

    const requestId = ++this.pointRequestId;

    let chunks: TextChunk[];
    try {
      chunks = await this.getChunks(hit.block);
    } catch {
      return;
    }

    if (
      requestId !== this.pointRequestId ||
      !this.enabled ||
      (!fromClick && (!this.settings.hoverHighlight || this.pacer?.isRunning)) ||
      granularity !== this.settings.granularity ||
      !hit.block.element.isConnected
    ) {
      return;
    }

    const offset = hit.block.map.offsetFor(hit.node, hit.offset);
    if (offset === null) return;

    const index = findChunkIndex(chunks, offset);
    if (index < 0) return;

    this.setActive(hit.block, chunks, index, false);

    if (fromClick && this.pacer?.isRunning && this.active) {
      this.pacer.schedule(this.pacingPayload(this.active));
      this.prefetchNextBlock();
    }
  }

  private pacingPayload(active: ActiveChunk): PacingChunk {
    const chunk = active.chunks[active.index];
    return {
      wordCount: chunk?.wordCount ?? 1,
      text: chunk?.text,
      isBlockBoundary: active.index === active.chunks.length - 1
    };
  }

  private togglePacer(): void {
    if (!this.pacer) return;
    if (this.pacer.isRunning) {
      this.pacer.pause();
      return;
    }
    if (this.pacingStartPending) {
      this.cancelPendingPacingStart();
      return;
    }
    void this.startPacing();
  }

  private cancelPendingPacingStart(): void {
    if (!this.pacingStartPending) return;
    this.pacingStartId += 1;
    this.pacingStartPending = false;
  }

  private async startPacing(): Promise<void> {
    if (!this.enabled || !this.pacer || this.pacer.isRunning || this.pacingStartPending) return;

    const startId = ++this.pacingStartId;
    this.pacingStartPending = true;
    try {
      if (!this.active) {
        const moved = await this.navigate(1);
        if (!moved || startId !== this.pacingStartId) return;
      }

      if (
        !this.enabled ||
        !this.active ||
        this.pacer.isRunning ||
        startId !== this.pacingStartId
      ) {
        return;
      }

      this.pacer.start(this.pacingPayload(this.active));
      this.prefetchNextBlock();
    } finally {
      if (startId === this.pacingStartId) this.pacingStartPending = false;
    }
  }

  private async handlePacerTick(): Promise<void> {
    if (!this.pacer?.isRunning) return;
    const generation = this.navigationGeneration;
    const moved = await this.navigate(1);
    if (!this.pacer?.isRunning || generation !== this.navigationGeneration) return;

    if (!moved || !this.active) {
      this.pacer.pause();
      return;
    }

    this.pacer.schedule(this.pacingPayload(this.active));
    this.prefetchNextBlock();
  }

  private navigate(delta: number): Promise<boolean> {
    const generation = this.navigationGeneration;
    const run = this.navChain.then(() => this.performStep(delta, generation));
    this.navChain = run.then(
      () => undefined,
      () => undefined
    );
    return run;
  }

  private navigateBlock(delta: number): Promise<boolean> {
    const generation = this.navigationGeneration;
    const run = this.navChain.then(() => this.performBlockStep(delta, generation));
    this.navChain = run.then(
      () => undefined,
      () => undefined
    );
    return run;
  }

  private async performBlockStep(delta: number, generation: number): Promise<boolean> {
    if (!this.enabled || generation !== this.navigationGeneration) return false;
    const blocks = this.locator.getBlocks();
    if (blocks.length === 0) return false;

    const direction = delta >= 0 ? 1 : -1;
    let startIndex: number;

    if (!this.active) {
      const viewportIndex = this.locator.findViewportBlockIndex();
      startIndex =
        viewportIndex >= 0 ? viewportIndex + direction : direction > 0 ? 0 : blocks.length - 1;
    } else {
      const currentIdx = blocks.findIndex((b) => b.element === this.active?.block.element);
      startIndex =
        currentIdx >= 0 ? currentIdx + direction : direction > 0 ? 0 : blocks.length - 1;
    }

    for (let i = startIndex; i >= 0 && i < blocks.length; i += direction) {
      const block = blocks[i];
      const chunks = await this.tryGetChunks(block);
      if (!this.enabled || generation !== this.navigationGeneration) return false;
      if (chunks.length === 0) continue;
      this.setActive(block, chunks, 0, true);
      return true;
    }
    return false;
  }

  private async performStep(delta: number, generation: number): Promise<boolean> {
    if (!this.enabled || generation !== this.navigationGeneration) return false;

    const blocks = this.locator.getBlocks();
    if (blocks.length === 0) return false;

    if (!this.active) {
      const viewportIndex = this.locator.findViewportBlockIndex();
      const startIndex = viewportIndex >= 0 ? viewportIndex : delta >= 0 ? 0 : blocks.length - 1;
      const direction = delta >= 0 ? 1 : -1;

      for (let i = startIndex; i >= 0 && i < blocks.length; i += direction) {
        const block = blocks[i];
        const chunks = await this.tryGetChunks(block);
        if (!this.enabled || generation !== this.navigationGeneration) return false;
        if (chunks.length === 0) continue;

        const index = delta >= 0 ? 0 : chunks.length - 1;
        this.setActive(block, chunks, index, true);
        return true;
      }
      return false;
    }

    const active = this.active;

    if (delta > 0 && active.index + 1 < active.chunks.length) {
      this.setActive(active.block, active.chunks, active.index + 1, true);
      return true;
    }
    if (delta < 0 && active.index > 0) {
      this.setActive(active.block, active.chunks, active.index - 1, true);
      return true;
    }

    const activeBlockIndex = blocks.findIndex(
      (block) => block.element === active.block.element
    );
    const direction = delta > 0 ? 1 : -1;
    const startIndex =
      activeBlockIndex >= 0 ? activeBlockIndex + direction : delta > 0 ? 0 : blocks.length - 1;

    for (let index = startIndex; index >= 0 && index < blocks.length; index += direction) {
      const block = blocks[index];
      const chunks = await this.tryGetChunks(block);
      if (!this.enabled || generation !== this.navigationGeneration) return false;
      if (chunks.length === 0) continue;

      const chunkIndex = delta > 0 ? 0 : chunks.length - 1;
      this.setActive(block, chunks, chunkIndex, true);
      return true;
    }

    return false;
  }

  private prefetchNextBlock(): void {
    const active = this.active;
    if (!active) return;

    const blocks = this.locator.getBlocks();
    const index = blocks.findIndex((block) => block.element === active.block.element);
    if (index < 0 || index + 1 >= blocks.length) return;

    void this.tryGetChunks(blocks[index + 1]);
  }

  private updateProgress(block: TextBlock, chunkIndex: number, totalChunks: number): void {
    const blocks = this.locator.getBlocks();
    if (blocks.length === 0 || totalChunks <= 0) {
      this.widget?.setProgress(null);
      return;
    }
    const blockIndex = blocks.findIndex((candidate) => candidate.element === block.element);
    if (blockIndex < 0) return;

    const withinBlock = (chunkIndex + 1) / totalChunks;
    const ratio = (blockIndex + withinBlock) / blocks.length;
    this.widget?.setProgress(ratio);
  }

  private setActive(block: TextBlock, chunks: TextChunk[], index: number, scroll: boolean): void {
    const chunk = chunks[index];
    if (!chunk) return;

    this.active = { block, chunks, index };
    this.renderer?.setSurfaceElement(block.element);

    const ranges = block.map.toRanges(chunk.startOffset, chunk.endOffset);
    const nextChunk = this.settings.previewNextChunk ? chunks[index + 1] : undefined;
    const nextRanges = nextChunk
      ? block.map.toRanges(nextChunk.startOffset, nextChunk.endOffset)
      : [];

    const dimRanges: Range[] = [];
    if (this.settings.spotlightMode) {
      dimRanges.push(...block.map.toRanges(0, chunk.startOffset));
      const dimAfter = nextChunk ? nextChunk.endOffset : chunk.endOffset;
      if (dimAfter < block.text.length) {
        dimRanges.push(...block.map.toRanges(dimAfter, block.text.length));
      }
    }

    this.renderer?.render(ranges, dimRanges, nextRanges);
    this.updateProgress(block, index, chunks.length);

    if (scroll && ranges.length > 0) this.ensureVisible(block, ranges[0]);
  }

  private refreshActiveRender(): void {
    const active = this.active;
    if (!active) return;
    this.setActive(active.block, active.chunks, active.index, false);
  }

  private ensureVisible(block: TextBlock, range: Range): void {
    const rects = range.getClientRects();
    const rect = rects[0] ?? range.getBoundingClientRect();
    if (!rect || (rect.width === 0 && rect.height === 0)) return;

    const viewportHeight = window.innerHeight;
    if (rect.top >= viewportHeight * 0.18 && rect.bottom <= viewportHeight * 0.72) return;

    const reduceMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const behavior: ScrollBehavior = reduceMotion ? 'auto' : 'smooth';

    const targetDelta = rect.top + rect.height / 2 - viewportHeight * 0.34;
    if (Number.isFinite(targetDelta) && Math.abs(targetDelta) > 1) {
      window.scrollBy({ top: targetDelta, behavior });
      return;
    }

    block.element.scrollIntoView({
      behavior,
      block: 'center',
      inline: 'nearest'
    });
  }

  private rescan(): void {
    if (!this.enabled) return;

    const active = this.active;
    this.locator.refresh();

    if (!active) return;

    const updated = this.locator
      .getBlocks()
      .find((block) => block.element === active.block.element);

    if (!updated || updated.text !== active.block.text) {
      this.pacer?.pause();
      this.active = null;
      this.renderer?.clear();
      this.widget?.setProgress(null);
      return;
    }

    const index = findChunkIndex(active.chunks, active.chunks[active.index]?.startOffset ?? 0);
    if (index < 0) {
      this.pacer?.pause();
      this.active = null;
      this.renderer?.clear();
      this.widget?.setProgress(null);
      return;
    }

    this.setActive(updated, active.chunks, index, false);
  }

  private reportState(): void {
    try {
      if (typeof chrome === 'undefined' || !chrome.runtime?.id) return;
      chrome.runtime.sendMessage(
        { type: 'chunk-reader:state', enabled: this.enabled },
        () => {
          void chrome.runtime.lastError;
        }
      );
    } catch {
      // The extension context may have been invalidated by a reload.
    }
  }
}

async function main(): Promise<void> {
  try {
    const controller = new ChunkReaderContent();
    await controller.init();
    console.info('[Chunk Reader] Ready. Alt+C toggles reading mode; Space starts the pacer.');
  } catch (error) {
    console.error('[Chunk Reader] Failed to initialize:', error);
  }
}

void main();
