import type { IChunkerEngine } from '../base';
import {
  ONNX_LANGUAGES,
  type ChunkOptions,
  type Granularity,
  type LocalOnnxConfig,
  type OnnxLang,
  type OnnxLevelMode,
  type ResolvedOnnxLevelMode,
  type TextChunk
} from '../types';
import { hashString, LRUCache } from '../utils/lru-cache';
import { countWords, isRecord, toErrorMessage, truncate } from '../utils/text';

export interface OnnxChunkRequest {
  text: string;
  lang: OnnxLang;
  level_mode: OnnxLevelMode;
  granularity: Granularity;
}

export interface OnnxChunkItem {
  text: string;
  startOffset: number;
  endOffset: number;
  wordCount: number;
  endLevel?: number;
}

export interface OnnxChunkResponse {
  lang: string;
  level_mode: OnnxLevelMode;
  mode?: string;
  latency_ms: number;
  chunks: OnnxChunkItem[];
  breaks?: unknown[];
}

export interface OnnxHealthResponse {
  status: string;
  model?: string;
  model_file?: string;
  languages?: string[];
}

export type OnnxChunkTransport = (request: OnnxChunkRequest) => Promise<OnnxChunkResponse>;

export type OnnxChunkMessageResponse =
  | { ok: true; data: OnnxChunkResponse }
  | { ok: false; error: string };

export type OnnxHealthMessageResponse =
  | { ok: true; data: OnnxHealthResponse; latencyMs: number }
  | { ok: false; error: string };

const CACHE_CAPACITY = 200;
const MAX_INPUT_CHARS = 12000;
const DEFAULT_TIMEOUT_MS = 8000;
const MIN_TIMEOUT_MS = 1000;
const MAX_TIMEOUT_MS = 30000;

function isLoopbackHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  if (lower === 'localhost' || lower === '::1' || lower === '[::1]') return true;
  const match = /^127\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(lower);
  if (!match) return false;
  return match.slice(1).every((part) => Number(part) <= 255);
}

export function buildLocalOnnxUrl(baseUrl: string, endpoint: '/chunk' | '/health'): string {
  const trimmed = baseUrl.trim();
  if (!trimmed) throw new Error('Local ONNX server URL is empty');

  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error('Local ONNX server URL is not a valid URL');
  }

  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error('Local ONNX server URL must use http or https');
  }

  if (!isLoopbackHostname(url.hostname)) {
    throw new Error('Local ONNX server URL must target a loopback address (127.0.0.1, localhost, or ::1)');
  }

  const basePath = url.pathname
    .replace(/\/+$/, '')
    .replace(/\/(?:chunk|health)$/i, '');
  url.pathname = `${basePath}${endpoint}`;
  url.search = '';
  url.hash = '';
  return url.toString();
}

export function resolveOnnxLevelMode(
  levelMode: OnnxLevelMode,
  _granularity: Granularity
): ResolvedOnnxLevelMode {
  if (levelMode === 'fine' || levelMode === 'coarse') return levelMode;
  return 'auto';
}

function clampTimeout(value: number | undefined): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return DEFAULT_TIMEOUT_MS;
  return Math.min(MAX_TIMEOUT_MS, Math.max(MIN_TIMEOUT_MS, Math.round(value)));
}

function isAbortError(error: unknown): boolean {
  return isRecord(error) && error.name === 'AbortError';
}

function isValidLang(value: unknown): value is OnnxLang {
  return typeof value === 'string' && (ONNX_LANGUAGES as readonly string[]).includes(value);
}

function isValidGranularity(value: unknown): value is Granularity {
  return value === 'short' || value === 'standard' || value === 'long';
}

function isResolvedLevelMode(value: unknown): value is ResolvedOnnxLevelMode {
  return value === 'auto' || value === 'fine' || value === 'coarse';
}

export function parseOnnxChunkRequest(value: unknown): OnnxChunkRequest | null {
  if (!isRecord(value)) return null;
  if ('baseUrl' in value) return null;

  const { text, lang, level_mode, granularity } = value;
  if (typeof text !== 'string' || text.length === 0 || text.length > MAX_INPUT_CHARS) {
    return null;
  }
  if (!isValidLang(lang)) return null;
  if (!isResolvedLevelMode(level_mode)) return null;
  if (!isValidGranularity(granularity)) return null;

  return { text, lang, level_mode, granularity };
}

export function parseOnnxChunkResponse(value: unknown): OnnxChunkResponse | null {
  if (!isRecord(value) || !Array.isArray(value.chunks)) return null;

  const chunks: OnnxChunkItem[] = [];
  for (const raw of value.chunks) {
    if (!isRecord(raw)) return null;
    if (
      typeof raw.text !== 'string' ||
      typeof raw.startOffset !== 'number' ||
      !Number.isInteger(raw.startOffset) ||
      typeof raw.endOffset !== 'number' ||
      !Number.isInteger(raw.endOffset) ||
      typeof raw.wordCount !== 'number' ||
      !Number.isFinite(raw.wordCount)
    ) {
      return null;
    }

    const item: OnnxChunkItem = {
      text: raw.text,
      startOffset: raw.startOffset,
      endOffset: raw.endOffset,
      wordCount: raw.wordCount
    };
    if (typeof raw.endLevel === 'number' && Number.isFinite(raw.endLevel)) {
      item.endLevel = raw.endLevel;
    }
    chunks.push(item);
  }

  const response: OnnxChunkResponse = {
    lang: typeof value.lang === 'string' ? value.lang : 'auto',
    level_mode: isResolvedLevelMode(value.level_mode) ? value.level_mode : 'auto',
    latency_ms: typeof value.latency_ms === 'number' && Number.isFinite(value.latency_ms)
      ? value.latency_ms
      : 0,
    chunks,
    breaks: Array.isArray(value.breaks) ? value.breaks : undefined
  };
  if (typeof value.mode === 'string') {
    response.mode = value.mode;
  }
  return response;
}

export function parseOnnxHealthResponse(value: unknown): OnnxHealthResponse | null {
  if (!isRecord(value) || typeof value.status !== 'string') return null;

  return {
    status: value.status,
    model: typeof value.model === 'string' ? value.model : undefined,
    model_file: typeof value.model_file === 'string' ? value.model_file : undefined,
    languages: Array.isArray(value.languages)
      ? value.languages.filter((item): item is string => typeof item === 'string')
      : undefined
  };
}

async function readErrorBody(response: Response): Promise<string> {
  try {
    return truncate(await response.text(), 240);
  } catch {
    return '';
  }
}

export async function fetchLocalOnnxChunk(
  config: Pick<LocalOnnxConfig, 'baseUrl' | 'timeoutMs'>,
  request: OnnxChunkRequest
): Promise<OnnxChunkResponse> {
  const url = buildLocalOnnxUrl(config.baseUrl, '/chunk');
  const timeoutMs = clampTimeout(config.timeoutMs);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
      signal: controller.signal
    });

    if (!response.ok) {
      const detail = await readErrorBody(response);
      throw new Error(
        `Local ONNX server failed with HTTP ${response.status}${detail ? `: ${detail}` : ''}`
      );
    }

    let data: unknown;
    try {
      data = await response.json();
    } catch {
      throw new Error('Local ONNX server returned invalid JSON');
    }

    const parsed = parseOnnxChunkResponse(data);
    if (!parsed) {
      throw new Error('Local ONNX server returned an unexpected chunk payload');
    }
    return parsed;
  } catch (error) {
    if (isAbortError(error)) {
      throw new Error(`Local ONNX server timed out after ${timeoutMs} ms`);
    }
    throw new Error(toErrorMessage(error));
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchLocalOnnxHealth(
  baseUrl: string,
  timeoutMs?: number
): Promise<{ data: OnnxHealthResponse; latencyMs: number }> {
  const url = buildLocalOnnxUrl(baseUrl, '/health');
  const timeout = clampTimeout(timeoutMs);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  const startedAt = Date.now();

  try {
    const response = await fetch(url, {
      method: 'GET',
      signal: controller.signal
    });

    if (!response.ok) {
      const detail = await readErrorBody(response);
      throw new Error(
        `Local ONNX health check failed with HTTP ${response.status}${detail ? `: ${detail}` : ''}`
      );
    }

    let data: unknown;
    try {
      data = await response.json();
    } catch {
      throw new Error('Local ONNX health check returned invalid JSON');
    }

    const parsed = parseOnnxHealthResponse(data);
    if (!parsed) {
      throw new Error('Local ONNX health check returned an unexpected payload');
    }

    return {
      data: parsed,
      latencyMs: Math.max(0, Date.now() - startedAt)
    };
  } catch (error) {
    if (isAbortError(error)) {
      throw new Error(`Local ONNX health check timed out after ${timeout} ms`);
    }
    throw new Error(toErrorMessage(error));
  } finally {
    clearTimeout(timer);
  }
}

function validateOnnxChunks(source: string, items: OnnxChunkItem[]): TextChunk[] {
  if (items.length === 0) {
    throw new Error('Local ONNX server returned no chunks');
  }

  const result: TextChunk[] = [];
  let prevEnd = 0;

  for (const item of items) {
    const { startOffset, endOffset } = item;
    if (
      !Number.isInteger(startOffset) ||
      !Number.isInteger(endOffset) ||
      startOffset < 0 ||
      endOffset <= startOffset ||
      endOffset > source.length
    ) {
      throw new Error(
        `Local ONNX server returned out-of-bounds chunk offsets [${startOffset}, ${endOffset}) for text length ${source.length}`
      );
    }

    if (startOffset < prevEnd) {
      throw new Error(
        `Local ONNX server returned overlapping chunk offsets (${startOffset} < ${prevEnd})`
      );
    }

    const text = source.slice(startOffset, endOffset);
    const wordCount =
      Number.isFinite(item.wordCount) && item.wordCount > 0
        ? Math.round(item.wordCount)
        : Math.max(1, countWords(text) || text.trim().length);

    const chunk: TextChunk = {
      text,
      startOffset,
      endOffset,
      wordCount
    };
    if (typeof item.endLevel === 'number' && Number.isFinite(item.endLevel)) {
      chunk.endLevel = item.endLevel;
    }

    result.push(chunk);
    prevEnd = endOffset;
  }

  return result;
}

function cloneChunks(chunks: TextChunk[]): TextChunk[] {
  return chunks.map((chunk) => ({ ...chunk }));
}

export class LocalOnnxChunker implements IChunkerEngine {
  readonly id = 'local-onnx';
  readonly name = 'Local Chunk Model (ONNX)';
  readonly description =
    'Local 9-language ONNX chunking model server with LRU caching and automatic local-rule fallback.';

  private config: LocalOnnxConfig;
  private configVersion = 0;
  private readonly transport: OnnxChunkTransport;
  private readonly cache = new LRUCache<string, TextChunk[]>(CACHE_CAPACITY);
  private readonly inFlight = new Map<string, Promise<TextChunk[]>>();

  constructor(config: LocalOnnxConfig, transport?: OnnxChunkTransport) {
    this.config = { ...config };
    this.transport =
      transport ?? ((request) => fetchLocalOnnxChunk(this.config, request));
  }

  updateConfig(config: LocalOnnxConfig): void {
    this.config = { ...config };
    this.configVersion += 1;
    this.cache.clear();
    this.inFlight.clear();
  }

  async chunk(text: string, options: ChunkOptions): Promise<TextChunk[]> {
    if (!text || text.trim().length === 0) return [];
    if (text.length > MAX_INPUT_CHARS) {
      throw new Error(
        `Text block is too long for the Local ONNX engine (${text.length} > ${MAX_INPUT_CHARS} characters)`
      );
    }
    if (!this.config.baseUrl.trim()) {
      throw new Error('Local ONNX server URL is empty');
    }

    const levelMode = resolveOnnxLevelMode(this.config.levelMode, options.granularity);
    const key = `${this.config.lang}:${levelMode}:${options.granularity}:${hashString(text)}`;

    const cached = this.cache.get(key);
    if (cached) return cloneChunks(cached);

    const pending = this.inFlight.get(key);
    if (pending) return cloneChunks(await pending);

    const version = this.configVersion;
    const promise = this.requestChunks(text, levelMode, options.granularity);
    this.inFlight.set(key, promise);

    try {
      const chunks = await promise;
      if (version === this.configVersion) {
        this.cache.set(key, cloneChunks(chunks));
      }
      return cloneChunks(chunks);
    } finally {
      if (this.inFlight.get(key) === promise) this.inFlight.delete(key);
    }
  }

  private async requestChunks(
    text: string,
    levelMode: ResolvedOnnxLevelMode,
    granularity: Granularity
  ): Promise<TextChunk[]> {
    const response = await this.transport({
      text,
      lang: this.config.lang,
      level_mode: levelMode,
      granularity
    });
    return validateOnnxChunks(text, response.chunks);
  }
}
