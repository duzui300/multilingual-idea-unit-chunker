import type { IChunkerEngine } from '../base';
import type { ChunkOptions, Granularity, OpenAIConfig, TextChunk } from '../types';
import { hashString, LRUCache } from '../utils/lru-cache';
import { countWords, escapeRegExp, isRecord, toErrorMessage, truncate } from '../utils/text';
import {
  fetchChatCompletion,
  type ChatMessage,
  type CompletionTransport
} from './openai-transport';

const CACHE_CAPACITY = 200;
const MAX_INPUT_CHARS = 6000;
const MIN_COVERAGE_RATIO = 0.8;

const GRANULARITY_INSTRUCTION: Record<Granularity, string> = {
  short: 'Each chunk should contain about 2-4 words.',
  standard: 'Each chunk should contain about 4-7 words.',
  long: 'Each chunk should contain about 7-12 words and may span a short clause.'
};

const EXAMPLES: Record<Granularity, { input: string; chunks: string[] }> = {
  short: {
    input:
      'Although the old lighthouse had been standing there for over a century, it still guided ships safely into the harbor.',
    chunks: [
      'Although the old lighthouse',
      'had been standing there',
      'for over a century,',
      'it still guided ships',
      'safely into the harbor.'
    ]
  },
  standard: {
    input:
      'Although the old lighthouse had been standing there for over a century, it still guided ships safely into the harbor.',
    chunks: [
      'Although the old lighthouse had been',
      'standing there for over a century,',
      'it still guided ships safely',
      'into the harbor.'
    ]
  },
  long: {
    input:
      'Although the old lighthouse had been standing there for over a century, it still guided ships safely into the harbor.',
    chunks: [
      'Although the old lighthouse had been standing there for over a century,',
      'it still guided ships safely into the harbor.'
    ]
  }
};

function buildMessages(text: string, granularity: Granularity): ChatMessage[] {
  const example = EXAMPLES[granularity];
  const system = [
    'You are an English reading-chunking engine for language learners.',
    'Split the input into contiguous "idea chunks" made of meaningful syntactic units.',
    'Hard rules:',
    '1. Every chunk must be an exact, contiguous substring of the input.',
    '2. Preserve order, punctuation, spelling, and capitalization exactly.',
    '3. Never add, remove, translate, summarize, or reorder words.',
    '4. Never split a determiner from its noun, an auxiliary from its main verb, or a preposition from its object.',
    `5. ${GRANULARITY_INSTRUCTION[granularity]}`,
    '6. Return JSON only, with this exact shape: {"chunks":["...","..."]}. No commentary or markdown.',
    `Example input: ${example.input}`,
    `Example output: ${JSON.stringify({ chunks: example.chunks })}`
  ].join('\n');

  return [
    { role: 'system', content: system },
    { role: 'user', content: text }
  ];
}

function parseJsonLoose(value: string): unknown {
  try {
    return JSON.parse(value) as unknown;
  } catch {
    return undefined;
  }
}

function toStringArray(data: unknown): string[] {
  if (!Array.isArray(data)) return [];

  const result: string[] = [];
  for (const item of data) {
    if (typeof item === 'string') {
      result.push(item);
    } else if (isRecord(item) && typeof item.text === 'string') {
      result.push(item.text);
    }
  }
  return result.filter((text) => text.trim().length > 0);
}

function extractChunkStrings(raw: string): string[] {
  const content = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '');

  let data = parseJsonLoose(content);

  // Some models double-encode the JSON as a string.
  if (typeof data === 'string') {
    const nested = parseJsonLoose(data.trim());
    if (nested !== undefined) data = nested;
  }

  if (data === undefined) {
    const start = content.indexOf('[');
    const end = content.lastIndexOf(']');
    if (start >= 0 && end > start) data = parseJsonLoose(content.slice(start, end + 1));
  }

  if (data === undefined) {
    const start = content.indexOf('{');
    const end = content.lastIndexOf('}');
    if (start >= 0 && end > start) data = parseJsonLoose(content.slice(start, end + 1));
  }

  if (isRecord(data)) {
    data = data.chunks ?? data.chunk ?? data.result ?? data.data;
  }

  const chunks = toStringArray(data);
  if (chunks.length === 0) {
    throw new Error('AI response was not a JSON array of chunk strings');
  }
  return chunks;
}

function hasWordBoundaries(source: string, start: number, end: number, piece: string): boolean {
  if (/[A-Za-z0-9]$/.test(piece) && end < source.length && /[A-Za-z0-9]/.test(source[end])) {
    return false;
  }
  if (/^[A-Za-z0-9]/.test(piece) && start > 0 && /[A-Za-z0-9]/.test(source[start - 1])) {
    return false;
  }
  return true;
}

function findBoundarySafeMatch(
  haystack: string,
  needle: string,
  fromIndex: number,
  originalSource: string
): number {
  let cursor = fromIndex;
  while (cursor < haystack.length) {
    const index = haystack.indexOf(needle, cursor);
    if (index < 0) return -1;
    if (hasWordBoundaries(originalSource, index, index + needle.length, needle)) {
      return index;
    }
    cursor = index + 1;
  }
  return -1;
}

function buildFlexiblePattern(piece: string): RegExp {
  const escaped = escapeRegExp(piece)
    .replace(/\s+/g, '\\s+')
    .replace(/['’‘]/g, "['’‘]")
    .replace(/["“”]/g, '["“”]')
    .replace(/[-—–]/g, '[-—–]');

  const prefix = /^[A-Za-z0-9]/.test(piece) ? '(?<![A-Za-z0-9])' : '';
  const suffix = /[A-Za-z0-9]$/.test(piece) ? '(?![A-Za-z0-9])' : '';
  return new RegExp(`${prefix}${escaped}${suffix}`, 'i');
}

function mapChunksToOffsets(source: string, pieces: string[]): TextChunk[] {
  let cursor = 0;
  const result: TextChunk[] = [];
  const lowerSource = source.toLowerCase();

  for (const rawPiece of pieces) {
    const piece = rawPiece.trim();
    if (!piece) continue;

    let index = findBoundarySafeMatch(source, piece, cursor, source);
    let matchedLength = piece.length;

    if (index < 0) {
      index = findBoundarySafeMatch(lowerSource, piece.toLowerCase(), cursor, source);
    }

    if (index < 0) {
      const pattern = buildFlexiblePattern(piece);
      const windowText = source.slice(cursor);
      const match = pattern.exec(windowText);
      if (match) {
        index = cursor + match.index;
        matchedLength = match[0].length;
      }
    }

    if (index < 0) continue;

    const end = index + matchedLength;
    if (end <= index) continue;

    const text = source.slice(index, end);
    result.push({
      text,
      startOffset: index,
      endOffset: end,
      wordCount: countWords(text)
    });
    cursor = end;
  }

  const sourceWords = countWords(source);
  const coveredWords = result.reduce((total, chunk) => total + chunk.wordCount, 0);
  if (result.length === 0 || (sourceWords > 0 && coveredWords / sourceWords < MIN_COVERAGE_RATIO)) {
    throw new Error('AI chunks did not align well with the source text');
  }

  return result;
}

function cloneChunks(chunks: TextChunk[]): TextChunk[] {
  return chunks.map((chunk) => ({ ...chunk }));
}

/**
 * User-configurable OpenAI-compatible engine (OpenAI, DeepSeek, Ollama, LM
 * Studio, SiliconFlow, ...). Includes an LRU cache and in-flight de-duplication
 * so repeated blocks and rapid mouse movement do not multiply API calls.
 */
export class OpenAICompatibleChunker implements IChunkerEngine {
  readonly id = 'openai-compatible';
  readonly name = 'OpenAI Compatible AI';
  readonly description =
    'Custom OpenAI-compatible endpoint (OpenAI, DeepSeek, Ollama, LM Studio, ...) with LRU caching and automatic local fallback.';

  private config: OpenAIConfig;
  private configVersion = 0;
  private readonly transport: CompletionTransport;
  private readonly cache = new LRUCache<string, TextChunk[]>(CACHE_CAPACITY);
  private readonly inFlight = new Map<string, Promise<TextChunk[]>>();

  constructor(config: OpenAIConfig, transport: CompletionTransport = fetchChatCompletion) {
    this.config = { ...config };
    this.transport = transport;
  }

  updateConfig(config: OpenAIConfig): void {
    this.config = { ...config };
    this.configVersion += 1;
    this.cache.clear();
    this.inFlight.clear();
  }

  async chunk(text: string, options: ChunkOptions): Promise<TextChunk[]> {
    if (!text || text.trim().length === 0) return [];
    if (text.length > MAX_INPUT_CHARS) {
      throw new Error(
        `Text block is too long for the AI engine (${text.length} > ${MAX_INPUT_CHARS} characters)`
      );
    }
    if (!this.config.baseUrl.trim()) throw new Error('API base URL is empty');
    if (!this.config.model.trim()) throw new Error('Model name is empty');

    const key = `${options.granularity}:${hashString(text)}`;
    const cached = this.cache.get(key);
    if (cached) return cloneChunks(cached);

    const pending = this.inFlight.get(key);
    if (pending) return cloneChunks(await pending);

    const version = this.configVersion;
    const promise = this.requestChunks(text, options.granularity);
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

  async testConnection(): Promise<{ ok: boolean; message: string }> {
    if (!this.config.baseUrl.trim()) return { ok: false, message: 'API base URL is empty' };
    if (!this.config.model.trim()) return { ok: false, message: 'Model name is empty' };

    try {
      const content = await this.transport({
        baseUrl: this.config.baseUrl,
        apiKey: this.config.apiKey,
        model: this.config.model,
        messages: [{ role: 'user', content: 'Reply with the single word "ok".' }],
        timeoutMs: Math.min(this.config.timeoutMs ?? 8000, 10000),
        temperature: 0,
        maxTokens: 32
      });
      const reply = content.trim();
      return {
        ok: true,
        message: reply
          ? `Connected — model replied: “${truncate(reply, 60)}”`
          : 'Connected, but the model returned an empty reply.'
      };
    } catch (error) {
      return { ok: false, message: toErrorMessage(error) };
    }
  }

  private async requestChunks(text: string, granularity: Granularity): Promise<TextChunk[]> {
    const content = await this.transport({
      baseUrl: this.config.baseUrl,
      apiKey: this.config.apiKey,
      model: this.config.model,
      messages: buildMessages(text, granularity),
      timeoutMs: this.config.timeoutMs ?? 8000,
      temperature: 0
    });

    const pieces = extractChunkStrings(content);
    return mapChunksToOffsets(text, pieces);
  }
}
