import { isRecord, toErrorMessage, truncate } from '../utils/text';

export type ChatRole = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: ChatRole;
  content: string;
}

export interface ChatCompletionRequest {
  baseUrl: string;
  apiKey: string;
  model: string;
  messages: ChatMessage[];
  timeoutMs?: number;
  temperature?: number;
  maxTokens?: number;
}

export interface ProxyCompletionRequest {
  messages: ChatMessage[];
  timeoutMs?: number;
  temperature?: number;
  maxTokens?: number;
}

export type CompletionTransport = (request: ChatCompletionRequest) => Promise<string>;

export interface CompletionSuccess {
  ok: true;
  content: string;
}

export interface CompletionFailure {
  ok: false;
  error: string;
}

export type CompletionResponse = CompletionSuccess | CompletionFailure;

const DEFAULT_TIMEOUT_MS = 8000;
const MAX_TIMEOUT_MS = 30000;
const MAX_MESSAGES = 50;
const MAX_MESSAGE_CHARS = 20000;
const MAX_MODEL_CHARS = 200;
const MAX_BASE_URL_CHARS = 2048;

export function buildChatCompletionsUrl(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (!trimmed) throw new Error('API base URL is empty');

  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error('API base URL is not a valid URL');
  }

  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new Error('API base URL must use http or https');
  }

  if (/\/chat\/completions\/?$/i.test(url.pathname)) {
    url.search = '';
    url.hash = '';
    return url.toString();
  }

  const path = url.pathname.replace(/\/+$/, '');
  url.pathname = path.length > 0 ? `${path}/chat/completions` : '/v1/chat/completions';
  url.search = '';
  url.hash = '';
  return url.toString();
}

function clampTimeout(value: number | undefined): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return DEFAULT_TIMEOUT_MS;
  return Math.min(MAX_TIMEOUT_MS, Math.max(1000, Math.round(value)));
}

function isAbortError(error: unknown): boolean {
  return isRecord(error) && error.name === 'AbortError';
}

function parseMessages(value: unknown): ChatMessage[] | null {
  if (!Array.isArray(value) || value.length === 0 || value.length > MAX_MESSAGES) {
    return null;
  }

  const parsedMessages: ChatMessage[] = [];
  for (const message of value) {
    if (!isRecord(message)) return null;
    if (message.role !== 'system' && message.role !== 'user' && message.role !== 'assistant') {
      return null;
    }
    if (typeof message.content !== 'string' || message.content.length > MAX_MESSAGE_CHARS) {
      return null;
    }
    parsedMessages.push({ role: message.role, content: message.content });
  }
  return parsedMessages;
}

/**
 * Defensive parser for proxy completion requests sent by a content script.
 * Connection details (baseUrl, apiKey, model) are resolved inside the service worker.
 */
export function parseProxyCompletionRequest(value: unknown): ProxyCompletionRequest | null {
  if (!isRecord(value)) return null;
  if ('baseUrl' in value || 'apiKey' in value) return null;

  const parsedMessages = parseMessages(value.messages);
  if (!parsedMessages) return null;

  return {
    messages: parsedMessages,
    timeoutMs: typeof value.timeoutMs === 'number' ? value.timeoutMs : undefined,
    temperature: typeof value.temperature === 'number' ? value.temperature : undefined,
    maxTokens: typeof value.maxTokens === 'number' ? value.maxTokens : undefined
  };
}

/**
 * Defensive parser for full completion requests. Only known fields are forwarded to fetch().
 */
export function parseChatCompletionRequest(value: unknown): ChatCompletionRequest | null {
  if (!isRecord(value)) return null;

  const { baseUrl, apiKey, model, messages, timeoutMs, temperature, maxTokens } = value;
  if (typeof baseUrl !== 'string' || baseUrl.length === 0 || baseUrl.length > MAX_BASE_URL_CHARS) {
    return null;
  }
  if (typeof model !== 'string' || model.trim().length === 0 || model.length > MAX_MODEL_CHARS) {
    return null;
  }

  const parsedMessages = parseMessages(messages);
  if (!parsedMessages) return null;

  return {
    baseUrl,
    apiKey: typeof apiKey === 'string' ? apiKey : '',
    model,
    messages: parsedMessages,
    timeoutMs: typeof timeoutMs === 'number' ? timeoutMs : undefined,
    temperature: typeof temperature === 'number' ? temperature : undefined,
    maxTokens: typeof maxTokens === 'number' ? maxTokens : undefined
  };
}

function extractCompletionContent(data: unknown): string | null {
  if (!isRecord(data)) return null;

  const choices = data.choices;
  if (!Array.isArray(choices) || choices.length === 0) return null;

  const first = choices[0];
  if (!isRecord(first)) return null;

  if (isRecord(first.message)) {
    const content = first.message.content;
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
      const parts = content
        .map((part) => (isRecord(part) && typeof part.text === 'string' ? part.text : ''))
        .join('');
      if (parts.length > 0) return parts;
    }
  }

  // Legacy /completions shape, accepted for some OpenAI-compatible servers.
  if (typeof first.text === 'string') return first.text;

  return null;
}

async function readErrorBody(response: Response): Promise<string> {
  try {
    const body = await response.text();
    return truncate(body, 240);
  } catch {
    return '';
  }
}

async function postCompletion(
  url: string,
  headers: Record<string, string>,
  body: Record<string, unknown>,
  signal: AbortSignal
): Promise<Response> {
  return fetch(url, {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
    signal
  });
}

/**
 * Performs one OpenAI-compatible chat completion. Runs in the extension
 * service worker or popup (never in the page) so host permissions bypass CORS.
 */
export async function fetchChatCompletion(request: ChatCompletionRequest): Promise<string> {
  if (!request.model.trim()) throw new Error('Model name is empty');

  const url = buildChatCompletionsUrl(request.baseUrl);
  const timeoutMs = clampTimeout(request.timeoutMs);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const apiKey = request.apiKey.trim();
  if (apiKey.length > 0) headers.Authorization = `Bearer ${apiKey}`;

  const body: Record<string, unknown> = {
    model: request.model.trim(),
    messages: request.messages,
    temperature: request.temperature ?? 0,
    stream: false
  };
  if (typeof request.maxTokens === 'number') body.max_tokens = request.maxTokens;

  try {
    let response = await postCompletion(url, headers, body, controller.signal);

    // Retry once without temperature or with max_completion_tokens for reasoning/strict endpoints.
    if (response.status === 400) {
      const detail = await readErrorBody(response);
      const retryBody: Record<string, unknown> = { ...body };
      let shouldRetry = false;

      if (/temperature/i.test(detail) && 'temperature' in retryBody) {
        delete retryBody.temperature;
        shouldRetry = true;
      }
      if (/max_tokens|max_completion_tokens/i.test(detail) && typeof request.maxTokens === 'number') {
        delete retryBody.max_tokens;
        retryBody.max_completion_tokens = request.maxTokens;
        shouldRetry = true;
      }

      if (shouldRetry) {
        response = await postCompletion(url, headers, retryBody, controller.signal);
      } else {
        throw new Error(`API request failed with HTTP 400${detail ? `: ${detail}` : ''}`);
      }
    }

    if (!response.ok) {
      const detail = await readErrorBody(response);
      throw new Error(
        `API request failed with HTTP ${response.status}${detail ? `: ${detail}` : ''}`
      );
    }

    let data: unknown;
    try {
      data = await response.json();
    } catch {
      throw new Error('API returned a response that is not valid JSON');
    }

    const content = extractCompletionContent(data);
    if (content === null) {
      throw new Error('API response did not contain completion content');
    }
    return content;
  } catch (error) {
    if (isAbortError(error)) {
      throw new Error(`API request timed out after ${timeoutMs} ms`);
    }
    throw new Error(toErrorMessage(error));
  } finally {
    clearTimeout(timer);
  }
}
