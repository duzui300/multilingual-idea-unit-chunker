import { afterEach, describe, expect, it, vi } from 'vitest';
import type { IChunkerEngine } from '../src/chunker/base';
import {
  buildLocalOnnxUrl,
  LocalOnnxChunker,
  resolveOnnxLevelMode,
  type OnnxChunkRequest,
  type OnnxChunkResponse,
  type OnnxChunkTransport
} from '../src/chunker/engines/local-onnx-chunker';
import { LocalRuleChunker } from '../src/chunker/engines/local-rule-chunker';
import { OpenAICompatibleChunker } from '../src/chunker/engines/openai-compatible-chunker';
import {
  buildChatCompletionsUrl,
  fetchChatCompletion,
  parseChatCompletionRequest,
  parseProxyCompletionRequest,
  type CompletionTransport
} from '../src/chunker/engines/openai-transport';
import { SpacyChunker } from '../src/chunker/engines/spacy-chunker';
import { ChunkerRegistry, createDefaultRegistry } from '../src/chunker/registry';
import {
  DEFAULT_SETTINGS,
  type ChunkOptions,
  type LocalOnnxConfig,
  type OpenAIConfig,
  type TextChunk
} from '../src/chunker/types';
import { hashString, LRUCache } from '../src/chunker/utils/lru-cache';
import { countWords, looksReadableBlock } from '../src/chunker/utils/text';
import { BlockTextMap, DomLocator } from '../src/content/dom-locator';
import { computeChunkDelayMs, Pacer } from '../src/content/pacer';
import { hexToRgba, isDarkCssColor } from '../src/content/renderer';
import {
  isHostDisabled,
  normalizeHostname,
  normalizeSettings,
  saveSettings
} from '../src/utils/storage';

const SAMPLE =
  'The ambitious young scientist has been carefully examining the samples, and although it was late, he continued working.';

const GRANULARITIES = ['short', 'standard', 'long'] as const;
const MAX_WORDS = { short: 4, standard: 7, long: 12 } as const;

function expectValidChunks(source: string, chunks: TextChunk[]): void {
  expect(chunks.length).toBeGreaterThan(0);

  for (const chunk of chunks) {
    expect(chunk.startOffset).toBeGreaterThanOrEqual(0);
    expect(chunk.endOffset).toBeGreaterThan(chunk.startOffset);
    expect(chunk.endOffset).toBeLessThanOrEqual(source.length);
    expect(chunk.text).toBe(source.slice(chunk.startOffset, chunk.endOffset));
    expect(chunk.wordCount).toBe(countWords(chunk.text));
    expect(chunk.wordCount).toBeGreaterThan(0);
  }

  for (let index = 1; index < chunks.length; index += 1) {
    expect(chunks[index].startOffset).toBeGreaterThanOrEqual(chunks[index - 1].endOffset);
  }
}

class FailingEngine implements IChunkerEngine {
  readonly id: string;
  readonly name = 'Failing engine';
  readonly description = 'Always throws for fallback tests.';

  constructor(id: string) {
    this.id = id;
  }

  async chunk(_text: string, _options: ChunkOptions): Promise<TextChunk[]> {
    throw new Error('network down');
  }
}

function completionResponse(content: string, status = 200): Response {
  return new Response(JSON.stringify({ choices: [{ message: { content } }] }), {
    status,
    headers: { 'Content-Type': 'application/json' }
  });
}

describe('LocalRuleChunker', () => {
  const engine = new LocalRuleChunker();

  it('produces valid, ordered, non-overlapping chunks for every granularity', async () => {
    for (const granularity of GRANULARITIES) {
      const chunks = await engine.chunk(SAMPLE, { granularity });
      expectValidChunks(SAMPLE, chunks);
    }
  });

  it('respects the maximum word count for each granularity', async () => {
    for (const granularity of GRANULARITIES) {
      const chunks = await engine.chunk(SAMPLE, { granularity });
      for (const chunk of chunks) {
        expect(chunk.wordCount).toBeLessThanOrEqual(MAX_WORDS[granularity]);
      }
    }
  });

  it('covers every word of the source text in standard mode', async () => {
    const chunks = await engine.chunk(SAMPLE, { granularity: 'standard' });
    const coveredWords = chunks.reduce((total, chunk) => total + chunk.wordCount, 0);
    expect(coveredWords).toBe(countWords(SAMPLE));
  });

  it('groups syntactic phrases and scales with granularity', async () => {
    const short = await engine.chunk(SAMPLE, { granularity: 'short' });
    const standard = await engine.chunk(SAMPLE, { granularity: 'standard' });
    const long = await engine.chunk(SAMPLE, { granularity: 'long' });

    expect(standard.some((chunk) => /has been carefully examining/.test(chunk.text))).toBe(true);
    expect(long.some((chunk) => chunk.wordCount >= 7)).toBe(true);
    expect(short.length).toBeGreaterThan(standard.length);
    expect(standard.length).toBeGreaterThan(long.length);
  });

  it('keeps noun phrases and predicate phrases intact', async () => {
    const chunks = await engine.chunk('The quick brown fox jumps over the lazy dog.', {
      granularity: 'standard'
    });
    expect(chunks.map((chunk) => chunk.text)).toEqual([
      'The quick brown fox',
      'jumps over the lazy dog.'
    ]);
  });

  it('returns an empty array for empty or punctuation-only input', async () => {
    await expect(engine.chunk('', { granularity: 'standard' })).resolves.toEqual([]);
    await expect(engine.chunk('   \n\t ', { granularity: 'standard' })).resolves.toEqual([]);
    await expect(engine.chunk('... !!! ???', { granularity: 'standard' })).resolves.toEqual([]);
  });

  it('handles contractions, numbers, abbreviations, and dashes safely', async () => {
    const tricky =
      "Don't stop! It costs $5.50 in the U.S., and well-known experts—like Dr. Smith—agree; however, results vary.";
    const chunks = await engine.chunk(tricky, { granularity: 'short' });
    expectValidChunks(tricky, chunks);
    for (const chunk of chunks) {
      expect(chunk.wordCount).toBeLessThanOrEqual(MAX_WORDS.short);
    }
    expect(chunks.some((chunk) => chunk.text.includes('well-known'))).toBe(true);
  });

  it('keeps infinitives, subordinators, and multi-word connectors intact', async () => {
    const inf = await engine.chunk('I want to go to the store to buy a fresh loaf of bread.', {
      granularity: 'standard'
    });
    expect(inf.map((c) => c.text)).toEqual([
      'I want to go',
      'to the store',
      'to buy a fresh loaf of bread.'
    ]);

    const mwu = await engine.chunk(
      'She decided to give up her comfortable job in order to start a company.',
      { granularity: 'short' }
    );
    expect(mwu.some((c) => c.text.includes('in order to'))).toBe(true);
    expect(mwu.some((c) => c.text.includes('give up'))).toBe(true);

    const subord = await engine.chunk('She told me that she would arrive tomorrow.', {
      granularity: 'standard'
    });
    expect(subord.map((c) => c.text)).toEqual([
      'She told me',
      'that she would arrive tomorrow.'
    ]);

    const shortClause = await engine.chunk('Because it rained, we stayed home.', {
      granularity: 'short'
    });
    expect(shortClause.map((c) => c.text)).toEqual(['Because it rained,', 'we stayed home.']);
  });

  it('preserves opening quotes, parentheticals, and contraction punctuation', async () => {
    const quoted = await engine.chunk('“Wait,” she whispered, “don’t open the door yet!”', {
      granularity: 'standard'
    });
    expectValidChunks('“Wait,” she whispered, “don’t open the door yet!”', quoted);
    expect(quoted.map((c) => c.text)).toEqual([
      '“Wait,” she whispered,',
      '“don’t open the door yet!”'
    ]);

    const paren = await engine.chunk(
      'The server (running on port 8080) handles 1,200 req/s—even under heavy load.',
      { granularity: 'short' }
    );
    expect(paren.some((c) => c.text === '(running on port 8080)')).toBe(true);

    const commaContraction = await engine.chunk("I don't, honestly, think that's right.", {
      granularity: 'short'
    });
    expect(commaContraction[0]?.text).toBe("I don't,");
  });

  it('counts decimals, acronyms, compounds, and URLs as single reading units', () => {
    expect(countWords('$5.50')).toBe(1);
    expect(countWords('1,200')).toBe(1);
    expect(countWords('U.S.')).toBe(1);
    expect(countWords('well-known')).toBe(1);
    expect(countWords('https://example.com/docs/v2.0')).toBe(1);
  });

  it('respects clause-ending commas instead of bridging into the next clause subject', async () => {
    const sentence =
      'Although the initial prototype was slow, the team redesigned the data pipeline from first principles and cut latency by 60%.';
    const chunks = await engine.chunk(sentence, { granularity: 'standard' });
    expectValidChunks(sentence, chunks);
    expect(chunks[0]?.text).toBe('Although the initial prototype was slow,');
  });
});

describe('OpenAICompatibleChunker', () => {
  const config: OpenAIConfig = {
    baseUrl: 'https://api.example.test/v1',
    apiKey: 'secret-key',
    model: 'test-model',
    timeoutMs: 2000
  };

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('maps AI chunks to source offsets and sends the expected request', async () => {
    const payload = JSON.stringify({
      chunks: [
        'The ambitious young scientist',
        'has been carefully examining the samples,',
        'and although it was late,',
        'he continued working.'
      ]
    });
    const fetchMock = vi.fn().mockResolvedValue(completionResponse(payload));
    vi.stubGlobal('fetch', fetchMock);

    const chunker = new OpenAICompatibleChunker(config);
    const chunks = await chunker.chunk(SAMPLE, { granularity: 'standard' });

    expectValidChunks(SAMPLE, chunks);
    expect(chunks.map((chunk) => chunk.text)).toEqual([
      'The ambitious young scientist',
      'has been carefully examining the samples,',
      'and although it was late,',
      'he continued working.'
    ]);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('https://api.example.test/v1/chat/completions');
    expect(init.method).toBe('POST');
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer secret-key');

    const body = JSON.parse(init.body as string) as {
      model: string;
      messages: Array<{ role: string; content: string }>;
    };
    expect(body.model).toBe('test-model');
    expect(body.messages[0].role).toBe('system');
    expect(body.messages[1]).toEqual({ role: 'user', content: SAMPLE });
    expect(body.messages[0].content).toContain('{"chunks"');
  });

  it('caches identical requests in memory', async () => {
    const payload = JSON.stringify({
      chunks: ['The ambitious young scientist', 'has been carefully examining the samples,', 'and although it was late,', 'he continued working.']
    });
    const fetchMock = vi.fn().mockResolvedValue(completionResponse(payload));
    vi.stubGlobal('fetch', fetchMock);

    const chunker = new OpenAICompatibleChunker(config);
    await chunker.chunk(SAMPLE, { granularity: 'standard' });
    const second = await chunker.chunk(SAMPLE, { granularity: 'standard' });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(second).toHaveLength(4);
  });

  it('does not reuse or cache in-flight requests from before updateConfig', async () => {
    let resolveOld!: (value: string) => void;
    let resolveNew!: (value: string) => void;
    const oldResponse = new Promise<string>((resolve) => {
      resolveOld = resolve;
    });
    const newResponse = new Promise<string>((resolve) => {
      resolveNew = resolve;
    });
    const models: string[] = [];
    const transport: CompletionTransport = (request) => {
      models.push(request.model);
      return request.model === 'old-model' ? oldResponse : newResponse;
    };
    const oldPayload = JSON.stringify({
      chunks: [
        'The ambitious young scientist',
        'has been carefully examining the samples,',
        'and although it was late,',
        'he continued working.'
      ]
    });
    const newPayload = JSON.stringify({
      chunks: [
        'The ambitious young scientist has been',
        'carefully examining the samples,',
        'and although it was late,',
        'he continued working.'
      ]
    });

    const chunker = new OpenAICompatibleChunker({ ...config, model: 'old-model' }, transport);
    const oldCall = chunker.chunk(SAMPLE, { granularity: 'standard' });
    chunker.updateConfig({ ...config, model: 'new-model' });
    const newCall = chunker.chunk(SAMPLE, { granularity: 'standard' });

    expect(models).toEqual(['old-model', 'new-model']);

    resolveNew(newPayload);
    const newChunks = await newCall;
    expect(newChunks[0]?.text).toBe('The ambitious young scientist has been');

    resolveOld(oldPayload);
    const oldChunks = await oldCall;
    expect(oldChunks[0]?.text).toBe('The ambitious young scientist');

    const cached = await chunker.chunk(SAMPLE, { granularity: 'standard' });
    expect(models).toHaveLength(2);
    expect(cached[0]?.text).toBe('The ambitious young scientist has been');
  });

  it('accepts markdown-fenced JSON responses', async () => {
    const fenced =
      '```json\n' +
      JSON.stringify({
        chunks: ['The ambitious young scientist', 'has been carefully examining the samples,', 'and although it was late,', 'he continued working.']
      }) +
      '\n```';
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(completionResponse(fenced)));

    const chunker = new OpenAICompatibleChunker(config);
    const chunks = await chunker.chunk(SAMPLE, { granularity: 'standard' });
    expectValidChunks(SAMPLE, chunks);
  });

  it('surfaces HTTP failures', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(completionResponse('bad key', 401)));

    const chunker = new OpenAICompatibleChunker(config);
    await expect(chunker.chunk(SAMPLE, { granularity: 'standard' })).rejects.toThrow(/HTTP 401/);
  });

  it('rejects responses whose chunks do not align with the source', async () => {
    const payload = JSON.stringify({ chunks: ['Completely unrelated text.', 'Still unrelated.'] });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(completionResponse(payload)));

    const chunker = new OpenAICompatibleChunker(config);
    await expect(chunker.chunk(SAMPLE, { granularity: 'standard' })).rejects.toThrow(
      /did not align/
    );
  });

  it('matches smart-quote differences without matching inside partial words', async () => {
    const source = 'This isn’t the end, it is only a start.';
    const payload = JSON.stringify({
      chunks: ["This isn't the end,", 'it is only a start.']
    });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(completionResponse(payload)));

    const chunker = new OpenAICompatibleChunker(config);
    const chunks = await chunker.chunk(source, { granularity: 'standard' });
    expectValidChunks(source, chunks);
    expect(chunks.map((c) => c.text)).toEqual([
      'This isn’t the end,',
      'it is only a start.'
    ]);
  });

  it('rejects partial matches below 80% word coverage and avoids sub-word collisions', async () => {
    const source = 'This important insight is completely essential for understanding the system.';
    const payload = JSON.stringify({
      chunks: ['Nonexistent prefix', 'is', 'the system.']
    });
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(completionResponse(payload)));

    const chunker = new OpenAICompatibleChunker(config);
    await expect(chunker.chunk(source, { granularity: 'standard' })).rejects.toThrow(
      /did not align/
    );
  });

  it('retries HTTP 400 when a model rejects temperature or max_tokens', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response('Unsupported value: temperature=0', { status: 400 })
      )
      .mockResolvedValueOnce(completionResponse('ok'));
    vi.stubGlobal('fetch', fetchMock);

    const content = await fetchChatCompletion({
      baseUrl: config.baseUrl,
      apiKey: config.apiKey,
      model: 'reasoning-model',
      messages: [{ role: 'user', content: 'ok' }],
      temperature: 0,
      maxTokens: 32
    });
    expect(content).toBe('ok');
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const retryBody = JSON.parse((fetchMock.mock.calls[1] as [string, RequestInit])[1].body as string);
    expect('temperature' in retryBody).toBe(false);
  });

  it('reports connection test success and failure', async () => {
    const fetchMock = vi.fn().mockResolvedValue(completionResponse('ok'));
    vi.stubGlobal('fetch', fetchMock);
    const chunker = new OpenAICompatibleChunker(config);

    const success = await chunker.testConnection();
    expect(success.ok).toBe(true);
    expect(success.message).toContain('Connected');

    fetchMock.mockRejectedValueOnce(new Error('connection refused'));
    const failure = await chunker.testConnection();
    expect(failure.ok).toBe(false);
    expect(failure.message).toContain('connection refused');
  });
});

describe('buildChatCompletionsUrl', () => {
  it('normalizes common base URL shapes', () => {
    expect(buildChatCompletionsUrl('https://api.openai.com/v1')).toBe(
      'https://api.openai.com/v1/chat/completions'
    );
    expect(buildChatCompletionsUrl('https://api.deepseek.com/')).toBe(
      'https://api.deepseek.com/v1/chat/completions'
    );
    expect(buildChatCompletionsUrl('http://localhost:11434')).toBe(
      'http://localhost:11434/v1/chat/completions'
    );
    expect(buildChatCompletionsUrl('https://example.test/v1/chat/completions')).toBe(
      'https://example.test/v1/chat/completions'
    );
  });

  it('rejects invalid URLs and protocols', () => {
    expect(() => buildChatCompletionsUrl('')).toThrow(/empty/);
    expect(() => buildChatCompletionsUrl('not a url')).toThrow(/valid URL/);
    expect(() => buildChatCompletionsUrl('ftp://example.test/v1')).toThrow(/http or https/);
  });
});

describe('parseChatCompletionRequest', () => {
  it('accepts a valid request and rejects malformed ones', () => {
    const valid = parseChatCompletionRequest({
      baseUrl: 'https://api.example.test/v1',
      apiKey: 'k',
      model: 'm',
      messages: [{ role: 'user', content: 'hello' }],
      timeoutMs: 5000
    });
    expect(valid).not.toBeNull();
    expect(valid?.messages).toHaveLength(1);

    expect(parseChatCompletionRequest(null)).toBeNull();
    expect(parseChatCompletionRequest({ model: 'm', messages: [] })).toBeNull();
    expect(
      parseChatCompletionRequest({
        baseUrl: 'https://api.example.test/v1',
        model: 'm',
        messages: [{ role: 'system', content: 'x' }, { role: 'tool', content: 'y' }]
      })
    ).toBeNull();
  });
});

describe('parseProxyCompletionRequest', () => {
  it('accepts proxy messages and rejects embedded credentials or base URLs', () => {
    const valid = parseProxyCompletionRequest({
      messages: [{ role: 'user', content: 'hello' }],
      timeoutMs: 5000
    });
    expect(valid).not.toBeNull();
    expect(valid?.messages).toHaveLength(1);

    expect(
      parseProxyCompletionRequest({
        baseUrl: 'https://evil.example',
        messages: [{ role: 'user', content: 'hello' }]
      })
    ).toBeNull();
    expect(
      parseProxyCompletionRequest({
        apiKey: 'secret',
        messages: [{ role: 'user', content: 'hello' }]
      })
    ).toBeNull();
  });
});

describe('normalizeSettings', () => {
  it('fills defaults for missing values', () => {
    const settings = normalizeSettings(undefined);
    expect(settings).toEqual(DEFAULT_SETTINGS);
  });

  it('normalises keyboardNavigation and hoverHighlight flags', () => {
    expect(normalizeSettings({}).keyboardNavigation).toBe(true);
    expect(normalizeSettings({ keyboardNavigation: false }).keyboardNavigation).toBe(false);
    expect(normalizeSettings({ keyboardNavigation: true }).keyboardNavigation).toBe(true);
    expect(normalizeSettings({ keyboardNavigation: 'no' }).keyboardNavigation).toBe(true);
    expect(normalizeSettings({ keyboardNavigation: 0 }).keyboardNavigation).toBe(true);
    expect(normalizeSettings({}).hoverHighlight).toBe(true);
    expect(normalizeSettings({ hoverHighlight: false }).hoverHighlight).toBe(false);
  });

  it('serializes concurrent saveSettings calls without losing fields', async () => {
    const [first, second] = await Promise.all([
      saveSettings({ wpm: 350 }),
      saveSettings({ granularity: 'short', hoverHighlight: false })
    ]);
    expect(first.wpm).toBe(350);
    expect(second.wpm).toBe(350);
    expect(second.granularity).toBe('short');
    expect(second.hoverHighlight).toBe(false);
  });

  it('clamps and validates persisted values', () => {
    const settings = normalizeSettings({
      engine: 'bogus',
      granularity: 'bogus',
      wpm: 5000,
      themeColor: 'red',
      openAIConfig: {
        baseUrl: '  https://api.example.test/v1  ',
        apiKey: 42,
        model: '  test-model  ',
        timeoutMs: 999999
      }
    });

    expect(settings.engine).toBe(DEFAULT_SETTINGS.engine);
    expect(settings.granularity).toBe(DEFAULT_SETTINGS.granularity);
    expect(settings.wpm).toBe(800);
    expect(settings.themeColor).toBe(DEFAULT_SETTINGS.themeColor);
    expect(settings.openAIConfig.baseUrl).toBe('https://api.example.test/v1');
    expect(settings.openAIConfig.apiKey).toBe('');
    expect(settings.openAIConfig.model).toBe('test-model');
    expect(settings.openAIConfig.timeoutMs).toBe(30000);
  });
});

describe('ChunkerRegistry', () => {
  const options: ChunkOptions = { granularity: 'standard' };

  it('falls back to the local engine when the active AI engine fails', async () => {
    const registry = new ChunkerRegistry();
    registry.register(new LocalRuleChunker());
    registry.register(new FailingEngine('openai-compatible'));
    registry.setActiveEngine('openai-compatible');

    const result = await registry.chunk(SAMPLE, options);

    expect(result.engineId).toBe('local-rule');
    expect(result.fallbackFrom).toBe('openai-compatible');
    expect(result.error).toContain('network down');
    expectValidChunks(SAMPLE, result.chunks);
  });

  it('falls back when the reserved spaCy engine is selected', async () => {
    const registry = new ChunkerRegistry();
    registry.register(new LocalRuleChunker());
    registry.register(new SpacyChunker());
    registry.setActiveEngine('spacy');

    const result = await registry.chunk(SAMPLE, options);

    expect(result.engineId).toBe('local-rule');
    expect(result.fallbackFrom).toBe('spacy');
    expect(result.chunks.length).toBeGreaterThan(0);
  });

  it('uses the active engine when it succeeds', async () => {
    const registry = new ChunkerRegistry();
    registry.register(new LocalRuleChunker());

    const result = await registry.chunk(SAMPLE, options);

    expect(result.engineId).toBe('local-rule');
    expect(result.fallbackFrom).toBeUndefined();
  });
});

describe('LRUCache', () => {
  it('evicts the least recently used entry and refreshes recency on get', () => {
    const cache = new LRUCache<string, number>(2);
    cache.set('a', 1);
    cache.set('b', 2);
    expect(cache.get('a')).toBe(1);
    cache.set('c', 3);

    expect(cache.has('a')).toBe(true);
    expect(cache.has('b')).toBe(false);
    expect(cache.has('c')).toBe(true);
    expect(cache.size).toBe(2);
  });

  it('rejects invalid capacities', () => {
    expect(() => new LRUCache<string, number>(0)).toThrow(RangeError);
    expect(() => new LRUCache<string, number>(1.5)).toThrow(RangeError);
  });
});

describe('Pacer', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  function createPacer(wpm = 300): {
    pacer: Pacer;
    onAdvance: ReturnType<typeof vi.fn>;
    states: boolean[];
  } {
    vi.useFakeTimers();
    const onAdvance = vi.fn();
    const states: boolean[] = [];
    const pacer = new Pacer(wpm, onAdvance, (running) => states.push(running));
    return { pacer, onAdvance, states };
  }

  it('starts, fires the advance callback, and pauses with state changes', () => {
    const { pacer, onAdvance, states } = createPacer(300);

    pacer.start(3); // 3 words at 300 WPM = 600 ms
    expect(pacer.isRunning).toBe(true);
    expect(states).toEqual([true]);

    vi.advanceTimersByTime(599);
    expect(onAdvance).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onAdvance).toHaveBeenCalledTimes(1);
    expect(pacer.isRunning).toBe(true);

    pacer.pause();
    expect(pacer.isRunning).toBe(false);
    expect(states).toEqual([true, false]);
  });

  it('reschedules immediately when WPM changes while running', () => {
    const { pacer, onAdvance } = createPacer(300);

    pacer.start(3); // 600 ms
    vi.advanceTimersByTime(100);

    pacer.setWpm(600); // 3 words at 600 WPM = 300 ms from now
    vi.advanceTimersByTime(299);
    expect(onAdvance).not.toHaveBeenCalled();

    vi.advanceTimersByTime(1);
    expect(onAdvance).toHaveBeenCalledTimes(1);

    pacer.pause();
  });

  it('does not schedule another tick when speed changes while the controller is advancing', () => {
    const { pacer, onAdvance } = createPacer(300);

    pacer.start(4); // 4 words at 300 WPM = 800 ms
    vi.advanceTimersByTime(800);
    expect(onAdvance).toHaveBeenCalledTimes(1);

    pacer.setWpm(600);
    vi.advanceTimersByTime(2000);
    expect(onAdvance).toHaveBeenCalledTimes(1);

    pacer.schedule(4); // 4 words at 600 WPM = 400 ms
    vi.advanceTimersByTime(399);
    expect(onAdvance).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(1);
    expect(onAdvance).toHaveBeenCalledTimes(2);

    pacer.pause();
  });

  it('cancels pending timers on pause and does not schedule while paused', () => {
    const { pacer, onAdvance, states } = createPacer(300);

    pacer.start(4); // 800 ms
    vi.advanceTimersByTime(400);
    pacer.pause();

    pacer.setWpm(100);
    vi.advanceTimersByTime(5000);

    expect(onAdvance).not.toHaveBeenCalled();
    expect(pacer.isRunning).toBe(false);
    expect(states).toEqual([true, false]);
  });
});

describe('hashString', () => {
  it('is deterministic and distinguishes different strings', () => {
    expect(hashString('hello world')).toBe(hashString('hello world'));
    expect(hashString('hello world')).not.toBe(hashString('hello worlds'));
    expect(hashString('')).toBe(hashString(''));
  });
});

describe('BlockTextMap', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('splits DOM Ranges across skipped inline groups and preserves virtual spaces', () => {
    const makeTextNode = (data: string): Text => ({ data, length: data.length } as unknown as Text);
    const nodeA = makeTextNode('Hello');
    const nodeB = makeTextNode('world');
    const nodeC = makeTextNode('after code');

    const createdRanges: Array<{ startNode: unknown; startOffset: number; endNode: unknown; endOffset: number }> = [];
    vi.stubGlobal('document', {
      createRange: () => {
        const range = {
          startNode: null as unknown,
          startOffset: 0,
          endNode: null as unknown,
          endOffset: 0,
          setStart(node: unknown, offset: number) {
            this.startNode = node;
            this.startOffset = offset;
          },
          setEnd(node: unknown, offset: number) {
            this.endNode = node;
            this.endOffset = offset;
          }
        };
        createdRanges.push(range);
        return range;
      }
    });

    const map = new BlockTextMap([
      { node: nodeA, groupId: 0 },
      { node: nodeB, groupId: 0, virtualSpaceBefore: true },
      { node: nodeC, groupId: 1, virtualSpaceBefore: true }
    ]);

    expect(map.text).toBe('Hello world after code');

    const ranges = map.toRanges(0, map.text.length);
    expect(ranges).toHaveLength(2);
    expect(createdRanges[0].startNode).toBe(nodeA);
    expect(createdRanges[0].endNode).toBe(nodeB);
    expect(createdRanges[1].startNode).toBe(nodeC);
    expect(createdRanges[1].endNode).toBe(nodeC);
    expect(map.offsetFor(nodeB, 2)).toBe(8);
  });
});

describe('Natural rhythm pacing', () => {
  it('computes exact linear timing when natural pacing is disabled', () => {
    expect(computeChunkDelayMs({ wordCount: 4, text: 'The quick brown fox.' }, 300, false)).toBe(800);
    expect(
      computeChunkDelayMs({ wordCount: 4, text: 'The quick brown fox.', isBlockBoundary: true }, 300, false)
    ).toBe(800);
  });

  it('adds progressive breathing pauses for clause, sentence, and paragraph boundaries', () => {
    const plain = computeChunkDelayMs({ wordCount: 4, text: 'the quick brown fox' }, 300, true);
    const comma = computeChunkDelayMs({ wordCount: 4, text: 'the quick brown fox,' }, 300, true);
    const sentence = computeChunkDelayMs({ wordCount: 4, text: 'the quick brown fox.' }, 300, true);
    const paragraph = computeChunkDelayMs(
      { wordCount: 4, text: 'the quick brown fox.', isBlockBoundary: true },
      300,
      true
    );

    expect(comma).toBeGreaterThan(plain);
    expect(sentence).toBeGreaterThan(comma);
    expect(paragraph).toBeGreaterThan(sentence);
  });

  it('gives dense long-word phrases slightly more dwell time than short function words', () => {
    const shortWords = computeChunkDelayMs({ wordCount: 4, text: 'in on at by' }, 300, true);
    const denseWords = computeChunkDelayMs(
      { wordCount: 4, text: 'neuropsychological methodological considerations persist' },
      300,
      true
    );

    expect(denseWords).toBeGreaterThan(shortWords);
  });
});

describe('Surface luminance and host pause settings', () => {
  it('classifies dark, light, and transparent CSS colors accurately', () => {
    expect(isDarkCssColor('rgb(18, 19, 24)')).toBe(true);
    expect(isDarkCssColor('rgba(20, 24, 32, 0.9)')).toBe(true);
    expect(isDarkCssColor('rgb(255, 255, 255)')).toBe(false);
    expect(isDarkCssColor('rgba(0, 0, 0, 0)')).toBeNull();
    expect(hexToRgba('#ffe58f', 0.3)).toBe('rgba(255, 229, 143, 0.3)');
  });

  it('normalizes disabled hosts and matches www variants', () => {
    expect(normalizeHostname('  WWW.Wikipedia.org ')).toBe('wikipedia.org');
    expect(normalizeHostname('not valid host')).toBeNull();

    const normalized = normalizeSettings({
      highlightStyle: 'underline',
      previewNextChunk: false,
      naturalPacing: false,
      disabledHosts: ['WWW.Example.com', 'example.com', 'mail.google.com', '']
    });

    expect(normalized.highlightStyle).toBe('underline');
    expect(normalized.previewNextChunk).toBe(false);
    expect(normalized.naturalPacing).toBe(false);
    expect(normalized.disabledHosts).toEqual(['example.com', 'mail.google.com']);
    expect(isHostDisabled(normalized, 'www.example.com')).toBe(true);
    expect(isHostDisabled(normalized, 'sub.example.com')).toBe(false);
  });

  it('selects the first visible viewport block rather than jumping to the top of the page', () => {
    const locator = new DomLocator();
    const fakeBlocks = [
      { element: { getBoundingClientRect: () => ({ top: -400, bottom: -200 }) } },
      { element: { getBoundingClientRect: () => ({ top: -50, bottom: 40 }) } },
      { element: { getBoundingClientRect: () => ({ top: 80, bottom: 180 }) } },
      { element: { getBoundingClientRect: () => ({ top: 900, bottom: 1000 }) } }
    ];
    (locator as unknown as { blocks: unknown[] }).blocks = fakeBlocks;

    expect(locator.findViewportBlockIndex(800)).toBe(2);
  });
});

describe('LocalOnnxChunker', () => {
  const baseConfig: LocalOnnxConfig = {
    baseUrl: 'http://127.0.0.1:8765',
    levelMode: 'auto',
    lang: 'auto',
    timeoutMs: 8000
  };

  it('preserves auto levelMode for 3-tier neural DP and honors explicit fine/coarse overrides', () => {
    expect(resolveOnnxLevelMode('auto', 'short')).toBe('auto');
    expect(resolveOnnxLevelMode('auto', 'standard')).toBe('auto');
    expect(resolveOnnxLevelMode('auto', 'long')).toBe('auto');
    expect(resolveOnnxLevelMode('fine', 'long')).toBe('fine');
    expect(resolveOnnxLevelMode('coarse', 'short')).toBe('coarse');
  });

  it('validates loopback URLs and rejects remote or non-HTTP endpoints', () => {
    expect(buildLocalOnnxUrl('http://127.0.0.1:8765', '/chunk')).toBe('http://127.0.0.1:8765/chunk');
    expect(buildLocalOnnxUrl('http://localhost:8765/', '/health')).toBe('http://localhost:8765/health');
    expect(buildLocalOnnxUrl('http://[::1]:8765/chunk', '/health')).toBe('http://[::1]:8765/health');
    expect(() => buildLocalOnnxUrl('https://evil.example:8765', '/chunk')).toThrow(/loopback/);
    expect(() => buildLocalOnnxUrl('file:///etc/passwd', '/chunk')).toThrow(/http or https/);
    expect(() => buildLocalOnnxUrl('', '/chunk')).toThrow(/empty/);
  });

  it('sends level_mode auto with distinct short/standard/long granularity and validates UTF-16 chunks', async () => {
    const requests: OnnxChunkRequest[] = [];
    const text = '今天天气真不错，我们一起去公园散步吧。';
    const transport: OnnxChunkTransport = async (req): Promise<OnnxChunkResponse> => {
      requests.push(req);
      return {
        lang: 'zh',
        level_mode: req.level_mode,
        mode: `dp:${req.granularity}`,
        latency_ms: 4.2,
        chunks: [
          { text: '今天天气真不错，', startOffset: 0, endOffset: 8, wordCount: 4, endLevel: 1 },
          { text: '我们一起去公园散步吧。', startOffset: 8, endOffset: 19, wordCount: 5, endLevel: 2 }
        ]
      };
    };

    const chunker = new LocalOnnxChunker(baseConfig, transport);
    const shortChunks = await chunker.chunk(text, { granularity: 'short' });
    const standardChunks = await chunker.chunk(text, { granularity: 'standard' });
    const longChunks = await chunker.chunk(text, { granularity: 'long' });

    expect(requests).toEqual([
      { text, lang: 'auto', level_mode: 'auto', granularity: 'short' },
      { text, lang: 'auto', level_mode: 'auto', granularity: 'standard' },
      { text, lang: 'auto', level_mode: 'auto', granularity: 'long' }
    ]);
    expect(shortChunks).toEqual([
      { text: '今天天气真不错，', startOffset: 0, endOffset: 8, wordCount: 4, endLevel: 1 },
      { text: '我们一起去公园散步吧。', startOffset: 8, endOffset: 19, wordCount: 5, endLevel: 2 }
    ]);
    expect(standardChunks).toHaveLength(2);
    expect(longChunks).toHaveLength(2);
  });

  it('throws on out-of-bounds or overlapping offsets from the ONNX server', async () => {
    const outOfBounds: OnnxChunkTransport = async () => ({
      lang: 'en',
      level_mode: 'fine',
      latency_ms: 1,
      chunks: [{ text: 'bad', startOffset: 0, endOffset: 999, wordCount: 1 }]
    });
    const overlapping: OnnxChunkTransport = async () => ({
      lang: 'en',
      level_mode: 'fine',
      latency_ms: 1,
      chunks: [
        { text: 'Hello ', startOffset: 0, endOffset: 6, wordCount: 1 },
        { text: 'world', startOffset: 4, endOffset: 11, wordCount: 1 }
      ]
    });

    await expect(
      new LocalOnnxChunker(baseConfig, outOfBounds).chunk('Hello world', { granularity: 'standard' })
    ).rejects.toThrow(/out-of-bounds/);

    await expect(
      new LocalOnnxChunker(baseConfig, overlapping).chunk('Hello world', { granularity: 'standard' })
    ).rejects.toThrow(/overlapping/);
  });

  it('falls back to local-rule in createDefaultRegistry when local ONNX server is unreachable', async () => {
    const failingTransport: OnnxChunkTransport = async () => {
      throw new Error('Failed to fetch');
    };
    const registry = createDefaultRegistry(
      { ...structuredClone(DEFAULT_SETTINGS), engine: 'local-onnx' },
      undefined,
      failingTransport
    );

    const result = await registry.chunk(SAMPLE, { granularity: 'standard' });

    expect(result.engineId).toBe('local-rule');
    expect(result.fallbackFrom).toBe('local-onnx');
    expect(result.error).toContain('Failed to fetch');
    expectValidChunks(SAMPLE, result.chunks);
  });

  it('normalizes localOnnxConfig fields and defaults engine to local-onnx', () => {
    expect(DEFAULT_SETTINGS.engine).toBe('local-onnx');
    expect(DEFAULT_SETTINGS.localOnnxConfig).toEqual({
      baseUrl: 'http://127.0.0.1:8765',
      levelMode: 'auto',
      lang: 'auto',
      timeoutMs: 8000
    });

    const normalized = normalizeSettings({
      engine: 'local-onnx',
      localOnnxConfig: {
        baseUrl: '  http://localhost:9000  ',
        levelMode: 'coarse',
        lang: 'ja',
        timeoutMs: 500
      }
    });
    expect(normalized.engine).toBe('local-onnx');
    expect(normalized.localOnnxConfig).toEqual({
      baseUrl: 'http://localhost:9000',
      levelMode: 'coarse',
      lang: 'ja',
      timeoutMs: 1000
    });

    const invalid = normalizeSettings({
      localOnnxConfig: {
        baseUrl: '   ',
        levelMode: 'invalid',
        lang: 'xx',
        timeoutMs: 'nope'
      }
    });
    expect(invalid.localOnnxConfig).toEqual(DEFAULT_SETTINGS.localOnnxConfig);
  });
});

describe('Multilingual readable block detection', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('recognizes CJK (zh/ja/ko), accented European, and English blocks while rejecting short UI text', () => {
    expect(looksReadableBlock('今天天气真不错，我们一起去公园散步吧。')).toBe(true);
    expect(looksReadableBlock('本日は晴天なり。公園で散歩しましょう。')).toBe(true);
    expect(looksReadableBlock('오늘 날씨가 정말 좋아서 공원에서 산책했어요.')).toBe(true);
    expect(looksReadableBlock("L'été dernier, François a visité Montréal avec sa famille.")).toBe(true);
    expect(looksReadableBlock('Übermäßig große Änderungen führen häufig zu Problemen.')).toBe(true);
    expect(looksReadableBlock('The quick brown fox jumps over the lazy dog.')).toBe(true);

    expect(looksReadableBlock('登录')).toBe(false);
    expect(looksReadableBlock('メニュー')).toBe(false);
    expect(looksReadableBlock('Sign in')).toBe(false);
    expect(looksReadableBlock('12345 67890 !@#$%')).toBe(false);
  });

  it('collects CJK and European paragraphs in DomLocator.refresh()', () => {
    const makeBlockEl = (text: string) => {
      const el = {
        nodeType: 1,
        tagName: 'P',
        isConnected: true,
        isContentEditable: false,
        parentElement: null as any,
        matches: (selector: string) => selector.includes('p') && !selector.includes('script'),
        closest: (selector: string) => (selector.includes('script') ? null : el),
        getClientRects: () => [{ width: 200, height: 24 }],
        getBoundingClientRect: () => ({ width: 200, height: 24, top: 20, bottom: 44 })
      };
      const textNode = {
        nodeType: 3,
        data: text,
        nodeValue: text,
        length: text.length,
        parentElement: el
      };
      return { el, textNode };
    };

    const zh = makeBlockEl('今天天气真不错，我们一起去公园散步吧。');
    const ja = makeBlockEl('本日は晴天なり。公園で散歩しましょう。');
    const ko = makeBlockEl('오늘 날씨가 정말 좋아서 공원에서 산책했어요.');
    const fr = makeBlockEl("L'été dernier, François a visité Montréal avec sa famille.");
    const shortUi = makeBlockEl('登录');
    const nodes = [zh.textNode, ja.textNode, ko.textNode, fr.textNode, shortUi.textNode];

    vi.stubGlobal('Node', { TEXT_NODE: 3, ELEMENT_NODE: 1 });
    vi.stubGlobal('NodeFilter', {
      SHOW_TEXT: 4,
      SHOW_ELEMENT: 1,
      FILTER_ACCEPT: 1,
      FILTER_REJECT: 2,
      FILTER_SKIP: 3
    });
    vi.stubGlobal('HTMLElement', Object);
    vi.stubGlobal('window', {
      getComputedStyle: () => ({ display: 'block', visibility: 'visible', opacity: '1', overflow: 'visible' })
    });
    vi.stubGlobal('document', {
      body: {},
      createTreeWalker: (_root: unknown, _what: unknown, filter: { acceptNode: (n: any) => number }) => {
        let idx = 0;
        return {
          nextNode() {
            while (idx < nodes.length) {
              const candidate = nodes[idx++];
              if (filter.acceptNode(candidate) === 1) return candidate;
            }
            return null;
          }
        };
      }
    });

    const locator = new DomLocator();
    locator.refresh();

    expect(locator.getBlocks().map((b) => b.text)).toEqual([
      '今天天气真不错，我们一起去公园散步吧。',
      '本日は晴天なり。公園で散歩しましょう。',
      '오늘 날씨가 정말 좋아서 공원에서 산책했어요.',
      "L'été dernier, François a visité Montréal avec sa famille."
    ]);
  });
});
