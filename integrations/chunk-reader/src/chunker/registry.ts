import type { IChunkerEngine } from './base';
import { LocalOnnxChunker, type OnnxChunkTransport } from './engines/local-onnx-chunker';
import { LocalRuleChunker } from './engines/local-rule-chunker';
import { OpenAICompatibleChunker } from './engines/openai-compatible-chunker';
import type { CompletionTransport } from './engines/openai-transport';
import { SpacyChunker } from './engines/spacy-chunker';
import type { ChunkOptions, ExtensionSettings, TextChunk } from './types';
import { toErrorMessage } from './utils/text';

export interface ChunkResult {
  chunks: TextChunk[];
  engineId: string;
  engineName: string;
  /** Set when the selected engine failed and the local engine answered. */
  fallbackFrom?: string;
  /** Human-readable reason for the fallback. */
  error?: string;
}

export interface EngineInfo {
  id: string;
  name: string;
  description: string;
}

/**
 * Registry and dispatcher for chunking engines. The registry owns the active
 * engine selection and the graceful degradation path: if the selected engine
 * throws (network failure, bad key, timeout, unimplemented adapter), the local
 * offline engine answers instead.
 */
export class ChunkerRegistry {
  private readonly engines = new Map<string, IChunkerEngine>();
  private readonly fallbackEngineId = 'local-rule';
  private activeEngineId = this.fallbackEngineId;

  register(engine: IChunkerEngine): this {
    this.engines.set(engine.id, engine);
    return this;
  }

  setActiveEngine(id: string): void {
    this.activeEngineId = id;
  }

  getActiveEngineId(): string {
    return this.activeEngineId;
  }

  getEngine(id: string): IChunkerEngine | undefined {
    return this.engines.get(id);
  }

  listEngines(): EngineInfo[] {
    return [...this.engines.values()].map((engine) => ({
      id: engine.id,
      name: engine.name,
      description: engine.description
    }));
  }

  async chunk(text: string, options: ChunkOptions): Promise<ChunkResult> {
    const active =
      this.engines.get(this.activeEngineId) ?? this.engines.get(this.fallbackEngineId);

    if (!active) throw new Error('No chunking engine is registered');

    if (!text || text.trim().length === 0) {
      return { chunks: [], engineId: active.id, engineName: active.name };
    }

    try {
      const chunks = await active.chunk(text, options);
      return { chunks, engineId: active.id, engineName: active.name };
    } catch (error) {
      const message = toErrorMessage(error);

      if (active.id === this.fallbackEngineId) {
        throw new Error(`${active.name} failed: ${message}`);
      }

      const fallback = this.engines.get(this.fallbackEngineId);
      if (!fallback) {
        throw new Error(`${active.name} failed (${message}) and no fallback engine is available`);
      }

      const chunks = await fallback.chunk(text, options);
      return {
        chunks,
        engineId: fallback.id,
        engineName: fallback.name,
        fallbackFrom: active.id,
        error: message
      };
    }
  }
}

export function createDefaultRegistry(
  settings: ExtensionSettings,
  transport?: CompletionTransport,
  onnxTransport?: OnnxChunkTransport
): ChunkerRegistry {
  const registry = new ChunkerRegistry();
  registry.register(new LocalOnnxChunker(settings.localOnnxConfig, onnxTransport));
  registry.register(new LocalRuleChunker());
  registry.register(
    transport
      ? new OpenAICompatibleChunker(settings.openAIConfig, transport)
      : new OpenAICompatibleChunker(settings.openAIConfig)
  );
  registry.register(new SpacyChunker());
  registry.setActiveEngine(settings.engine);
  return registry;
}
