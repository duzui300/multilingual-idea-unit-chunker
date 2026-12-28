import type { IChunkerEngine } from '../base';
import type { ChunkOptions, TextChunk } from '../types';

/**
 * Reserved adapter slot for dependency-parse chunking via spaCy WASM or a local
 * sidecar service. The registry will transparently fall back to the local rule
 * engine until this is implemented.
 */
export class SpacyChunker implements IChunkerEngine {
  readonly id = 'spacy';
  readonly name = 'spaCy syntax engine';
  readonly description =
    'Planned adapter for spaCy dependency parsing (WASM or local service). Not available yet.';

  async chunk(_text: string, _options: ChunkOptions): Promise<TextChunk[]> {
    throw new Error(
      'The spaCy engine is not implemented yet. The local rule engine will be used instead.'
    );
  }
}
