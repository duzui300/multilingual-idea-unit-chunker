import { TextChunk, ChunkOptions } from './types';

export interface IChunkerEngine {
  readonly id: string;
  readonly name: string;
  readonly description: string;

  /**
   * Chunks a given English text into an array of meaningful syntactic units.
   * @param text The input sentence or paragraph
   * @param options Granularity and configuration
   */
  chunk(text: string, options: ChunkOptions): Promise<TextChunk[]>;
}
