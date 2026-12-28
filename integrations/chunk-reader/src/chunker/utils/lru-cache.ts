/**
 * Minimal insertion-ordered LRU cache. `get` refreshes recency, `set` evicts
 * the least recently used entry when full. Values must be non-undefined.
 */
export class LRUCache<K, V> {
  private readonly map = new Map<K, V>();

  constructor(private readonly capacity: number) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError('LRUCache capacity must be a positive integer');
    }
  }

  get size(): number {
    return this.map.size;
  }

  has(key: K): boolean {
    return this.map.has(key);
  }

  get(key: K): V | undefined {
    const value = this.map.get(key);
    if (value === undefined) return undefined;
    this.map.delete(key);
    this.map.set(key, value);
    return value;
  }

  set(key: K, value: V): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.capacity) {
      const oldest = this.map.keys().next();
      if (!oldest.done) this.map.delete(oldest.value);
    }
    this.map.set(key, value);
  }

  delete(key: K): boolean {
    return this.map.delete(key);
  }

  clear(): void {
    this.map.clear();
  }
}

/**
 * Deterministic 64-bit-ish FNV/djb2 hybrid hash, rendered as a compact string.
 * Used for cache keys so long paragraphs do not need to be kept as keys.
 */
export function hashString(value: string): string {
  let hash1 = 0x811c9dc5;
  let hash2 = 0x1000193;

  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    hash1 = Math.imul(hash1 ^ code, 0x01000193);
    hash2 = Math.imul(hash2 + code, 0x85ebca6b);
  }

  hash1 = Math.imul(hash1 ^ (hash1 >>> 16), 0x7feb352d);
  hash2 = Math.imul(hash2 ^ (hash2 >>> 13), 0x846ca68b);

  return `${(hash1 >>> 0).toString(36)}${(hash2 >>> 0).toString(36)}${value.length.toString(36)}`;
}
