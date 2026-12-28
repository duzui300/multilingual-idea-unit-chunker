import { looksReadableBlock } from '../chunker/utils/text';

const BLOCK_SELECTOR = [
  'p',
  'li',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'blockquote',
  'td',
  'th',
  'figcaption',
  'dd',
  'dt',
  'summary',
  'div',
  'section',
  'article'
].join(', ');

const SKIP_SELECTOR = [
  'script',
  'style',
  'noscript',
  'svg',
  'canvas',
  'pre',
  'code',
  'kbd',
  'samp',
  'textarea',
  'input',
  'select',
  'button',
  'nav',
  'header',
  'aside',
  'footer',
  'form',
  'dialog',
  'sup.reference',
  'sup[id^="cite"]',
  '[role="dialog"]',
  '[role="navigation"]',
  '[role="banner"]',
  '[role="contentinfo"]',
  '[role="complementary"]',
  '[role="menu"]',
  '[role="toolbar"]',
  'chunk-reader-widget',
  '.katex',
  '.MathJax',
  'mjx-container',
  '[hidden]',
  '[contenteditable=""]',
  '[contenteditable="true"]',
  '[contenteditable="plaintext-only"]',
  '[aria-hidden="true"]'
].join(', ');

export interface TextSegment {
  node: Text;
  start: number;
  end: number;
  /** Segments sharing a groupId are not separated by skipped inline nodes (e.g. <code>). */
  groupId: number;
}

export interface TextNodeEntry {
  node: Text;
  groupId: number;
  /** Optional synthetic separator inserted before this node (e.g. for <br>). */
  virtualSpaceBefore?: boolean;
}

/**
 * Maps offsets in a concatenated block string back to DOM text nodes. Offsets
 * never require modifying the page; ranges are created on demand and split across
 * skipped inline elements (like <code>) so excluded elements are never highlighted.
 */
export class BlockTextMap {
  readonly text: string;
  readonly segments: TextSegment[];
  private readonly segmentByNode = new Map<Text, TextSegment>();

  constructor(input: Text[] | TextNodeEntry[]) {
    const entries: TextNodeEntry[] = input.map((item) =>
      'node' in item ? item : { node: item, groupId: 0 }
    );

    const parts: string[] = [];
    const segments: TextSegment[] = [];
    let offset = 0;
    let endsWithSpace = true;

    for (const entry of entries) {
      const value = entry.node.data;
      if (!value) continue;

      if (entry.virtualSpaceBefore && !endsWithSpace && !/^\s/.test(value)) {
        parts.push(' ');
        offset += 1;
        endsWithSpace = true;
      }

      const segment: TextSegment = {
        node: entry.node,
        start: offset,
        end: offset + value.length,
        groupId: entry.groupId
      };
      segments.push(segment);
      this.segmentByNode.set(entry.node, segment);
      parts.push(value);
      offset += value.length;
      endsWithSpace = /\s$/.test(value);
    }

    this.text = parts.join('');
    this.segments = segments;
  }

  offsetFor(node: Text, offset: number): number | null {
    const segment = this.segmentByNode.get(node);
    if (!segment) return null;
    const clamped = Math.max(0, Math.min(offset, segment.end - segment.start));
    return segment.start + clamped;
  }

  locate(offset: number): { node: Text; offset: number } | null {
    if (this.segments.length === 0) return null;

    const clamped = Math.max(0, Math.min(offset, this.text.length));
    const last = this.segments[this.segments.length - 1];

    if (clamped >= last.end) {
      return { node: last.node, offset: last.end - last.start };
    }

    let low = 0;
    let high = this.segments.length - 1;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (this.segments[middle].end <= clamped) low = middle + 1;
      else high = middle;
    }

    const segment = this.segments[low];
    const localOffset = Math.max(0, clamped - segment.start);
    return { node: segment.node, offset: localOffset };
  }

  toRange(start: number, end: number): Range | null {
    const ranges = this.toRanges(start, end);
    return ranges[0] ?? null;
  }

  /**
   * Produces one DOM Range per contiguous text-node group overlapping [start, end],
   * preventing skipped inline nodes (such as <code> or <br>) from being highlighted.
   */
  toRanges(start: number, end: number): Range[] {
    const safeStart = Math.max(0, Math.min(start, this.text.length));
    const safeEnd = Math.max(0, Math.min(end, this.text.length));
    if (safeEnd <= safeStart || this.segments.length === 0) return [];

    const runs: Array<{
      groupId: number;
      startNode: Text;
      startOffset: number;
      endNode: Text;
      endOffset: number;
    }> = [];

    for (const segment of this.segments) {
      if (segment.end <= safeStart) continue;
      if (segment.start >= safeEnd) break;

      const localStart = Math.max(0, safeStart - segment.start);
      const localEnd = Math.min(segment.end - segment.start, safeEnd - segment.start);
      if (localEnd <= localStart) continue;

      const currentRun = runs[runs.length - 1];
      if (currentRun && currentRun.groupId === segment.groupId) {
        currentRun.endNode = segment.node;
        currentRun.endOffset = localEnd;
      } else {
        runs.push({
          groupId: segment.groupId,
          startNode: segment.node,
          startOffset: localStart,
          endNode: segment.node,
          endOffset: localEnd
        });
      }
    }

    const ranges: Range[] = [];
    for (const run of runs) {
      try {
        const range = document.createRange();
        range.setStart(run.startNode, run.startOffset);
        range.setEnd(run.endNode, run.endOffset);
        ranges.push(range);
      } catch {
        // Ignore detached or mutated nodes.
      }
    }
    return ranges;
  }
}

export interface TextBlock {
  element: HTMLElement;
  text: string;
  map: BlockTextMap;
}

export interface PointHit {
  block: TextBlock;
  node: Text;
  offset: number;
}

interface ElementCollectorState {
  entries: TextNodeEntry[];
  groupId: number;
  pendingVirtualSpace: boolean;
  lastAcceptedHadNonSpace: boolean;
}

function isSkippedElement(element: Element): boolean {
  if (element.matches(SKIP_SELECTOR)) return true;
  if (element instanceof HTMLElement && element.isContentEditable) return true;
  return false;
}

/**
 * Scans English paragraph-like blocks and resolves mouse coordinates to a
 * block/text offset. A rescan is cheap enough to run after DOM mutations.
 */
export class DomLocator {
  private blocks: TextBlock[] = [];
  private readonly blockByElement = new Map<Element, TextBlock>();
  private readonly blockByNode = new Map<Text, TextBlock>();

  refresh(): void {
    this.blocks = [];
    this.blockByElement.clear();
    this.blockByNode.clear();

    const root = document.body;
    if (!root) return;

    const statesByElement = new Map<HTMLElement, ElementCollectorState>();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT, {
      acceptNode: (node: Node): number => this.acceptNode(node, statesByElement)
    });

    let current = walker.nextNode();
    while (current) {
      if (current.nodeType === Node.TEXT_NODE) {
        const textNode = current as Text;
        const element = this.findBlockElement(textNode);
        if (element) {
          let state = statesByElement.get(element);
          if (!state) {
            state = {
              entries: [],
              groupId: 0,
              pendingVirtualSpace: false,
              lastAcceptedHadNonSpace: false
            };
            statesByElement.set(element, state);
          }

          const value = textNode.data;
          const isWhitespaceOnly = value.trim().length === 0;

          if (isWhitespaceOnly) {
            if (state.lastAcceptedHadNonSpace) {
              state.pendingVirtualSpace = true;
            }
          } else {
            state.entries.push({
              node: textNode,
              groupId: state.groupId,
              virtualSpaceBefore: state.pendingVirtualSpace
            });
            state.pendingVirtualSpace = false;
            state.lastAcceptedHadNonSpace = true;
          }
        }
      }
      current = walker.nextNode();
    }

    for (const [element, state] of statesByElement) {
      if (state.entries.length === 0) continue;
      if (!element.isConnected || !isElementVisible(element)) continue;

      const map = new BlockTextMap(state.entries);
      if (!looksReadableBlock(map.text)) continue;

      const block: TextBlock = { element, text: map.text, map };
      this.blocks.push(block);
      this.blockByElement.set(element, block);
      for (const segment of map.segments) this.blockByNode.set(segment.node, block);
    }
  }

  getBlocks(): readonly TextBlock[] {
    return this.blocks;
  }

  /**
   * Returns the index of the first readable block visible in the current
   * viewport (preferring blocks whose top edge is on-screen), or -1 if no
   * blocks exist.
   */
  findViewportBlockIndex(
    viewportHeight = typeof window !== 'undefined' ? window.innerHeight : 0
  ): number {
    if (this.blocks.length === 0) return -1;
    if (viewportHeight <= 0) return 0;

    let firstOverlapping = -1;
    for (let index = 0; index < this.blocks.length; index += 1) {
      const rect = this.blocks[index].element.getBoundingClientRect();
      if (rect.bottom <= 0) continue;
      if (rect.top >= viewportHeight) break;
      if (rect.top >= -12 && rect.top <= viewportHeight * 0.85) {
        return index;
      }
      if (firstOverlapping < 0) firstOverlapping = index;
    }

    return firstOverlapping >= 0 ? firstOverlapping : 0;
  }

  blockForNode(node: Node | null): TextBlock | null {
    if (!node) return null;

    if (node.nodeType === Node.TEXT_NODE) {
      const direct = this.blockByNode.get(node as Text);
      if (direct) return direct;
    }

    let element: Element | null =
      node.nodeType === Node.ELEMENT_NODE ? (node as Element) : node.parentElement;

    while (element) {
      if (isSkippedElement(element)) return null;
      const block = this.blockByElement.get(element);
      if (block) return block;
      element = element.parentElement;
    }

    return null;
  }

  hitTest(clientX: number, clientY: number): PointHit | null {
    let node: Node | null = null;
    let offset = 0;

    if (typeof document.caretPositionFromPoint === 'function') {
      try {
        const position = document.caretPositionFromPoint(clientX, clientY);
        if (position) {
          node = position.offsetNode;
          offset = position.offset;
        }
      } catch {
        // Ignore and try the WebKit API below.
      }
    }

    if (!node && typeof document.caretRangeFromPoint === 'function') {
      try {
        const range = document.caretRangeFromPoint(clientX, clientY);
        if (range) {
          node = range.startContainer;
          offset = range.startOffset;
        }
      } catch {
        // No caret position at this point.
      }
    }

    if (!node) return null;

    const block = this.blockForNode(node);
    if (!block) return null;

    if (node.nodeType === Node.TEXT_NODE) {
      if (block.map.offsetFor(node as Text, offset) === null) return null;
      return { block, node: node as Text, offset };
    }

    const first = block.map.segments[0];
    if (!first) return null;
    return { block, node: first.node, offset: 0 };
  }

  private acceptNode(
    node: Node,
    statesByElement: Map<HTMLElement, ElementCollectorState>
  ): number {
    if (node.nodeType === Node.ELEMENT_NODE) {
      const element = node as Element;
      if (isSkippedElement(element)) {
        const ancestorBlock = element.parentElement?.closest(BLOCK_SELECTOR);
        if (ancestorBlock instanceof HTMLElement) {
          const state = statesByElement.get(ancestorBlock);
          if (state) {
            state.groupId += 1;
            state.pendingVirtualSpace = true;
          }
        }
        return NodeFilter.FILTER_REJECT;
      }

      if (element.tagName === 'BR' || element.matches(BLOCK_SELECTOR)) {
        const ancestorBlock = element.parentElement?.closest(BLOCK_SELECTOR);
        if (ancestorBlock instanceof HTMLElement) {
          const state = statesByElement.get(ancestorBlock);
          if (state) {
            state.groupId += 1;
            state.pendingVirtualSpace = true;
          }
        }
        return NodeFilter.FILTER_SKIP;
      }

      return NodeFilter.FILTER_SKIP;
    }

    const value = node.nodeValue;
    if (!value || value.length === 0) return NodeFilter.FILTER_REJECT;

    const parent = (node as Text).parentElement;
    if (!parent) return NodeFilter.FILTER_REJECT;
    if (parent.closest(SKIP_SELECTOR) || parent.isContentEditable) {
      return NodeFilter.FILTER_REJECT;
    }

    return NodeFilter.FILTER_ACCEPT;
  }

  private findBlockElement(node: Text): HTMLElement | null {
    const parent = node.parentElement;
    if (!parent) return null;

    const element = parent.closest(BLOCK_SELECTOR);
    if (!(element instanceof HTMLElement)) return null;
    if (element.closest(SKIP_SELECTOR) || element.isContentEditable) return null;

    return element;
  }
}

function isElementVisible(element: HTMLElement): boolean {
  if (element.getClientRects().length === 0) return false;

  const style = window.getComputedStyle(element);
  if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
    return false;
  }

  const rect = element.getBoundingClientRect();
  if (rect.width <= 1 && rect.height <= 1 && style.overflow === 'hidden') {
    return false;
  }

  return true;
}
