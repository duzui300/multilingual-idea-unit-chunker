import type { HighlightStyle } from '../chunker/types';

const ACTIVE_HIGHLIGHT = 'chunk-reader-active';
const NEXT_HIGHLIGHT = 'chunk-reader-next';
const DIM_HIGHLIGHT = 'chunk-reader-dim';
const DEFAULT_THEME = '#ffe58f';
const HEX_COLOR = /^#(?:[0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;

export interface RgbColor {
  r: number;
  g: number;
  b: number;
  a: number;
}

export function parseHexColor(hex: string): RgbColor | null {
  if (!HEX_COLOR.test(hex)) return null;
  const raw = hex.slice(1);
  if (raw.length === 3 || raw.length === 4) {
    const r = Number.parseInt(raw[0] + raw[0], 16);
    const g = Number.parseInt(raw[1] + raw[1], 16);
    const b = Number.parseInt(raw[2] + raw[2], 16);
    const a = raw.length === 4 ? Number.parseInt(raw[3] + raw[3], 16) / 255 : 1;
    return { r, g, b, a };
  }
  const r = Number.parseInt(raw.slice(0, 2), 16);
  const g = Number.parseInt(raw.slice(2, 4), 16);
  const b = Number.parseInt(raw.slice(4, 6), 16);
  const a = raw.length === 8 ? Number.parseInt(raw.slice(6, 8), 16) / 255 : 1;
  return { r, g, b, a };
}

export function parseCssRgb(color: string): RgbColor | null {
  const match = color.match(
    /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i
  );
  if (!match) return null;
  const r = Number(match[1]);
  const g = Number(match[2]);
  const b = Number(match[3]);
  let a = 1;
  if (match[4] !== undefined) {
    a = match[4].endsWith('%') ? Number.parseFloat(match[4]) / 100 : Number(match[4]);
  }
  if (![r, g, b, a].every(Number.isFinite)) return null;
  return { r, g, b, a };
}

export function hexToRgba(hex: string, alpha: number): string {
  const rgb = parseHexColor(hex) ?? parseHexColor(DEFAULT_THEME)!;
  return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha})`;
}

/**
 * Darkens a pastel highlight swatch slightly so it stays crisp and legible as
 * an underline on light backgrounds.
 */
function underlineColorForLight(hex: string): string {
  const rgb = parseHexColor(hex) ?? parseHexColor(DEFAULT_THEME)!;
  const factor = 0.72;
  return `rgb(${Math.round(rgb.r * factor)}, ${Math.round(rgb.g * factor)}, ${Math.round(rgb.b * factor)})`;
}

/**
 * Returns true if the given CSS rgb/rgba color is an opaque/semi-opaque dark
 * surface, false if light, or null if transparent/unparseable.
 */
export function isDarkCssColor(cssColor: string): boolean | null {
  const parsed = parseCssRgb(cssColor);
  if (!parsed || parsed.a < 0.25) return null;
  const luminance = (0.2126 * parsed.r + 0.7152 * parsed.g + 0.0722 * parsed.b) / 255;
  return luminance < 0.45;
}

function detectDarkSurface(element: HTMLElement | null): boolean {
  if (typeof window === 'undefined' || typeof window.getComputedStyle !== 'function') {
    return false;
  }

  let cursor: HTMLElement | null = element;
  while (cursor) {
    const bg = window.getComputedStyle(cursor).backgroundColor;
    const verdict = isDarkCssColor(bg);
    if (verdict !== null) return verdict;
    cursor = cursor.parentElement;
  }

  const rootBg = document.documentElement
    ? window.getComputedStyle(document.documentElement).backgroundColor
    : '';
  const rootVerdict = isDarkCssColor(rootBg);
  if (rootVerdict !== null) return rootVerdict;

  return false;
}

/**
 * Renders the active chunk, optional parafoveal next-chunk preview, and
 * spotlight dimming with the CSS Custom Highlight API. No host DOM text nodes
 * are split, wrapped, or modified.
 */
export class ChunkHighlightRenderer {
  private readonly supported: boolean;
  private readonly activeHighlight: Highlight | null;
  private readonly nextHighlight: Highlight | null;
  private readonly dimHighlight: Highlight | null;
  private styleSheet: CSSStyleSheet | null = null;
  private styleElement: HTMLStyleElement | null = null;
  private themeColor = DEFAULT_THEME;
  private highlightStyle: HighlightStyle = 'background';
  private spotlight = false;
  private previewNext = true;
  private darkSurface = false;

  constructor() {
    this.supported =
      typeof CSS !== 'undefined' &&
      typeof Highlight !== 'undefined' &&
      typeof CSS.highlights !== 'undefined';

    if (this.supported) {
      this.dimHighlight = new Highlight();
      this.nextHighlight = new Highlight();
      this.activeHighlight = new Highlight();
      this.dimHighlight.priority = 1;
      this.nextHighlight.priority = 2;
      this.activeHighlight.priority = 3;
      CSS.highlights.set(DIM_HIGHLIGHT, this.dimHighlight);
      CSS.highlights.set(NEXT_HIGHLIGHT, this.nextHighlight);
      CSS.highlights.set(ACTIVE_HIGHLIGHT, this.activeHighlight);
      this.syncStyles();
    } else {
      this.activeHighlight = null;
      this.nextHighlight = null;
      this.dimHighlight = null;
    }
  }

  get isSupported(): boolean {
    return this.supported;
  }

  setThemeColor(color: string): void {
    this.themeColor = HEX_COLOR.test(color) ? color : DEFAULT_THEME;
    if (this.supported) this.syncStyles();
  }

  setHighlightStyle(style: HighlightStyle): void {
    if (this.highlightStyle === style) return;
    this.highlightStyle = style;
    if (this.supported) this.syncStyles();
  }

  setSpotlight(enabled: boolean): void {
    this.spotlight = enabled;
    if (!enabled) this.dimHighlight?.clear();
  }

  setPreviewNext(enabled: boolean): void {
    this.previewNext = enabled;
    if (!enabled) this.nextHighlight?.clear();
  }

  setSurfaceElement(element: HTMLElement | null): void {
    if (!this.supported) return;
    const dark = detectDarkSurface(element);
    if (dark !== this.darkSurface) {
      this.darkSurface = dark;
      this.syncStyles();
    }
  }

  render(active: Range | Range[] | null, dimRanges: Range[], nextRanges: Range[] = []): void {
    if (!this.supported) return;

    this.activeHighlight?.clear();
    this.nextHighlight?.clear();
    this.dimHighlight?.clear();

    if (Array.isArray(active)) {
      for (const range of active) this.activeHighlight?.add(range);
    } else if (active) {
      this.activeHighlight?.add(active);
    }

    if (this.previewNext) {
      for (const range of nextRanges) this.nextHighlight?.add(range);
    }

    if (this.spotlight) {
      for (const range of dimRanges) this.dimHighlight?.add(range);
    }
  }

  clear(): void {
    this.activeHighlight?.clear();
    this.nextHighlight?.clear();
    this.dimHighlight?.clear();
  }

  destroy(): void {
    this.clear();

    if (this.supported) {
      CSS.highlights.delete(ACTIVE_HIGHLIGHT);
      CSS.highlights.delete(NEXT_HIGHLIGHT);
      CSS.highlights.delete(DIM_HIGHLIGHT);
    }

    if (this.styleSheet) {
      try {
        document.adoptedStyleSheets = document.adoptedStyleSheets.filter(
          (sheet) => sheet !== this.styleSheet
        );
      } catch {
        // Ignore environments that do not allow mutation of adoptedStyleSheets.
      }
      this.styleSheet = null;
    }

    this.styleElement?.remove();
    this.styleElement = null;
  }

  private syncStyles(): void {
    const activeRule =
      this.highlightStyle === 'underline'
        ? [
            `::highlight(${ACTIVE_HIGHLIGHT}) {`,
            '  background-color: transparent !important;',
            `  text-decoration: underline 2.5px solid ${
              this.darkSurface ? this.themeColor : underlineColorForLight(this.themeColor)
            } !important;`,
            '  text-underline-offset: 4px;',
            '}'
          ]
        : this.darkSurface
          ? [
              `::highlight(${ACTIVE_HIGHLIGHT}) {`,
              `  background-color: ${hexToRgba(this.themeColor, 0.28)} !important;`,
              '  color: #f8fafc !important;',
              '  text-decoration: inherit;',
              '}'
            ]
          : [
              `::highlight(${ACTIVE_HIGHLIGHT}) {`,
              `  background-color: ${this.themeColor} !important;`,
              '  color: #10131a !important;',
              '  text-decoration: inherit;',
              '}'
            ];

    const nextRule =
      this.highlightStyle === 'underline'
        ? [
            `::highlight(${NEXT_HIGHLIGHT}) {`,
            '  background-color: transparent !important;',
            `  text-decoration: underline 1.5px dotted ${hexToRgba(
              this.themeColor,
              this.darkSurface ? 0.5 : 0.85
            )} !important;`,
            '  text-underline-offset: 4px;',
            '}'
          ]
        : [
            `::highlight(${NEXT_HIGHLIGHT}) {`,
            `  background-color: ${hexToRgba(
              this.themeColor,
              this.darkSurface ? 0.11 : 0.3
            )} !important;`,
            '}'
          ];

    const dimRule = [
      `::highlight(${DIM_HIGHLIGHT}) {`,
      `  color: ${
        this.darkSurface ? 'rgba(203, 213, 225, 0.34)' : 'rgba(107, 114, 128, 0.42)'
      } !important;`,
      '  background-color: transparent !important;',
      '}'
    ];

    const css = [...activeRule, ...nextRule, ...dimRule].join('\n');

    try {
      if (!this.styleSheet && 'adoptedStyleSheets' in document) {
        this.styleSheet = new CSSStyleSheet();
        document.adoptedStyleSheets = [...document.adoptedStyleSheets, this.styleSheet];
      }
      if (this.styleSheet) {
        this.styleSheet.replaceSync(css);
        return;
      }
    } catch {
      // Fall through to a style element.
    }

    if (!this.styleElement) {
      this.styleElement = document.createElement('style');
      this.styleElement.id = 'chunk-reader-highlight-style';
      (document.head ?? document.documentElement).appendChild(this.styleElement);
    }
    this.styleElement.textContent = css;
  }
}
