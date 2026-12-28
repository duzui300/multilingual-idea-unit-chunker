import { clampWpm, type Granularity } from '../chunker/types';

export type WidgetTone = 'ok' | 'warn' | 'error';

export interface FloatWidgetCallbacks {
  onTogglePacer: () => void;
  onWpmChange: (wpm: number) => void;
  onGranularityChange: (granularity: Granularity) => void;
  onToggleSpotlight?: () => void;
  onDisable?: () => void;
}

export interface FloatWidgetState {
  playing: boolean;
  wpm: number;
  granularity: Granularity;
  spotlight: boolean;
  collapsed: boolean;
  progress: number | null;
  engineLabel: string;
  engineTone: WidgetTone;
}

interface SavedWidgetLayout {
  left?: number;
  top?: number;
  collapsed?: boolean;
}

const LAYOUT_STORAGE_KEY = 'chunk-reader:widget-layout';
const SVG_NS = 'http://www.w3.org/2000/svg';

const HOST_STYLES = [
  'position: fixed',
  'right: 18px',
  'bottom: 18px',
  'z-index: 2147483647',
  'display: none',
  'width: max-content',
  'max-width: calc(100vw - 24px)',
  'font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
].join('; ');

const SHADOW_STYLES = `
  :host { all: initial; }
  *, *::before, *::after { box-sizing: border-box; }
  [hidden] { display: none !important; }
  .shell { display: inline-flex; align-items: center; }
  .pill {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 7px 9px 7px 8px;
    border-radius: 999px;
    background: rgba(19, 22, 30, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.34), 0 2px 6px rgba(0, 0, 0, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(14px) saturate(150%);
    color: #f3f5fa;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 12px;
    line-height: 1;
    user-select: none;
    -webkit-user-select: none;
  }
  .pill.is-playing {
    border-color: rgba(255, 209, 102, 0.48);
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.36), 0 0 0 1px rgba(255, 209, 102, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  .progress-track {
    position: absolute;
    left: 14px;
    right: 14px;
    bottom: 0;
    height: 2px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
    opacity: 0;
    transition: opacity 0.2s ease;
    pointer-events: none;
  }
  .progress-track.visible { opacity: 1; }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #ffd166, #a698ff);
    border-radius: 999px;
    transition: width 0.2s ease;
  }
  button {
    font: inherit;
    color: inherit;
    background: none;
    border: 0;
    padding: 0;
    margin: 0;
    cursor: pointer;
  }
  button:focus-visible { outline: 2px solid #ffd166; outline-offset: 2px; }
  svg { display: block; flex: 0 0 auto; }
  .grip {
    width: 9px;
    height: 20px;
    border-radius: 4px;
    cursor: grab;
    background-image: radial-gradient(circle, rgba(255, 255, 255, 0.42) 1px, transparent 1.3px);
    background-size: 4px 4px;
    background-position: center;
    opacity: 0.7;
    flex: 0 0 auto;
  }
  .grip:active { cursor: grabbing; }
  .icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    transition: background-color 0.15s ease, color 0.15s ease;
    flex: 0 0 auto;
  }
  .icon:hover { background: rgba(255, 255, 255, 0.12); }
  .play { background: rgba(255, 209, 102, 0.16); color: #ffd166; }
  .play:hover { background: rgba(255, 209, 102, 0.26); }
  .pill.is-playing .play { background: #ffd166; color: #191b22; }
  .spotlight-btn { color: rgba(255, 255, 255, 0.55); width: 24px; height: 24px; }
  .spotlight-btn:hover { color: #fff; background: rgba(255, 255, 255, 0.12); }
  .spotlight-btn.active { color: #ffd166; background: rgba(255, 209, 102, 0.18); }
  .speed {
    display: flex;
    align-items: center;
    gap: 2px;
    padding: 0 3px;
    border-left: 1px solid rgba(255, 255, 255, 0.09);
    border-right: 1px solid rgba(255, 255, 255, 0.09);
  }
  .mini {
    width: 18px;
    height: 24px;
    border-radius: 6px;
    color: rgba(255, 255, 255, 0.62);
    font-size: 13px;
  }
  .mini:hover { color: #fff; background: rgba(255, 255, 255, 0.1); }
  .wpm-value {
    min-width: 28px;
    text-align: center;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    font-size: 11.5px;
    color: #f3f5fa;
  }
  .gran { display: flex; align-items: center; gap: 2px; }
  .gran-btn {
    width: 22px;
    height: 22px;
    border-radius: 7px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.3px;
    color: rgba(255, 255, 255, 0.48);
    transition: background-color 0.15s ease, color 0.15s ease;
  }
  .gran-btn:hover { color: #fff; background: rgba(255, 255, 255, 0.1); }
  .gran-btn.active { color: #191b22; background: #ffd166; }
  .engine { display: inline-flex; align-items: center; gap: 4px; min-width: 0; max-width: 72px; padding-left: 2px; }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34d399;
    flex: 0 0 auto;
    box-shadow: 0 0 0 2px rgba(52, 211, 153, 0.15);
  }
  .dot.tone-warn { background: #fbbf24; box-shadow: 0 0 0 2px rgba(251, 191, 36, 0.15); }
  .dot.tone-error { background: #f87171; box-shadow: 0 0 0 2px rgba(248, 113, 113, 0.15); }
  .engine-label {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.35px;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.6);
  }
  .collapse, .close { color: rgba(255, 255, 255, 0.48); width: 22px; height: 22px; }
  .collapse:hover, .close:hover { color: #fff; }
  .mini-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    height: 36px;
    padding: 0 12px;
    border-radius: 999px;
    background: rgba(19, 22, 30, 0.92);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
    backdrop-filter: blur(14px);
    color: #f3f5fa;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    user-select: none;
    -webkit-user-select: none;
  }
  .mini-badge.is-playing { border-color: rgba(255, 209, 102, 0.55); }
  .badge-mark { font-size: 11px; font-weight: 800; letter-spacing: 0.5px; color: #ffd166; }
  @media (prefers-reduced-motion: reduce) {
    .icon, .gran-btn, .progress-track, .progress-fill { transition: none; }
  }
`;

function createElement<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  text?: string
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function createButton(
  className: string,
  ariaLabel: string,
  title?: string,
  data?: Record<string, string>
): HTMLButtonElement {
  const button = createElement('button', className);
  button.type = 'button';
  button.setAttribute('aria-label', ariaLabel);
  if (title) button.title = title;
  if (data) {
    for (const [key, value] of Object.entries(data)) button.dataset[key] = value;
  }
  return button;
}

function createSvgIcon(size: number, paths: Array<{ tag: 'path' | 'circle' | 'rect'; attrs: Record<string, string> }>): SVGSVGElement {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('aria-hidden', 'true');

  for (const item of paths) {
    const node = document.createElementNS(SVG_NS, item.tag);
    for (const [key, value] of Object.entries(item.attrs)) {
      node.setAttribute(key, value);
    }
    svg.appendChild(node);
  }
  return svg;
}

function createPlaySvg(): SVGSVGElement {
  return createSvgIcon(12, [
    { tag: 'path', attrs: { d: 'M4.2 2.8L12.6 8L4.2 13.2V2.8Z', fill: 'currentColor' } }
  ]);
}

function createPauseSvg(): SVGSVGElement {
  return createSvgIcon(12, [
    { tag: 'rect', attrs: { x: '3.5', y: '2.8', width: '3', height: '10.4', rx: '1', fill: 'currentColor' } },
    { tag: 'rect', attrs: { x: '9.5', y: '2.8', width: '3', height: '10.4', rx: '1', fill: 'currentColor' } }
  ]);
}

function createSpotlightSvg(): SVGSVGElement {
  return createSvgIcon(13, [
    { tag: 'circle', attrs: { cx: '8', cy: '8', r: '5.5', stroke: 'currentColor', 'stroke-width': '1.5' } },
    { tag: 'circle', attrs: { cx: '8', cy: '8', r: '2.2', fill: 'currentColor' } }
  ]);
}

function createChevronSvg(): SVGSVGElement {
  return createSvgIcon(12, [
    {
      tag: 'path',
      attrs: {
        d: 'M4 6.2L8 10.2L12 6.2',
        stroke: 'currentColor',
        'stroke-width': '1.7',
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round'
      }
    }
  ]);
}

function createCloseSvg(): SVGSVGElement {
  return createSvgIcon(11, [
    {
      tag: 'path',
      attrs: {
        d: 'M4 4L12 12M12 4L4 12',
        stroke: 'currentColor',
        'stroke-width': '1.7',
        'stroke-linecap': 'round'
      }
    }
  ]);
}

function attachShadowStyles(root: ShadowRoot, css: string): void {
  try {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(css);
    root.adoptedStyleSheets = [sheet];
  } catch {
    const style = document.createElement('style');
    style.textContent = css;
    root.appendChild(style);
  }
}

function isGranularity(value: string | undefined): value is Granularity {
  return value === 'short' || value === 'standard' || value === 'long';
}

function readSavedLayout(): SavedWidgetLayout {
  try {
    const raw = window.sessionStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as SavedWidgetLayout;
    if (!parsed || typeof parsed !== 'object') return {};
    return parsed;
  } catch {
    return {};
  }
}

function writeSavedLayout(patch: Partial<SavedWidgetLayout>): void {
  try {
    const next = { ...readSavedLayout(), ...patch };
    window.sessionStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota or sandboxed iframe restrictions.
  }
}

/**
 * Draggable, collapsible control pill rendered in a shadow root so page styles
 * cannot leak in and our styles cannot leak out. Markup is built with DOM APIs
 * (no innerHTML) to stay compatible with Trusted Types policies.
 */
export class FloatWidget {
  readonly host: HTMLElement;

  private readonly root: ShadowRoot;
  private readonly callbacks: FloatWidgetCallbacks;
  private state: FloatWidgetState;
  private pill: HTMLElement | null = null;
  private miniBadge: HTMLElement | null = null;
  private playButton: HTMLElement | null = null;
  private playSvg: SVGSVGElement | null = null;
  private pauseSvg: SVGSVGElement | null = null;
  private spotlightButton: HTMLElement | null = null;
  private wpmValue: HTMLElement | null = null;
  private engineElement: HTMLElement | null = null;
  private engineLabelElement: HTMLElement | null = null;
  private progressTrack: HTMLElement | null = null;
  private progressFill: HTMLElement | null = null;
  private readonly handleWindowResize = (): void => {
    this.clampPositionToViewport();
  };

  constructor(initialState: FloatWidgetState, callbacks: FloatWidgetCallbacks) {
    const saved = readSavedLayout();
    this.state = {
      ...initialState,
      collapsed: typeof saved.collapsed === 'boolean' ? saved.collapsed : initialState.collapsed
    };
    this.callbacks = callbacks;

    this.host = document.createElement('chunk-reader-widget');
    this.host.style.cssText = HOST_STYLES;
    this.host.setAttribute('aria-label', 'Chunk Reader controls');

    if (typeof saved.left === 'number' && typeof saved.top === 'number') {
      this.host.style.left = `${saved.left}px`;
      this.host.style.top = `${saved.top}px`;
      this.host.style.right = 'auto';
      this.host.style.bottom = 'auto';
    }

    this.root = this.host.attachShadow({ mode: 'open' });
    this.buildMarkup();
    attachShadowStyles(this.root, SHADOW_STYLES);

    this.cacheElements();
    this.bindEvents();
    this.render();
    window.addEventListener('resize', this.handleWindowResize, { passive: true });
  }

  mount(): void {
    const parent = document.body ?? document.documentElement;
    if (parent) parent.appendChild(this.host);
  }

  show(): void {
    this.host.style.display = 'block';
    this.clampPositionToViewport();
  }

  hide(): void {
    this.host.style.display = 'none';
  }

  destroy(): void {
    window.removeEventListener('resize', this.handleWindowResize);
    this.host.remove();
  }

  setPlaying(playing: boolean): void {
    this.setState({ playing });
  }

  setWpm(wpm: number): void {
    this.setState({ wpm: clampWpm(wpm) });
  }

  setGranularity(granularity: Granularity): void {
    this.setState({ granularity });
  }

  setSpotlight(spotlight: boolean): void {
    this.setState({ spotlight });
  }

  setProgress(progress: number | null): void {
    const normalized =
      progress === null || !Number.isFinite(progress)
        ? null
        : Math.min(1, Math.max(0, progress));
    this.setState({ progress: normalized });
  }

  setCollapsed(collapsed: boolean): void {
    writeSavedLayout({ collapsed });
    this.setState({ collapsed });
  }

  setEngineStatus(label: string, tone: WidgetTone, detail?: string): void {
    this.setState({ engineLabel: label, engineTone: tone });
    if (this.engineElement) {
      this.engineElement.setAttribute('title', detail ?? label);
    }
  }

  private setState(patch: Partial<FloatWidgetState>): void {
    this.state = { ...this.state, ...patch };
    this.render();
  }

  private buildMarkup(): void {
    const shell = createElement('div', 'shell');
    const pill = createElement('div', 'pill');

    const grip = createElement('span', 'grip');
    grip.setAttribute('role', 'separator');
    grip.setAttribute('aria-hidden', 'true');
    grip.title = 'Drag to move';

    const play = createButton(
      'icon play',
      'Start auto pacer',
      'Play / pause auto pacer (Space)'
    );
    this.playSvg = createPlaySvg();
    this.pauseSvg = createPauseSvg();
    this.pauseSvg.style.display = 'none';
    play.append(this.playSvg, this.pauseSvg);

    const speed = createElement('div', 'speed');
    speed.title = 'Reading speed (WPM) — [ / ] to adjust';

    const slower = createButton('mini', 'Decrease reading speed', 'Slower ([)', { wpm: '-25' });
    slower.textContent = '−';
    const wpmValue = createElement('span', 'wpm-value', '250');
    const faster = createButton('mini', 'Increase reading speed', 'Faster (])', { wpm: '25' });
    faster.textContent = '+';
    speed.append(slower, wpmValue, faster);

    const granularityGroup = createElement('div', 'gran');
    granularityGroup.setAttribute('role', 'group');
    granularityGroup.setAttribute('aria-label', 'Chunk granularity');

    const shortButton = createButton('gran-btn', 'Short chunks', 'Short (2–4 words)', {
      granularity: 'short'
    });
    shortButton.textContent = 'S';
    const standardButton = createButton('gran-btn', 'Standard chunks', 'Standard (4–7 words)', {
      granularity: 'standard'
    });
    standardButton.textContent = 'M';
    const longButton = createButton('gran-btn', 'Long chunks', 'Long (7–12 words / clauses)', {
      granularity: 'long'
    });
    longButton.textContent = 'L';
    granularityGroup.append(shortButton, standardButton, longButton);

    const spotlightButton = createButton(
      'icon spotlight-btn',
      'Toggle spotlight focus',
      'Spotlight focus (S)'
    );
    spotlightButton.appendChild(createSpotlightSvg());

    const engine = createElement('span', 'engine');
    engine.title = 'Chunking engine';
    const dot = createElement('span', 'dot');
    const engineLabel = createElement('span', 'engine-label', 'Local');
    engine.append(dot, engineLabel);

    const collapse = createButton('icon collapse', 'Minimize Chunk Reader', 'Minimize');
    collapse.appendChild(createChevronSvg());

    const close = createButton('icon close', 'Turn off Chunk Reader', 'Turn off (Alt+C)');
    close.appendChild(createCloseSvg());

    const progressTrack = createElement('div', 'progress-track');
    progressTrack.setAttribute('aria-hidden', 'true');
    const progressFill = createElement('div', 'progress-fill');
    progressTrack.appendChild(progressFill);

    pill.append(
      grip,
      play,
      speed,
      granularityGroup,
      spotlightButton,
      engine,
      collapse,
      close,
      progressTrack
    );

    const miniBadge = createButton('mini-badge', 'Expand Chunk Reader', 'Expand Chunk Reader');
    miniBadge.hidden = true;
    miniBadge.append(createElement('span', 'badge-mark', 'CR'), createElement('span', 'dot'));

    shell.append(pill, miniBadge);
    this.root.appendChild(shell);
  }

  private cacheElements(): void {
    this.pill = this.root.querySelector<HTMLElement>('.pill');
    this.miniBadge = this.root.querySelector<HTMLElement>('.mini-badge');
    this.playButton = this.root.querySelector<HTMLElement>('.play');
    this.spotlightButton = this.root.querySelector<HTMLElement>('.spotlight-btn');
    this.wpmValue = this.root.querySelector<HTMLElement>('.wpm-value');
    this.engineElement = this.root.querySelector<HTMLElement>('.engine');
    this.engineLabelElement = this.root.querySelector<HTMLElement>('.engine-label');
    this.progressTrack = this.root.querySelector<HTMLElement>('.progress-track');
    this.progressFill = this.root.querySelector<HTMLElement>('.progress-fill');
  }

  private bindEvents(): void {
    const blurOnPointer = (event: MouseEvent, element: HTMLElement): void => {
      if (event.detail > 0) element.blur();
    };

    this.playButton?.addEventListener('click', (event) => {
      this.callbacks.onTogglePacer();
      if (this.playButton) blurOnPointer(event, this.playButton);
    });

    this.spotlightButton?.addEventListener('click', (event) => {
      this.callbacks.onToggleSpotlight?.();
      if (this.spotlightButton) blurOnPointer(event, this.spotlightButton);
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-wpm]').forEach((button) => {
      button.addEventListener('click', (event) => {
        const delta = Number.parseInt(button.dataset.wpm ?? '', 10);
        if (!Number.isFinite(delta)) return;
        this.callbacks.onWpmChange(clampWpm(this.state.wpm + delta));
        blurOnPointer(event, button);
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-granularity]').forEach((button) => {
      button.addEventListener('click', (event) => {
        const value = button.dataset.granularity;
        if (isGranularity(value)) this.callbacks.onGranularityChange(value);
        blurOnPointer(event, button);
      });
    });

    const collapse = this.root.querySelector<HTMLElement>('.collapse');
    collapse?.addEventListener('click', (event) => {
      this.setCollapsed(true);
      this.clampPositionToViewport();
      blurOnPointer(event, collapse);
    });

    const close = this.root.querySelector<HTMLElement>('.close');
    close?.addEventListener('click', (event) => {
      blurOnPointer(event, close);
      this.callbacks.onDisable?.();
    });

    this.miniBadge?.addEventListener('click', (event) => {
      this.setCollapsed(false);
      this.clampPositionToViewport();
      if (this.miniBadge) blurOnPointer(event, this.miniBadge);
    });

    const grip = this.root.querySelector<HTMLElement>('.grip');
    if (grip) this.enableDrag(grip);
  }

  private clampPositionToViewport(): void {
    if (!this.host.style.left || this.host.style.left === 'auto') return;
    if (this.host.style.display === 'none') return;

    const rect = this.host.getBoundingClientRect();
    const maxLeft = Math.max(8, window.innerWidth - rect.width - 8);
    const maxTop = Math.max(8, window.innerHeight - rect.height - 8);
    const left = Math.min(maxLeft, Math.max(8, rect.left));
    const top = Math.min(maxTop, Math.max(8, rect.top));

    this.host.style.left = `${left}px`;
    this.host.style.top = `${top}px`;
  }

  private render(): void {
    const { playing, wpm, granularity, spotlight, collapsed, progress, engineLabel, engineTone } =
      this.state;

    if (this.playSvg && this.pauseSvg) {
      this.playSvg.style.display = playing ? 'none' : 'block';
      this.pauseSvg.style.display = playing ? 'block' : 'none';
    }
    if (this.playButton) {
      this.playButton.setAttribute(
        'aria-label',
        playing ? 'Pause auto pacer' : 'Start auto pacer'
      );
      this.playButton.setAttribute(
        'title',
        playing ? 'Pause auto pacer (Space)' : 'Play auto pacer (Space)'
      );
    }

    if (this.spotlightButton) {
      this.spotlightButton.classList.toggle('active', spotlight);
      this.spotlightButton.setAttribute('aria-pressed', String(spotlight));
    }

    if (this.wpmValue) this.wpmValue.textContent = String(wpm);

    if (this.pill) {
      this.pill.hidden = collapsed;
      this.pill.classList.toggle('is-playing', playing);
    }
    if (this.miniBadge) {
      this.miniBadge.hidden = !collapsed;
      this.miniBadge.classList.toggle('is-playing', playing);
    }

    if (this.progressTrack && this.progressFill) {
      const showProgress = progress !== null;
      this.progressTrack.classList.toggle('visible', showProgress);
      if (showProgress) {
        this.progressFill.style.width = `${Math.round(progress * 100)}%`;
      }
    }

    if (this.engineLabelElement) this.engineLabelElement.textContent = engineLabel;
    this.root.querySelectorAll<HTMLElement>('.dot').forEach((dot) => {
      dot.classList.remove('tone-ok', 'tone-warn', 'tone-error');
      dot.classList.add(`tone-${engineTone}`);
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-granularity]').forEach((button) => {
      const active = button.dataset.granularity === granularity;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
  }

  private enableDrag(handle: HTMLElement): void {
    handle.addEventListener('pointerdown', (event: PointerEvent) => {
      if (event.button !== 0) return;
      event.preventDefault();

      const pointerId = event.pointerId;
      try {
        handle.setPointerCapture(pointerId);
      } catch {
        // Pointer capture is best-effort; dragging still works without it.
      }

      const rect = this.host.getBoundingClientRect();
      const offsetX = event.clientX - rect.left;
      const offsetY = event.clientY - rect.top;
      let lastLeft = rect.left;
      let lastTop = rect.top;

      const onMove = (moveEvent: PointerEvent): void => {
        const maxLeft = Math.max(8, window.innerWidth - rect.width - 8);
        const maxTop = Math.max(8, window.innerHeight - rect.height - 8);
        lastLeft = Math.min(maxLeft, Math.max(8, moveEvent.clientX - offsetX));
        lastTop = Math.min(maxTop, Math.max(8, moveEvent.clientY - offsetY));

        this.host.style.left = `${lastLeft}px`;
        this.host.style.top = `${lastTop}px`;
        this.host.style.right = 'auto';
        this.host.style.bottom = 'auto';
      };

      const onUp = (): void => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        writeSavedLayout({ left: Math.round(lastLeft), top: Math.round(lastTop) });
        try {
          handle.releasePointerCapture(pointerId);
        } catch {
          // The capture may already have been released automatically.
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp, { once: true });
      window.addEventListener('pointercancel', onUp, { once: true });
    });
  }
}
