# Chunk Reader

A Manifest V3 browser extension for Chrome and Edge that highlights reading text in meaningful idea units (chunks) across 9 languages (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`).

Chunk Reader renders highlights through the CSS Custom Highlight API, so web pages keep their original DOM, event listeners, and layout. Follow phrases with your mouse, step through chunks with the keyboard, or turn on the natural-rhythm auto-pacer at your target WPM.

![Chunk Reader highlighting syntactic phrases on an English article](docs/screenshots/hero-reading.png)

## Capabilities

- **Zero DOM mutation.** Renders highlights via `CSS.highlights` without wrapping or splitting text nodes, keeping React, Vue, Next.js pages, and inline code blocks intact.
- **9-language reading support.** Detects readable blocks across Latin scripts (`en`, `es`, `fr`, `de`, `it`, `pt`, minimum 20 letters) and CJK or Hangul scripts (`zh`, `ja`, `ko`, minimum 12 characters).
- **Local ONNX neural chunker by default.** Connects to the local 9-language ONNX server (`http://127.0.0.1:8765`) for 3-level idea-unit boundaries, and falls back to the offline rule engine if the server is stopped.
- **Parafoveal preview and natural-rhythm pacer.** Highlights the active unit, optionally previews the next unit, and adds subtle pauses at commas, sentence endings, and paragraph breaks.
- **Light and dark page adaptation.** Detects dark page backgrounds and adjusts highlight opacity and contrast automatically, supporting both **Highlight** and **Underline** styles plus **Spotlight** dimming.
- **Viewport-aware navigation.** Starts reading from the paragraph in your current viewport, pauses per site with one click, skips citation superscripts and ARIA chrome, and ignores accidental mouse jitter during keyboard reading.

## Screenshots

### Dark mode and Spotlight focus

Adaptive dark-surface highlight with next-chunk preview and Spotlight paragraph dimming:

![Dark mode with Spotlight focus and adaptive highlight](docs/screenshots/dark-mode-spotlight.png)

### Floating control pill

Draggable pill with play and pause, +/-25 WPM, S/M/L granularity, Spotlight toggle, engine status dot, and hairline reading progress bar:

<p align="center">
  <img src="docs/screenshots/floating-pill.png" alt="Floating control pill with WPM, granularity, spotlight toggle, and reading progress bar" width="420" />
</p>

### Extension popup

Per-site pause bar, chunking engine selector, granularity, natural-rhythm pacing, Highlight and Underline styles, and five color swatches:

<p align="center">
  <img src="docs/screenshots/popup-settings.png" alt="Chunk Reader popup settings" width="680" />
</p>

## Quick start

Prerequisites: Node.js 18+, npm 9+, and Chrome or Edge 105+.

```bash
npm install
npm run build
```

1. Open `chrome://extensions` or `edge://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and select `dist/`.
3. To use the 9-language neural model, start the local ONNX server from the repository root (`python scripts/run_server.py`), open the popup, confirm **Local Chunk Model (ONNX)** at `http://127.0.0.1:8765`, and click **Test Server**.
4. Open any supported article and press `Alt+C` to toggle reading mode. Move your mouse over a paragraph or press `Space` to start pacing from the current viewport.

To test on a local HTML page, open [tests/fixtures/reading-sample.html](tests/fixtures/reading-sample.html) after turning on **Allow access to file URLs** on the extension details page.

## Controls

| Control | Action |
| :--- | :--- |
| `Alt+C` | Toggle chunk reading on or off, or resume a paused site |
| Mouse move or click | Highlight the phrase under the cursor; click plain text to anchor or redirect pacing |
| `ArrowRight` / `ArrowLeft` | Step to the next or previous chunk starting from the current viewport |
| `Shift+ArrowRight` / `Shift+ArrowLeft` | Jump to the next or previous paragraph |
| `Space` | Start or pause the auto-pacer |
| `[` / `]` (or `ArrowDown` / `ArrowUp` while pacing) | Decrease or increase speed by 25 WPM |
| `S` (while reading) | Toggle Spotlight focus mode |
| `Escape` | Pause the pacer and clear the highlight |

The draggable floating pill persists its position per tab and provides play and pause, +/-25 WPM, **S** / **M** / **L** granularity, a Spotlight toggle, an engine status dot, a hairline reading progress bar, minimize, and close controls.

In the popup, you can pause Chunk Reader on the current hostname (**Pause site**), switch between **Highlight** and **Underline** styles, toggle **Next-chunk preview**, **Natural rhythm pacing**, **Hover highlight**, and **Keyboard navigation**, and pick from five color swatches.

### Granularity

| Mode | Rule engine target | Local ONNX (`Auto` level mode) | Best for |
| :--- | :--- | :--- | :--- |
| Short (`S`) | 2 to 4 words | `fine` (`level_1` + `level_2`) | Dense sentences and careful syntax reading |
| Standard (`M`) | 4 to 7 words | `fine` (`level_1` + `level_2`) | Everyday articles and documentation |
| Long (`L`) | 7 to 12 words or clauses | `coarse` (`level_2` only) | Clause-level fluency and fast scanning |

## Chunking engines

### Local Chunk Model (ONNX) (default)

Connects to the companion local ONNX Runtime HTTP server (`src/chunker/server.py` at the repository root) over loopback (`127.0.0.1`, `localhost`, or `::1`). Non-loopback URLs are rejected for safety.

- **Endpoint URL.** Defaults to `http://127.0.0.1:8765`.
- **Level mode.** Choose **Auto (S/M=Fine, L=Coarse)**, **Fine (1+2)**, or **Coarse (2 only)**.
- **Language.** Choose **Auto Detect** or pin one of the 9 supported languages (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`).
- **Test Server.** Sends `GET /health` through the background service worker and displays the loaded model name and round-trip latency.
- **Caching and fallback.** Proxies `POST /chunk` through the service worker, caches up to 200 block results in an LRU cache, deduplicates in-flight requests, caps input blocks at 12,000 characters, and falls back to **Local rules** if the local server is stopped or times out.

### Local rules (offline fallback)

Runs offline inside the browser using `compromise/two` part-of-speech tags, contextual disambiguation, and 1D dynamic-programming boundary scoring for English prose. It handles determiners, hyphenated compounds, verb phrases, infinitives, prepositional phrases, subordinators, relative clauses, and clause punctuation.

### Custom AI (OpenAI-compatible)

Select **Custom AI** in the popup and configure:

- **API Base URL.** For example `https://api.openai.com/v1`, `https://api.deepseek.com`, or `http://localhost:11434`.
- **API Key.** Optional for local servers; sent as `Authorization: Bearer <key>`.
- **Model.** For example `gpt-4o-mini`, `deepseek-chat`, or `llama3`.
- **Request timeout (ms).** Configurable from `1000` to `30000` ms.

The background service worker executes all API requests so credentials stay isolated from content scripts and page CORS rules do not block requests. Returned chunks are aligned back to source offsets on word boundaries. Responses below 80% word alignment fall back to the local rule engine automatically. Blocks longer than 6,000 characters route to the local rule engine.

### spaCy syntax slot

Shown as **Soon** in the popup. `SpacyChunker` reserves the adapter interface for a future WASM or local dependency-parse backend.

## Permissions and privacy

- `storage`: stores settings, per-site pause list, and optional API key in `chrome.storage.local`.
- `host_permissions: ["<all_urls>"]`: injects the content script, reads the active tab hostname for per-site pausing, and lets the service worker call the local ONNX server or a configured API host without page CORS restrictions.

The optional API key is stored unencrypted in `chrome.storage.local`, is never logged, and is sent only to the API endpoint you configure. Chunk Reader includes no analytics, telemetry, or remote code.

## Development

```bash
npm install        # install dependencies
npm run dev        # rebuild dist/ on source changes
npm run type-check # strict TypeScript check
npm test           # Vitest unit tests (73 tests across 4 files)
npm run build      # type-check and production build into dist/
npm run icons      # regenerate public/icons/*.png
```

### Build layout

Manifest V3 content scripts are classic scripts and cannot contain static ES module imports. Vite builds the popup page while `esbuild` bundles `src/content/content.ts` and `src/background/service-worker.ts` as IIFEs. `vite.config.ts` copies `manifest.json`, `content.css`, and `public/icons/` into `dist/`.

```text
dist/
├── manifest.json
├── content.js              # classic content script bundle
├── content.css             # baseline highlight styles
├── service-worker.js       # background bundle
├── icons/                  # 16, 32, 48, 128 px icons
├── src/popup/popup.html    # settings page
└── assets/                 # hashed popup JS and CSS
```

Reload the extension on `chrome://extensions` after each build, then reload the target tab.

### Project structure

```text
├── manifest.json                     # MV3 manifest, commands, icons, permissions
├── vite.config.ts                    # popup build and esbuild script bundling
├── scripts/generate-icons.mjs        # dependency-free PNG icon generator
├── public/icons/                     # generated extension icons
├── docs/
│   ├── PROJECT_CONTRACT.md           # product goals and acceptance criteria
│   ├── ARCHITECTURE.md               # design decisions and trade-offs
│   └── screenshots/                  # README visual assets
├── src/
│   ├── background/service-worker.ts  # commands, badge, ONNX and AI request proxy
│   ├── chunker/
│   │   ├── types.ts                  # settings, chunk, granularity, ONNX and style types
│   │   ├── base.ts                   # IChunkerEngine interface
│   │   ├── registry.ts               # engine registry and fallback policy
│   │   ├── engines/
│   │   │   ├── local-onnx-chunker.ts # local 9-language ONNX HTTP adapter
│   │   │   ├── local-rule-chunker.ts # offline compromise/two + 1D DP engine
│   │   │   ├── openai-compatible-chunker.ts
│   │   │   ├── openai-transport.ts   # fetch, timeout, and response parsing
│   │   │   └── spacy-chunker.ts      # reserved adapter stub
│   │   └── utils/
│   │       ├── lru-cache.ts          # LRU cache and deterministic hash
│   │       └── text.ts               # word counting and 9-language block detection
│   ├── content/
│   │   ├── content.ts                # settings, mouse, click, keyboard, and pacer controller
│   │   ├── content.css               # baseline highlight pseudo styles
│   │   ├── dom-locator.ts            # block scan, viewport finder, and text-node map
│   │   ├── renderer.ts               # CSS Custom Highlight and dark-surface adaptation
│   │   ├── pacer.ts                  # WPM timer and natural-rhythm delay model
│   │   └── float-widget.ts           # draggable shadow-DOM pill with SVG icons
│   ├── popup/
│   │   ├── popup.html, popup.ts, popup.css
│   └── utils/
│       ├── storage.ts                # validated settings storage and per-site pause
│       └── throttle.ts               # rAF throttle, debounce, and log throttle
└── tests/
    ├── chunker.test.ts               # engine, pacer, renderer, locator, and storage tests
    ├── content.test.ts               # controller and navigation tests
    ├── popup.test.ts                 # popup settings and ONNX controls tests
    ├── service-worker.test.ts        # background proxy and badge tests
    └── fixtures/reading-sample.html  # manual verification article
```

## Known limitations

- Requires Chrome or Edge 105+ for the CSS Custom Highlight API. Other browsers are untested.
- Scans only the top document frame. Text inside iframes and open page shadow roots is not scanned.
- Block detection skips navigation, buttons, forms, `pre` and `code`, citation superscripts, math containers, and short UI labels (fewer than 20 Latin letters or 12 CJK/Hangul characters).
- The offline **Local rules** engine targets English syntax. For the other 8 languages (`es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`), run the local ONNX server or configure **Custom AI**.
- Settings live in a single `chrome.storage.local` object, so concurrent writes across views resolve as last write wins.

## Troubleshooting

- **Nothing highlights.** Reload the tab after installing or reloading the extension, check whether the site is paused in the popup, press `Alt+C`, and verify Chrome or Edge 105+. Content scripts cannot run on `chrome://` pages or the Chrome Web Store.
- **Status dot shows `Fallback`.** Start `python scripts/run_server.py` (for Local ONNX) or verify your **Custom AI** endpoint using the popup test button. Hover the pill status dot to see the last error.
- **No highlight on a local `file://` page.** Turn on **Allow access to file URLs** on the extension details page.
- **Shortcut does nothing.** Check `chrome://extensions/shortcuts` for conflicts on `Alt+C`.

## Further reading

- [docs/PROJECT_CONTRACT.md](docs/PROJECT_CONTRACT.md): product goals and acceptance criteria.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design decisions and trade-offs.
- [CHANGELOG.md](CHANGELOG.md): version history.

## License

MIT. See [LICENSE](LICENSE).
