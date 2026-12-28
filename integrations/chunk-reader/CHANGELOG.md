# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-15

### Added

- MIT license. See [LICENSE](LICENSE).

### Fixed

- Pacer no longer schedules an extra tick when speed or natural-pacing settings change while a navigation is in flight, and pressing Space again cancels a pending pacer start.
- Content navigation ignores in-flight hover, rechunk, and pacer responses after keyboard lock, pause, Escape, or reading-mode disable, and paragraph jumps honor the requested direction.
- The service worker rejects full completion requests from content scripts so the API key and endpoint stay extension-only; chunker config changes no longer reuse or cache in-flight results from old settings.
- Popup saves preserve newer queued edits, and a debounced WPM change is no longer reverted by a concurrent settings save.

## [0.2.0] - 2026-12-11

### Added

- Parafoveal **Next-chunk preview** (`::highlight(chunk-reader-next)`) to subtly guide eye movement to the upcoming phrase, with explicit `Highlight.priority` layering (`dim: 1`, `next: 2`, `active: 3`).
- Automatic **dark-surface highlight adaptation** (`isDarkCssColor`) so highlights switch to low-glare translucent tints on dark-mode sites.
- **Highlight style** selector in the popup (`Highlight` soft tint vs `Underline` minimal line).
- **Natural rhythm pacing** (`computeChunkDelayMs`) adding subtle breathing pauses at commas, sentence endings, and paragraph breaks plus gentle word-length weighting (toggleable in the popup).
- **Per-site pause** (`disabledHosts`) in the popup so users can mute Chunk Reader on specific hostnames without toggling it off globally; pressing `Alt+C` on a paused site resumes it immediately.
- **Viewport-aware start** (`DomLocator.findViewportBlockIndex`), **click-to-anchor** on plain readable text, **hover jitter guard** after keyboard navigation, paragraph jumping (`Shift+ArrowRight`/`Shift+ArrowLeft`), live WPM shortcuts (`[`/`]`, plus `ArrowUp`/`ArrowDown` while pacing), and Spotlight shortcut (`S` while reading).
- Floating pill upgrades: Trusted-Types-safe inline SVG icons, 1-click Spotlight toggle, hairline 2px reading progress bar, and per-tab layout persistence in `sessionStorage`.
- Keyboard navigation toggle in the popup (enabled by default). When disabled, the content script leaves `ArrowLeft`/`ArrowRight` and `Space` to the browser for native scrolling and caret navigation.
- Hover highlight toggle in the popup so users can opt out of mouse-follow highlighting when using keyboard/pacer-only reading.
- Configurable OpenAI request timeout (1,000–30,000 ms) in the popup settings panel.
- Close (`×`) button on the floating pill to disable reading mode directly from the page.

### Changed

- Added prefix-summed internal punctuation crossing penalties to `LocalRuleChunker`'s 1D DP pass so chunks break cleanly at clause-ending commas instead of bridging across clauses.
- Expanded `DomLocator` exclusions to skip Wikipedia-style citation superscripts (`sup.reference`, `sup[id^="cite"]`) and ARIA chrome landmarks (`navigation`, `banner`, `contentinfo`, `complementary`, `menu`, `toolbar`).
- Calibrated auto-scroll comfort zone to `18%–72%` of the viewport, scrolling smoothly to `34%` from the top for calmer long-form pacing.
- Overhauled `LocalRuleChunker` to use `compromise/two` (reducing `content.js` bundle size), merge contraction verb/punctuation metadata, preserve leading opening quotes/brackets and hyphenated compounds, disambiguate infinitive `to`/prepositions/relative `that`/multi-word connectors, and segment phrases via 1D dynamic programming boundary scoring.
- Updated `countWords` so decimals, comma-grouped numbers, dotted acronyms, hyphenated compounds, and URLs each count as one reading unit.
- Updated `DomLocator` and `ChunkHighlightRenderer` to emit separate DOM `Range`s around skipped inline elements (`<code>`, `<kbd>`, `<samp>`, `<br>`) and avoid highlighting hidden/1px screen-reader-only nodes.
- Isolated AI endpoint credentials to the service worker: content script proxy requests no longer transmit `apiKey` or `baseUrl` over runtime messaging, and `OpenAICompatibleChunker` now requires word-boundary matches and ≥80% source coverage.
- Fixed modifier-key conflicts (`Alt+ArrowLeft/Right`, `Shift+Space`), disabled-state eager DOM scanning, transient AI fallback caching, tall-block auto-scrolling, floating pill viewport clamping on resize, and concurrent `saveSettings` writes.

## [0.1.0] - 2026-11-04

### Added

- Manifest V3 extension with popup settings, background command handling, and a draggable on-page control pill.
- Extensible `IChunkerEngine` interface, engine registry, and automatic local fallback.
- Offline compromise.js local chunker with deterministic phrase boundaries and short/standard/long granularity.
- OpenAI-compatible chunker with configurable base URL/key/model, LRU caching, in-flight de-duplication, response validation, and AI requests proxied through the service worker.
- Reserved spaCy adapter stub.
- Zero-DOM-mutation highlighting through the CSS Custom Highlight API, five color themes, and spotlight focus mode.
- Mouse-follow highlighting, arrow-key stepping, and a WPM auto-pacer with smooth scrolling.
- Validated settings storage, connection testing, extension icons, unit tests, a manual test article, and project documentation.
