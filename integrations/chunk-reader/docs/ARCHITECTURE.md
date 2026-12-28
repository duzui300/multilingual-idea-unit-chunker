# Architecture Notes

This document records the non-obvious implementation decisions behind Chunk Reader. Product requirements live in [PROJECT_CONTRACT.md](PROJECT_CONTRACT.md).

## System overview

```text
Popup (settings) ──chrome.storage.local──▶ Content controller
                                              │
                    ┌─────────────────────────┼───────────────────────┐
                    ▼                         ▼                       ▼
              DomLocator              ChunkerRegistry           Pacer + FloatWidget
          (blocks + TextMap)                │                          │
                    │             ┌─────────┼─────────┐                │
                    ▼             ▼         ▼         ▼                ▼
            CSS Highlight   LocalRule  OpenAI     spaCy         CSS range rendering
              Renderer       engine    engine     (stub)
                                   │         │
                                   │         └──runtime message──▶ Service worker
                                   │                                └── fetch endpoint
                                   └── local fallback
```

## Decisions

### 1. Engine abstraction and fallback

`IChunkerEngine` is intentionally tiny (`id`, `name`, `description`, `chunk`). `ChunkerRegistry` owns engine selection and the only cross-engine policy: if the selected engine rejects, the local rule engine answers and the result reports `fallbackFrom` plus the error. This keeps error policy out of the engines and makes new engines a registration, not a content-script change.

Trade-off: the registry is per document and cheap to recreate; recreating it on settings changes drops the AI engine's in-memory cache. This is acceptable because users rarely change engines mid-article, while stale configuration is worse.

### 2. Local chunking algorithm

`LocalRuleChunker` uses `compromise/two` for sentence segmentation and baseline POS/offset data, followed by a deterministic linguistic enrichment and 1D dynamic-programming segmentation pass:

1. Merge zero-length contraction suffix terms so verb/negation tags and trailing punctuation stay attached, preserve leading quotes/parentheses, and keep hyphenated compounds intact;
2. Disambiguate infinitive `to`, prepositions, relative/complementizer `that`, phrasal particles, multi-word connectors (`in order to`, `instead of`, `rather than`), and contextually mis-tagged finite verbs;
3. Score every inter-token boundary (penalizing splits inside tight phrases like determiner+noun, auxiliary+verb, `to`+infinitive, and short pronoun subjects; rewarding clause punctuation, parenthetical edges, subordinators, prepositions, and major subject-predicate boundaries);
4. Solve optimal chunk spans within `[minWords, maxWords]` via 1D dynamic programming.

Offsets come from compromise's term offsets (adjusted for opening quotes/brackets and trailing punctuation) and are validated by slicing the source text. Using `compromise/two` keeps `content.js` smaller while remaining fast and offline; the `SpacyChunker` slot remains reserved for full dependency parsing.

### 3. Zero-DOM-mutation rendering

The active chunk, optional parafoveal next-chunk preview, and Spotlight dim regions are `Range`s stored in three `Highlight`s registered on `CSS.highlights` with explicit `priority` ordering (`dim: 1`, `next: 2`, `active: 3`). Nothing is wrapped, split, or inserted into host text. Theme rules live in a constructed stylesheet assigned to `document.adoptedStyleSheets`, which avoids injecting a `<style>` element and is not blocked by most page CSPs.

`ChunkHighlightRenderer` supports both `background` and `underline` highlight styles and inspects the active block's effective background luminance (`isDarkCssColor`) to switch between pastel light-page fills and low-glare translucent dark-page fills automatically.

Trade-off: Chrome/Edge 105+ only. There is no `<mark>` fallback because a fallback would violate the zero-mutation requirement.

### 4. AI requests run in the service worker

Since Chrome 85, content scripts are subject to the page's CORS rules, and a content-script `fetch` can also be affected by page CSP. Arbitrary user endpoints (Ollama, LM Studio, DeepSeek, OpenAI) would therefore be unreliable from the page.

The content script sends a validated proxy `chunk-reader:completion` runtime message containing only prompt messages and parameters (never `baseUrl` or `apiKey`). The service worker resolves `openAIConfig` directly from `chrome.storage.local`, calls `fetchChatCompletion` (with `host_permissions` for cross-origin access), enforces a timeout with `AbortController`, and returns a discriminated result. The API key never leaves extension contexts. The popup can call the same transport directly because extension pages already bypass CORS with host permissions.

The engine's LRU-200 cache and in-flight map sit in front of the transport, while the content script avoids caching transient fallback responses so endpoint recovery restores AI chunking. Returned chunks are trimmed, matched back to the source on word boundaries with case-insensitive and quote/whitespace-flexible fallbacks, and rejected if less than 80% of the source words can be aligned. This converts model formatting drift into a local fallback rather than a broken highlight.

### 5. Block discovery and offset mapping

`DomLocator` walks text and element nodes once, groups accepted text nodes by the nearest paragraph-like ancestor, tracks contiguous `groupId` boundaries and virtual space separators around `<br>` and skipped inline nodes (`<code>`, `<kbd>`, `<samp>`, citation superscripts, math formulas), filters hidden/navigation/ARIA landmark/code/1px offscreen regions and predominantly non-Latin text, and builds a `BlockTextMap`. Chunk offsets are translated to one or more DOM `Range`s (`toRanges`) so excluded inline elements inside a paragraph are never highlighted; mouse positions are translated back through `caretPositionFromPoint` / `caretRangeFromPoint`. `findViewportBlockIndex` locates the first visible readable block so keyboard stepping and auto-pacing start where the reader is looking rather than jumping to the top of the page.

Trade-off: open shadow roots and iframes are not traversed. Supporting them requires injecting per-frame and recursive shadow-root walking, which is deferred.

### 6. Build: Vite for the popup, esbuild for classic scripts

MV3 content scripts are classic scripts and cannot contain static imports. A normal Vite multi-entry build would hoist shared modules into an imported chunk. The config therefore builds only the popup with Vite and bundles `content.ts` / `service-worker.ts` with esbuild in IIFE format after each Vite build. `buildStart` registers every source file as a Rollup watch file so `vite build --watch` also rebuilds the esbuild outputs.

Trade-off: two bundlers. The alternative (a dedicated extension plugin) adds a dependency, and content scripts cannot use the module graph anyway.

### 7. Pacing and navigation

`Pacer` is a dumb WPM timer: it only schedules the next tick and reports running state. Dwell timing is computed by a pure `computeChunkDelayMs` helper that supports both exact linear WPM timing and **natural rhythm pacing** (gentle word-length weighting plus breathing pauses at commas, sentence endings, and paragraph transitions). The content controller serializes all chunk and paragraph navigation through a promise chain, guards against accidental mouse jitter after keyboard stepping, supports click-to-anchor on plain readable text, honors per-site pause entries (`disabledHosts`), and prefetches the following block to hide AI latency.

## Known residual risks

- Heuristic chunking can produce awkward boundaries on unusual syntax; the AI engine is the semantic upgrade path.
- AI output is untrusted input: it is validated for shape and source alignment, but a malicious endpoint could still return arbitrary chunk strings that map to the source (the mapping never injects text into the page).
- Settings are a single storage object; simultaneous writers can lose an update.
- The API key is stored unencrypted in `chrome.storage.local`.
