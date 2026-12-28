# Project Contract: Chunk Reader

## 1. Purpose
Help English learners break away from reading word-by-word and develop the habit of chunk-by-chunk (syntactic phrase / meaning unit) reading with visual guidance, mouse-following highlights, and adjustable auto-pacing.

## 2. Target Users
- Intermediate and advanced English learners.
- Students preparing for IELTS/TOEFL/GRE reading sections.
- Knowledge workers and developers reading technical documentation or long-form English articles in the browser.

## 3. Core Capabilities
1. **Extensible Chunking Engine (`IChunkerEngine`)**:
   - `LocalRuleChunker`: Fast, offline, zero-latency POS syntactic chunking powered by `compromise` and grammar phrase rules.
   - `OpenAICompatibleChunker`: Configurable custom AI endpoint (OpenAI, DeepSeek, Ollama, LM Studio, etc.) with sentence-level LRU caching.
   - `SpacyChunker`: Pre-architected interface slot for future spaCy WASM / local backend integration.
   - Auto-fallback to local rule chunker if the external AI API fails or is unreachable.
2. **Granularity Control**:
   - Short (2~4 words), Standard (4~7 words), Long (7+ words / clause).
3. **Non-destructive Highlighting (Zero-DOM Mutation)**:
   - Uses CSS Custom Highlight API (`CSS.highlights` with `::highlight(active-chunk)`).
   - Never splits text nodes or injects tags into host DOM, preventing breakages in React/Vue web apps.
   - Optional "Spotlight" mode that dims non-focused text in the paragraph.
4. **Navigation & Pacing**:
   - Mouse hover: instant highlight of chunk under cursor.
   - Keyboard stepping: Arrow keys / Space to navigate chunks.
   - Auto-Pacer: Configurable WPM timer that automatically steps chunk-by-chunk down the article.
5. **UI & Controls**:
   - Keyboard shortcut `Alt+C` for quick toggle.
   - Floating collapsible pill badge for on-page pacer and granularity controls.
   - Clean Popup panel for settings, theme colors, and API configurations.

## 4. Interfaces
- **Extension Popup**: HTML/CSS/TS settings interface.
- **Page Overlay**: Floating badge widget and CSS highlight styles.
- **Keyboard Shortcuts**: `Alt+C` (toggle), `Space` (pacer play/pause), `ArrowLeft/Right` (chunk step).

## 5. Constraints
- Manifest V3 compliant.
- No remote code injection (all local scripts bundled).
- High performance (60fps hover tracking, debounced/throttled via requestAnimationFrame).
- Resilient offline fallback.

## 6. Acceptance Criteria
- Extension builds cleanly without TypeScript or Vite bundle errors.
- Unit tests verify `LocalRuleChunker` outputs sensible chunks across granularities.
- Settings are saved to `chrome.storage.local`.
- Non-destructive highlight works on standard HTML paragraphs without altering DOM structure.
