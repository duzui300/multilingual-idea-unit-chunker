# Browser Extension Integration

This model server pairs directly with **[Chunk Reader](https://github.com/duzui300/chunk-reader)** (v0.3.0+), a Manifest V3 browser extension for Chrome and Edge that highlights one semantic reading unit at a time using the CSS Custom Highlight API without mutating page DOM.

## Quick setup

1. Start the local ONNX server from the root of `multilingual-idea-unit-chunker`:

   ```powershell
   .\scripts\start_server.ps1
   ```

   Or cross-platform:

   ```bash
   python scripts/run_server.py --model-dir outputs/minilm_v3_pruned45k --model-file model_int8.onnx
   ```

2. Build and load **[Chunk Reader](https://github.com/duzui300/chunk-reader)** (`npm install && npm run build`, then load `dist/` as an unpacked extension in `chrome://extensions` or `edge://extensions`).
3. Open the Chunk Reader popup, select **Local Chunk Model (ONNX)**, keep **Level mode** on **Auto (S/M/L Neural DP)** and **Language** on **Auto Detect**, and click **Test Server**.

## Loopback HTTP API contract

The local server binds to `127.0.0.1:8765` by default and exposes two JSON endpoints:

- `GET /health`: returns `{"status": "ok", "model": "...", "model_file": "model_int8.onnx", "languages": ["de", "en", "es", "fr", "it", "ja", "ko", "pt", "zh"]}`.
- `POST /chunk`: accepts `{"text": "...", "lang": "auto", "level_mode": "auto", "granularity": "short" | "standard" | "long"}` and returns exact UTF-16 `startOffset` / `endOffset` chunk spans, `wordCount`, and `endLevel` (`0`, `1`, or `2`) for natural-rhythm pacing.
