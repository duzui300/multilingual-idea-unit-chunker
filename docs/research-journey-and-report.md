# Multilingual reading idea-unit chunker research journey and engineering report

## Executive abstract

Foreign-language reading tools such as [Chunk Reader](https://github.com/duzui300/chunk-reader) highlight prose one natural idea unit at a time using the browser CSS Custom Highlight API. This report documents how we built, scaled, debugged, distilled, compressed, and hardened a 9-language (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`) token-classification chunker in [`multilingual-idea-unit-chunker`](https://github.com/duzui300/multilingual-idea-unit-chunker) (with pretrained ONNX and PyTorch weights published on [Hugging Face](https://huggingface.co/duzui9039/multilingual-idea-unit-chunker)) across four iterative phases, covering both monolingual prose and mixed-script or code-switched text.

Starting from a Phase 1 Wikipedia baseline (`1,347` training records, `112.63 MB` dynamic INT8 ONNX model, `0.8232` batched Macro-F1 and `3.54%` hard violations on `test_v1`), we evolved the system into two verified deployment artifacts with `0.00%` hard structural violations across every held-out benchmark:

1. **CPU and browser default (`MiniLM v4 KD Pruned 45k` INT8).** Expanding training to `16,265` records across `4,235` distinct canonical documents with `2,968 / 2,996` authentic mixed-script, same-script, bilingual, and modern-prose paragraphs, distilling a 278M `FacebookAI/xlm-roberta-base` v4 teacher into `microsoft/Multilingual-MiniLM-L12-H384`, pruning the 250,002-token vocabulary by `82.0%` down to `45,000` tokens, and quantizing to dynamic QINT8 produces a `37.62 MiB` (`39,449,300` bytes) ONNX model (`39.37 MiB` total browser bundle with `1.74 MiB` `tokenizer.json` and `inference_config.json`). It achieves `0.00%` hard violations across all 6 held-out splits (`test_v1`, `test_v2`, `test_v3`, `golden`, `test_v4`, and the blind 88-item `probe_v4`), gains `+9.03` Macro-F1 points on `test_v4` (`0.7333` to `0.8236`) and `+8.62` on blind `probe_v4` (`0.6828` to `0.7690`, and `0.7863` under thinned `dp:standard` with both transitional DP bonuses retired), cuts raw script-switch false positives (`SSFPR`) by nearly 40% (`16.11%` to `9.84%`), and preserves monolingual accuracy (`+0.0194` on `golden`, `+0.0052` on `test_v2`). It runs in `37.4 ms` Python CPU P50 at 256 tokens, and ships directly inside `chunk-reader v0.5.0` via `onnxruntime-web` WASM (`451.4 ms` warm load, `26.6 ms` warm paragraph inference).
2. **GPU and WebGPU monolingual accuracy tier (`mmBERT-small v3` FP16).** Converting `jhu-clsp/mmBERT-small` v3 to mixed-precision FP16 ONNX halves disk footprint from `537.05 MB` to `269.18 MB` while keeping normalization, softmax, and reduction ops in FP32. It leads monolingual deployment artifacts on 5-register `test_v3` (`0.8408` Macro-F1, `0.8867` unlabeled F1), multi-domain `test_v2` (`0.8599`), and human `golden` (`0.8257`), also at `0.00%` hard violations.

Every number in this report comes from tracked artifacts in `outputs/` (`dataset_summary.json`, `dataset_v2_summary.json`, `dataset_v3_summary.json`, `dataset_v4_summary.json`, `dual_teacher_audit_*.json`, `phase4_teacher_b_calibration_88.json`, `phase4_v3_baseline_probe.json`, `phase4_v4_probe.json`, `smoke_parity.json`, `live_onnx_verify.json`, and per-model `eval_report.json`, `prune_report.json`, `seam_report.json`, `rescue_report.json`, `fp16_report.json`, and `local_bench.json`) or reproducible verification checks run directly against the repository code and checkpoints.

## Task definition and architecture overview

### Why reading idea-unit chunking is distinct

Reading idea-unit chunking solves a different problem from RAG document chunking and TTS prosody break prediction:

- **Versus RAG semantic chunking.** RAG chunkers partition long documents into 100-to-500-token retrieval windows optimized for embedding recall, usually offline. Reading chunkers operate interactively on browser `<p>` paragraphs (`128` to `512` tokens, with sliding-window stitching for longer blocks) and segment sentences into short syntactic phrases (`3` to `8` words in European languages, or `4` to `12` characters in Chinese and Japanese) that match human eye-fixation spans.
- **Versus TTS phrase-break prediction.** Our token-classification pipeline adopts the encoder formulation from Lee et al. (Interspeech 2025, `arXiv:2507.18044`), which predicts multilingual phrase breaks with a compact encoder. However, we replace acoustic speech-pause ground truth with reading-comprehension boundaries and enforce strict structural anti-orphan rules so single articles, prepositions, conjunctions, and CJK bound particles never stand alone as highlighted fragments.

### Tokenizer-decoupled 3-level schema and UTF-16 alignment

All training, validation, and test datasets store labels as exact Python character offsets (`char_idx`) paired with a 3-class boundary level:

- `0` (`O`): no break after this token.
- `1` (`B_L1`): secondary idea-unit boundary (phrase-level reading pause).
- `2` (`B_L2`): major clause boundary or sentence-ending boundary.

Decoupling ground truth from any single tokenizer allows one canonical JSONL dataset to train both XLM-RoBERTa Unigram models (`Multilingual-MiniLM-L12-H384`, `xlm-roberta-base`) and ModernBERT Gemma-2 models (`mmBERT-small`) without re-annotation. At training time, `align_char_breaks_to_tokens` maps each character break to the final non-space subword token ending at `char_idx`. At serving time, `OnnxChunker` decodes token predictions back to character offsets, enforces structural guards, and converts spans via `to_utf16_spans` into exact UTF-16 code-unit offsets required by JavaScript DOM `Range` objects and the CSS Custom Highlight API. For example, in `outputs/live_onnx_verify.json`, a chunk ending with a surrogate-pair emoji (`U+1F600`) spans `[0, 14)` in Python code points and `[0, 15)` in UTF-16 code units, keeping browser highlights aligned around emojis and CJK Extension B characters (`U+20000`).

Paragraphs exceeding the 512-token encoder window pass through center-trust sliding-window stitching (`window=512`, `content_window=510`, `stride=256`, `margin=64`), which keeps predictions from the interior of each window and drops edge tokens near truncation boundaries.

### End-to-end pipeline

```mermaid
flowchart LR
    A["9-Language Wikimedia Corpora (v1, v2, v3)"] --> B["Teacher B Annotation and Strict Validator"]
    B --> C["Doc-Grouped Zero-Leakage Splits + Packing + Comma-Drop"]
    C --> D["278M XLM-R-base Teacher (val_v3 >= +0.010 Gate)"]
    C --> E["118M MiniLM Student (CE + Soft-Logit KL Distillation)"]
    D --> E
    E --> F["45k Unigram Vocab Pruning (-82% Vocab)"]
    F --> G["ONNX FP32 Export and Dynamic QINT8 (37.62 MB)"]
    G --> H["OnnxChunker (Post-Guards + 1D DP S/M/L + UTF-16)"]
    H --> I["Local HTTP Server or Browser Extension (Chunk Reader)"]
```

## The four-phase iterative arc

Each phase targeted the largest bottleneck measured in the prior phase rather than adding speculative complexity.

```mermaid
flowchart LR
    P1["Phase 1 (v1): 1,347 Wiki Train Records | 112.63 MB INT8 | 3.54% Violations"] --> P2["Phase 2 (v2): 6,692 Multi-Domain Records | 39.37 MB 45k Pruned | 3-Tier DP S/M/L"]
    P2 --> P3["Phase 3 (v3): 13,266 5-Register Records | Gated XLM-R KD | 0.00% Violations"]
    P3 --> P4["Phase 4 (v4): 16,265 Mixed & Modern Records | 39.37 MiB INT8 | Thinned DP + Browser WASM"]
```

### Cross-phase benchmark comparison

Batched ONNX Runtime evaluation (`eval_report.json` and `prune_report.json`) pads micro-batches of 16 or 32 items to the longest sequence in the batch, which changes dynamic activation quantization scales relative to unpadded single-request inference (`batch_size=1` in `OnnxChunker`, recorded in `live_onnx_verify.json`, `local_bench.json`, and Phase 4 6-holdout evaluations). The table below separates batched ORT metrics from live `BS=1` metrics explicitly.

| Metric | Phase 1: MiniLM v1 (250k INT8) | Phase 2: MiniLM v2 Pruned 45k (INT8) | Phase 3: MiniLM v3 KD Pruned 45k (INT8) | Phase 3: mmBERT-small v3 (FP16) | Phase 4: MiniLM v4 KD Pruned 45k (INT8) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Valid raw paragraphs added | 1,337 (99.04% pass) | 5,354 (99.15% pass) | 6,227 (98.84% pass) | 6,227 (98.84% pass) | 2,968 (99.07% pass) |
| Train records (packed + aug) | 1,347 | 6,692 | 13,266 | 13,266 | 16,265 (`4,235` docs) |
| ONNX weight size (total bundle) | 112.63 MB (250k vocab) | 37.62 MB (39.37 MB) | 37.62 MB (39.37 MB) | 269.18 MB (FP16) | **37.62 MiB (39.37 MiB)** |
| `test_v1` Macro-F1 (`n=113`, Wiki) | 0.8232 batched (0.8266 BS=1) | 0.8402 batched | **0.8578** (0.8575 BS=1) | Not eval | 0.8566 BS=1 (0.8925 Unlab) |
| `test_v2` Macro-F1 (`n=395`, multi) | Not eval | 0.8344 batched | 0.8405 batched (0.8371 BS=1) | **0.8599** batched | 0.8423 BS=1 (0.8886 Unlab) |
| `test_v3` Macro-F1 (`n=481`, 5-reg) | Not eval | Not eval | 0.8299 batched (0.8295 BS=1) | **0.8408** batched | 0.8294 BS=1 (0.8794 Unlab) |
| Tier 1 `golden` Macro-F1 (`n=20`) | 0.8191 (PyTorch) | 0.8140 batched | 0.7968 batched (0.8031 BS=1) | **0.8257** batched | 0.8225 BS=1 (0.8448 Unlab) |
| `test_v4` Macro-F1 (`n=264`, mixed/mod) | Not eval | Not eval | 0.7333 BS=1 | Not eval | **0.8236 BS=1 (0.8549 Unlab)** |
| `probe_v4` Macro-F1 (`n=88`, blind) | Not eval | Not eval | 0.6828 argmax / 0.7345 DP | Not eval | **0.7690 argmax / 0.7863 DP** |
| Held-out hard violation rate | 3.54% batched (2.65% BS=1) | 3.54% (`test_v2`) | **0.00%** (1,009 records) | **0.00%** (896 records) | **0.00%** (all 6 holdouts) |
| Local laptop CPU 256 P50 / WASM | 13.53 ms (raw ORT) | 32.45 ms (`OnnxChunker`) | 35.23 ms (`OnnxChunker`) | GPU or WebGPU target | **37.4 ms CPU / 26.6 ms WASM** |

Note two measurement confounds in the table above. First, Phase 1 latency (`13.53 ms / 30.43 ms`) timed raw `onnxruntime` forward calls in `eval_report.json` on a desktop-class laptop CPU, whereas Phase 2 (`32.45 ms / 115.14 ms`) and Phase 3 (`35.23 ms / 120.94 ms`) timed end-to-end `OnnxChunker` inference including tokenization and post-processing on the same local Windows laptop (`local_bench.json`). Second, Phase 1 `MiniLM` INT8 gained `+0.0034` Macro-F1 under unpadded `BS=1` (`0.8266` vs `0.8232`) because removing batch padding eliminated cross-sample dynamic activation scale distortion.

### Phase 3 per-language performance on 5-register `test_v3` (`n=481`)

Every model below achieved `0.00%` hard structural violations across all 9 languages on the 100% non-Wikipedia `test_v3` benchmark.

| Lang | `n` | MiniLM-45k INT8 Unlab | MiniLM-45k INT8 L1 | MiniLM-45k INT8 L2 | MiniLM-45k INT8 Macro | XLM-R PT Macro | XLM-R-45k INT8 Macro | mmBERT FP16 Macro |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 56 | 0.8643 | 0.7949 | 0.9316 | 0.8632 | **0.8808** | 0.8676 | 0.8721 |
| `en` | 55 | 0.8849 | 0.7989 | 0.8998 | 0.8494 | **0.8758** | 0.8515 | 0.8680 |
| `es` | 55 | 0.8831 | 0.7849 | 0.8693 | 0.8271 | **0.8418** | 0.8259 | 0.8392 |
| `fr` | 54 | 0.8918 | 0.8234 | **0.8676** | 0.8455 | 0.8431 | 0.8248 | **0.8482** |
| `it` | 51 | 0.8928 | 0.7933 | 0.8510 | 0.8221 | 0.8233 | 0.8029 | **0.8422** |
| `ja` | 55 | 0.8378 | 0.7457 | 0.9257 | 0.8357 | **0.8472** | 0.8442 | 0.8404 |
| `ko` | 54 | 0.8565 | **0.7624** | 0.8680 | 0.8152 | 0.8134 | 0.7995 | **0.8175** |
| `pt` | 50 | 0.8889 | 0.7873 | 0.8091 | 0.7982 | 0.8106 | **0.8220** | 0.8143 |
| `zh` | 51 | 0.8812 | 0.6816 | 0.8915 | 0.7865 | **0.8061** | 0.7979 | 0.8045 |
| **Overall** | **481** | **0.8738** | **0.7758** | **0.8840** | **0.8299** | **0.8411** | **0.8290** | **0.8408** |

## Problems discovered and how we solved each one

The real engineering lessons live in the seven concrete failures we hit while moving from prototype scripts to a browser-ready model.

### Problem 1. Tokenizer and framework traps (`transformers 5.x`, SentencePiece, and ModernBERT kernels)

**Symptom.** Before running GPU training, we ran `scripts/colab_smoke_parity.py` on Linux CPU (`python 3.13.18`, `torch 2.14.1+cpu`, `transformers 5.24.1`, `onnxruntime 1.32.0`). Three framework failures surfaced immediately:

1. `AutoTokenizer.from_pretrained("microsoft/Multilingual-MiniLM-L12-H384", use_fast=True)` failed because the 2020 checkpoint ships only a legacy `sentencepiece.bpe.model` without a `tokenizer.json`.
2. Loading `jhu-clsp/mmBERT-small` in `transformers 5.x` triggered automatic Hugging Face Hub downloads from `kernels-community`, hitting HTTP 429 rate limits and untrusted-code errors. On pre-Ampere GPUs such as a Colab Tesla T4 (`sm_75`), ModernBERT's default `torch.compile` and FlashAttention paths crashed.
3. During v1 data collection, Python standard-library `urllib` returned HTTP 403 (Cloudflare Error 1010) against the annotation gateway, and running CLI scripts directly inside Jupyter kernels injected `-f <connection>.json` into `sys.argv`.

**Fix and verification.** Because `Multilingual-MiniLM-L12-H384` uses the exact 250,002-token XLM-RoBERTa vocabulary, `scripts/colab_smoke_parity.py` and `scripts/train_and_eval.py` fall back to `AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", use_fast=True)` and serialize a standalone `tokenizer.json` into every checkpoint directory. `OnnxChunker` loads that file directly via `tokenizers`, eliminating `transformers` from production serving. All 10 multilingual and astral-character offset probes passed (`outputs/smoke_parity.json`), with worst PyTorch vs ONNX FP32 max absolute logit difference of `2.8e-7` for MiniLM and `2.57e-4` for mmBERT (`1.0` argmax match rate for both).

For `mmBERT-small`, `_load_model` passes `use_kernels=False`, sets `config.reference_compile = False` on CPU, Windows, and pre-Ampere GPUs (`sm_major < 8`), and selects `attn_implementation="eager"`. Switching `src/chunker/teacher_b.py` to the `openai` SDK with `httpx.Client(trust_env=False)` resolved the HTTP 403 block on the first request, and invoking training scripts in clean Python subprocesses isolated CLI parsing.

### Problem 2. Real browser UX failure (`S` equaled `M` and whole-sentence `L`)

**Symptom.** Offline F1 numbers looked healthy after Phase 1, but testing the v1 model inside Chrome with [Chunk Reader](https://github.com/duzui300/chunk-reader) exposed two immediate UX failures. First, both **S** and **M** mapped to static argmax `fine` (`level_1` and `level_2`), so toggling between **S** and **M** changed nothing. Second, validation bias tuning on `MiniLM` v1 had chosen `label_biases = [0.0, -0.25, -1.0]`. That `-1.0` penalty on `level_2` maximized Macro-F1 by trading recall for precision, which starved mid-sentence clause breaks so **L** (`coarse`, `level_2` only) highlighted 30-word sentences as a single unbroken block.

**Fix and verification.** We fixed the root causes at both calibration and decoding time:

1. **Recall-guarded calibration (`min_b2 = -0.6`).** `tune_label_biases` in `scripts/train_and_eval.py` floors the `level_2` bias search at `-0.6` so validation tuning cannot collapse clause-level recall (`MiniLM` v3 KD calibrated to `[0.0, -0.15, -0.6]`, keeping `val_v3` `level_2` recall at `0.9044`).
2. **Three-tier neural-probability 1D dynamic programming (`decode_probs_to_breaks_dp`).** Rather than taking hard argmax labels, `OnnxChunker.predict` computes calibrated softmax probabilities `(p1, p2)` at every legal interior candidate boundary inside each sentence and runs a 1D DP to minimize chunk-length cost plus split cost (`base_split_cost - reward_p1 * p1 - reward_p2 * p2`, with penalties for low-probability splits and dangling function words). Three script-aware profiles control length targets:
   - Spaced Latin languages (`en`, `es`, `fr`, `de`, `it`, `pt`, measured in words): `short` `2.5` to `6.0` (target `4.5`), `standard` `4.5` to `10.0` (target `7.5`), `long` `8.0` to `18.0` (target `14.0`).
   - Korean (`ko`, measured in eojeol words): `short` `2.0` to `5.0` (target `3.5`), `standard` `3.5` to `8.0` (target `5.5`), `long` `6.0` to `13.0` (target `10.0`).
   - Unspaced CJK (`ja`, `zh`, measured in non-space characters): `short` `5.0` to `13.0` (target `9.0`), `standard` `8.0` to `19.0` (target `14.0`), `long` `15.0` to `32.0` (target `26.0`).

In `outputs/minilm_v3_pruned45k/local_bench.json`, all four live test passages produce strictly monotonic chunk counts (`short > standard > long`) with `ok: true` structural validation: `en` (`9 / 6 / 3`), `zh` (`9 / 7 / 3`), `ja` (`13 / 9 / 3`), and `ko` (`9 / 5 / 3`). `POST /chunk` invokes neural DP automatically when `level_mode="auto"` while preserving legacy `fine` and `coarse` modes for backward compatibility.

### Problem 3. Annotation token burn and domain bias

**Symptom.** Every Phase 1 Teacher B call sent `extra_body={"reasoning": {"effort": "none"}}` and received HTTP 200, yet the `1,350`-paragraph run consumed `1,056,795` prompt tokens and `2,311,590` completion tokens (`1,712.3` mean and `1,563.0` median completion tokens per paragraph, `2.19x` the input token count). The gateway silently ignored the nested parameter and generated hidden reasoning traces. At the same time, Phase 1 trained exclusively on Wikipedia encyclopedia leads (`100%` Wikipedia), leaving comma-stripped robustness weak (`-0.1175` Macro-F1 delta) and Italian Macro-F1 low (`0.7260` on MiniLM v1).

**Fix and verification.** Updating `src/chunker/teacher_b.py` to pass top-level `reasoning_effort="none"` lowered batch completion tokens in v2 (`5,400` calls) to `1,240.6` mean and `1,006.5` median (`-27.5%` mean and `-35.6%` median, `6,699,200` completion tokens and `4,137,785` prompt tokens). In v3 (`6,300` calls on longer five-register prose), batch completion tokens averaged `1,456.3` (median `1,172.5`, `9,174,652` completion tokens). Inspecting P90 completion tokens (`2,176` in v2 and `2,490` in v3) showed that some upstream gateway responses still spent reasoning budget even with top-level `reasoning_effort="none"`. Auditing `usage.completion_tokens` directly on a small probe before launching a batch run prevented silent budget surprises.

With annotation throughput stabilized, we scaled away from Wikipedia in two leak-free waves while enforcing strict lossless text restoration and structural validation:

- **Phase 2 (`55.74%` non-Wikipedia raw corpus).** Added `5,400` fresh paragraphs across non-lead `Wikipedia` (`44.26%`), `Wikinews` (`20.56%`), `Wikivoyage` (`17.78%`), and `Wikibooks` (`17.41%`). Teacher B validation accepted `5,354 / 5,400` (`99.15%`). Italian Macro-F1 jumped from `0.7260` (v1) to `0.8373` (v2 pruned INT8), and comma-drop loss cut in half (`-0.1175` to `-0.0556`).
- **Phase 3 (`100%` non-Wikipedia raw corpus).** Added `6,300` fresh paragraphs from `1,898` documents across five registers: `Wikisource` (`25.44%`), `Wikibooks` (`24.52%`), `Wikinews` (`18.17%`), `Wikivoyage` (`16.83%`), and `Wikiversity` (`15.03%`). Teacher B validation accepted `6,227 / 6,300` (`98.84%`). Merging leak-filtered v1 (`1,116`), v2 (`4,505`), and v3 (`5,272`) paragraphs with same-document packing (`1` to `4` paragraphs, `max_pack_chars=1250`) and boosted `35%` Chinese comma-drop augmentation (`500` accepted vs `15%` on the other eight languages) built `train_v3` (`13,266` records, `71.94%` non-Wikipedia) with `0` document or text overlap across all `333` protected holdout documents (`val_v1`, `test_v1`, `val_v2`, `test_v2`, `val_v3`, `test_v3`, and `golden`).

Independent blind 90-paragraph audits by Teacher A (Gemini Helium) verified consistent label quality across all three waves: `89/90` matched in v1 (`0.8554` unlabeled F1, `0.7548` exact F1), `88/90` in v2 (`0.8188` / `0.7392`), and `90/90` in v3 (`0.8388` / `0.7538`, with precision rising `+0.0609` from v2 to `0.7892`).

### Problem 4. ModernBERT (`mmBERT-small`) post-training INT8 collapse

**Symptom.** In FP32, `jhu-clsp/mmBERT-small` outperformed `MiniLM` on multi-domain `test_v2` (`0.8485` vs `0.8390`), hard violation rate (`1.77%` vs `3.54%`), and comma-stripped robustness (`-0.0505` vs `-0.0556`). However, every post-training INT8 quantization path collapsed on `mmBERT-small`.

We tested four ONNX export and quantization formats empirically across v1 (`outputs/mmbert_v1/eval_report.json`, `outputs/live_onnx_verify.json`) and v2 (`outputs/mmbert_v2/eval_report.json`, `outputs/mmbert_v2/rescue_report.json`):

| Format | Version | Size (MB) | Test Macro-F1 | Delta vs FP32 | Hard violations | Key observation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| ONNX FP32 | v2 (`test_v2`) | 537.05 | 0.8485 | 0.0000 | 1.77% | Baseline reference, `0` non-finite logits |
| **ONNX FP16 (mixed-precision)** | **v2 (`test_v2`)** | **269.18** | **0.8482** | **-0.0003** | **1.77%** | Matches FP32 on `golden` (`0.8290`) and `test_v1` (`0.8380`) |
| ONNX Dynamic INT8 (default) | v1 (`test_v1`) | 135.05 | 0.6488 | -0.1808 | 66.37% | 75 `SENTENCE_END_LEVEL_1` errors |
| ONNX Dynamic INT8 (`per_channel`) | v1 (`test_v1`) | 135.49 | 0.7316 | -0.0980 | 48.67% | Per-channel weights recover only `+0.0828` |
| ONNX Dynamic INT8 (default) | v2 (`test_v2`) | 135.05 | 0.1262 | -0.7223 | 98.99% | `level_2` F1 drops to `0.0000` |
| ONNX Static QDQ INT8 | v2 (`test_v2`) | 417.11 | 0.0000 | -0.8485 | 100.00% | `395 / 395` `ZERO_BREAKS_LONG_TEXT`, `9.65 GB` calib RSS |

**Root cause and FP16 engineering fix.** Because switching weights to `per_channel=True` recovered less than half of the v1 loss and static QDQ INT8 (`64` stratified calibration samples, `per_channel=True`, `13` head and classifier nodes excluded in FP32, `minmax` fallback after `percentile` raised `ValueError`) collapsed to zero breaks on every test item despite `0` non-finite logits, activation quantization rather than weight granularity is the primary bottleneck. Our working hypothesis is that ModernBERT's 22 narrow layers with `GeGLU` gating and Pre-Norm residuals produce activation outliers that compress normal token-classification resolution under 8-bit activation scaling.

Converting `mmBERT-small` to FP16 hit a second practical trap. `onnxconverter_common.float16.convert_float_to_float16` produced a graph with mismatched FP16/FP32 casts on ModernBERT operators that failed at ONNX Runtime load time. Adding an immediate `ort.InferenceSession` load verification check inside `_convert_onnx_to_fp16` (`scripts/phase2_quant_and_prune.py`) caught the invalid graph automatically and fell back to `onnxruntime.transformers.float16` (`ort_transformers_fp16_fallback_after:Fail`) with `LayerNorm`, `LayerNormalization`, `SimplifiedLayerNormalization`, `SkipLayerNormalization`, `Softmax`, `ReduceMean`, `Pow`, `Sqrt`, `Add`, and `Div` kept in FP32. On Phase 3 `mmBERT-small` v3 (`outputs/mmbert_v3/fp16_report.json`), this mixed-precision `269.18 MB` FP16 graph scored `0.8408` on `test_v3` (`+0.0003` over FP32 `0.8406`) and `0.8599` on `test_v2` with `0.00%` hard violations.

### Problem 5. Deployment footprint vs. accuracy (82% vocabulary pruning and the v3 INT8 inversion surprise)

**Symptom.** Even after dynamic INT8 quantization, `Multilingual-MiniLM-L12-H384` weighed `112.63 MB` because its 250,002-entry XLM-RoBERTa embedding matrix holds `96.0 M` of its `117.7 M` total parameters (`81.6%`), mostly for scripts outside our 9 languages. Shipping a 113 MB model inside a browser extension is impractical.

**Fix.** `scripts/phase2_quant_and_prune.py prune-minilm` prunes the Unigram `tokenizer.json` and slices matching embedding rows with zero retraining. Counting token frequencies across all `13,950` raw v1, v2, and v3 paragraphs (`58,824` unique pieces), the pruner retains all `12` special tokens (`cls=0`, `pad=1`, `sep=2`, `unk=3`, plus added tokens), all mandatory single-character ASCII, punctuation, digit, and corpus-seen single-character pieces to keep Unigram fallback `<unk>`-free, and the top `36,836` corpus pieces (`98.27%` occurrence coverage, `0` backfill tokens), shrinking the vocabulary from `250,002` to `45,000` (`-82.0%`).

This cut `MiniLM` FP32 ONNX from `448.47 MB` to `148.18 MB` and dynamic INT8 ONNX from `112.63 MB` to `37.62 MB` (`39.37 MB` total with `1.75 MB` `tokenizer.json`). Out-of-vocabulary `<unk>` rates stayed negligible: `0.0087%` (`4 / 46,159`) on `test_v3`, `0.0058%` (`2 / 34,308`) on `test_v2`, and `0.1199%` (`2 / 1,668`) on `golden`. Pruned `MiniLM v3 KD` INT8 lost only `-0.0025` Macro-F1 relative to pruned FP32 (`0.8324` down to `0.8299`).

**The v3 INT8 inversion surprise.** We applied the exact same 45k vocabulary pruning and dynamic QINT8 pipeline to our 278M `XLM-R-base v3` teacher (`outputs/xlmr_v3_pruned45k/prune_report.json`) expecting a higher-accuracy CPU option. The results inverted in INT8:

| Pruned 45k artifact | FP32 size (MB) | INT8 size (MB) | `test_v3` FP32 | `test_v3` INT8 | INT8 delta | `test_v2` INT8 | Colab 256 / 512 P50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MiniLM v3 KD Pruned 45k** | 148.18 | **37.62** | 0.8324 | **0.8299** | **-0.0025** | 0.8405 | **134.07 / 387.10** |
| XLM-R-base v3 Pruned 45k | 458.09 | 115.29 | **0.8406** | 0.8290 | -0.0116 | **0.8458** | 373.07 / 873.43 |

In FP32, pruned `XLM-R-base` led pruned `MiniLM v3 KD` by `+0.0082` (`0.8406` vs `0.8324`). Under dynamic QINT8, `XLM-R-base` dropped `-0.0116` on `test_v3` (and `-0.0158` on `test_v2`, from `0.8617` down to `0.8458`), with sharp per-language drops on English (`-0.0243`), Italian (`-0.0204`), French (`-0.0183`), and Spanish (`-0.0159`). Because distilled `MiniLM v3 KD` lost only `-0.0025` under INT8, the `37.62 MB` student beat the `3.06x` larger `115.29 MB` teacher on `test_v3` (`0.8299` vs `0.8290`) while running `2.78x` faster at 256 tokens and `2.26x` faster at 512 tokens on a Colab 2-vCPU Xeon host.

### Problem 6. Code-review audited training and alignment subtleties

Before launching Phase 3 training, a code audit of `src/chunker/inference.py` and `scripts/train_and_eval.py` uncovered two quiet mathematical and alignment bugs that standard unit tests had missed.

#### Character-to-token straddling and Type A fused CJK punctuation

Direct measurement on the 250k XLM-RoBERTa tokenizer showed that character-to-token straddling (where a gold `char_idx` falls strictly inside a multi-character token span `ts < c < te` instead of on a token end) is `0.000%` across all seven spaced languages (`de`, `en`, `es`, `fr`, `it`, `ko`, `pt`) on both `test_v2` and `test_v3`. Straddling occurs exclusively in unspaced scripts: `ja` (`3.92%` on `test_v2`, `5.54%` on `test_v3`) and `zh` (`1.08%` on `test_v2`, `0.66%` on `test_v3`).

Inspecting those CJK straddle cases revealed **Type A fused closing-plus-opening punctuation tokens** such as `。「`, `：“`, and `”、“`. When a model predicted a break on a fused token like `。「`, decoding at the token end placed the break after the opening bracket `「`, triggering `_is_stranded_opening_punct`, which silently dropped the valid sentence boundary.

We added `_rewind_fused_opening_punct` to both the argmax decoder (`decode_token_predictions_to_breaks`) and the neural DP candidate extractor (`_snap_token_end_to_candidate`). When a token end lands after opening punctuation, the helper rewinds inside the token span back to the internal closing punctuation character while still dropping pure opening-quote tokens that have no internal closer. On the frozen `minilm_v2_pruned45k` INT8 checkpoint with zero retraining, this fix raised live `test_v2` Chinese Macro-F1 by `+0.00445` (`0.7992` to `0.8036`) and Tier 1 golden Japanese Macro-F1 by `+0.00758` (`0.8000` to `0.8076`). Measuring exact gold align-then-decode round-trip F1 with `_rewind_fused_opening_punct` raised `tier1_seed_golden.jsonl` to `1.0000` overall (`1.0000` on both `ja` and `zh`) and `test_v3` `zh` to `0.9987`.

This audit also clarified the difference between the true candidate-space ceiling $F1_{\max}$ (all breaks representable by legal token boundaries plus rewindable fused punctuation) and raw round-trip F1, and motivated implementing collision-safe `--straddle-policy ignore` in `align_char_breaks_to_tokens`. Under `straddle_policy="ignore"`, straddle-only tokens (such as Japanese `を果た`) are masked with `-100`, while `exact+straddle` collision tokens (such as `と言われ`, which holds both an internal straddle break and an exact right-edge break) retain their exact supervision.

We then ran a controlled 5-epoch A/B on `train_v3` (`minilm_v3_label` vs `minilm_v3_ignore`) to test which policy actually wins on downstream accuracy:

- **Overall.** `minilm_v3_label` edged `minilm_v3_ignore` on both primary `val_v3` (`0.8327` vs `0.8321`, `+0.0006`) and held-out `test_v3` (`0.8318` vs `0.8313`, `+0.0005`).
- **Per-language divergence.** On `test_v3`, `label` beat `ignore` on Chinese by `+0.0106` (`0.7965` vs `0.7859`), while `ignore` beat `label` on Japanese by `+0.0031` (`0.8446` vs `0.8414`) and Korean by `+0.0085` (`0.8274` vs `0.8189`). Because Chinese straddles are mostly recoverable Type A fused punctuation tokens, masking them with `-100` threw away usable training signal. In Japanese, straddles more often fuse unpunctuated morphemes, where masking reduced label noise. Because `label` won the pre-registered `val_v3` gate and delivered a clear gain on Chinese (the hardest language), `straddle_policy="label"` advanced to distillation.

#### Weighted `CrossEntropyLoss` gradient accumulation and AMP `GradScaler`

With `class_weights=[1.0, 2.5, 3.5]`, dynamic padding, and `-100` masking, each micro-batch $b$ carries a different total non-ignored token weight mass $W_b = \sum_{i \in b, y_i \neq -100} w_{y_i}$. Measuring real shuffled micro-batches (`batch_size=16`, `seed=42`) confirmed substantial batch-to-batch variance. The weight mass $W_b$ has a coefficient of variation of `14.83%` on `train_v2` (`mean 2,099.4`, `std 311.4` across `418` batches) and `16.04%` on `train_v3` (`mean 2,285.1`, `std 366.4` across `829` batches).

Mathematically, standard `CrossEntropyLoss(reduction="mean") / K` accumulates $\frac{1}{K}\sum_{b=1}^K \frac{L_b}{W_b}$, which does not equal the true concatenated large-batch objective $\frac{\sum_{b=1}^K L_b}{\sum_{b=1}^K W_b}$ whenever $W_b$ varies across micro-batches. In controlled numerical verification, naive `mean / K` produced `8.22%` relative L2 gradient error on representative unequal-weight micro-batches (rising to `73.7%` under extreme padding disparity) and halved effective gradient magnitude on incomplete trailing epoch groups.

We fixed all five related training-loop edge cases in `scripts/train_and_eval.py` and locked them with unit tests in `tests/test_alignment_and_grad_accum.py`:

1. **Lazy group iteration (`iter_accumulation_groups`).** Yields `grad_accum` batches at a time without buffering an entire epoch in memory, supporting `--drop-last-group` to keep effective batch size constant.
2. **Exact group normalization (`run_accumulation_group`).** Uses `CrossEntropyLoss(reduction="sum")` and divides each micro-batch's summed loss by `W_group = sum(W_b)`, matching true concatenated large-batch gradients to floating-point rounding (`7.30e-8` relative L2 error on the unit-test fixture and `3.36e-7` at transformer scale).
3. **Zero-weight group skip (`W_group == 0`).** Skips `optimizer.step()` and `scheduler.step()` completely when every token in a group is masked, preventing spurious AdamW weight decay and NaN gradients.
4. **Weighted `val_loss` aggregation with matching `straddle_policy`.** `predict_logits_pytorch` aggregates validation loss as total weighted cross-entropy sum divided by total validation token weight mass, using the active `--straddle-policy`.
5. **AMP `GradScaler` overflow guard.** Checks `scale_before > 0.0 and scale_after >= scale_before` after `scaler.step(optimizer)` and `scaler.update()` so FP16 gradient overflow skips do not prematurely advance the learning-rate scheduler.

### Problem 7. Residual hard structural violations and gated knowledge distillation

#### Driving hard structural violations to 0.00%

Phase 2 models still produced `3.54%` hard violations on `test_v2` and `9.52%` (`4 / 42` long documents) on `seam-eval` under argmax decoding (`SENTENCE_END_LEVEL_1`, `ORPHAN_FUNCTION_WORD`, `DANGLING_ARTICLE`, `ORPHAN_BOUND_PARTICLE`, and `PUNCT_ONLY_CHUNK`).

Adding deterministic post-guards (`_apply_argmax_post_guards` inside `decode_token_predictions_to_breaks`, with identical logic in `src/chunker/inference.py` and `scripts/train_and_eval.py`) resolved every category cleanly:

- Promotes sentence-ending `level_1` breaks to `level_2` while preserving abbreviations (`Dr.`, `U.S.`, `e.g.`).
- Removes breaks that create empty or punctuation-only chunks.
- Suppresses dangling European articles, single-word orphan function words, and orphan Japanese, Chinese, and Korean bound particles while preserving Chinese content-word prefixes (`地方`, `了解`, `过程`).

Hard violations dropped from `3.54%` to `0.00%` across all `1,009` held-out test records (`test_v3`, `test_v2`, `test_v1`, and `golden`) and from `9.52%` to `0.00%` across all `58` Phase 3 long documents (`78` sliding-window seams, `700` to `894` tokens, `0.8247` seam-zone Macro-F1, `-0.0165` vs interior tokens, `266.14 MB` standalone peak RSS).

#### Gated same-tokenizer knowledge distillation (`XLM-R-base` to `MiniLM`)

Rather than distilling blindly, Phase 3 enforced a pre-registered validation gate. A same-tokenizer teacher had to beat `minilm_v3_label` (`0.8327` tuned `val_v3` Macro-F1) by at least `+0.010` on `val_v3` before spending student distillation compute.

Training `FacebookAI/xlm-roberta-base` (278M parameters, `4` epochs, `lr=2e-5`, `--grad-checkpointing`, `1,562.81 s` on Colab T4) reached `best_val_loss = 0.1494` and tuned `val_v3` Macro-F1 `0.8442` (`+0.0115`, clearing the `+0.010` gate), with `0.8411` on `test_v3`, `0.8618` on `test_v2`, `0.8271` on `golden`, and `-0.0448` comma-drop delta.

Wiring the frozen teacher into `train_and_eval.py` caught one last subtle mismatch. `Multilingual-MiniLM-L12-H384` declares a padded embedding table of `vocab_size = 250,037` in `config.json`, while `xlm-roberta-base` declares `250,002`, even though both models share the identical `250,002`-token SentencePiece vocabulary. Updating `validate_kd_teacher_compatibility` to verify exact vocabulary identity (`teacher_tokenizer.get_vocab() == student_tokenizer.get_vocab()`) plus `vocab_size >= len(tokenizer)` fixed the false rejection without weakening safety.

Distilling `xlmr_v3_teacher` into `minilm_v3_kd` (`5` epochs, `lr=3e-5`, `kd_alpha=0.5`, `kd_temp=2.0`, `1,260.37 s` on T4, combining class-weighted CE and class-weighted temperature-scaled KL divergence inside `run_accumulation_group`) lowered `best_val_loss` from `0.1659` (`minilm_v3_label`) to `0.1611` (`-0.0048`) and produced the strongest PyTorch MiniLM v3 metrics on `val_v3` (`0.8331`), `test_v2` (`0.8488`), `golden` (`0.8097`), and comma-stripped robustness (`-0.0542` vs `-0.0583` for `minilm_v3_label` and `-0.0561` for `minilm_v3_ignore`).

## Phase 4. Mixed-text generalization, modern prose, and decoder thinning

Phases 1 to 3 established strong monolingual chunking across all 9 languages, but real web reading frequently mixes scripts inside a sentence (such as English technical terms inside Chinese, Japanese, or Korean prose), combines bilingual translation blocks, or uses modern essay conventions like unspaced em-dash parentheticals and inline `(1)`/`(2)` markers. Phase 4 targeted three concrete goals without changing the `Multilingual-MiniLM-L12-H384` encoder architecture: eliminate spurious breaks at script switches, generalize cleanly to modern analytical prose, and retire transitional decoder heuristics by absorbing those patterns into model weights. Full Phase 4 evaluation tables, per-language deltas, and decoder-thinning ablations live in [docs/v4-evaluation-report.md](v4-evaluation-report.md).

### Dataset v4 and blind Golden Probe

We collected `2,996` zero-leakage paragraphs from `1,279` distinct source documents spanning seven Phase 4 strata: `zh+en` (`550`), `ja+en` (`550`), `ko+en` (`400`), `modern_prose` (`900` from LessWrong, arXiv CS/AI, Transformer Circuits, Anthropic Alignment, Lilian Weng, Colah, Karpathy, and Hugging Face Blog), `fr+en` (`200`), `es+en` (`196`), and `bilingual` (`en+zh`, `en+ja`, `en+ko`, `200`).

Before annotating the full batch, we validated Teacher B v4 against the strictly blind-annotated 88-item Golden Probe (`data/probe_v4_mixed.jsonl`, `0` leaks) using blind-Helium calibration (`98.86%` pass rate, Macro-F1 `0.7579`, `SSFPR 5.82%`). Teacher B v4 then annotated `2,968 / 2,996` valid Phase 4 paragraphs (`99.07%` pass rate). Merging leak-filtered raw records (`v1=1,113`, `v2=4,505`, `v3=5,270`, `v4=2,515`) with packing and comma-drop augmentation built `train_v4` (`16,265` records across `4,235` distinct canonical documents, `outputs/dataset_v4_summary.json`), alongside zero-leakage holdouts `val_v4` (`189`), `test_v4` (`264`), and combined validation `val_v3_v4` (`663`).

### Teacher v4, student distillation, and 6-holdout verification

Training the same-tokenizer `FacebookAI/xlm-roberta-base` v4 teacher (`4` epochs, `bf16`) reached `0.8322` Macro-F1 (`0.8604` Unlab) on `test_v4`, `0.7677` on `probe_v4`, `0.8433` on `test_v3`, `0.8604` on `test_v2`, `0.8640` on `test_v1`, and `0.8306` on `golden`, with `0.00%` hard violations on every split. Distilling this teacher into `Multilingual-MiniLM-L12-H384`, re-pruning the vocabulary to `45,000` tokens across `train_v4` and `val_v3_v4`, and exporting dynamic QINT8 produced `v4/minilm_v4_pruned45k/`: `37.62 MiB` (`39,449,300` bytes) `model_int8.onnx` plus `1.74 MiB` `tokenizer.json` and `inference_config.json` (`39.37 MiB` total browser bundle, `37.4 ms` Python CPU P50 at 256 tokens).

Comparing v3 and v4 pruned INT8 models under identical `argmax` decoding confirms large mixed-text and modern-prose gains with zero catastrophic forgetting and `0.00%` hard violations across all 6 holdouts:

| Holdout split | `n` | MiniLM v3 45k INT8 Macro (Unlab) | MiniLM v4 45k INT8 Macro (Unlab) | Macro delta | Unlab delta |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `test_v1` | 113 | 0.8575 (0.8845) | 0.8566 (0.8925) | -0.0009 | +0.0080 |
| `test_v2` | 395 | 0.8371 (0.8799) | **0.8423 (0.8886)** | +0.0052 | +0.0087 |
| `test_v3` | 481 | 0.8295 (0.8753) | 0.8294 (0.8794) | -0.0001 | +0.0041 |
| `golden` | 20 | 0.8031 (0.8228) | **0.8225 (0.8448)** | **+0.0194** | +0.0220 |
| `test_v4` | 264 | 0.7333 (0.7983) | **0.8236 (0.8549)** | **+0.0903** | +0.0566 |
| `probe_v4` (blind) | 88 | 0.6828 (0.7137) | **0.7690 (0.7996)** | **+0.0862** | +0.0859 |

### Decoder thinning and disaggregated `probe_v4` diagnostics

Because v4 learned calibrated probabilities on unspaced em-dash clauses and inline markers directly from Phase 4 data, we retired both transitional DP bonuses from the decoder: the `-0.50` em/en-dash boundary bonus and the `-0.65` `(1)`/`(2)` inline-list bonus. On the blind 88-item `probe_v4` under thinned `dp:standard`, `MiniLM v4 KD Pruned 45k` INT8 maintained `0.00%` hard violations and `100%` `S/M/L` monotonicity while improving every diagnostic metric:

- **Overall `dp:standard`:** Macro-F1 rose from `0.7345` (v3) to `0.7863` (`+0.0518`), with `0.8463` unlabeled F1.
- **Per-slice gains:** `cross_script` rose from `0.6814` to `0.7833` (`+10.19` pts, led by `zh+en +16.23`, `ja+en +10.20`, and `ko+en +3.72`), `modern_prose` rose from `0.7360` to `0.8240` (`+8.80` pts; Unlab `0.8689`), `same_script` rose from `0.7868` to `0.8296` (`+4.28` pts), and `bilingual` Unlab rose from `0.8046` to `0.8152` (`argmax` Unlab `0.7470` to `0.8280`).
- **Script-switch false positives (`SSFPR`):** Raw neural `raw_argmax` `SSFPR` fell nearly 40%, from `16.11%` (`72/447`) down to `9.84%` (`44/447`), while `dp:standard` script-switch recall rose from `78.33%` to `83.33%`.
- **Guard intervention rate (`GIR`):** Dropped from `0.28%` to `0.17%` (`2/1,190`), reaching `0.00%` on both `cross_script` and `bilingual` slices.

### In-browser WASM release (`chunk-reader v0.5.0`)

`MiniLM v4 KD Pruned 45k` INT8 now ships directly inside `chunk-reader v0.5.0` (`chunk-reader-onnx-v4` browser cache, which automatically cleans up legacy `v3` cache entries). Running via `onnxruntime-web` WASM in an MV3 Offscreen Document, it achieves `451.4 ms` warm WASM load and `26.6 ms` warm WASM paragraph inference in Chrome/Edge. The thinned TypeScript decoder matches Python at `98.24%` boundary F1 (`85/100` exact across 20 parity cases including 8 Phase 4 mixed and modern-prose cases; `103/103` extension tests passing). To enforce the model's natural-language reading contract on technical web pages, `chunk-reader v0.5.0` DOM extraction skips `<pre>`/code containers, native `<math>`/KaTeX/MathJax display blocks, and dense data tables while preserving inline `<code>` spans and surrounding prose.

## Final deployment architecture and recommendations

Phase 4 yields clear, hardware-specific deployment recommendations:

| Target environment | Recommended artifact | Bundle size | Key Macro-F1 metrics | Hard violations | Runtime notes |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **CPU and browser (default)** | `MiniLM v4 KD Pruned 45k` INT8 | **39.37 MiB** (`37.62` ONNX + `1.74` tok) | `0.8236` `test_v4`, `0.7863` `probe_v4` (`dp:standard`), `0.8294` `test_v3`, `0.8423` `test_v2`, `0.8225` `golden` | **0.00%** (all 6 holdouts) | `37.4 ms` 256-tok P50 Python CPU; `451.4 ms` warm WASM load and `26.6 ms` warm WASM inference in `chunk-reader v0.5.0` |
| **GPU and WebGPU (monolingual max accuracy)** | `mmBERT-small v3` FP16 | 269.18 MB (FP16 ONNX) | **`0.8408` `test_v3` / `0.8599` `test_v2` / `0.8257` `golden`** | **0.00%** (`896` recs) | Mixed-precision FP16 (`ort_transformers_fp16`). Never ship INT8 for ModernBERT. |
| **Server CPU FP32 (optional)** | `XLM-R-base v3 Pruned 45k` FP32 | 458.09 MB (FP32 ONNX) | `0.8406` `test_v3` / `0.8617` `test_v2` / `0.8321` `golden` | **0.00%** (`896` recs) | Use only when RAM and latency are unconstrained. Avoid its `115.29 MB` INT8 variant. |

In production, [Chunk Reader](https://github.com/duzui300/chunk-reader) (`v0.5.0`) downloads and runs `v4/minilm_v4_pruned45k` (`39.37 MiB`) directly inside Chrome/Edge via `onnxruntime-web` WASM with zero Python setup, and optionally connects to `scripts/run_server.py` over localhost (`http://127.0.0.1:8765`, `GET /health` and `POST /chunk`). When ONNX is stopped, the extension falls back to its built-in offline rule engine.

## Known limitations and future work

1. **Chinese `level_1` ceiling (improved in v4, still tightest monolingual `L1`).** `MiniLM v4 Pruned 45k` INT8 lifted Chinese `test_v3` `level_1` F1 from `0.6816` (v3) to `0.6916` (`+0.0100`) and unlabeled F1 from `0.8812` to `0.8892` (`+0.0080`), while reaching `0.7592` `level_1` F1 and `0.8141` Macro-F1 on `test_v4` (`zh`, `n=50`). Even with that gain, monolingual Chinese `level_1` vs `level_2` distinction remains the lowest across the 9 languages (`mmBERT-small v3` FP16 remains `0.7097` on `test_v3`), matching the v3 blind dual-teacher audit where Chinese exact agreement (`0.6957`) trailed every language except Portuguese (`0.6728`).
2. **Residual script-switch false positives (`raw_argmax SSFPR = 9.84%`) and coordinated verb pairs.** Phase 4 cut raw neural `SSFPR` nearly 40% (`16.11%` down to `9.84%`, `44 / 447`), and `dp:standard` keeps `SSFPR` at `3.80%` (`17 / 447`) with `83.33%` script-switch recall. Dense `CJK/Hangul <-> Latin` verb-adjacent transitions (such as `现代版transformer ¦ 于2017年` and `git gc ¦ 来`) and rare tight coordinated verb pairs (`adapted | and modified`) still leave headroom for future hard-negative mining.
3. **45k pruned vocabulary `<unk>` tradeoff on rare CJK characters.** Re-pruning over `train_v4` and `val_v3_v4` kept `probe_v4` `<unk>` at `0.055%` (`5 / 9,156`, `0.00%` on `modern_prose`), while `test_v3` `<unk>` rose slightly from `0.009%` (`4 / 46,159`) in v3 to `0.158%` (`74 / 46,959`) in v4 as English modern-prose pieces took more slots under the fixed `45,000`-token cap. A language-floored 48k to 50k cap is a cheap future fix (`< 2 MiB`).
4. **Tier 2 human golden benchmark expansion.** The locked monolingual human-reviewed golden set (`phase1/tier1_seed_golden.jsonl`) covers `20` paragraphs across four Tier 1 languages (`en`, `es`, `ja`, `zh`), complemented by the blind 88-item Phase 4 mixed and modern-prose Golden Probe (`data/probe_v4_mixed.jsonl`). Adding a native-speaker monolingual golden benchmark for the five Tier 2 languages (`de`, `fr`, `it`, `ko`, `pt`) will reduce reliance on teacher-labeled held-out tests for those languages.
5. **Japanese multi-character particle-verb subword straddling.** Japanese still has `5.54%` token straddling on `test_v3` because SentencePiece fuses adjacent morphemes without punctuation. Testing morphological pre-splitting or a Japanese-enriched subword vocabulary could raise the Japanese token-boundary ceiling.
6. **Quantization-aware training (QAT).** Post-training dynamic INT8 remains highly stable on `MiniLM v4 Pruned 45k` (`-0.0035` on `test_v3`, `+0.0031` on `test_v4`, and `+0.0027` on `golden` relative to pruned FP32), whereas dynamic INT8 cost `XLM-R-base v3` `-0.0116` Macro-F1 on `test_v3`. QAT is the clearest path if a future CPU release targets higher INT8 accuracy from a larger backbone.
7. **Optional WebGPU FP16 tier.** Client-side WebAssembly inference for `minilm_v4_pruned45k` (`39.37 MiB`) is shipped in `chunk-reader v0.5.0`. A v4-trained `mmBERT-small` WebGPU FP16 tier (`~269 MB`) remains an optional future desktop GPU upgrade for users who prioritize maximum accuracy over bundle size.
