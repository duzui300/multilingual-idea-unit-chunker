# v1 training evaluation report and engineering lessons

This report documents the v1 end-to-end training experiments, dual-backbone comparison, and engineering findings for the 9-language reading idea-unit chunker (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`). Every reported number comes directly from the saved artifacts in `outputs/`: `dual_teacher_audit_90.json`, `dataset_summary.json`, `smoke_parity.json`, `minilm_v1/eval_report.json`, `mmbert_v1/eval_report.json`, and `live_onnx_verify.json`.

## 1. Executive summary and deployment winner

**The v1 CPU deployment winner is `microsoft/Multilingual-MiniLM-L12-H384` with dynamic INT8 quantization.**

- **Model size and CPU latency.** `outputs/minilm_v1/model_int8.onnx` is `112.63 MB`, down from `448.47 MB` in FP32 (`3.982x` compression), and loads on CPU in `175.85 ms`. Under single-process `CPUExecutionProvider` (10 warmup runs and 50 timed runs), median latency is `13.53 ms` (P95 `13.98 ms`) at 256 tokens and `30.43 ms` (P95 `32.63 ms`) at 512 tokens.
- **Accuracy retention after quantization.** On the 113-paragraph 9-language test set, calibrated PyTorch `MiniLM` achieves `0.8337` Macro-F1 and ONNX FP32 achieves `0.8335` (`-0.0002` delta, `1.0` argmax match rate across 16 validation probes). Dynamic INT8 scores `0.8232` Macro-F1 under padded batch-16 evaluation (`-0.0103` vs FP32, `3.54%` hard violation rate). On the unpadded single-item `OnnxChunker` production path, INT8 reaches `0.8266` Macro-F1 (`-0.0070` vs FP32), `0.8697` unlabeled F1, and `2.65%` hard violation rate.
- **Role of `jhu-clsp/mmBERT-small` and its INT8 failure.** In PyTorch and FP32, `mmBERT-small` scores higher on validation (`0.8520` vs `0.8394` Macro-F1), has a lower test hard violation rate (`0.89%` with 1 `ORPHAN_BOUND_PARTICLE` vs `2.65%` for MiniLM), scores higher on the 20-item human golden set (`0.8325` vs `0.8191`), and drops less on the comma-stripped counterfactual test (`-0.0702` vs `-0.1175`). However, default dynamic INT8 drops `mmBERT-small` Macro-F1 to `0.6488` (`-0.1808` vs FP32) and pushes its hard violation rate to `66.37%` (75 sentence-end boundaries misclassified as `level_1`). Per-channel dynamic weight quantization (`per_channel=True`, `135.49 MB`) only recovers Macro-F1 to `0.7316` with a `48.67%` hard violation rate. For this reason, v1 CPU INT8 deployment uses `Multilingual-MiniLM-L12-H384`.

## 2. Dataset pipeline and 9-language dual-teacher calibration

### 2.1 Corpus collection and Teacher B annotation

1. **Wikipedia corpus fetch.** `scripts/fetch_corpus.py` collects `2,250` paragraphs (`250` per language) across `392` distinct Wikipedia articles (`42` to `45` articles per language) with zero overlap against the 20 Tier 1 golden seed articles.
2. **Tier 1 seed calibration.** Before batch annotation, we tested Teacher B (an OpenAI-compatible DeepSeek V4.1 Flash endpoint) on the 20 human-reviewed seed paragraphs in `phase1/tier1_seed_golden.jsonl` (`5` each for `en`, `es`, `ja`, `zh`). Teacher B achieved `20/20` valid outputs, `0.8834` unlabeled boundary F1, and `0.8161` exact level F1.
3. **1,350-paragraph batch annotation.** We sampled `1,350` paragraphs (`150` per language, balanced across articles) and annotated them with Teacher B. Strict lossless text restoration and structural validation accepted `1,337 / 1,350` paragraphs (`99.04%` pass rate, with `1,255` accepted on the first try and `95` retried).
4. **Validation failures.** The `13` rejected paragraphs came from `de` (8), `en` (3), `it` (1), and `ja` (1). Five languages (`es`, `fr`, `ko`, `pt`, `zh`) passed `150/150`. Failure causes were `1` text alteration (`TEXT_ALTERED`), `9` stranded opening punctuation marks (`STRANDED_OPENING_PUNCT`), and `6` mid-word splits (`MID_WORD_SPLIT`).

### 2.2 Dual-teacher blind audit across 9 languages

Teacher A (Gemini Helium) independently annotated a 90-paragraph blind audit set (`10` paragraphs per language, `data/helium_audit_90.jsonl`). All `90/90` outputs passed validation with zero warnings.

Intersecting Teacher A with the `1,337` valid Teacher B records yielded `89` matched paragraphs (`it-0098` failed Teacher B validation because the source Wikipedia text lacked a space after a period, `vegetazione.Deserto`).

| Language | Matched | Unlabeled P | Unlabeled R | Unlabeled F1 | Exact P | Exact R | Exact F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 10 | 0.8433 | 0.9040 | 0.8726 | 0.7910 | 0.8480 | 0.8185 |
| `en` | 10 | 0.7813 | 0.9346 | 0.8511 | 0.7344 | 0.8785 | 0.8000 |
| `es` | 10 | 0.8467 | 0.8759 | 0.8610 | 0.8000 | 0.8276 | 0.8136 |
| `fr` | 10 | 0.8553 | 0.9028 | 0.8784 | 0.7500 | 0.7917 | 0.7703 |
| `it` | 9 | 0.8511 | 0.8889 | 0.8696 | 0.7021 | 0.7333 | 0.7174 |
| `ja` | 10 | 0.7124 | 0.9646 | 0.8195 | 0.6144 | 0.8319 | 0.7068 |
| `ko` | 10 | 0.7986 | 0.8984 | 0.8456 | 0.6875 | 0.7734 | 0.7279 |
| `pt` | 10 | 0.8170 | 0.8446 | 0.8306 | 0.7059 | 0.7297 | 0.7176 |
| `zh` | 10 | 0.8250 | 0.9252 | 0.8722 | 0.6833 | 0.7664 | 0.7225 |
| **All 9 languages** | **89** | **0.8141** | **0.9010** | **0.8554** | **0.7184** | **0.7951** | **0.7548** |

Two baselines follow from this audit. First, inter-teacher agreement on whether to place a break is `0.8554` unlabeled F1, and both student models exceed that mark on the held-out test set (`0.8743` and `0.8745`), which shows that they learned Teacher B's boundary distribution well. Second, cross-teacher agreement on `level_1` vs `level_2` is lower on `ja`, `it`, `pt`, and `zh` (exact F1 between `0.7068` and `0.7225`), which aligns with lower student `level_1` scores on `it` and `zh`.

### 2.3 Zero-leakage `doc_id` splits, packing, and augmentation

`scripts/prepare_dataset.py` performs an 80 / 10 / 10 split grouped by Wikipedia article `doc_id` (`seed=42`) and asserts empty `doc_id` intersections across all three splits.

- **Raw splits.** Train has `1,116` paragraphs (`319` articles), Val has `108` paragraphs (`36` articles), and Test has `113` paragraphs (`36` articles).
- **Same-document packing.** Train-only packing concatenates `1` to `3` paragraphs from the same article (`max_chars=1100`, `single_item_prob=0.35`). Deduplication and union with single paragraphs adds `231` packed records, bringing Train to `1,347` records.
- **Comma-drop augmentation.** Train-only augmentation removes commas with `record_prob=0.15` and `comma_drop_prob=0.5`. Any augmented record that fails `validate_record` reverts to the original record.
- **Final corpus statistics.** Validation failure counts after packing and augmentation are `0` on Train, `0` on Val, and `0` on Test. Train contains `24,142` chunks and `22,795` breaks (mean `21.16` chars and `3.33` words; P95 `42.0` chars and `6.0` words). Of all training breaks, `68.54%` (`15,623`) are `level_1` and `31.46%` (`7,172`) are `level_2`. Non-sentence-ending punctuation accounts for `58.55%` of all `level_2` breaks.

## 3. Linux CPU smoke parity validation

Before GPU training, both backbones ran through `scripts/colab_smoke_parity.py` on a Colab Linux CPU runtime (`python 3.13.18`, `torch 2.14.1+cpu`, `transformers 5.24.1`, `onnxruntime 1.32.0`). The check covers 10 marked probes across all 9 languages plus astral-plane characters (`😀` U+1F600 and `𠀀` U+20000), a 512-token forward pass, and opset 17 ONNX FP32 export via `legacy_torchscript`.

- **`microsoft/Multilingual-MiniLM-L12-H384`.** All 10 tokenizer probes passed exact roundtrip, leading-space, and astral-offset checks. Exported FP32 ONNX size was `448.44 MB`. Worst PyTorch vs ONNX Runtime max absolute logit difference was `2.8e-7` at 512 tokens, with `1.0` argmax match rate.
- **`jhu-clsp/mmBERT-small`.** All 10 tokenizer probes passed. Exported FP32 ONNX size was `537.05 MB`. Worst PyTorch vs ONNX Runtime max absolute logit difference was `2.57e-4` at 512 tokens, with `1.0` argmax match rate.

## 4. Head-to-head comparison: MiniLM vs mmBERT-small

Both models trained on the identical splits (`data/train.jsonl`, `data/val.jsonl`, `data/test.jsonl`) with `max_length=512`, `6` epochs, effective batch size `32`, `weight_decay=0.01`, `warmup_ratio=0.1`, `class_weights=[1.0, 2.5, 3.5]`, `seed=42`, and BF16 precision on an `NVIDIA GeForce RTX 5070 Laptop GPU`.

### 4.1 Training and PyTorch evaluation summary

| Metric | `Multilingual-MiniLM-L12-H384` | `jhu-clsp/mmBERT-small` | Notes |
| :--- | ---: | ---: | :--- |
| Learning rate and micro-batch x accum | `4e-5`, `8 x 4` | `5e-5`, `4 x 8` | Same effective batch size (32) |
| Best epoch / train time / total time | Epoch 4 / `331.35 s` / `403.08 s` | Epoch 2 / `142.34 s` / `185.17 s` | mmBERT val loss rose after epoch 2 |
| Calibrated `label_biases` (val gain) | `[0.0, -0.25, -1.0]` (`+0.0062`) | `[0.0, -0.25, -0.4]` (`+0.0019`) | Tuned on Val, reused on Test |
| Val tuned Macro-F1 / hard violations | `0.8394` / `1.85%` | **`0.8520`** / **`0.93%`** | `n=108` |
| Test raw Macro-F1 / hard violations | `0.8323` / `2.65%` | `0.8297` / **`0.89%`** | Uncalibrated, `n=113` |
| Test tuned Unlabeled F1 | `0.8743` | **`0.8745`** | Effectively tied |
| Test tuned Exact F1 | **`0.8107`** | `0.8100` | Effectively tied |
| Test tuned L1 F1 / L2 F1 | **`0.7781`** / `0.8893` | `0.7749` / **`0.8896`** | Macro-F1 `0.8337` vs `0.8322` |
| Test tuned hard violations | `2.65%` (4 items on 3 records) | **`0.89%`** (1 item) | mmBERT had 1 `ORPHAN_BOUND_PARTICLE` |
| Golden 20 Macro-F1 / hard violations | `0.8191` / **`0.00%`** | **`0.8325`** / `5.00%` | mmBERT had 1 `zh` particle error |
| Comma-stripped test Macro-F1 | `0.8337` to `0.7162` | `0.8322` to **`0.7621`** | `584` commas removed across `113` items |
| Comma-stripped delta / hard violations | `-0.1175` / `4.42%` | **`-0.0702`** / **`1.77%`** | mmBERT relies less on comma cues |

### 4.2 Per-language test results (PyTorch tuned, `n=113`)

| Lang | `n` | MiniLM Unlab | MiniLM L1 | MiniLM L2 | MiniLM Macro | MiniLM Viol | mmBERT Unlab | mmBERT L1 | mmBERT L2 | mmBERT Macro | mmBERT Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 10 | 0.9109 | 0.8411 | 0.9213 | **0.8812** | 0.00% | **0.9158** | 0.8235 | 0.8817 | 0.8526 | 0.00% |
| `en` | 14 | **0.8766** | 0.7778 | 0.8594 | 0.8186 | 7.14% | 0.8744 | 0.7713 | 0.9051 | **0.8382** | **0.00%** |
| `es` | 10 | 0.8611 | 0.7757 | 0.8919 | 0.8338 | 0.00% | **0.8708** | 0.7795 | 0.8947 | **0.8371** | 0.00% |
| `fr` | 16 | **0.9083** | 0.8299 | 0.8571 | **0.8435** | 0.00% | 0.8956 | 0.8076 | 0.8596 | 0.8336 | 0.00% |
| `it` | 13 | **0.8708** | 0.7092 | 0.7429 | 0.7260 | 7.69% | 0.8638 | 0.7296 | 0.8036 | **0.7666** | **0.00%** |
| `ja` | 7 | 0.8652 | 0.7970 | 0.9333 | 0.8652 | 0.00% | **0.8804** | 0.8252 | 0.9268 | **0.8760** | 0.00% |
| `ko` | 15 | 0.8277 | 0.7362 | 0.9313 | **0.8338** | 0.00% | **0.8283** | 0.7337 | 0.9219 | 0.8278 | 0.00% |
| `pt` | 12 | **0.8750** | 0.8239 | 0.9398 | **0.8818** | 0.00% | 0.8675 | 0.8040 | 0.9048 | 0.8544 | 0.00% |
| `zh` | 16 | 0.8772 | 0.7035 | 0.9300 | **0.8168** | 6.25% | **0.8912** | 0.7150 | 0.9119 | 0.8135 | 6.25% |

### 4.3 Tier 1 20-item human golden set (`phase1/tier1_seed_golden.jsonl`)

| Lang | `n` | MiniLM Unlab | MiniLM Macro | MiniLM Viol | mmBERT Unlab | mmBERT Macro | mmBERT Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 5 | 0.8276 | 0.8451 | 0.00% | **0.8788** | **0.8590** | 0.00% |
| `es` | 5 | 0.8547 | 0.8126 | 0.00% | **0.8772** | **0.8483** | 0.00% |
| `ja` | 5 | **0.7895** | 0.8119 | 0.00% | 0.7719 | **0.8452** | 0.00% |
| `zh` | 5 | **0.8247** | **0.7848** | **0.00%** | 0.7527 | 0.7392 | 20.00% |
| **Total** | **20** | `0.8245` | `0.8191` | **`0.00%`** | **`0.8256`** | **`0.8325`** | `5.00%` |

### 4.4 ONNX export, quantization collapse analysis, and CPU latency

Both trained checkpoints were exported to opset 17 ONNX FP32 using `legacy_torchscript` and quantized with `onnxruntime.quantization.quantize_dynamic`. All latency timings use single-process `CPUExecutionProvider` with 10 warmup runs and 50 timed runs per sequence length.

| Model and format | Size (MB) | Load (ms) | `seq=256` P50 / P95 (ms) | `seq=512` P50 / P95 (ms) | Test Macro-F1 | Delta vs FP32 | Hard viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM ONNX FP32 | 448.47 | 531.21 | 24.82 / 25.49 | 46.87 / 48.60 | 0.8335 | 0.0000 | 2.65% |
| MiniLM ONNX INT8 (batch 16 eval) | 112.63 | 175.85 | 13.53 / 13.98 | 30.43 / 32.63 | 0.8232 | -0.0103 | 3.54% |
| **MiniLM INT8 (`OnnxChunker` single-item)** | **112.63** | **175.85** | **13.53 / 13.98** | **30.43 / 32.63** | **0.8266** | **-0.0070** | **2.65%** |
| mmBERT ONNX FP32 | 537.05 | 750.54 | 53.97 / 58.07 | 98.57 / 103.08 | 0.8296 | 0.0000 | 0.89% |
| mmBERT ONNX INT8 (default dynamic) | 135.05 | 339.12 | 40.09 / 42.70 | 73.74 / 77.50 | 0.6488 | -0.1808 | 66.37% |
| mmBERT ONNX INT8 (`per_channel=True`) | 135.49 | Not timed | Not timed | Not timed | 0.7316 | -0.0980 | 48.67% |

Three measurement details explain the numbers above:

- **Why MiniLM INT8 gains `+0.0034` Macro-F1 in `OnnxChunker`.** `predict_logits_onnx` in `scripts/train_and_eval.py` evaluates in padded batches of 16, so dynamic activation quantization computes one scale factor across mixed lengths and pad tokens. `OnnxChunker` in `src/chunker/inference.py` runs unpadded single-item requests (`batch_size=1`), which removes cross-sample scale distortion and raises Macro-F1 from `0.8232` to `0.8266` while dropping hard violations from `3.54%` to `2.65%`.
- **Why `mmBERT-small` collapses under dynamic INT8.** Default dynamic INT8 drops `mmBERT-small` `level_2` F1 from `0.8869` (FP32) to `0.6439` and produces `75` `SENTENCE_END_LEVEL_1` violations across `113` test paragraphs. Switching weights to per-channel quantization (`per_channel=True`) recovers only `0.0828` Macro-F1 (`0.7316`, `48.67%` hard violation rate). Because per-channel weight scaling fails to restore accuracy, the primary bottleneck is dynamic activation quantization rather than weight quantization. Our working hypothesis (unverified by activation histograms) is that ModernBERT's 22 narrow layers with `GeGLU` gating and Pre-Norm residuals produce large activation outliers, so whole-tensor dynamic activation quantization compresses normal activation resolution and suppresses `level_2` logits below `level_1`.
- **Post-training FP32 parity and runtime verification.** Across 16 validation samples, PyTorch vs ONNX FP32 max absolute logit difference is `1.311e-5` (mean `3.1e-7`) for MiniLM and `6.342e-5` (mean `2.62e-6`) for mmBERT, with `1.0` argmax match rate for both. `scripts/verify_onnx_live.py` verified `OnnxChunker` UTF-16 spans on `en` (with surrogate-pair emoji `😀`), `ja`, `zh`, and `ko`, and confirmed that a `4,089`-character English passage segments into `152` sliding-window chunks ending at exact UTF-16 offset `4089`. Both Windows eval reports record `peak_rss_mb: null` because `_get_peak_rss_mb()` requires POSIX `resource` or `psutil`, and `psutil` was not installed in the training environment.

## 5. Engineering lessons learned

### 5.1 Standard library `urllib` triggered upstream HTTP 403

Calling the OpenAI-compatible annotation gateway with Python `urllib` returned HTTP 403 (Cloudflare Error 1010) because the default `Python-urllib` user-agent header was blocked and `urllib` inherited system proxy variables. Switching `src/chunker/teacher_b.py` to the `openai` SDK with an explicit `httpx.Client(trust_env=False, timeout=timeout)` resolved the block on the first request.

### 5.2 Gateway silently ignored `reasoning_effort=none`

Every Teacher B request sent `extra_body={"reasoning": {"effort": "none"}}` and returned HTTP 200, yet the `1,350`-paragraph run consumed `1,056,795` prompt tokens and `2,311,590` completion tokens (`3,368,385` total). The endpoint ignored the parameter and emitted hidden reasoning tokens averaging `1,712` completion tokens per paragraph (`2.19x` the input token count). Before any large distillation run, run a 20-item probe and check `usage.completion_tokens / len(text)` directly instead of trusting a silent 200 status.

### 5.3 `transformers 5.x` failed to load the legacy 2020 MiniLM tokenizer

Under `transformers 5.24.1`, `AutoTokenizer.from_pretrained("microsoft/Multilingual-MiniLM-L12-H384")` failed to build a fast tokenizer from the repository's legacy `sentencepiece.bpe.model` file because no `tokenizer.json` exists in that 2020 checkpoint. `Multilingual-MiniLM-L12-H384` shares the 250k XLM-RoBERTa vocabulary, so `scripts/colab_smoke_parity.py` and `scripts/train_and_eval.py` load `FacebookAI/xlm-roberta-base` (`use_fast=True`) and save a standalone `tokenizer.json` into the model output folder. All 10 multilingual and astral-character offset probes passed, and `OnnxChunker` loads `tokenizer.json` via `tokenizers` with no `transformers` dependency at serving time.

### 5.4 `transformers 5.x` online kernel downloads caused HTTP 429

Loading `jhu-clsp/mmBERT-small` in `transformers 5.x` triggered automatic Hub downloads for community kernels, resulting in HTTP 429 rate limits and untrusted-code errors. Passing `use_kernels=False` when loading the model in `scripts/train_and_eval.py` eliminated the external fetches and kept execution deterministic.

### 5.5 Jupyter `-f kernel.json` polluted `sys.argv` in Colab execution

Running `argparse` scripts directly inside a Jupyter kernel context failed because Jupyter injected `-f <connection_file>.json` into `sys.argv`. Invoking scripts in a clean `python <script.py> ...` subprocess isolated CLI arguments cleanly.

### 5.6 Compute fallback when remote GPU quota was occupied

An existing remote Colab T4 instance occupied the account GPU quota during the run and could not be terminated without disrupting external work, blocking new L4/T4/A100 allocations. We ran Linux ONNX parity checks on Colab CPU and executed both BF16 training runs locally on an `NVIDIA GeForce RTX 5070 Laptop GPU` (8 GB VRAM), completing both end-to-end training and export pipelines in under 10 minutes total (`403.08 s` for MiniLM and `185.17 s` for mmBERT).

## 6. Limitations and v2 roadmap

1. **Corpus size and domain breadth.** v1 trained on `1,337` Wikipedia paragraphs (`1,347` records after packing), all expository encyclopedia prose. v2 should expand 5x to 10x after confirming disabled reasoning tokens on the teacher endpoint, adding news, dialogue, and technical articles while targeting weaker test languages (`it` at `0.7260` / `0.7666` Macro-F1 and `zh` `level_1` at `0.7035` / `0.7150`).
2. **Tier 2 human golden set.** The current 20-item human golden set covers only Tier 1 languages (`en`, `es`, `ja`, `zh`). v2 should review and lock a 50-paragraph golden set across the five Tier 2 languages (`fr`, `ko`, `de`, `it`, `pt`).
3. **Static QDQ INT8 or FP16 for `mmBERT-small`.** Because `mmBERT-small` leads in FP32 violation rate (`0.89%`) and comma-drop robustness (`-0.0702`), v2 should test static QDQ INT8 with calibrated activation ranges (keeping sensitive `GeGLU` and classifier head layers in FP32) and evaluate FP16 artifacts for local GPU or WebGPU runtimes.
4. **Sliding-window seam evaluation.** `scripts/verify_onnx_live.py` verified structural integrity and UTF-16 offset alignment on a `4,089`-character passage (`152` chunks), but v1 does not yet measure boundary F1 specifically across window seams against gold labels. v2 should add a labeled long-document seam benchmark.
5. **Peak RSS and HTTP server concurrency benchmarks.** Install `psutil` and benchmark peak RSS memory, concurrent request throughput, and end-to-end HTTP latency on the `ThreadingHTTPServer` in `src/chunker/server.py` on both Windows and Linux.
