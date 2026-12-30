# v3 evaluation report and hill-climbing study

This report documents the Phase 3 (v3) evaluation of the 9-language reading idea-unit chunker (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`). Phase 3 expands the corpus with 100% non-Wikipedia prose across five registers, eliminates argmax structural violations across every held-out benchmark, evaluates a controlled hill-climbing ladder through gated knowledge distillation, and verifies both the `39.37 MB` CPU deployment bundle and the `269.18 MB` GPU FP16 milestone. Every metric in this document comes from saved JSON artifacts in `outputs/`: `dataset_v3_summary.json`, `dual_teacher_audit_v3_90.json`, `minilm_v3_label/eval_report.json`, `minilm_v3_ignore/eval_report.json`, `xlmr_v3_teacher/eval_report.json`, `minilm_v3_kd/eval_report.json`, `minilm_v3_pruned45k/prune_report.json`, `minilm_v3_pruned45k/seam_report.json`, `minilm_v3_pruned45k/local_bench.json`, `xlmr_v3_pruned45k/prune_report.json`, `mmbert_v3/eval_report.json`, and `mmbert_v3/fp16_report.json`.

## 1. Executive summary and three-phase progression

Phase 3 delivers two verified production artifacts with `0.00%` hard structural violations across every held-out split.

- **CPU and browser deployment winner (`outputs/minilm_v3_pruned45k`).** Distilling `FacebookAI/xlm-roberta-base` (278M parameters) into `microsoft/Multilingual-MiniLM-L12-H384` (118M parameters), pruning the shared XLM-RoBERTa vocabulary from `250,002` to `45,000` tokens (-82.0%), and quantizing to dynamic INT8 produces a `37.62 MB` ONNX model (`39.37 MB` combined with the `1.75 MB` `tokenizer.json`). On a local Windows laptop CPU (`local_bench.json`), `OnnxChunker` loads in `348.66 ms`, peaks at `228.05 MB` RSS, runs 256-token inference in `35.23 ms` P50 (`52.02 ms` P95), and achieves `0.00%` hard violations across all `1,009` held-out test records (`test_v3`, `test_v2`, `test_v1`, and `golden`). On the 100% non-Wikipedia `test_v3` benchmark (`n=481`), this `37.62 MB` distilled INT8 model (`0.8299` Macro-F1) beats the `115.29 MB` pruned `XLM-R-base` INT8 model (`0.8290` Macro-F1) at one third of the weight size and `2.78x` faster 256-token CPU speed. On `test.jsonl` (v1, `n=113`), it reaches `0.8578` Macro-F1 (`+0.0346` over v1 INT8 and `+0.0176` over v2 pruned INT8).
- **GPU and WebGPU accuracy winner (`outputs/mmbert_v3`).** `jhu-clsp/mmBERT-small` v3 converted to mixed-precision FP16 ONNX (`269.18 MB`, half of the `537.05 MB` FP32 export) leads every v3 deployment artifact on `test_v3` (`0.8408` Macro-F1, `0.8867` unlabeled F1), `test_v2` (`0.8599` Macro-F1, `+0.0117` over `mmBERT-small` v2 FP16), and Tier 1 `golden` (`0.8257` Macro-F1), with `0.00%` hard violations across all three splits.

### 1.1 Progression across Phase 1 (v1), Phase 2 (v2), and Phase 3 (v3)

The table below tracks the default CPU deployment model (`MiniLM` INT8) across all three phases alongside the Phase 3 GPU FP16 milestone. In Phase 3, `prune_report.json` evaluates batched ONNX INT8 on Linux Colab (`batch_size=32`), while `local_bench.json` evaluates live batch-size-1 `OnnxChunker` inference on a local Windows laptop CPU (`test_v3` `0.8295`, `test_v2` `0.8374`, `test_v1` `0.8578`, `golden` `0.8031`). Both measurements report `0.00%` hard violations.

| Metric | MiniLM v1 (250k INT8) | MiniLM v2 Pruned 45k (INT8) | MiniLM v3 KD Pruned 45k (INT8) | mmBERT-small v3 (FP16) |
| :--- | ---: | ---: | ---: | ---: |
| Train records (`n`) | 1,347 | 6,692 | 13,266 | 13,266 |
| Non-Wikipedia share in train | 0.00% | 45.42% | 71.94% | 71.94% |
| `test_v3` Macro-F1 (`n=481`, 5-register) | Not eval | Not eval | 0.8299 (`0.8295` BS=1) | **0.8408** |
| `test_v2` Macro-F1 (`n=395`, multi-domain) | Not eval | 0.8344 | 0.8405 (`0.8374` BS=1) | **0.8599** |
| `test_v1` Macro-F1 (`n=113`, Wikipedia) | 0.8232 | 0.8402 | **0.8578** (BS=1) | Not eval |
| Tier 1 `golden` Macro-F1 (`n=20`) | 0.8191 (PyTorch) | 0.8140 | 0.7968 (`0.8031` BS=1) | **0.8257** |
| Hard violation rate (held-out tests) | 3.54% (`test_v1`) | 3.54% (`test_v2`) | **0.00%** (`1,009` records) | **0.00%** (`896` records) |
| Long-doc seam hard violation rate | Not eval | 9.52% (`42` docs) | **0.00%** (`58` docs) | Not eval |
| ONNX weight size (total bundle) | 112.63 MB (250k vocab) | **37.62 MB** (`39.37 MB`) | **37.62 MB** (`39.37 MB`) | 269.18 MB (FP16) |
| Local CPU 256 / 512 P50 latency | 13.53 / 30.43 ms (raw ORT) | 32.45 / 115.14 ms (`OnnxChunker`) | 35.23 / 120.94 ms (`OnnxChunker`) | GPU or WebGPU target |
| Local standalone peak RSS | Not measured | 264.28 MB (`seam-eval`) | **228.05 MB** (`local_bench`) | GPU or WebGPU target |

Note that v1 latency (`13.53 ms / 30.43 ms`) ran raw `onnxruntime` sessions in `eval_report.json`, whereas v2 (`32.45 ms / 115.14 ms`) and v3 (`35.23 ms / 120.94 ms`) timed end-to-end `OnnxChunker` passes on the same Windows laptop CPU (`local_bench.json`).

## 2. Five-register non-Wikipedia corpus scaling and dual-teacher audit

### 2.1 Corpus collection and Teacher B annotation

Phase 2 relied on `44.26%` non-lead Wikipedia in its new raw corpus. Phase 3 eliminates Wikipedia from new collection entirely via `scripts/fetch_corpus_v3.py`, gathering `6,300` fresh paragraphs (`700` per language) from `1,898` distinct documents across five non-Wikipedia Wikimedia registers with strict article, title, and normalized-text exclusion against all prior splits and golden seeds.

- **Five-register composition (`100%` non-Wikipedia).** The `6,300` raw v3 paragraphs contain `1,603` `Wikisource` literary and historical prose (`25.44%`), `1,545` `Wikibooks` instructional text (`24.52%`), `1,145` `Wikinews` journalism (`18.17%`), `1,060` `Wikivoyage` travel writing (`16.83%`), and `947` `Wikiversity` academic lessons (`15.03%`).
- **Teacher B batch annotation (`98.84%` pass rate).** Running Teacher B across all `6,300` paragraphs with schema and structural validation accepted `6,227 / 6,300` records (`73` rejected).

### 2.2 Cross-register blind dual-teacher audit (`90 / 90` matched)

Teacher A (Gemini Helium) independently annotated `90` held-out five-register paragraphs (`10` per language, `data/helium_audit_v3_90.jsonl`). Every one of the `90` audit paragraphs passed Teacher B validation (`matched_count = 90`, `only_in_a = 0`, `only_in_b = 0`). Full results live in `outputs/dual_teacher_audit_v3_90.json`.

| Language | Matched | Unlabeled P | Unlabeled R | Unlabeled F1 | Exact P | Exact R | Exact F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 10 | 0.7422 | 0.9223 | 0.8225 | 0.7031 | 0.8738 | 0.7792 |
| `en` | 10 | 0.8850 | 0.9174 | 0.9009 | 0.7522 | 0.7798 | 0.7658 |
| `es` | 10 | 0.8692 | 0.8692 | 0.8692 | 0.8077 | 0.8077 | 0.8077 |
| `fr` | 10 | 0.7586 | 0.8713 | 0.8111 | 0.7155 | 0.8218 | 0.7650 |
| `it` | 10 | 0.7851 | 0.9500 | 0.8597 | 0.7107 | 0.8600 | 0.7783 |
| `ja` | 10 | 0.7824 | 0.8867 | 0.8313 | 0.7412 | 0.8400 | 0.7875 |
| `ko` | 10 | 0.7195 | 0.9077 | 0.8027 | 0.6524 | 0.8231 | 0.7279 |
| `pt` | 10 | 0.7273 | 0.9167 | 0.8111 | 0.6033 | 0.7604 | 0.6728 |
| `zh` | 10 | 0.8540 | 0.8417 | 0.8478 | 0.7007 | 0.6906 | 0.6957 |
| **All 9 languages** | **90** | **0.7892** | **0.8951** | **0.8388** | **0.7092** | **0.8043** | **0.7538** |

Cross-register inter-teacher agreement rose from `0.8188` unlabeled F1 (`0.7392` exact F1) in v2 to `0.8388` unlabeled F1 (`0.7538` exact F1) in v3 (`947` true positives, `253` Teacher B extra breaks, `111` Teacher A extra breaks; `1` exact match, `3` level-only conflicts, `86` boundary conflicts). Precision improved by `+0.0609` over v2 (`0.7283` to `0.7892`), showing tighter boundary consistency on non-Wikipedia prose.

### 2.3 Leak-free splits, packing, and boosted Chinese comma-drop augmentation

`scripts/prepare_dataset_v3.py` constructs `train_v3.jsonl`, `val_v3.jsonl`, and `test_v3.jsonl` (`outputs/dataset_v3_summary.json`, `seed=202603`) under a protected holdout guard spanning `333` canonical documents across `val.jsonl` (`108`), `test.jsonl` (`113`), `val_v2.jsonl` (`454`), `test_v2.jsonl` (`395`), and `tier1_seed_golden.jsonl` (`20`).

- **Zero-leakage verification.** All five overlap checks pass with `0` overlap: `train_vs_all_holdouts_doc_overlap = 0`, `train_vs_all_holdouts_text_overlap = 0`, `val_vs_test_v3_doc_overlap = 0`, `val_v3_vs_prior_holdouts_doc_overlap = 0`, and `test_v3_vs_prior_holdouts_doc_overlap = 0`. Validation errors are `0` across `train_v3`, `val_v3`, and `test_v3`.
- **Document-grouped v3 splits (`100%` non-Wikipedia holdouts).** The `6,227` valid v3 paragraphs split by canonical `doc_id` into `5,272` raw train paragraphs, `474` `val_v3` paragraphs (`160` distinct docs: `120` Wikisource, `115` Wikibooks, `94` Wikinews, `77` Wikivoyage, `68` Wikiversity), and `481` `test_v3` paragraphs (`139` distinct docs: `117` Wikisource, `115` Wikibooks, `88` Wikinews, `81` Wikivoyage, `80` Wikiversity).
- **Combined training pool and domain balance.** Merging leak-filtered v1 (`1,116` kept, `221` blocked), v2 (`4,505` kept, `849` blocked), and v3 (`5,272` train) produces `10,893` raw paragraphs across `3,165` documents. Same-document packing (`1` to `4` paragraphs, `max_pack_chars=1250`, `single_item_prob=0.4`) and comma-drop augmentation expand `train_v3` to `13,266` records: `3,722` Wikipedia (`28.06%`), `2,574` Wikibooks (`19.40%`), `2,296` Wikinews (`17.31%`), `2,089` Wikivoyage (`15.75%`), `1,630` Wikisource (`12.29%`), and `955` Wikiversity (`7.20%`). Non-Wikipedia text accounts for `71.94%` of `train_v3`.
- **Boosted `35%` Chinese comma-drop augmentation.** Because Chinese `level_1` boundaries had the tightest v2 ceiling (`0.6968`), `prepare_dataset_v3.py` keeps `comma_drop_rate=0.15` for eight languages (`176` to `243` accepted augmented records each) and raises `zh_comma_drop_rate=0.35` for Chinese (`500` accepted augmented records out of `501` attempted, `comma_drop_prob=0.5`).
- **Break statistics on `train_v3`.** The `13,266` training records contain `232,516` chunks and `219,250` breaks (`146,540` `level_1` at `66.84%`, `72,710` `level_2` at `33.16%`). Mean chunk length is `19.68` characters (`3.23` words) with P95 at `40.0` characters (`6.0` words). Non-sentence-ending punctuation accounts for `56.06%` of `level_2` breaks (`56.92%` on `test_v3`).

## 3. Controlled hill-climbing ladder (Rung 0 through Rung 4)

Every Phase 3 change followed a controlled, single-variable ladder on a Colab `Tesla T4` GPU in FP16 with `max_length=512`, `batch_size=16`, `grad_accum=2` (effective batch size `32`), `--drop-last-group`, `weight_decay=0.01`, `warmup_ratio=0.1`, `class_weights=[1.0, 2.5, 3.5]`, `min_b2_guard=-0.6`, and `seed=42`.

| Rung | Experiment / artifact | Format | `val_v3` Macro | `val_v3` Loss | `test_v3` Macro | `test_v2` Macro | `golden` Macro | Comma delta (`test_v3`) | Hard viol |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `minilm_v3_label` (`straddle=label`) | PyTorch | 0.8327 | 0.1659 | 0.8318 | 0.8480 | 0.8073 | -0.0583 | 0.00% |
| 2 | `minilm_v3_ignore` (`straddle=ignore`) | PyTorch | 0.8321 | 0.1650 | 0.8313 | 0.8488 | 0.8082 | -0.0561 | 0.00% |
| 3a | `xlmr_v3_teacher` (278M teacher) | PyTorch | **0.8442** | **0.1494** | **0.8411** | **0.8618** | **0.8271** | **-0.0448** | 0.00% |
| 3b | `minilm_v3_kd` (distilled 118M student) | PyTorch | 0.8331 | 0.1611 | 0.8317 | 0.8488 | 0.8097 | -0.0542 | 0.00% |
| 4a | `minilm_v3_pruned45k` (37.62 MB) | ONNX INT8 | Not eval | Not eval | 0.8299 | 0.8405 | 0.7968 | Not rerun | 0.00% |
| 4b | `xlmr_v3_pruned45k` (115.29 MB) | ONNX INT8 | Not eval | Not eval | 0.8290 | 0.8458 | 0.8175 | Not rerun | 0.00% |
| 4c | `mmbert_v3` (269.18 MB) | ONNX FP16 | 0.8400 (PT) | 0.1539 (PT) | **0.8408** | **0.8599** | **0.8257** | -0.0506 (PT) | 0.00% |

### 3.1 Rung 0: Decoding post-guards, CJK punctuation rewind, and training math fixes

Before launching v3 training runs, four structural fixes landed in `src/chunker/inference.py` and `scripts/train_and_eval.py`:

1. **Argmax hard-violation post-guards (`_apply_argmax_post_guards`).** Phase 2 models still emitted `3.54%` hard violations on `test_v2` and `9.52%` on long-document `seam-eval` under raw argmax decoding (`SENTENCE_END_LEVEL_1`, `ORPHAN_FUNCTION_WORD`, `DANGLING_ARTICLE`, `ORPHAN_BOUND_PARTICLE`, and punctuation-only chunks). Adding deterministic post-guards in `decode_token_predictions_to_breaks` promotes sentence-ending `level_1` breaks to `level_2` while preserving abbreviations, removes breaks that would leave punctuation-only chunks, and suppresses dangling articles, orphan function words, and orphan CJK bound particles. Hard violations fell from `3.54%` to `0.00%` on `test_v2` and from `9.52%` to `0.00%` on `seam-eval`, and remained `0.00%` across every v3 model and benchmark split.
2. **Fused CJK punctuation rewind (`_rewind_fused_opening_punct`).** Unigram tokenizers sometimes fuse closing punctuation and a following opening quote or bracket into a single token (for example, `。「` or `，「`). When a model predicts a break on that fused token, decoding at the token end strands the opening quote at the end of the left chunk. `_rewind_fused_opening_punct` detects fused opening punctuation inside the token span and rewinds the break offset back to the internal closing punctuation character in both argmax and DP decoding.
3. **Exact weighted gradient accumulation (`sum / W_group` with `--drop-last-group`).** Naive `loss / grad_accum` weights microbatches equally even when they contain different numbers of non-ignored tokens or when an epoch ends on an incomplete accumulation group. `scripts/train_and_eval.py` now accumulates exact weighted token sums divided by the total group token weight `W_group` and drops incomplete trailing groups when `--drop-last-group` is set.
4. **`GradScaler` scheduler step guard.** Under FP16 mixed precision, gradient overflow causes `scaler.step(optimizer)` to skip the optimizer update. Checking `scaler.get_scale()` before advancing the learning-rate scheduler prevents premature learning-rate decay when overflow steps occur.

### 3.2 Rung 1 vs Rung 2: Controlled `straddle_policy` A/B (`label` vs `ignore`)

When a gold character break lands inside a multi-character subword token rather than at its right boundary, `align_char_breaks_to_tokens` supports two behaviors: `straddle_policy="label"` assigns the break class to that straddling token, while `straddle_policy="ignore"` masks straddle-only tokens with `-100` (while preserving exact-boundary collisions). We ran a controlled 5-epoch A/B on `Multilingual-MiniLM-L12-H384` (`lr=3e-5`, `811.65 s` vs `825.15 s` train time on T4).

- **Overall comparison.** `minilm_v3_label` edged `minilm_v3_ignore` on both primary `val_v3` Macro-F1 (`0.8327` vs `0.8321`, `+0.0006`) and held-out `test_v3` Macro-F1 (`0.8318` vs `0.8313`, `+0.0005`). `ignore` reached slightly lower raw `val_loss` (`0.1650` vs `0.1659`) and edged `label` on `test_v2` (`0.8488` vs `0.8480`) and `golden` (`0.8082` vs `0.8073`).
- **Why `label` beat `ignore` by `+0.0106` on Chinese while `ignore` helped Japanese (`+0.0031`).** On `test_v3`, `label` outperformed `ignore` on `zh` by `+0.0106` (`0.7965` vs `0.7859`), whereas `ignore` outperformed `label` on `ja` by `+0.0031` (`0.8446` vs `0.8414`) and on `ko` by `+0.0085` (`0.8274` vs `0.8189`). The mechanism is token structure. In Chinese, frequent straddle tokens are Type A fused closing-plus-opening punctuation tokens (such as `。“` or `，「`), whose exact internal break position is recovered at decode time by `_rewind_fused_opening_punct`. Masking straddle tokens with `-100` removes training signal on those recoverable boundaries, reducing Chinese `test_v3` recall. In Japanese and Korean, straddle tokens more often fuse two adjacent morphemes without punctuation, where masking reduces label noise. Because `label` won the pre-registered `val_v3` gate and delivered a clear gain on Chinese (the hardest language in the suite), `straddle_policy="label"` advanced to Rung 3.

### 3.3 Rung 3: Gated same-tokenizer knowledge distillation (`XLM-R-base` to `MiniLM`)

Knowledge distillation required a strict prerequisite gate. A same-tokenizer teacher had to clear `>= +0.010` Macro-F1 over `minilm_v3_label` on `val_v3` before spending student distillation budget.

- **Teacher clears the gate (`+0.0115` on `val_v3`).** `FacebookAI/xlm-roberta-base` (278M parameters) shares the exact 250,002-token SentencePiece vocabulary with `Multilingual-MiniLM-L12-H384`, allowing direct token-by-token KL logit distillation without tokenizer alignment. Trained for `4` epochs (`1,562.81 s` on T4, `lr=2e-5`, `--grad-checkpointing`), `xlmr_v3_teacher` reached `best_val_loss = 0.1494` and tuned `val_v3` Macro-F1 `0.8442` (`+0.0115` over `minilm_v3_label` at `0.8327`, clearing the `>= +0.010` gate). On held-out test sets, the PyTorch teacher reached `0.8411` on `test_v3`, `0.8618` on `test_v2`, `0.8271` on `golden`, and `-0.0448` comma-stripped delta.
- **Distilled student (`minilm_v3_kd`).** Training `Multilingual-MiniLM-L12-H384` for `5` epochs (`1,260.37 s` on T4, `lr=3e-5`, `--kd-teacher-dir`, `kd_alpha=0.5`, `kd_temp=2.0`) with the frozen `xlmr_v3_teacher` improved `best_val_loss` from `0.1659` (`minilm_v3_label`) to `0.1611` (`-0.0048`) and raised tuned `val_v3` Macro-F1 to `0.8331` (`label_biases = [0.0, -0.15, -0.6]`). Among all PyTorch MiniLM v3 runs, `minilm_v3_kd` posted the highest `val_v3` (`0.8331`), highest `test_v2` (`0.8488`), highest `golden` (`0.8097`), and strongest comma-stripped robustness (`-0.0542` Macro-F1 delta across `1,954` removed commas on `435 / 481` `test_v3` records, compared with `-0.0583` for `minilm_v3_label` and `-0.0561` for `minilm_v3_ignore`).

### 3.4 Rung 4: 45k vocabulary pruning, INT8 quantization surprise, seam-eval, and `mmBERT-small` FP16

#### 45k vocabulary pruning and INT8 deployment comparison (`MiniLM KD` vs `XLM-R-base`)

Both `minilm_v3_kd` and `xlmr_v3_teacher` were pruned from `250,002` to `45,000` tokens (`-82.0%`) across `13,950` corpus paragraphs (`raw_corpus.jsonl`, `raw_corpus_v2.jsonl`, `raw_corpus_v3.jsonl`). The pruner counted `58,824` unique corpus pieces, kept `12` special tokens plus mandatory single-character pieces, and added `36,836` corpus pieces (`98.27%` occurrence coverage, `0` backfill tokens). Out-of-vocabulary `<unk>` rates remained near zero on every held-out set: `0.0087%` (`4 / 46,159`) on `test_v3`, `0.0058%` (`2 / 34,308`) on `test_v2`, and `0.1199%` (`2 / 1,668`) on `golden`.

| Deployment artifact | Size (MB) | `test_v3` FP32 | `test_v3` INT8 | INT8 delta | `test_v2` INT8 | `golden` INT8 | Colab 256 P50 (ms) | Colab 512 P50 (ms) | Hard viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MiniLM v3 KD Pruned 45k** | **37.62** | 0.8324 | **0.8299** | **-0.0025** | 0.8405 | 0.7968 | **134.07** | **387.10** | **0.00%** |
| XLM-R-base v3 Pruned 45k | 115.29 | **0.8406** | 0.8290 | -0.0116 | **0.8458** | **0.8175** | 373.07 | 873.43 | **0.00%** |

This head-to-head revealed an unexpected deployment inversion. In PyTorch and ONNX FP32, pruned `XLM-R-base v3` (`458.09 MB`) beats pruned `MiniLM v3 KD` (`148.18 MB`) on `test_v3` by `+0.0082` (`0.8406` vs `0.8324`). Under ONNX dynamic QINT8 quantization, `XLM-R-base v3` loses `-0.0116` Macro-F1 (`0.8406` down to `0.8290`, and `-0.0158` on `test_v2` from `0.8617` down to `0.8458`), while `MiniLM v3 KD` loses only `-0.0025` (`0.8324` down to `0.8299`). Consequently, the `37.62 MB` distilled `MiniLM` INT8 model beats the `115.29 MB` `XLM-R-base` INT8 model on `test_v3` (`0.8299` vs `0.8290`) while using one third of the weight memory and running `2.78x` faster at 256 tokens (`134.07 ms` vs `373.07 ms` on Colab 2-vCPU Xeon) and `2.26x` faster at 512 tokens (`387.10 ms` vs `873.43 ms`). Both ONNX exports produced `0` non-finite logits across every test and golden record.

#### Long-document sliding-window seam evaluation (`58` docs, `78` seams)

Running `scripts/phase2_quant_and_prune.py seam-eval` on `minilm_v3_pruned45k/model_int8.onnx` assembled `58` multi-paragraph documents from `test_v3.jsonl` across all 9 languages (`700` to `894` tokens, median `749.5`, `0` cycled docs, `window=512`, `stride=256`, `margin=64`, `78` seams, `1,494` gold seam breaks, `1,638` predicted seam breaks; `outputs/minilm_v3_pruned45k/seam_report.json`).

- **Overall, interior, and seam-zone metrics.** Full-document Macro-F1 is `0.8375` (`0.8840` unlabeled F1). Window interiors score `0.8413` Macro-F1 (`0.8846` unlabeled F1). Tokens within `+-64` tokens of the `78` stitch seams score `0.8247` Macro-F1 (`0.8819` unlabeled F1, `0.7671` L1 F1, `0.8824` L2 F1), a `-0.0165` Macro-F1 (`-0.0027` unlabeled F1) gap relative to window interiors.
- **Zero hard violations and low memory.** Hard violation rate across all `58` long documents dropped from `9.52%` in v2 to `0.00%` across all 9 languages. Standalone process peak RSS was `266.14 MB` (`20.13 s` total elapsed).

| Lang | Docs | Seam Unlab F1 | Seam L1 F1 | Seam L2 F1 | Seam Macro-F1 | Seam Hard Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 7 | 0.8652 | 0.7611 | 0.8923 | 0.8267 | 0.00% |
| `en` | 6 | 0.8750 | 0.7568 | 0.8480 | 0.8024 | 0.00% |
| `es` | 5 | 0.8835 | 0.7738 | 0.8889 | 0.8313 | 0.00% |
| `fr` | 7 | 0.9120 | **0.8533** | **0.9462** | **0.8998** | 0.00% |
| `it` | 6 | 0.8916 | 0.7805 | 0.8983 | 0.8394 | 0.00% |
| `ja` | 7 | 0.8769 | 0.7849 | 0.9280 | 0.8565 | 0.00% |
| `ko` | 8 | 0.8553 | 0.7112 | 0.8108 | 0.7610 | 0.00% |
| `pt` | 5 | **0.9346** | 0.8532 | 0.8636 | 0.8584 | 0.00% |
| `zh` | 7 | 0.8632 | 0.6040 | 0.8889 | 0.7465 | 0.00% |
| **All 9** | **58** | **`0.8819`** | **`0.7671`** | **`0.8824`** | **`0.8247`** | **`0.00%`** |

#### Local Windows laptop CPU and 3-tier neural DP benchmark

`outputs/minilm_v3_pruned45k/local_bench.json` benchmarks `OnnxChunker` on a local Windows laptop CPU with `minilm_v3_pruned45k/model_int8.onnx`:

- **Runtime footprint.** Load time is `348.66 ms` and peak RSS is `228.05 MB`. Median latency is `35.23 ms` (P95 `52.02 ms`) at 256 tokens and `120.94 ms` (P95 `133.86 ms`) at 512 tokens.
- **Live batch-size-1 evaluation (`1,009` held-out records, `0.00%` violations).** `test_v3` (`n=481`) scores `0.8295` Macro-F1 (`0.8754` unlab), `test_v2` (`n=395`) scores `0.8374` (`0.8802` unlab), `test_v1` (`n=113`) scores `0.8578` (`0.8849` unlab), and Tier 1 `golden` (`n=20`) scores `0.8031` (`0.8228` unlab), all with `0.00%` hard violations.
- **Monotonic 3-tier neural DP (`S`, `M`, `L`).** All four test passages produce strict monotonic chunk counts (`short > standard > long`) with `ok: true`: `en` (`9 / 6 / 3`), `zh` (`9 / 7 / 3`), `ja` (`13 / 9 / 3`), and `ko` (`9 / 5 / 3`).

#### GPU and WebGPU milestone (`mmBERT-small` v3 FP16)

`jhu-clsp/mmBERT-small` v3 trained on `train_v3` for `4` epochs on T4 (`997.31 s` train, `lr=3e-5`, best epoch `2`, `best_val_loss=0.1539`, `label_biases=[0.0, -0.05, -0.6]`, tuned `val_v3` Macro-F1 `0.8400`, comma-stripped delta `-0.0506`). Mixed-precision FP16 export (`outputs/mmbert_v3/fp16_report.json`, `ort_transformers_fp16_fallback_after:Fail`) halved weight size from `537.05 MB` (FP32) to `269.18 MB` while keeping normalization, softmax, and reduction ops in FP32. FP16 actually edged FP32 by `+0.0003` on `test_v3` (`0.8408` vs `0.8406`) and achieved `0.8599` on `test_v2` (`+0.0117` over `mmBERT-small` v2 FP16) and `0.8257` on `golden`, with `0.00%` hard violations on every split. As established in Phase 2, ModernBERT backbones collapse under post-training INT8, so FP16 remains the sole ONNX deployment format for `mmBERT-small`.

## 4. Per-language breakdown on 5-register `test_v3` (`n=481`)

The table below compares all four Phase 3 models on the 100% non-Wikipedia `test_v3.jsonl` benchmark (`n=481`): `MiniLM v3 KD Pruned 45k INT8` (`37.62 MB`), `XLM-R-base v3` PyTorch (`278M`), `XLM-R-base v3 Pruned 45k INT8` (`115.29 MB`), and `mmBERT-small v3 FP16` (`269.18 MB`). Every language row across all four models achieved `0.00%` hard structural violations.

| Lang | `n` | MiniLM-45k INT8 Unlab | MiniLM-45k INT8 L1 | MiniLM-45k INT8 L2 | MiniLM-45k INT8 Macro | XLM-R PT Macro | XLM-R-45k INT8 Macro | mmBERT FP16 Unlab | mmBERT FP16 L1 | mmBERT FP16 L2 | mmBERT FP16 Macro |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 56 | 0.8643 | 0.7949 | 0.9316 | 0.8632 | **0.8808** | 0.8676 | **0.8830** | **0.8172** | 0.9270 | 0.8721 |
| `en` | 55 | 0.8849 | 0.7989 | 0.8998 | 0.8494 | **0.8758** | 0.8515 | **0.9006** | **0.8236** | 0.9123 | 0.8680 |
| `es` | 55 | 0.8831 | 0.7849 | 0.8693 | 0.8271 | **0.8418** | 0.8259 | 0.8877 | 0.7924 | **0.8860** | 0.8392 |
| `fr` | 54 | 0.8918 | 0.8234 | **0.8676** | 0.8455 | 0.8431 | 0.8248 | **0.9113** | **0.8371** | 0.8594 | **0.8482** |
| `it` | 51 | 0.8928 | 0.7933 | 0.8510 | 0.8221 | 0.8233 | 0.8029 | **0.9130** | **0.8156** | **0.8688** | **0.8422** |
| `ja` | 55 | 0.8378 | 0.7457 | 0.9257 | 0.8357 | **0.8472** | 0.8442 | 0.8474 | 0.7506 | 0.9302 | 0.8404 |
| `ko` | 54 | 0.8565 | **0.7624** | 0.8680 | 0.8152 | 0.8134 | 0.7995 | 0.8597 | 0.7584 | **0.8766** | **0.8175** |
| `pt` | 50 | 0.8889 | 0.7873 | 0.8091 | 0.7982 | 0.8106 | **0.8220** | **0.8994** | **0.8004** | 0.8282 | 0.8143 |
| `zh` | 51 | 0.8812 | 0.6816 | 0.8915 | 0.7865 | **0.8061** | 0.7979 | **0.8949** | **0.7097** | 0.8992 | 0.8045 |
| **Overall** | **481** | `0.8738` | `0.7758` | `0.8840` | `0.8299` | **`0.8411`** | `0.8290` | **`0.8867`** | **`0.7899`** | **`0.8917`** | `0.8408` |

Two patterns stand out across languages:

- **Distilled `MiniLM` INT8 beats `XLM-R-base` INT8 on four of nine languages (`es`, `fr`, `it`, `ko`) and overall (`0.8299` vs `0.8290`).** Dynamic INT8 hurts `XLM-R-base` sharpest on French (`-0.0183`, `0.8431` down to `0.8248`), Italian (`-0.0204`, `0.8233` down to `0.8029`), English (`-0.0243`, `0.8758` down to `0.8515`), and Spanish (`-0.0159`, `0.8418` down to `0.8259`), erasing its FP32 lead.
- **Chinese `level_1` crossed `0.70` on `mmBERT-small` FP16 (`0.7097`) and `XLM-R-base` PyTorch (`0.7036`).** Boosted `35%` Chinese comma-drop augmentation and `100%` non-Wikipedia five-register training pushed Chinese unlabeled F1 to `0.8812` on `MiniLM` INT8 and `0.8949` on `mmBERT-small` FP16, well above the v2 `test_v2` unlabeled scores (`0.8682` and `0.8677`).

### 4.1 Tier 1 20-item human golden set (`phase1/tier1_seed_golden.jsonl`)

| Language | `n` | MiniLM-45k INT8 Unlab | MiniLM-45k INT8 Macro | XLM-R-45k INT8 Macro | mmBERT v3 FP16 Unlab | mmBERT v3 FP16 Macro | Hard Viol (all 3) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 5 | 0.8592 | 0.8672 | **0.8838** | **0.9104** | 0.8827 | 0.00% |
| `es` | 5 | 0.8264 | 0.7546 | **0.7849** | **0.8448** | 0.7634 | 0.00% |
| `ja` | 5 | **0.8108** | 0.8141 | 0.8004 | 0.8000 | **0.8383** | 0.00% |
| `zh` | 5 | 0.7525 | 0.7066 | 0.7722 | **0.8302** | **0.8019** | 0.00% |
| **Total** | **20** | `0.8168` | `0.7968` (`0.8031` BS=1) | `0.8175` | **`0.8498`** | **`0.8257`** | **`0.00%`** |

## 5. Next steps

1. **Client-side ONNX WebAssembly packaging.** Bundle `minilm_v3_pruned45k` (`39.37 MB` total) with `onnxruntime-web` inside the Chunk Reader extension so desktop users can run neural chunking without starting a local Python server.
2. **Tier 2 human golden benchmarks.** Add human-reviewed golden sets for `de`, `fr`, `it`, `ko`, and `pt` to match the four Tier 1 languages (`en`, `es`, `ja`, `zh`).
3. **Quantization-aware training (QAT) for `XLM-R-base` or `MiniLM`.** Because dynamic INT8 cost `XLM-R-base` `-0.0116` Macro-F1 while costing `MiniLM` only `-0.0025`, QAT is the clearest path if a future release needs higher INT8 accuracy above `0.83` Macro-F1 on `test_v3`.
