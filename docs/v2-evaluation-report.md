# v2 evaluation report and deployment study

This report documents the Phase 2 (v2) multi-domain dataset expansion, 9-language vocabulary pruning, long-document seam evaluation, `mmBERT-small` quantization study, and 3-tier neural dynamic programming decoder for the 9-language reading idea-unit chunker (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`). Every number in this document comes from saved artifacts in `outputs/`: `dual_teacher_audit_v2_90.json`, `dataset_v2_summary.json`, `minilm_v1/eval_report.json`, `minilm_v2/eval_report.json`, `minilm_v2_pruned45k/prune_report.json`, `minilm_v2_pruned45k/seam_report.json`, `minilm_v2_pruned45k/local_bench.json`, `mmbert_v1/eval_report.json`, `mmbert_v1/rescue_report.json`, `mmbert_v2/eval_report.json`, and `mmbert_v2/rescue_report.json`.

## 1. Executive summary and dual deployment recommendation

Phase 2 separates deployment into two clear targets based on hardware constraints.

- **CPU and browser deployment winner.** `microsoft/Multilingual-MiniLM-L12-H384` v2 with 45k 9-language vocabulary pruning (`outputs/minilm_v2_pruned45k`) shrinks the 250,002-token XLM-RoBERTa vocabulary to 45,000 tokens (-82.0%). The dynamic INT8 ONNX model drops from `112.63 MB` to `37.62 MB`, and `tokenizer.json` drops to `1.75 MB`, for a `39.37 MB` total bundle. On the new 395-paragraph multi-domain `test_v2.jsonl` set, the pruned INT8 model reaches `0.8344` Macro-F1 (`0.8749` unlabeled F1) with an out-of-vocabulary `<unk>` rate of `0.0206%` (`7` of `34,002` tokens). On the v1 Wikipedia `test.jsonl` set (`n=113`), it reaches `0.8402` Macro-F1, which improves by `+0.0170` over v1 `MiniLM` INT8 (`0.8232`) at one third of the weight size. Across `42` long documents (`700` to `821` tokens, `51` window seams), sliding-window seam-zone Macro-F1 is `0.8255` (`-0.0166` vs interior tokens), with `264.28 MB` standalone peak RSS. On a local Windows laptop CPU, median latency is `32.45 ms` (P95 `36.74 ms`) at 256 tokens and `115.14 ms` (P95 `131.76 ms`) at 512 tokens.
- **GPU and WebGPU accuracy winner.** `jhu-clsp/mmBERT-small` v2 FP16 ONNX (`outputs/mmbert_v2`) cuts disk size in half from `537.05 MB` (FP32) to `269.18 MB` while keeping normalization, softmax, and elementwise reduction ops in FP32, with only `-0.0003` Macro-F1 loss (`0.8485` down to `0.8482` on `test_v2.jsonl`). It leads every v2 model in multi-domain Macro-F1 (`0.8482`), unlabeled F1 (`0.8871`), hard violation rate (`1.77%`), and comma-stripped counterfactual robustness (`-0.0505` Macro-F1 delta across `1,350` removed commas). Both dynamic INT8 (`0.1262` Macro-F1) and calibrated static QDQ INT8 (`0.0000` Macro-F1) collapse on `mmBERT-small` v2, so FP16 is the definitive deployment format for this backbone.

## 2. Scaling from v1 to v2 and multi-domain generalization

### 2.1 Multi-domain corpus collection and Teacher B annotation

Phase 1 trained on `1,337` Wikipedia paragraphs (`1,347` records after packing). Phase 2 expands the source corpus fourfold to `5,400` fresh paragraphs (`600` per language) via `scripts/fetch_corpus_v2.py` with strict article and text exclusion against all v1 splits and Tier 1 golden seeds.

- **Domain composition (`55.74%` non-Wikipedia).** The `5,400` raw v2 paragraphs span four Wikimedia domains: `2,390` non-lead `Wikipedia` (`44.26%`), `1,110` `Wikinews` (`20.56%`), `960` `Wikivoyage` (`17.78%`), and `940` `Wikibooks` (`17.41%`). Because Korean has no Wikivoyage edition, Korean distributes its `600` paragraphs across `Wikinews`, `Wikibooks`, and non-lead `Wikipedia`.
- **Teacher B batch annotation (`99.15%` pass rate).** Annotating all `5,400` paragraphs with Teacher B using top-level `reasoning_effort="none"` accepted `5,354 / 5,400` paragraphs (`5,029` on the first attempt and `325` after retry). The `46` rejected records came from `de` (26), `ko` (6), `en` (3), `zh` (3), `es` (2), `it` (2), `ja` (2), `fr` (1), and `pt` (1). Rejection reasons were `12` parse errors and validation failures for `STRANDED_OPENING_PUNCT` (17), `MID_WORD_SPLIT` (12), `DANGLING_ARTICLE` (5), `ORPHAN_BOUND_PARTICLE` (4), and `SENTENCE_END_LEVEL_1` (2).
- **Token efficiency vs v1.** Passing top-level `reasoning_effort="none"` in `src/chunker/teacher_b.py` (instead of the v1 `extra_body` payload that the gateway ignored) lowered mean completion tokens per paragraph from `1,712.3` (median `1,563.0`) in v1 to `1,240.6` (median `1,006.5`) in v2. Across `5,400` calls, v2 used `4,137,785` prompt tokens and `6,699,200` completion tokens (`10,836,985` total).

### 2.2 Cross-domain blind dual-teacher audit

Teacher A (Gemini Helium) independently annotated `90` held-out multi-domain paragraphs (`10` per language, `data/helium_audit_v2_90.jsonl`). Intersecting Teacher A with the `5,354` valid Teacher B records produced `88` matched paragraphs (`v2-de-0213` and `v2-fr-0136` were rejected by Teacher B validation). The full audit artifact lives in `outputs/dual_teacher_audit_v2_90.json`.

| Language | Matched | Unlabeled P | Unlabeled R | Unlabeled F1 | Exact P | Exact R | Exact F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 9 | 0.6400 | 1.0000 | 0.7805 | 0.6300 | 0.9844 | 0.7683 |
| `en` | 10 | 0.8952 | 0.9126 | 0.9038 | 0.8476 | 0.8641 | 0.8558 |
| `es` | 10 | 0.8431 | 0.9451 | 0.8912 | 0.7843 | 0.8791 | 0.8290 |
| `fr` | 9 | 0.7374 | 0.9359 | 0.8249 | 0.6465 | 0.8205 | 0.7232 |
| `it` | 10 | 0.6239 | 0.9315 | 0.7473 | 0.5321 | 0.7945 | 0.6374 |
| `ja` | 10 | 0.6731 | 0.9333 | 0.7821 | 0.6538 | 0.9067 | 0.7598 |
| `ko` | 10 | 0.6696 | 0.9277 | 0.7778 | 0.5913 | 0.8193 | 0.6869 |
| `pt` | 10 | 0.6694 | 0.9419 | 0.7826 | 0.5785 | 0.8140 | 0.6763 |
| `zh` | 10 | 0.8352 | 0.9048 | 0.8686 | 0.6813 | 0.7381 | 0.7086 |
| **All 9 languages** | **88** | **0.7283** | **0.9349** | **0.8188** | **0.6575** | **0.8440** | **0.7392** |

Inter-teacher unlabeled F1 shifted from `0.8554` on v1 Wikipedia prose to `0.8188` on v2 multi-domain prose (`689` true positives, `257` Teacher B extra breaks, `48` Teacher A extra breaks). The high recall (`0.9349`) paired with lower precision (`0.7283`) shows that Teacher B consistently includes almost all breaks chosen by Teacher A while adding finer sub-clause splits on travel guides, news reports, and instructional text. Across the `88` items, `6` agreed on every break and level, `3` had level-only differences, and `79` had at least one boundary difference.

### 2.3 Leak-free v2 splits, packing, and augmentation

`scripts/prepare_dataset_v2.py` builds the final v2 splits (`outputs/dataset_v2_summary.json`) with zero document or text overlap against v1 validation, v1 test, and Tier 1 golden seeds.

- **Document-grouped 84 / 8 / 8 split (`seed=2026`).** The `5,354` valid v2 records split into `4,505` train, `454` `val_v2` (`121` documents), and `395` `test_v2` (`121` documents). Merging the `1,116` leak-free v1 raw training paragraphs yields `5,621` raw training paragraphs across `1,570` documents (`3,068` Wikipedia, `933` Wikinews, `814` Wikivoyage, `806` Wikibooks).
- **Split domain coverage.** `val_v2` contains `207` Wikipedia, `110` Wikinews, `69` Wikivoyage, and `68` Wikibooks paragraphs. `test_v2` contains `214` Wikipedia, `63` Wikivoyage, `62` Wikibooks, and `56` Wikinews paragraphs.
- **Train-only packing and comma-drop augmentation.** Same-document packing (`1` to `3` paragraphs, `max_chars=1100`, `single_item_prob=0.45`) and comma-drop augmentation (`record_prob=0.15`, `comma_drop_prob=0.5`) expand `train_v2` to `6,692` records with `0` validation errors on `train_v2`, `val_v2`, and `test_v2`.
- **Break statistics on `train_v2`.** The training set contains `106,566` chunks and `99,874` breaks (`67,854` `level_1` at `67.94%`, `32,020` `level_2` at `32.06%`). Mean chunk length is `20.24` characters (`3.31` words) with P95 at `41.0` characters (`6.0` words). Non-sentence-ending punctuation accounts for `57.70%` of all `level_2` breaks (`55.88%` on `test_v2`).

## 3. Head-to-head comparison: v1 vs v2

Both v2 backbones trained on a Colab `Tesla T4` GPU in FP16 with `max_length=512`, effective batch size `32`, `lr=4e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, `class_weights=[1.0, 2.5, 3.5]`, `min_b2_guard=-0.6`, and `seed=42`. `MiniLM` v2 trained for `5` epochs (`324.41 s` train, `590.42 s` total, best epoch `5`), and `mmBERT-small` v2 trained for `4` epochs (`419.61 s` train, `856.03 s` total, best epoch `4`).

### 3.1 Apples-to-apples summary across v1 and v2 test sets

| Metric | MiniLM v1 (250k) | MiniLM v2 (250k) | MiniLM v2 Pruned 45k | mmBERT v1 | mmBERT v2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Train records (`n`) | 1,347 | 6,692 | 6,692 (post-train prune) | 1,347 | 6,692 |
| Calibrated `label_biases` | `[0.0, -0.25, -1.0]` | `[0.0, 0.0, -0.6]` | `[0.0, 0.0, -0.6]` | `[0.0, -0.25, -0.4]` | `[0.0, 0.4, -0.4]` |
| v1 `test.jsonl` Macro-F1 (PyTorch, `n=113`) | 0.8337 | **0.8523** | 0.8509 | 0.8322 | 0.8374 |
| v1 `test.jsonl` Macro-F1 (Deploy ONNX, `n=113`) | 0.8232 (INT8) | **0.8445** (INT8) | 0.8402 (INT8) | 0.8296 (FP16) | 0.8380 (FP16) |
| v2 `test_v2.jsonl` Unlabeled F1 (PyTorch, `n=395`) | Not eval | 0.8794 | 0.8783 | Not eval | **0.8875** |
| v2 `test_v2.jsonl` Macro-F1 (PyTorch, `n=395`) | Not eval | 0.8390 | 0.8378 | Not eval | **0.8488** |
| v2 `test_v2.jsonl` Macro-F1 (Deploy ONNX, `n=395`) | Not eval | 0.8358 (INT8) | 0.8344 (INT8) | Not eval | **0.8482** (FP16) |
| v2 `test_v2.jsonl` Hard violation rate (Deploy ONNX) | Not eval | 3.54% (INT8) | 3.54% (INT8) | Not eval | **1.77%** (FP16) |
| Golden 20 Macro-F1 (Deploy ONNX, `n=20`) | 0.8191 (PT) | 0.8102 (PT) | 0.8140 (INT8) | **0.8331** (FP16) | 0.8290 (FP16) |
| Golden 20 hard violation rate | **0.00%** | **0.00%** | **0.00%** | 5.00% | 5.00% |
| Comma-stripped test Macro-F1 delta (PyTorch) | -0.1175 (`n=113`) | -0.0556 (`n=395`) | Not rerun | -0.0702 (`n=113`) | **-0.0505** (`n=395`) |
| Deploy ONNX file size (MB) | 112.63 (INT8) | 112.63 (INT8) | **37.62** (INT8) | 269.18 (FP16) | 269.18 (FP16) |

Two improvements stand out from the 5x multi-domain training expansion. First, on the exact same v1 `test.jsonl` benchmark (`n=113`), `MiniLM` v2 improves PyTorch Macro-F1 by `+0.0186` (`0.8337` to `0.8523`) and pruned 45k INT8 improves by `+0.0170` (`0.8232` to `0.8402`) while cutting ONNX file size by `66.6%`. Second, comma-stripped robustness improved on both models. Removing `1,350` commas across `350 / 395` `test_v2` paragraphs reduced `MiniLM` v2 Macro-F1 by `-0.0556` (`0.8390` to `0.7834`, down from `-0.1175` in v1) and reduced `mmBERT-small` v2 Macro-F1 by `-0.0505` (`0.8488` to `0.7983`, down from `-0.0702` in v1).

### 3.2 Per-language breakdown on multi-domain `test_v2.jsonl` (`n=395`)

The table below compares the two production v2 deployment artifacts: `MiniLM v2 Pruned 45k` dynamic INT8 (`37.62 MB`, `outputs/minilm_v2_pruned45k/prune_report.json`) and `mmBERT-small v2` FP16 (`269.18 MB`, `outputs/mmbert_v2/rescue_report.json`).

| Lang | `n` | MiniLM-45k INT8 Unlab | MiniLM-45k INT8 L1 | MiniLM-45k INT8 L2 | MiniLM-45k INT8 Macro | MiniLM-45k INT8 Viol | mmBERT FP16 Unlab | mmBERT FP16 L1 | mmBERT FP16 L2 | mmBERT FP16 Macro | mmBERT FP16 Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 57 | 0.8570 | 0.7889 | 0.9435 | 0.8662 | 7.02% | **0.8671** | **0.7949** | **0.9456** | **0.8703** | **1.75%** |
| `en` | 47 | 0.8803 | 0.7879 | 0.8928 | 0.8403 | 6.38% | **0.9080** | **0.8213** | **0.9106** | **0.8660** | 6.38% |
| `es` | 39 | 0.8832 | 0.7916 | 0.8741 | 0.8328 | 2.56% | **0.8981** | **0.8133** | **0.8849** | **0.8491** | **0.00%** |
| `fr` | 33 | 0.9020 | 0.8287 | 0.8651 | 0.8469 | 3.03% | **0.9047** | **0.8359** | **0.8978** | **0.8668** | 3.03% |
| `it` | 35 | 0.8989 | 0.8007 | 0.8740 | 0.8373 | 2.86% | **0.9165** | **0.8282** | **0.8966** | **0.8624** | **0.00%** |
| `ja` | 37 | 0.8680 | **0.8096** | 0.8975 | **0.8536** | 5.41% | **0.8839** | 0.8054 | **0.8982** | 0.8518 | **0.00%** |
| `ko` | 39 | 0.8503 | 0.7591 | **0.8881** | 0.8236 | 0.00% | **0.8646** | **0.7690** | 0.8857 | **0.8274** | 0.00% |
| `pt` | 55 | 0.8834 | 0.7865 | 0.8432 | 0.8148 | 0.00% | **0.8935** | **0.8072** | **0.8804** | **0.8438** | 0.00% |
| `zh` | 53 | **0.8682** | **0.6968** | 0.8829 | 0.7899 | 3.77% | 0.8677 | 0.6933 | **0.8955** | **0.7944** | 3.77% |
| **Overall** | **395** | `0.8749` | `0.7828` | `0.8861` | `0.8344` | `3.54%` | **`0.8871`** | **`0.7956`** | **`0.9009`** | **`0.8482`** | **`1.77%`** |

Italian, which was the weakest v1 test language (`0.7260` on MiniLM v1 and `0.7666` on mmBERT v1), rose to `0.8373` on `MiniLM` v2 Pruned 45k INT8 and `0.8624` on `mmBERT-small` v2 FP16. Chinese `level_1` remains the tightest ceiling (`0.6968` and `0.6933`), which matches the lower cross-teacher exact agreement on Chinese (`0.7086` in the v2 blind audit).

### 3.3 Tier 1 20-item human golden set (`phase1/tier1_seed_golden.jsonl`)

| Language | `n` | MiniLM-45k INT8 Unlab | MiniLM-45k INT8 Macro | MiniLM-45k INT8 Viol | mmBERT v2 FP16 Unlab | mmBERT v2 FP16 Macro | mmBERT v2 FP16 Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 5 | 0.8571 | 0.8650 | 0.00% | **0.9008** | **0.8745** | 0.00% |
| `es` | 5 | 0.8621 | **0.8171** | 0.00% | **0.8947** | 0.7965 | 0.00% |
| `ja` | 5 | 0.7692 | 0.8000 | **0.00%** | **0.7928** | **0.8339** | 20.00% |
| `zh` | 5 | 0.7961 | 0.7475 | 0.00% | **0.8235** | **0.7913** | 0.00% |
| **Total** | **20** | `0.8235` | `0.8140` | **`0.00%`** | **`0.8559`** | **`0.8290`** | `5.00%` |

## 4. 9-language vocabulary pruning and long-document seam evaluation

### 4.1 Pruning `Multilingual-MiniLM-L12-H384` from 250,002 to 45,000 tokens

In `Multilingual-MiniLM-L12-H384`, the 250,002-entry XLM-RoBERTa embedding table accounts for `96.0 M` of its `117.7 M` parameters (`81.6%`), most of which serve scripts outside our 9 target languages. `scripts/phase2_quant_and_prune.py prune-minilm` shrinks the Unigram `tokenizer.json` and slices the corresponding embedding rows without retraining (`outputs/minilm_v2_pruned45k/prune_report.json`):

- **Selection algorithm.** Counting token frequencies across `7,650` paragraphs (`raw_corpus.jsonl` plus `raw_corpus_v2.jsonl`) finds `49,352` unique pieces. The pruner keeps all `12` special tokens (`cls=0`, `pad=1`, `sep=2`, `unk=3`, plus added tokens), all mandatory single-character ASCII, punctuation, digit, and corpus single-character pieces to keep Unigram fallback `<unk>`-free, and the top `38,130` corpus pieces (`99.15%` corpus occurrence coverage), reaching `45,000` tokens (`-82.0%`) with `0` backfill tokens needed.
- **Out-of-vocabulary verification.**

| Split | Original tokens | Original `<unk>` | Original `<unk>` rate | Pruned tokens | Pruned `<unk>` | Pruned `<unk>` rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `test_v2.jsonl` (`n=395`) | 33,652 | 0 | 0.0000% | 34,002 | 7 | 0.0206% |
| `test.jsonl` (v1, `n=113`) | 11,857 | 1 | 0.0084% | 11,922 | 1 | 0.0084% |
| `tier1_seed_golden.jsonl` (`n=20`) | 1,591 | 0 | 0.0000% | 1,697 | 5 | 0.2946% |

- **Size, accuracy, and latency tradeoff.** Pruning reduces FP32 ONNX from `448.47 MB` to `148.18 MB` and dynamic INT8 ONNX from `112.63 MB` to `37.62 MB`, while `tokenizer.json` drops to `1.75 MB` (`39.37 MB` combined). On `test_v2.jsonl`, pruned PyTorch (`0.8378`) and pruned ONNX FP32 (`0.8378`) match identically (`0` non-finite logits), and pruned ONNX INT8 drops only `-0.0034` vs pruned FP32 (`0.8344`) and `-0.0014` vs unpruned `MiniLM` v2 INT8 (`0.8358`).
- **Hardware-specific CPU latency.** On the Colab 2-vCPU Xeon host (`prune_report.json`), pruned INT8 loads in `181.96 ms` with 256-token P50 `137.22 ms` (P95 `187.24 ms`) and 512-token P50 `383.12 ms` (P95 `507.88 ms`). On a local Windows laptop CPU (`outputs/minilm_v2_pruned45k/local_bench.json`), `OnnxChunker` loads in `308.85 ms` with 256-token P50 `32.45 ms` (P95 `36.74 ms`) and 512-token P50 `115.14 ms` (P95 `131.76 ms`). Because 256-token and 512-token forward passes are compute-bound in the 12 transformer layers rather than the embedding lookup, pruning primarily saves download size, load time, and RAM rather than transformer FLOPs.

### 4.2 Long-document sliding-window seam evaluation

To verify center-trust window stitching (`window=512`, `content_window=510`, `stride=256`, `margin=64`) on documents exceeding the 512-token encoder limit, `scripts/phase2_quant_and_prune.py seam-eval` assembled `42` multi-paragraph documents from `test_v2.jsonl` spanning all 9 languages (`700` to `821` tokens, median `738.5`, `0` cycled documents) and evaluated `minilm_v2_pruned45k/model_int8.onnx` across `51` window seams (`outputs/minilm_v2_pruned45k/seam_report.json`).

- **Overall vs interior vs seam-zone metrics.** Across all `42` long documents, full-document Macro-F1 is `0.8387` (`0.8878` unlabeled F1). Tokens inside window interiors score `0.8422` Macro-F1 (`0.8901` unlabeled F1). Tokens within `+-64` tokens of the `51` stitch seams (`1,016` gold breaks, `1,108` predicted breaks) score `0.8255` Macro-F1 (`0.8795` unlabeled F1, `0.7604` L1 F1, `0.8906` L2 F1), a `-0.0166` Macro-F1 (`-0.0106` unlabeled F1) gap relative to window interiors.
- **Standalone memory footprint.** Running `seam-eval` in its own Windows process measured `264.28 MB` peak RSS and completed all `42` long documents in `11.89 s`.
- **Per-language seam-zone breakdown (`42` documents, `51` seams).**

| Lang | Docs | Seam Unlab F1 | Seam L1 F1 | Seam L2 F1 | Seam Macro-F1 | Seam Hard Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `de` | 6 | 0.8662 | 0.7714 | 0.9423 | 0.8569 | 16.67% |
| `en` | 5 | 0.8679 | 0.7559 | 0.9412 | 0.8485 | 40.00% |
| `es` | 4 | 0.8571 | 0.6739 | 0.8364 | 0.7551 | 25.00% |
| `fr` | 4 | **0.9252** | **0.8591** | 0.9231 | **0.8911** | 0.00% |
| `it` | 3 | 0.8743 | 0.7429 | 0.9032 | 0.8230 | 0.00% |
| `ja` | 4 | 0.8631 | 0.8000 | 0.9211 | 0.8605 | 0.00% |
| `ko` | 5 | 0.8729 | 0.7360 | 0.7857 | 0.7609 | 0.00% |
| `pt` | 5 | 0.8687 | 0.7300 | 0.8571 | 0.7936 | 0.00% |
| `zh` | 6 | 0.9206 | 0.7442 | 0.8780 | 0.8111 | 0.00% |
| **All 9** | **42** | **`0.8795`** | **`0.7604`** | **`0.8906`** | **`0.8255`** | **`9.52%`** |

Note that `hard_violation_rate` is a per-document indicator. Because each long document packs multiple paragraphs (`700+` tokens), `9.52%` on the seam zone represents `4` total violations across `42` documents (`2` `ORPHAN_FUNCTION_WORD` on `en`, `1` `SENTENCE_END_LEVEL_1` on `de`, and `1` `SENTENCE_END_LEVEL_1` on `es`). Six of the nine languages recorded `0.00%` seam-zone hard violations.

## 5. Definitive `mmBERT-small` quantization study

Phase 1 showed that dynamic INT8 quantization degraded `mmBERT-small` (`0.6488` Macro-F1; `0.7316` with `per_channel=True`). Phase 2 ran a complete four-format quantization study on `mmBERT-small` v2 via `scripts/train_and_eval.py` and `scripts/phase2_quant_and_prune.py rescue-mmbert` (`outputs/mmbert_v2/eval_report.json` and `outputs/mmbert_v2/rescue_report.json`).

| Format (`mmbert_v2`) | File size (MB) | `test_v2` Macro-F1 | Delta vs FP32 | `test_v2` Unlab F1 | Golden 20 Macro-F1 | Hard viol (`test_v2`) | Colab 256 / 512 P50 (ms) | Process peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ONNX FP32 | 537.05 | **0.8485** | 0.0000 | **0.8875** | **0.8290** | **1.77%** | 279.12 / 664.72 | 1,201.14 |
| **ONNX FP16 (mixed-precision)** | **269.18** | **0.8482** | **-0.0003** | **0.8871** | **0.8290** | **1.77%** | 297.53 / 737.22 | 3,682.85 |
| ONNX Dynamic INT8 | 135.05 | 0.1262 | -0.7223 | 0.3527 | Not eval | 98.99% | 238.30 / 581.86 | 5,145.48 |
| ONNX Static QDQ INT8 | 417.11 | 0.0000 | -0.8485 | 0.0000 | 0.0000 | 100.00% | 273.53 / 718.26 | 9,654.32 |

Three measurements explain this outcome:

1. **FP16 preserves accuracy at half the disk footprint.** Initial generic FP16 graph conversion failed on ModernBERT ops, so `rescue-mmbert` fell back to `onnxruntime.transformers.float16` (`ort_transformers_fp16_fallback_after:Fail`) while blocking `LayerNorm`, `LayerNormalization`, `SimplifiedLayerNormalization`, `SkipLayerNormalization`, `Softmax`, `ReduceMean`, `Pow`, `Sqrt`, `Add`, and `Div` from FP16 casting. The resulting `269.18 MB` model produced `0` non-finite logits across `test_v2.jsonl`, `test.jsonl`, and `tier1_seed_golden.jsonl`, matched FP32 on golden 20 (`0.8290`) and v1 `test.jsonl` (`0.8380`), and lost only `-0.0003` Macro-F1 on `test_v2.jsonl`. A corroborating check on `mmbert_v1` (`outputs/mmbert_v1/rescue_report.json`) likewise preserved `0.8296` Macro-F1 with `0.0000` delta.
2. **Both INT8 paths fail completely on `mmBERT-small` v2.** Under default dynamic INT8, `level_2` F1 drops to `0.0000` and hard violations surge to `98.99%` (`323` `SENTENCE_END_LEVEL_1`, `266` `ORPHAN_FUNCTION_WORD`, `265` `DANGLING_ARTICLE`, `90` `ORPHAN_BOUND_PARTICLE`). Under static QDQ INT8 (`64` validation calibration samples, `per_channel=True`, `13` head and classifier nodes excluded in FP32, `minmax` fallback after `percentile` calibration raised `ValueError`), the quantized model emits zero breaks on every test item (`0.0000` Macro-F1, `395 / 395` `ZERO_BREAKS_LONG_TEXT`) even though all output logits remain finite (`0` non-finite logits). On `mmbert_v1`, static QDQ INT8 still lost `-0.0697` Macro-F1 (`0.8296` down to `0.7599`) while inflating the file to `417.12 MB`.
3. **Interpreting `peak_rss_mb` correctly.** `_measure_peak_rss_mb()` records process-lifetime high-water RSS (`ru_maxrss` on Linux Colab). Because `rescue-mmbert` runs FP32 evaluation, FP16 conversion, and Static QDQ symbolic pre-processing sequentially in one Python process, the reported peak RSS climbs cumulatively from `1,201.14 MB` (FP32) to `3,682.85 MB` (after FP16 graph conversion) to `9,654.32 MB` (during 64-sample QDQ activation calibration). That `9.65 GB` spike reflects calibration memory pressure rather than steady-state inference RAM, and confirms that QDQ calibration is costly without rescuing accuracy.

Do not ship INT8 `mmBERT-small` on ONNX Runtime CPU. Ship `mmBERT-small` v2 in FP16 for GPU or WebGPU targets, and ship `Multilingual-MiniLM-L12-H384` v2 Pruned 45k INT8 for CPU and browser targets.

## 6. Three-tier neural-probability 1D DP decoding (`S`, `M`, `L`)

### 6.1 Root cause of v1 granularity defects

In v1, inference applied hard `argmax` over calibrated logits and mapped **S** and **M** to `fine` (`level_1` and `level_2`) and **L** to `coarse` (`level_2` only). This produced two user-visible defects:

1. **Identical `S` and `M` outputs.** Because both **S** and **M** requested `fine`, switching between them changed nothing.
2. **Unsplit long sentences in `L` mode.** Calibration on `MiniLM` v1 chose `label_biases = [0.0, -0.25, -1.0]`. That `-1.0` bias on `level_2` suppressed mid-sentence clause breaks, so `coarse` mode often emitted breaks only at sentence-ending periods and highlighted 30-word sentences as a single block.

### 6.2 Calibration guardrail and neural DP formulation

Phase 2 fixes both defects at the decoder boundary:

1. **Calibration guardrail (`min_b2_guard = -0.6`).** `scripts/train_and_eval.py` floors the `level_2` bias search at `-0.6` so calibration cannot starve clause-level `level_2` recall (`MiniLM` v2 calibrated to `[0.0, 0.0, -0.6]`; `mmBERT` v2 calibrated to `[0.0, 0.4, -0.4]`).
2. **Probability-driven 1D DP (`decode_probs_to_breaks_dp` in `src/chunker/inference.py`).** Instead of taking hard `argmax` labels, `OnnxChunker.predict(text, lang, granularity=...)` computes calibrated softmax probabilities `(p1, p2)` at every legal candidate boundary inside each sentence and runs a 1D dynamic program to minimize total chunk-length cost plus split cost (`base_split_cost - reward_p1 * p1 - reward_p2 * p2`, with penalties for low-probability splits and dangling function words). Three language-group profiles (`spaced`, `ko`, `unspaced`) define distinct target ranges for `short` (**S**), `standard` (**M**), and `long` (**L**):
   - **Spaced Latin languages (`en`, `es`, `fr`, `de`, `it`, `pt`, measured in words):** `short` `2.5` to `6.0` (target `4.5`), `standard` `4.5` to `10.0` (target `7.5`), `long` `8.0` to `18.0` (target `14.0`).
   - **Korean (`ko`, measured in eojeol words):** `short` `2.0` to `5.0` (target `3.5`), `standard` `3.5` to `8.0` (target `5.5`), `long` `6.0` to `13.0` (target `10.0`).
   - **Unspaced CJK (`ja`, `zh`, measured in non-space characters):** `short` `5.0` to `13.0` (target `9.0`), `standard` `8.0` to `19.0` (target `14.0`), `long` `15.0` to `32.0` (target `26.0`).
3. **Backward-compatible HTTP API.** In `src/chunker/server.py`, `POST /chunk` with `level_mode="auto"` (or with `granularity` set and `level_mode` omitted) invokes neural DP and reports `mode` as `dp:short`, `dp:standard`, or `dp:long`. Explicit `level_mode="fine"` and `level_mode="coarse"` retain legacy argmax behavior.

### 6.3 Verified live `S` / `M` / `L` output counts

The live benchmark in `outputs/minilm_v2_pruned45k/local_bench.json` ran `minilm_v2_pruned45k/model_int8.onnx` across four long single-sentence passages (`en`, `zh`, `ja`, `ko`). Every passage produced strict monotonic chunk-count separation (`short > standard > long`) with zero structural validation errors:

| Language | `short` (**S**) chunks | `standard` (**M**) chunks | `long` (**L**) chunks | Validation status |
| :--- | ---: | ---: | ---: | :--- |
| English (`en`) | 9 | 5 | 3 | All `ok: true` |
| Chinese (`zh`) | 10 | 7 | 3 | All `ok: true` |
| Japanese (`ja`) | 13 | 9 | 3 | All `ok: true` |
| Korean (`ko`) | 9 | 5 | 3 | All `ok: true` |

Example English outputs from `outputs/minilm_v2_pruned45k/local_bench.json` (`|` marks chunk boundaries):

- **S (`short`, 9 chunks):** `Although the initial prototype | was noticeably slow | on older laptops, | the engineering team redesigned | the entire streaming pipeline | from first principles | and cut end-to-end latency | by sixty percent | while preserving full multilingual accuracy.`
- **M (`standard`, 5 chunks):** `Although the initial prototype | was noticeably slow on older laptops, | the engineering team redesigned the entire streaming pipeline | from first principles and cut end-to-end latency | by sixty percent while preserving full multilingual accuracy.`
- **L (`long`, 3 chunks):** `Although the initial prototype was noticeably slow on older laptops, | the engineering team redesigned the entire streaming pipeline from first principles | and cut end-to-end latency by sixty percent while preserving full multilingual accuracy.`

## 7. Open work and next steps

1. **Tier 2 human golden set.** Expand human-reviewed golden benchmarks beyond the 20 Tier 1 items (`en`, `es`, `ja`, `zh`) to cover the five Tier 2 languages (`de`, `fr`, `it`, `ko`, `pt`).
2. **In-browser ONNX WebAssembly runtime.** At `39.37 MB` total (`37.62 MB` INT8 ONNX plus `1.75 MB` `tokenizer.json`), `minilm_v2_pruned45k` is small enough to cache in browser storage and run client-side via `onnxruntime-web`, removing the local Python server requirement for desktop users.
3. **Optional WebGPU FP16 mode.** Pair `mmBERT-small` v2 FP16 (`269.18 MB`) with a WebGPU execution provider for users who want maximum accuracy (`0.8482` Macro-F1, `1.77%` hard violations) on GPUs without running a server.
