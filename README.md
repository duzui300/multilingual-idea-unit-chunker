# Multilingual idea-unit chunker

Lightweight 9-language reading idea-unit chunker (`en`, `es`, `fr`, `ja`, `ko`, `de`, `zh`, `it`, `pt`) with a local ONNX Runtime HTTP server and a Manifest V3 browser extension. The model predicts 3-level token boundaries (`0` no break, `1` secondary idea unit, `2` major clause or sentence boundary) over full paragraphs and emits exact UTF-16 highlight offsets for the CSS Custom Highlight API. Unlike RAG document chunkers that split text into fixed-token windows for retrieval, this model segments prose into short syntactic reading units that follow natural eye movement.

## Live examples

The examples below come directly from `outputs/live_onnx_verify.json`, produced by the quantized `Multilingual-MiniLM-L12-H384` INT8 model (`OnnxChunker`). A single pipe (`|`) marks a `level_1` boundary, and a double pipe (`||`) marks a `level_2` boundary.

- **English (`en`):** `Chunk Reader 😀| highlights one idea unit| at a time| with the CSS Custom Highlight API,|| so pages keep| their original DOM and layout.`
  - The emoji `😀` spans 2 UTF-16 code units, so the first chunk has Python character span `[0, 14)` and UTF-16 DOM span `[0, 15)`.
- **Japanese (`ja`):** `今日は|図書館で|とても面白い本を見つけましたが、||時間が足りなかったので||明日また読みに行くつもりです。`
- **Chinese (`zh`):** `我们昨天晚上|在图书馆里|看了一本|关于多语言自然语言处理的书，||虽然内容很深奥|但非常有启发。`
- **Korean (`ko`):** `어제 도서관에서| 흥미로운 책을 읽었는데|| 시간이 부족해서| 내일 다시 가려고 합니다.`

## Benchmark summary

Both backbones trained on the same 9-language dataset (`1,347` training, `108` validation, and `113` test paragraphs). See [docs/v1-evaluation-report.md](docs/v1-evaluation-report.md) for the full 9-language tables, dual-teacher calibration study, and quantization analysis.

| Metric | `microsoft/Multilingual-MiniLM-L12-H384` | `jhu-clsp/mmBERT-small` |
| :--- | ---: | ---: |
| 9-language test unlabeled F1 (`n=113`, PyTorch) | 0.8743 | 0.8745 |
| 9-language test Macro-F1 (PyTorch tuned) | 0.8337 | 0.8322 |
| 9-language test hard violation rate (PyTorch) | 2.65% | 0.89% |
| Comma-stripped test Macro-F1 delta (584 commas removed) | -0.1175 | -0.0702 |
| ONNX INT8 test Macro-F1 (batch 16 eval) | **0.8232** | 0.6488 |
| ONNX INT8 test Macro-F1 (`OnnxChunker` single-item) | **0.8266** | 0.7316 (per-channel) |
| ONNX INT8 model size | **112.63 MB** | 135.05 MB |
| CPU P50 latency at 256 / 512 tokens | **13.53 ms / 30.43 ms** | 40.09 ms / 73.74 ms |

`Multilingual-MiniLM-L12-H384` dynamic INT8 is the default v1 CPU model. It keeps 99.1% of its FP32 Macro-F1 (`0.8266` vs `0.8335`) and runs 2.4x to 3.0x faster on CPU than `mmBERT-small` INT8.

## Quick start

Binary `.onnx` weights and large `tokenizer.json` files are excluded from Git because they exceed standard repository limits. Reproduce them with the training command in [Training reproduction](#training-reproduction), or download a prebuilt model bundle from Releases and extract it into `outputs/minilm_v1/`.

### 1. Start the local ONNX server

Install the serving dependencies in a Python 3.11+ virtual environment, then start the HTTP server:

```bash
pip install -e ".[serve]"
python scripts/run_server.py --model-dir outputs/minilm_v1 --model-file model_int8.onnx
```

On Windows, if you created a `.venv-train` environment, you can also run:

```powershell
.\scripts\start_server.ps1
```

The server listens on `http://127.0.0.1:8765` by default and exposes two JSON endpoints. Verify both endpoints with `curl`:

```bash
curl http://127.0.0.1:8765/health
curl -X POST http://127.0.0.1:8765/chunk \
  -H "Content-Type: application/json" \
  -d '{"text":"Chunk Reader highlights one idea unit at a time, so pages keep their original layout.","lang":"auto","level_mode":"fine"}'
```

`GET /health` returns the loaded model metadata and the 9 supported language codes. `POST /chunk` accepts `text`, `lang` (`auto` or one of the 9 language codes), and `level_mode` (`fine` or `coarse`), and returns chunks with exact UTF-16 `startOffset` and `endOffset` values.

### 2. Build and load the Chunk Reader browser extension

Build the Manifest V3 extension under `integrations/chunk-reader`:

```bash
cd integrations/chunk-reader
npm install
npm run build
```

Load the unpacked extension in Chrome or Edge (version 105 or newer):

1. Open `chrome://extensions` or `edge://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and select `integrations/chunk-reader/dist`.
3. Open the extension popup and confirm that **Chunking engine** is set to **Local Chunk Model (ONNX)** with endpoint `http://127.0.0.1:8765`.
4. Click **Test Server** to verify the connection.
5. Open any article in one of the 9 supported languages and press `Alt+C` to start chunk highlighting.

In **Auto** level mode, the floating pill buttons **S** and **M** request `fine` boundaries (`level_1` and `level_2`), while **L** requests `coarse` boundaries (`level_2` only). If you stop the local server, the extension falls back to its built-in offline rule engine. See [integrations/chunk-reader/README.md](integrations/chunk-reader/README.md) for full extension documentation.

## Training reproduction

Install the training dependencies (`pip install -e ".[train]"`), then run the pipeline stages in order.

1. Fetch a fresh 9-language Wikipedia paragraph corpus (optional because canonical `data/train.jsonl`, `data/val.jsonl`, and `data/test.jsonl` are included):

```bash
python scripts/fetch_corpus.py --output data/raw_corpus.jsonl --target-per-lang 250
```

2. Rebuild the `doc_id`-grouped splits, same-document packing, and comma-drop augmentation from Teacher B annotations (optional when using the included splits):

```bash
python scripts/prepare_dataset.py
```

3. Run the tokenizer offset and ONNX FP32 parity smoke test on CPU:

```bash
python scripts/colab_smoke_parity.py --output-json outputs/smoke_parity.json
```

4. Train, calibrate, evaluate, export FP32 ONNX, and quantize INT8 ONNX for `Multilingual-MiniLM-L12-H384`:

```bash
python scripts/train_and_eval.py \
  --model microsoft/Multilingual-MiniLM-L12-H384 \
  --train data/train.jsonl \
  --val data/val.jsonl \
  --test data/test.jsonl \
  --golden phase1/tier1_seed_golden.jsonl \
  --output-dir outputs/minilm_v1 \
  --epochs 6 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 4e-5 \
  --export-onnx
```

5. Train and export the `jhu-clsp/mmBERT-small` comparison baseline:

```bash
python scripts/train_and_eval.py \
  --model jhu-clsp/mmBERT-small \
  --train data/train.jsonl \
  --val data/val.jsonl \
  --test data/test.jsonl \
  --golden phase1/tier1_seed_golden.jsonl \
  --output-dir outputs/mmbert_v1 \
  --epochs 6 \
  --batch-size 4 \
  --grad-accum 8 \
  --lr 5e-5 \
  --export-onnx
```

6. Verify live single-item ONNX inference and sliding-window UTF-16 alignment:

```bash
python scripts/verify_onnx_live.py
python scripts/summarize_eval.py outputs/minilm_v1/eval_report.json outputs/mmbert_v1/eval_report.json
```

## Repository layout

Only public tracked files appear below. Local pre-research drafts, intermediate API logs, and large model weight binaries are excluded by `.gitignore`.

```text
Chunk/
├── LICENSE
├── README.md
├── pyproject.toml
├── .gitignore
├── docs/
│   └── v1-evaluation-report.md
├── src/chunker/
│   ├── __init__.py
│   ├── inference.py
│   ├── packer.py
│   ├── prompts.py
│   ├── schema.py
│   ├── server.py
│   ├── teacher_b.py
│   └── validator.py
├── scripts/
│   ├── colab_smoke_parity.py
│   ├── fetch_corpus.py
│   ├── prepare_dataset.py
│   ├── run_server.py
│   ├── start_server.ps1
│   ├── summarize_eval.py
│   ├── train_and_eval.py
│   └── verify_onnx_live.py
├── tests/
│   ├── test_inference.py
│   ├── test_pipeline.py
│   └── test_server.py
├── phase1/
│   ├── tier1_seed_golden.jsonl
│   ├── tier1_seed_raw.jsonl
│   └── tier1_seed_review.md
├── data/
│   ├── helium_audit_90.jsonl
│   ├── test.jsonl
│   ├── train.jsonl
│   └── val.jsonl
├── outputs/
│   ├── dataset_summary.json
│   ├── dual_teacher_audit_90.json
│   ├── live_onnx_verify.json
│   ├── smoke_parity.json
│   ├── minilm_v1/
│   │   ├── eval_report.json
│   │   ├── inference_config.json
│   │   └── tokenizer_config.json
│   └── mmbert_v1/
│       ├── eval_report.json
│       ├── inference_config.json
│       └── tokenizer_config.json
└── integrations/chunk-reader/
    ├── CHANGELOG.md
    ├── LICENSE
    ├── README.md
    ├── manifest.json
    ├── package.json
    ├── package-lock.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── docs/
    ├── public/icons/
    ├── scripts/generate-icons.mjs
    ├── src/
    └── tests/
```

## Testing

Run the Python unit tests from the repository root (29 tests):

```bash
pytest -v
```

Run the Chunk Reader extension tests and production build (73 tests across 4 files):

```bash
cd integrations/chunk-reader
npm test
npm run build
```

## License and acknowledgments

This repository is released under the [MIT License](LICENSE).

- The idea-unit phrasing formulation builds on research in prosodic and reading chunking, including Lee et al. (Interspeech 2025, [arXiv:2507.18044](https://arxiv.org/abs/2507.18044)).
- Pretrained encoder backbones are [`microsoft/Multilingual-MiniLM-L12-H384`](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384) (with fast XLM-R vocabulary from `FacebookAI/xlm-roberta-base`) and [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small).
