from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any
import unicodedata

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_and_eval import (  # noqa: E402
    ID2LABEL,
    LABEL2ID,
    SPACED_LANGS,
    SUPPORTED_LANGS,
    _export_fp32_onnx,
    _measure_peak_rss_mb,
    _percentile,
    _quantize_int8,
    _trimmed_span,
    compute_windows,
    decode_from_logits,
    evaluate_predictions,
    read_jsonl,
    upload_dir_to_hf,
)

FP16_DEFAULT_OP_BLOCK_LIST: tuple[str, ...] = (
    "LayerNorm",
    "LayerNormalization",
    "SimplifiedLayerNormalization",
    "SkipLayerNormalization",
    "Softmax",
    "ReduceMean",
    "Pow",
    "Sqrt",
    "Add",
    "Div",
)


def is_nine_lang_piece(piece: str) -> bool:
    if not piece:
        return False
    for ch in piece:
        o = ord(ch)
        if ch == "\u2581" or o < 0x80:
            continue
        if 0x00C0 <= o <= 0x024F:
            continue
        if 0x3000 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF00 <= o <= 0xFFEF:
            continue
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            continue
        if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            continue
        if unicodedata.category(ch)[0] in ("P", "N", "S", "Z"):
            continue
        return False
    return True


def _is_mandatory_single_char_piece(piece: str) -> bool:
    if piece == "\u2581":
        return True
    stripped = piece.lstrip("\u2581")
    if len(stripped) != 1:
        return False
    return stripped.isascii() or unicodedata.category(stripped)[0] in ("P", "N", "S")


def _collect_post_processor_ids(node: Any, out: set[int]) -> None:
    if isinstance(node, dict):
        sp = node.get("special_tokens")
        if isinstance(sp, dict):
            for entry in sp.values():
                if isinstance(entry, dict):
                    for idx in entry.get("ids", ()):
                        if isinstance(idx, int):
                            out.add(idx)
        for key in ("sep", "cls"):
            val = node.get(key)
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int):
                out.add(val[1])
        for v in node.values():
            _collect_post_processor_ids(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_post_processor_ids(item, out)


def _remap_post_processor_ids(node: Any, old_to_new: Mapping[int, int]) -> None:
    if isinstance(node, dict):
        sp = node.get("special_tokens")
        if isinstance(sp, dict):
            for entry in sp.values():
                if isinstance(entry, dict) and isinstance(entry.get("ids"), list):
                    entry["ids"] = [old_to_new[int(idx)] for idx in entry["ids"]]
        for key in ("sep", "cls"):
            val = node.get(key)
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int):
                val[1] = old_to_new[val[1]]
        for v in node.values():
            _remap_post_processor_ids(v, old_to_new)
    elif isinstance(node, list):
        for item in node:
            _remap_post_processor_ids(item, old_to_new)


def prune_unigram_tokenizer_json(
    tok_json: Mapping[str, Any],
    token_counts: Mapping[int, int],
    target_vocab: int,
) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
    model = tok_json.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram":
        raise ValueError(
            f"Expected Unigram tokenizer.json, got model.type={model.get('type') if isinstance(model, dict) else None!r}"
        )

    vocab: list[Any] = list(model["vocab"])
    orig_vocab_size = len(vocab)
    if orig_vocab_size == 0:
        raise ValueError("Tokenizer vocabulary is empty")

    effective_target = max(1, min(int(target_vocab), orig_vocab_size))

    special_ids: set[int] = set(range(min(11, orig_vocab_size)))
    unk_id = model.get("unk_id")
    if isinstance(unk_id, int) and 0 <= unk_id < orig_vocab_size:
        special_ids.add(unk_id)

    for entry in tok_json.get("added_tokens", ()):
        if isinstance(entry, dict) and isinstance(entry.get("id"), int):
            if 0 <= entry["id"] < orig_vocab_size:
                special_ids.add(entry["id"])

    pp_ids: set[int] = set()
    _collect_post_processor_ids(tok_json.get("post_processor"), pp_ids)
    for idx in pp_ids:
        if 0 <= idx < orig_vocab_size:
            special_ids.add(idx)

    padding_cfg = tok_json.get("padding")
    if isinstance(padding_cfg, dict) and isinstance(padding_cfg.get("pad_id"), int):
        if 0 <= padding_cfg["pad_id"] < orig_vocab_size:
            special_ids.add(padding_cfg["pad_id"])

    kept: set[int] = set(special_ids)
    if len(kept) > effective_target:
        # Preserve mandatory special tokens even if caller passed a very small target_vocab.
        effective_target = len(kept)

    # Single-char ASCII/punctuation/digits + corpus-seen single chars keep Unigram fallback <unk>-free.
    mandatory_chars: list[int] = []
    corpus_single_chars: list[int] = []
    for idx, item in enumerate(vocab):
        if idx in kept:
            continue
        piece = str(item[0])
        if _is_mandatory_single_char_piece(piece):
            mandatory_chars.append(idx)
        elif token_counts.get(idx, 0) > 0 and len(piece.lstrip("\u2581")) == 1:
            corpus_single_chars.append(idx)

    for idx in mandatory_chars:
        if len(kept) >= effective_target:
            break
        kept.add(idx)

    corpus_single_chars.sort(
        key=lambda i: (-int(token_counts.get(i, 0)), -float(vocab[i][1]), i)
    )
    for idx in corpus_single_chars:
        if len(kept) >= effective_target:
            break
        kept.add(idx)

    corpus_candidates = [
        idx
        for idx, cnt in token_counts.items()
        if cnt > 0 and 0 <= idx < orig_vocab_size and idx not in kept
    ]
    corpus_candidates.sort(
        key=lambda i: (-int(token_counts[i]), -float(vocab[i][1]), i)
    )
    corpus_added = 0
    for idx in corpus_candidates:
        if len(kept) >= effective_target:
            break
        kept.add(idx)
        corpus_added += 1

    # Backfill remaining budget by Unigram score, preferring 9-language scripts before unrelated scripts.
    backfill_9lang = 0
    backfill_other = 0
    if len(kept) < effective_target:
        remaining_9lang: list[int] = []
        remaining_other: list[int] = []
        for idx, item in enumerate(vocab):
            if idx in kept:
                continue
            if is_nine_lang_piece(str(item[0])):
                remaining_9lang.append(idx)
            else:
                remaining_other.append(idx)
        remaining_9lang.sort(key=lambda i: (-float(vocab[i][1]), i))
        for idx in remaining_9lang:
            if len(kept) >= effective_target:
                break
            kept.add(idx)
            backfill_9lang += 1
        if len(kept) < effective_target:
            remaining_other.sort(key=lambda i: (-float(vocab[i][1]), i))
            for idx in remaining_other:
                if len(kept) >= effective_target:
                    break
                kept.add(idx)
                backfill_other += 1

    kept_ids = sorted(kept)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}

    pruned = copy.deepcopy(dict(tok_json))
    pruned["model"]["vocab"] = [vocab[old_id] for old_id in kept_ids]
    if isinstance(unk_id, int) and unk_id in old_to_new:
        pruned["model"]["unk_id"] = old_to_new[unk_id]

    if isinstance(pruned.get("added_tokens"), list):
        new_added = []
        for entry in pruned["added_tokens"]:
            if isinstance(entry, dict) and int(entry["id"]) in old_to_new:
                updated = dict(entry)
                updated["id"] = old_to_new[int(entry["id"])]
                new_added.append(updated)
        pruned["added_tokens"] = new_added

    if pruned.get("post_processor") is not None:
        _remap_post_processor_ids(pruned["post_processor"], old_to_new)

    if isinstance(pruned.get("padding"), dict) and isinstance(
        pruned["padding"].get("pad_id"), int
    ):
        old_pad = pruned["padding"]["pad_id"]
        if old_pad in old_to_new:
            pruned["padding"]["pad_id"] = old_to_new[old_pad]

    total_corpus_occ = sum(int(c) for c in token_counts.values() if c > 0)
    kept_corpus_occ = sum(int(token_counts[i]) for i in kept_ids if i in token_counts)

    stats = {
        "orig_vocab_size": orig_vocab_size,
        "pruned_vocab_size": len(kept_ids),
        "vocab_reduction_pct": round(100.0 * (1.0 - len(kept_ids) / orig_vocab_size), 2),
        "special_tokens_kept": len(special_ids),
        "corpus_unique_tokens": sum(1 for c in token_counts.values() if c > 0),
        "corpus_tokens_added": corpus_added,
        "corpus_occurrence_coverage": round(
            kept_corpus_occ / total_corpus_occ, 6
        )
        if total_corpus_occ > 0
        else 1.0,
        "backfill_9lang_tokens": backfill_9lang,
        "backfill_other_tokens": backfill_other,
    }
    return pruned, kept_ids, stats


def _resolve_special_ids_from_raw_tokenizer(
    tokenizer: Any,
    inference_config: Mapping[str, Any] | None = None,
) -> tuple[int | None, int | None, int]:
    cfg = inference_config or {}
    cls_id = cfg.get("cls_token_id")
    sep_id = cfg.get("sep_token_id")
    pad_id = cfg.get("pad_token_id")

    if cls_id is None:
        for tok in ("<s>", "[CLS]", "<bos>"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                cls_id = int(tid)
                break
    if sep_id is None:
        for tok in ("</s>", "[SEP]", "<eos>"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                sep_id = int(tid)
                break
    if pad_id is None:
        for tok in ("<pad>", "[PAD]"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                pad_id = int(tid)
                break
    if pad_id is None:
        pad_id = int(sep_id) if sep_id is not None else 0

    return (
        int(cls_id) if cls_id is not None else None,
        int(sep_id) if sep_id is not None else None,
        int(pad_id),
    )


def _encode_eval_items_raw(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    cls_id: int | None,
    sep_id: int | None,
    stride: int = 256,
    margin: int = 64,
) -> list[dict[str, Any]]:
    special_overhead = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
    content_window = max(1, max_length - special_overhead)
    encoded: list[dict[str, Any]] = []
    for rec in records:
        enc = tokenizer.encode(rec["text"], add_special_tokens=False)
        ids = [int(x) for x in enc.ids]
        offsets = [tuple(pair) for pair in enc.offsets]
        windows = compute_windows(len(ids), window=content_window, stride=stride, margin=margin)
        encoded.append({"ids": ids, "offsets": offsets, "windows": windows})
    return encoded


def _predict_logits_onnx_raw(
    session: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    max_length: int,
    cls_id: int | None,
    sep_id: int | None,
    pad_id: int,
    eval_batch_size: int = 16,
) -> tuple[list[tuple[Any, list[tuple[int, int]]]], int]:
    import numpy as np

    encoded = _encode_eval_items_raw(records, tokenizer, max_length, cls_id, sep_id)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    input_names = {inp.name for inp in session.get_inputs()}

    jobs: list[tuple[int, tuple[int, int, int, int], list[int]]] = []
    for rec_idx, item in enumerate(encoded):
        for win in item["windows"]:
            win_start, win_end, _, _ = win
            seq = prefix + item["ids"][win_start:win_end] + suffix
            jobs.append((rec_idx, win, seq))

    stitched: list[Any] = [
        np.zeros((len(item["ids"]), 3), dtype=np.float32) for item in encoded
    ]
    non_finite_count = 0

    for start in range(0, len(jobs), eval_batch_size):
        batch = jobs[start : start + eval_batch_size]
        max_len = max(len(seq) for _, _, seq in batch)
        bsz = len(batch)
        input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        for row, (_, _, seq) in enumerate(batch):
            seq_len = len(seq)
            input_ids[row, :seq_len] = np.asarray(seq, dtype=np.int64)
            attention_mask[row, :seq_len] = 1

        feeds: dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits_np = np.asarray(session.run(None, feeds)[0], dtype=np.float32)
        non_finite_count += int(np.size(logits_np) - np.isfinite(logits_np).sum())
        for row, (rec_idx, win, seq) in enumerate(batch):
            win_start, win_end, trust_start, trust_end = win
            content_logits = logits_np[row, len(prefix) : len(seq) - len(suffix)]
            local_s = trust_start - win_start
            local_e = trust_end - win_start
            stitched[rec_idx][trust_start:trust_end] = content_logits[local_s:local_e]

    return [(stitched[i], encoded[i]["offsets"]) for i in range(len(records))], non_finite_count


def _predict_logits_pytorch_raw(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    device: Any,
    max_length: int,
    cls_id: int | None,
    sep_id: int | None,
    pad_id: int,
    eval_batch_size: int = 16,
) -> list[tuple[Any, list[tuple[int, int]]]]:
    import numpy as np
    import torch

    model.eval()
    encoded = _encode_eval_items_raw(records, tokenizer, max_length, cls_id, sep_id)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []

    jobs: list[tuple[int, tuple[int, int, int, int], list[int]]] = []
    for rec_idx, item in enumerate(encoded):
        for win in item["windows"]:
            win_start, win_end, _, _ = win
            seq = prefix + item["ids"][win_start:win_end] + suffix
            jobs.append((rec_idx, win, seq))

    stitched: list[Any] = [
        np.zeros((len(item["ids"]), 3), dtype=np.float32) for item in encoded
    ]

    with torch.no_grad():
        for start in range(0, len(jobs), eval_batch_size):
            batch = jobs[start : start + eval_batch_size]
            max_len = max(len(seq) for _, _, seq in batch)
            bsz = len(batch)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for row, (_, _, seq) in enumerate(batch):
                seq_len = len(seq)
                input_ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[row, :seq_len] = 1

            logits_np = (
                model(input_ids=input_ids, attention_mask=attention_mask)
                .logits.float()
                .cpu()
                .numpy()
            )
            for row, (rec_idx, win, seq) in enumerate(batch):
                win_start, win_end, trust_start, trust_end = win
                content_logits = logits_np[row, len(prefix) : len(seq) - len(suffix)]
                local_s = trust_start - win_start
                local_e = trust_end - win_start
                stitched[rec_idx][trust_start:trust_end] = content_logits[local_s:local_e]

    return [(stitched[i], encoded[i]["offsets"]) for i in range(len(records))]


def _benchmark_onnx_cpu_raw(
    onnx_path: Path,
    tokenizer: Any,
    sample_texts: Sequence[str],
    cls_id: int | None,
    sep_id: int | None,
    pad_id: int,
    seq_lengths: Sequence[int] = (256, 512),
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    t_load0 = time.perf_counter()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    input_names = {inp.name for inp in session.get_inputs()}

    joined = " ".join(sample_texts) if sample_texts else "Chunk Reader highlights one idea unit at a time."
    while len(joined) < 6000:
        joined = joined + " " + joined

    raw_ids = [int(x) for x in tokenizer.encode(joined, add_special_tokens=False).ids]
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    overhead = len(prefix) + len(suffix)

    latencies: dict[str, Any] = {}
    for target_len in seq_lengths:
        body_len = max(1, target_len - overhead)
        content = raw_ids[:body_len]
        seq = prefix + content + suffix
        if len(seq) < target_len:
            mask_list = [1] * len(seq) + [0] * (target_len - len(seq))
            seq = seq + [pad_id] * (target_len - len(seq))
        else:
            seq = seq[:target_len]
            mask_list = [1] * target_len

        ids = np.asarray([seq], dtype=np.int64)
        mask = np.asarray([mask_list], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": ids}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)

        for _ in range(warmup_runs):
            session.run(None, feeds)

        times_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            session.run(None, feeds)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        latencies[f"len_{target_len}"] = {
            "actual_seq_len": int(ids.shape[1]),
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "mean_ms": round(sum(times_ms) / len(times_ms), 3),
            "p50_ms": round(_percentile(times_ms, 0.50), 3),
            "p95_ms": round(_percentile(times_ms, 0.95), 3),
        }

    return {
        "file_path": str(onnx_path),
        "file_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "load_time_ms": load_ms,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "latencies": latencies,
    }


def _convert_onnx_to_fp16(fp32_path: Path, fp16_path: Path) -> str:
    import onnx

    op_block_list = list(FP16_DEFAULT_OP_BLOCK_LIST)
    model = onnx.load(str(fp32_path))

    try:
        from onnxconverter_common import float16 as occ_fp16

        model_fp16 = occ_fp16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=op_block_list,
        )
        onnx.save(model_fp16, str(fp16_path))
        import onnxruntime as ort
        ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        return "onnxconverter_common_fp16"
    except Exception as occ_err:
        occ_name = type(occ_err).__name__

    try:
        from onnxruntime.transformers import float16 as ort_fp16

        model_fp16 = ort_fp16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=op_block_list,
        )
        onnx.save(model_fp16, str(fp16_path))
        import onnxruntime as ort
        ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
        return f"ort_transformers_fp16_fallback_after:{occ_name}"
    except Exception as ort_err:
        ort_name = type(ort_err).__name__

    # Pure ONNX safe fallback: store large 2D float32 weight tensors in float16 and cast back to FP32.
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    model_fallback = onnx.load(str(fp32_path))
    cast_nodes: list[Any] = []
    converted = 0
    for init in model_fallback.graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2:
            arr = numpy_helper.to_array(init)
            if arr.size >= 1024:
                fp16_name = f"{init.name}__fp16_storage"
                orig_name = init.name
                arr_fp16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                new_tensor = numpy_helper.from_array(arr_fp16, name=fp16_name)
                init.CopyFrom(new_tensor)
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[orig_name],
                        name=f"{orig_name}__cast_fp32",
                        to=TensorProto.FLOAT,
                    )
                )
                converted += 1
    if converted > 0:
        for idx, node in enumerate(cast_nodes):
            model_fallback.graph.node.insert(idx, node)
    onnx.save(model_fallback, str(fp16_path))
    return f"weight_storage_fp16_fallback_after:{occ_name}+{ort_name}"


def _find_classifier_head_nodes(onnx_path: Path) -> list[str]:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    output_names = {out.name for out in model.graph.output}
    excluded: list[str] = []
    seen: set[str] = set()
    for node in model.graph.node:
        name_lower = (node.name or "").lower()
        produces_output = any(o in output_names for o in node.output)
        if (
            "classifier" in name_lower
            or "/head/" in name_lower
            or name_lower.startswith("head")
            or produces_output
        ):
            if node.name and node.name not in seen:
                seen.add(node.name)
                excluded.append(node.name)
    return excluded


def _select_stratified_samples(
    records: Sequence[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or len(records) <= limit:
        return list(records)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_lang[rec.get("lang", "en")].append(rec)
    langs = sorted(by_lang)
    selected: list[dict[str, Any]] = []
    cursor = 0
    while len(selected) < limit:
        progressed = False
        for lang in langs:
            bucket = by_lang[lang]
            if cursor < len(bucket):
                selected.append(bucket[cursor])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        cursor += 1
    return selected


def _quantize_static_qdq_int8(
    fp32_path: Path,
    qdq_path: Path,
    tokenizer: Any,
    val_records: Sequence[dict[str, Any]],
    max_length: int,
    cls_id: int | None,
    sep_id: int | None,
    calib_samples: int = 64,
    calib_method_name: str = "percentile",
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    sess_probe = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in sess_probe.get_inputs()}
    del sess_probe

    samples = _select_stratified_samples(val_records, calib_samples)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    overhead = len(prefix) + len(suffix)
    body_max = max(1, max_length - overhead)

    calib_feeds: list[dict[str, Any]] = []
    for rec in samples:
        ids_raw = [int(x) for x in tokenizer.encode(rec["text"], add_special_tokens=False).ids][:body_max]
        seq = prefix + ids_raw + suffix
        if not seq:
            continue
        input_ids = np.asarray([seq], dtype=np.int64)
        feed: dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in input_names:
            feed["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        calib_feeds.append(feed)

    class _TokenCalibReader(CalibrationDataReader):
        def __init__(self, feeds: Sequence[dict[str, Any]]) -> None:
            self._feeds = list(feeds)
            self._idx = 0

        def get_next(self) -> dict[str, Any] | None:
            if self._idx >= len(self._feeds):
                return None
            item = self._feeds[self._idx]
            self._idx += 1
            return item

        def rewind(self) -> None:
            self._idx = 0

    method_map = {
        "percentile": CalibrationMethod.Percentile,
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
    }
    primary_method = method_map.get(calib_method_name.lower(), CalibrationMethod.Percentile)
    excluded_nodes = _find_classifier_head_nodes(fp32_path)

    with tempfile.TemporaryDirectory(prefix="qdq_prep_") as tmp_dir:
        prep_path = Path(tmp_dir) / "model_prep.onnx"
        model_for_quant = fp32_path
        preprocess_mode = "raw_fp32"
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            try:
                quant_pre_process(
                    input_model_path=str(fp32_path),
                    output_model_path=str(prep_path),
                    skip_symbolic_shape=False,
                )
                model_for_quant = prep_path
                preprocess_mode = "quant_pre_process_symbolic"
            except Exception:
                quant_pre_process(
                    input_model_path=str(fp32_path),
                    output_model_path=str(prep_path),
                    skip_symbolic_shape=True,
                )
                model_for_quant = prep_path
                preprocess_mode = "quant_pre_process_onnx"
        except Exception:
            preprocess_mode = "raw_fp32_no_preprocess"

        used_method = calib_method_name.lower()
        used_per_channel = True
        try:
            quantize_static(
                model_input=str(model_for_quant),
                model_output=str(qdq_path),
                calibration_data_reader=_TokenCalibReader(calib_feeds),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=primary_method,
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=excluded_nodes,
                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
            )
        except Exception as err:
            used_method = f"minmax_fallback_after:{type(err).__name__}"
            try:
                quantize_static(
                    model_input=str(model_for_quant),
                    model_output=str(qdq_path),
                    calibration_data_reader=_TokenCalibReader(calib_feeds),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["MatMul", "Gemm"],
                    nodes_to_exclude=excluded_nodes,
                )
            except Exception:
                used_per_channel = False
                quantize_static(
                    model_input=str(fp32_path),
                    model_output=str(qdq_path),
                    calibration_data_reader=_TokenCalibReader(calib_feeds),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=False,
                    calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["MatMul", "Gemm"],
                    nodes_to_exclude=excluded_nodes,
                )

    return {
        "calib_samples_used": len(calib_feeds),
        "calibrate_method": used_method,
        "per_channel": used_per_channel,
        "preprocess_mode": preprocess_mode,
        "excluded_nodes_count": len(excluded_nodes),
        "excluded_nodes": excluded_nodes,
    }


def _eval_onnx_variant(
    onnx_path: Path,
    tokenizer: Any,
    test_records: Sequence[dict[str, Any]],
    extra_test_records: Sequence[dict[str, Any]],
    golden_records: Sequence[dict[str, Any]],
    label_biases: Sequence[float],
    max_length: int,
    cls_id: int | None,
    sep_id: int | None,
    pad_id: int,
    eval_batch_size: int = 16,
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict[str, Any]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_logits, non_finite_test = _predict_logits_onnx_raw(
        session, tokenizer, test_records, max_length, cls_id, sep_id, pad_id, eval_batch_size
    )
    test_eval_raw = evaluate_predictions(
        test_records, decode_from_logits(test_records, test_logits, (0.0, 0.0, 0.0))
    )
    test_eval = evaluate_predictions(
        test_records, decode_from_logits(test_records, test_logits, label_biases)
    )

    extra_test_eval: dict[str, Any] | None = None
    if extra_test_records:
        extra_logits, _ = _predict_logits_onnx_raw(
            session, tokenizer, extra_test_records, max_length, cls_id, sep_id, pad_id, eval_batch_size
        )
        extra_test_eval = evaluate_predictions(
            extra_test_records, decode_from_logits(extra_test_records, extra_logits, label_biases)
        )

    golden_eval: dict[str, Any] | None = None
    non_finite_golden = 0
    if golden_records:
        golden_logits, non_finite_golden = _predict_logits_onnx_raw(
            session, tokenizer, golden_records, max_length, cls_id, sep_id, pad_id, eval_batch_size
        )
        golden_eval = evaluate_predictions(
            golden_records, decode_from_logits(golden_records, golden_logits, label_biases)
        )

    del session
    sample_texts = [r["text"] for r in test_records[:8]]
    bench = _benchmark_onnx_cpu_raw(
        onnx_path,
        tokenizer,
        sample_texts,
        cls_id,
        sep_id,
        pad_id,
        seq_lengths=(256, 512),
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    return {
        "onnx_path": str(onnx_path),
        "non_finite_logits_test": non_finite_test,
        "non_finite_logits_golden": non_finite_golden,
        "test_eval_raw": test_eval_raw,
        "test_eval": test_eval,
        "extra_test_eval": extra_test_eval,
        "golden_eval": golden_eval,
        "benchmark_cpu": bench,
    }


def run_rescue_mmbert(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    fp32_path = model_dir / "model_fp32.onnx"
    if not fp32_path.exists():
        raise FileNotFoundError(f"Expected FP32 ONNX model at {fp32_path}")

    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Expected tokenizer.json at {tok_path}")

    cfg_path = model_dir / "inference_config.json"
    inf_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    label_biases = inf_cfg.get("label_biases", [0.0, 0.0, 0.0])
    max_length = int(args.max_length or inf_cfg.get("max_length", 512))

    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    cls_id, sep_id, pad_id = _resolve_special_ids_from_raw_tokenizer(tokenizer, inf_cfg)

    val_records = read_jsonl(args.val)
    test_records = read_jsonl(args.test)
    extra_test_records = read_jsonl(args.extra_test) if args.extra_test else []
    golden_records = read_jsonl(args.golden) if args.golden else []

    print("=== [0/2] Evaluating FP32 baseline ===", flush=True)
    fp32_res = _eval_onnx_variant(
        fp32_path,
        tokenizer,
        test_records,
        extra_test_records,
        golden_records,
        label_biases,
        max_length,
        cls_id,
        sep_id,
        pad_id,
        eval_batch_size=args.eval_batch_size,
    )
    fp32_macro = float(fp32_res["test_eval"]["overall"]["macro_f1"])
    print(
        f"FP32 | test_macro_f1={fp32_macro:.4f} | size={fp32_res['benchmark_cpu']['file_size_mb']} MB "
        f"| p50_256={fp32_res['benchmark_cpu']['latencies']['len_256']['p50_ms']} ms "
        f"| peak_rss={fp32_res['benchmark_cpu']['peak_rss_mb']} MB",
        flush=True,
    )

    print("\n=== [1/2] Experiment 1: FP16 ONNX ===", flush=True)
    fp16_path = model_dir / "model_fp16.onnx"
    fp16_mode = _convert_onnx_to_fp16(fp32_path, fp16_path)
    fp16_res = _eval_onnx_variant(
        fp16_path,
        tokenizer,
        test_records,
        extra_test_records,
        golden_records,
        label_biases,
        max_length,
        cls_id,
        sep_id,
        pad_id,
        eval_batch_size=args.eval_batch_size,
    )
    fp16_res["conversion_mode"] = fp16_mode
    fp16_macro = float(fp16_res["test_eval"]["overall"]["macro_f1"])
    print(
        f"FP16 ({fp16_mode}) | test_macro_f1={fp16_macro:.4f} (delta={fp16_macro - fp32_macro:+.4f}) "
        f"| size={fp16_res['benchmark_cpu']['file_size_mb']} MB "
        f"| p50_256={fp16_res['benchmark_cpu']['latencies']['len_256']['p50_ms']} ms "
        f"| peak_rss={fp16_res['benchmark_cpu']['peak_rss_mb']} MB",
        flush=True,
    )

    print("\n=== [2/2] Experiment 2: Static QDQ INT8 ===", flush=True)
    qdq_path = model_dir / "model_static_qdq_int8.onnx"
    qdq_meta = _quantize_static_qdq_int8(
        fp32_path,
        qdq_path,
        tokenizer,
        val_records,
        max_length,
        cls_id,
        sep_id,
        calib_samples=args.calib_samples,
        calib_method_name=args.calib_method,
    )
    qdq_res = _eval_onnx_variant(
        qdq_path,
        tokenizer,
        test_records,
        extra_test_records,
        golden_records,
        label_biases,
        max_length,
        cls_id,
        sep_id,
        pad_id,
        eval_batch_size=args.eval_batch_size,
    )
    qdq_res["quantization_meta"] = qdq_meta
    qdq_macro = float(qdq_res["test_eval"]["overall"]["macro_f1"])
    print(
        f"Static QDQ INT8 ({qdq_meta['calibrate_method']}) | test_macro_f1={qdq_macro:.4f} "
        f"(delta={qdq_macro - fp32_macro:+.4f}) | size={qdq_res['benchmark_cpu']['file_size_mb']} MB "
        f"| p50_256={qdq_res['benchmark_cpu']['latencies']['len_256']['p50_ms']} ms "
        f"| peak_rss={qdq_res['benchmark_cpu']['peak_rss_mb']} MB",
        flush=True,
    )

    def _golden_macro(res: dict[str, Any]) -> float | None:
        g = res.get("golden_eval")
        return float(g["overall"]["macro_f1"]) if g else None

    report: dict[str, Any] = {
        "task": "rescue-mmbert",
        "model_dir": str(model_dir),
        "val_path": args.val,
        "test_path": args.test,
        "extra_test_path": args.extra_test,
        "golden_path": args.golden,
        "label_biases": label_biases,
        "summary": {
            "fp32": {
                "test_macro_f1": fp32_macro,
                "golden_macro_f1": _golden_macro(fp32_res),
                "file_size_mb": fp32_res["benchmark_cpu"]["file_size_mb"],
                "p50_256_ms": fp32_res["benchmark_cpu"]["latencies"]["len_256"]["p50_ms"],
                "p50_512_ms": fp32_res["benchmark_cpu"]["latencies"]["len_512"]["p50_ms"],
                "peak_rss_mb": fp32_res["benchmark_cpu"]["peak_rss_mb"],
            },
            "fp16": {
                "conversion_mode": fp16_mode,
                "test_macro_f1": fp16_macro,
                "delta_vs_fp32": round(fp16_macro - fp32_macro, 6),
                "golden_macro_f1": _golden_macro(fp16_res),
                "file_size_mb": fp16_res["benchmark_cpu"]["file_size_mb"],
                "p50_256_ms": fp16_res["benchmark_cpu"]["latencies"]["len_256"]["p50_ms"],
                "p50_512_ms": fp16_res["benchmark_cpu"]["latencies"]["len_512"]["p50_ms"],
                "peak_rss_mb": fp16_res["benchmark_cpu"]["peak_rss_mb"],
            },
            "static_qdq_int8": {
                "calibrate_method": qdq_meta["calibrate_method"],
                "calib_samples": qdq_meta["calib_samples_used"],
                "test_macro_f1": qdq_macro,
                "delta_vs_fp32": round(qdq_macro - fp32_macro, 6),
                "golden_macro_f1": _golden_macro(qdq_res),
                "file_size_mb": qdq_res["benchmark_cpu"]["file_size_mb"],
                "p50_256_ms": qdq_res["benchmark_cpu"]["latencies"]["len_256"]["p50_ms"],
                "p50_512_ms": qdq_res["benchmark_cpu"]["latencies"]["len_512"]["p50_ms"],
                "peak_rss_mb": qdq_res["benchmark_cpu"]["peak_rss_mb"],
            },
        },
        "fp32": fp32_res,
        "fp16": fp16_res,
        "static_qdq_int8": qdq_res,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved rescue-mmbert report to {out_path}", flush=True)

    if args.hf_repo:
        upload_dir_to_hf(model_dir, args.hf_repo, args.hf_subdir)
    return 0


def _measure_unk_rate(tokenizer: Any, records: Sequence[dict[str, Any]], unk_id: int) -> dict[str, Any]:
    total_tokens = 0
    unk_tokens = 0
    for rec in records:
        ids = tokenizer.encode(rec["text"], add_special_tokens=False).ids
        total_tokens += len(ids)
        unk_tokens += sum(1 for tid in ids if tid == unk_id)
    return {
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "unk_rate": round(unk_tokens / total_tokens, 6) if total_tokens > 0 else 0.0,
    }


def _export_fp32_onnx_raw(
    model_cpu: Any,
    tokenizer: Any,
    onnx_path: Path,
    cls_id: int | None,
    sep_id: int | None,
    opset: int,
) -> str:
    import inspect
    import torch

    class OnnxLogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = OnnxLogitsWrapper(model_cpu).cpu().eval()
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    body = [int(x) for x in tokenizer.encode("Chunk Reader highlights one idea unit at a time.", add_special_tokens=False).ids][:60]
    seq = prefix + body + suffix
    ids_cpu = torch.tensor([seq], dtype=torch.int64)
    mask_cpu = torch.ones_like(ids_cpu, dtype=torch.int64)

    export_sig = inspect.signature(torch.onnx.export).parameters
    kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch", 1: "seq_len"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in export_sig:
        kwargs["dynamo"] = False

    try:
        with torch.no_grad():
            torch.onnx.export(wrapper, (ids_cpu, mask_cpu), str(onnx_path), **kwargs)
        return "legacy_torchscript"
    except Exception as legacy_err:
        if "dynamo" not in export_sig:
            raise
        dynamo_kwargs: dict[str, Any] = {
            "input_names": ["input_ids", "attention_mask"],
            "output_names": ["logits"],
            "opset_version": max(opset, 18),
            "dynamo": True,
        }
        try:
            batch_dim = torch.export.Dim("batch", min=1, max=64)
            seq_dim = torch.export.Dim("seq_len", min=2, max=2048)
            dynamo_kwargs["dynamic_shapes"] = {
                "input_ids": {0: batch_dim, 1: seq_dim},
                "attention_mask": {0: batch_dim, 1: seq_dim},
            }
        except Exception:
            pass
        with torch.no_grad():
            torch.onnx.export(wrapper, (ids_cpu, mask_cpu), str(onnx_path), **dynamo_kwargs)
        return f"dynamo_fallback_after:{type(legacy_err).__name__}"


def run_prune_minilm(args: argparse.Namespace) -> int:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForTokenClassification

    t0 = time.perf_counter()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_out_dir = output_dir / "best_model"
    best_out_dir.mkdir(parents=True, exist_ok=True)

    src_model_dir = model_dir / "best_model" if (model_dir / "best_model").is_dir() else model_dir
    tok_src_path = model_dir / "tokenizer.json"
    if not tok_src_path.exists():
        tok_src_path = src_model_dir / "tokenizer.json"
    if not tok_src_path.exists():
        raise FileNotFoundError(f"Expected tokenizer.json in {model_dir} or {src_model_dir}")

    inf_cfg_path = model_dir / "inference_config.json"
    src_inf_cfg = (
        json.loads(inf_cfg_path.read_text(encoding="utf-8")) if inf_cfg_path.exists() else {}
    )
    label_biases = src_inf_cfg.get("label_biases", [0.0, 0.0, 0.0])
    max_length = int(args.max_length or src_inf_cfg.get("max_length", 512))

    orig_tok_json = json.loads(tok_src_path.read_text(encoding="utf-8"))
    orig_tokenizer = Tokenizer.from_file(str(tok_src_path))
    orig_tokenizer.no_truncation()
    orig_tokenizer.no_padding()

    print("=== [1/5] Counting 9-language corpus token frequencies ===", flush=True)
    token_counts: Counter[int] = Counter()
    corpora_records_count = 0
    for corpus_path in args.corpora:
        recs = read_jsonl(corpus_path)
        corpora_records_count += len(recs)
        for rec in recs:
            text = rec.get("text", "")
            if text:
                token_counts.update(orig_tokenizer.encode(text, add_special_tokens=False).ids)

    pruned_tok_json, kept_ids, prune_stats = prune_unigram_tokenizer_json(
        orig_tok_json, token_counts, args.target_vocab
    )
    print(
        f"Pruned vocab: {prune_stats['orig_vocab_size']} -> {prune_stats['pruned_vocab_size']} "
        f"(-{prune_stats['vocab_reduction_pct']}%) | corpus_coverage={prune_stats['corpus_occurrence_coverage']:.4f}",
        flush=True,
    )

    pruned_tok_str = json.dumps(pruned_tok_json, ensure_ascii=False)
    pruned_tokenizer = Tokenizer.from_str(pruned_tok_str)
    pruned_tokenizer.no_truncation()
    pruned_tokenizer.no_padding()

    new_cls_id, new_sep_id, new_pad_id = _resolve_special_ids_from_raw_tokenizer(pruned_tokenizer)
    new_unk_id = int(pruned_tok_json["model"].get("unk_id", 3))
    orig_unk_id = int(orig_tok_json["model"].get("unk_id", 3))

    test_records = read_jsonl(args.test)
    extra_test_records = read_jsonl(args.extra_test) if args.extra_test else []
    golden_records = read_jsonl(args.golden) if args.golden else []

    unk_report: dict[str, Any] = {
        "test_orig": _measure_unk_rate(orig_tokenizer, test_records, orig_unk_id),
        "test_pruned": _measure_unk_rate(pruned_tokenizer, test_records, new_unk_id),
    }
    if extra_test_records:
        unk_report["extra_test_orig"] = _measure_unk_rate(orig_tokenizer, extra_test_records, orig_unk_id)
        unk_report["extra_test_pruned"] = _measure_unk_rate(pruned_tokenizer, extra_test_records, new_unk_id)
    if golden_records:
        unk_report["golden_orig"] = _measure_unk_rate(orig_tokenizer, golden_records, orig_unk_id)
        unk_report["golden_pruned"] = _measure_unk_rate(pruned_tokenizer, golden_records, new_unk_id)
    print(f"<unk> verification: test_pruned={unk_report['test_pruned']}", flush=True)

    print("\n=== [2/5] Slicing embedding matrix & saving pruned PyTorch model ===", flush=True)
    try:
        model = AutoModelForTokenClassification.from_pretrained(str(src_model_dir), use_kernels=False)
    except TypeError:
        model = AutoModelForTokenClassification.from_pretrained(str(src_model_dir))
    old_emb = model.get_input_embeddings()
    old_vocab_rows, hidden_dim = old_emb.weight.shape
    if max(kept_ids) >= old_vocab_rows:
        raise ValueError(
            f"kept_ids contains ID {max(kept_ids)} >= embedding rows {old_vocab_rows}"
        )

    kept_tensor = torch.tensor(kept_ids, dtype=torch.long)
    new_emb = torch.nn.Embedding(len(kept_ids), hidden_dim)
    with torch.no_grad():
        new_emb.weight.copy_(old_emb.weight.data[kept_tensor])
    model.set_input_embeddings(new_emb)

    model.config.vocab_size = len(kept_ids)
    model.config.pad_token_id = new_pad_id
    if new_cls_id is not None:
        model.config.bos_token_id = new_cls_id
    if new_sep_id is not None:
        model.config.eos_token_id = new_sep_id
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID

    model.save_pretrained(str(best_out_dir))

    for dst in (output_dir / "tokenizer.json", best_out_dir / "tokenizer.json"):
        dst.write_text(pruned_tok_str, encoding="utf-8")

    tok_cfg_src = model_dir / "tokenizer_config.json"
    if not tok_cfg_src.exists():
        tok_cfg_src = src_model_dir / "tokenizer_config.json"
    if tok_cfg_src.exists():
        tok_cfg = json.loads(tok_cfg_src.read_text(encoding="utf-8"))
        tok_cfg["unk_id"] = new_unk_id
        tok_cfg_text = json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n"
        (output_dir / "tokenizer_config.json").write_text(tok_cfg_text, encoding="utf-8")
        (best_out_dir / "tokenizer_config.json").write_text(tok_cfg_text, encoding="utf-8")

    print("\n=== [3/5] Evaluating pruned PyTorch model ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    pt_test_logits = _predict_logits_pytorch_raw(
        model, pruned_tokenizer, test_records, device, max_length, new_cls_id, new_sep_id, new_pad_id
    )
    pt_test_eval_raw = evaluate_predictions(
        test_records, decode_from_logits(test_records, pt_test_logits, (0.0, 0.0, 0.0))
    )
    pt_test_eval = evaluate_predictions(
        test_records, decode_from_logits(test_records, pt_test_logits, label_biases)
    )

    pt_extra_eval: dict[str, Any] | None = None
    if extra_test_records:
        pt_extra_logits = _predict_logits_pytorch_raw(
            model, pruned_tokenizer, extra_test_records, device, max_length, new_cls_id, new_sep_id, new_pad_id
        )
        pt_extra_eval = evaluate_predictions(
            extra_test_records, decode_from_logits(extra_test_records, pt_extra_logits, label_biases)
        )

    pt_golden_eval: dict[str, Any] | None = None
    if golden_records:
        pt_golden_logits = _predict_logits_pytorch_raw(
            model, pruned_tokenizer, golden_records, device, max_length, new_cls_id, new_sep_id, new_pad_id
        )
        pt_golden_eval = evaluate_predictions(
            golden_records, decode_from_logits(golden_records, pt_golden_logits, label_biases)
        )

    print("\n=== [4/5] Exporting FP32 ONNX & Quantizing INT8 ===", flush=True)
    model_cpu = model.cpu().eval()
    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / "model_int8.onnx"
    export_mode = _export_fp32_onnx_raw(
        model_cpu, pruned_tokenizer, fp32_path, new_cls_id, new_sep_id, opset=args.opset
    )
    quant_mode = _quantize_int8(fp32_path, int8_path)

    inference_config: dict[str, Any] = {
        "model_name": src_inf_cfg.get("model_name", "microsoft/Multilingual-MiniLM-L12-H384"),
        "pruned_vocab_size": len(kept_ids),
        "orig_vocab_size": prune_stats["orig_vocab_size"],
        "max_length": max_length,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "label2id": LABEL2ID,
        "label_biases": label_biases,
        "temperature": float(src_inf_cfg.get("temperature", 1.0)),
        "cls_token_id": new_cls_id,
        "sep_token_id": new_sep_id,
        "pad_token_id": new_pad_id,
        "window": max_length,
        "stride": int(src_inf_cfg.get("stride", 256)),
        "margin": int(src_inf_cfg.get("margin", 64)),
        "onnx_fp32": fp32_path.name,
        "onnx_int8": int8_path.name,
    }
    (output_dir / "inference_config.json").write_text(
        json.dumps(inference_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== [5/5] Evaluating & Benchmarking Pruned FP32 + INT8 ONNX ===", flush=True)
    fp32_res = _eval_onnx_variant(
        fp32_path,
        pruned_tokenizer,
        test_records,
        extra_test_records,
        golden_records,
        label_biases,
        max_length,
        new_cls_id,
        new_sep_id,
        new_pad_id,
    )
    int8_res = _eval_onnx_variant(
        int8_path,
        pruned_tokenizer,
        test_records,
        extra_test_records,
        golden_records,
        label_biases,
        max_length,
        new_cls_id,
        new_sep_id,
        new_pad_id,
    )

    pt_macro = float(pt_test_eval["overall"]["macro_f1"])
    fp32_macro = float(fp32_res["test_eval"]["overall"]["macro_f1"])
    int8_macro = float(int8_res["test_eval"]["overall"]["macro_f1"])
    print(
        f"Pruned MiniLM | PT={pt_macro:.4f} | FP32={fp32_macro:.4f} ({fp32_res['benchmark_cpu']['file_size_mb']} MB) "
        f"| INT8={int8_macro:.4f} ({int8_res['benchmark_cpu']['file_size_mb']} MB, "
        f"p50_256={int8_res['benchmark_cpu']['latencies']['len_256']['p50_ms']} ms)",
        flush=True,
    )

    report: dict[str, Any] = {
        "task": "prune-minilm",
        "source_model_dir": str(model_dir),
        "output_dir": str(output_dir),
        "corpora": list(args.corpora),
        "corpora_records_count": corpora_records_count,
        "target_vocab": args.target_vocab,
        "prune_stats": prune_stats,
        "special_token_ids": {
            "cls_token_id": new_cls_id,
            "sep_token_id": new_sep_id,
            "pad_token_id": new_pad_id,
            "unk_token_id": new_unk_id,
        },
        "unk_verification": unk_report,
        "export_mode": export_mode,
        "quant_mode": quant_mode,
        "macro_f1_summary": {
            "test_pytorch": pt_macro,
            "test_onnx_fp32": fp32_macro,
            "test_onnx_int8": int8_macro,
            "extra_test_pytorch": float(pt_extra_eval["overall"]["macro_f1"]) if pt_extra_eval else None,
            "extra_test_onnx_fp32": float(fp32_res["extra_test_eval"]["overall"]["macro_f1"]) if fp32_res["extra_test_eval"] else None,
            "extra_test_onnx_int8": float(int8_res["extra_test_eval"]["overall"]["macro_f1"]) if int8_res["extra_test_eval"] else None,
            "golden_pytorch": float(pt_golden_eval["overall"]["macro_f1"]) if pt_golden_eval else None,
            "golden_onnx_fp32": float(fp32_res["golden_eval"]["overall"]["macro_f1"]) if fp32_res["golden_eval"] else None,
            "golden_onnx_int8": float(int8_res["golden_eval"]["overall"]["macro_f1"]) if int8_res["golden_eval"] else None,
            "int8_file_size_mb": int8_res["benchmark_cpu"]["file_size_mb"],
            "fp32_file_size_mb": fp32_res["benchmark_cpu"]["file_size_mb"],
            "peak_rss_mb": int8_res["benchmark_cpu"]["peak_rss_mb"],
        },
        "pytorch": {
            "test_eval_raw": pt_test_eval_raw,
            "test_eval": pt_test_eval,
            "extra_test_eval": pt_extra_eval,
            "golden_eval": pt_golden_eval,
        },
        "onnx_fp32": fp32_res,
        "onnx_int8": int8_res,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    report_path = output_dir / "prune_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved prune report to {report_path}", flush=True)

    if args.hf_repo:
        hf_upload = upload_dir_to_hf(output_dir, args.hf_repo, args.hf_subdir)
        report["hf_upload"] = hf_upload
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def _concat_paragraph_records(
    recs: Sequence[dict[str, Any]],
    lang: str,
    doc_name: str,
    *,
    is_cycled: bool = False,
) -> dict[str, Any]:
    sep = " " if lang in SPACED_LANGS else ""
    parts: list[str] = []
    breaks: list[dict[str, int]] = []
    source_ids: list[str] = []
    cursor = 0

    for idx, rec in enumerate(recs):
        raw_text = str(rec["text"])
        ltrim = len(raw_text) - len(raw_text.lstrip())
        clean = raw_text.strip()
        if not clean:
            continue
        if parts:
            # Exact paragraph-join boundary sits at end of previous paragraph (level 2).
            if not breaks or breaks[-1]["char_idx"] != cursor:
                breaks.append({"char_idx": cursor, "level": 2})
            else:
                breaks[-1]["level"] = 2
            parts.append(sep)
            cursor += len(sep)

        for b in rec.get("breaks", ()):
            shifted = int(b["char_idx"]) - ltrim
            if 0 < shifted < len(clean):
                breaks.append({"char_idx": cursor + shifted, "level": int(b["level"])})
        parts.append(clean)
        cursor += len(clean)
        source_ids.append(str(rec.get("id", f"rec-{idx}")))

    # Deduplicate any identical char_idx keeping max level.
    by_idx: dict[int, int] = {}
    for b in breaks:
        ci = b["char_idx"]
        lv = b["level"]
        if 0 < ci < cursor and lv > by_idx.get(ci, 0):
            by_idx[ci] = lv

    return {
        "id": doc_name,
        "lang": lang,
        "text": "".join(parts),
        "breaks": [{"char_idx": ci, "level": by_idx[ci]} for ci in sorted(by_idx)],
        "source_record_ids": source_ids,
        "is_cycled": is_cycled,
    }


def build_long_documents(
    records: Sequence[dict[str, Any]],
    token_counter_fn: Callable[[str], int],
    *,
    min_tokens: int = 700,
    min_docs_per_lang: int = 2,
) -> list[dict[str, Any]]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_lang[str(rec["lang"])].append(rec)

    long_docs: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        lang_recs = by_lang[lang]
        if not lang_recs:
            continue

        # Order paragraphs so same-doc_id records are adjacent, largest same-doc groups first.
        by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for i, rec in enumerate(lang_recs):
            key = str(rec.get("doc_id") or f"single-{i}")
            by_doc[key].append(rec)
        ordered: list[dict[str, Any]] = []
        for doc_key in sorted(by_doc, key=lambda k: (-len(by_doc[k]), k)):
            ordered.extend(by_doc[doc_key])

        tok_lens = [max(1, int(token_counter_fn(str(r["text"])))) for r in ordered]

        # Pass 1: non-overlapping greedy packing >= min_tokens.
        non_overlapping: list[dict[str, Any]] = []
        cur_batch: list[dict[str, Any]] = []
        cur_tokens = 0
        for rec, n_tok in zip(ordered, tok_lens):
            cur_batch.append(rec)
            cur_tokens += n_tok
            if cur_tokens >= min_tokens:
                doc = _concat_paragraph_records(
                    cur_batch,
                    lang,
                    f"long-{lang}-{len(non_overlapping) + 1:02d}",
                    is_cycled=False,
                )
                doc["token_count"] = int(token_counter_fn(doc["text"]))
                if doc["token_count"] >= min_tokens:
                    non_overlapping.append(doc)
                    cur_batch = []
                    cur_tokens = 0

        long_docs.extend(non_overlapping)

        # Pass 2: if a small test set yielded fewer than min_docs_per_lang docs for this lang,
        # emit deterministic rotated wraps (marked is_cycled=True) so all 9 langs reach >= min_docs_per_lang.
        n_have = len(non_overlapping)
        n_recs = len(ordered)
        for extra_i in range(n_have, min_docs_per_lang):
            start_offset = (extra_i * max(1, n_recs // max(1, min_docs_per_lang))) % n_recs
            batch: list[dict[str, Any]] = []
            acc_tok = 0
            idx = start_offset
            # Bound loop to avoid pathological empty inputs.
            for _ in range(max(n_recs * 8, 64)):
                batch.append(ordered[idx % n_recs])
                acc_tok += tok_lens[idx % n_recs]
                idx += 1
                if acc_tok >= min_tokens:
                    candidate = _concat_paragraph_records(
                        batch,
                        lang,
                        f"long-{lang}-{extra_i + 1:02d}",
                        is_cycled=True,
                    )
                    actual_tok = int(token_counter_fn(candidate["text"]))
                    if actual_tok >= min_tokens:
                        candidate["token_count"] = actual_tok
                        long_docs.append(candidate)
                        break

    return long_docs


def find_seam_token_indices(windows: Sequence[tuple[int, int, int, int]]) -> list[int]:
    if len(windows) <= 1:
        return []
    return [int(windows[i][3]) for i in range(len(windows) - 1)]


def _map_break_to_token_index(
    text: str,
    trimmed_tokens: Sequence[tuple[int, int, int]],
    char_idx: int,
) -> int | None:
    c = min(int(char_idx), len(text))
    while c > 0 and text[c - 1].isspace():
        c -= 1
    if c <= 0:
        return None
    exact: int | None = None
    straddle: int | None = None
    for tok_idx, ts, te in trimmed_tokens:
        if te == c:
            exact = tok_idx
        elif ts < c < te:
            straddle = tok_idx
    if exact is not None:
        return exact
    if straddle is not None:
        return straddle
    # Fallback: nearest token ending at or before c.
    nearest: int | None = None
    for tok_idx, _, te in trimmed_tokens:
        if te <= c:
            nearest = tok_idx
        else:
            break
    return nearest


def filter_seam_zone_breaks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    breaks: Sequence[dict[str, int]],
    seam_token_indices: Sequence[int],
    margin: int = 64,
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    if not seam_token_indices:
        return [], [dict(b) for b in breaks]

    trimmed_tokens: list[tuple[int, int, int]] = []
    for tok_idx, (s, e) in enumerate(offsets):
        ts, te = _trimmed_span(text, s, e)
        if ts < te:
            trimmed_tokens.append((tok_idx, ts, te))

    seam_breaks: list[dict[str, int]] = []
    interior_breaks: list[dict[str, int]] = []
    for b in breaks:
        tok_idx = _map_break_to_token_index(text, trimmed_tokens, int(b["char_idx"]))
        in_seam = tok_idx is not None and any(
            abs(tok_idx - seam_tok) <= margin for seam_tok in seam_token_indices
        )
        if in_seam:
            seam_breaks.append({"char_idx": int(b["char_idx"]), "level": int(b["level"])})
        else:
            interior_breaks.append({"char_idx": int(b["char_idx"]), "level": int(b["level"])})
    return seam_breaks, interior_breaks


def evaluate_seam_documents(
    docs: Sequence[dict[str, Any]],
    pred_breaks_list: Sequence[list[dict[str, int]]],
    offsets_list: Sequence[Sequence[tuple[int, int]]],
    seam_indices_list: Sequence[Sequence[int]],
    *,
    margin: int = 64,
) -> dict[str, Any]:
    overall_eval = evaluate_predictions(docs, pred_breaks_list)

    seam_gold_docs: list[dict[str, Any]] = []
    seam_pred_list: list[list[dict[str, int]]] = []
    interior_gold_docs: list[dict[str, Any]] = []
    interior_pred_list: list[list[dict[str, int]]] = []

    total_seams = 0
    seam_gold_count = 0
    seam_pred_count = 0

    for doc, pred_breaks, offsets, seam_indices in zip(
        docs, pred_breaks_list, offsets_list, seam_indices_list
    ):
        total_seams += len(seam_indices)
        g_seam, g_int = filter_seam_zone_breaks(
            doc["text"], offsets, doc["breaks"], seam_indices, margin=margin
        )
        p_seam, p_int = filter_seam_zone_breaks(
            doc["text"], offsets, pred_breaks, seam_indices, margin=margin
        )
        seam_gold_count += len(g_seam)
        seam_pred_count += len(p_seam)

        seam_gold_docs.append({**doc, "breaks": g_seam})
        seam_pred_list.append(p_seam)
        interior_gold_docs.append({**doc, "breaks": g_int})
        interior_pred_list.append(p_int)

    seam_eval = evaluate_predictions(seam_gold_docs, seam_pred_list)
    interior_eval = evaluate_predictions(interior_gold_docs, interior_pred_list)

    seam_macro = float(seam_eval["overall"]["macro_f1"])
    int_macro = float(interior_eval["overall"]["macro_f1"])
    seam_unlab = float(seam_eval["overall"]["unlabeled"]["f1"])
    int_unlab = float(interior_eval["overall"]["unlabeled"]["f1"])

    return {
        "num_docs": len(docs),
        "total_seams": total_seams,
        "seam_margin_tokens": margin,
        "seam_gold_breaks": seam_gold_count,
        "seam_pred_breaks": seam_pred_count,
        "overall_eval": overall_eval,
        "seam_zone_eval": seam_eval,
        "interior_zone_eval": interior_eval,
        "summary": {
            "overall_unlabeled_f1": overall_eval["overall"]["unlabeled"]["f1"],
            "overall_macro_f1": overall_eval["overall"]["macro_f1"],
            "seam_zone_unlabeled_f1": seam_unlab,
            "seam_zone_macro_f1": seam_macro,
            "interior_unlabeled_f1": int_unlab,
            "interior_macro_f1": int_macro,
            "seam_minus_interior_unlabeled_f1": round(seam_unlab - int_unlab, 6),
            "seam_minus_interior_macro_f1": round(seam_macro - int_macro, 6),
        },
    }


def run_seam_eval(args: argparse.Namespace) -> int:
    from chunker.inference import OnnxChunker

    t0 = time.perf_counter()
    chunker = OnnxChunker(
        args.model_dir,
        model_file=args.model_file,
        window=args.window,
        stride=args.stride,
        margin=args.margin,
    )
    test_records = read_jsonl(args.test)

    def _tok_count(text: str) -> int:
        return len(chunker.tokenizer.encode(text, add_special_tokens=False).ids)

    long_docs = build_long_documents(
        test_records,
        _tok_count,
        min_tokens=args.min_tokens,
        min_docs_per_lang=args.min_docs_per_lang,
    )
    if not long_docs:
        raise RuntimeError(f"Could not build any >={args.min_tokens}-token documents from {args.test}")

    special_overhead = (1 if chunker.cls_token_id is not None else 0) + (
        1 if chunker.sep_token_id is not None else 0
    )
    content_window = max(1, chunker.window - special_overhead)
    effective_margin = min(chunker.margin, max(0, (content_window - 1) // 2))
    effective_stride = min(chunker.stride, max(1, content_window - 2 * effective_margin))

    pred_breaks_list: list[list[dict[str, int]]] = []
    offsets_list: list[list[tuple[int, int]]] = []
    seam_indices_list: list[list[int]] = []
    token_counts: list[int] = []

    for doc in long_docs:
        enc = chunker.tokenizer.encode(doc["text"], add_special_tokens=False)
        n_tok = len(enc.ids)
        token_counts.append(n_tok)
        offsets_list.append([tuple(p) for p in enc.offsets])
        windows = compute_windows(
            n_tok, window=content_window, stride=effective_stride, margin=effective_margin
        )
        seam_indices_list.append(find_seam_token_indices(windows))
        res = chunker.predict(doc["text"], doc["lang"])
        pred_breaks_list.append(res["breaks"])

    seam_results = evaluate_seam_documents(
        long_docs,
        pred_breaks_list,
        offsets_list,
        seam_indices_list,
        margin=args.margin,
    )
    report: dict[str, Any] = {
        "task": "seam-eval",
        "model_dir": str(args.model_dir),
        "model_file": chunker.onnx_path.name,
        "test_path": args.test,
        "window_config": {
            "window": args.window,
            "content_window": content_window,
            "stride": effective_stride,
            "margin": effective_margin,
        },
        "doc_stats": {
            "num_docs": len(long_docs),
            "langs_covered": sorted({d["lang"] for d in long_docs}),
            "cycled_docs": sum(1 for d in long_docs if d.get("is_cycled")),
            "min_tokens": min(token_counts),
            "median_tokens": _percentile(token_counts, 0.50),
            "max_tokens": max(token_counts),
        },
        **seam_results,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    print(
        f"seam-eval ({report['doc_stats']['num_docs']} docs, {report['total_seams']} seams) | "
        f"overall_macro={s['overall_macro_f1']:.4f} | seam_macro={s['seam_zone_macro_f1']:.4f} | "
        f"interior_macro={s['interior_macro_f1']:.4f} | delta={s['seam_minus_interior_macro_f1']:+.4f}",
        flush=True,
    )
    print(f"Saved seam-eval report to {out_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 quantization rescue (mmBERT), 9-language vocab pruning (MiniLM), and sliding-window seam-F1 benchmark."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rescue = sub.add_parser(
        "rescue-mmbert",
        help="Run FP16 ONNX and Static QDQ INT8 quantization rescue experiments on mmBERT-small.",
    )
    p_rescue.add_argument("--model-dir", required=True, help="Directory with model_fp32.onnx and tokenizer.json.")
    p_rescue.add_argument("--val", required=True, help="Validation JSONL used for Static QDQ calibration.")
    p_rescue.add_argument("--test", required=True, help="Test JSONL.")
    p_rescue.add_argument("--extra-test", default=None, help="Optional extra test JSONL (e.g., v1 test set).")
    p_rescue.add_argument("--golden", default=None, help="Optional golden JSONL.")
    p_rescue.add_argument("--output-json", required=True, help="Output path for rescue JSON report.")
    p_rescue.add_argument("--calib-samples", type=int, default=64)
    p_rescue.add_argument("--calib-method", choices=("percentile", "minmax", "entropy"), default="percentile")
    p_rescue.add_argument("--max-length", type=int, default=512)
    p_rescue.add_argument("--eval-batch-size", type=int, default=16)
    p_rescue.add_argument("--hf-repo", default=None)
    p_rescue.add_argument("--hf-subdir", default=None)

    p_prune = sub.add_parser(
        "prune-minilm",
        help="Prune Multilingual-MiniLM vocabulary to 9 target languages and export/quantize ONNX.",
    )
    p_prune.add_argument("--model-dir", required=True, help="Source trained MiniLM directory with best_model/ and tokenizer.json.")
    p_prune.add_argument("--corpora", nargs="+", required=True, help="One or more JSONL corpus paths covering all 9 languages.")
    p_prune.add_argument("--test", required=True, help="Test JSONL.")
    p_prune.add_argument("--extra-test", default=None, help="Optional extra test JSONL (e.g., v1 test set).")
    p_prune.add_argument("--golden", default=None, help="Optional golden JSONL.")
    p_prune.add_argument("--target-vocab", type=int, default=45000)
    p_prune.add_argument("--output-dir", required=True, help="Destination directory for pruned model and reports.")
    p_prune.add_argument("--max-length", type=int, default=512)
    p_prune.add_argument("--opset", type=int, default=17)
    p_prune.add_argument("--hf-repo", default=None)
    p_prune.add_argument("--hf-subdir", default=None)

    p_seam = sub.add_parser(
        "seam-eval",
        help="Evaluate sliding-window center-trust stitching on >700-token docs and measure seam-zone F1.",
    )
    p_seam.add_argument("--model-dir", required=True, help="Model directory for OnnxChunker.")
    p_seam.add_argument("--model-file", default=None, help="Optional ONNX filename inside --model-dir.")
    p_seam.add_argument("--test", required=True, help="Test JSONL used to build >700-token documents.")
    p_seam.add_argument("--output-json", required=True, help="Output path for seam-eval JSON report.")
    p_seam.add_argument("--min-tokens", type=int, default=700)
    p_seam.add_argument("--min-docs-per-lang", type=int, default=2)
    p_seam.add_argument("--window", type=int, default=512)
    p_seam.add_argument("--stride", type=int, default=256)
    p_seam.add_argument("--margin", type=int, default=64)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rescue-mmbert":
        return run_rescue_mmbert(args)
    if args.command == "prune-minilm":
        return run_prune_minilm(args)
    if args.command == "seam-eval":
        return run_seam_eval(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
