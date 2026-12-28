from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any

DEFAULT_MODELS: tuple[str, ...] = (
    "microsoft/Multilingual-MiniLM-L12-H384",
    "jhu-clsp/mmBERT-small",
)

ID2LABEL: dict[int, str] = {0: "O", 1: "B_L1", 2: "B_L2"}
LABEL2ID: dict[str, int] = {"O": 0, "B_L1": 1, "B_L2": 2}
SPACED_LANGS: frozenset[str] = frozenset({"en", "es", "fr", "de", "it", "pt", "ko"})
CLOSING_PUNCT: frozenset[str] = frozenset(".,;:!?)]}»」』）。、，；：！？…》】〉〕”’")
UNAMBIGUOUS_OPENING_PUNCT: frozenset[str] = frozenset("([{«「『（《¡¿【〈〔“")
AMBIGUOUS_QUOTES: frozenset[str] = frozenset({"\"", "'"})

# Marked probes covering all 9 target languages plus emoji (U+1F600) and astral CJK (U+20000).
SMOKE_PROBES: tuple[dict[str, str], ...] = (
    {
        "id": "en-doc",
        "lang": "en",
        "marked": "Chunk Reader| highlights one idea unit| at a time.|| It keeps the original DOM.",
    },
    {
        "id": "es-1",
        "lang": "es",
        "marked": "Una biblioteca moderna| ofrece acceso abierto| al conocimiento.|| Muchos lectores la visitan cada día.",
    },
    {
        "id": "fr-1",
        "lang": "fr",
        "marked": "L'hiver arrive vite| dans les montagnes,|| mais les villages restent lumineux.",
    },
    {
        "id": "de-1",
        "lang": "de",
        "marked": "Die Donaudampfschifffahrt| verbindet historische Städte,|| während Reisende die Landschaft genießen.",
    },
    {
        "id": "it-1",
        "lang": "it",
        "marked": "Il caffè espresso| nasce in Italia,|| ma oggi è diffuso in tutto il mondo.",
    },
    {
        "id": "pt-1",
        "lang": "pt",
        "marked": "A leitura atenta| melhora a compreensão| de textos longos.|| Cada frase ganha clareza.",
    },
    {
        "id": "ko-1",
        "lang": "ko",
        "marked": "도서관은 다양한 자료를| 체계적으로 보존하고,|| 시민들에게 열린 배움터를 제공한다.",
    },
    {
        "id": "ja-1",
        "lang": "ja",
        "marked": "図書館とは、|さまざまな資料を収集し、||利用者に提供する機関である。",
    },
    {
        "id": "zh-1",
        "lang": "zh",
        "marked": "图书馆是收集并保存文献的机构，||在知识传播中发挥着重要作用。",
    },
    {
        "id": "astral-emoji",
        "lang": "en",
        "marked": "Read 😀 fast now.|| 𠀀漢字を学ぶ| carefully today.",
    },
)


def parse_marked_probe(marked: str) -> tuple[str, list[dict[str, int]]]:
    buf: list[str] = []
    breaks: list[dict[str, int]] = []
    i = 0
    n = len(marked)
    while i < n:
        if marked[i] == "|":
            j = i
            while j < n and marked[j] == "|":
                j += 1
            level = 2 if (j - i) >= 2 else 1
            breaks.append({"char_idx": len(buf), "level": level})
            i = j
        else:
            buf.append(marked[i])
            i += 1
    return "".join(buf), breaks


def _trimmed_span(text: str, start: int, end: int) -> tuple[int, int]:
    n = len(text)
    ts = max(0, min(start, n))
    te = max(ts, min(end, n))
    while ts < te and text[ts].isspace():
        ts += 1
    while te > ts and text[te - 1].isspace():
        te -= 1
    return ts, te


def align_char_breaks_to_tokens(
    text: str,
    offsets: list[tuple[int, int]],
    breaks: list[dict[str, int]],
    special_tokens_mask: list[int] | None = None,
) -> list[int]:
    labels: list[int] = []
    trimmed_tokens: list[tuple[int, int, int]] = []
    for tok_idx, (s, e) in enumerate(offsets):
        is_special = (s == 0 and e == 0) or (
            special_tokens_mask is not None and bool(special_tokens_mask[tok_idx])
        )
        if is_special:
            labels.append(-100)
            continue
        labels.append(0)
        ts, te = _trimmed_span(text, s, e)
        if ts < te:
            trimmed_tokens.append((tok_idx, ts, te))

    text_len = len(text)
    for b in breaks:
        c = min(int(b["char_idx"]), text_len)
        level = int(b["level"])
        while c > 0 and text[c - 1].isspace():
            c -= 1
        if c <= 0:
            continue
        exact_tok: int | None = None
        straddle_tok: int | None = None
        for tok_idx, ts, te in trimmed_tokens:
            if te == c:
                exact_tok = tok_idx
            elif ts < c < te:
                straddle_tok = tok_idx
        chosen = exact_tok if exact_tok is not None else straddle_tok
        if chosen is not None:
            labels[chosen] = max(labels[chosen], level)

    return labels


def _is_closing_quote_at(text: str, idx: int) -> bool:
    n = len(text)
    if idx >= n or text[idx] not in AMBIGUOUS_QUOTES:
        return False
    if idx == 0 or text[idx - 1].isspace():
        return False
    nxt = idx + 1
    return nxt >= n or text[nxt].isspace() or text[nxt] in CLOSING_PUNCT or text[nxt] in AMBIGUOUS_QUOTES


def decode_token_predictions_to_breaks(
    text: str,
    offsets: list[tuple[int, int]],
    labels: list[int],
    lang: str,
    special_tokens_mask: list[int] | None = None,
) -> list[dict[str, int]]:
    text_len = len(text)
    is_spaced = lang in SPACED_LANGS
    by_char_idx: dict[int, int] = {}

    for tok_idx, ((s, e), label) in enumerate(zip(offsets, labels)):
        if label not in (1, 2):
            continue
        is_special = (s == 0 and e == 0) or (
            special_tokens_mask is not None and bool(special_tokens_mask[tok_idx])
        )
        if is_special:
            continue
        ts, te = _trimmed_span(text, s, e)
        if ts >= te:
            continue

        idx = te
        while idx < text_len and (text[idx] in CLOSING_PUNCT or _is_closing_quote_at(text, idx)):
            idx += 1
        while idx > 0 and text[idx - 1].isspace():
            idx -= 1
        if idx <= 0 or idx >= text_len:
            continue
        if is_spaced and not text[idx].isspace():
            continue
        if text[idx - 1] in UNAMBIGUOUS_OPENING_PUNCT:
            continue
        if label > by_char_idx.get(idx, 0):
            by_char_idx[idx] = int(label)

    return [{"char_idx": idx, "level": by_char_idx[idx]} for idx in sorted(by_char_idx)]


def _slugify_model(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_")


def _load_model_for_export(model_name: str):
    from transformers import AutoConfig, AutoModelForTokenClassification

    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    # ModernBERT / mmBERT enables torch.compile by default on some transformers versions,
    # which breaks ONNX tracing unless explicitly disabled alongside eager attention.
    if hasattr(config, "reference_compile"):
        config.reference_compile = False

    try:
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            config=config,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            config=config,
        )
    model.eval()
    return model


def _export_fp32_onnx(
    model: Any,
    sample_input_ids: Any,
    sample_attention_mask: Any,
    onnx_path: Path,
    opset: int,
) -> dict[str, Any]:
    import torch

    class OnnxLogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = OnnxLogitsWrapper(model).cpu().eval()
    ids_cpu = sample_input_ids.cpu().to(torch.int64)
    mask_cpu = sample_attention_mask.cpu().to(torch.int64)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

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

    export_mode = "legacy_torchscript"
    try:
        with torch.no_grad():
            torch.onnx.export(wrapper, (ids_cpu, mask_cpu), str(onnx_path), **kwargs)
    except Exception as legacy_err:
        if "dynamo" not in export_sig:
            raise
        export_mode = f"dynamo_fallback_after:{type(legacy_err).__name__}"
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

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)
    return {"onnx_path": str(onnx_path), "opset": opset, "export_mode": export_mode, "size_mb": size_mb}


def run_model_smoke(
    model_name: str,
    export_root: Path,
    max_length: int,
    opset: int,
    parity_atol: float,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoTokenizer

    started = time.perf_counter()
    report: dict[str, Any] = {
        "model": model_name,
        "passed": False,
        "tokenizer_checks": {},
        "forward_512_check": {},
        "onnx_export": {},
        "parity_checks": {},
        "errors": [],
    }

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        if "Multilingual-MiniLM-L12-H384" in model_name:
            # Official Multilingual-MiniLM uses the identical 250k XLM-R SentencePiece vocab
            # but its legacy 2020 repo lacks tokenizer.json under transformers 5.x.
            tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", use_fast=True)
        else:
            raise
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(f"{model_name} did not load a fast tokenizer")

    probe_results: list[dict[str, Any]] = []
    all_probes_ok = True
    for probe in SMOKE_PROBES:
        text, gold_breaks = parse_marked_probe(probe["marked"])
        enc = tokenizer(
            text,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_length,
        )
        offsets = [tuple(x) for x in enc["offset_mapping"]]
        spec_mask = [int(x) for x in enc["special_tokens_mask"]]
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])

        non_special_spans = [
            (s, e) for (s, e), m in zip(offsets, spec_mask) if not m and e > s
        ]
        if not non_special_spans:
            all_probes_ok = False
            report["errors"].append(f"{probe['id']}: empty non-special offset_mapping")

        aligned = align_char_breaks_to_tokens(text, offsets, gold_breaks, special_tokens_mask=spec_mask)
        decoded = decode_token_predictions_to_breaks(
            text, offsets, aligned, probe["lang"], special_tokens_mask=spec_mask
        )
        exact_roundtrip = decoded == gold_breaks

        # Verify special tokens are -100 and boundary tokens match gold break count.
        specials_ok = all(
            aligned[i] == -100
            for i, (off, m) in enumerate(zip(offsets, spec_mask))
            if m or (off[0] == 0 and off[1] == 0)
        )
        # Explicitly verify leading-space boundary on en-doc: char_idx=12 must land on Reader, not highlights.
        leading_space_ok = True
        if probe["id"] == "en-doc":
            for i, lbl in enumerate(aligned):
                if lbl in (1, 2):
                    ts, te = _trimmed_span(text, offsets[i][0], offsets[i][1])
                    if te == 12 and "high" in text[ts:te].lower():
                        leading_space_ok = False
                    if text[ts:te].lower().startswith("high"):
                        leading_space_ok = False

        astral_coverage_ok = True
        astral_info: dict[str, bool] = {}
        if probe["id"] == "astral-emoji":
            emoji_pos = text.index("😀")
            cjk_pos = text.index("𠀀")
            emoji_cov = any(s <= emoji_pos < e for s, e in non_special_spans)
            cjk_cov = any(s <= cjk_pos < e for s, e in non_special_spans)
            astral_info = {
                "emoji_offset_covered": emoji_cov,
                "astral_cjk_offset_covered": cjk_cov,
            }
            astral_coverage_ok = emoji_cov and cjk_cov

        probe_ok = exact_roundtrip and specials_ok and leading_space_ok and astral_coverage_ok
        if not probe_ok:
            all_probes_ok = False
            report["errors"].append(
                f"{probe['id']}: roundtrip={exact_roundtrip}, specials_ok={specials_ok}, "
                f"leading_space_ok={leading_space_ok}, astral_coverage_ok={astral_coverage_ok}, "
                f"gold={gold_breaks}, decoded={decoded}"
            )

        probe_entry: dict[str, Any] = {
            "id": probe["id"],
            "lang": probe["lang"],
            "num_tokens": len(offsets),
            "num_gold_breaks": len(gold_breaks),
            "num_aligned_positive": sum(1 for x in aligned if x in (1, 2)),
            "exact_roundtrip": exact_roundtrip,
            "specials_ok": specials_ok,
            "leading_space_ok": leading_space_ok,
            "sample_tokens": tokens[:12],
        }
        if astral_info:
            probe_entry.update(astral_info)
        probe_results.append(probe_entry)

    report["tokenizer_checks"] = {
        "is_fast": bool(tokenizer.is_fast),
        "tokenizer_class": tokenizer.__class__.__name__,
        "all_probes_ok": all_probes_ok,
        "probes": probe_results,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model_for_export(model_name)

    long_text = " ".join(parse_marked_probe(p["marked"])[0] for p in SMOKE_PROBES)
    long_text = " ".join([long_text] * 6)
    enc_512 = tokenizer(
        long_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    seq_len_512 = int(enc_512["input_ids"].shape[1])

    model_for_fwd = model.to(device)
    with torch.no_grad():
        fwd_out = model_for_fwd(
            input_ids=enc_512["input_ids"].to(device),
            attention_mask=enc_512["attention_mask"].to(device),
        )
        logits_512_dev = fwd_out.logits
    shape_512 = list(logits_512_dev.shape)
    finite_512 = bool(torch.isfinite(logits_512_dev).all().item())
    shape_ok = shape_512 == [1, seq_len_512, 3] and seq_len_512 == max_length and finite_512
    report["forward_512_check"] = {
        "device": str(device),
        "seq_len": seq_len_512,
        "output_shape": shape_512,
        "all_finite": finite_512,
        "ok": shape_ok,
    }
    if not shape_ok:
        report["errors"].append(
            f"forward_512_check failed: shape={shape_512}, expected=[1, {max_length}, 3], finite={finite_512}"
        )

    # Export on CPU FP32 and verify CPU FP32 PyTorch vs ONNX Runtime parity.
    model = model.cpu().eval()
    model_dir = export_root / _slugify_model(model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = model_dir / "model.onnx"

    short_text = parse_marked_probe(SMOKE_PROBES[0]["marked"])[0]
    enc_short = tokenizer(short_text, return_tensors="pt", truncation=True, max_length=max_length)
    export_meta = _export_fp32_onnx(
        model,
        enc_short["input_ids"],
        enc_short["attention_mask"],
        onnx_path,
        opset=opset,
    )
    tokenizer.save_pretrained(str(model_dir))
    (model_dir / "label_map.json").write_text(
        json.dumps({"id2label": ID2LABEL, "label2id": LABEL2ID}, indent=2),
        encoding="utf-8",
    )
    report["onnx_export"] = {
        **export_meta,
        "tokenizer_json_exists": (model_dir / "tokenizer.json").exists(),
        "label_map_exists": (model_dir / "label_map.json").exists(),
    }

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parity_cases = [
        ("short_en", enc_short),
        ("astral_emoji", tokenizer(parse_marked_probe(SMOKE_PROBES[-1]["marked"])[0], return_tensors="pt")),
        ("long_512", enc_512),
    ]
    case_reports: dict[str, Any] = {}
    worst_max_diff = 0.0
    min_argmax_match = 1.0
    for case_name, enc_case in parity_cases:
        ids_pt = enc_case["input_ids"].cpu().to(torch.int64)
        mask_pt = enc_case["attention_mask"].cpu().to(torch.int64)
        with torch.no_grad():
            pt_logits = model(input_ids=ids_pt, attention_mask=mask_pt).logits.numpy()
        ort_logits = sess.run(
            ["logits"],
            {
                "input_ids": ids_pt.numpy().astype(np.int64),
                "attention_mask": mask_pt.numpy().astype(np.int64),
            },
        )[0]
        diff = np.abs(pt_logits - ort_logits)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        pt_arg = np.argmax(pt_logits, axis=-1)
        ort_arg = np.argmax(ort_logits, axis=-1)
        match_rate = float((pt_arg == ort_arg).mean())
        worst_max_diff = max(worst_max_diff, max_abs)
        min_argmax_match = min(min_argmax_match, match_rate)
        case_reports[case_name] = {
            "seq_len": int(ids_pt.shape[1]),
            "max_abs_diff": round(max_abs, 8),
            "mean_abs_diff": round(mean_abs, 8),
            "argmax_match_rate": round(match_rate, 6),
        }

    parity_ok = worst_max_diff <= parity_atol and min_argmax_match >= 0.999
    if not parity_ok:
        report["errors"].append(
            f"ONNX parity failed: worst_max_abs_diff={worst_max_diff} (atol={parity_atol}), "
            f"min_argmax_match_rate={min_argmax_match}"
        )
    report["parity_checks"] = {
        "atol": parity_atol,
        "worst_max_abs_diff": round(worst_max_diff, 8),
        "min_argmax_match_rate": round(min_argmax_match, 6),
        "ok": parity_ok,
        "cases": case_reports,
    }
    report["elapsed_sec"] = round(time.perf_counter() - started, 2)
    report["passed"] = (
        all_probes_ok
        and shape_ok
        and parity_ok
        and report["onnx_export"]["tokenizer_json_exists"]
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab smoke test for fast tokenizer offsets, 512 forward pass, ONNX export, and ORT parity."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="HuggingFace model IDs to test.",
    )
    parser.add_argument(
        "--output-json",
        default="/content/outputs/smoke_parity.json",
        help="Path to write JSON smoke parity summary.",
    )
    parser.add_argument(
        "--export-dir",
        default="/content/outputs/smoke_exports",
        help="Directory to write exported FP32 ONNX models and tokenizer files.",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--parity-atol", type=float, default=1e-3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import onnxruntime as ort
    import torch
    import transformers

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_root = Path(args.export_dir)
    export_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "onnxruntime": ort.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "models": {},
        "all_passed": True,
    }

    for model_name in args.models:
        print(f"\n=== Smoke & ONNX Parity: {model_name} ===", flush=True)
        try:
            model_report = run_model_smoke(
                model_name=model_name,
                export_root=export_root,
                max_length=args.max_length,
                opset=args.opset,
                parity_atol=args.parity_atol,
            )
        except Exception as exc:
            model_report = {
                "model": model_name,
                "passed": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        summary["models"][model_name] = model_report
        if not model_report.get("passed"):
            summary["all_passed"] = False
        print(
            json.dumps(
                {
                    "model": model_name,
                    "passed": model_report.get("passed"),
                    "parity": model_report.get("parity_checks", {}),
                    "errors": model_report.get("errors", []),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )

    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote smoke parity summary to {out_path}", flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
