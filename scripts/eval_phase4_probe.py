#!/usr/bin/env python3
"""Phase 4 diagnostic probe evaluator.

Evaluates a chunker model on data/probe_v4_mixed.jsonl and computes:
  1. Overall, per-slice, and per-lang-pair F1 (L1, L2, Macro, Unlabeled, Exact, Exact Match, Hard Violation Rate)
     for argmax, dp:short, dp:standard, dp:long + DP granularity monotonicity.
  2. SSFPR (Script-Switch False-Positive Rate) & Script-Switch Recall for raw_argmax, argmax, dp:standard.
  3. GIR (Guard Intervention Rate) comparing raw snapped argmax vs final decoded argmax.
  4. Decoder-thinning ablation table on dp:standard (full_v3, no_dash_bonus, no_list_bonus, no_transitional_bonuses)
     plus exact diffs on the 6 user-reported modern_prose examples.
  5. 45k pruned vocabulary <unk> rate & subword fertility audit comparing probe_v4_mixed vs test_v3.
  6. Top-N worst-scoring error analysis exported into the structured JSON report.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import chunker.inference as inference_mod
from chunker.inference import (
    OnnxChunker,
    _advance_past_closing_punct,
    _is_special_token,
    _rewind_fused_opening_punct,
    _trimmed_span,
    compute_windows,
    decode_probs_to_breaks_dp,
    decode_token_predictions_to_breaks,
    stitch_window_labels,
    stitch_window_probs,
)
from chunker.schema import SPACED_LANGS, UNSPACED_LANGS, iter_chunks, read_jsonl
from chunker.server import detect_language
from chunker.validator import (
    CLOSING_PUNCT,
    _is_closing_quote_at,
    _is_sentence_terminal,
    _is_stranded_opening_punct,
    is_cjk_or_kana_char,
    is_hangul_char,
    is_latin_letter_char,
    is_valid_local_boundary,
    validate_record,
)

HORIZONTAL_SPACES: frozenset[str] = frozenset({" ", "\t", "\u00a0", "\u3000"})


def _script_group(ch: str) -> str | None:
    if is_cjk_or_kana_char(ch) or is_hangul_char(ch):
        return "cjk_hangul"
    if is_latin_letter_char(ch) or ("0" <= ch <= "9"):
        return "latin_alnum"
    return None


def find_script_switch_positions(text: str) -> list[int]:
    """Return every canonical char_idx where CJK/Kana/Hangul meets Latin alnum (or vice versa).

    Allows optional horizontal spaces between the two scripts (never across newlines).
    The returned idx sits immediately after the left token before any space, matching
    canonical char_idx break positioning (e.g. '这篇| paper' -> 2, 'Transformer|的' -> 11).
    """
    n = len(text)
    if n < 2:
        return []
    positions: list[int] = []
    for i in range(n - 1):
        left = _script_group(text[i])
        if left is None:
            continue
        j = i + 1
        while j < n and text[j] in HORIZONTAL_SPACES:
            j += 1
        if j >= n:
            continue
        right = _script_group(text[j])
        if right is not None and right != left:
            positions.append(i + 1)
    return positions


def decode_raw_argmax_breaks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    labels: Sequence[int],
    *,
    special_tokens_mask: Sequence[int] | None = None,
) -> list[dict[str, int]]:
    """Snap neural argmax token labels to canonical char_idx BEFORE boundary/orphan guards.

    Stops right before is_valid_local_boundary, _is_stranded_opening_punct,
    sentence-terminal level promotion, and _apply_argmax_post_guards.
    """
    if len(offsets) != len(labels):
        raise ValueError("offsets and labels must have the same length")
    if special_tokens_mask is not None and len(special_tokens_mask) != len(offsets):
        raise ValueError("special_tokens_mask length must match offsets length")

    text_len = len(text)
    if text_len == 0:
        return []

    by_char_idx: dict[int, int] = {}
    for tok_idx, (offset, label) in enumerate(zip(offsets, labels)):
        if label not in (1, 2):
            continue
        if _is_special_token(offset, tok_idx, special_tokens_mask):
            continue

        ts, te = _trimmed_span(text, offset[0], offset[1])
        if ts >= te:
            continue

        idx = _rewind_fused_opening_punct(text, ts, te)
        next_non_space = idx
        while next_non_space < text_len and text[next_non_space].isspace():
            next_non_space += 1

        if idx < text_len and (text[idx] in CLOSING_PUNCT or _is_closing_quote_at(text, idx)):
            idx = _advance_past_closing_punct(text, idx)
        elif next_non_space < text_len and text[next_non_space] in CLOSING_PUNCT:
            idx = _advance_past_closing_punct(text, next_non_space)

        while idx > 0 and text[idx - 1].isspace():
            idx -= 1

        if idx <= 0 or idx >= text_len:
            continue

        if label > by_char_idx.get(idx, 0):
            by_char_idx[idx] = int(label)

    return [{"char_idx": idx, "level": by_char_idx[idx]} for idx in sorted(by_char_idx)]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _break_context(text: str, idx: int, radius: int = 18) -> str:
    lo = max(0, idx - radius)
    hi = min(len(text), idx + radius)
    left = text[lo:idx].replace("\n", "\\n")
    right = text[idx:hi].replace("\n", "\\n")
    return f"{left} ¦ {right}"


def format_chunks_with_breaks(
    text: str,
    breaks: Sequence[dict[str, int]],
) -> dict[str, Any]:
    """Return structured chunk list plus pipe-safe visual representation (uses ¦ / ¦¦)."""
    chunks = [
        {"start": s, "end": e, "text": ct, "end_level": lvl}
        for s, e, ct, lvl in iter_chunks(text, breaks)
    ]
    ordered = sorted(((int(b["char_idx"]), int(b["level"])) for b in breaks), key=lambda x: x[0])
    parts: list[str] = []
    cursor = 0
    for idx, lvl in ordered:
        parts.append(text[cursor:idx])
        parts.append(" ¦¦ " if lvl == 2 else " ¦ ")
        cursor = idx
    parts.append(text[cursor:])
    return {
        "visual": "".join(parts),
        "chunks": chunks,
    }


def compute_ssfpr(
    items: Sequence[dict[str, Any]],
    *,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Compute Script-Switch False-Positive Rate and Script-Switch Recall.

    Each item requires: 'id', 'text', 'gold_breaks', 'pred_breaks', and optional
    'slice' and 'lang_pair'.
    """
    def _empty() -> dict[str, Any]:
        return {
            "n_switch_total": 0,
            "n_switch_neg": 0,
            "fp_at_switch": 0,
            "n_switch_pos": 0,
            "tp_at_switch": 0,
            "examples": [],
        }

    overall = _empty()
    by_slice: dict[str, dict[str, Any]] = defaultdict(_empty)
    by_pair: dict[str, dict[str, Any]] = defaultdict(_empty)

    for item in items:
        text = item["text"]
        positions = find_script_switch_positions(text)
        if not positions:
            continue
        gold_idx = {int(b["char_idx"]) for b in item["gold_breaks"]}
        pred_idx = {int(b["char_idx"]) for b in item["pred_breaks"]}
        sl = item.get("slice", "unknown")
        lp = item.get("lang_pair", item.get("lang", "unknown"))

        for pos in positions:
            is_gold = pos in gold_idx
            is_pred = pos in pred_idx
            for bucket in (overall, by_slice[sl], by_pair[lp]):
                bucket["n_switch_total"] += 1
                if is_gold:
                    bucket["n_switch_pos"] += 1
                    if is_pred:
                        bucket["tp_at_switch"] += 1
                else:
                    bucket["n_switch_neg"] += 1
                    if is_pred:
                        bucket["fp_at_switch"] += 1
                        if len(bucket["examples"]) < max_examples:
                            bucket["examples"].append({
                                "id": item.get("id", ""),
                                "lang_pair": lp,
                                "char_idx": pos,
                                "context": _break_context(text, pos),
                            })

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        n_neg = b["n_switch_neg"]
        n_pos = b["n_switch_pos"]
        ssfpr = round(b["fp_at_switch"] / n_neg, 6) if n_neg > 0 else 0.0
        recall = round(b["tp_at_switch"] / n_pos, 6) if n_pos > 0 else None
        return {
            "n_switch_total": b["n_switch_total"],
            "n_switch_neg": n_neg,
            "fp_at_switch": b["fp_at_switch"],
            "ssfpr": ssfpr,
            "n_switch_pos": n_pos,
            "tp_at_switch": b["tp_at_switch"],
            "script_switch_recall": recall,
            "fp_examples": b["examples"],
        }

    return {
        "overall": _finalize(overall),
        "per_slice": {k: _finalize(v) for k, v in sorted(by_slice.items())},
        "per_lang_pair": {k: _finalize(v) for k, v in sorted(by_pair.items())},
    }


def compute_gir(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute Guard Intervention Rate (GIR) comparing raw snapped vs final decoded argmax.

    Each item requires: 'text', 'raw_breaks', 'final_breaks', and optional 'slice', 'lang_pair'.
    """
    def _empty() -> dict[str, int]:
        return {
            "raw_total": 0,
            "final_total": 0,
            "dropped": 0,
            "modified": 0,
            "added": 0,
            "intervened": 0,
            "drop_invalid_local_boundary": 0,
            "drop_stranded_opening_punct": 0,
            "drop_post_guards": 0,
            "level_promoted": 0,
        }

    overall = _empty()
    by_slice: dict[str, dict[str, int]] = defaultdict(_empty)
    by_pair: dict[str, dict[str, int]] = defaultdict(_empty)

    for item in items:
        text = item["text"]
        raw_map = {int(b["char_idx"]): int(b["level"]) for b in item["raw_breaks"]}
        final_map = {int(b["char_idx"]): int(b["level"]) for b in item["final_breaks"]}
        sl = item.get("slice", "unknown")
        lp = item.get("lang_pair", item.get("lang", "unknown"))

        dropped = 0
        modified = 0
        added = 0
        drop_invalid = 0
        drop_stranded = 0
        drop_post = 0
        promoted = 0

        for idx, raw_lvl in raw_map.items():
            if idx not in final_map:
                dropped += 1
                if not is_valid_local_boundary(text, idx):
                    drop_invalid += 1
                elif _is_stranded_opening_punct(text, idx):
                    drop_stranded += 1
                else:
                    drop_post += 1
            elif final_map[idx] != raw_lvl:
                modified += 1
                if raw_lvl == 1 and final_map[idx] == 2 and _is_sentence_terminal(text, idx):
                    promoted += 1

        for idx in final_map:
            if idx not in raw_map:
                added += 1

        intervened = dropped + modified
        for b in (overall, by_slice[sl], by_pair[lp]):
            b["raw_total"] += len(raw_map)
            b["final_total"] += len(final_map)
            b["dropped"] += dropped
            b["modified"] += modified
            b["added"] += added
            b["intervened"] += intervened
            b["drop_invalid_local_boundary"] += drop_invalid
            b["drop_stranded_opening_punct"] += drop_stranded
            b["drop_post_guards"] += drop_post
            b["level_promoted"] += promoted

    def _finalize(b: dict[str, int]) -> dict[str, Any]:
        denom = max(1, b["raw_total"])
        return {
            **b,
            "gir": round(b["intervened"] / denom, 6),
            "drop_rate": round(b["dropped"] / denom, 6),
        }

    return {
        "overall": _finalize(overall),
        "per_slice": {k: _finalize(v) for k, v in sorted(by_slice.items())},
        "per_lang_pair": {k: _finalize(v) for k, v in sorted(by_pair.items())},
    }


def _resolve_unk_token_id(tokenizer: Any) -> int | None:
    for tok in ("<unk>", "[UNK]", "<UNK>"):
        tid = tokenizer.token_to_id(tok)
        if tid is not None:
            return int(tid)
    return None


def compute_unk_and_fertility(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    group_key: str = "slice",
    top_k_unk: int = 25,
) -> dict[str, Any]:
    """Audit <unk> token rate and subword fertility across records and groups."""
    unk_id = _resolve_unk_token_id(tokenizer)

    def _empty() -> dict[str, Any]:
        return {
            "count": 0,
            "total_tokens": 0,
            "unk_count": 0,
            "total_words": 0,
            "total_nonspace_chars": 0,
            "unk_substrings": Counter(),
        }

    overall = _empty()
    by_group: dict[str, dict[str, Any]] = defaultdict(_empty)

    for rec in records:
        text = rec["text"]
        grp = str(rec.get(group_key) or rec.get("lang") or "unknown")
        enc = tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        offsets = enc.offsets

        n_tokens = len(ids)
        n_words = max(1, len(text.split()))
        n_nonspace = max(1, sum(1 for ch in text if not ch.isspace()))

        unk_hits: list[str] = []
        if unk_id is not None:
            for tid, (s, e) in zip(ids, offsets):
                if int(tid) == unk_id:
                    sub = text[s:e] if s < e else "<empty>"
                    unk_hits.append(sub)

        for bucket in (overall, by_group[grp]):
            bucket["count"] += 1
            bucket["total_tokens"] += n_tokens
            bucket["unk_count"] += len(unk_hits)
            bucket["total_words"] += n_words
            bucket["total_nonspace_chars"] += n_nonspace
            for sub in unk_hits:
                bucket["unk_substrings"][sub] += 1

    spaced_groups = set(SPACED_LANGS) | {"same_script", "modern_prose", "es+en", "fr+en", "en", "ko+en"}

    def _finalize(bucket: dict[str, Any], name: str) -> dict[str, Any]:
        tot = bucket["total_tokens"]
        unk_n = bucket["unk_count"]
        unk_rate = unk_n / tot if tot > 0 else 0.0
        tpw = tot / bucket["total_words"] if bucket["total_words"] > 0 else 0.0
        tpc = tot / bucket["total_nonspace_chars"] if bucket["total_nonspace_chars"] > 0 else 0.0
        is_spaced = name in spaced_groups
        return {
            "count": bucket["count"],
            "total_tokens": tot,
            "unk_count": unk_n,
            "unk_rate": round(unk_rate, 6),
            "unk_rate_pct": round(unk_rate * 100.0, 4),
            "tokens_per_word": round(tpw, 4),
            "tokens_per_nonspace_char": round(tpc, 4),
            "primary_fertility": round(tpw if is_spaced else tpc, 4),
            "primary_fertility_unit": "tokens/word" if is_spaced else "tokens/nonspace_char",
            "top_unk_substrings": [
                {"substring": sub, "count": cnt}
                for sub, cnt in bucket["unk_substrings"].most_common(top_k_unk)
            ],
        }

    return {
        "unk_token_id": unk_id,
        "overall": _finalize(overall, "overall"),
        "by_group": {k: _finalize(v, k) for k, v in sorted(by_group.items())},
    }


def transitional_bonuses_retired() -> bool:
    return not hasattr(inference_mod, "_is_dash_boundary")


@contextmanager
def dp_ablation_context(
    *,
    disable_dash_bonus: bool = False,
    disable_list_bonus: bool = False,
) -> Iterator[None]:
    """Temporarily disable transitional DP bonuses (no-op once retired in Phase 4)."""
    has_dash = hasattr(inference_mod, "_is_dash_boundary")
    orig_dash = getattr(inference_mod, "_is_dash_boundary", None)
    orig_inspect = inference_mod._inspect_dp_candidate
    try:
        if disable_dash_bonus and has_dash:
            inference_mod._is_dash_boundary = lambda text, idx: False  # type: ignore[attr-defined]
        if disable_list_bonus:
            def _inspect_no_list_bonus(text: str, idx: int, lang: str) -> tuple[bool, ...]:
                res = orig_inspect(text, idx, lang)
                if len(res) == 3:
                    return res[0], res[1], False
                return res

            inference_mod._inspect_dp_candidate = _inspect_no_list_bonus  # type: ignore[assignment]
        yield
    finally:
        if has_dash:
            inference_mod._is_dash_boundary = orig_dash  # type: ignore[attr-defined]
        inference_mod._inspect_dp_candidate = orig_inspect


def score_predictions(
    records: Sequence[dict[str, Any]],
    pred_breaks_by_id: dict[str, list[dict[str, int]]],
    resolved_langs: dict[str, str],
) -> dict[str, Any]:
    """Compute overall, per-slice, and per-lang-pair evaluation metrics."""
    def _empty() -> dict[str, Any]:
        return {
            "count": 0,
            "unlab": [0, 0, 0],
            "exact": [0, 0, 0],
            "l1": [0, 0, 0],
            "l2": [0, 0, 0],
            "exact_match_count": 0,
            "violations_records": 0,
            "violation_counts": Counter(),
            "chunk_counts": [],
            "chunk_chars": [],
            "chunk_words": [],
        }

    overall = _empty()
    by_slice: dict[str, dict[str, Any]] = defaultdict(_empty)
    by_pair: dict[str, dict[str, Any]] = defaultdict(_empty)

    for rec in records:
        rid = rec["id"]
        text = rec["text"]
        sl = rec.get("slice", "unknown")
        lp = rec.get("lang_pair", rec.get("lang", "unknown"))
        lang = resolved_langs[rid]
        gold_breaks = rec["breaks"]
        pred_breaks = pred_breaks_by_id[rid]

        g_u = {int(b["char_idx"]) for b in gold_breaks}
        p_u = {int(b["char_idx"]) for b in pred_breaks}
        g_e = {(int(b["char_idx"]), int(b["level"])) for b in gold_breaks}
        p_e = {(int(b["char_idx"]), int(b["level"])) for b in pred_breaks}
        g_l1 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 1}
        p_l1 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 1}
        g_l2 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 2}
        p_l2 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 2}

        counts = {
            "unlab": (len(g_u & p_u), len(p_u - g_u), len(g_u - p_u)),
            "exact": (len(g_e & p_e), len(p_e - g_e), len(g_e - p_e)),
            "l1": (len(g_l1 & p_l1), len(p_l1 - g_l1), len(g_l1 - p_l1)),
            "l2": (len(g_l2 & p_l2), len(p_l2 - g_l2), len(g_l2 - p_l2)),
        }
        is_exact_match = int(g_e == p_e)
        vres = validate_record(text, pred_breaks, lang)
        chunks = iter_chunks(text, pred_breaks)
        c_chars = [len(ct) for _, _, ct, _ in chunks]
        c_words = [len(ct.split()) for _, _, ct, _ in chunks]

        for bucket in (overall, by_slice[sl], by_pair[lp]):
            bucket["count"] += 1
            for k, (tp, fp, fn) in counts.items():
                bucket[k][0] += tp
                bucket[k][1] += fp
                bucket[k][2] += fn
            bucket["exact_match_count"] += is_exact_match
            if not vres.ok:
                bucket["violations_records"] += 1
                for fail in {f.split(":", 1)[0] for f in vres.failures}:
                    bucket["violation_counts"][fail] += 1
            bucket["chunk_counts"].append(len(chunks))
            bucket["chunk_chars"].extend(c_chars)
            bucket["chunk_words"].extend(c_words)

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        unlab = _prf(*b["unlab"])
        exact = _prf(*b["exact"])
        l1 = _prf(*b["l1"])
        l2 = _prf(*b["l2"])
        macro_f1 = round((float(l1["f1"]) + float(l2["f1"])) / 2.0, 6)
        n = b["count"]
        return {
            "count": n,
            "level_1": l1,
            "level_2": l2,
            "macro_f1": macro_f1,
            "unlabeled": unlab,
            "exact": exact,
            "exact_match_rate": round(b["exact_match_count"] / n, 6) if n else 0.0,
            "hard_violation_rate": round(b["violations_records"] / n, 6) if n else 0.0,
            "violation_breakdown": dict(sorted(b["violation_counts"].items())),
            "mean_chunk_count": round(sum(b["chunk_counts"]) / n, 3) if n else 0.0,
            "mean_chunk_chars": round(sum(b["chunk_chars"]) / len(b["chunk_chars"]), 3) if b["chunk_chars"] else 0.0,
            "median_chunk_chars": round(float(median(b["chunk_chars"])), 3) if b["chunk_chars"] else 0.0,
            "mean_chunk_words": round(sum(b["chunk_words"]) / len(b["chunk_words"]), 3) if b["chunk_words"] else 0.0,
        }

    return {
        "overall": _finalize(overall),
        "per_slice": {k: _finalize(v) for k, v in sorted(by_slice.items())},
        "per_lang_pair": {k: _finalize(v) for k, v in sorted(by_pair.items())},
    }


def check_dp_monotonicity(
    records: Sequence[dict[str, Any]],
    preds_short: dict[str, list[dict[str, int]]],
    preds_standard: dict[str, list[dict[str, int]]],
    preds_long: dict[str, list[dict[str, int]]],
) -> dict[str, Any]:
    """Verify short <= standard <= long chunk-length monotonicity (and >= chunk counts)."""
    total = len(records)
    item_ok = 0
    violations: list[dict[str, Any]] = []
    counts_sum = {"short": 0, "standard": 0, "long": 0}
    chars_sum = {"short": 0, "standard": 0, "long": 0}

    for rec in records:
        rid = rec["id"]
        text = rec["text"]
        cs = iter_chunks(text, preds_short[rid])
        cm = iter_chunks(text, preds_standard[rid])
        cl = iter_chunks(text, preds_long[rid])

        ns, nm, nl = len(cs), len(cm), len(cl)
        counts_sum["short"] += ns
        counts_sum["standard"] += nm
        counts_sum["long"] += nl
        chars_sum["short"] += sum(len(x[2]) for x in cs)
        chars_sum["standard"] += sum(len(x[2]) for x in cm)
        chars_sum["long"] += sum(len(x[2]) for x in cl)

        mean_s = (sum(len(x[2]) for x in cs) / ns) if ns else 0.0
        mean_m = (sum(len(x[2]) for x in cm) / nm) if nm else 0.0
        mean_l = (sum(len(x[2]) for x in cl) / nl) if nl else 0.0

        if ns >= nm >= nl and mean_s <= mean_m + 1e-6 and mean_m <= mean_l + 1e-6:
            item_ok += 1
        else:
            violations.append({
                "id": rid,
                "slice": rec.get("slice", "unknown"),
                "counts": {"short": ns, "standard": nm, "long": nl},
                "mean_chars": {
                    "short": round(mean_s, 2),
                    "standard": round(mean_m, 2),
                    "long": round(mean_l, 2),
                },
            })

    mean_len = {
        k: round(chars_sum[k] / counts_sum[k], 3) if counts_sum[k] else 0.0
        for k in ("short", "standard", "long")
    }
    mean_cnt = {
        k: round(counts_sum[k] / total, 3) if total else 0.0
        for k in ("short", "standard", "long")
    }
    overall_monotonic = (
        mean_cnt["short"] >= mean_cnt["standard"] >= mean_cnt["long"]
        and mean_len["short"] <= mean_len["standard"] <= mean_len["long"]
    )
    return {
        "overall_monotonic": overall_monotonic,
        "item_monotonic_rate": round(item_ok / total, 6) if total else 1.0,
        "item_monotonic_count": item_ok,
        "total_items": total,
        "mean_chunk_count": mean_cnt,
        "mean_chunk_chars": mean_len,
        "violations": violations[:20],
    }


def _encode_and_infer_once(
    chunker: OnnxChunker,
    text: str,
) -> tuple[list[tuple[int, int]], list[int], list[tuple[float, float, float]]]:
    """Run ONNX encoder once per record, matching OnnxChunker.predict window stitching exactly."""
    if not text or not text.strip():
        return [], [], []
    enc = chunker.tokenizer.encode(text, add_special_tokens=False)
    token_ids = enc.ids
    offsets = [tuple(pair) for pair in enc.offsets]
    if not token_ids:
        return [], [], []

    special_overhead = (1 if chunker.cls_token_id is not None else 0) + (
        1 if chunker.sep_token_id is not None else 0
    )
    content_window = max(1, chunker.window - special_overhead)
    effective_margin = min(chunker.margin, max(0, (content_window - 1) // 2))
    max_stride = max(1, content_window - 2 * effective_margin)
    effective_stride = min(chunker.stride, max_stride)

    windows = compute_windows(
        len(token_ids),
        window=content_window,
        stride=effective_stride,
        margin=effective_margin,
    )
    np = chunker._np
    win_labels: list[list[int]] = []
    win_probs: list[list[tuple[float, float, float]]] = []
    for w in windows:
        logits = chunker._run_window_logits(token_ids[w.win_start : w.win_end])
        adjusted = logits + chunker.label_biases
        win_labels.append([int(x) for x in np.argmax(adjusted, axis=-1).tolist()])

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        win_probs.append([(float(r[0]), float(r[1]), float(r[2])) for r in probs.tolist()])

    stitched_labels = stitch_window_labels(len(token_ids), windows, win_labels)
    stitched_probs = stitch_window_probs(len(token_ids), windows, win_probs)
    return offsets, stitched_labels, stitched_probs


def _item_f1_summary(
    gold_breaks: Sequence[dict[str, int]],
    pred_breaks: Sequence[dict[str, int]],
) -> dict[str, float]:
    g_u = {int(b["char_idx"]) for b in gold_breaks}
    p_u = {int(b["char_idx"]) for b in pred_breaks}
    g_e = {(int(b["char_idx"]), int(b["level"])) for b in gold_breaks}
    p_e = {(int(b["char_idx"]), int(b["level"])) for b in pred_breaks}
    g_l1 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 1}
    p_l1 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 1}
    g_l2 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 2}
    p_l2 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 2}
    l1_f1 = float(_prf(len(g_l1 & p_l1), len(p_l1 - g_l1), len(g_l1 - p_l1))["f1"])
    l2_f1 = float(_prf(len(g_l2 & p_l2), len(p_l2 - g_l2), len(g_l2 - p_l2))["f1"])
    unlab_f1 = float(_prf(len(g_u & p_u), len(p_u - g_u), len(g_u - p_u))["f1"])
    exact_f1 = float(_prf(len(g_e & p_e), len(p_e - g_e), len(g_e - p_e))["f1"])
    return {
        "l1_f1": l1_f1,
        "l2_f1": l2_f1,
        "macro_f1": round((l1_f1 + l2_f1) / 2.0, 6),
        "unlabeled_f1": unlab_f1,
        "exact_f1": exact_f1,
    }


def evaluate_probe(
    probe_path: Path,
    model_dir: Path,
    *,
    model_file: str | None = None,
    reference_dataset: Path | None = None,
    top_errors: int = 15,
) -> dict[str, Any]:
    records = read_jsonl(probe_path)
    if not records:
        raise ValueError(f"Empty probe dataset: {probe_path}")

    missing_breaks = [r.get("id", "?") for r in records if "breaks" not in r]
    if missing_breaks:
        raise ValueError(
            f"Probe records are missing gold 'breaks' annotations (first 5: {missing_breaks[:5]}). "
            "Pass an annotated probe file such as data/probe_v4_mixed.jsonl."
        )

    chunker = OnnxChunker(model_dir, model_file=model_file)

    resolved_langs: dict[str, str] = {}
    auto_lang_detections: dict[str, Counter[str]] = defaultdict(Counter)
    cached_outputs: dict[str, tuple[list[tuple[int, int]], list[int], list[tuple[float, float, float]]]] = {}

    for rec in records:
        rid = rec["id"]
        raw_lang = rec.get("lang", "auto")
        if raw_lang == "auto" or not raw_lang:
            lang = detect_language(rec["text"])
            auto_lang_detections[rec.get("lang_pair", "unknown")][lang] += 1
        else:
            lang = str(raw_lang)
        resolved_langs[rid] = lang
        cached_outputs[rid] = _encode_and_infer_once(chunker, rec["text"])

    preds_raw_argmax: dict[str, list[dict[str, int]]] = {}
    preds_argmax: dict[str, list[dict[str, int]]] = {}
    preds_dp: dict[str, dict[str, list[dict[str, int]]]] = {
        "short": {},
        "standard": {},
        "long": {},
    }

    for rec in records:
        rid = rec["id"]
        text = rec["text"]
        lang = resolved_langs[rid]
        offsets, labels, probs = cached_outputs[rid]
        preds_raw_argmax[rid] = decode_raw_argmax_breaks(text, offsets, labels)
        preds_argmax[rid] = decode_token_predictions_to_breaks(text, offsets, labels, lang)
        for gran in ("short", "standard", "long"):
            preds_dp[gran][rid] = decode_probs_to_breaks_dp(text, offsets, probs, lang, gran)

    # 1. Core F1 & Hard Violation metrics
    modes_metrics = {
        "argmax": score_predictions(records, preds_argmax, resolved_langs),
        "dp:short": score_predictions(records, preds_dp["short"], resolved_langs),
        "dp:standard": score_predictions(records, preds_dp["standard"], resolved_langs),
        "dp:long": score_predictions(records, preds_dp["long"], resolved_langs),
    }
    monotonicity = check_dp_monotonicity(
        records, preds_dp["short"], preds_dp["standard"], preds_dp["long"]
    )

    # 2. SSFPR across raw_argmax, argmax, dp:standard
    ssfpr_report: dict[str, Any] = {}
    for mode_name, pred_map in (
        ("raw_argmax", preds_raw_argmax),
        ("argmax", preds_argmax),
        ("dp:standard", preds_dp["standard"]),
    ):
        ssfpr_items = [
            {
                "id": rec["id"],
                "text": rec["text"],
                "slice": rec.get("slice", "unknown"),
                "lang_pair": rec.get("lang_pair", rec.get("lang", "unknown")),
                "gold_breaks": rec["breaks"],
                "pred_breaks": pred_map[rec["id"]],
            }
            for rec in records
        ]
        ssfpr_report[mode_name] = compute_ssfpr(ssfpr_items)

    # 3. GIR (Guard Intervention Rate)
    gir_items = [
        {
            "id": rec["id"],
            "text": rec["text"],
            "slice": rec.get("slice", "unknown"),
            "lang_pair": rec.get("lang_pair", rec.get("lang", "unknown")),
            "raw_breaks": preds_raw_argmax[rec["id"]],
            "final_breaks": preds_argmax[rec["id"]],
        }
        for rec in records
    ]
    gir_report = compute_gir(gir_items)

    # 4. Decoder-thinning ablation table on dp:standard + exact diffs on the 6 user examples
    ablation_configs = [
        ("full_v3", False, False),
        ("no_dash_bonus", True, False),
        ("no_list_bonus", False, True),
        ("no_transitional_bonuses", True, True),
    ]
    ablation_results: dict[str, Any] = {}
    ablation_preds_by_mode: dict[str, dict[str, list[dict[str, int]]]] = {}
    for abl_name, no_dash, no_list in ablation_configs:
        abl_preds: dict[str, list[dict[str, int]]] = {}
        with dp_ablation_context(disable_dash_bonus=no_dash, disable_list_bonus=no_list):
            for rec in records:
                rid = rec["id"]
                offsets, _labels, probs = cached_outputs[rid]
                abl_preds[rid] = decode_probs_to_breaks_dp(
                    rec["text"], offsets, probs, resolved_langs[rid], "standard"
                )
        ablation_preds_by_mode[abl_name] = abl_preds
        scored = score_predictions(records, abl_preds, resolved_langs)
        ablation_results[abl_name] = {
            "overall": scored["overall"],
            "modern_prose": scored["per_slice"].get("modern_prose", {}),
        }

    user_example_records = [
        rec for rec in records
        if rec.get("slice") == "modern_prose"
        and ("user_reported" in rec.get("features", []) or str(rec.get("source", "")).startswith("user_reported"))
    ]
    user_example_diffs: list[dict[str, Any]] = []
    for rec in user_example_records:
        rid = rec["id"]
        text = rec["text"]
        entry: dict[str, Any] = {
            "id": rid,
            "title": rec.get("title", ""),
            "text": text,
            "gold_visual": format_chunks_with_breaks(text, rec["breaks"])["visual"],
            "gold_breaks": rec["breaks"],
            "modes": {},
        }
        full_breaks = ablation_preds_by_mode["full_v3"][rid]
        for abl_name, _, _ in ablation_configs:
            p_breaks = ablation_preds_by_mode[abl_name][rid]
            f1s = _item_f1_summary(rec["breaks"], p_breaks)
            entry["modes"][abl_name] = {
                "visual": format_chunks_with_breaks(text, p_breaks)["visual"],
                "breaks": p_breaks,
                "changed_vs_full_v3": p_breaks != full_breaks,
                **f1s,
            }
        user_example_diffs.append(entry)

    # 5. 45k pruned vocab <unk> & fertility audit vs test_v3
    vocab_audit: dict[str, Any] = {
        "probe_v4_by_slice": compute_unk_and_fertility(records, chunker.tokenizer, group_key="slice"),
        "probe_v4_by_lang_pair": compute_unk_and_fertility(records, chunker.tokenizer, group_key="lang_pair"),
    }
    if reference_dataset is not None and reference_dataset.exists():
        ref_records = read_jsonl(reference_dataset)
        vocab_audit["reference_test_v3"] = {
            "path": str(reference_dataset),
            **compute_unk_and_fertility(ref_records, chunker.tokenizer, group_key="lang"),
        }

    # 6. Top-N worst-scoring error analysis (ranked by dp:standard macro_f1, tie-break argmax macro_f1)
    per_item_errors: list[dict[str, Any]] = []
    for rec in records:
        rid = rec["id"]
        text = rec["text"]
        lang = resolved_langs[rid]
        arg_scores = _item_f1_summary(rec["breaks"], preds_argmax[rid])
        dp_scores = _item_f1_summary(rec["breaks"], preds_dp["standard"][rid])
        v_arg = validate_record(text, preds_argmax[rid], lang)
        v_dp = validate_record(text, preds_dp["standard"][rid], lang)
        per_item_errors.append({
            "id": rid,
            "slice": rec.get("slice", "unknown"),
            "lang_pair": rec.get("lang_pair", rec.get("lang", "unknown")),
            "lang": rec.get("lang", "auto"),
            "resolved_lang": lang,
            "source": rec.get("source", ""),
            "title": rec.get("title", ""),
            "features": rec.get("features", []),
            "argmax_macro_f1": arg_scores["macro_f1"],
            "argmax_exact_f1": arg_scores["exact_f1"],
            "dp_standard_macro_f1": dp_scores["macro_f1"],
            "dp_standard_exact_f1": dp_scores["exact_f1"],
            "gold": format_chunks_with_breaks(text, rec["breaks"]),
            "argmax": format_chunks_with_breaks(text, preds_argmax[rid]),
            "dp_standard": format_chunks_with_breaks(text, preds_dp["standard"][rid]),
            "gold_breaks": rec["breaks"],
            "argmax_breaks": preds_argmax[rid],
            "dp_standard_breaks": preds_dp["standard"][rid],
            "hard_violations_argmax": v_arg.failures,
            "hard_violations_dp_standard": v_dp.failures,
        })

    per_item_errors.sort(
        key=lambda x: (x["dp_standard_macro_f1"], x["argmax_macro_f1"], x["dp_standard_exact_f1"])
    )

    return {
        "meta": {
            "probe_path": str(probe_path),
            "model_dir": str(model_dir),
            "onnx_file": chunker.onnx_path.name,
            "num_records": len(records),
            "auto_lang_detections": {k: dict(v) for k, v in sorted(auto_lang_detections.items())},
        },
        "modes": modes_metrics,
        "dp_monotonicity": monotonicity,
        "ssfpr": ssfpr_report,
        "gir": gir_report,
        "decoder_thinning_ablation": {
            "transitional_bonuses_retired": transitional_bonuses_retired(),
            "summary": ablation_results,
            "user_examples_diffs": user_example_diffs,
        },
        "vocab_audit": vocab_audit,
        "top_errors": per_item_errors[:top_errors],
    }


def print_summary_table(report: dict[str, Any]) -> None:
    meta = report["meta"]
    print(f"=== Phase 4 Probe Eval: {meta['model_dir']} ({meta['onnx_file']}) | n={meta['num_records']} ===")
    if meta["auto_lang_detections"]:
        print("Auto-detected langs on bilingual slice:", meta["auto_lang_detections"])

    print("\n--- Overall Metrics ---")
    print(f"{'Mode':<13} {'L1_F1':>7} {'L2_F1':>7} {'Macro':>7} {'Unlab':>7} {'ExactM':>7} {'HViol':>7} {'Chunks':>7}")
    for mode in ("argmax", "dp:short", "dp:standard", "dp:long"):
        ov = report["modes"][mode]["overall"]
        print(
            f"{mode:<13} {ov['level_1']['f1']:>7.4f} {ov['level_2']['f1']:>7.4f} "
            f"{ov['macro_f1']:>7.4f} {ov['unlabeled']['f1']:>7.4f} "
            f"{ov['exact_match_rate']:>7.4f} {ov['hard_violation_rate']:>7.4f} {ov['mean_chunk_count']:>7.2f}"
        )

    mono = report["dp_monotonicity"]
    print(
        f"DP Monotonicity: overall={mono['overall_monotonic']} "
        f"item_rate={mono['item_monotonic_rate']:.4f} "
        f"mean_chars={mono['mean_chunk_chars']} mean_chunks={mono['mean_chunk_count']}"
    )

    print("\n--- Per-Slice & Per-Lang-Pair (argmax vs dp:standard) ---")
    print(f"{'Group':<16} {'n':>3} | {'ArgMacro':>8} {'ArgUnl':>7} {'ArgViol':>7} | {'DPMacro':>8} {'DPUnl':>7} {'DPViol':>7}")
    for group_key in ("per_slice", "per_lang_pair"):
        arg_g = report["modes"]["argmax"][group_key]
        dp_g = report["modes"]["dp:standard"][group_key]
        for k in sorted(arg_g):
            a = arg_g[k]
            d = dp_g[k]
            print(
                f"{k:<16} {a['count']:>3} | {a['macro_f1']:>8.4f} {a['unlabeled']['f1']:>7.4f} {a['hard_violation_rate']:>7.4f} | "
                f"{d['macro_f1']:>8.4f} {d['unlabeled']['f1']:>7.4f} {d['hard_violation_rate']:>7.4f}"
            )
        if group_key == "per_slice":
            print("-" * 74)

    print("\n--- SSFPR (Script-Switch False-Positive Rate) ---")
    for mode in ("raw_argmax", "argmax", "dp:standard"):
        ov = report["ssfpr"][mode]["overall"]
        rec_s = f"{ov['script_switch_recall']:.4f}" if ov["script_switch_recall"] is not None else "n/a"
        print(
            f"  {mode:<12}: SSFPR={ov['ssfpr']:.4f} ({ov['fp_at_switch']}/{ov['n_switch_neg']}) "
            f"| switch_recall={rec_s} ({ov['tp_at_switch']}/{ov['n_switch_pos']})"
        )
        for ex in ov["fp_examples"][:3]:
            print(f"    FP [{ex['id']}|{ex['lang_pair']}]: {ex['context']}")

    gir_ov = report["gir"]["overall"]
    print(
        f"\n--- GIR (Guard Intervention Rate) ---\n"
        f"  overall: GIR={gir_ov['gir']:.4f} ({gir_ov['intervened']}/{gir_ov['raw_total']}) "
        f"| dropped={gir_ov['dropped']} (invalid_local={gir_ov['drop_invalid_local_boundary']}, "
        f"stranded_open={gir_ov['drop_stranded_opening_punct']}, post_guards={gir_ov['drop_post_guards']}) "
        f"| level_promoted={gir_ov['level_promoted']}"
    )
    for sl, st in sorted(report["gir"]["per_slice"].items()):
        print(f"    {sl:<14}: GIR={st['gir']:.4f} ({st['intervened']}/{st['raw_total']}) dropped={st['dropped']}")

    retired = report["decoder_thinning_ablation"].get("transitional_bonuses_retired", False)
    print(f"\n--- Decoder-Thinning Ablation (dp:standard | transitional_bonuses_retired={retired}) ---")
    print(f"{'Variant':<26} {'All_Macro':>9} {'All_Unlab':>9} {'MP_Macro':>9} {'MP_Unlab':>9}")
    for name, res in report["decoder_thinning_ablation"]["summary"].items():
        ov = res["overall"]
        mp = res["modern_prose"]
        print(
            f"{name:<26} {ov['macro_f1']:>9.4f} {ov['unlabeled']['f1']:>9.4f} "
            f"{mp.get('macro_f1', 0.0):>9.4f} {mp.get('unlabeled', {}).get('f1', 0.0):>9.4f}"
        )

    print("\n--- 45k Pruned Vocab <unk> & Fertility Audit ---")
    p4_ov = report["vocab_audit"]["probe_v4_by_slice"]["overall"]
    print(
        f"  probe_v4 overall: tokens={p4_ov['total_tokens']} unk={p4_ov['unk_count']} "
        f"({p4_ov['unk_rate_pct']:.3f}%) | tok/word={p4_ov['tokens_per_word']:.3f} "
        f"tok/char={p4_ov['tokens_per_nonspace_char']:.3f}"
    )
    for sl, st in sorted(report["vocab_audit"]["probe_v4_by_slice"]["by_group"].items()):
        print(
            f"    {sl:<14}: unk={st['unk_count']:>3}/{st['total_tokens']:<5} ({st['unk_rate_pct']:>5.2f}%) "
            f"| {st['primary_fertility_unit']}={st['primary_fertility']:.3f}"
        )
    ref = report["vocab_audit"].get("reference_test_v3")
    if ref:
        rov = ref["overall"]
        print(
            f"  test_v3 overall : tokens={rov['total_tokens']} unk={rov['unk_count']} "
            f"({rov['unk_rate_pct']:.3f}%) | tok/word={rov['tokens_per_word']:.3f} "
            f"tok/char={rov['tokens_per_nonspace_char']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 mixed-text diagnostic probe.")
    parser.add_argument(
        "--probe",
        type=Path,
        default=REPO_ROOT / "data" / "probe_v4_mixed.jsonl",
        help="Annotated Phase 4 probe JSONL path.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "minilm_v3_pruned45k",
        help="Directory containing ONNX model, tokenizer.json, and inference_config.json.",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=None,
        help="Optional ONNX model filename inside --model-dir (default: model_int8.onnx).",
    )
    parser.add_argument(
        "--reference-dataset",
        type=Path,
        default=REPO_ROOT / "data" / "test_v3.jsonl",
        help="Reference JSONL dataset for <unk> and fertility comparison.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "phase4_v3_baseline_probe.json",
        help="Output JSON report path.",
    )
    parser.add_argument("--top-errors", type=int, default=15, help="Number of worst items to export.")
    args = parser.parse_args()

    report = evaluate_probe(
        args.probe,
        args.model_dir,
        model_file=args.model_file,
        reference_dataset=args.reference_dataset,
        top_errors=args.top_errors,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_summary_table(report)
    print(f"\nSaved JSON report -> {args.out}")


if __name__ == "__main__":
    main()
