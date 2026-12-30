#!/usr/bin/env python3
"""Measure Teacher B v4 vs Blind Helium agreement on the 88-item Phase 4 probe."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chunker.schema import read_jsonl
from chunker.server import detect_language
from chunker.validator import validate_bilingual_record, validate_record
from eval_phase4_probe import _prf, compute_ssfpr


def _eval_slice_metrics(
    gold_records: list[dict[str, Any]],
    pred_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    def _empty() -> dict[str, Any]:
        return {
            "count": 0,
            "ok_count": 0,
            "unlab": [0, 0, 0],
            "exact": [0, 0, 0],
            "l1": [0, 0, 0],
            "l2": [0, 0, 0],
            "gold_l1": 0,
            "gold_l2": 0,
            "pred_l1": 0,
            "pred_l2": 0,
            "exact_match": 0,
            "violations": 0,
        }

    overall = _empty()
    by_slice: dict[str, dict[str, Any]] = defaultdict(_empty)
    by_pair: dict[str, dict[str, Any]] = defaultdict(_empty)

    for g in gold_records:
        rid = g["id"]
        text = g["text"]
        sl = g.get("slice", "unknown")
        lp = g.get("lang_pair", g.get("lang", "unknown"))
        gold_breaks = g["breaks"]
        pred_rec = pred_by_id.get(rid)
        has_pred = pred_rec is not None
        pred_breaks = pred_rec["breaks"] if has_pred else []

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
        is_exact = int(has_pred and g_e == p_e)
        if has_pred:
            if "\n" in text:
                vres = validate_bilingual_record(text, pred_breaks, detect_lang=detect_language)
            else:
                lang = detect_language(text) if g.get("lang") in (None, "", "auto") else g["lang"]
                vres = validate_record(text, pred_breaks, lang)
            viol = int(not vres.ok)
        else:
            viol = 1

        for bucket in (overall, by_slice[sl], by_pair[lp]):
            bucket["count"] += 1
            bucket["ok_count"] += int(has_pred)
            for k, (tp, fp, fn) in counts.items():
                bucket[k][0] += tp
                bucket[k][1] += fp
                bucket[k][2] += fn
            bucket["gold_l1"] += len(g_l1)
            bucket["gold_l2"] += len(g_l2)
            bucket["pred_l1"] += len(p_l1)
            bucket["pred_l2"] += len(p_l2)
            bucket["exact_match"] += is_exact
            bucket["violations"] += viol

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        unlab = _prf(*b["unlab"])
        exact = _prf(*b["exact"])
        l1 = _prf(*b["l1"])
        l2 = _prf(*b["l2"])
        macro_f1 = round((float(l1["f1"]) + float(l2["f1"])) / 2.0, 6)
        n = b["count"]
        g_tot = b["gold_l1"] + b["gold_l2"]
        p_tot = b["pred_l1"] + b["pred_l2"]
        return {
            "count": n,
            "ok_count": b["ok_count"],
            "pass_rate": round(b["ok_count"] / n, 6) if n else 0.0,
            "level_1": l1,
            "level_2": l2,
            "macro_f1": macro_f1,
            "unlabeled": unlab,
            "exact": exact,
            "exact_match_rate": round(b["exact_match"] / n, 6) if n else 0.0,
            "hard_violation_rate": round(b["violations"] / n, 6) if n else 0.0,
            "gold_l2_ratio": round(b["gold_l2"] / g_tot, 4) if g_tot else 0.0,
            "pred_l2_ratio": round(b["pred_l2"] / p_tot, 4) if p_tot else 0.0,
        }

    return {
        "overall": _finalize(overall),
        "per_slice": {k: _finalize(v) for k, v in sorted(by_slice.items())},
        "per_lang_pair": {k: _finalize(v) for k, v in sorted(by_pair.items())},
    }


def evaluate_calibration(
    gold_path: Path,
    pred_path: Path,
    raw_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    gold = read_jsonl(gold_path)
    preds = read_jsonl(pred_path)
    raw = read_jsonl(raw_path)

    pred_by_id = {r["id"]: r for r in preds}

    # Latest raw trace per record ID
    latest_raw: dict[str, dict[str, Any]] = {}
    for r in raw:
        latest_raw[r["id"]] = r

    attempts_list = [int(latest_raw[g["id"]].get("attempts", 0)) for g in gold if g["id"] in latest_raw]
    ok_raw_count = sum(1 for g in gold if latest_raw.get(g["id"], {}).get("ok"))
    failed_items = [
        {
            "id": g["id"],
            "slice": g.get("slice"),
            "lang_pair": g.get("lang_pair"),
            "attempts": latest_raw.get(g["id"], {}).get("attempts"),
            "parse_error": latest_raw.get(g["id"], {}).get("parse_error"),
            "validation_failures": latest_raw.get(g["id"], {}).get("validation_failures"),
        }
        for g in gold
        if g["id"] not in pred_by_id
    ]

    usage_tot = Counter()
    for r in raw:
        for k, v in (r.get("usage") or {}).items():
            usage_tot[k] += int(v or 0)

    # Full-set metrics (failed items count as empty predictions) and ok-only metrics
    all_metrics = _eval_slice_metrics(gold, pred_by_id)
    ok_gold = [g for g in gold if g["id"] in pred_by_id]
    ok_only_metrics = _eval_slice_metrics(ok_gold, pred_by_id)

    ssfpr_items = [
        {
            "id": g["id"],
            "text": g["text"],
            "slice": g.get("slice", "unknown"),
            "lang_pair": g.get("lang_pair", g.get("lang", "unknown")),
            "gold_breaks": g["breaks"],
            "pred_breaks": pred_by_id[g["id"]]["breaks"] if g["id"] in pred_by_id else [],
        }
        for g in gold
    ]
    ssfpr = compute_ssfpr(ssfpr_items)

    report = {
        "gold_path": str(gold_path),
        "pred_path": str(pred_path),
        "raw_path": str(raw_path),
        "total_items": len(gold),
        "ok_count": len(pred_by_id),
        "ok_raw_count": ok_raw_count,
        "pass_rate": round(len(pred_by_id) / len(gold), 6) if gold else 0.0,
        "avg_attempts": round(sum(attempts_list) / len(attempts_list), 4) if attempts_list else 0.0,
        "first_attempt_ok": sum(
            1 for g in gold if latest_raw.get(g["id"], {}).get("ok") and latest_raw[g["id"]].get("attempts") == 1
        ),
        "second_attempt_ok": sum(
            1 for g in gold if latest_raw.get(g["id"], {}).get("ok") and latest_raw[g["id"]].get("attempts") == 2
        ),
        "usage": dict(usage_tot),
        "failed_items": failed_items,
        "metrics_all_88": all_metrics,
        "metrics_ok_only": ok_only_metrics,
        "ssfpr": ssfpr,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Teacher B v4 calibration on 88-item probe")
    parser.add_argument("--gold", type=Path, default=REPO_ROOT / "data" / "probe_v4_mixed.jsonl")
    parser.add_argument("--pred", type=Path, default=REPO_ROOT / "outputs" / "teacher_b_probe_v4_88.jsonl")
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "outputs" / "teacher_b_probe_v4_88_raw.jsonl")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "phase4_teacher_b_calibration_88.json",
    )
    args = parser.parse_args()

    rep = evaluate_calibration(args.gold, args.pred, args.raw, args.out)
    print(f"Pass rate: {rep['ok_count']}/{rep['total_items']} ({rep['pass_rate']*100:.2f}%), "
          f"avg_attempts={rep['avg_attempts']:.3f} "
          f"(1st={rep['first_attempt_ok']}, 2nd={rep['second_attempt_ok']})")
    ov = rep["metrics_all_88"]["overall"]
    print(f"Overall (all {rep['total_items']}): Macro-F1={ov['macro_f1']:.4f}, "
          f"L1-F1={ov['level_1']['f1']:.4f}, L2-F1={ov['level_2']['f1']:.4f}, "
          f"Unlabeled-F1={ov['unlabeled']['f1']:.4f}, Exact-F1={ov['exact']['f1']:.4f}")
    print("\nPer-slice (all 88):")
    for sl, m in rep["metrics_all_88"]["per_slice"].items():
        print(f"  {sl:14s} ok={m['ok_count']:2d}/{m['count']:2d} Macro={m['macro_f1']:.4f} "
              f"L1={m['level_1']['f1']:.4f} L2={m['level_2']['f1']:.4f} "
              f"Unlab={m['unlabeled']['f1']:.4f} goldL2={m['gold_l2_ratio']:.3f} predL2={m['pred_l2_ratio']:.3f}")
    print("\nPer-lang-pair (all 88):")
    for lp, m in rep["metrics_all_88"]["per_lang_pair"].items():
        print(f"  {lp:8s} ok={m['ok_count']:2d}/{m['count']:2d} Macro={m['macro_f1']:.4f} "
              f"L1={m['level_1']['f1']:.4f} L2={m['level_2']['f1']:.4f} "
              f"Unlab={m['unlabeled']['f1']:.4f} goldL2={m['gold_l2_ratio']:.3f} predL2={m['pred_l2_ratio']:.3f}")
    sf = rep["ssfpr"]["overall"]
    print(f"\nSSFPR overall: {sf['fp_at_switch']}/{sf['n_switch_neg']} = {sf['ssfpr']*100:.2f}% "
          f"(recall={sf['script_switch_recall']})")
    for lp, s in rep["ssfpr"]["per_lang_pair"].items():
        print(f"  SSFPR {lp:8s}: {s['fp_at_switch']}/{s['n_switch_neg']} = {s['ssfpr']*100:.2f}%")
    if rep["failed_items"]:
        print("\nFailed items:")
        for fi in rep["failed_items"]:
            print(" ", fi)
    print(f"\nSaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
