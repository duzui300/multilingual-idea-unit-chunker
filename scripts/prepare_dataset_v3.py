#!/usr/bin/env python3
"""Build Phase 3 multilingual chunking dataset (train_v3 / val_v3 / test_v3).

Merges clean non-leaking v1 + v2 + v3 Teacher B annotations with strict
zero-leakage enforcement against all v1/v2/v3/golden holdouts, stratified
doc_id splitting by (lang, source_domain), 1-4 same-doc paragraph packing,
and language-aware comma-drop augmentation (default 15%, Chinese 35%).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
from typing import Any
import unicodedata

from chunker.packer import _droppable_comma_positions, drop_commas_record, pack_records
from chunker.schema import read_jsonl, write_jsonl
from chunker.validator import compare_teachers, summarize_dataset, validate_record

DOC_ID_SPLIT_RE = re.compile(r"^([a-z]+)[:\-]([a-z]{2,3})[:\-](.+)$", re.IGNORECASE)
ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200c\u200d\u00ad]")

DEFAULT_HOLDOUTS: tuple[str, ...] = (
    "data/val.jsonl",
    "data/test.jsonl",
    "data/val_v2.jsonl",
    "data/test_v2.jsonl",
    "phase1/tier1_seed_golden.jsonl",
)


def canonicalize_doc_id(doc_id: str) -> str:
    s = (doc_id or "").strip().lower()
    m = DOC_ID_SPLIT_RE.match(s)
    if not m:
        return s
    dom, lang, pid = m.group(1), m.group(2), m.group(3)
    if dom == "wiki":
        dom = "wikipedia"
    return f"{dom}:{lang}:{pid}"


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = ZERO_WIDTH_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def infer_domain(rec: dict[str, Any]) -> str:
    dom = (rec.get("source_domain") or rec.get("domain") or "").strip().lower()
    if dom:
        return "wikipedia" if dom == "wiki" else dom
    did = canonicalize_doc_id(rec.get("doc_id", ""))
    if ":" in did:
        return did.split(":", 1)[0]
    return "wikipedia"


def normalize_record_metadata(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    dom = infer_domain(out)
    out["source_domain"] = dom
    out["domain"] = dom
    out["breaks"] = [dict(b) for b in out["breaks"]]
    return out


def load_holdout_guard(paths: Sequence[Path]) -> tuple[set[str], set[str], dict[str, int]]:
    canon_docs: set[str] = set()
    norm_texts: set[str] = set()
    counts: dict[str, int] = {}
    for path in paths:
        if not path.exists():
            counts[str(path)] = 0
            continue
        rows = read_jsonl(path)
        counts[str(path)] = len(rows)
        for r in rows:
            did = r.get("doc_id")
            if did:
                canon_docs.add(canonicalize_doc_id(did))
            txt = r.get("text")
            if txt:
                norm_texts.add(normalize_text(txt))
    return canon_docs, norm_texts, counts


def filter_clean_records(
    records: Sequence[dict[str, Any]],
    *,
    blocked_docs: set[str],
    blocked_texts: set[str],
    skip_derived: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    stats = {"input": len(records), "skipped_derived": 0, "blocked_leak": 0, "invalid": 0, "kept": 0}
    for raw in records:
        if skip_derived and (
            raw.get("augmented")
            or "__pack_" in str(raw.get("id", ""))
            or (isinstance(raw.get("source_ids"), list) and len(raw["source_ids"]) > 1)
        ):
            stats["skipped_derived"] += 1
            continue
        cdoc = canonicalize_doc_id(raw.get("doc_id", ""))
        ntxt = normalize_text(raw.get("text", ""))
        if cdoc in blocked_docs or ntxt in blocked_texts:
            stats["blocked_leak"] += 1
            continue
        rec = normalize_record_metadata(raw)
        if not validate_record(rec["text"], rec["breaks"], rec["lang"]).ok:
            stats["invalid"] += 1
            continue
        kept.append(rec)
    stats["kept"] = len(kept)
    return kept, stats


def _allocate_domain_quotas(domain_totals: dict[str, int], target: int) -> dict[str, int]:
    total = sum(domain_totals.values())
    if total <= 0 or target <= 0:
        return {d: 0 for d in domain_totals}
    raw = {d: (target * count) / total for d, count in domain_totals.items()}
    quotas = {d: int(v) for d, v in raw.items()}
    rem = target - sum(quotas.values())
    order = sorted(domain_totals.keys(), key=lambda d: (raw[d] - quotas[d], domain_totals[d]), reverse=True)
    for d in order:
        if rem <= 0:
            break
        quotas[d] += 1
        rem -= 1
    return quotas


def stratified_split_by_doc_id(
    records: Sequence[dict[str, Any]],
    *,
    val_per_lang: int = 50,
    test_per_lang: int = 50,
    seed: int = 202603,
) -> dict[str, list[dict[str, Any]]]:
    docs_by_canon: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        docs_by_canon[canonicalize_doc_id(rec["doc_id"])].append(rec)

    by_lang_dom: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for cdoc in sorted(docs_by_canon):
        first = docs_by_canon[cdoc][0]
        by_lang_dom[first["lang"]][infer_domain(first)].append(cdoc)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for lang in sorted(by_lang_dom):
        dom_docs = by_lang_dom[lang]
        dom_para_totals = {
            dom: sum(len(docs_by_canon[d]) for d in doc_list)
            for dom, doc_list in dom_docs.items()
        }
        total_lang_paras = sum(dom_para_totals.values())
        eff_val = min(val_per_lang, max(0, total_lang_paras // 5)) if total_lang_paras < (val_per_lang + test_per_lang) * 2 else val_per_lang
        eff_test = min(test_per_lang, max(0, total_lang_paras // 5)) if total_lang_paras < (val_per_lang + test_per_lang) * 2 else test_per_lang

        val_quotas = _allocate_domain_quotas(dom_para_totals, eff_val)
        test_quotas = _allocate_domain_quotas(dom_para_totals, eff_test)

        val_docs: list[str] = []
        test_docs: list[str] = []
        train_docs: list[str] = []
        val_count = 0
        test_count = 0

        for dom in sorted(dom_docs):
            pool = list(dom_docs[dom])
            rng.shuffle(pool)
            v_target = val_quotas[dom]
            t_target = test_quotas[dom]
            v_cur = 0
            t_cur = 0
            idx = 0

            # Keep at least 1 doc for train when a domain has >= 2 docs.
            while idx < len(pool) - 1 and v_cur < v_target:
                doc_len = len(docs_by_canon[pool[idx]])
                if v_cur > 0 and (v_cur + doc_len - v_target) > (v_target - v_cur):
                    break
                val_docs.append(pool[idx])
                v_cur += doc_len
                val_count += doc_len
                idx += 1

            while idx < len(pool) - 1 and t_cur < t_target:
                doc_len = len(docs_by_canon[pool[idx]])
                if t_cur > 0 and (t_cur + doc_len - t_target) > (t_target - t_cur):
                    break
                test_docs.append(pool[idx])
                t_cur += doc_len
                test_count += doc_len
                idx += 1

            train_docs.extend(pool[idx:])

        # Top up val/test from remaining train_docs if rounding left a small shortfall.
        rng.shuffle(train_docs)
        remaining_train: list[str] = []
        for cdoc in train_docs:
            doc_len = len(docs_by_canon[cdoc])
            if val_count < eff_val and (val_count + doc_len - eff_val) <= (eff_val - val_count) and len(remaining_train) + 1 < len(train_docs):
                val_docs.append(cdoc)
                val_count += doc_len
            elif test_count < eff_test and (test_count + doc_len - eff_test) <= (eff_test - test_count) and len(remaining_train) + 1 < len(train_docs):
                test_docs.append(cdoc)
                test_count += doc_len
            else:
                remaining_train.append(cdoc)

        for split_name, bucket in (("train", remaining_train), ("val", val_docs), ("test", test_docs)):
            for cdoc in bucket:
                splits[split_name].extend(docs_by_canon[cdoc])

    return splits


def augment_comma_drop_by_lang(
    records: Sequence[dict[str, Any]],
    *,
    default_rate: float = 0.15,
    zh_rate: float = 0.35,
    comma_drop_prob: float = 0.50,
    seed: int = 202603,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    aug_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "eligible": 0, "attempted": 0, "accepted": 0, "fallback": 0}
    )

    for rec in records:
        lang = rec["lang"]
        st = aug_stats[lang]
        st["total"] += 1
        rate = zh_rate if lang == "zh" else default_rate
        has_commas = bool(_droppable_comma_positions(rec["text"], lang))
        if has_commas:
            st["eligible"] += 1
        if has_commas and rng.random() < rate:
            st["attempted"] += 1
            aug = drop_commas_record(rec, drop_prob=comma_drop_prob, rng=rng)
            if validate_record(aug["text"], aug["breaks"], lang).ok:
                out.append(aug)
                st["accepted"] += 1
            else:
                out.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})
                st["fallback"] += 1
        else:
            out.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})

    return out, {k: dict(v) for k, v in sorted(aug_stats.items())}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Phase 3 multi-register dataset (v3).")
    parser.add_argument("--v1-train", type=Path, default=Path("data/teacher_b_1350.jsonl"))
    parser.add_argument("--v2-teacher-b", type=Path, default=Path("data/teacher_b_v2_5400.jsonl"))
    parser.add_argument("--v3-teacher-b", type=Path, default=Path("data/teacher_b_v3_6300.jsonl"))
    parser.add_argument("--helium-audit-v3", type=Path, default=Path("data/helium_audit_v3_90.jsonl"))
    parser.add_argument(
        "--protected-holdouts",
        type=Path,
        nargs="+",
        default=[Path(p) for p in DEFAULT_HOLDOUTS],
    )
    parser.add_argument("--train-out", type=Path, default=Path("data/train_v3.jsonl"))
    parser.add_argument("--val-out", type=Path, default=Path("data/val_v3.jsonl"))
    parser.add_argument("--test-out", type=Path, default=Path("data/test_v3.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("outputs/dataset_v3_summary.json"))
    parser.add_argument("--audit-out", type=Path, default=Path("outputs/dual_teacher_audit_v3_90.json"))
    parser.add_argument("--val-per-lang", type=int, default=50)
    parser.add_argument("--test-per-lang", type=int, default=50)
    parser.add_argument("--max-pack-chars", type=int, default=1250)
    parser.add_argument("--min-pack-items", type=int, default=1)
    parser.add_argument("--max-pack-items", type=int, default=4)
    parser.add_argument("--single-item-prob", type=float, default=0.40)
    parser.add_argument("--comma-drop-rate", type=float, default=0.15)
    parser.add_argument("--zh-comma-drop-rate", type=float, default=0.35)
    parser.add_argument("--comma-drop-prob", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=202603)
    return parser


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)

    tb_v3_raw = read_jsonl(args.v3_teacher_b)

    audit_summary: dict[str, Any] | None = None
    if args.helium_audit_v3 and args.helium_audit_v3.exists():
        ha_v3 = read_jsonl(args.helium_audit_v3)
        tb_v3_by_id = {r["id"]: r for r in tb_v3_raw}
        tb_v3_audit = [tb_v3_by_id[r["id"]] for r in ha_v3 if r["id"] in tb_v3_by_id]
        audit_report = compare_teachers(ha_v3, tb_v3_audit)
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(
            json.dumps(audit_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        audit_summary = {
            "matched_count": audit_report["matched_count"],
            "overall": audit_report["overall"],
        }

    held_out_docs, held_out_texts, holdout_file_counts = load_holdout_guard(args.protected_holdouts)

    v3_clean, v3_filter_stats = filter_clean_records(
        tb_v3_raw,
        blocked_docs=held_out_docs,
        blocked_texts=held_out_texts,
        skip_derived=True,
    )
    v3_splits = stratified_split_by_doc_id(
        v3_clean,
        val_per_lang=args.val_per_lang,
        test_per_lang=args.test_per_lang,
        seed=args.seed,
    )
    val_v3 = v3_splits["val"]
    test_v3 = v3_splits["test"]

    d_va3 = {canonicalize_doc_id(r["doc_id"]) for r in val_v3}
    d_te3 = {canonicalize_doc_id(r["doc_id"]) for r in test_v3}
    t_va3 = {normalize_text(r["text"]) for r in val_v3}
    t_te3 = {normalize_text(r["text"]) for r in test_v3}
    assert not (d_va3 & d_te3), "val_v3 / test_v3 doc_id overlap"
    assert not (t_va3 & t_te3), "val_v3 / test_v3 text overlap"

    all_blocked_docs = held_out_docs | d_va3 | d_te3
    all_blocked_texts = held_out_texts | t_va3 | t_te3

    v1_rows = read_jsonl(args.v1_train) if args.v1_train.exists() else []
    v2_rows = read_jsonl(args.v2_teacher_b) if args.v2_teacher_b.exists() else []

    v1_train_clean, v1_filter_stats = filter_clean_records(
        v1_rows,
        blocked_docs=all_blocked_docs,
        blocked_texts=all_blocked_texts,
        skip_derived=True,
    )
    v2_train_clean, v2_filter_stats = filter_clean_records(
        v2_rows,
        blocked_docs=all_blocked_docs,
        blocked_texts=all_blocked_texts,
        skip_derived=True,
    )
    v3_train_clean = v3_splits["train"]

    combined_train_raw: list[dict[str, Any]] = []
    seen_raw_texts: set[str] = set()
    for rec in v1_train_clean + v2_train_clean + v3_train_clean:
        nt = normalize_text(rec["text"])
        if nt in seen_raw_texts:
            continue
        seen_raw_texts.add(nt)
        combined_train_raw.append(rec)

    doc_domain_map = {r["doc_id"]: infer_domain(r) for r in combined_train_raw}
    packed_train_raw = pack_records(
        combined_train_raw,
        max_chars=args.max_pack_chars,
        min_items=args.min_pack_items,
        max_items=args.max_pack_items,
        seed=args.seed,
        single_item_prob=args.single_item_prob,
    )
    packed_train: list[dict[str, Any]] = []
    for rec in packed_train_raw:
        dom = doc_domain_map.get(rec["doc_id"], infer_domain(rec))
        rec["source_domain"] = dom
        rec["domain"] = dom
        packed_train.append(rec)

    train_combined: list[dict[str, Any]] = []
    seen_combined_texts: set[str] = set()
    for rec in combined_train_raw + packed_train:
        nt = normalize_text(rec["text"])
        if nt in seen_combined_texts or nt in all_blocked_texts:
            continue
        seen_combined_texts.add(nt)
        train_combined.append(rec)

    train_v3_aug, aug_stats = augment_comma_drop_by_lang(
        train_combined,
        default_rate=args.comma_drop_rate,
        zh_rate=args.zh_comma_drop_rate,
        comma_drop_prob=args.comma_drop_prob,
        seed=args.seed,
    )

    train_v3 = [
        r for r in train_v3_aug
        if validate_record(r["text"], r["breaks"], r["lang"]).ok
    ]

    d_tr_all = {canonicalize_doc_id(r["doc_id"]) for r in train_v3}
    t_tr_all = {normalize_text(r["text"]) for r in train_v3}
    assert not (d_tr_all & all_blocked_docs), "train_v3 doc_id leaked into protected holdouts"
    assert not (t_tr_all & all_blocked_texts), "train_v3 text leaked into protected holdouts"
    assert not (d_va3 & held_out_docs), "val_v3 doc_id leaked into protected holdouts"
    assert not (d_te3 & held_out_docs), "test_v3 doc_id leaked into protected holdouts"

    bad_counts = {
        split_name: sum(1 for r in ds if not validate_record(r["text"], r["breaks"], r["lang"]).ok)
        for split_name, ds in (("train_v3", train_v3), ("val_v3", val_v3), ("test_v3", test_v3))
    }
    assert all(v == 0 for v in bad_counts.values()), f"validation failures detected: {bad_counts}"

    write_jsonl(args.train_out, train_v3)
    write_jsonl(args.val_out, val_v3)
    write_jsonl(args.test_out, test_v3)

    summary: dict[str, Any] = {
        "config": {
            "val_per_lang": args.val_per_lang,
            "test_per_lang": args.test_per_lang,
            "max_pack_chars": args.max_pack_chars,
            "min_pack_items": args.min_pack_items,
            "max_pack_items": args.max_pack_items,
            "single_item_prob": args.single_item_prob,
            "comma_drop_rate": args.comma_drop_rate,
            "zh_comma_drop_rate": args.zh_comma_drop_rate,
            "comma_drop_prob": args.comma_drop_prob,
            "seed": args.seed,
        },
        "protected_holdout_counts": holdout_file_counts,
        "protected_holdout_canon_docs": len(held_out_docs),
        "input_filter_stats": {
            "v1_train": v1_filter_stats,
            "v2_teacher_b": v2_filter_stats,
            "v3_teacher_b": v3_filter_stats,
        },
        "v3_splits_raw": {k: len(v) for k, v in v3_splits.items()},
        "combined_train_raw_count": len(combined_train_raw),
        "train_v3_count": len(train_v3),
        "val_v3_count": len(val_v3),
        "test_v3_count": len(test_v3),
        "distinct_canon_docs": {
            "train_v3": len(d_tr_all),
            "val_v3": len(d_va3),
            "test_v3": len(d_te3),
        },
        "per_lang_counts": {
            "train_v3": dict(sorted(Counter(r["lang"] for r in train_v3).items())),
            "val_v3": dict(sorted(Counter(r["lang"] for r in val_v3).items())),
            "test_v3": dict(sorted(Counter(r["lang"] for r in test_v3).items())),
        },
        "domains": {
            "train_v3_raw": dict(sorted(Counter(infer_domain(r) for r in combined_train_raw).items())),
            "train_v3_final": dict(sorted(Counter(infer_domain(r) for r in train_v3).items())),
            "val_v3": dict(sorted(Counter(infer_domain(r) for r in val_v3).items())),
            "test_v3": dict(sorted(Counter(infer_domain(r) for r in test_v3).items())),
        },
        "comma_drop_augmentation_by_lang": aug_stats,
        "zero_leakage_checks": {
            "train_vs_all_holdouts_doc_overlap": len(d_tr_all & all_blocked_docs),
            "train_vs_all_holdouts_text_overlap": len(t_tr_all & all_blocked_texts),
            "val_vs_test_v3_doc_overlap": len(d_va3 & d_te3),
            "val_v3_vs_prior_holdouts_doc_overlap": len(d_va3 & held_out_docs),
            "test_v3_vs_prior_holdouts_doc_overlap": len(d_te3 & held_out_docs),
        },
        "bad_counts": bad_counts,
        "dual_teacher_audit_v3": audit_summary,
        "train_v3_summary": summarize_dataset(train_v3)["overall"],
        "val_v3_summary": summarize_dataset(val_v3)["overall"],
        "test_v3_summary": summarize_dataset(test_v3)["overall"],
    }
    args.summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_pipeline(args)
    print(
        "DATASET_V3_READY:",
        json.dumps(
            {
                "train_v3": summary["train_v3_count"],
                "val_v3": summary["val_v3_count"],
                "test_v3": summary["test_v3_count"],
                "docs": summary["distinct_canon_docs"],
                "domains_val_v3": summary["domains"]["val_v3"],
                "domains_test_v3": summary["domains"]["test_v3"],
                "zero_leakage_checks": summary["zero_leakage_checks"],
                "bad_counts": summary["bad_counts"],
            },
            ensure_ascii=False,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
