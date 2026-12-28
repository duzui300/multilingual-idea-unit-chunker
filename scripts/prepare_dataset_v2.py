from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from chunker.packer import augment_comma_drop, pack_records, split_by_doc_id
from chunker.schema import read_jsonl, write_jsonl
from chunker.validator import compare_teachers, summarize_dataset, validate_record


def main() -> int:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    tb_v2 = read_jsonl("data/teacher_b_v2_5400.jsonl")
    ha_v2 = read_jsonl("data/helium_audit_v2_90.jsonl")

    tb_v2_by_id = {r["id"]: r for r in tb_v2}
    tb_v2_audit = [tb_v2_by_id[r["id"]] for r in ha_v2 if r["id"] in tb_v2_by_id]
    audit_report = compare_teachers(ha_v2, tb_v2_audit)
    Path("outputs/dual_teacher_audit_v2_90.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print("=== PHASE 2 CROSS-DOMAIN DUAL-TEACHER BLIND AUDIT (Helium A vs DeepSeek B) ===")
    print("matched:", audit_report["matched_count"], "overall:", json.dumps(audit_report["overall"]))
    for lang, st in sorted(audit_report["per_lang"].items()):
        print(
            f"  {lang}: n={st['count']:2d} unlab_f1={st['unlabeled']['f1']:.4f} "
            f"exact_f1={st['exact']['f1']:.4f}"
        )

    # Load v1 splits to guarantee strict zero leakage against v1 val/test and golden seeds
    v1_val = read_jsonl("data/val.jsonl")
    v1_test = read_jsonl("data/test.jsonl")
    golden = read_jsonl("phase1/tier1_seed_golden.jsonl")
    held_out_docs = {r["doc_id"] for r in v1_val + v1_test + golden}
    held_out_texts = {r["text"] for r in v1_val + v1_test + golden}

    v1_all_tb = read_jsonl("data/teacher_b_1350.jsonl")
    v1_train_raw = [
        r for r in v1_all_tb
        if r["doc_id"] not in held_out_docs and r["text"] not in held_out_texts
    ]
    for r in v1_train_raw:
        r.setdefault("domain", "wikipedia")

    v2_clean = [
        r for r in tb_v2
        if r["doc_id"] not in held_out_docs and r["text"] not in held_out_texts
    ]

    # Split v2 strictly by doc_id: 84% train / 8% val / 8% test
    v2_splits = split_by_doc_id(v2_clean, train_ratio=0.84, val_ratio=0.08, test_ratio=0.08, seed=2026)
    d_tr2 = {r["doc_id"] for r in v2_splits["train"]}
    d_va2 = {r["doc_id"] for r in v2_splits["val"]}
    d_te2 = {r["doc_id"] for r in v2_splits["test"]}
    assert not (d_tr2 & d_va2) and not (d_tr2 & d_te2) and not (d_va2 & d_te2), "v2 doc_id leakage"

    combined_train_raw = v1_train_raw + v2_splits["train"]
    d_tr_all = {r["doc_id"] for r in combined_train_raw}
    assert not (d_tr_all & d_va2) and not (d_tr_all & d_te2) and not (d_tr_all & held_out_docs), "cross-version leakage"

    packed_train = pack_records(
        combined_train_raw,
        max_chars=1100,
        min_items=1,
        max_items=3,
        seed=2026,
        single_item_prob=0.45,
    )
    seen_texts: set[str] = set()
    train_combined: list[dict] = []
    for rec in combined_train_raw + packed_train:
        if rec["text"] not in seen_texts:
            seen_texts.add(rec["text"])
            train_combined.append(rec)

    train_aug_raw = augment_comma_drop(
        train_combined,
        split_name="train",
        record_prob=0.15,
        comma_drop_prob=0.5,
        seed=2026,
    )
    train_v2 = [
        rec for rec in (
            aug if validate_record(aug["text"], aug["breaks"], aug["lang"]).ok else orig
            for orig, aug in zip(train_combined, train_aug_raw)
        )
        if validate_record(rec["text"], rec["breaks"], rec["lang"]).ok
    ]
    val_v2 = v2_splits["val"]
    test_v2 = v2_splits["test"]

    bad_counts: dict[str, int] = {}
    for split_name, ds in [("train_v2", train_v2), ("val_v2", val_v2), ("test_v2", test_v2)]:
        bad_counts[split_name] = sum(
            1 for r in ds if not validate_record(r["text"], r["breaks"], r["lang"]).ok
        )

    write_jsonl("data/train_v2.jsonl", train_v2)
    write_jsonl("data/val_v2.jsonl", val_v2)
    write_jsonl("data/test_v2.jsonl", test_v2)

    domain_counts = {
        "train_v2_raw": dict(Counter(r.get("domain", "wikipedia") for r in combined_train_raw)),
        "val_v2": dict(Counter(r.get("domain", "wikipedia") for r in val_v2)),
        "test_v2": dict(Counter(r.get("domain", "wikipedia") for r in test_v2)),
    }
    summary = {
        "v1_train_raw_merged": len(v1_train_raw),
        "v2_teacher_b_valid": len(v2_clean),
        "v2_splits_raw": {k: len(v) for k, v in v2_splits.items()},
        "train_v2_packed_plus_single": len(train_v2),
        "val_v2_count": len(val_v2),
        "test_v2_count": len(test_v2),
        "docs": {"train_v2": len(d_tr_all), "val_v2": len(d_va2), "test_v2": len(d_te2)},
        "domains": domain_counts,
        "bad_counts": bad_counts,
        "train_v2_summary": summarize_dataset(train_v2)["overall"],
        "val_v2_summary": summarize_dataset(val_v2)["overall"],
        "test_v2_summary": summarize_dataset(test_v2)["overall"],
    }
    Path("outputs/dataset_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print("DATASET_V2_READY:", json.dumps({
        "train_v2": len(train_v2),
        "val_v2": len(val_v2),
        "test_v2": len(test_v2),
        "docs": summary["docs"],
        "domains": domain_counts,
        "bad_counts": bad_counts,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
