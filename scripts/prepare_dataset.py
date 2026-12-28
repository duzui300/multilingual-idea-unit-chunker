from __future__ import annotations

import json
from pathlib import Path

from chunker.packer import augment_comma_drop, pack_records, split_by_doc_id
from chunker.schema import read_jsonl, write_jsonl
from chunker.validator import compare_teachers, summarize_dataset, validate_record


def main() -> int:
    tb = read_jsonl("data/teacher_b_1350.jsonl")
    ha = read_jsonl("data/helium_audit_90.jsonl")
    Path("outputs").mkdir(parents=True, exist_ok=True)

    tb_by_id = {r["id"]: r for r in tb}
    tb_audit = [tb_by_id[r["id"]] for r in ha if r["id"] in tb_by_id]
    audit_report = compare_teachers(ha, tb_audit)
    Path("outputs/dual_teacher_audit_90.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    print("=== DUAL-TEACHER 9-LANG BLIND AUDIT (Helium A vs DeepSeek B) ===")
    print("matched:", audit_report["matched_count"])
    print("overall:", json.dumps(audit_report["overall"]))
    for lang, st in sorted(audit_report["per_lang"].items()):
        uf1 = st["unlabeled"]["f1"]
        ef1 = st["exact"]["f1"]
        cnt = st["count"]
        print(f"  {lang}: n={cnt} unlabeled_f1={uf1:.4f} exact_f1={ef1:.4f}")

    splits = split_by_doc_id(tb, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, seed=42)
    d_tr = {r["doc_id"] for r in splits["train"]}
    d_va = {r["doc_id"] for r in splits["val"]}
    d_te = {r["doc_id"] for r in splits["test"]}
    assert not (d_tr & d_va) and not (d_tr & d_te) and not (d_va & d_te), "doc_id leakage detected"

    packed_train = pack_records(
        splits["train"],
        max_chars=1100,
        min_items=1,
        max_items=3,
        seed=42,
        single_item_prob=0.35,
    )
    seen_texts: set[str] = set()
    train_combined: list[dict] = []
    for rec in splits["train"] + packed_train:
        if rec["text"] not in seen_texts:
            seen_texts.add(rec["text"])
            train_combined.append(rec)

    train_aug_raw = augment_comma_drop(
        train_combined,
        split_name="train",
        record_prob=0.15,
        comma_drop_prob=0.5,
        seed=42,
    )
    train_aug = [
        aug if validate_record(aug["text"], aug["breaks"], aug["lang"]).ok else orig
        for orig, aug in zip(train_combined, train_aug_raw)
    ]
    val_records = splits["val"]
    test_records = splits["test"]

    bad_counts: dict[str, int] = {}
    for split_name, ds in [("train", train_aug), ("val", val_records), ("test", test_records)]:
        bad = sum(1 for r in ds if not validate_record(r["text"], r["breaks"], r["lang"]).ok)
        bad_counts[split_name] = bad

    write_jsonl("data/train.jsonl", train_aug)
    write_jsonl("data/val.jsonl", val_records)
    write_jsonl("data/test.jsonl", test_records)

    summary = {
        "teacher_b_valid": len(tb),
        "splits_raw": {k: len(v) for k, v in splits.items()},
        "splits_docs": {"train": len(d_tr), "val": len(d_va), "test": len(d_te)},
        "train_packed_plus_single": len(train_aug),
        "val_count": len(val_records),
        "test_count": len(test_records),
        "validation_failures_after_pack_aug": bad_counts,
        "train_summary": summarize_dataset(train_aug)["overall"],
        "val_summary": summarize_dataset(val_records)["overall"],
        "test_summary": summarize_dataset(test_records)["overall"],
    }
    Path("outputs/dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print("DATASET_READY:", json.dumps({
        "splits_raw": summary["splits_raw"],
        "splits_docs": summary["splits_docs"],
        "train_packed_plus_single": summary["train_packed_plus_single"],
        "bad_counts": bad_counts,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
