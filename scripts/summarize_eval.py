from __future__ import annotations

import json
import sys
from pathlib import Path


def summarize(path: str) -> None:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"================ {d['config']['model']} ({path}) ================")
    tr = d["training"]
    cal = d["calibration"]
    print(f"best_epoch={tr['best_epoch']} val_macro_raw={tr['best_val_macro_f1']:.4f} val_macro_tuned={cal['val_macro_f1_tuned']:.4f} biases={cal['label_biases']}")
    for k in ["test_eval", "golden_eval", "counterfactual_comma_stripped_test"]:
        blk = d.get(k)
        if not blk or not blk.get("overall"):
            continue
        ov = blk["overall"]
        print(
            f"  [{k}] n={ov['count']} unlab_f1={ov['unlabeled']['f1']:.4f} "
            f"exact_f1={ov['exact']['f1']:.4f} L1={ov['level_1']['f1']:.4f} "
            f"L2={ov['level_2']['f1']:.4f} macro_f1={ov['macro_f1']:.4f} "
            f"hard_viol={ov['hard_violation_rate']:.4f}"
        )
        for lang, st in sorted(blk.get("per_lang", {}).items()):
            print(
                f"    {lang}: n={st['count']:2d} unlab={st['unlabeled']['f1']:.4f} "
                f"L1={st['level_1']['f1']:.4f} L2={st['level_2']['f1']:.4f} "
                f"macro={st['macro_f1']:.4f} viol={st['hard_violation_rate']:.3f} "
                f"avg_w={st['chunk_len_words']['mean']:.2f} avg_c={st['chunk_len_chars']['mean']:.1f}"
            )
    cf = d.get("counterfactual_comma_stripped_test")
    if cf:
        print(
            f"  [counterfactual_comma_stripped] modified={cf['modified_records']}/{cf['total_records']} "
            f"commas_removed={cf['total_commas_removed']} "
            f"all_macro={cf['all_test_original_macro_f1']:.4f}->{cf['all_test_stripped_macro_f1']:.4f} "
            f"(delta={cf['all_test_macro_f1_delta']:+.4f}) "
            f"mod_macro={cf['modified_subset_original_macro_f1']:.4f}->{cf['modified_subset_stripped_macro_f1']:.4f} "
            f"(delta={cf['modified_subset_macro_f1_delta']:+.4f})"
        )
    onnx = d.get("onnx")
    if onnx:
        print("  [ONNX]")
        bc = onnx.get("benchmark_cpu") or {}
        fp_b = bc.get("fp32") or {}
        i8_b = bc.get("int8") or {}
        print(
            f"    sizes: FP32={fp_b.get('file_size_mb')} MB -> INT8={i8_b.get('file_size_mb')} MB "
            f"(ratio={bc.get('size_compression_ratio')}x)"
        )
        print("    parity:", onnx.get("pytorch_vs_onnx_fp32_parity"))
        print("    macro_f1_comparison:", onnx.get("macro_f1_comparison"))
        for label, b in [("FP32", fp_b), ("INT8", i8_b)]:
            lats = b.get("latencies") or {}
            l256 = lats.get("len_256") or {}
            l512 = lats.get("len_512") or {}
            print(
                f"    {label} CPU: load={b.get('load_time_ms')}ms | "
                f"256tok P50={l256.get('p50_ms')}ms P95={l256.get('p95_ms')}ms | "
                f"512tok P50={l512.get('p50_ms')}ms P95={l512.get('p95_ms')}ms"
            )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
