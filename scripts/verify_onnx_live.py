from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import scripts.train_and_eval as te
from chunker.inference import OnnxChunker
from chunker.schema import read_jsonl


def main() -> int:
    test_recs = read_jsonl("data/test.jsonl")

    pc_path = pathlib.Path("outputs/mmbert_v1/model_int8_per_channel.onnx")
    mm_c = OnnxChunker("outputs/mmbert_v1", model_file=pc_path.name)
    preds_mm = [mm_c.predict(r["text"], lang=r["lang"])["breaks"] for r in test_recs]
    ev_mm = te.evaluate_predictions(test_recs, preds_mm)["overall"]
    pc_size = round(pc_path.stat().st_size / (1024 * 1024), 2)
    print(
        f"mmBERT per_channel INT8 ({pc_size} MB): "
        f"macro_f1={ev_mm['macro_f1']:.4f} unlab_f1={ev_mm['unlabeled']['f1']:.4f} "
        f"L1={ev_mm['level_1']['f1']:.4f} L2={ev_mm['level_2']['f1']:.4f} "
        f"viol={ev_mm['hard_violation_rate']:.4f}"
    )

    ml_c = OnnxChunker("outputs/minilm_v1", model_file="model_int8.onnx")
    preds_ml = [ml_c.predict(r["text"], lang=r["lang"])["breaks"] for r in test_recs]
    ev_ml = te.evaluate_predictions(test_recs, preds_ml)["overall"]
    print(
        f"MiniLM INT8 OnnxChunker (112.63 MB): "
        f"macro_f1={ev_ml['macro_f1']:.4f} unlab_f1={ev_ml['unlabeled']['f1']:.4f} "
        f"L1={ev_ml['level_1']['f1']:.4f} L2={ev_ml['level_2']['f1']:.4f} "
        f"viol={ev_ml['hard_violation_rate']:.4f}"
    )

    demos = [
        ("en", "Chunk Reader 😀 highlights one idea unit at a time with the CSS Custom Highlight API, so pages keep their original DOM and layout."),
        ("ja", "今日は図書館でとても面白い本を見つけましたが、時間が足りなかったので明日また読みに行くつもりです。"),
        ("zh", "我们昨天晚上在图书馆里看了一本关于多语言自然语言处理的书，虽然内容很深奥但非常有启发。"),
        ("ko", "어제 도서관에서 흥미로운 책을 읽었는데 시간이 부족해서 내일 다시 가려고 합니다."),
    ]
    demo_outputs = {}
    for lang, text in demos:
        res = ml_c.predict(text, lang=lang)
        demo_outputs[lang] = {
            "chunks": [c["text"] for c in res["chunks"]],
            "breaks": res["breaks"],
            "utf16_spans_sample": res["utf16_spans"][:3],
        }
        print(f"DEMO_{lang.upper()}:", [c["text"] for c in res["chunks"]])

    long_en = " ".join([r["text"] for r in test_recs if r["lang"] == "en"][:8])
    res_long = ml_c.predict(long_en, lang="en")
    expected_utf16_end = len(long_en.encode("utf-16-le")) // 2
    assert res_long["utf16_spans"][-1]["end"] == expected_utf16_end
    print(f"LONG_EN_SLIDING_WINDOW: chars={len(long_en)} chunks={len(res_long['chunks'])} utf16_end={expected_utf16_end}")

    out_report = {
        "mmbert_per_channel_int8": {
            "size_mb": pc_size,
            "macro_f1": ev_mm["macro_f1"],
            "unlabeled_f1": ev_mm["unlabeled"]["f1"],
            "level_1_f1": ev_mm["level_1"]["f1"],
            "level_2_f1": ev_mm["level_2"]["f1"],
            "hard_violation_rate": ev_mm["hard_violation_rate"],
        },
        "minilm_int8_onnx_chunker": {
            "macro_f1": ev_ml["macro_f1"],
            "unlabeled_f1": ev_ml["unlabeled"]["f1"],
            "level_1_f1": ev_ml["level_1"]["f1"],
            "level_2_f1": ev_ml["level_2"]["f1"],
            "hard_violation_rate": ev_ml["hard_violation_rate"],
        },
        "demos": demo_outputs,
        "long_en_sliding_window": {
            "chars": len(long_en),
            "chunks": len(res_long["chunks"]),
            "utf16_end": expected_utf16_end,
        },
    }
    pathlib.Path("outputs/live_onnx_verify.json").write_text(
        json.dumps(out_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    print("END_TO_END_ONNXCHUNKER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
