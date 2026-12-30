from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from chunker.inference import decode_token_predictions_to_breaks as core_decode
from chunker.schema import read_jsonl
from chunker.validator import validate_bilingual_record, validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_train_module() -> Any:
    path = REPO_ROOT / "scripts" / "train_and_eval.py"
    spec = importlib.util.spec_from_file_location("train_and_eval_v4", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _char_offsets(text: str) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(len(text))]


def _labels_from_breaks(text: str, breaks: list[dict[str, int]]) -> list[int]:
    labels = [0] * len(text)
    for b in breaks:
        idx = int(b["char_idx"])
        labels[idx - 1] = int(b["level"])
    return labels


def test_em_dash_breaks_preserved_with_zero_false_mid_word_split() -> None:
    train_mod = _load_train_module()
    text = (
        "For example, they often appear to express emotions—like frustration "
        "when struggling with a task—despite no explicit training to do so."
    )
    first_dash_end = text.index("emotions—") + len("emotions—")
    second_dash_end = text.index("task—") + len("task—")
    comma_end = text.index("example,") + len("example,")
    gold_breaks = [
        {"char_idx": comma_end, "level": 1},
        {"char_idx": first_dash_end, "level": 2},
        {"char_idx": second_dash_end, "level": 2},
    ]

    offsets = _char_offsets(text)
    labels = _labels_from_breaks(text, gold_breaks)

    decoded = train_mod.decode_token_predictions_to_breaks(text, offsets, labels, "en")
    assert decoded == gold_breaks
    assert decoded == core_decode(text, offsets, labels, "en")
    assert train_mod.check_hard_violations(text, decoded, "en") == []
    assert validate_record(text, decoded, "en").ok

    ev = train_mod.evaluate_predictions(
        [{"lang": "en", "text": text, "breaks": gold_breaks}],
        [decoded],
    )
    assert ev["overall"]["macro_f1"] == 1.0
    assert ev["overall"]["hard_violation_rate"] == 0.0
    assert ev["overall"]["violation_breakdown"] == {}


def test_bilingual_en_zh_auto_lang_preserves_et_al_and_cjk_breaks() -> None:
    train_mod = _load_train_module()
    text = (
        "For instance, Wang et al. (2025) and Chen et al. (2025) found that internal "
        "representations of personas are active in the fine-tuned model.\n"
        "第三，由于LLM是从其能够表示的角色库中进行选择，因此助手角色的特征可能在运行时被主动表征。"
    )
    et_al_end = text.index("al.") + len("al.")
    para_end = text.index("model.") + len("model.")
    zh_clause_1 = text.index("第三，") + len("第三，")
    zh_clause_2 = text.index("选择，") + len("选择，")
    zh_mid_cjk = text.index("特征") + len("特征")
    gold_breaks = [
        {"char_idx": et_al_end, "level": 1},
        {"char_idx": para_end, "level": 2},
        {"char_idx": zh_clause_1, "level": 1},
        {"char_idx": zh_clause_2, "level": 2},
        {"char_idx": zh_mid_cjk, "level": 1},
    ]

    offsets = _char_offsets(text)
    labels = _labels_from_breaks(text, gold_breaks)

    decoded = train_mod.decode_token_predictions_to_breaks(text, offsets, labels, "auto")
    assert decoded == gold_breaks
    by_idx = {b["char_idx"]: b["level"] for b in decoded}
    assert by_idx[et_al_end] == 1
    assert by_idx[para_end] == 2
    assert by_idx[zh_mid_cjk] == 1

    assert train_mod.check_hard_violations(text, decoded, "auto") == []
    assert validate_bilingual_record(text, decoded, detect_lang=train_mod.detect_language).ok

    missing_para = [b for b in decoded if b["char_idx"] != para_end]
    viols = train_mod.check_hard_violations(text, missing_para, "auto")
    assert "MISSING_PARAGRAPH_BREAK" in viols

    ev = train_mod.evaluate_predictions(
        [{"lang": "auto", "slice": "bilingual", "text": text, "breaks": gold_breaks}],
        [decoded],
    )
    assert ev["overall"]["macro_f1"] == 1.0
    assert ev["overall"]["hard_violation_rate"] == 0.0
    assert "auto" in ev["per_lang"]
    assert ev["per_slice"]["bilingual"]["macro_f1"] == 1.0


def test_probe_v4_mixed_gold_passes_decode_eval_dp_and_comma_strip() -> None:
    train_mod = _load_train_module()
    probe_path = REPO_ROOT / "data" / "probe_v4_mixed.jsonl"
    records = read_jsonl(probe_path)
    assert len(records) == 88
    assert any(r["lang"] == "auto" for r in records)

    gold_preds = [r["breaks"] for r in records]
    ev = train_mod.evaluate_predictions(records, gold_preds)
    assert ev["overall"]["macro_f1"] == 1.0
    assert ev["overall"]["hard_violation_rate"] == 0.0
    assert set(ev["per_slice"].keys()) == {
        "bilingual",
        "cross_script",
        "modern_prose",
        "same_script",
    }

    bilingual_sample = next(r for r in records if r["id"] == "p4_053")
    offsets = _char_offsets(bilingual_sample["text"])
    labels = _labels_from_breaks(bilingual_sample["text"], bilingual_sample["breaks"])
    logits = [
        [3.0, -2.0, -2.0]
        if lbl == 0
        else ([-2.0, 3.0, -2.0] if lbl == 1 else [-2.0, -2.0, 3.0])
        for lbl in labels
    ]

    decoded = train_mod.decode_from_logits([bilingual_sample], [(logits, offsets)])
    assert decoded == [bilingual_sample["breaks"]]

    dp_res = train_mod._evaluate_dp_from_logits([bilingual_sample], [(logits, offsets)])
    assert set(dp_res.keys()) == {"short", "standard", "long"}
    for gran in ("short", "standard", "long"):
        assert dp_res[gran]["overall"]["hard_violation_rate"] == 0.0

    stripped, _ = train_mod.strip_all_non_numeric_commas(bilingual_sample)
    assert stripped["lang"] == "auto"


def test_cli_extra_eval_parser_and_validation() -> None:
    train_mod = _load_train_module()
    base_argv = [
        "--model", "xlm-roberta-base",
        "--train", "data/train_v4.jsonl",
        "--val", "data/val_v3_v4.jsonl",
        "--test", "data/test_v4.jsonl",
        "--output-dir", "outputs/v4_run",
    ]

    defaults = train_mod.parse_args(base_argv)
    assert defaults.extra_eval == []
    assert train_mod.parse_extra_evals(defaults.extra_eval) == {}

    parsed_args = train_mod.parse_args(
        base_argv
        + [
            "--extra-test", "data/test.jsonl",
            "--golden", "data/golden.jsonl",
            "--extra-eval", "val_v4=data/val_v4.jsonl",
            "--extra-eval", "test_v3=data/test_v3.jsonl",
            "--extra-eval", "test_v2=data/test_v2.jsonl",
            "--extra-eval", "test_v1=data/test.jsonl",
            "--extra-eval", "probe_v4_mixed=data/probe_v4_mixed.jsonl",
        ]
    )
    assert parsed_args.extra_test == "data/test.jsonl"
    assert parsed_args.golden == "data/golden.jsonl"
    specs = train_mod.parse_extra_evals(parsed_args.extra_eval)
    assert list(specs.items()) == [
        ("val_v4", "data/val_v4.jsonl"),
        ("test_v3", "data/test_v3.jsonl"),
        ("test_v2", "data/test_v2.jsonl"),
        ("test_v1", "data/test.jsonl"),
        ("probe_v4_mixed", "data/probe_v4_mixed.jsonl"),
    ]

    with pytest.raises(ValueError, match="NAME=PATH"):
        train_mod.parse_extra_evals(["missing_equals_path.jsonl"])
    with pytest.raises(ValueError, match="non-empty"):
        train_mod.parse_extra_evals(["=data/test.jsonl"])
    with pytest.raises(ValueError, match="non-empty"):
        train_mod.parse_extra_evals(["test_v4="])
    with pytest.raises(ValueError, match="Duplicate"):
        train_mod.parse_extra_evals(["dup=a.jsonl", "dup=b.jsonl"])
