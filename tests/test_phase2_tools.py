from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from chunker.validator import validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_measure_peak_rss_mb_positive_on_current_os() -> None:
    train_mod = _load_script_module("scripts/train_and_eval.py", "train_and_eval_phase2")
    rss = train_mod._measure_peak_rss_mb()
    assert isinstance(rss, float)
    assert rss > 0.0
    alias_rss = train_mod._get_peak_rss_mb()
    assert isinstance(alias_rss, float)
    assert alias_rss > 0.0


def test_tune_label_biases_enforces_min_b2_recall_guard() -> None:
    train_mod = _load_script_module("scripts/train_and_eval.py", "train_and_eval_calib")
    # Token 0 ("Alpha") is gold O (no break) with logits [1.0, -5.0, 2.1]: only b2 < -1.1 flips it to O.
    text = "Alpha beta. Gamma delta."
    offsets = [(0, 5), (6, 10), (10, 11), (12, 17), (18, 23), (23, 24)]
    records = [
        {
            "lang": "en",
            "text": text,
            "breaks": [{"char_idx": 11, "level": 2}, {"char_idx": 17, "level": 1}],
        }
    ]
    logits = [
        [1.0, -5.0, 2.1],  # "Alpha": gold O, false-positive L2 unless b2 < -1.1
        [3.0, -5.0, -5.0], # "beta"
        [0.0, -5.0, 4.0],  # ".": strong gold L2
        [0.0, 4.0, -5.0],  # "Gamma": strong gold L1
        [3.0, -5.0, -5.0], # "delta"
        [3.0, -5.0, -5.0], # "."
    ]

    guarded = train_mod.tune_label_biases(records, [(logits, offsets)])
    assert guarded["min_b2_guard"] == pytest.approx(-0.6)
    assert guarded["label_biases"][2] >= -0.6

    unconstrained = train_mod.tune_label_biases(records, [(logits, offsets)], min_b2=-1.5)
    assert unconstrained["label_biases"][2] < -0.6
    assert unconstrained["val_macro_f1_tuned"] > guarded["val_macro_f1_tuned"]


def _build_synthetic_unigram_tokenizer_json() -> dict[str, Any]:
    vocab: list[list[Any]] = [
        ["<s>", 0.0],
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        [",", -1.2],
        [".", -1.3],
        ["\u2581", -1.4],
        ["a", -2.0],
        ["b", -2.1],
        ["e", -2.2],
        ["t", -2.3],
        ["\u2581alpha", -3.0],
        ["\u2581beta", -3.1],
        ["\u2581hello", -3.2],
        ["\u2581world", -3.3],
        ["\u2581\u043f\u0440\u0438\u0432\u0435\u0442", -1.5],  # Cyrillic, high raw score, unused
        ["\u2581\u0645\u0631\u062d\u0628\u0627", -1.6],        # Arabic, high raw score, unused
        ["\u2581cafe", -2.5],                                   # 9-lang Latin backfill
        ["\u2581\u65e5\u672c", -2.6],                           # 9-lang CJK backfill
        ["\u2581rare_unused_latin", -9.5],
        ["<mask>", 0.0],
    ]
    mask_id = len(vocab) - 1
    return {
        "version": "1.0",
        "truncation": None,
        "padding": {
            "strategy": "BatchLongest",
            "direction": "Right",
            "pad_to_multiple_of": None,
            "pad_id": 1,
            "pad_type_id": 0,
            "pad_token": "<pad>",
        },
        "added_tokens": [
            {"id": 0, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": mask_id, "content": "<mask>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
                "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
            },
        },
        "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always"},
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "vocab": vocab,
        },
    }


def test_prune_unigram_tokenizer_json_remapping_and_roundtrip() -> None:
    p2 = _load_script_module("scripts/phase2_quant_and_prune.py", "phase2_quant_and_prune")
    orig = _build_synthetic_unigram_tokenizer_json()
    # Corpus observed: "\u2581alpha" (11) and "\u2581beta" (12).
    token_counts = {11: 25, 12: 18}
    # Target 16 tokens: 0..10 (11 mandatory) + <mask> (1) + corpus (2: alpha, beta) + 2 backfill slots.
    pruned, kept_ids, stats = p2.prune_unigram_tokenizer_json(orig, token_counts, target_vocab=16)

    new_vocab = pruned["model"]["vocab"]
    new_pieces = [piece for piece, _ in new_vocab]
    assert len(new_vocab) == len(kept_ids) == 16
    assert stats["pruned_vocab_size"] == 16
    assert stats["orig_vocab_size"] == len(orig["model"]["vocab"])

    # Mandatory special tokens preserved with exact remapped IDs and zero out-of-bounds IDs.
    assert new_pieces[0] == "<s>"
    assert new_pieces[1] == "<pad>"
    assert new_pieces[2] == "</s>"
    assert new_pieces[3] == "<unk>"
    assert pruned["model"]["unk_id"] == 3
    assert pruned["padding"]["pad_id"] == 1

    added_map = {entry["content"]: entry["id"] for entry in pruned["added_tokens"]}
    assert added_map["<s>"] == 0
    assert added_map["<pad>"] == 1
    assert added_map["</s>"] == 2
    assert added_map["<unk>"] == 3
    assert added_map["<mask>"] == new_pieces.index("<mask>")
    assert all(0 <= entry["id"] < len(new_vocab) for entry in pruned["added_tokens"])

    pp_specials = pruned["post_processor"]["special_tokens"]
    assert pp_specials["<s>"]["ids"] == [0]
    assert pp_specials["</s>"]["ids"] == [2]

    # Corpus tokens kept, and 9-language backfill tokens preferred over Cyrillic/Arabic despite higher raw score.
    assert "\u2581alpha" in new_pieces
    assert "\u2581beta" in new_pieces
    assert "\u2581cafe" in new_pieces
    assert "\u2581\u65e5\u672c" in new_pieces
    assert "\u2581\u043f\u0440\u0438\u0432\u0435\u0442" not in new_pieces
    assert "\u2581\u0645\u0631\u062d\u0628\u0627" not in new_pieces

    # Optional real tokenizers.Tokenizer roundtrip when tokenizers is installed in the test environment.
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return

    tok_pruned = Tokenizer.from_str(json.dumps(pruned, ensure_ascii=False))
    enc = tok_pruned.encode("alpha beta.", add_special_tokens=True)
    assert enc.ids[0] == 0
    assert enc.ids[-1] == 2
    assert all(0 <= tid < len(new_vocab) for tid in enc.ids)
    decoded = tok_pruned.decode(enc.ids, skip_special_tokens=True)
    assert decoded.strip() == "alpha beta."


def _word_offsets(text: str) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and not text[j].isspace():
            j += 1
        offsets.append((i, j))
        i = j
    return offsets


def test_seam_eval_filtering_and_f1_on_synthetic_700plus_docs() -> None:
    p2 = _load_script_module("scripts/phase2_quant_and_prune.py", "phase2_quant_and_prune_seam")
    train_mod = _load_script_module("scripts/train_and_eval.py", "train_and_eval_seam")

    # Build 12 synthetic 75-word English paragraphs (total 900 tokens) with exact canonical breaks.
    paragraphs: list[dict[str, Any]] = []
    for p_idx in range(12):
        words = [f"tok{p_idx:02d}w{w:02d}" for w in range(75)]
        words[-1] = words[-1] + "."
        text = " ".join(words)
        offs = _word_offsets(text)
        breaks = [
            {"char_idx": offs[24][1], "level": 1},
            {"char_idx": offs[49][1], "level": 1},
        ]
        assert validate_record(text, breaks, "en").ok
        paragraphs.append(
            {
                "id": f"en-{p_idx:02d}",
                "doc_id": f"doc-{p_idx // 4}",
                "lang": "en",
                "text": text,
                "breaks": breaks,
            }
        )

    long_docs = p2.build_long_documents(
        paragraphs,
        lambda t: len(t.split()),
        min_tokens=700,
        min_docs_per_lang=2,
    )
    assert len(long_docs) >= 2
    for doc in long_docs:
        assert doc["token_count"] >= 700
        assert validate_record(doc["text"], doc["breaks"], "en").ok

    doc0 = long_docs[0]
    offsets0 = _word_offsets(doc0["text"])
    windows = train_mod.compute_windows(len(offsets0), window=510, stride=256, margin=64)
    seam_indices = p2.find_seam_token_indices(windows)
    assert len(seam_indices) >= 1

    seam_gold, int_gold = p2.filter_seam_zone_breaks(
        doc0["text"], offsets0, doc0["breaks"], seam_indices, margin=64
    )
    assert len(seam_gold) > 0
    assert len(int_gold) > 0
    assert len(seam_gold) + len(int_gold) == len(doc0["breaks"])
    assert {b["char_idx"] for b in seam_gold}.isdisjoint({b["char_idx"] for b in int_gold})

    # Exact predictions -> 1.0 everywhere.
    perfect = p2.evaluate_seam_documents(
        [doc0], [doc0["breaks"]], [offsets0], [seam_indices], margin=64
    )
    assert perfect["summary"]["overall_macro_f1"] == 1.0
    assert perfect["summary"]["seam_zone_macro_f1"] == 1.0
    assert perfect["summary"]["interior_macro_f1"] == 1.0
    assert perfect["summary"]["seam_minus_interior_macro_f1"] == 0.0

    # Drop all seam-zone predictions while keeping interior exact -> seam F1 = 0.0, interior F1 = 1.0.
    drop_seam = p2.evaluate_seam_documents(
        [doc0], [int_gold], [offsets0], [seam_indices], margin=64
    )
    assert drop_seam["summary"]["interior_macro_f1"] == 1.0
    assert drop_seam["summary"]["seam_zone_macro_f1"] == 0.0
    assert drop_seam["summary"]["seam_minus_interior_macro_f1"] == -1.0

    # Keep seam-zone exact while dropping all interior predictions -> seam F1 = 1.0, interior F1 = 0.0.
    drop_int = p2.evaluate_seam_documents(
        [doc0], [seam_gold], [offsets0], [seam_indices], margin=64
    )
    assert drop_int["summary"]["seam_zone_macro_f1"] == 1.0
    assert drop_int["summary"]["interior_macro_f1"] == 0.0
    assert drop_int["summary"]["seam_minus_interior_macro_f1"] == 1.0
