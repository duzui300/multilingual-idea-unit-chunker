from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from chunker.inference import (
    WindowPrediction,
    WindowSpec,
    align_char_breaks_to_tokens,
    compute_windows,
    decode_token_predictions_to_breaks,
    merge_window_breaks,
    stitch_window_labels,
)
from chunker.schema import to_utf16_spans
from chunker.validator import validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_align_leading_space_and_multi_subword_tokens() -> None:
    text = "Chunk Reader highlights one idea unit at a time. It keeps the original DOM."
    breaks = [
        {"char_idx": 12, "level": 1},
        {"char_idx": 37, "level": 1},
        {"char_idx": 48, "level": 2},
    ]
    # Gemma 2 / SentencePiece style offsets include leading whitespace and split Reader/highlights.
    offsets = [
        (0, 0),    # <bos>
        (0, 5),    # "Chunk"
        (5, 10),   # " Read"
        (10, 12),  # "er"  <- must receive level 1 for char_idx=12
        (12, 17),  # " high" <- leading space starts at 12, must stay 0
        (17, 23),  # "lights"
        (23, 27),  # " one"
        (27, 32),  # " idea"
        (32, 37),  # " unit" <- must receive level 1 for char_idx=37
        (37, 40),  # " at"
        (40, 42),  # " a"
        (42, 47),  # " time"
        (47, 48),  # "." <- must receive level 2 for char_idx=48
        (48, 51),  # " It"
        (51, 57),  # " keeps"
        (57, 61),  # " the"
        (61, 70),  # " original"
        (70, 74),  # " DOM"
        (74, 75),  # "."
        (0, 0),    # <eos>
    ]
    labels = align_char_breaks_to_tokens(text, offsets, breaks)
    assert labels[0] == -100
    assert labels[-1] == -100
    assert labels[2] == 0
    assert labels[3] == 1
    assert labels[4] == 0
    assert labels[5] == 0
    assert labels[8] == 1
    assert labels[11] == 0
    assert labels[12] == 2
    assert sum(1 for x in labels if x == 1) == 2
    assert sum(1 for x in labels if x == 2) == 1

    decoded = decode_token_predictions_to_breaks(text, offsets, labels, "en")
    assert decoded == breaks


def test_align_cjk_unspaced_and_utf8_byte_fallback_tokens() -> None:
    text_ja = "図書館とは、図書を収集する機関である。"
    offsets_ja = [
        (0, 0),
        (0, 2),   # 図書
        (2, 3),   # 館
        (3, 5),   # とは
        (5, 6),   # 、 <- level 1
        (6, 8),   # 図書
        (8, 9),   # を
        (9, 11),  # 収集
        (11, 13), # する <- level 2
        (13, 15), # 機関
        (15, 18), # である
        (18, 19), # 。
        (0, 0),
    ]
    breaks_ja = [{"char_idx": 6, "level": 1}, {"char_idx": 13, "level": 2}]
    labels_ja = align_char_breaks_to_tokens(text_ja, offsets_ja, breaks_ja)
    assert labels_ja == [-100, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, -100]
    assert decode_token_predictions_to_breaks(text_ja, offsets_ja, labels_ja, "ja") == breaks_ja

    # Byte-fallback splits emoji 😀 (index 5..6) into 4 tokens sharing offset (5, 6):
    # only the final byte token should receive the break label.
    text_emoji = "Read 😀 fast now."
    offsets_emoji = [
        (0, 0),
        (0, 4),   # "Read"
        (4, 5),   # " " (pure whitespace token)
        (5, 6),   # <0xF0>
        (5, 6),   # <0x9F>
        (5, 6),   # <0x98>
        (5, 6),   # <0x80> <- last byte token gets label 1
        (6, 11),  # " fast"
        (11, 15), # " now"
        (15, 16), # "."
        (0, 0),
    ]
    labels_emoji = align_char_breaks_to_tokens(text_emoji, offsets_emoji, [{"char_idx": 6, "level": 1}])
    assert labels_emoji == [-100, 0, 0, 0, 0, 0, 1, 0, 0, 0, -100]
    assert decode_token_predictions_to_breaks(text_emoji, offsets_emoji, labels_emoji, "en") == [
        {"char_idx": 6, "level": 1}
    ]


def test_align_ignores_breaks_past_truncated_sequence() -> None:
    text = "Short prefix then much longer suffix."
    offsets = [(0, 0), (0, 5), (5, 12), (0, 0)]
    labels = align_char_breaks_to_tokens(
        text,
        offsets,
        [{"char_idx": 12, "level": 1}, {"char_idx": 30, "level": 2}],
    )
    assert labels == [-100, 0, 1, -100]


def test_compute_windows_and_center_trust_override_on_1100_tokens() -> None:
    assert compute_windows(0) == []
    assert compute_windows(200, window=512, stride=256, margin=64) == [WindowSpec(0, 200, 0, 200)]

    with pytest.raises(ValueError, match="stride"):
        compute_windows(1100, window=512, stride=450, margin=64)

    num_tokens = 1100
    windows = compute_windows(num_tokens, window=512, stride=256, margin=64)
    assert len(windows) == 4
    assert windows[0].trust_start == 0
    assert windows[-1].trust_end == num_tokens

    # Exact gap-free partition of [0, 1100) with >= 64-token margin on every interior edge.
    for i, w in enumerate(windows):
        assert w.win_end - w.win_start == 512
        assert w.win_start <= w.trust_start < w.trust_end <= w.win_end
        if i > 0:
            assert w.trust_start == windows[i - 1].trust_end
            assert w.trust_start - w.win_start >= 64
        if i < len(windows) - 1:
            assert w.win_end - w.trust_end >= 64

    # Simulate a 1,100-token paragraph (each token is a 4-char word + space).
    words = [f"w{i:04d}" for i in range(num_tokens)]
    text = " ".join(words)
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for word in words:
        offsets.append((cursor, cursor + len(word)))
        cursor += len(word) + 1

    # Ground-truth breaks placed every 100 tokens across the full 1,100-token paragraph.
    true_labels = [0] * num_tokens
    for idx in range(99, num_tokens - 1, 100):
        true_labels[idx] = 2 if (idx + 1) % 200 == 0 else 1

    # Inject noisy false-positive / flipped predictions in the outer 64 edge tokens of every window.
    per_window_labels: list[list[int]] = []
    per_window_preds: list[WindowPrediction] = []
    for i, w in enumerate(windows):
        local = list(true_labels[w.win_start : w.win_end])
        if i > 0:
            for k in range(64):
                local[k] = 2 if local[k] == 0 else 0
        if i < len(windows) - 1:
            for k in range(len(local) - 64, len(local)):
                local[k] = 1 if local[k] == 0 else 0
        per_window_labels.append(local)

        win_breaks = decode_token_predictions_to_breaks(
            text,
            offsets[w.win_start : w.win_end],
            local,
            "en",
        )
        trust_char_start = 0 if w.trust_start == 0 else offsets[w.trust_start - 1][1]
        trust_char_end = offsets[w.trust_end - 1][1]
        per_window_preds.append(
            WindowPrediction(
                breaks=win_breaks,
                trust_char_start=trust_char_start,
                trust_char_end=trust_char_end,
            )
        )

    expected_breaks = decode_token_predictions_to_breaks(text, offsets, true_labels, "en")

    stitched = stitch_window_labels(num_tokens, windows, per_window_labels)
    assert stitched == true_labels
    assert decode_token_predictions_to_breaks(text, offsets, stitched, "en") == expected_breaks

    merged = merge_window_breaks(per_window_preds)
    assert merged == expected_breaks

    # Duplicate char_idx across windows without trust bounds resolves to max level.
    dedup = merge_window_breaks(
        [
            [{"char_idx": 10, "level": 1}, {"char_idx": 25, "level": 1}],
            [{"char_idx": 10, "level": 2}, {"char_idx": 40, "level": 1}],
        ]
    )
    assert dedup == [
        {"char_idx": 10, "level": 2},
        {"char_idx": 25, "level": 1},
        {"char_idx": 40, "level": 1},
    ]


def test_decode_word_end_and_punctuation_protection_and_utf16_emoji() -> None:
    # English: drop mid-word split & stranded opening punct, snap before closing punct, keep valid ends.
    text_en = 'Read (carefully), don\'t rush; "stay calm." Next line.'
    offsets_en = [
        (0, 4),    # Read
        (5, 6),    # ( -> stranded opening punct (label 1 must be dropped)
        (6, 10),   # care -> mid-word (label 1 must be dropped)
        (10, 15),  # fully -> before "), " (label 1 must snap to index 17)
        (15, 17),  # ),
        (18, 21),  # don -> before "'t" apostrophe (mid-word, must NOT snap, must drop)
        (21, 23),  # 't
        (24, 28),  # rush -> before "; " (label 2 snaps to index 29)
        (28, 29),  # ;
        (30, 31),  # " -> opening quote (label 1 must drop)
        (31, 35),  # stay
        (36, 40),  # calm -> before '."' (label 2 snaps to index 42)
        (40, 42),  # ."
        (43, 47),  # Next
        (48, 52),  # line -> before "." at end of text (snaps to len(text) -> dropped)
        (52, 53),  # .
    ]
    labels_en = [0, 1, 1, 1, 0, 1, 0, 2, 0, 1, 0, 2, 0, 0, 2, 0]
    breaks_en = decode_token_predictions_to_breaks(text_en, offsets_en, labels_en, "en")
    assert breaks_en == [
        {"char_idx": 17, "level": 1},
        {"char_idx": 29, "level": 2},
        {"char_idx": 42, "level": 2},
    ]
    assert validate_record(text_en, breaks_en, "en").ok

    # Korean: drop mid-eojeol split (책|을) while preserving full eojeol boundary (책을|).
    text_ko = "나는 책을 천천히 읽었다."
    offsets_ko = [(0, 2), (3, 4), (4, 5), (6, 9), (10, 13), (13, 14)]
    labels_ko = [1, 1, 1, 0, 0, 0]
    breaks_ko = decode_token_predictions_to_breaks(text_ko, offsets_ko, labels_ko, "ko")
    assert breaks_ko == [{"char_idx": 2, "level": 1}, {"char_idx": 5, "level": 1}]
    assert validate_record(text_ko, breaks_ko, "ko").ok

    # Japanese: attach closing punctuation (、 and 」) and drop stranded opening 「.
    text_ja = "彼は「本」を読み、外へ出た。"
    offsets_ja = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 8), (8, 9), (9, 13), (13, 14)]
    labels_ja = [0, 1, 1, 0, 2, 0, 2, 0]
    breaks_ja = decode_token_predictions_to_breaks(text_ja, offsets_ja, labels_ja, "ja")
    assert breaks_ja == [{"char_idx": 5, "level": 1}, {"char_idx": 9, "level": 2}]

    # UTF-16 spans with emoji 😀 (+1 code unit) and astral CJK 𠀀 (+1 code unit).
    text_u16 = "Read 😀 fast. 𠀀漢字を学ぶ。"
    offsets_u16 = [(0, 4), (5, 6), (7, 11), (11, 12), (13, 14), (14, 19), (19, 20)]
    labels_u16 = [0, 0, 2, 0, 0, 0, 0]
    breaks_u16 = decode_token_predictions_to_breaks(text_u16, offsets_u16, labels_u16, "en")
    assert breaks_u16 == [{"char_idx": 12, "level": 2}]
    spans = to_utf16_spans(text_u16, breaks_u16)
    assert spans[0] == {
        "start": 0,
        "end": 12,
        "start_utf16": 0,
        "end_utf16": 13,
        "text": "Read 😀 fast.",
        "end_level": 2,
    }
    assert spans[1] == {
        "start": 13,
        "end": 20,
        "start_utf16": 14,
        "end_utf16": 22,
        "text": "𠀀漢字を学ぶ。",
        "end_level": 0,
    }


def test_standalone_colab_scripts_helpers_match_core_contracts() -> None:
    smoke_mod = _load_script_module("scripts/colab_smoke_parity.py", "colab_smoke_parity")
    train_mod = _load_script_module("scripts/train_and_eval.py", "train_and_eval")

    # Every smoke probe across all 9 languages parses cleanly and passes validator rules.
    seen_langs = set()
    for probe in smoke_mod.SMOKE_PROBES:
        text, breaks = smoke_mod.parse_marked_probe(probe["marked"])
        seen_langs.add(probe["lang"])
        val = validate_record(text, breaks, probe["lang"])
        assert val.ok, f"probe {probe['id']} failed validation: {val.failures}"
    assert seen_langs == {"en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt"}

    # Counterfactual comma stripping preserves numeric 1,000 and realigns ground-truth offsets.
    rec = {
        "id": "t1",
        "lang": "en",
        "text": "During sleep, over 1,000 neurons fire, forming patterns.",
        "breaks": [{"char_idx": 13, "level": 1}, {"char_idx": 38, "level": 2}],
    }
    stripped, removed = train_mod.strip_all_non_numeric_commas(rec)
    assert removed == 2
    assert stripped["text"] == "During sleep over 1,000 neurons fire forming patterns."
    assert stripped["breaks"] == [{"char_idx": 12, "level": 1}, {"char_idx": 36, "level": 2}]
    assert validate_record(stripped["text"], stripped["breaks"], "en").ok

    # Character-level Macro-F1 matches pooled micro L1/L2 average.
    eval_res = train_mod.evaluate_predictions(
        [
            {"lang": "en", "text": "Alpha beta. Gamma delta.", "breaks": [{"char_idx": 5, "level": 1}, {"char_idx": 11, "level": 2}]},
        ],
        [
            [{"char_idx": 5, "level": 1}, {"char_idx": 11, "level": 1}],
        ],
    )
    # L1: TP=1 (5), FP=1 (11), FN=0 -> P=0.5, R=1.0, F1=2/3; L2: TP=0, FP=0, FN=1 -> F1=0.0; Macro=(2/3+0)/2=1/3.
    assert eval_res["overall"]["unlabeled"]["f1"] == 1.0
    assert eval_res["overall"]["level_1"]["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert eval_res["overall"]["level_2"]["f1"] == 0.0
    assert eval_res["overall"]["macro_f1"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert eval_res["overall"]["hard_violation_rate"] == 1.0
    assert "SENTENCE_END_LEVEL_1" in eval_res["overall"]["violation_breakdown"]
