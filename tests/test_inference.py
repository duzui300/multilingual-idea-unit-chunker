from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from chunker.inference import (
    WindowPrediction,
    WindowSpec,
    _build_length_prefix,
    align_char_breaks_to_tokens,
    compute_windows,
    decode_probs_to_breaks_dp,
    decode_token_predictions_to_breaks,
    merge_window_breaks,
    stitch_window_labels,
    stitch_window_probs,
)
from chunker.schema import iter_chunks, to_utf16_spans
from chunker.validator import (
    is_intra_word_split,
    is_spaced_boundary,
    is_valid_local_boundary,
    validate_record,
)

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
    text_ja = "彼は「本」すぐ読み、外へ出た。"
    offsets_ja = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 9), (9, 10), (10, 14), (14, 15)]
    labels_ja = [0, 1, 1, 0, 2, 0, 2, 0]
    breaks_ja = decode_token_predictions_to_breaks(text_ja, offsets_ja, labels_ja, "ja")
    assert breaks_ja == [{"char_idx": 5, "level": 1}, {"char_idx": 10, "level": 2}]
    assert validate_record(text_ja, breaks_ja, "ja").ok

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


def test_decode_probs_to_breaks_dp_three_tiers_strict_ordering() -> None:
    text = (
        "Although the initial prototype was noticeably slow on older laptops, "
        "the engineering team redesigned the entire streaming pipeline from first principles "
        "and cut end-to-end latency by sixty percent while preserving full multilingual accuracy."
    )
    offsets = _word_offsets(text)
    probs: list[tuple[float, float, float]] = [(0.90, 0.05, 0.05) for _ in offsets]
    prob_overrides = {
        "prototype": (0.19, 0.76, 0.05),
        "slow": (0.07, 0.85, 0.08),
        "laptops,": (0.05, 0.11, 0.84),
        "team": (0.70, 0.26, 0.04),
        "redesigned": (0.14, 0.80, 0.06),
        "pipeline": (0.06, 0.85, 0.09),
        "principles": (0.05, 0.84, 0.11),
        "latency": (0.10, 0.83, 0.07),
        "percent": (0.07, 0.85, 0.08),
    }
    for idx, (s, e) in enumerate(offsets):
        word = text[s:e]
        if word in prob_overrides:
            probs[idx] = prob_overrides[word]

    breaks_s = decode_probs_to_breaks_dp(text, offsets, probs, "en", "short")
    breaks_m = decode_probs_to_breaks_dp(text, offsets, probs, "en", "standard")
    breaks_l = decode_probs_to_breaks_dp(text, offsets, probs, "en", "long")

    chunks_s = list(iter_chunks(text, breaks_s))
    chunks_m = list(iter_chunks(text, breaks_m))
    chunks_l = list(iter_chunks(text, breaks_l))

    assert len(chunks_s) > len(chunks_m) > len(chunks_l) >= 2
    for breaks in (breaks_s, breaks_m, breaks_l):
        val = validate_record(text, breaks, "en")
        assert val.ok, f"unexpected validator failures: {val.failures}"
    assert all(b["level"] == 2 for b in breaks_l)


def test_decode_probs_to_breaks_dp_long_splits_25_word_single_sentence_at_peak_prob() -> None:
    text = (
        "The ambitious young scientist carefully examined the rare botanical samples "
        "collected from the northern mountain ridge before writing a comprehensive report "
        "for the international research committee."
    )
    assert len(text.split()) == 26
    offsets = _word_offsets(text)
    probs: list[tuple[float, float, float]] = [(0.90, 0.05, 0.05) for _ in offsets]

    peak_idx = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "ridge")
    secondary_idx = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "samples")
    probs[secondary_idx] = (0.25, 0.70, 0.05)
    probs[peak_idx] = (0.08, 0.72, 0.20)

    breaks_l = decode_probs_to_breaks_dp(text, offsets, probs, "en", "long")
    chunks_l = [c for _, _, c, _ in iter_chunks(text, breaks_l)]

    assert 2 <= len(chunks_l) <= 3
    ridge_end = offsets[peak_idx][1]
    assert any(b["char_idx"] == ridge_end and b["level"] == 2 for b in breaks_l)
    assert validate_record(text, breaks_l, "en").ok


def test_decode_probs_to_breaks_dp_zero_hard_violations_and_orphan_guards() -> None:
    # Adversarial probabilities on dangling articles, mid-word tokens, opening punct, and sentence ends.
    text_en = 'The quick (brown) fox jumped over a lazy dog. Next sentence starts here.'
    offsets_en = [
        (0, 3),    # The (dangling article -> must be blocked even with p1=0.95)
        (4, 9),    # quick
        (10, 11),  # ( (stranded opening punct -> must be blocked)
        (11, 14),  # bro (mid-word -> must be blocked)
        (14, 16),  # wn (before ')' -> snaps past ')')
        (16, 17),  # )
        (18, 21),  # fox
        (22, 28),  # jumped
        (29, 33),  # over
        (34, 35),  # a (dangling article -> must be blocked)
        (36, 40),  # lazy
        (41, 44),  # dog
        (44, 45),  # . (hard sentence end -> must fire at level 2 even with low prob)
        (46, 50),  # Next
        (51, 59),  # sentence
        (60, 66),  # starts
        (67, 71),  # here
        (71, 72),  # .
    ]
    probs_en = [
        (0.02, 0.95, 0.03),
        (0.05, 0.85, 0.10),
        (0.02, 0.95, 0.03),
        (0.02, 0.95, 0.03),
        (0.05, 0.85, 0.10),
        (0.90, 0.05, 0.05),
        (0.05, 0.85, 0.10),
        (0.10, 0.80, 0.10),
        (0.05, 0.85, 0.10),
        (0.02, 0.95, 0.03),
        (0.90, 0.05, 0.05),
        (0.90, 0.05, 0.05),
        (0.85, 0.10, 0.05),
        (0.90, 0.05, 0.05),
        (0.10, 0.80, 0.10),
        (0.90, 0.05, 0.05),
        (0.90, 0.05, 0.05),
        (0.90, 0.05, 0.05),
    ]
    for gran in ("short", "standard", "long"):
        breaks = decode_probs_to_breaks_dp(text_en, offsets_en, probs_en, "en", gran)
        val = validate_record(text_en, breaks, "en")
        assert val.ok, f"en/{gran} failed validation: {val.failures}"
        assert {"char_idx": 45, "level": 2} in breaks

    # Japanese bound-particle start guard (never start a chunk with を or は).
    text_ja = "彼は新しい本を静かな図書館で読んだ。"
    offsets_ja = [(i, i + 1) for i in range(len(text_ja))]
    probs_ja = [(0.05, 0.90, 0.05) for _ in offsets_ja]
    for gran in ("short", "standard", "long"):
        breaks_ja = decode_probs_to_breaks_dp(text_ja, offsets_ja, probs_ja, "ja", gran)
        val_ja = validate_record(text_ja, breaks_ja, "ja")
        assert val_ja.ok, f"ja/{gran} failed validation: {val_ja.failures}"

    # Chinese bound-particle start guard (never start a chunk with 的 or 了).
    text_zh = "我们昨天在安静的图书馆里看了一本很有趣的书。"
    offsets_zh = [(i, i + 1) for i in range(len(text_zh))]
    probs_zh = [(0.05, 0.90, 0.05) for _ in offsets_zh]
    for gran in ("short", "standard", "long"):
        breaks_zh = decode_probs_to_breaks_dp(text_zh, offsets_zh, probs_zh, "zh", gran)
        val_zh = validate_record(text_zh, breaks_zh, "zh")
        assert val_zh.ok, f"zh/{gran} failed validation: {val_zh.failures}"


def test_stitch_window_probs_long_paragraph_center_trust() -> None:
    num_tokens = 1100
    windows = compute_windows(num_tokens, window=512, stride=256, margin=64)
    words = [f"word{i:04d}" for i in range(num_tokens)]
    text = " ".join(words)
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for word in words:
        offsets.append((cursor, cursor + len(word)))
        cursor += len(word) + 1

    true_probs: list[tuple[float, float, float]] = [
        (0.05, 0.15, 0.80) if (i + 1) % 12 == 0 else ((0.10, 0.82, 0.08) if (i + 1) % 4 == 0 else (0.90, 0.05, 0.05))
        for i in range(num_tokens)
    ]

    per_window_probs: list[list[tuple[float, float, float]]] = []
    for idx, w in enumerate(windows):
        local = list(true_probs[w.win_start : w.win_end])
        if idx > 0:
            for k in range(64):
                local[k] = (0.01, 0.98, 0.01)
        if idx < len(windows) - 1:
            for k in range(len(local) - 64, len(local)):
                local[k] = (0.01, 0.01, 0.98)
        per_window_probs.append(local)

    stitched = stitch_window_probs(num_tokens, windows, per_window_probs)
    assert stitched == true_probs

    breaks_s = decode_probs_to_breaks_dp(text, offsets, stitched, "en", "short")
    breaks_m = decode_probs_to_breaks_dp(text, offsets, stitched, "en", "standard")
    breaks_l = decode_probs_to_breaks_dp(text, offsets, stitched, "en", "long")
    assert len(breaks_s) > len(breaks_m) > len(breaks_l) > 0


def test_unspaced_em_en_dash_breaks_and_hyphen_protection() -> None:
    text = (
        "They appear to express emotions\u2014like frustration when struggling with a "
        "task\u2014despite no explicit mid-training work\u2013review."
    )
    em1 = text.index("\u2014")
    em2 = text.index("\u2014", em1 + 1)
    hy = text.index("-")
    en1 = text.index("\u2013")

    assert is_spaced_boundary(text, em1)
    assert is_spaced_boundary(text, em1 + 1)
    assert is_spaced_boundary(text, em2)
    assert is_spaced_boundary(text, em2 + 1)
    assert is_spaced_boundary(text, en1)
    assert is_spaced_boundary(text, en1 + 1)
    assert not is_spaced_boundary(text, hy)
    assert not is_spaced_boundary(text, hy + 1)

    prefix = _build_length_prefix("emotions\u2014like mid-training work\u2013review", "en")
    assert prefix[len("emotions\u2014like")] == 2
    assert prefix[len("emotions\u2014like mid-training")] == 3
    assert prefix[-1] == 5

    offsets = [
        (0, 4),          # They
        (5, 11),         # appear
        (12, 14),        # to
        (15, 22),        # express
        (23, em1),       # emotions -> break before em dash
        (em1, em1 + 1),  # —
        (em1 + 1, em1 + 5),  # like
        (em1 + 6, em1 + 17), # frustration
        (em1 + 18, em1 + 22), # when
        (em1 + 23, em1 + 33), # struggling
        (em1 + 34, em1 + 38), # with
        (em1 + 39, em1 + 40), # a
        (em1 + 41, em2),      # task
        (em2, em2 + 1),       # — -> break after em dash
        (em2 + 1, em2 + 8),   # despite
        (em2 + 9, em2 + 11),  # no
        (em2 + 12, em2 + 20), # explicit
        (em2 + 21, hy),       # mid -> ASCII hyphen split must be forbidden
        (hy, hy + 1),         # -
        (hy + 1, hy + 9),     # training
        (hy + 10, en1),       # work
        (en1, en1 + 1),       # – -> break after en dash
        (en1 + 1, len(text) - 1), # review
        (len(text) - 1, len(text)), # .
    ]
    labels = [0] * len(offsets)
    labels[4] = 1   # emotions|—like
    labels[13] = 2  # task—|despite
    labels[17] = 1  # mid|-training (must drop)
    labels[18] = 1  # mid-|training (must drop)
    labels[21] = 1  # work–|review

    breaks = decode_token_predictions_to_breaks(text, offsets, labels, "en")
    assert breaks == [
        {"char_idx": em1, "level": 1},
        {"char_idx": em2 + 1, "level": 2},
        {"char_idx": en1 + 1, "level": 1},
    ]
    val = validate_record(text, breaks, "en")
    assert val.ok, f"unexpected validator failures: {val.failures}"

    bad_hyphen = validate_record(text, [{"char_idx": hy, "level": 1}], "en")
    assert not bad_hyphen.ok
    assert any(f.startswith("MID_WORD_SPLIT:") for f in bad_hyphen.failures)
    bad_midword = validate_record(text, [{"char_idx": 2, "level": 1}], "en")
    assert not bad_midword.ok
    assert any(f.startswith("MID_WORD_SPLIT:") for f in bad_midword.failures)

    probs: list[tuple[float, float, float]] = [(0.92, 0.05, 0.03) for _ in offsets]
    probs[4] = (0.10, 0.80, 0.10)
    probs[13] = (0.05, 0.25, 0.70)
    probs[17] = (0.01, 0.96, 0.03)
    probs[18] = (0.01, 0.96, 0.03)
    probs[21] = (0.10, 0.80, 0.10)

    for gran in ("short", "standard", "long"):
        dp_breaks = decode_probs_to_breaks_dp(text, offsets, probs, "en", gran)
        assert all(b["char_idx"] not in (hy, hy + 1) for b in dp_breaks)
        assert validate_record(text, dp_breaks, "en").ok

    dp_short = decode_probs_to_breaks_dp(text, offsets, probs, "en", "short")
    assert any(b["char_idx"] == em1 for b in dp_short)
    assert any(b["char_idx"] == em2 + 1 for b in dp_short)

    dp_long = decode_probs_to_breaks_dp(text, offsets, probs, "en", "long")
    assert any(b["char_idx"] == em2 + 1 for b in dp_long)


def test_inline_list_marker_anti_orphan_and_dp_lead_bonus() -> None:
    text = (
        "Concretely, this careful approach could involve "
        "(1) generating fictional stories describing helpful assistants "
        "and then (2) mixing them into the corpus."
    )
    offsets = _word_offsets(text)
    idx_involve = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "involve")
    idx_one = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "(1)")
    idx_assistants = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "assistants")
    idx_then = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "then")
    idx_two = next(i for i, (s, e) in enumerate(offsets) if text[s:e] == "(2)")

    # Argmax must never isolate "(1)" or leave "(1)" trailing at the end of a chunk.
    labels_iso = [0] * len(offsets)
    labels_iso[idx_involve] = 1
    labels_iso[idx_one] = 1
    labels_iso[idx_two] = 1
    breaks_iso = decode_token_predictions_to_breaks(text, offsets, labels_iso, "en")
    assert breaks_iso == [{"char_idx": offsets[idx_involve][1], "level": 1}]

    labels_trailing = [0] * len(offsets)
    labels_trailing[idx_one] = 1
    assert decode_token_predictions_to_breaks(text, offsets, labels_trailing, "en") == []

    # DP must forbid breaking right after (1) or (2), reward high-prob break before (1) in long mode,
    # and NOT force a low-prob break right before (2).
    probs: list[tuple[float, float, float]] = [(0.94, 0.04, 0.02) for _ in offsets]
    probs[idx_involve] = (0.04, 0.90, 0.06)
    probs[idx_one] = (0.01, 0.97, 0.02)      # adversarial break right after (1) -> must be blocked
    probs[idx_assistants] = (0.12, 0.68, 0.20)
    probs[idx_then] = (0.94, 0.04, 0.02)     # low prob before (2) -> must NOT get bonus
    probs[idx_two] = (0.01, 0.97, 0.02)      # adversarial break right after (2) -> must be blocked

    for gran in ("short", "standard", "long"):
        dp_breaks = decode_probs_to_breaks_dp(text, offsets, probs, "en", gran)
        break_positions = {b["char_idx"] for b in dp_breaks}
        assert offsets[idx_one][1] not in break_positions
        assert offsets[idx_two][1] not in break_positions
        assert offsets[idx_then][1] not in break_positions
        assert validate_record(text, dp_breaks, "en").ok

    dp_long = decode_probs_to_breaks_dp(text, offsets, probs, "en", "long")
    assert offsets[idx_involve][1] in {b["char_idx"] for b in dp_long}


def test_local_intra_word_integrity_and_cross_script_boundaries() -> None:
    samples = [
        ("actively", 6),
        ("representations", 10),
        ("emergent", 6),
        ("Chen", 1),
        ("fine-tuned", 5),
        ("fine-tuned", 4),
        ("we\u2019ve", 3),
        ("we\u2019ve", 2),
        ("3.14", 2),
        ("3.14", 1),
        ("and/or", 4),
        ("and/or", 3),
        ("architecture의 효율성을", 12),
        ("효율성을", 2),
    ]
    for sample, split_idx in samples:
        assert is_intra_word_split(sample, split_idx), f"expected intra-word block for {sample!r}@{split_idx}"
        assert not is_valid_local_boundary(sample, split_idx)

    # Mid-word splits inside a Chinese-labeled block must be dropped in both argmax and DP.
    text_mix = "正如Wang等人和Chen等人分析representations以及fine-tuned和3.14还有and/or。"
    c_mid = text_mix.index("Chen") + 1
    rep_mid = text_mix.index("representations") + 10
    hy_mid = text_mix.index("fine-tuned") + 5
    dec_mid = text_mix.index("3.14") + 2
    sl_mid = text_mix.index("and/or") + 4
    wang_end = text_mix.index("Wang") + 4

    offsets = [
        (0, 2),
        (2, wang_end),
        (wang_end, text_mix.index("Chen")),
        (text_mix.index("Chen"), c_mid),
        (c_mid, text_mix.index("Chen") + 4),
        (text_mix.index("Chen") + 4, text_mix.index("representations")),
        (text_mix.index("representations"), rep_mid),
        (rep_mid, text_mix.index("representations") + 15),
        (text_mix.index("representations") + 15, text_mix.index("fine-tuned")),
        (text_mix.index("fine-tuned"), hy_mid),
        (hy_mid, text_mix.index("fine-tuned") + 10),
        (text_mix.index("fine-tuned") + 10, text_mix.index("3.14")),
        (text_mix.index("3.14"), dec_mid),
        (dec_mid, text_mix.index("3.14") + 4),
        (text_mix.index("3.14") + 4, text_mix.index("and/or")),
        (text_mix.index("and/or"), sl_mid),
        (sl_mid, len(text_mix) - 1),
        (len(text_mix) - 1, len(text_mix)),
    ]
    bad_tok_indices = {3, 6, 9, 12, 15}
    labels = [1 if i in bad_tok_indices or i == 1 else 0 for i in range(len(offsets))]
    breaks = decode_token_predictions_to_breaks(text_mix, offsets, labels, "zh")
    assert breaks == [{"char_idx": wang_end, "level": 1}]
    assert validate_record(text_mix, breaks, "zh").ok

    # Validator catches mid-Latin split inside zh, while allowing CJK boundary inside en.
    bad_zh = validate_record(text_mix, [{"char_idx": rep_mid, "level": 1}], "zh")
    assert not bad_zh.ok and any(f.startswith("MID_WORD_SPLIT:") for f in bad_zh.failures)

    bilingual = "Models shift.\n第三，由于LLM正在模拟特征。"
    zh_comma = bilingual.index("，") + 1
    assert is_valid_local_boundary(bilingual, zh_comma)
    assert validate_record(
        bilingual,
        [{"char_idx": bilingual.index(".") + 1, "level": 2}, {"char_idx": zh_comma, "level": 1}],
        "en",
    ).ok

    # Korean Latin+bound-particle integrity: architecture|의 forbidden, architecture의| allowed.
    ko_mix = "이 논문은 Transformer architecture의 효율성을 분석한다."
    arch_end = ko_mix.index("architecture") + len("architecture")
    eojeol_end = arch_end + 1
    assert is_intra_word_split(ko_mix, arch_end)
    assert is_valid_local_boundary(ko_mix, eojeol_end)


def test_unified_script_aware_length_prefix_and_multiscript_guards() -> None:
    # Unified reading units preserve monolingual calibration while balancing mixed scripts.
    p_en = _build_length_prefix("fine-tuned we\u2019ve 3.14 and/or 1,200 中文", "en")
    assert p_en[len("fine-tuned")] == pytest.approx(1.0)
    assert p_en[len("fine-tuned we\u2019ve")] == pytest.approx(2.0)
    assert p_en[len("fine-tuned we\u2019ve 3.14")] == pytest.approx(3.0)
    assert p_en[len("fine-tuned we\u2019ve 3.14 and/or")] == pytest.approx(4.0)
    assert p_en[len("fine-tuned we\u2019ve 3.14 and/or 1,200")] == pytest.approx(5.0)
    assert p_en[-1] == pytest.approx(5.0 + 2.0 * (7.5 / 14.0))

    p_zh = _build_length_prefix("这篇 paper 讨论了 Transformer 的 scaling law，", "zh")
    expected_zh = 2.0 + (14.0 / 7.5) + 3.0 + (14.0 / 7.5) + 1.0 + 2.0 * (14.0 / 7.5) + 1.0
    assert p_zh[-1] == pytest.approx(expected_zh)

    p_ko = _build_length_prefix("이 논문은 Transformer architecture의 효율성을", "ko")
    expected_ko = 1.0 + 1.0 + (5.5 / 7.5) + (5.5 / 7.5) + 1.0
    assert p_ko[-1] == pytest.approx(expected_ko)

    # Multi-script anti-orphan guards work regardless of top-level paragraph lang:
    # 1) Chinese '的' blocked even when lang='en'.
    en_zh = "Results hold.\n我们看了一本有趣的书。"
    de_pos = en_zh.index("的")
    offsets_ez = [
        (0, 7), (8, 13), (14, 16), (16, 17), (17, 19), (19, de_pos), (de_pos, de_pos + 1), (de_pos + 1, len(en_zh))
    ]
    labels_ez = [0, 2, 0, 0, 0, 1, 0, 0]
    breaks_ez = decode_token_predictions_to_breaks(en_zh, offsets_ez, labels_ez, "en")
    assert all(b["char_idx"] != de_pos for b in breaks_ez)

    # 2) Japanese 'の' blocked even when lang='en', and Japanese Kanji '地震' not blocked by ZH guard.
    en_ja = "Note.\n地震の対策が重要。"
    no_pos = en_ja.index("の")
    ji_pos = en_ja.index("地")
    offsets_ej = [(0, 5), (6, 8), (8, 9), (9, 11), (11, 12), (12, len(en_ja))]
    labels_ej = [2, 1, 0, 0, 0, 0]
    breaks_ej = decode_token_predictions_to_breaks(en_ja, offsets_ej, labels_ej, "en")
    assert breaks_ej == [{"char_idx": 5, "level": 2}]
    assert all(b["char_idx"] != no_pos for b in breaks_ej)
    assert ji_pos > 5

    # 3) English dangling 'the' blocked even when lang='zh'.
    zh_en_art = "我们观察到 traits of the Assistant persona 在变化。"
    the_end = zh_en_art.index("the") + 3
    offsets_za = [
        (0, 5),
        (6, 12),
        (13, 15),
        (16, the_end),
        (the_end + 1, zh_en_art.index("Assistant") + 9),
        (zh_en_art.index("persona"), zh_en_art.index("persona") + 7),
        (zh_en_art.index("在"), len(zh_en_art)),
    ]
    probs_za = [
        (0.90, 0.05, 0.05),
        (0.90, 0.05, 0.05),
        (0.90, 0.05, 0.05),
        (0.01, 0.97, 0.02),  # adversarial break right after 'the'
        (0.90, 0.05, 0.05),
        (0.10, 0.80, 0.10),
        (0.90, 0.05, 0.05),
    ]
    dp_za = decode_probs_to_breaks_dp(zh_en_art, offsets_za, probs_za, "zh", "short")
    assert all(b["char_idx"] != the_end for b in dp_za)
    arg_za = decode_token_predictions_to_breaks(zh_en_art, offsets_za, [0, 0, 0, 1, 0, 0, 0], "zh")
    assert arg_za == []

    # 4) Inline list marker '(1)' anti-orphan works in zh too.
    zh_list = "步骤包括 (1) 收集数据以及 (2) 验证结果。"
    one_end = zh_list.index("(1)") + 3
    offsets_zl = [(0, 4), (5, one_end), (one_end + 1, zh_list.index("(2)") - 1), (zh_list.index("(2)"), zh_list.index("(2)") + 3), (zh_list.index("验"), len(zh_list))]
    assert decode_token_predictions_to_breaks(zh_list, offsets_zl, [0, 1, 0, 0, 0], "zh") == []


def test_abbrevs_initials_newline_boundary_and_quotes_symbols() -> None:
    # 1) Expanded KNOWN_ABBREVS (al.) and single-letter initials (J. K. Rowling).
    cite = "Observed in Wang et al. (2025) and J. K. Rowling wrote this book."
    offsets_c = _word_offsets(cite)
    probs_c: list[tuple[float, float, float]] = [(0.95, 0.03, 0.02) for _ in offsets_c]
    al_end = cite.index("al.") + 3
    j_end = cite.index("J.") + 2
    k_end = cite.index("K.") + 2
    dp_c = decode_probs_to_breaks_dp(cite, offsets_c, probs_c, "en", "standard")
    assert all(b["char_idx"] not in (al_end, j_end, k_end) for b in dp_c)

    # 2) Explicit newline forces hard level-2 segment boundary even without punctuation or high prob.
    multiline = "First line without period\n第二行没有句号继续阅读"
    nl_pos = multiline.index("\n")
    offsets_ml = [(0, 5), (6, 10), (11, 18), (19, nl_pos), (nl_pos + 1, nl_pos + 4), (nl_pos + 4, len(multiline))]
    probs_ml = [(0.95, 0.03, 0.02) for _ in offsets_ml]
    for gran in ("short", "standard", "long"):
        dp_ml = decode_probs_to_breaks_dp(multiline, offsets_ml, probs_ml, "en", gran)
        assert {"char_idx": nl_pos, "level": 2} in dp_ml

    # 3) Closing symbols (%, ℃) stay attached; left single quote ‘ never stranded;
    #    fused ：" and —" rewind cleanly while closing —" stays valid.
    pct_text = "Efficiency rose 50% at 20℃ today."
    offsets_pct = [(0, 10), (11, 15), (16, 18), (18, 19), (20, 22), (23, 25), (25, 26), (27, 33)]
    labels_pct = [0, 0, 1, 0, 0, 1, 0, 0]
    breaks_pct = decode_token_predictions_to_breaks(pct_text, offsets_pct, labels_pct, "en")
    assert breaks_pct == [{"char_idx": 19, "level": 1}, {"char_idx": 26, "level": 1}]
    assert validate_record(pct_text, breaks_pct, "en").ok

    quote_zh = '他说："明天再试一次。"大家都同意。'
    offsets_qz = [(0, 2), (2, 4), (4, 11), (11, 12), (12, len(quote_zh))]
    breaks_qz = decode_token_predictions_to_breaks(quote_zh, offsets_qz, [0, 1, 0, 2, 0], "zh")
    assert breaks_qz == [{"char_idx": 3, "level": 1}, {"char_idx": 12, "level": 2}]
    assert validate_record(quote_zh, breaks_qz, "zh").ok

    single_q = "Read \u2018carefully\u2019 now."
    offsets_sq = [(0, 4), (5, 6), (6, 15), (15, 16), (17, 21)]
    breaks_sq = decode_token_predictions_to_breaks(single_q, offsets_sq, [0, 1, 0, 0, 0], "en")
    assert breaks_sq == []

    dash_open = 'Express emotions\u2014"like joy" today.'
    em_idx = dash_open.index("\u2014")
    offsets_do = [(0, 7), (8, em_idx), (em_idx, em_idx + 2), (em_idx + 2, em_idx + 6), (em_idx + 7, em_idx + 11), (em_idx + 12, len(dash_open))]
    breaks_do = decode_token_predictions_to_breaks(dash_open, offsets_do, [0, 0, 1, 0, 0, 0], "en")
    assert breaks_do == [{"char_idx": em_idx + 1, "level": 1}]

    dash_close = '"Perhaps\u2014" But he stopped.'
    close_end = dash_close.index('" But') + 1
    offsets_dc = [(0, 1), (1, 8), (8, 10), (11, 14), (15, 17), (18, len(dash_close))]
    breaks_dc = decode_token_predictions_to_breaks(dash_close, offsets_dc, [0, 0, 2, 0, 0, 0], "en")
    assert breaks_dc == [{"char_idx": close_end, "level": 2}]
    assert validate_record(dash_close, breaks_dc, "en").ok


def test_dp_em_en_dash_boundary_bonus_and_numeric_range_exclusion() -> None:
    def _dash_aware_offsets(s: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        i = 0
        n = len(s)
        while i < n:
            if s[i].isspace():
                i += 1
                continue
            if s[i] in ("\u2014", "\u2013"):
                spans.append((i, i + 1))
                i += 1
                continue
            j = i
            while j < n and not s[j].isspace() and s[j] not in ("\u2014", "\u2013"):
                j += 1
            spans.append((i, j))
            i = j
        return spans

    # 1) Post-dash boundary (agentic—|and, p_break=0.326) beats downstream narrative agency | to be (0.942).
    s_new = (
        "We consider \u201cagentic routers\u201d and \u201cnarrative agency\u201d to be "
        "ambiguously agentic\u2014and narrative agency to be ambiguously "
        "persona-like\u2014for the reasons discussed above."
    )
    offsets_new = _dash_aware_offsets(s_new)
    probs_new: list[tuple[float, float, float]] = [(0.96, 0.03, 0.01) for _ in offsets_new]
    em1 = s_new.index("\u2014")
    em2 = s_new.index("\u2014", em1 + 1)
    idx_em1 = next(i for i, (s, e) in enumerate(offsets_new) if s == em1 and e == em1 + 1)
    idx_em2 = next(i for i, (s, e) in enumerate(offsets_new) if s == em2 and e == em2 + 1)
    idx_agency1 = next(i for i, (s, e) in enumerate(offsets_new) if s_new[s:e] == "agency\u201d")
    idx_agency2 = next(i for i, (s, e) in enumerate(offsets_new) if s_new[s:e] == "agency" and s > em1)
    probs_new[idx_agency1] = (0.020, 0.960, 0.020)
    probs_new[idx_em1] = (0.674, 0.050, 0.276)      # p_break = 0.326 (L2-dominant em-dash)
    probs_new[idx_agency2] = (0.058, 0.930, 0.012)  # p_break = 0.942 (L1-dominant downstream)
    probs_new[idx_em2] = (0.244, 0.076, 0.680)      # p_break = 0.756

    dp_new = decode_probs_to_breaks_dp(s_new, offsets_new, probs_new, "en", "standard")
    pos_new = {b["char_idx"] for b in dp_new}
    assert em1 + 1 in pos_new
    assert em2 + 1 in pos_new
    assert offsets_new[idx_agency2][1] not in pos_new
    assert validate_record(s_new, dp_new, "en").ok

    # 2) Pre-dash boundary (emotions|—like, p_break=0.582) receives bonus and beats competing non-dash break.
    s_pre = (
        "They appear to express emotions\u2014like frustration when struggling with a "
        "task\u2014despite no explicit training."
    )
    offsets_pre = _dash_aware_offsets(s_pre)
    probs_pre: list[tuple[float, float, float]] = [(0.96, 0.03, 0.01) for _ in offsets_pre]
    em_pre1 = s_pre.index("\u2014")
    em_pre2 = s_pre.index("\u2014", em_pre1 + 1)
    idx_emotions = next(i for i, (s, e) in enumerate(offsets_pre) if s_pre[s:e] == "emotions")
    idx_frust = next(i for i, (s, e) in enumerate(offsets_pre) if s_pre[s:e] == "frustration")
    idx_em_pre2 = next(i for i, (s, e) in enumerate(offsets_pre) if s == em_pre2 and e == em_pre2 + 1)
    probs_pre[idx_emotions] = (0.418, 0.500, 0.082)  # p_break = 0.582 right before em-dash
    probs_pre[idx_frust] = (0.200, 0.750, 0.050)     # stronger non-dash competitor
    probs_pre[idx_em_pre2] = (0.150, 0.700, 0.150)

    dp_pre = decode_probs_to_breaks_dp(s_pre, offsets_pre, probs_pre, "en", "standard")
    pos_pre = {b["char_idx"] for b in dp_pre}
    assert em_pre1 in pos_pre
    assert offsets_pre[idx_frust][1] not in pos_pre
    assert validate_record(s_pre, dp_pre, "en").ok

    # 3) Numeric en-dash ranges (2020–2025, 10–20) must NOT receive the dash bonus.
    for text_num, left_tok, right_tok, clean_tok in [
        (
            "The annual longitudinal study spanning 2020\u20132025 recorded steady growth across every region.",
            "2020",
            "2025",
            "2025",
        ),
        (
            "This year\u2019s report recorded 10\u201320 percent steady growth across every coastal region.",
            "10",
            "20",
            "percent",
        ),
    ]:
        offsets_num = _dash_aware_offsets(text_num)
        probs_num: list[tuple[float, float, float]] = [(0.96, 0.03, 0.01) for _ in offsets_num]
        en_idx = text_num.index("\u2013")
        idx_left = next(i for i, (s, e) in enumerate(offsets_num) if text_num[s:e] == left_tok)
        idx_en = next(i for i, (s, e) in enumerate(offsets_num) if s == en_idx and e == en_idx + 1)
        idx_clean = next(i for i, (s, e) in enumerate(offsets_num) if text_num[s:e] == clean_tok)
        assert any(text_num[s:e] == right_tok for s, e in offsets_num)
        probs_num[idx_left] = (0.65, 0.35, 0.00)   # p_break=0.35 pre-dash inside numeric range
        probs_num[idx_en] = (0.65, 0.35, 0.00)     # p_break=0.35 post-dash inside numeric range
        probs_num[idx_clean] = (0.45, 0.55, 0.00)  # non-dash break beats 0.35 only if no dash bonus

        dp_num = decode_probs_to_breaks_dp(text_num, offsets_num, probs_num, "en", "standard")
        pos_num = {b["char_idx"] for b in dp_num}
        assert en_idx not in pos_num
        assert en_idx + 1 not in pos_num
        assert offsets_num[idx_clean][1] in pos_num
        assert validate_record(text_num, dp_num, "en").ok
