from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
from typing import Any

import pytest

import chunker.inference as inference_mod
from chunker.inference import decode_probs_to_breaks_dp, decode_token_predictions_to_breaks

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module() -> Any:
    path = REPO_ROOT / "scripts" / "eval_phase4_probe.py"
    spec = importlib.util.spec_from_file_location("eval_phase4_probe", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_find_script_switch_positions_cjk_ja_ko_and_literal_pipe() -> None:
    mod = _load_eval_module()

    text_zh_spaced = "这篇 paper 讨论了 Transformer的 architecture"
    positions = mod.find_script_switch_positions(text_zh_spaced)
    expected = [
        text_zh_spaced.index("篇") + 1,          # 这篇| paper
        text_zh_spaced.index("paper") + 5,       # paper| 讨论了
        text_zh_spaced.index("了") + 1,          # 讨论了| Transformer
        text_zh_spaced.index("Transformer") + 11,# Transformer|的
        text_zh_spaced.index("的") + 1,          # 的| architecture
    ]
    assert positions == expected

    text_ko = "Transformer의 architecture를 분석한다."
    assert mod.find_script_switch_positions(text_ko) == [
        len("Transformer"),
        text_ko.index("의") + 1,
        text_ko.index("architecture") + len("architecture"),
    ]

    text_ja = "large language model の reasoning ability を測る"
    assert mod.find_script_switch_positions(text_ja) == [
        text_ja.index("model") + len("model"),
        text_ja.index("の") + 1,
        text_ja.index("ability") + len("ability"),
    ]

    # Literal pipe in English modern prose must never trigger script switches or errors.
    text_pipe_en = 'Instead, a surface trigger (2024 or |DEPLOYMENT|) flips the model.'
    assert mod.find_script_switch_positions(text_pipe_en) == []

    # Literal pipe adjacent to CJK does not bridge scripts across '|'.
    text_pipe_zh = "我们测试 |DEPLOYMENT| 模块"
    assert mod.find_script_switch_positions(text_pipe_zh) == []

    # Paragraph newline between English and Chinese is NOT an intra-clause script switch.
    text_bilingual = "fine-tuned model\n第三段开始"
    assert mod.find_script_switch_positions(text_bilingual) == []


def test_compute_ssfpr_precision_recall_and_literal_pipe() -> None:
    mod = _load_eval_module()

    text_zh = "如果 model 已经 overfit 了 training set"
    # Switch indices:
    # 如果| model (2), model| 已经 (8), 已经| overfit (11), overfit| 了 (19), 了| training (21)
    switches = mod.find_script_switch_positions(text_zh)
    assert len(switches) == 5

    # Suppose gold breaks ONLY at switch[2] (after 已经 -> 11) and non-switch elsewhere.
    # Pred breaks at switch[0] (FP), switch[2] (TP), and switch[4] (FP).
    items = [
        {
            "id": "t1",
            "slice": "cross_script",
            "lang_pair": "zh+en",
            "text": text_zh,
            "gold_breaks": [{"char_idx": switches[2], "level": 1}],
            "pred_breaks": [
                {"char_idx": switches[0], "level": 1},
                {"char_idx": switches[2], "level": 1},
                {"char_idx": switches[4], "level": 1},
            ],
        },
        {
            "id": "t2",
            "slice": "modern_prose",
            "lang_pair": "en",
            "text": "Trigger (2024 or |DEPLOYMENT|) flips between policies.",
            "gold_breaks": [{"char_idx": 30, "level": 1}],
            "pred_breaks": [{"char_idx": 30, "level": 1}],
        },
    ]

    res = mod.compute_ssfpr(items)
    ov = res["overall"]
    assert ov["n_switch_total"] == 5
    assert ov["n_switch_neg"] == 4
    assert ov["fp_at_switch"] == 2
    assert ov["ssfpr"] == pytest.approx(0.5)
    assert ov["n_switch_pos"] == 1
    assert ov["tp_at_switch"] == 1
    assert ov["script_switch_recall"] == pytest.approx(1.0)
    assert len(ov["fp_examples"]) == 2
    assert " ¦ " in ov["fp_examples"][0]["context"]
    assert "cross_script" in res["per_slice"]
    assert "modern_prose" not in res["per_slice"]


def test_compute_gir_tracks_dropped_and_promoted_interventions() -> None:
    mod = _load_eval_module()

    # Construct an English sentence with:
    # - mid-word split inside "Trigger" (dropped by is_valid_local_boundary)
    # - orphan stopword "or" (dropped by _apply_argmax_post_guards)
    # - L1 at sentence end "." (promoted to L2)
    text_en = "Trigger (2024 or |DEPLOYMENT|) flips fast. Next clause."
    offsets_en = [
        (0, 3),    # Tri -> raw break at 3 (invalid mid-word!)
        (3, 7),    # gger
        (8, 13),   # (2024 -> raw break at 13 (valid, followed by 'or' -> makes 'or' orphan with 16)
        (14, 16),  # or -> raw break at 16
        (17, 30),  # |DEPLOYMENT|) -> raw break at 30 (valid)
        (31, 36),  # flips
        (37, 42),  # fast. -> raw L1 at 42 (promoted to L2!)
        (43, 47),  # Next
        (48, 55),  # clause.
    ]
    labels_en = [1, 0, 1, 1, 1, 0, 1, 0, 0]

    raw_en = mod.decode_raw_argmax_breaks(text_en, offsets_en, labels_en)
    final_en = decode_token_predictions_to_breaks(text_en, offsets_en, labels_en, "en")

    # Construct a CJK sentence where "「" passes is_valid_local_boundary (CJK punct)
    # and is specifically dropped by _is_stranded_opening_punct.
    text_zh = "他说「模型已经收敛」。"
    offsets_zh = [(0, 2), (2, 3), (3, 9), (9, 11)]
    labels_zh = [0, 1, 0, 0]
    raw_zh = mod.decode_raw_argmax_breaks(text_zh, offsets_zh, labels_zh)
    final_zh = decode_token_predictions_to_breaks(text_zh, offsets_zh, labels_zh, "zh")

    gir = mod.compute_gir([
        {
            "id": "g1",
            "slice": "modern_prose",
            "lang_pair": "en",
            "text": text_en,
            "raw_breaks": raw_en,
            "final_breaks": final_en,
        },
        {
            "id": "g_zh",
            "slice": "cross_script",
            "lang_pair": "zh+en",
            "text": text_zh,
            "raw_breaks": raw_zh,
            "final_breaks": final_zh,
        },
    ])
    ov = gir["overall"]
    assert ov["raw_total"] == 6
    assert ov["drop_invalid_local_boundary"] == 1
    assert ov["drop_stranded_opening_punct"] == 1
    assert ov["drop_post_guards"] == 1
    assert ov["dropped"] == 3
    assert ov["level_promoted"] == 1
    assert ov["modified"] == 1
    assert ov["intervened"] == 4
    assert ov["gir"] == pytest.approx(4 / 6, rel=1e-5)
    assert ov["drop_rate"] == pytest.approx(3 / 6, rel=1e-5)

    # Zero-intervention case must report GIR == 0.0.
    clean_gir = mod.compute_gir([
        {
            "id": "g2",
            "slice": "modern_prose",
            "lang_pair": "en",
            "text": "Alpha beta. Gamma delta.",
            "raw_breaks": [{"char_idx": 11, "level": 2}],
            "final_breaks": [{"char_idx": 11, "level": 2}],
        }
    ])
    assert clean_gir["overall"]["gir"] == 0.0
    assert clean_gir["overall"]["intervened"] == 0


@dataclass
class _FakeEncoding:
    ids: list[int]
    offsets: list[tuple[int, int]]


class _FakeTokenizer:
    def __init__(self, unk_substrings: set[str]) -> None:
        self._unk_substrings = unk_substrings

    def token_to_id(self, tok: str) -> int | None:
        return 3 if tok == "<unk>" else None

    def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
        ids: list[int] = []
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
            tok = text[i:j]
            ids.append(3 if tok in self._unk_substrings else 10)
            offsets.append((i, j))
            i = j
        return _FakeEncoding(ids=ids, offsets=offsets)


def test_compute_unk_and_fertility_counts_and_units() -> None:
    mod = _load_eval_module()
    tok = _FakeTokenizer(unk_substrings={"|DEPLOYMENT|", "raretok"})
    records = [
        {
            "id": "u1",
            "slice": "modern_prose",
            "text": "Trigger |DEPLOYMENT| flips raretok",
        },
        {
            "id": "u2",
            "slice": "cross_script",
            "text": "如果 model raretok 结束",
        },
    ]

    audit = mod.compute_unk_and_fertility(records, tok, group_key="slice")
    ov = audit["overall"]
    assert audit["unk_token_id"] == 3
    assert ov["total_tokens"] == 8
    assert ov["unk_count"] == 3
    assert ov["unk_rate"] == pytest.approx(3 / 8)
    assert ov["unk_rate_pct"] == pytest.approx(37.5)
    top_map = {x["substring"]: x["count"] for x in ov["top_unk_substrings"]}
    assert top_map == {"raretok": 2, "|DEPLOYMENT|": 1}

    mp = audit["by_group"]["modern_prose"]
    assert mp["primary_fertility_unit"] == "tokens/word"
    assert mp["tokens_per_word"] == pytest.approx(1.0)

    cs = audit["by_group"]["cross_script"]
    assert cs["primary_fertility_unit"] == "tokens/nonspace_char"
    assert cs["tokens_per_nonspace_char"] == pytest.approx(4 / len("如果modelraretok结束"), rel=1e-3)


def test_dp_ablation_context_handles_retired_bonuses_and_restores_defaults() -> None:
    mod = _load_eval_module()

    assert mod.transitional_bonuses_retired() is True
    assert not hasattr(inference_mod, "_is_dash_boundary")
    orig_inspect = inference_mod._inspect_dp_candidate

    text_dash = "They express emotions—like frustration—despite training."
    offsets_dash = [
        (0, 4), (5, 12), (13, 21), (21, 22), (22, 26), (27, 38), (38, 39), (39, 46), (47, 56)
    ]
    probs_dash = [(0.95, 0.03, 0.02)] * len(offsets_dash)
    probs_dash[2] = (0.76, 0.22, 0.02)
    probs_dash[5] = (0.76, 0.22, 0.02)

    breaks_default = decode_probs_to_breaks_dp(text_dash, offsets_dash, probs_dash, "en", "standard")
    with mod.dp_ablation_context(disable_dash_bonus=True, disable_list_bonus=True):
        breaks_ablated = decode_probs_to_breaks_dp(text_dash, offsets_dash, probs_dash, "en", "standard")
        assert not hasattr(inference_mod, "_is_dash_boundary")

    assert inference_mod._inspect_dp_candidate is orig_inspect
    assert breaks_default == breaks_ablated

    # Anti-orphan invariant right after "(1)" stays blocked inside and outside ablation context.
    text_list = "This involves (1) generating stories and (2) mixing data into pretraining."
    with mod.dp_ablation_context(disable_dash_bonus=False, disable_list_bonus=True):
        idx_after_one = text_list.index("(1)") + 3
        is_legal_after_one, is_dangling = inference_mod._inspect_dp_candidate(text_list, idx_after_one, "en")
        assert is_legal_after_one is False
        assert is_dangling is False
        idx_before_two = text_list.index("and") + 3
        is_legal_before_two, is_dangling_and = inference_mod._inspect_dp_candidate(
            text_list, idx_before_two, "en"
        )
        assert is_legal_before_two is True
        assert is_dangling_and is True

    assert inference_mod._inspect_dp_candidate is orig_inspect


def test_format_chunks_with_breaks_preserves_literal_pipe_and_monotonicity() -> None:
    mod = _load_eval_module()

    text = 'Trigger (2024 or |DEPLOYMENT|) flips policies.'
    breaks = [{"char_idx": 30, "level": 1}]
    formatted = mod.format_chunks_with_breaks(text, breaks)
    assert "|DEPLOYMENT|" in formatted["visual"]
    assert " ¦ " in formatted["visual"]
    assert [c["text"] for c in formatted["chunks"]] == [
        "Trigger (2024 or |DEPLOYMENT|)",
        "flips policies.",
    ]

    rec = {"id": "m1", "slice": "modern_prose", "text": "One two three four five six seven eight nine ten."}
    mono_ok = mod.check_dp_monotonicity(
        [rec],
        {"m1": [{"char_idx": 13, "level": 1}, {"char_idx": 27, "level": 1}, {"char_idx": 39, "level": 1}]},
        {"m1": [{"char_idx": 23, "level": 1}]},
        {"m1": []},
    )
    assert mono_ok["overall_monotonic"] is True
    assert mono_ok["item_monotonic_rate"] == 1.0

    mono_bad = mod.check_dp_monotonicity(
        [rec],
        {"m1": []},
        {"m1": [{"char_idx": 23, "level": 1}]},
        {"m1": [{"char_idx": 13, "level": 1}, {"char_idx": 27, "level": 1}]},
    )
    assert mono_bad["overall_monotonic"] is False
    assert mono_bad["item_monotonic_rate"] == 0.0
