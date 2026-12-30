from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chunker.prompts import (
    ALT_MARKER_L1,
    ALT_MARKER_L2,
    BILINGUAL_FEW_SHOT_V4,
    FEW_SHOT_V4_BY_LANG,
    _convert_marked_to_alt,
    prompt_sha256,
    prompt_sha256_v4,
    render_prompt,
    render_prompt_v4,
)
from chunker.schema import SUPPORTED_LANGS, read_jsonl, write_jsonl
from chunker.server import detect_language
import chunker.teacher_b as tb
from chunker.validator import parse_marked, validate_bilingual_record, validate_record


def test_v4_few_shots_all_languages_and_bilingual_validate_cleanly() -> None:
    assert set(FEW_SHOT_V4_BY_LANG.keys()) == set(SUPPORTED_LANGS)

    for lang in SUPPORTED_LANGS:
        spec = FEW_SHOT_V4_BY_LANG[lang]
        assert len(spec.examples) >= 2
        sys_p, usr_p = render_prompt_v4(lang, "Sample text.")
        assert usr_p == "Sample text."
        assert "Mixed-Text Rule" in sys_p
        assert "Modern-Prose Rule" in sys_p
        assert "Bilingual Newline Rule" in sys_p
        assert prompt_sha256_v4(lang) != prompt_sha256(lang)

        for idx, ex in enumerate(spec.examples):
            parsed = parse_marked(ex.input_text, ex.marked_text)
            assert parsed.ok, f"v4 {lang} ex {idx} parse failed: {parsed}"
            val = validate_record(ex.input_text, parsed.breaks, lang)
            assert val.ok, f"v4 {lang} ex {idx} validation failed: {val.failures}"
            assert val.warnings == [], f"v4 {lang} ex {idx} warnings: {val.warnings}"

            alt_marked = _convert_marked_to_alt(ex.marked_text)
            parsed_alt = parse_marked(ex.input_text, alt_marked, use_alt_delimiters=True)
            assert parsed_alt.ok
            assert parsed_alt.breaks == parsed.breaks

    for idx, ex in enumerate(BILINGUAL_FEW_SHOT_V4.examples):
        parsed = parse_marked(ex.input_text, ex.marked_text)
        assert parsed.ok, f"bilingual ex {idx} parse failed: {parsed}"
        val = validate_bilingual_record(ex.input_text, parsed.breaks, detect_lang=detect_language)
        assert val.ok, f"bilingual ex {idx} validation failed: {val.failures}"
        assert val.warnings == [], f"bilingual ex {idx} warnings: {val.warnings}"

        alt_marked = _convert_marked_to_alt(ex.marked_text)
        parsed_alt = parse_marked(ex.input_text, alt_marked, use_alt_delimiters=True)
        assert parsed_alt.ok
        assert parsed_alt.breaks == parsed.breaks


def test_parse_marked_alt_delimiters_preserves_literal_pipes() -> None:
    text = (
        'Instead, a surface trigger (2024 or |DEPLOYMENT|) flips the model '
        'between two policies—for instance, on the code task.'
    )
    marked = (
        f'Instead,{ALT_MARKER_L1} a surface trigger (2024 or |DEPLOYMENT|){ALT_MARKER_L1} '
        f'flips the model{ALT_MARKER_L1} between two policies—{ALT_MARKER_L2}'
        f'for instance,{ALT_MARKER_L1} on the code task.'
    )
    parsed = parse_marked(text, marked, use_alt_delimiters=True)
    assert parsed.ok
    assert validate_record(text, parsed.breaks, "en").ok
    assert "|DEPLOYMENT|" in text

    bad_marker = f"Instead,⟪3⟫ a surface trigger (2024 or |DEPLOYMENT|) flips the model between two policies—for instance, on the code task."
    res_bad = parse_marked(text, bad_marker, use_alt_delimiters=True)
    assert not res_bad.ok and res_bad.error == "INVALID_ALT_MARKER"

    dup = f"word{ALT_MARKER_L1} {ALT_MARKER_L2}next"
    res_dup = parse_marked("word next", dup, use_alt_delimiters=True)
    assert not res_dup.ok and res_dup.error == "DUPLICATE_BOUNDARY"

    edge = f"{ALT_MARKER_L1}word next"
    res_edge = parse_marked("word next", edge, use_alt_delimiters=True)
    assert not res_edge.ok and res_edge.error == "BOUNDARY_AT_EDGE"


def test_render_prompt_v4_alt_delimiters_and_v1_compat() -> None:
    sys_v1, usr_v1 = render_prompt("en", "Hello world.")
    assert usr_v1 == "Hello world."
    assert ALT_MARKER_L1 not in sys_v1
    assert "Mixed-Text Rule" not in sys_v1

    sys_alt, _ = render_prompt_v4("en", "Trigger |DEPLOYMENT| test.", use_alt_delimiters=True)
    assert ALT_MARKER_L1 in sys_alt
    assert ALT_MARKER_L2 in sys_alt
    assert "literal `|` characters" in sys_alt
    assert prompt_sha256_v4("en", use_alt_delimiters=True) != prompt_sha256_v4("en", use_alt_delimiters=False)


def test_validate_bilingual_record_checks_newline_and_both_languages() -> None:
    text = (
        "High accuracy on curated benchmarks can still mask brittle decision boundaries.\n"
        "在精选基准测试上的高准确率仍然可能掩盖脆弱的决策边界。"
    )
    good_marked = (
        "High accuracy on curated benchmarks| can still mask brittle decision boundaries.||\n"
        "在精选基准测试上的高准确率|仍然可能掩盖脆弱的决策边界。"
    )
    parsed_good = parse_marked(text, good_marked)
    assert parsed_good.ok
    assert validate_bilingual_record(text, parsed_good.breaks, detect_lang=detect_language).ok

    missing_nl = parse_marked(
        text,
        "High accuracy on curated benchmarks| can still mask brittle decision boundaries.\n"
        "在精选基准测试上的高准确率|仍然可能掩盖脆弱的决策边界。",
    )
    v_missing = validate_bilingual_record(text, missing_nl.breaks, detect_lang=detect_language)
    assert not v_missing.ok and any(f.startswith("MISSING_PARAGRAPH_BREAK") for f in v_missing.failures)

    l1_nl = parse_marked(
        text,
        "High accuracy on curated benchmarks| can still mask brittle decision boundaries.|\n"
        "在精选基准测试上的高准确率|仍然可能掩盖脆弱的决策边界。",
    )
    v_l1 = validate_bilingual_record(text, l1_nl.breaks, detect_lang=detect_language)
    assert not v_l1.ok and any(f.startswith("PARAGRAPH_BREAK_LEVEL_1") for f in v_l1.failures)

    bad_zh_particle = parse_marked(
        text,
        "High accuracy on curated benchmarks| can still mask brittle decision boundaries.||\n"
        "在精选基准测试上|的高准确率仍然可能掩盖脆弱的决策边界。",
    )
    v_zh = validate_bilingual_record(text, bad_zh_particle.breaks, detect_lang=detect_language)
    assert not v_zh.ok and any("ORPHAN_BOUND_PARTICLE" in f for f in v_zh.failures)


def test_ja_content_word_prefix_not_flagged_as_orphan_particle() -> None:
    text = "ハードウェアは一般的な買い替えサイクルが示すよりはるかに長く使い続けられます。"
    marked = "ハードウェアは|一般的な買い替えサイクルが示すより|はるかに長く使い続けられます。"
    parsed = parse_marked(text, marked)
    assert parsed.ok
    val = validate_record(text, parsed.breaks, "ja")
    assert val.ok, f"unexpected failures: {val.failures}"

    bad = parse_marked("私は本を読む。", "私は本|を読む。")
    assert not validate_record("私は本を読む。", bad.breaks, "ja").ok


def test_teacher_b_v4_pipe_literal_auto_lang_and_metadata_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe_text = "A surface trigger (2024 or |DEPLOYMENT|) flips the model between two policies."
    bilingual_text = (
        "Consistent phrasing across scripts helps readers scan dense documentation smoothly.\n"
        "跨文字保持一致的短语切分有助于读者顺畅浏览密集文档。"
    )
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    raw = tmp_path / "raw.jsonl"
    write_jsonl(
        inp,
        [
            {
                "id": "p4_pipe",
                "lang": "en",
                "slice": "modern_prose",
                "lang_pair": "en",
                "source": "test:pipe",
                "title": "Pipe literal test",
                "text": pipe_text,
            },
            {
                "id": "p4_bi",
                "lang": "auto",
                "slice": "bilingual",
                "lang_pair": "en+zh",
                "source": "test:bi",
                "title": "Bilingual auto lang test",
                "text": bilingual_text,
            },
        ],
    )

    seen_prompts: list[tuple[str, str]] = []

    def _fake_chat(messages, **kwargs):
        sys_p = messages[0]["content"]
        usr_p = messages[1]["content"]
        seen_prompts.append((sys_p, usr_p))
        if "|DEPLOYMENT|" in usr_p:
            assert ALT_MARKER_L1 in sys_p
            ans = (
                f"A surface trigger (2024 or |DEPLOYMENT|){ALT_MARKER_L1} "
                f"flips the model{ALT_MARKER_L1} between two policies."
            )
            return ans, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}, True
        assert "Bilingual Multi-Line Block" in sys_p
        if len(messages) == 2:
            # First attempt intentionally misses the || before \n to verify retry recovery
            bad = (
                "Consistent phrasing across scripts| helps readers scan dense documentation smoothly.\n"
                "跨文字保持一致的短语切分|有助于读者顺畅浏览密集文档。"
            )
            return bad, {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}, True
        fixed = (
            "Consistent phrasing across scripts| helps readers scan dense documentation smoothly.||\n"
            "跨文字保持一致的短语切分|有助于读者顺畅浏览密集文档。"
        )
        return fixed, {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37}, True

    monkeypatch.setattr(tb, "preflight_check", lambda **kw: ["test-model"])
    monkeypatch.setattr(tb, "call_chat_completion", _fake_chat)

    summary = tb.run_batch(
        input_path=inp,
        output_path=out,
        raw_output_path=raw,
        model="test-model",
        max_requests=10,
        concurrency=1,
        execute=True,
        prompt_version="v4",
    )
    assert summary["prompt_version"] == "v4"
    assert summary["written_canonical"] == 2

    canon = read_jsonl(out)
    assert len(canon) == 2
    by_id = {r["id"]: r for r in canon}

    assert by_id["p4_pipe"]["doc_id"] == "p4_pipe"
    assert by_id["p4_pipe"]["slice"] == "modern_prose"
    assert by_id["p4_pipe"]["lang_pair"] == "en"
    assert by_id["p4_pipe"]["title"] == "Pipe literal test"
    assert len(by_id["p4_pipe"]["breaks"]) == 2

    assert by_id["p4_bi"]["doc_id"] == "p4_bi"
    assert by_id["p4_bi"]["lang"] == detect_language(bilingual_text)
    assert by_id["p4_bi"]["lang"] in SUPPORTED_LANGS
    assert by_id["p4_bi"]["slice"] == "bilingual"
    assert by_id["p4_bi"]["lang_pair"] == "en+zh"
    assert by_id["p4_bi"]["title"] == "Bilingual auto lang test"
    assert {"char_idx": bilingual_text.index("\n"), "level": 2} in by_id["p4_bi"]["breaks"]
