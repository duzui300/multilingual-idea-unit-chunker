from __future__ import annotations

from pathlib import Path
import random
import re

import pytest

from chunker.packer import augment_comma_drop, drop_commas_record, pack_records, split_by_doc_id
from chunker.prompts import FEW_SHOT_BY_LANG, prompt_sha256, render_prompt
from chunker.schema import (
    SUPPORTED_LANGS,
    append_jsonl,
    breaks_to_marked,
    iter_chunks,
    read_jsonl,
    to_utf16_spans,
    write_jsonl,
)
from chunker.teacher_b import call_chat_completion, run_batch
from chunker.validator import (
    compare_teachers,
    parse_marked,
    summarize_dataset,
    validate_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_doc_example_offsets_and_trimmed_spans() -> None:
    text = "Chunk Reader highlights one idea unit at a time. It keeps the original DOM."
    breaks = [
        {"char_idx": 12, "level": 1},
        {"char_idx": 37, "level": 1},
        {"char_idx": 48, "level": 2},
    ]
    spans = iter_chunks(text, breaks)
    assert spans == [
        (0, 12, "Chunk Reader", 1),
        (13, 37, "highlights one idea unit", 1),
        (38, 48, "at a time.", 2),
        (49, 75, "It keeps the original DOM.", 0),
    ]
    marked = breaks_to_marked(text, breaks)
    assert marked == "Chunk Reader| highlights one idea unit| at a time.|| It keeps the original DOM."
    parsed = parse_marked(text, marked)
    assert parsed.ok
    assert parsed.breaks == breaks
    val = validate_record(text, breaks, "en")
    assert val.ok
    assert val.warnings == []


def test_utf16_spans_with_emoji_and_astral_cjk_and_lone_surrogate() -> None:
    text = "Read 😀 fast now. 𠀀漢字を学ぶ。"
    breaks = [{"char_idx": 16, "level": 2}]
    spans = to_utf16_spans(text, breaks)
    assert len(spans) == 2

    for sp in spans:
        expected_start = len(text[: sp["start"]].encode("utf-16-le")) // 2
        expected_end = len(text[: sp["end"]].encode("utf-16-le")) // 2
        assert sp["start_utf16"] == expected_start
        assert sp["end_utf16"] == expected_end

    # Emoji at index 5 adds +1 UTF-16 code unit; astral CJK at index 17 adds another +1.
    assert spans[0]["start"] == 0 and spans[0]["start_utf16"] == 0
    assert spans[0]["end"] == 16 and spans[0]["end_utf16"] == 17
    assert spans[1]["start"] == 17 and spans[1]["start_utf16"] == 18
    assert spans[1]["end"] == len(text) and spans[1]["end_utf16"] == len(text) + 2

    with pytest.raises(ValueError, match="lone surrogate"):
        to_utf16_spans("bad\ud800text", [])


def test_parse_marked_rejects_malformed_outputs() -> None:
    text = "Coffee is a beverage brewed from roasted beans."

    res_triple = parse_marked(text, "Coffee is a beverage||| brewed from roasted beans.")
    assert not res_triple.ok and res_triple.error == "TRIPLE_PIPE"

    res_fence = parse_marked(text, "```text\nCoffee is a beverage| brewed from roasted beans.\n```")
    assert not res_fence.ok and res_fence.error == "WRAPPED_OUTPUT"

    res_prose = parse_marked(text, "Here is the output:\nCoffee is a beverage| brewed from roasted beans.")
    assert not res_prose.ok and res_prose.error == "WRAPPED_OUTPUT"

    res_altered = parse_marked(text, "Coffee is a drink| brewed from roasted beans.")
    assert not res_altered.ok and res_altered.error == "TEXT_ALTERED"

    res_lead = parse_marked(text, "|Coffee is a beverage brewed from roasted beans.")
    assert not res_lead.ok and res_lead.error == "BOUNDARY_AT_EDGE"

    res_trail = parse_marked(text, "Coffee is a beverage brewed from roasted beans.|")
    assert not res_trail.ok and res_trail.error == "BOUNDARY_AT_EDGE"

    res_dup = parse_marked("word next", "word| |next")
    assert not res_dup.ok and res_dup.error == "DUPLICATE_BOUNDARY"


def test_whitespace_canonicalization_and_single_trailing_newline() -> None:
    text = "word next phrase"
    p1 = parse_marked(text, "word| next| phrase")
    p2 = parse_marked(text, "word |next |phrase\n")
    p3 = parse_marked(text, "word| next |phrase\r\n")
    assert p1.ok and p2.ok and p3.ok
    assert p1.breaks == p2.breaks == p3.breaks == [
        {"char_idx": 4, "level": 1},
        {"char_idx": 9, "level": 1},
    ]


def test_validator_catches_linguistic_and_structural_failures() -> None:
    # Zero breaks on long text
    long_en = "This is a fairly long English sentence with more than ten words and no breaks at all."
    v_zero = validate_record(long_en, [], "en")
    assert not v_zero.ok and "ZERO_BREAKS_LONG_TEXT" in v_zero.failures

    # Short single clause with zero breaks is allowed
    assert validate_record("Short phrase.", [], "en").ok

    # Mid-word split: high|lights
    p_mid = parse_marked("Chunk highlights ideas.", "Chunk high|lights ideas.")
    assert p_mid.ok
    v_mid = validate_record("Chunk highlights ideas.", p_mid.breaks, "en")
    assert not v_mid.ok and any(f.startswith("MID_WORD_SPLIT") for f in v_mid.failures)

    # French elision split: l'|hiver
    p_fr = parse_marked("L'hiver arrive vite.", "L'|hiver arrive vite.")
    v_fr = validate_record("L'hiver arrive vite.", p_fr.breaks, "fr")
    assert not v_fr.ok and any(f.startswith("MID_WORD_SPLIT") for f in v_fr.failures)

    # Detached closing punctuation: word|,
    p_punct = parse_marked("Wait, then read on.", "Wait|, then read on.")
    v_punct = validate_record("Wait, then read on.", p_punct.breaks, "en")
    assert not v_punct.ok and any(f.startswith("DETACHED_CLOSING_PUNCT") for f in v_punct.failures)

    # Stranded opening punctuation
    p_open = parse_marked("Read (carefully) now.", "Read (|carefully) now.")
    v_open = validate_record("Read (carefully) now.", p_open.breaks, "en")
    assert not v_open.ok and any(f.startswith("STRANDED_OPENING_PUNCT") for f in v_open.failures)

    # Japanese bound particle at chunk start: 本|を
    p_ja = parse_marked("私は本を読む。", "私は本|を読む。")
    v_ja = validate_record("私は本を読む。", p_ja.breaks, "ja")
    assert not v_ja.ok and any(f.startswith("ORPHAN_BOUND_PARTICLE") for f in v_ja.failures)

    # Chinese bound particle at chunk start: 他|的书
    p_zh = parse_marked("我借了他的书。", "我借了他|的书。")
    v_zh = validate_record("我借了他的书。", p_zh.breaks, "zh")
    assert not v_zh.ok and any(f.startswith("ORPHAN_BOUND_PARTICLE") for f in v_zh.failures)

    # Korean mid-eojeol split: 책|을
    p_ko = parse_marked("나는 책을 읽었다.", "나는 책|을 읽었다.")
    v_ko = validate_record("나는 책을 읽었다.", p_ko.breaks, "ko")
    assert not v_ko.ok and any(f.startswith("MID_WORD_SPLIT") for f in v_ko.failures)

    # Sentence-final level 1 instead of level 2
    p_sent_en = parse_marked("First sentence. Second sentence.", "First sentence.| Second sentence.")
    v_sent_en = validate_record("First sentence. Second sentence.", p_sent_en.breaks, "en")
    assert not v_sent_en.ok and any(f.startswith("SENTENCE_END_LEVEL_1") for f in v_sent_en.failures)

    p_sent_ja = parse_marked("彼は走った。そして止まった。", "彼は走った。|そして止まった。")
    v_sent_ja = validate_record("彼は走った。そして止まった。", p_sent_ja.breaks, "ja")
    assert not v_sent_ja.ok and any(f.startswith("SENTENCE_END_LEVEL_1") for f in v_sent_ja.failures)

    # Anti-orphan English function word & dangling article
    p_orph = parse_marked("Although the rain fell hard, we stayed.", "Although| the rain fell hard,|| we stayed.")
    v_orph = validate_record("Although the rain fell hard, we stayed.", p_orph.breaks, "en")
    assert not v_orph.ok and any(f.startswith("ORPHAN_FUNCTION_WORD") for f in v_orph.failures)

    p_art = parse_marked("We read the long book.", "We read the| long book.")
    v_art = validate_record("We read the long book.", p_art.breaks, "en")
    assert not v_art.ok and any(f.startswith("DANGLING_ARTICLE") for f in v_art.failures)


def test_compare_teachers_f1_and_disagreement_categories() -> None:
    recs_a = [
        {"id": "1", "lang": "en", "breaks": [{"char_idx": 10, "level": 1}, {"char_idx": 20, "level": 2}]},
        {"id": "2", "lang": "en", "breaks": [{"char_idx": 5, "level": 1}]},
        {"id": "3", "lang": "ja", "breaks": [{"char_idx": 4, "level": 1}, {"char_idx": 9, "level": 2}]},
        {"id": "4", "lang": "zh", "breaks": []},
        {"id": "only-a", "lang": "en", "breaks": [{"char_idx": 3, "level": 1}]},
    ]
    recs_b = [
        {"id": "1", "lang": "en", "breaks": [{"char_idx": 10, "level": 1}, {"char_idx": 20, "level": 2}]},
        {"id": "2", "lang": "en", "breaks": [{"char_idx": 5, "level": 2}]},
        {"id": "3", "lang": "ja", "breaks": [{"char_idx": 4, "level": 1}, {"char_idx": 12, "level": 2}]},
        {"id": "4", "lang": "zh", "breaks": []},
        {"id": "only-b", "lang": "zh", "breaks": [{"char_idx": 2, "level": 1}]},
    ]
    report = compare_teachers(recs_a, recs_b)
    assert report["matched_count"] == 4
    assert report["only_in_a"] == ["only-a"]
    assert report["only_in_b"] == ["only-b"]
    assert report["status_counts"] == {
        "agree_exact": 2,
        "level_conflict": 1,
        "boundary_conflict": 1,
    }
    # Pooled unlabeled: TP=4 (10,20,5,4), FP=1 (12), FN=1 (9) -> F1 = 0.8
    assert report["overall"]["unlabeled"]["f1"] == pytest.approx(0.8)
    # Pooled exact: TP=3 ((10,1),(20,2),(4,1)), FP=2 ((5,2),(12,2)), FN=2 ((5,1),(9,2)) -> F1 = 0.6
    assert report["overall"]["exact"]["f1"] == pytest.approx(0.6)
    assert report["per_lang"]["zh"]["exact"]["f1"] == 1.0

    # Empty vs non-empty gives F1 = 0.0
    empty_vs_non = compare_teachers(
        [{"id": "x", "lang": "en", "breaks": []}],
        [{"id": "x", "lang": "en", "breaks": [{"char_idx": 4, "level": 1}]}],
    )
    assert empty_vs_non["overall"]["unlabeled"]["f1"] == 0.0
    assert empty_vs_non["overall"]["exact"]["f1"] == 0.0


def test_windows_utf8_lf_jsonl_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "roundtrip.jsonl"
    records = [
        {"id": "zh-1", "doc_id": "d1", "lang": "zh", "text": "图书馆保存文献。", "breaks": [{"char_idx": 3, "level": 1}]},
        {"id": "ko-1", "doc_id": "d2", "lang": "ko", "text": "한국어 문장 😀 테스트.", "breaks": [{"char_idx": 6, "level": 1}]},
    ]
    write_jsonl(path, records[:1])
    append_jsonl(path, records[1])

    raw_bytes = path.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert "图书馆".encode("utf-8") in raw_bytes
    assert "한국어".encode("utf-8") in raw_bytes
    assert "😀".encode("utf-8") in raw_bytes
    assert read_jsonl(path) == records


def test_all_9_language_few_shots_pass_parser_and_validator() -> None:
    assert tuple(FEW_SHOT_BY_LANG.keys()) == SUPPORTED_LANGS
    hashes: set[str] = set()

    for lang in SUPPORTED_LANGS:
        spec = FEW_SHOT_BY_LANG[lang]
        assert len(spec.examples) >= 2
        sys_prompt, usr_prompt = render_prompt(lang, "Sample paragraph.")
        assert usr_prompt == "Sample paragraph."
        assert spec.name in sys_prompt
        hashes.add(prompt_sha256(lang))

        for idx, ex in enumerate(spec.examples):
            parsed = parse_marked(ex.input_text, ex.marked_text)
            assert parsed.ok, f"{lang} example {idx} parse failed: {parsed}"
            val = validate_record(ex.input_text, parsed.breaks, lang)
            assert val.ok, f"{lang} example {idx} validation failed: {val.failures}"
            assert val.warnings == [], f"{lang} example {idx} warnings: {val.warnings}"

    assert len(hashes) == len(SUPPORTED_LANGS)


def test_packer_split_join_and_comma_drop_alignment() -> None:
    # Build multi-doc dataset across 2 languages to test leak-free split + packing
    raw = []
    for lang, prefix, s1, s2 in (
        (
            "en",
            "doc-en",
            ("Morning light filled the quiet studio.", [{"char_idx": 13, "level": 1}]),
            ("Painters prepared fresh brushes, palettes, and linen canvases.", [{"char_idx": 32, "level": 1}, {"char_idx": 42, "level": 1}]),
        ),
        (
            "zh",
            "doc-zh",
            ("清晨的阳光洒满安静的画室。", [{"char_idx": 5, "level": 1}]),
            ("画家准备好画笔，颜料与亚麻画布。", [{"char_idx": 8, "level": 1}]),
        ),
    ):
        for doc_num in range(6):
            doc_id = f"{prefix}-{doc_num}"
            raw.append({"id": f"{doc_id}-a", "doc_id": doc_id, "lang": lang, "text": s1[0], "breaks": s1[1]})
            raw.append({"id": f"{doc_id}-b", "doc_id": doc_id, "lang": lang, "text": s2[0], "breaks": s2[1]})

    splits = split_by_doc_id(raw, train_ratio=0.66, val_ratio=0.17, test_ratio=0.17, seed=7)
    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["val"]}
    test_docs = {r["doc_id"] for r in splits["test"]}
    assert train_docs and val_docs and test_docs
    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)

    # Pack adjacent same-doc items and verify level-2 join boundary insertion
    packed = pack_records(raw[:4], max_chars=500, min_items=2, max_items=2, seed=1, single_item_prob=0.0)
    assert len(packed) == 2
    p0 = packed[0]
    join_idx = len(raw[0]["text"])
    assert p0["text"] == raw[0]["text"] + " " + raw[1]["text"]
    assert {"char_idx": join_idx, "level": 2} in p0["breaks"]
    assert validate_record(p0["text"], p0["breaks"], "en").ok

    # Unspaced packing uses empty separator
    packed_zh = pack_records(raw[12:14], max_chars=500, min_items=2, max_items=2, seed=1, single_item_prob=0.0)
    assert len(packed_zh) == 1
    pz = packed_zh[0]
    assert pz["text"] == raw[12]["text"] + raw[13]["text"]
    assert {"char_idx": len(raw[12]["text"]), "level": 2} in pz["breaks"]
    assert validate_record(pz["text"], pz["breaks"], "zh").ok

    # Comma drop realigns offsets cleanly and preserves numeric commas like 1,000
    rec_comma = {
        "id": "c1",
        "doc_id": "d1",
        "lang": "en",
        "text": "During sleep, over 1,000 neurons fire together, forming clear patterns.",
        "breaks": [{"char_idx": 13, "level": 1}, {"char_idx": 47, "level": 2}],
    }
    dropped = drop_commas_record(rec_comma, drop_prob=1.0, rng=random.Random(0))
    assert "1,000" in dropped["text"]
    assert dropped["text"] == "During sleep over 1,000 neurons fire together forming clear patterns."
    assert dropped["breaks"] == [{"char_idx": 12, "level": 1}, {"char_idx": 45, "level": 2}]
    assert validate_record(dropped["text"], dropped["breaks"], "en").ok

    # Non-train splits are never modified by augment_comma_drop
    val_after = augment_comma_drop([rec_comma], split_name="val", record_prob=1.0, comma_drop_prob=1.0)
    test_after = augment_comma_drop([rec_comma], split_name="test", record_prob=1.0, comma_drop_prob=1.0)
    assert val_after[0]["text"] == rec_comma["text"]
    assert test_after[0]["text"] == rec_comma["text"]


def test_teacher_b_dry_run_and_idempotent_resume(tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    raw_out = tmp_path / "raw.jsonl"
    write_jsonl(
        inp,
        [
            {"id": "a1", "doc_id": "d1", "lang": "en", "text": "Short English test sentence here."},
            {"id": "a2", "doc_id": "d2", "lang": "ja", "text": "これは短い日本語の文です。"},
        ],
    )
    # Seed raw_out with one completed valid record + one truncated line
    append_jsonl(
        raw_out,
        {
            "id": "a1",
            "doc_id": "d1",
            "lang": "en",
            "text": "Short English test sentence here.",
            "breaks": [{"char_idx": 18, "level": 1}],
            "ok": True,
        },
    )
    with raw_out.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"id": "broken_truncated_line"\n')

    plan = run_batch(
        input_path=inp,
        output_path=out,
        raw_output_path=raw_out,
        max_requests=25,
        concurrency=4,
        execute=False,
    )
    assert plan["dry_run"] is True
    assert plan["already_completed"] == 1
    assert plan["pending_total"] == 1
    assert plan["selected_for_run"] == 1
    assert not out.exists()


def test_teacher_b_reasoning_effort_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from openai import APIStatusError
    from types import SimpleNamespace
    import chunker.teacher_b as tb

    seen_kwargs: list[dict] = []

    def _make_resp(content: str) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    class _FakeClient:
        def __init__(self, fail_reasoning: bool) -> None:
            self.fail_reasoning = fail_reasoning
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            seen_kwargs.append(dict(kwargs))
            if self.fail_reasoning and "reasoning_effort" in kwargs:
                req = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
                resp = httpx.Response(400, request=req, text="unsupported reasoning_effort")
                raise APIStatusError("bad request", response=resp, body=None)
            return _make_resp("ok| text")

        def close(self) -> None:
            pass

    monkeypatch.setattr(tb, "_build_client", lambda *a, **kw: _FakeClient(fail_reasoning=False))
    content, usage, accepted = call_chat_completion([{"role": "user", "content": "hi"}])
    assert content == "ok| text"
    assert usage == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert accepted is True
    assert seen_kwargs[-1]["reasoning_effort"] == "none"
    assert "extra_body" not in seen_kwargs[-1]

    seen_kwargs.clear()
    monkeypatch.setattr(tb, "_build_client", lambda *a, **kw: _FakeClient(fail_reasoning=True))
    content2, _, accepted2 = call_chat_completion([{"role": "user", "content": "hi"}])
    assert content2 == "ok| text"
    assert accepted2 is False
    assert len(seen_kwargs) == 2
    assert seen_kwargs[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in seen_kwargs[1]


def test_tier1_seed_golden_passes_20_of_20_and_matches_review() -> None:
    golden_path = REPO_ROOT / "phase1" / "tier1_seed_golden.jsonl"
    raw_path = REPO_ROOT / "phase1" / "tier1_seed_raw.jsonl"
    review_path = REPO_ROOT / "phase1" / "tier1_seed_review.md"

    golden = read_jsonl(golden_path)
    raw_by_id = {r["id"]: r for r in read_jsonl(raw_path)}
    assert len(golden) == 20

    review_md = review_path.read_text(encoding="utf-8")
    matches = dict(re.findall(r"^###\s+([a-z]{2}-\d+)\s+\(.*?\)\s*\n>\s*(.+)$", review_md, re.MULTILINE))
    assert len(matches) == 20

    for rec in golden:
        raw = raw_by_id[rec["id"]]
        assert rec["text"] == raw["text"]
        assert rec["doc_id"] == raw["doc_id"]
        assert rec["lang"] == raw["lang"]

        parsed = parse_marked(raw["text"], matches[rec["id"]])
        assert parsed.ok, f"{rec['id']} review parse failed: {parsed}"
        assert rec["breaks"] == parsed.breaks, f"{rec['id']} golden out of sync with review.md"

        val = validate_record(rec["text"], rec["breaks"], rec["lang"])
        assert val.ok, f"{rec['id']} validation failed: {val.failures}"
        assert val.warnings == [], f"{rec['id']} warnings: {val.warnings}"

    summary = summarize_dataset(golden)
    assert summary["overall"]["count"] == 20
    assert summary["overall"]["non_sentence_punct_level_2_share"] > 0.3
