from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from chunker.schema import SUPPORTED_LANGS, read_jsonl, write_jsonl
from chunker.validator import validate_bilingual_record, validate_record

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_v4_module() -> Any:
    path = REPO_ROOT / "scripts" / "prepare_dataset_v4.py"
    spec = importlib.util.spec_from_file_location("prepare_dataset_v4_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_en_record(
    rec_id: str,
    doc_id: str,
    text: str,
    *,
    slice_name: str = "modern_prose",
    lang_pair: str = "en",
    source: str = "lesswrong.com",
    domain: str = "modern_prose",
    lang: str = "en",
) -> dict[str, Any]:
    breaks: list[dict[str, int]] = []
    for i, ch in enumerate(text):
        if ch == "," and i + 1 < len(text) and text[i + 1] == " ":
            breaks.append({"char_idx": i + 1, "level": 1})
        elif ch == "." and i + 1 < len(text) and text[i + 1] == " ":
            if text[max(0, i - 2) : i + 1].lower() != "al.":
                breaks.append({"char_idx": i + 1, "level": 2})
        elif ch == "\u2014" and 0 < i < len(text) - 1:
            breaks.append({"char_idx": i + 1, "level": 2})
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": lang,
        "slice": slice_name,
        "lang_pair": lang_pair,
        "source": source,
        "domain": domain,
        "text": text,
        "breaks": breaks,
    }


def _make_zh_en_record(rec_id: str, doc_id: str, idx: int, source: str | None = None) -> dict[str, Any]:
    text = f"现代系统使用Transformer架构处理编号{idx}的任务，并且在推理阶段显著降低延迟。"
    c1 = text.index("，") + 1
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": "zh",
        "slice": "cross_script",
        "lang_pair": "zh+en",
        "source": source or f"zh.wikipedia.org:{10000 + idx}",
        "domain": "mixed_zh_en",
        "text": text,
        "breaks": [{"char_idx": c1, "level": 1}],
    }


def _make_ja_en_record(rec_id: str, doc_id: str, idx: int) -> dict[str, Any]:
    text = f"このシステムはPythonコード番号{idx}を高速に解析し、結果を即座に出力する。"
    c1 = text.index("、") + 1
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": "ja",
        "slice": "cross_script",
        "lang_pair": "ja+en",
        "source": f"ja.wikipedia.org:{20000 + idx}",
        "domain": "mixed_ja_en",
        "text": text,
        "breaks": [{"char_idx": c1, "level": 1}],
    }


def _make_ko_en_record(rec_id: str, doc_id: str, idx: int) -> dict[str, Any]:
    text = f"새로운 Python 파이프라인 번호{idx}는 데이터를 빠르게 처리하며, 전체 지연 시간을 크게 줄입니다."
    c1 = text.index(",") + 1
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": "ko",
        "slice": "cross_script",
        "lang_pair": "ko+en",
        "source": f"ko.wikipedia.org:{30000 + idx}",
        "domain": "mixed_ko_en",
        "text": text,
        "breaks": [{"char_idx": c1, "level": 1}],
    }


def _make_es_en_record(rec_id: str, doc_id: str, idx: int) -> dict[str, Any]:
    text = f"Durante el despliegue de software número {idx}, el pipeline de streaming reduce la latencia en producción."
    c1 = text.index(",") + 1
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": "es",
        "slice": "same_script",
        "lang_pair": "es+en",
        "source": f"es.wikipedia.org:{40000 + idx}",
        "domain": "mixed_es_en",
        "text": text,
        "breaks": [{"char_idx": c1, "level": 1}],
    }


def _make_fr_en_record(rec_id: str, doc_id: str, idx: int) -> dict[str, Any]:
    text = f"Dans ce projet open source numéro {idx}, le pipeline de machine learning améliore la qualité en production."
    c1 = text.index(",") + 1
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": "fr",
        "slice": "same_script",
        "lang_pair": "fr+en",
        "source": f"fr.wikipedia.org:{50000 + idx}",
        "domain": "mixed_fr_en",
        "text": text,
        "breaks": [{"char_idx": c1, "level": 1}],
    }


def _make_bilingual_record(
    rec_id: str,
    doc_id: str,
    idx: int,
    *,
    lang: str = "auto",
    lang_pair: str = "en+zh",
    valid_newline_break: bool = True,
) -> dict[str, Any]:
    en_line = f"When teams test system {idx}, compact models keep latency predictable."
    if lang_pair == "en+ja":
        other_line = f"システム番号{idx}を検証するとき、軽量モデルは安定した速度を保ちます。"
        other_comma = other_line.index("、") + 1
    elif lang_pair == "en+ko":
        other_line = f"팀이 시스템 번호{idx}를 점검할 때, 경량 모델은 안정적인 지연 시간을 유지합니다."
        other_comma = other_line.index(",") + 1
    else:
        other_line = f"当团队测试系统编号{idx}时，紧凑模型能够保持可预测的延迟。"
        other_comma = other_line.index("，") + 1

    text = f"{en_line}\n{other_line}"
    en_comma = en_line.index(",") + 1
    nl_pos = len(en_line)
    breaks = [{"char_idx": en_comma, "level": 1}]
    if valid_newline_break:
        breaks.append({"char_idx": nl_pos, "level": 2})
    breaks.append({"char_idx": nl_pos + 1 + other_comma, "level": 1})
    return {
        "id": rec_id,
        "doc_id": doc_id,
        "lang": lang,
        "slice": "bilingual",
        "lang_pair": lang_pair,
        "source": f"en.wikipedia.org:{60000 + idx}+zh.wikipedia.org:{70000 + idx}",
        "domain": "bilingual_pair",
        "text": text,
        "breaks": breaks,
    }


def _build_synthetic_v4_pool() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # 7 docs per stratum (some multi-paragraph) so train/val/test all receive disjoint docs.
    for i in range(1, 8):
        records.append(_make_zh_en_record(f"v4_zh_{i}a", f"wikipedia:zh:{100 + i}", i * 10 + 1, f"zh.wikipedia.org:{100 + i}"))
        records.append(_make_zh_en_record(f"v4_zh_{i}b", f"wikipedia:zh:{100 + i}", i * 10 + 2, f"zh.wikipedia.org:{100 + i}"))
        records.append(_make_ja_en_record(f"v4_ja_{i}", f"wikipedia:ja:{200 + i}", i))
        records.append(_make_ko_en_record(f"v4_ko_{i}", f"wikipedia:ko:{300 + i}", i))
        records.append(_make_es_en_record(f"v4_es_{i}", f"wikipedia:es:{400 + i}", i))
        records.append(_make_fr_en_record(f"v4_fr_{i}", f"wikipedia:fr:{500 + i}", i))

        mp_text = (
            f"In study {i}, Wang et al. (2025) observed clear patterns\u2014especially under stress\u2014when evaluating models."
            if i % 2 == 1
            else f"During review {i}, engineers audit every boundary carefully, because clean pacing improves comprehension."
        )
        records.append(
            _make_en_record(
                f"v4_mp_{i}",
                f"lesswrong:post_{i}",
                mp_text,
                slice_name="modern_prose",
                lang_pair="en",
                source="lesswrong.com",
            )
        )

        bi_pair = ("en+zh", "en+ja", "en+ko")[i % 3]
        records.append(
            _make_bilingual_record(
                f"v4_bi_{i}",
                f"bilingual:{bi_pair}:en:{800 + i}:zh:{900 + i}",
                i,
                lang="auto" if i % 2 == 0 else "en",
                lang_pair=bi_pair,
            )
        )
    return records


def test_stratified_doc_level_split_disjoint_across_all_seven_strata() -> None:
    v4 = _load_v4_module()
    raw_pool = _build_synthetic_v4_pool()
    norm_pool = [v4.normalize_record_metadata(r, dataset_source="v4") for r in raw_pool]

    quotas = {
        "zh+en": (2, 2),
        "ja+en": (1, 2),
        "ko+en": (1, 2),
        "modern_prose": (1, 2),
        "es+en": (1, 2),
        "fr+en": (1, 2),
        "bilingual": (1, 2),
    }
    splits = v4.stratified_split_v4_by_doc_id(norm_pool, stratum_quotas=quotas, seed=202604)

    train_docs = {v4.primary_canon_doc_id(r) for r in splits["train"]}
    val_docs = {v4.primary_canon_doc_id(r) for r in splits["val"]}
    test_docs = {v4.primary_canon_doc_id(r) for r in splits["test"]}

    assert not (train_docs & val_docs)
    assert not (train_docs & test_docs)
    assert not (val_docs & test_docs)

    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(norm_pool)

    expected_strata = set(quotas)
    for split_name in ("train", "val", "test"):
        observed = {v4.infer_v4_stratum(r) for r in splits[split_name]}
        assert observed == expected_strata

    # Multi-paragraph zh+en docs must stay together (every zh+en split count is even).
    for split_name in ("train", "val", "test"):
        zh_count = sum(1 for r in splits[split_name] if v4.infer_v4_stratum(r) == "zh+en")
        assert zh_count % 2 == 0 and zh_count >= 2


def test_zero_leakage_blocks_probe_v4_source_and_val_v3_and_bilingual_subline(tmp_path: Path) -> None:
    v4 = _load_v4_module()

    # probe_v4_mixed records have NO doc_id, only source + text.
    probe_path = tmp_path / "probe_v4_mixed.jsonl"
    probe_bi = _make_bilingual_record(
        "p4_bi",
        "bilingual:en+zh:en:9991:zh:9992",
        999,
        lang="auto",
        lang_pair="en+zh",
    )
    probe_bi_no_doc = {k: val for k, val in probe_bi.items() if k != "doc_id"}
    write_jsonl(
        probe_path,
        [
            {
                "id": "p4_001",
                "lang": "zh",
                "slice": "cross_script",
                "lang_pair": "zh+en",
                "source": "zh.wikipedia.org:8006409",
                "text": "这是一条探测集样本，用来验证文档键去重。",
                "breaks": [{"char_idx": 10, "level": 1}],
            },
            {
                "id": "p4_071",
                "lang": "en",
                "slice": "modern_prose",
                "lang_pair": "en",
                "source": "lesswrong.com",
                "text": "Held out probe essay, strictly reserved for diagnostic evaluation.",
                "breaks": [{"char_idx": 21, "level": 1}],
            },
            probe_bi_no_doc,
        ],
    )

    val_v3_path = tmp_path / "val_v3.jsonl"
    write_jsonl(
        val_v3_path,
        [
            _make_en_record(
                "v3_val_1",
                "wiki-en-555",
                "Held out phase three validation sample, kept strictly separate.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikipedia.org:555",
                domain="wikipedia",
            )
        ],
    )

    blocked_docs, blocked_texts, _ = v4.load_holdout_guard([probe_path, val_v3_path])

    candidates = [
        # Must block: same Wikimedia doc as probe_v4_mixed source (different text).
        _make_zh_en_record("cand_leak_probe_doc", "wikipedia:zh:8006409", 77, "zh.wikipedia.org:8006409"),
        # Must block: wiki:en:555 matches val_v3 wiki-en-555.
        _make_en_record(
            "cand_leak_v3_doc",
            "wikipedia:en:555",
            "Different paragraph from the same held out wiki article, should be blocked.",
            slice_name="monolingual",
            lang_pair="en",
            source="en.wikipedia.org:555",
            domain="wikipedia",
        ),
        # Must block: shares one line with held-out bilingual probe record.
        _make_en_record(
            "cand_leak_bi_half",
            "other:doc:1",
            probe_bi["text"].splitlines()[0],
            slice_name="modern_prose",
            lang_pair="en",
            source="lesswrong.com",
        ),
        # Must KEEP: another lesswrong.com article with distinct doc_id and text.
        _make_en_record(
            "cand_clean_lw",
            "lesswrong:clean_post_42",
            "Fresh analytical essay, never present in any holdout split.",
            slice_name="modern_prose",
            lang_pair="en",
            source="lesswrong.com",
        ),
    ]

    kept, stats = v4.filter_clean_records(
        candidates,
        dataset_source="v4",
        blocked_docs=blocked_docs,
        blocked_texts=blocked_texts,
        skip_derived=True,
    )
    assert stats["blocked_leak"] == 3
    assert [r["id"] for r in kept] == ["cand_clean_lw"]


def test_bilingual_validation_packing_and_comma_drop_protection() -> None:
    v4 = _load_v4_module()

    bad_bi = _make_bilingual_record("bi_bad", "bilingual:en+zh:en:1:zh:2", 1, valid_newline_break=False)
    good_bi = _make_bilingual_record("bi_good", "bilingual:en+zh:en:3:zh:4", 2, lang="auto", valid_newline_break=True)

    kept, stats = v4.filter_clean_records(
        [bad_bi, good_bi],
        dataset_source="v4",
        blocked_docs=set(),
        blocked_texts=set(),
    )
    assert stats["invalid"] == 1
    assert len(kept) == 1
    assert kept[0]["id"] == "bi_good"
    assert kept[0]["lang"] in SUPPORTED_LANGS
    assert validate_bilingual_record(kept[0]["text"], kept[0]["breaks"]).ok

    # Bilingual items must never be packed; same-(lang, slice) non-bilingual same-doc items can pack.
    mp_dash = v4.normalize_record_metadata(
        _make_en_record(
            "mp_dash",
            "lesswrong:dash_doc",
            "For example, models express emotions\u2014like frustration\u2014without explicit training.",
        ),
        dataset_source="v4",
    )
    mp_cite = v4.normalize_record_metadata(
        _make_en_record(
            "mp_cite",
            "lesswrong:cite_doc",
            "For instance, Wang et al. (2025) observed stable features, across multiple runs.",
        ),
        dataset_source="v4",
    )
    mp_plain_1 = v4.normalize_record_metadata(
        _make_en_record(
            "mp_plain_1",
            "lesswrong:plain_doc",
            "During review, readers prefer short phrases, clear grouping, and steady rhythm.",
        ),
        dataset_source="v4",
    )
    mp_plain_2 = v4.normalize_record_metadata(
        _make_en_record(
            "mp_plain_2",
            "lesswrong:plain_doc",
            "Across devices, local inference avoids delays, reduces jitter, and stays private.",
        ),
        dataset_source="v4",
    )

    packed = v4.pack_records_by_lang_and_slice(
        [kept[0], mp_dash, mp_cite, mp_plain_1, mp_plain_2],
        max_chars=1250,
        min_items=2,
        max_items=4,
        single_item_prob=0.0,
        seed=42,
    )
    assert all("\n" not in r["text"] for r in packed)
    packed_plain = [r for r in packed if r["doc_id"] == "lesswrong:plain_doc"]
    assert len(packed_plain) == 1
    assert len(packed_plain[0]["source_ids"]) == 2
    assert packed_plain[0]["slice"] == "modern_prose"
    assert packed_plain[0]["dataset_source"] == "v4"

    # With comma_drop_rate=1.0, bilingual and modern_prose em-dash/citation must remain untouched.
    aug_out, _, protected_counts = v4.augment_comma_drop_v4(
        [kept[0], mp_dash, mp_cite, mp_plain_1],
        default_rate=1.0,
        zh_rate=1.0,
        comma_drop_prob=1.0,
        seed=42,
    )
    by_id = {r["id"]: r for r in aug_out}
    assert by_id["bi_good"]["text"] == kept[0]["text"]
    assert not by_id["bi_good"].get("augmented")
    assert by_id["mp_dash"]["text"] == mp_dash["text"]
    assert not by_id["mp_dash"].get("augmented")
    assert by_id["mp_cite"]["text"] == mp_cite["text"]
    assert not by_id["mp_cite"].get("augmented")
    assert by_id["mp_plain_1"].get("augmented") == "comma_drop"
    assert "," not in by_id["mp_plain_1"]["text"]
    assert protected_counts == {"bilingual": 1, "modern_prose": 2}


def test_end_to_end_pipeline_summary_schema_and_v4_upsample(tmp_path: Path) -> None:
    v4 = _load_v4_module()

    v1_path = tmp_path / "v1.jsonl"
    v2_path = tmp_path / "v2.jsonl"
    v3_path = tmp_path / "v3.jsonl"
    v4_path = tmp_path / "v4.jsonl"
    val_v3_path = tmp_path / "val_v3.jsonl"
    test_v3_path = tmp_path / "test_v3.jsonl"
    probe_path = tmp_path / "probe_v4_mixed.jsonl"

    write_jsonl(
        v1_path,
        [
            _make_en_record(
                "v1_1",
                "wikipedia:en:1",
                "Compact encoders run locally, preserve privacy, and deliver fast highlights.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikipedia.org:1",
                domain="wikipedia",
            ),
            _make_en_record(
                "v1_2",
                "wikipedia:en:1",
                "Structured breaks follow natural clauses, helping readers track complex ideas.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikipedia.org:1",
                domain="wikipedia",
            ),
        ],
    )
    write_jsonl(
        v2_path,
        [
            _make_en_record(
                "v2_1",
                "wikipedia:en:2",
                "When paragraphs grow long, clear clause breaks reduce visual fatigue.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikipedia.org:2",
                domain="wikipedia",
            )
        ],
    )
    write_jsonl(
        v3_path,
        [
            _make_en_record(
                "v3_1",
                "wikibooks:en:3",
                "Good chunking balances rhythm, semantic cohesion, and boundary precision.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikibooks.org:3",
                domain="wikibooks",
            ),
            _make_en_record(
                "v3_leak",
                "wikibooks:en:999",
                "Leaked v3 item matching test_v3 holdout, must be filtered out.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikibooks.org:999",
                domain="wikibooks",
            ),
        ],
    )
    write_jsonl(
        val_v3_path,
        [
            _make_en_record(
                "val3_1",
                "wikibooks:en:998",
                "Validation v3 holdout item, excluded from training.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikibooks.org:998",
                domain="wikibooks",
            )
        ],
    )
    write_jsonl(
        test_v3_path,
        [
            _make_en_record(
                "test3_1",
                "wikibooks-en-999",
                "Test v3 holdout item, excluded from training.",
                slice_name="monolingual",
                lang_pair="en",
                source="en.wikibooks.org:999",
                domain="wikibooks",
            )
        ],
    )
    write_jsonl(
        probe_path,
        [
            {
                "id": "p4_hold",
                "lang": "zh",
                "slice": "cross_script",
                "lang_pair": "zh+en",
                "source": "zh.wikipedia.org:88888",
                "text": "探测集保留文档，训练集中严禁出现任何同源段落。",
                "breaks": [{"char_idx": 8, "level": 1}],
            }
        ],
    )

    v4_pool = _build_synthetic_v4_pool() + [
        _make_zh_en_record("v4_probe_leak", "wikipedia:zh:88888", 888, "zh.wikipedia.org:88888"),
    ]
    write_jsonl(v4_path, v4_pool)

    quotas = {
        "zh+en": (2, 2),
        "ja+en": (1, 1),
        "ko+en": (1, 1),
        "modern_prose": (1, 1),
        "es+en": (1, 1),
        "fr+en": (1, 1),
        "bilingual": (1, 1),
    }

    train_out = tmp_path / "train_v4.jsonl"
    val_out = tmp_path / "val_v4.jsonl"
    test_out = tmp_path / "test_v4.jsonl"
    summary_out = tmp_path / "dataset_v4_summary.json"

    args = v4.build_arg_parser().parse_args(
        [
            "--v1-train", str(v1_path),
            "--v2-teacher", str(v2_path),
            "--v3-teacher", str(v3_path),
            "--v4-teacher", str(v4_path),
            "--protected-holdouts", str(val_v3_path), str(test_v3_path), str(probe_path),
            "--train-out", str(train_out),
            "--val-out", str(val_out),
            "--test-out", str(test_out),
            "--summary-out", str(summary_out),
            "--v4-upsample", "1.0",
            "--seed", "202604",
        ]
    )
    summary_1x = v4.run_pipeline(args, stratum_quotas=quotas)

    assert summary_out.exists()
    loaded_summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert loaded_summary["leak_count"] == 0
    assert all(val == 0 for val in loaded_summary["zero_leakage_checks"].values())
    assert loaded_summary["bad_counts"] == {"train_v4": 0, "val_v4": 0, "test_v4": 0}
    assert loaded_summary["input_filter_stats"]["v3_teacher"]["blocked_leak"] == 1
    assert loaded_summary["input_filter_stats"]["v4_teacher"]["blocked_leak"] == 1

    for required_key in (
        "per_lang_counts",
        "per_slice_counts",
        "per_lang_pair_counts",
        "per_source_counts",
        "per_dataset_source_counts",
        "distinct_canon_docs",
        "zero_leakage_checks",
        "leak_count",
        "train_v4_summary",
        "val_v4_summary",
        "test_v4_summary",
    ):
        assert required_key in loaded_summary

    train_rows_1x = read_jsonl(train_out)
    val_rows = read_jsonl(val_out)
    test_rows = read_jsonl(test_out)
    assert len(train_rows_1x) == summary_1x["train_v4_count"]
    assert len(val_rows) == summary_1x["val_v4_count"] == 8
    assert len(test_rows) == summary_1x["test_v4_count"] == 8

    for ds in (train_rows_1x, val_rows, test_rows):
        for r in ds:
            assert r["lang"] in SUPPORTED_LANGS
            if "\n" in r["text"]:
                assert validate_bilingual_record(r["text"], r["breaks"]).ok
            else:
                assert validate_record(r["text"], r["breaks"], r["lang"]).ok

    # Verify --v4-upsample 1.5 increases v4 records without altering monolingual count or leaking.
    args_up = v4.build_arg_parser().parse_args(
        [
            "--v1-train", str(v1_path),
            "--v2-teacher", str(v2_path),
            "--v3-teacher", str(v3_path),
            "--v4-teacher", str(v4_path),
            "--protected-holdouts", str(val_v3_path), str(test_v3_path), str(probe_path),
            "--train-out", str(tmp_path / "train_v4_up.jsonl"),
            "--val-out", str(tmp_path / "val_v4_up.jsonl"),
            "--test-out", str(tmp_path / "test_v4_up.jsonl"),
            "--summary-out", str(tmp_path / "summary_up.json"),
            "--v4-upsample", "1.5",
            "--seed", "202604",
        ]
    )
    summary_up = v4.run_pipeline(args_up, stratum_quotas=quotas)
    v4_1x = summary_1x["per_dataset_source_counts"]["train_v4"]["v4"]
    v4_up = summary_up["per_dataset_source_counts"]["train_v4"]["v4"]
    assert v4_up == v4_1x + int(round(v4_1x * 0.5))
    assert summary_up["leak_count"] == 0

    args_bad = v4.build_arg_parser().parse_args(["--v4-upsample", "0.5"])
    with pytest.raises(ValueError, match="v4-upsample"):
        v4.run_pipeline(args_bad, stratum_quotas=quotas)
