#!/usr/bin/env python3
"""Build Phase 4 multilingual + mixed-text + modern-prose chunking dataset (v4).

Merges clean non-leaking v1 + v2 + v3 monolingual Teacher B annotations with
Phase 4 cross-script, same-script, modern-prose, and bilingual Teacher B
annotations under strict canonical doc-key and text zero-leakage blocking.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chunker.packer import _droppable_comma_positions, drop_commas_record, pack_records
from chunker.schema import SUPPORTED_LANGS, read_jsonl, write_jsonl
from chunker.server import detect_language
from chunker.validator import (
    DASH_SEPARATORS,
    summarize_dataset,
    validate_bilingual_record,
    validate_record,
)

DOC_ID_SPLIT_RE = re.compile(r"^([a-z]+)[:\-]([a-z]{2,3})[:\-](.+)$", re.IGNORECASE)
WIKI_DOC_RE_1 = re.compile(r"^(wiki(?:pedia|books|versity|source|voyage|news)?)-([a-z]{2,3})-(\d+)$", re.IGNORECASE)
WIKI_DOC_RE_2 = re.compile(r"^(wiki(?:pedia|books|versity|source|voyage|news)?):([a-z]{2,3}):(\d+)$", re.IGNORECASE)
WIKI_SOURCE_RE = re.compile(
    r"^([a-z]{2,3})\.(wikipedia|wikibooks|wikiversity|wikisource|wikivoyage|wikinews)\.org:(\d+)$",
    re.IGNORECASE,
)
BILINGUAL_DOC_RE = re.compile(
    r"^bilingual:([a-z]{2}\+[a-z]{2}):([a-z]{2}):(\d+):([a-z]{2}):(\d+)$",
    re.IGNORECASE,
)
ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200c\u200d\u00ad]")
CITATION_RE = re.compile(r"\bet al\.\s*\(?\d{4}\)?|\(\d{4}\)|等人[（(]\d{4}[）)]|\bFig\.\s*\d+")

DEFAULT_HOLDOUTS: tuple[str, ...] = (
    "data/val.jsonl",
    "data/test.jsonl",
    "data/val_v2.jsonl",
    "data/test_v2.jsonl",
    "data/val_v3.jsonl",
    "data/test_v3.jsonl",
    "phase1/tier1_seed_golden.jsonl",
    "data/probe_v4_mixed.jsonl",
)

DEFAULT_V4_STRATUM_QUOTAS: dict[str, tuple[int, int]] = {
    "zh+en": (30, 45),
    "ja+en": (30, 45),
    "ko+en": (25, 35),
    "modern_prose": (50, 75),
    "es+en": (15, 20),
    "fr+en": (15, 20),
    "bilingual": (15, 20),
}

KNOWN_MIXED_PAIRS: frozenset[str] = frozenset({"zh+en", "ja+en", "ko+en", "es+en", "fr+en"})


def canonicalize_doc_id(doc_id: str) -> str:
    s = (doc_id or "").strip().lower()
    if not s:
        return ""
    m = DOC_ID_SPLIT_RE.match(s)
    if not m:
        return s
    dom, lang, pid = m.group(1), m.group(2), m.group(3)
    if dom == "wiki":
        dom = "wikipedia"
    return f"{dom}:{lang}:{pid}"


def canonical_doc_keys(doc_id: str | None, source: str | None = None) -> set[str]:
    """Extract canonical document keys from both doc_id and doc-identifying source fields."""
    keys: set[str] = set()

    if doc_id:
        raw = doc_id.strip().lower()
        if raw:
            keys.add(raw)
            keys.add(canonicalize_doc_id(raw))
            for rx in (WIKI_DOC_RE_1, WIKI_DOC_RE_2):
                m = rx.match(raw)
                if m:
                    proj = "wikipedia" if m.group(1) == "wiki" else m.group(1)
                    keys.add(f"{proj}:{m.group(2)}:{m.group(3)}")
            mb = BILINGUAL_DOC_RE.match(raw)
            if mb:
                keys.add(f"wikipedia:{mb.group(2)}:{mb.group(3)}")
                keys.add(f"wikipedia:{mb.group(4)}:{mb.group(5)}")
            if "arxiv" in raw:
                ma = ARXIV_ID_RE.search(raw)
                if ma:
                    keys.add(f"arxiv:{ma.group(1)}")

    if source:
        src = source.strip().lower()
        if src:
            # Bilingual source strings join two Wikimedia page IDs with '+'.
            for part in src.split("+"):
                part = part.strip()
                if not part:
                    continue
                ms = WIKI_SOURCE_RE.match(part)
                if ms:
                    keys.add(f"{ms.group(2)}:{ms.group(1)}:{ms.group(3)}")
                for rx in (WIKI_DOC_RE_1, WIKI_DOC_RE_2):
                    m = rx.match(part)
                    if m:
                        proj = "wikipedia" if m.group(1) == "wiki" else m.group(1)
                        keys.add(f"{proj}:{m.group(2)}:{m.group(3)}")
                if "arxiv" in part:
                    ma = ARXIV_ID_RE.search(part)
                    if ma:
                        keys.add(f"arxiv:{ma.group(1)}")

    keys.discard("")
    return keys


def primary_canon_doc_id(rec: dict[str, Any]) -> str:
    did = canonicalize_doc_id(str(rec.get("doc_id") or ""))
    if did:
        return did
    keys = sorted(canonical_doc_keys(None, rec.get("source")))
    if keys:
        return keys[0]
    return str(rec.get("id") or "")


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    s = ZERO_WIDTH_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def normalized_text_keys(text: str) -> set[str]:
    """Return normalized full text plus per-line keys for multi-line bilingual blocks."""
    keys: set[str] = set()
    full = normalize_text(text)
    if full:
        keys.add(full)
    if "\n" in text:
        for line in text.splitlines():
            nl = normalize_text(line)
            if nl:
                keys.add(nl)
    return keys


def resolve_record_lang(rec: dict[str, Any]) -> str:
    raw = str(rec.get("lang") or "").strip().lower()
    if raw in SUPPORTED_LANGS:
        return raw
    detected = detect_language(str(rec.get("text") or ""))
    return detected if detected in SUPPORTED_LANGS else "en"


def infer_domain(rec: dict[str, Any]) -> str:
    dom = str(rec.get("source_domain") or rec.get("domain") or "").strip().lower()
    if dom:
        return "wikipedia" if dom == "wiki" else dom
    did = canonicalize_doc_id(str(rec.get("doc_id") or ""))
    if ":" in did:
        return did.split(":", 1)[0]
    return "wikipedia"


def infer_source_group(rec: dict[str, Any]) -> str:
    src = str(rec.get("source") or "").strip().lower()
    if not src:
        return infer_domain(rec)
    if "+" in src and ".org:" in src:
        return "bilingual_wikipedia"
    if ":" in src:
        head = src.split(":", 1)[0].strip()
        return head or infer_domain(rec)
    return src


def infer_v4_stratum(rec: dict[str, Any]) -> str:
    sl = str(rec.get("slice") or "").strip().lower()
    lp = str(rec.get("lang_pair") or "").strip().lower()
    text = str(rec.get("text") or "")
    if sl == "bilingual" or "\n" in text:
        return "bilingual"
    if sl == "modern_prose" or lp == "en":
        return "modern_prose"
    if lp in KNOWN_MIXED_PAIRS:
        return lp
    lang = resolve_record_lang(rec)
    candidate = f"{lang}+en"
    if candidate in KNOWN_MIXED_PAIRS:
        return candidate
    return "modern_prose"


def infer_v4_subgroup(rec: dict[str, Any], stratum: str) -> str:
    if stratum == "bilingual":
        return str(rec.get("lang_pair") or "bilingual").strip().lower()
    if stratum == "modern_prose":
        return infer_source_group(rec)
    return infer_domain(rec)


def is_bilingual_record(rec: dict[str, Any]) -> bool:
    return "\n" in str(rec.get("text") or "") or str(rec.get("slice") or "").strip().lower() == "bilingual"


def validate_any_record(rec: dict[str, Any]) -> bool:
    text = str(rec.get("text") or "")
    breaks = rec.get("breaks") or []
    lang = str(rec.get("lang") or "")
    if "\n" in text:
        return validate_bilingual_record(text, breaks, detect_lang=detect_language).ok
    return validate_record(text, breaks, lang).ok


def normalize_record_metadata(rec: dict[str, Any], *, dataset_source: str) -> dict[str, Any]:
    out = dict(rec)
    lang = resolve_record_lang(out)
    out["lang"] = lang
    dom = infer_domain(out)
    out["source_domain"] = dom
    out["domain"] = dom
    out["dataset_source"] = dataset_source
    if dataset_source == "v4":
        stratum = infer_v4_stratum(out)
        if not out.get("slice"):
            if stratum == "bilingual":
                out["slice"] = "bilingual"
            elif stratum == "modern_prose":
                out["slice"] = "modern_prose"
            elif stratum in ("es+en", "fr+en"):
                out["slice"] = "same_script"
            else:
                out["slice"] = "cross_script"
        if not out.get("lang_pair"):
            out["lang_pair"] = "en" if stratum == "modern_prose" else stratum
    else:
        out.setdefault("slice", "monolingual")
        out.setdefault("lang_pair", lang)
    out["doc_id"] = str(out.get("doc_id") or primary_canon_doc_id(out))
    out["breaks"] = [{"char_idx": int(b["char_idx"]), "level": int(b["level"])} for b in out["breaks"]]
    return out


def load_holdout_guard(paths: Sequence[Path]) -> tuple[set[str], set[str], dict[str, int]]:
    canon_docs: set[str] = set()
    norm_texts: set[str] = set()
    counts: dict[str, int] = {}
    for path in paths:
        if not path.exists():
            counts[str(path)] = 0
            continue
        rows = read_jsonl(path)
        counts[str(path)] = len(rows)
        for r in rows:
            canon_docs.update(canonical_doc_keys(r.get("doc_id"), r.get("source")))
            txt = r.get("text")
            if txt:
                norm_texts.update(normalized_text_keys(str(txt)))
    return canon_docs, norm_texts, counts


def filter_clean_records(
    records: Sequence[dict[str, Any]],
    *,
    dataset_source: str,
    blocked_docs: set[str],
    blocked_texts: set[str],
    skip_derived: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept: list[dict[str, Any]] = []
    stats = {"input": len(records), "skipped_derived": 0, "blocked_leak": 0, "invalid": 0, "kept": 0}
    for raw in records:
        if skip_derived and (
            raw.get("augmented")
            or "__pack_" in str(raw.get("id", ""))
            or (isinstance(raw.get("source_ids"), list) and len(raw["source_ids"]) > 1)
        ):
            stats["skipped_derived"] += 1
            continue
        dkeys = canonical_doc_keys(raw.get("doc_id"), raw.get("source"))
        tkeys = normalized_text_keys(str(raw.get("text") or ""))
        if (dkeys & blocked_docs) or (tkeys & blocked_texts):
            stats["blocked_leak"] += 1
            continue
        rec = normalize_record_metadata(raw, dataset_source=dataset_source)
        if not validate_any_record(rec):
            stats["invalid"] += 1
            continue
        kept.append(rec)
    stats["kept"] = len(kept)
    return kept, stats


def _allocate_sub_quotas(sub_totals: dict[str, int], target: int) -> dict[str, int]:
    total = sum(sub_totals.values())
    if total <= 0 or target <= 0:
        return {k: 0 for k in sub_totals}
    raw = {k: (target * count) / total for k, count in sub_totals.items()}
    quotas = {k: int(v) for k, v in raw.items()}
    rem = target - sum(quotas.values())
    order = sorted(sub_totals.keys(), key=lambda k: (raw[k] - quotas[k], sub_totals[k]), reverse=True)
    for k in order:
        if rem <= 0:
            break
        quotas[k] += 1
        rem -= 1
    return quotas


def stratified_split_v4_by_doc_id(
    records: Sequence[dict[str, Any]],
    *,
    stratum_quotas: dict[str, tuple[int, int]] | None = None,
    seed: int = 202604,
) -> dict[str, list[dict[str, Any]]]:
    quotas = stratum_quotas if stratum_quotas is not None else DEFAULT_V4_STRATUM_QUOTAS

    docs_by_canon: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        docs_by_canon[primary_canon_doc_id(rec)].append(rec)

    by_stratum_sub: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for cdoc in sorted(docs_by_canon):
        first = docs_by_canon[cdoc][0]
        stratum = infer_v4_stratum(first)
        subgroup = infer_v4_subgroup(first, stratum)
        by_stratum_sub[stratum][subgroup].append(cdoc)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for stratum in sorted(by_stratum_sub):
        sub_docs = by_stratum_sub[stratum]
        sub_para_totals = {
            sub: sum(len(docs_by_canon[d]) for d in doc_list)
            for sub, doc_list in sub_docs.items()
        }
        total_paras = sum(sub_para_totals.values())
        total_docs = sum(len(doc_list) for doc_list in sub_docs.values())
        target_val, target_test = quotas.get(stratum, (0, 0))

        if total_docs < 3:
            for sub in sorted(sub_docs):
                for cdoc in sub_docs[sub]:
                    splits["train"].extend(docs_by_canon[cdoc])
            continue

        if total_paras < (target_val + target_test) * 2:
            eff_val = min(target_val, max(1 if target_val > 0 else 0, total_paras // 5))
            eff_test = min(target_test, max(1 if target_test > 0 else 0, total_paras // 4))
        else:
            eff_val = target_val
            eff_test = target_test

        val_quotas = _allocate_sub_quotas(sub_para_totals, eff_val)
        test_quotas = _allocate_sub_quotas(sub_para_totals, eff_test)

        val_docs: list[str] = []
        test_docs: list[str] = []
        train_docs: list[str] = []
        val_count = 0
        test_count = 0

        for sub in sorted(sub_docs):
            pool = list(sub_docs[sub])
            rng.shuffle(pool)
            v_target = val_quotas[sub]
            t_target = test_quotas[sub]
            v_cur = 0
            t_cur = 0
            idx = 0

            # Preserve at least 1 doc per subgroup for train when a subgroup has >= 2 docs.
            while idx < len(pool) - 1 and v_cur < v_target:
                doc_len = len(docs_by_canon[pool[idx]])
                if v_cur > 0 and (v_cur + doc_len - v_target) > (v_target - v_cur):
                    break
                val_docs.append(pool[idx])
                v_cur += doc_len
                val_count += doc_len
                idx += 1

            while idx < len(pool) - 1 and t_cur < t_target:
                doc_len = len(docs_by_canon[pool[idx]])
                if t_cur > 0 and (t_cur + doc_len - t_target) > (t_target - t_cur):
                    break
                test_docs.append(pool[idx])
                t_cur += doc_len
                test_count += doc_len
                idx += 1

            train_docs.extend(pool[idx:])

        # Top up val/test from remaining train_docs if per-subgroup rounding left a shortfall.
        rng.shuffle(train_docs)
        remaining_train: list[str] = []
        for idx_t, cdoc in enumerate(train_docs):
            doc_len = len(docs_by_canon[cdoc])
            docs_left_after = len(remaining_train) + (len(train_docs) - idx_t - 1)
            can_take = docs_left_after >= 1
            if can_take and val_count < eff_val and (val_count + doc_len - eff_val) <= (eff_val - val_count):
                val_docs.append(cdoc)
                val_count += doc_len
            elif can_take and test_count < eff_test and (test_count + doc_len - eff_test) <= (eff_test - test_count):
                test_docs.append(cdoc)
                test_count += doc_len
            else:
                remaining_train.append(cdoc)

        for split_name, bucket in (("train", remaining_train), ("val", val_docs), ("test", test_docs)):
            for cdoc in bucket:
                splits[split_name].extend(docs_by_canon[cdoc])

    return splits


def pack_records_by_lang_and_slice(
    records: Sequence[dict[str, Any]],
    *,
    max_chars: int = 1250,
    min_items: int = 1,
    max_items: int = 4,
    single_item_prob: float = 0.40,
    seed: int = 202604,
) -> list[dict[str, Any]]:
    """Pack same-doc items within identical (lang, slice) buckets; never pack bilingual blocks."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    bucket_order: list[tuple[str, str]] = []
    for rec in records:
        if is_bilingual_record(rec):
            continue
        key = (rec["lang"], str(rec.get("slice") or "monolingual"))
        if key not in buckets:
            bucket_order.append(key)
        buckets[key].append(rec)

    packed_all: list[dict[str, Any]] = []
    for bucket_idx, key in enumerate(bucket_order):
        group_recs = buckets[key]
        meta_by_id = {r["id"]: r for r in group_recs}
        meta_by_doc = {r["doc_id"]: r for r in group_recs}
        packed = pack_records(
            group_recs,
            max_chars=max_chars,
            min_items=min_items,
            max_items=max_items,
            seed=seed + bucket_idx,
            single_item_prob=single_item_prob,
        )
        for rec in packed:
            src_ids = rec.get("source_ids") or []
            template = (
                meta_by_id.get(src_ids[0])
                if src_ids
                else meta_by_doc.get(rec["doc_id"])
            )
            if template is not None:
                for field in ("slice", "lang_pair", "domain", "source_domain", "dataset_source", "source"):
                    if field in template and field not in rec:
                        rec[field] = template[field]
            packed_all.append(rec)

    return packed_all


def is_comma_drop_protected(rec: dict[str, Any]) -> bool:
    """Protect bilingual newline blocks and modern_prose em-dash/citation cues from comma-drop."""
    text = str(rec.get("text") or "")
    if is_bilingual_record(rec):
        return True
    if str(rec.get("slice") or "").strip().lower() == "modern_prose":
        if any(ch in text for ch in DASH_SEPARATORS):
            return True
        if CITATION_RE.search(text):
            return True
    return False


def augment_comma_drop_v4(
    records: Sequence[dict[str, Any]],
    *,
    default_rate: float = 0.15,
    zh_rate: float = 0.35,
    comma_drop_prob: float = 0.50,
    seed: int = 202604,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], dict[str, int]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    aug_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "eligible": 0, "protected": 0, "attempted": 0, "accepted": 0, "fallback": 0}
    )
    protected_by_slice: Counter[str] = Counter()

    for rec in records:
        lang = rec["lang"]
        st = aug_stats[lang]
        st["total"] += 1
        if is_comma_drop_protected(rec):
            st["protected"] += 1
            protected_by_slice[str(rec.get("slice") or "unknown")] += 1
            out.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})
            continue

        rate = zh_rate if lang == "zh" else default_rate
        has_commas = bool(_droppable_comma_positions(rec["text"], lang))
        if has_commas:
            st["eligible"] += 1
        if has_commas and rng.random() < rate:
            st["attempted"] += 1
            aug = drop_commas_record(rec, drop_prob=comma_drop_prob, rng=rng)
            if validate_any_record(aug):
                out.append(aug)
                st["accepted"] += 1
            else:
                out.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})
                st["fallback"] += 1
        else:
            out.append({**rec, "breaks": [dict(b) for b in rec["breaks"]]})

    return (
        out,
        {k: dict(v) for k, v in sorted(aug_stats.items())},
        dict(sorted(protected_by_slice.items())),
    )


def apply_v4_upsample(
    records: Sequence[dict[str, Any]],
    *,
    factor: float = 1.0,
    seed: int = 202604,
) -> list[dict[str, Any]]:
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError(f"--v4-upsample must be a finite float >= 1.0, got {factor!r}")
    if factor == 1.0:
        return list(records)

    base = list(records)
    v4_only = [r for r in base if r.get("dataset_source") == "v4"]
    if not v4_only:
        return base

    whole_extra = int(math.floor(factor)) - 1
    frac = factor - math.floor(factor)
    extras: list[dict[str, Any]] = []

    for copy_idx in range(1, whole_extra + 1):
        for r in v4_only:
            dup = dict(r)
            dup["id"] = f"{r['id']}__up{copy_idx}"
            dup["breaks"] = [dict(b) for b in r["breaks"]]
            extras.append(dup)

    if frac > 1e-9:
        rng = random.Random(seed)
        k = min(len(v4_only), int(round(len(v4_only) * frac)))
        sampled = rng.sample(v4_only, k=k) if k > 0 else []
        tag = f"up{whole_extra + 1}"
        for r in sampled:
            dup = dict(r)
            dup["id"] = f"{r['id']}__{tag}"
            dup["breaks"] = [dict(b) for b in r["breaks"]]
            extras.append(dup)

    return base + extras


def _collect_doc_and_text_sets(records: Sequence[dict[str, Any]]) -> tuple[set[str], set[str]]:
    docs: set[str] = set()
    texts: set[str] = set()
    for r in records:
        docs.update(canonical_doc_keys(r.get("doc_id"), r.get("source")))
        texts.update(normalized_text_keys(str(r.get("text") or "")))
    return docs, texts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare Phase 4 multilingual + mixed-text + modern-prose dataset (v4)."
    )
    parser.add_argument("--v1-train", type=Path, default=Path("data/teacher_b_1350.jsonl"))
    parser.add_argument("--v2-teacher", type=Path, default=Path("data/teacher_b_v2_5400.jsonl"))
    parser.add_argument("--v3-teacher", type=Path, default=Path("data/teacher_b_v3_6300.jsonl"))
    parser.add_argument("--v4-teacher", type=Path, default=Path("data/teacher_b_v4_3000.jsonl"))
    parser.add_argument(
        "--protected-holdouts",
        type=Path,
        nargs="+",
        default=[Path(p) for p in DEFAULT_HOLDOUTS],
    )
    parser.add_argument("--train-out", type=Path, default=Path("data/train_v4.jsonl"))
    parser.add_argument("--val-out", type=Path, default=Path("data/val_v4.jsonl"))
    parser.add_argument("--test-out", type=Path, default=Path("data/test_v4.jsonl"))
    parser.add_argument("--summary-out", type=Path, default=Path("outputs/dataset_v4_summary.json"))
    parser.add_argument("--max-pack-chars", type=int, default=1250)
    parser.add_argument("--min-pack-items", type=int, default=1)
    parser.add_argument("--max-pack-items", type=int, default=4)
    parser.add_argument("--single-item-prob", type=float, default=0.40)
    parser.add_argument("--comma-drop-rate", type=float, default=0.15)
    parser.add_argument("--zh-comma-drop-rate", type=float, default=0.35)
    parser.add_argument("--comma-drop-prob", type=float, default=0.50)
    parser.add_argument("--v4-upsample", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=202604)
    return parser


def run_pipeline(
    args: argparse.Namespace,
    *,
    stratum_quotas: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    if not math.isfinite(args.v4_upsample) or args.v4_upsample < 1.0:
        raise ValueError(f"--v4-upsample must be a finite float >= 1.0, got {args.v4_upsample!r}")

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    held_out_docs, held_out_texts, holdout_file_counts = load_holdout_guard(args.protected_holdouts)

    v4_rows = read_jsonl(args.v4_teacher)
    v4_clean, v4_filter_stats = filter_clean_records(
        v4_rows,
        dataset_source="v4",
        blocked_docs=held_out_docs,
        blocked_texts=held_out_texts,
        skip_derived=True,
    )

    eff_quotas = stratum_quotas if stratum_quotas is not None else DEFAULT_V4_STRATUM_QUOTAS
    v4_splits = stratified_split_v4_by_doc_id(
        v4_clean,
        stratum_quotas=eff_quotas,
        seed=args.seed,
    )
    val_v4 = v4_splits["val"]
    test_v4 = v4_splits["test"]
    v4_train_clean = v4_splits["train"]

    d_va4, t_va4 = _collect_doc_and_text_sets(val_v4)
    d_te4, t_te4 = _collect_doc_and_text_sets(test_v4)
    assert not (d_va4 & d_te4), "val_v4 / test_v4 doc_id overlap"
    assert not (t_va4 & t_te4), "val_v4 / test_v4 text overlap"

    all_blocked_docs = held_out_docs | d_va4 | d_te4
    all_blocked_texts = held_out_texts | t_va4 | t_te4

    v1_rows = read_jsonl(args.v1_train) if args.v1_train and args.v1_train.exists() else []
    v2_rows = read_jsonl(args.v2_teacher) if args.v2_teacher and args.v2_teacher.exists() else []
    v3_rows = read_jsonl(args.v3_teacher) if args.v3_teacher and args.v3_teacher.exists() else []

    v1_train_clean, v1_filter_stats = filter_clean_records(
        v1_rows,
        dataset_source="v1",
        blocked_docs=all_blocked_docs,
        blocked_texts=all_blocked_texts,
        skip_derived=True,
    )
    v2_train_clean, v2_filter_stats = filter_clean_records(
        v2_rows,
        dataset_source="v2",
        blocked_docs=all_blocked_docs,
        blocked_texts=all_blocked_texts,
        skip_derived=True,
    )
    v3_train_clean, v3_filter_stats = filter_clean_records(
        v3_rows,
        dataset_source="v3",
        blocked_docs=all_blocked_docs,
        blocked_texts=all_blocked_texts,
        skip_derived=True,
    )

    mono_raw: list[dict[str, Any]] = []
    seen_raw_texts: set[str] = set()
    for rec in v1_train_clean + v2_train_clean + v3_train_clean:
        nt = normalize_text(rec["text"])
        if nt in seen_raw_texts:
            continue
        seen_raw_texts.add(nt)
        mono_raw.append(rec)

    v4_train_dedup: list[dict[str, Any]] = []
    for rec in v4_train_clean:
        tkeys = normalized_text_keys(rec["text"])
        if tkeys & seen_raw_texts:
            continue
        seen_raw_texts.update(tkeys)
        v4_train_dedup.append(rec)

    combined_train_raw = mono_raw + v4_train_dedup
    packed_train = pack_records_by_lang_and_slice(
        combined_train_raw,
        max_chars=args.max_pack_chars,
        min_items=args.min_pack_items,
        max_items=args.max_pack_items,
        single_item_prob=args.single_item_prob,
        seed=args.seed,
    )

    train_combined: list[dict[str, Any]] = []
    seen_combined_texts: set[str] = set()
    for rec in combined_train_raw + packed_train:
        nt = normalize_text(rec["text"])
        if nt in seen_combined_texts or (normalized_text_keys(rec["text"]) & all_blocked_texts):
            continue
        seen_combined_texts.add(nt)
        train_combined.append(rec)

    train_v4_aug, aug_stats, protected_aug_counts = augment_comma_drop_v4(
        train_combined,
        default_rate=args.comma_drop_rate,
        zh_rate=args.zh_comma_drop_rate,
        comma_drop_prob=args.comma_drop_prob,
        seed=args.seed,
    )

    train_v4_valid = [r for r in train_v4_aug if validate_any_record(r)]
    train_v4 = apply_v4_upsample(train_v4_valid, factor=args.v4_upsample, seed=args.seed)

    d_tr_all, t_tr_all = _collect_doc_and_text_sets(train_v4)
    zero_leakage_checks = {
        "train_vs_all_holdouts_doc_overlap": len(d_tr_all & all_blocked_docs),
        "train_vs_all_holdouts_text_overlap": len(t_tr_all & all_blocked_texts),
        "val_vs_test_v4_doc_overlap": len(d_va4 & d_te4),
        "val_vs_test_v4_text_overlap": len(t_va4 & t_te4),
        "val_v4_vs_prior_holdouts_doc_overlap": len(d_va4 & held_out_docs),
        "val_v4_vs_prior_holdouts_text_overlap": len(t_va4 & held_out_texts),
        "test_v4_vs_prior_holdouts_doc_overlap": len(d_te4 & held_out_docs),
        "test_v4_vs_prior_holdouts_text_overlap": len(t_te4 & held_out_texts),
    }
    leak_count = sum(zero_leakage_checks.values())
    assert leak_count == 0, f"leakage detected: {zero_leakage_checks}"

    bad_counts = {
        split_name: sum(1 for r in ds if not validate_any_record(r))
        for split_name, ds in (("train_v4", train_v4), ("val_v4", val_v4), ("test_v4", test_v4))
    }
    assert all(v == 0 for v in bad_counts.values()), f"validation failures detected: {bad_counts}"

    invalid_langs = {
        split_name: sorted({r["lang"] for r in ds if r["lang"] not in SUPPORTED_LANGS})
        for split_name, ds in (("train_v4", train_v4), ("val_v4", val_v4), ("test_v4", test_v4))
    }
    assert all(not v for v in invalid_langs.values()), f"unsupported langs detected: {invalid_langs}"

    write_jsonl(args.train_out, train_v4)
    write_jsonl(args.val_out, val_v4)
    write_jsonl(args.test_out, test_v4)

    def _counts(ds: Sequence[dict[str, Any]], fn: Any) -> dict[str, int]:
        return dict(sorted(Counter(fn(r) for r in ds).items()))

    summary: dict[str, Any] = {
        "config": {
            "v1_train": str(args.v1_train),
            "v2_teacher": str(args.v2_teacher),
            "v3_teacher": str(args.v3_teacher),
            "v4_teacher": str(args.v4_teacher),
            "stratum_quotas": {k: {"val": v[0], "test": v[1]} for k, v in eff_quotas.items()},
            "max_pack_chars": args.max_pack_chars,
            "min_pack_items": args.min_pack_items,
            "max_pack_items": args.max_pack_items,
            "single_item_prob": args.single_item_prob,
            "comma_drop_rate": args.comma_drop_rate,
            "zh_comma_drop_rate": args.zh_comma_drop_rate,
            "comma_drop_prob": args.comma_drop_prob,
            "v4_upsample": args.v4_upsample,
            "seed": args.seed,
        },
        "protected_holdout_counts": holdout_file_counts,
        "protected_holdout_canon_docs": len(held_out_docs),
        "input_filter_stats": {
            "v1_train": v1_filter_stats,
            "v2_teacher": v2_filter_stats,
            "v3_teacher": v3_filter_stats,
            "v4_teacher": v4_filter_stats,
        },
        "v4_splits_raw": {k: len(v) for k, v in v4_splits.items()},
        "v4_splits_by_stratum": {
            split_name: _counts(ds, infer_v4_stratum)
            for split_name, ds in v4_splits.items()
        },
        "monolingual_base_raw_count": len(mono_raw),
        "v4_train_raw_count": len(v4_train_dedup),
        "combined_train_raw_count": len(combined_train_raw),
        "train_v4_count": len(train_v4),
        "val_v4_count": len(val_v4),
        "test_v4_count": len(test_v4),
        "distinct_canon_docs": {
            "train_v4": len({primary_canon_doc_id(r) for r in train_v4}),
            "val_v4": len({primary_canon_doc_id(r) for r in val_v4}),
            "test_v4": len({primary_canon_doc_id(r) for r in test_v4}),
        },
        "per_lang_counts": {
            "train_v4": _counts(train_v4, lambda r: r["lang"]),
            "val_v4": _counts(val_v4, lambda r: r["lang"]),
            "test_v4": _counts(test_v4, lambda r: r["lang"]),
        },
        "per_slice_counts": {
            "train_v4": _counts(train_v4, lambda r: str(r.get("slice") or "monolingual")),
            "val_v4": _counts(val_v4, lambda r: str(r.get("slice") or "unknown")),
            "test_v4": _counts(test_v4, lambda r: str(r.get("slice") or "unknown")),
        },
        "per_lang_pair_counts": {
            "train_v4": _counts(train_v4, lambda r: str(r.get("lang_pair") or r["lang"])),
            "val_v4": _counts(val_v4, lambda r: str(r.get("lang_pair") or r["lang"])),
            "test_v4": _counts(test_v4, lambda r: str(r.get("lang_pair") or r["lang"])),
        },
        "per_source_counts": {
            "train_v4": _counts(train_v4, infer_source_group),
            "val_v4": _counts(val_v4, infer_source_group),
            "test_v4": _counts(test_v4, infer_source_group),
        },
        "per_dataset_source_counts": {
            "train_v4": _counts(train_v4, lambda r: str(r.get("dataset_source") or "unknown")),
            "val_v4": _counts(val_v4, lambda r: str(r.get("dataset_source") or "unknown")),
            "test_v4": _counts(test_v4, lambda r: str(r.get("dataset_source") or "unknown")),
        },
        "comma_drop_augmentation_by_lang": aug_stats,
        "comma_drop_protected_by_slice": protected_aug_counts,
        "zero_leakage_checks": zero_leakage_checks,
        "leak_count": leak_count,
        "bad_counts": bad_counts,
        "train_v4_summary": summarize_dataset(train_v4)["overall"],
        "val_v4_summary": summarize_dataset(val_v4)["overall"],
        "test_v4_summary": summarize_dataset(test_v4)["overall"],
    }
    args.summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_pipeline(args)
    print(
        "DATASET_V4_READY:",
        json.dumps(
            {
                "train_v4": summary["train_v4_count"],
                "val_v4": summary["val_v4_count"],
                "test_v4": summary["test_v4_count"],
                "docs": summary["distinct_canon_docs"],
                "val_v4_slices": summary["per_slice_counts"]["val_v4"],
                "test_v4_slices": summary["per_slice_counts"]["test_v4"],
                "leak_count": summary["leak_count"],
                "bad_counts": summary["bad_counts"],
            },
            ensure_ascii=False,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
