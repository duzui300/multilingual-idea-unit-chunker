from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
import inspect
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
import time
from typing import Any
import unicodedata

SUPPORTED_LANGS: tuple[str, ...] = ("en", "es", "fr", "ja", "ko", "de", "zh", "it", "pt")
SPACED_LANGS: frozenset[str] = frozenset({"en", "es", "fr", "de", "it", "pt", "ko"})
ID2LABEL: dict[int, str] = {0: "O", 1: "B_L1", 2: "B_L2"}
LABEL2ID: dict[str, int] = {"O": 0, "B_L1": 1, "B_L2": 2}

CLOSING_PUNCT: frozenset[str] = frozenset(".,;:!?)]}»」』）。、，；：！？…》】〉〕”’")
UNAMBIGUOUS_OPENING_PUNCT: frozenset[str] = frozenset("([{«「『（《¡¿【〈〔“")
SENTENCE_END_PUNCT: frozenset[str] = frozenset(".!?。！？")
TRAILING_CLOSERS: frozenset[str] = frozenset(")]}»」』）”’\"'")
CLAUSE_END_PUNCT: frozenset[str] = frozenset(",.;:!?，。；：！？、")
AMBIGUOUS_QUOTES: frozenset[str] = frozenset({"\"", "'"})

DROPPABLE_COMMAS_SPACED: frozenset[str] = frozenset({","})
DROPPABLE_COMMAS_UNSPACED: frozenset[str] = frozenset({"，", "、"})

KNOWN_ABBREVS: frozenset[str] = frozenset(
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "sr.", "jr.",
        "vs.", "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "fig.", "no.",
    }
)
JA_BOUND_PARTICLES: frozenset[str] = frozenset("はがをにでとのへもや")
JA_CLAUSE_LEAD_BREAKS: frozenset[str] = frozenset("、。！？「『（")
ZH_BOUND_PARTICLES: frozenset[str] = frozenset("的了着过得地")
ZH_CONTENT_WORD_PREFIXES: tuple[str, ...] = (
    "的确", "了解", "地球", "地区", "地方", "地域", "地面", "地下", "地理", "地位", "地址",
    "地铁", "过程", "过去", "过度", "过滤", "过敏", "得到", "得以", "得出", "得分", "得知",
)
KO_BOUND_PARTICLES: frozenset[str] = frozenset(
    {"은", "는", "이", "가", "을", "를", "에", "에서", "의", "와", "과", "도", "만", "로", "으로", "부터", "까지"}
)
LANG_ORPHAN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "with", "from", "as",
        "into", "onto", "upon", "and", "or", "but", "nor", "so", "yet", "that", "which",
        "who", "whom", "whose", "although", "though", "because", "while", "whereas", "if",
        "unless", "until", "since", "whether", "than",
    }),
    "es": frozenset({
        "el", "la", "los", "las", "un", "una", "unos", "unas", "al", "del", "de", "en", "a",
        "con", "por", "para", "sin", "sobre", "entre", "hacia", "hasta", "desde", "y", "e",
        "o", "u", "pero", "sino", "que", "aunque", "porque", "mientras", "si", "como",
    }),
    "fr": frozenset({
        "le", "la", "les", "un", "une", "des", "du", "au", "aux", "de", "d", "à", "en",
        "dans", "sur", "sous", "par", "pour", "avec", "sans", "chez", "vers", "entre", "et",
        "ou", "mais", "donc", "or", "ni", "car", "que", "qui", "dont", "quoique", "puisque",
        "si", "comme",
    }),
    "de": frozenset({
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
        "eines", "in", "im", "an", "am", "auf", "aus", "bei", "beim", "mit", "nach", "seit",
        "von", "vom", "zu", "zum", "zur", "für", "über", "unter", "vor", "durch", "gegen",
        "ohne", "um", "und", "oder", "aber", "denn", "sondern", "dass", "weil", "obwohl",
        "während", "wenn", "als", "ob",
    }),
    "it": frozenset({
        "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "del", "dello", "della",
        "dei", "degli", "delle", "al", "allo", "alla", "ai", "agli", "alle", "dal", "dallo",
        "dalla", "nel", "nello", "nella", "sul", "sullo", "sulla", "di", "a", "da", "in",
        "con", "su", "per", "tra", "fra", "e", "ed", "o", "ma", "che", "cui", "sebbene",
        "benché", "perché", "mentre", "se", "come",
    }),
    "pt": frozenset({
        "o", "a", "os", "as", "um", "uma", "uns", "umas", "do", "da", "dos", "das", "no",
        "na", "nos", "nas", "ao", "à", "aos", "às", "pelo", "pela", "de", "em", "por",
        "para", "com", "sem", "sobre", "entre", "até", "desde", "e", "ou", "mas", "porém",
        "que", "embora", "porque", "enquanto", "se", "como",
    }),
}
LANG_DANGLING_ARTICLES: dict[str, frozenset[str]] = {
    "en": frozenset({"a", "an", "the"}),
    "es": frozenset({"el", "la", "los", "las", "un", "una", "del", "al"}),
    "fr": frozenset({"le", "la", "les", "un", "une", "des", "du", "au", "aux"}),
    "de": frozenset({"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines"}),
    "it": frozenset({"il", "lo", "la", "gli", "un", "uno", "una"}),
    "pt": frozenset({"o", "a", "os", "as", "um", "uma", "do", "da", "no", "na"}),
}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _trimmed_span(text: str, start: int, end: int) -> tuple[int, int]:
    n = len(text)
    ts = max(0, min(start, n))
    te = max(ts, min(end, n))
    while ts < te and text[ts].isspace():
        ts += 1
    while te > ts and text[te - 1].isspace():
        te -= 1
    return ts, te


def _rewind_fused_opening_punct(text: str, ts: int, te: int) -> int:
    """Rewind a token end that lands after fused opening punctuation back to internal closing punct."""
    idx = te
    if not _is_stranded_opening_punct(text, idx):
        return idx
    k = idx
    while k > ts and (text[k - 1].isspace() or _is_stranded_opening_punct(text, k)):
        k -= 1
    if k > ts and (text[k - 1] in CLOSING_PUNCT or _is_closing_quote_at(text, k - 1)):
        return k
    return idx


def align_char_breaks_to_tokens(
    text: str,
    offsets: Sequence[tuple[int, int]],
    breaks: Sequence[dict[str, int]],
    special_tokens_mask: Sequence[int] | None = None,
    *,
    straddle_policy: str = "label",
) -> list[int]:
    if straddle_policy not in ("label", "ignore"):
        raise ValueError(f"unsupported straddle_policy: {straddle_policy!r}")

    labels: list[int] = []
    trimmed_tokens: list[tuple[int, int, int]] = []
    for tok_idx, (s, e) in enumerate(offsets):
        is_special = (s == 0 and e == 0) or (
            special_tokens_mask is not None and bool(special_tokens_mask[tok_idx])
        )
        if is_special:
            labels.append(-100)
            continue
        labels.append(0)
        ts, te = _trimmed_span(text, s, e)
        if ts < te:
            trimmed_tokens.append((tok_idx, ts, te))

    if not trimmed_tokens or not breaks:
        return labels

    text_len = len(text)
    exact_levels: dict[int, int] = {}
    straddle_levels: dict[int, int] = {}
    for b in breaks:
        c = min(int(b["char_idx"]), text_len)
        level = int(b["level"])
        while c > 0 and text[c - 1].isspace():
            c -= 1
        if c <= 0:
            continue
        exact_tok: int | None = None
        straddle_tok: int | None = None
        for tok_idx, ts, te in trimmed_tokens:
            if te == c:
                exact_tok = tok_idx
            elif ts < c < te:
                straddle_tok = tok_idx
        if exact_tok is not None:
            exact_levels[exact_tok] = max(exact_levels.get(exact_tok, 0), level)
        elif straddle_tok is not None:
            straddle_levels[straddle_tok] = max(straddle_levels.get(straddle_tok, 0), level)

    if straddle_policy == "ignore":
        # Mask straddle-only tokens without erasing valid exact supervision on collision tokens.
        for tok_idx in straddle_levels:
            if tok_idx not in exact_levels:
                labels[tok_idx] = -100
    else:
        for tok_idx, level in straddle_levels.items():
            labels[tok_idx] = max(labels[tok_idx], level)

    for tok_idx, level in exact_levels.items():
        labels[tok_idx] = max(labels[tok_idx], level)

    return labels


def compute_windows(
    num_tokens: int,
    window: int = 512,
    stride: int = 256,
    margin: int = 64,
) -> list[tuple[int, int, int, int]]:
    if num_tokens <= 0:
        return []
    if num_tokens <= window:
        return [(0, num_tokens, 0, num_tokens)]
    effective_margin = min(margin, max(0, (window - 1) // 2))
    effective_stride = min(stride, max(1, window - 2 * effective_margin))

    raw_windows: list[tuple[int, int]] = []
    pos = 0
    while True:
        end = min(pos + window, num_tokens)
        start = max(0, end - window)
        if not raw_windows or raw_windows[-1] != (start, end):
            raw_windows.append((start, end))
        if end >= num_tokens:
            break
        pos += effective_stride

    specs: list[tuple[int, int, int, int]] = []
    n_win = len(raw_windows)
    for i, (win_start, win_end) in enumerate(raw_windows):
        trust_start = 0 if i == 0 else (win_start + raw_windows[i - 1][1]) // 2
        trust_end = num_tokens if i == n_win - 1 else (raw_windows[i + 1][0] + win_end) // 2
        specs.append((win_start, win_end, trust_start, trust_end))
    return specs


def _is_closing_quote_at(text: str, idx: int) -> bool:
    n = len(text)
    if idx >= n or text[idx] not in AMBIGUOUS_QUOTES:
        return False
    if idx == 0 or text[idx - 1].isspace():
        return False
    nxt = idx + 1
    return nxt >= n or text[nxt].isspace() or text[nxt] in CLOSING_PUNCT or text[nxt] in AMBIGUOUS_QUOTES


def _advance_past_closing_punct(text: str, idx: int) -> int:
    n = len(text)
    cur = idx
    while cur < n:
        if text[cur] in CLOSING_PUNCT or _is_closing_quote_at(text, cur):
            cur += 1
        else:
            break
    return cur


def _is_stranded_opening_punct(text: str, idx: int) -> bool:
    if idx <= 0:
        return True
    prev_char = text[idx - 1]
    if prev_char in UNAMBIGUOUS_OPENING_PUNCT:
        return True
    return prev_char in AMBIGUOUS_QUOTES and (idx == 1 or text[idx - 2].isspace())


def decode_token_predictions_to_breaks(
    text: str,
    offsets: Sequence[tuple[int, int]],
    labels: Sequence[int],
    lang: str,
    special_tokens_mask: Sequence[int] | None = None,
) -> list[dict[str, int]]:
    text_len = len(text)
    if text_len == 0:
        return []
    is_spaced = lang in SPACED_LANGS
    by_char_idx: dict[int, int] = {}

    for tok_idx, ((s, e), label) in enumerate(zip(offsets, labels)):
        if label not in (1, 2):
            continue
        is_special = (s == 0 and e == 0) or (
            special_tokens_mask is not None and bool(special_tokens_mask[tok_idx])
        )
        if is_special:
            continue
        ts, te = _trimmed_span(text, s, e)
        if ts >= te:
            continue

        idx = _rewind_fused_opening_punct(text, ts, te)
        next_non_space = idx
        while next_non_space < text_len and text[next_non_space].isspace():
            next_non_space += 1

        if idx < text_len and (text[idx] in CLOSING_PUNCT or _is_closing_quote_at(text, idx)):
            idx = _advance_past_closing_punct(text, idx)
        elif next_non_space < text_len and text[next_non_space] in CLOSING_PUNCT:
            idx = _advance_past_closing_punct(text, next_non_space)

        while idx > 0 and text[idx - 1].isspace():
            idx -= 1
        if idx <= 0 or idx >= text_len:
            continue
        if is_spaced and not text[idx].isspace():
            continue
        if _is_stranded_opening_punct(text, idx):
            continue
        if label > by_char_idx.get(idx, 0):
            by_char_idx[idx] = int(label)

    items = [
        [idx, 2 if (by_char_idx[idx] == 1 and _is_sentence_terminal(text, idx)) else by_char_idx[idx]]
        for idx in sorted(by_char_idx)
    ]
    return _apply_argmax_post_guards(text, items, lang)


def _apply_argmax_post_guards(
    text: str,
    items: list[list[int]],
    lang: str,
) -> list[dict[str, int]]:
    text_len = len(text)
    if not items or text_len == 0:
        return []

    orphans = LANG_ORPHAN_STOPWORDS.get(lang, frozenset())
    articles = LANG_DANGLING_ARTICLES.get(lang, frozenset())
    is_eu_spaced = lang in SPACED_LANGS and lang != "ko"

    while items:
        boundaries = [0, *(x[0] for x in items), text_len]
        num_chunks = len(boundaries) - 1
        drop_idx: int | None = None
        prev_stripped = ""

        for seg_i in range(num_chunks):
            stripped = text[boundaries[seg_i] : boundaries[seg_i + 1]].strip()
            is_final = seg_i == num_chunks - 1

            if not stripped or _is_punct_only(stripped):
                if seg_i == 0:
                    drop_idx = 0
                elif is_final:
                    drop_idx = seg_i - 1
                elif items[seg_i - 1][1] > items[seg_i][1]:
                    drop_idx = seg_i
                else:
                    drop_idx = seg_i - 1
                break

            if is_eu_spaced:
                words = stripped.split()
                if len(words) == 1 and _strip_edge_punct(words[0]).lower() in orphans:
                    if seg_i == 0:
                        drop_idx = 0
                    elif is_final:
                        drop_idx = seg_i - 1
                    elif items[seg_i][1] > items[seg_i - 1][1]:
                        drop_idx = seg_i - 1
                    else:
                        drop_idx = seg_i
                    break
                if not is_final and stripped[-1] not in CLAUSE_END_PUNCT:
                    if _strip_edge_punct(words[-1]).lower() in articles:
                        drop_idx = seg_i
                        break
            elif lang == "ko":
                words = stripped.split()
                if len(words) == 1 and _strip_edge_punct(words[0]) in KO_BOUND_PARTICLES:
                    drop_idx = seg_i - 1 if seg_i > 0 else 0
                    break
            elif lang == "ja" and seg_i > 0:
                first_ch = stripped[0]
                prev_last = prev_stripped[-1] if prev_stripped else ""
                if (
                    (len(stripped) == 1 and first_ch in JA_BOUND_PARTICLES)
                    or first_ch == "を"
                    or (
                        first_ch in JA_BOUND_PARTICLES
                        and prev_last not in JA_CLAUSE_LEAD_BREAKS
                        and prev_last not in JA_BOUND_PARTICLES
                    )
                ):
                    drop_idx = seg_i - 1
                    break
            elif lang == "zh" and seg_i > 0:
                first_ch = stripped[0]
                if (len(stripped) == 1 and first_ch in ZH_BOUND_PARTICLES) or (
                    first_ch in ZH_BOUND_PARTICLES
                    and not stripped.startswith(ZH_CONTENT_WORD_PREFIXES)
                ):
                    drop_idx = seg_i - 1
                    break

            prev_stripped = stripped

        if drop_idx is None:
            break
        items.pop(drop_idx)

    return [{"char_idx": idx, "level": lvl} for idx, lvl in items]


def iter_chunks(text: str, breaks: Sequence[dict[str, int]]) -> list[tuple[int, int, str, int]]:
    n = len(text)
    if n == 0:
        return []
    ordered = sorted(((int(b["char_idx"]), int(b["level"])) for b in breaks), key=lambda x: x[0])
    spans: list[tuple[int, int, str, int]] = []
    seg_start = 0
    for idx, level in ordered:
        s, e = seg_start, idx
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s < e:
            spans.append((s, e, text[s:e], level))
        seg_start = idx
    s, e = seg_start, n
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if s < e:
        spans.append((s, e, text[s:e], 0))
    return spans


def _strip_edge_punct(token: str) -> str:
    start = 0
    end = len(token)
    while start < end and unicodedata.category(token[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(token[end - 1]).startswith("P"):
        end -= 1
    return token[start:end]


def _is_punct_only(text: str) -> bool:
    has_non_space = False
    for ch in text:
        if ch.isspace():
            continue
        has_non_space = True
        if not unicodedata.category(ch).startswith("P"):
            return False
    return has_non_space


def _is_sentence_terminal(text: str, idx: int) -> bool:
    k = idx - 1
    while k >= 0 and text[k] in TRAILING_CLOSERS:
        k -= 1
    if k < 0 or text[k] not in SENTENCE_END_PUNCT:
        return False
    if text[k] == ".":
        token_start = k
        while token_start > 0 and not text[token_start - 1].isspace():
            token_start -= 1
        token = text[token_start : k + 1].lstrip("([{\"'«“").lower()
        if token in KNOWN_ABBREVS:
            return False
    return True


def check_hard_violations(text: str, breaks: Sequence[dict[str, int]], lang: str) -> list[str]:
    failures: list[str] = []
    text_len = len(text)
    parsed = [(int(b["char_idx"]), int(b["level"])) for b in breaks]

    if not parsed:
        if text_len >= 40 or (lang in SPACED_LANGS and len(text.split()) >= 10):
            failures.append("ZERO_BREAKS_LONG_TEXT")

    for idx, level in parsed:
        if idx <= 0 or idx >= text_len:
            failures.append("OUT_OF_BOUNDS")
            continue
        prev_char = text[idx - 1]
        next_char = text[idx]
        if prev_char.isspace():
            failures.append("NON_CANONICAL_WHITESPACE")
        next_ns = idx
        while next_ns < text_len and text[next_ns].isspace():
            next_ns += 1
        if next_ns < text_len and text[next_ns] in CLOSING_PUNCT:
            failures.append("DETACHED_CLOSING_PUNCT")
        elif lang in SPACED_LANGS and not next_char.isspace():
            failures.append("MID_WORD_SPLIT")
        if prev_char in UNAMBIGUOUS_OPENING_PUNCT or (
            prev_char == '"' and (idx == 1 or text[idx - 2].isspace())
        ):
            failures.append("STRANDED_OPENING_PUNCT")
        if level == 1 and _is_sentence_terminal(text, idx):
            failures.append("SENTENCE_END_LEVEL_1")

    boundaries = [0, *(idx for idx, _ in parsed), text_len]
    orphans = LANG_ORPHAN_STOPWORDS.get(lang, frozenset())
    articles = LANG_DANGLING_ARTICLES.get(lang, frozenset())
    prev_stripped = ""
    num_chunks = len(boundaries) - 1
    for seg_i in range(num_chunks):
        stripped = text[boundaries[seg_i] : boundaries[seg_i + 1]].strip()
        if not stripped:
            failures.append("EMPTY_CHUNK")
            prev_stripped = ""
            continue
        if _is_punct_only(stripped):
            failures.append("PUNCT_ONLY_CHUNK")
            prev_stripped = stripped
            continue
        is_final = seg_i == num_chunks - 1
        if lang in SPACED_LANGS and lang != "ko":
            words = stripped.split()
            if len(words) == 1 and _strip_edge_punct(words[0]).lower() in orphans:
                failures.append("ORPHAN_FUNCTION_WORD")
            if not is_final and stripped[-1] not in CLAUSE_END_PUNCT:
                if _strip_edge_punct(words[-1]).lower() in articles:
                    failures.append("DANGLING_ARTICLE")
        elif lang == "ko":
            words = stripped.split()
            if len(words) == 1 and _strip_edge_punct(words[0]) in KO_BOUND_PARTICLES:
                failures.append("ORPHAN_BOUND_PARTICLE")
        elif lang == "ja" and seg_i > 0:
            first_ch = stripped[0]
            if (len(stripped) == 1 and first_ch in JA_BOUND_PARTICLES) or first_ch == "を":
                failures.append("ORPHAN_BOUND_PARTICLE")
            elif first_ch in JA_BOUND_PARTICLES:
                prev_last = prev_stripped[-1] if prev_stripped else ""
                if prev_last not in JA_CLAUSE_LEAD_BREAKS and prev_last not in JA_BOUND_PARTICLES:
                    failures.append("ORPHAN_BOUND_PARTICLE")
        elif lang == "zh" and seg_i > 0:
            first_ch = stripped[0]
            if len(stripped) == 1 and first_ch in ZH_BOUND_PARTICLES:
                failures.append("ORPHAN_BOUND_PARTICLE")
            elif first_ch in ZH_BOUND_PARTICLES and not stripped.startswith(ZH_CONTENT_WORD_PREFIXES):
                failures.append("ORPHAN_BOUND_PARTICLE")
        prev_stripped = stripped

    return failures


def strip_all_non_numeric_commas(record: dict[str, Any]) -> tuple[dict[str, Any], int]:
    text = record["text"]
    lang = record["lang"]
    targets = DROPPABLE_COMMAS_SPACED if lang in SPACED_LANGS else DROPPABLE_COMMAS_UNSPACED
    n = len(text)
    removed_set: set[int] = set()
    for i, ch in enumerate(text):
        if ch not in targets:
            continue
        if ch == "," and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
            continue
        removed_set.add(i)

    if not removed_set:
        return {**record, "breaks": [dict(b) for b in record["breaks"]]}, 0

    new_chars: list[str] = []
    index_map = [0] * (n + 1)
    shift = 0
    for i, ch in enumerate(text):
        index_map[i] = i - shift
        if i in removed_set:
            shift += 1
        else:
            new_chars.append(ch)
    index_map[n] = n - shift
    new_text = "".join(new_chars)

    new_breaks: list[dict[str, int]] = []
    seen: set[int] = set()
    for b in record["breaks"]:
        mapped = index_map[int(b["char_idx"])]
        while mapped > 0 and new_text[mapped - 1].isspace():
            mapped -= 1
        if 0 < mapped < len(new_text) and mapped not in seen:
            seen.add(mapped)
            new_breaks.append({"char_idx": mapped, "level": int(b["level"])})

    out = dict(record)
    out["text"] = new_text
    out["breaks"] = new_breaks
    return out, len(removed_set)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    if tp == 0 and fp == 0 and fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _percentile(values: Sequence[float | int], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(float(ordered[lo]), 4)
    return round(float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)), 4)


def _length_stats(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    return {
        "mean": round(sum(values) / len(values), 3),
        "median": round(float(median(values)), 3),
        "p95": round(_percentile(values, 0.95), 3),
    }


def evaluate_predictions(
    records: Sequence[dict[str, Any]],
    pred_breaks_list: Sequence[list[dict[str, int]]],
) -> dict[str, Any]:
    def _empty_bucket() -> dict[str, Any]:
        return {
            "count": 0,
            "unlab": [0, 0, 0],
            "exact": [0, 0, 0],
            "l1": [0, 0, 0],
            "l2": [0, 0, 0],
            "violations_records": 0,
            "violation_counts": defaultdict(int),
            "chunk_chars": [],
            "chunk_words": [],
        }

    overall = _empty_bucket()
    by_lang: dict[str, dict[str, Any]] = defaultdict(_empty_bucket)

    for rec, pred_breaks in zip(records, pred_breaks_list):
        lang = rec["lang"]
        text = rec["text"]
        gold_breaks = rec["breaks"]

        g_u = {int(b["char_idx"]) for b in gold_breaks}
        p_u = {int(b["char_idx"]) for b in pred_breaks}
        g_e = {(int(b["char_idx"]), int(b["level"])) for b in gold_breaks}
        p_e = {(int(b["char_idx"]), int(b["level"])) for b in pred_breaks}
        g_l1 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 1}
        p_l1 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 1}
        g_l2 = {int(b["char_idx"]) for b in gold_breaks if int(b["level"]) == 2}
        p_l2 = {int(b["char_idx"]) for b in pred_breaks if int(b["level"]) == 2}

        counts = {
            "unlab": (len(g_u & p_u), len(p_u - g_u), len(g_u - p_u)),
            "exact": (len(g_e & p_e), len(p_e - g_e), len(g_e - p_e)),
            "l1": (len(g_l1 & p_l1), len(p_l1 - g_l1), len(g_l1 - p_l1)),
            "l2": (len(g_l2 & p_l2), len(p_l2 - g_l2), len(g_l2 - p_l2)),
        }
        viols = check_hard_violations(text, pred_breaks, lang)
        chunks = iter_chunks(text, pred_breaks)
        c_chars = [len(ct) for _, _, ct, _ in chunks]
        c_words = [len(ct.split()) for _, _, ct, _ in chunks]

        for bucket in (overall, by_lang[lang]):
            bucket["count"] += 1
            for key, (tp, fp, fn) in counts.items():
                bucket[key][0] += tp
                bucket[key][1] += fp
                bucket[key][2] += fn
            if viols:
                bucket["violations_records"] += 1
                for code in set(viols):
                    bucket["violation_counts"][code] += 1
            bucket["chunk_chars"].extend(c_chars)
            bucket["chunk_words"].extend(c_words)

    def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
        unlab = _prf(*bucket["unlab"])
        exact = _prf(*bucket["exact"])
        l1 = _prf(*bucket["l1"])
        l2 = _prf(*bucket["l2"])
        macro_f1 = round((float(l1["f1"]) + float(l2["f1"])) / 2.0, 6)
        n = bucket["count"]
        return {
            "count": n,
            "unlabeled": unlab,
            "exact": exact,
            "level_1": l1,
            "level_2": l2,
            "macro_f1": macro_f1,
            "hard_violation_rate": round(bucket["violations_records"] / n, 6) if n else 0.0,
            "violation_breakdown": dict(sorted(bucket["violation_counts"].items())),
            "chunk_len_chars": _length_stats(bucket["chunk_chars"]),
            "chunk_len_words": _length_stats(bucket["chunk_words"]),
        }

    return {
        "overall": _finalize(overall),
        "per_lang": {lang: _finalize(by_lang[lang]) for lang in sorted(by_lang)},
    }


def decode_from_logits(
    records: Sequence[dict[str, Any]],
    logits_and_offsets: Sequence[tuple[Any, list[tuple[int, int]]]],
    label_biases: Sequence[float] = (0.0, 0.0, 0.0),
) -> list[list[dict[str, int]]]:
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    b0, b1, b2 = float(label_biases[0]), float(label_biases[1]), float(label_biases[2])
    bias_arr = np.asarray(label_biases, dtype=np.float32) if np is not None else None
    decoded: list[list[dict[str, int]]] = []
    for rec, (logits, offsets) in zip(records, logits_and_offsets):
        if len(offsets) == 0:
            decoded.append([])
            continue
        if np is not None and not isinstance(logits, (list, tuple)):
            pred_ids = np.argmax(logits + bias_arr, axis=-1).tolist()
        else:
            pred_ids = []
            for row in logits:
                v0 = float(row[0]) + b0
                v1 = float(row[1]) + b1
                v2 = float(row[2]) + b2
                if v1 >= v0 and v1 >= v2:
                    pred_ids.append(1)
                elif v2 >= v0 and v2 >= v1:
                    pred_ids.append(2)
                else:
                    pred_ids.append(0)
        decoded.append(
            decode_token_predictions_to_breaks(rec["text"], offsets, pred_ids, rec["lang"])
        )
    return decoded


def tune_label_biases(
    records: Sequence[dict[str, Any]],
    logits_and_offsets: Sequence[tuple[Any, list[tuple[int, int]]]],
    *,
    min_b2: float = -0.6,
) -> dict[str, Any]:
    raw_preds = decode_from_logits(records, logits_and_offsets, (0.0, 0.0, 0.0))
    raw_eval = evaluate_predictions(records, raw_preds)
    raw_macro = float(raw_eval["overall"]["macro_f1"])
    raw_l2_recall = float(raw_eval["overall"]["level_2"]["recall"])

    best_biases = [0.0, 0.0, 0.0]
    best_macro = raw_macro
    best_l2_recall = raw_l2_recall

    coarse_b1 = [round(-1.5 + 0.25 * k, 4) for k in range(13)]
    coarse_b2_set = {round(b, 4) for b in coarse_b1 if b >= min_b2 - 1e-9}
    coarse_b2_set.add(round(float(min_b2), 4))
    coarse_b2 = sorted(coarse_b2_set)

    for b1 in coarse_b1:
        for b2 in coarse_b2:
            preds = decode_from_logits(records, logits_and_offsets, (0.0, b1, b2))
            ev = evaluate_predictions(records, preds)["overall"]
            macro = float(ev["macro_f1"])
            if macro > best_macro + 1e-6:
                best_macro = macro
                best_biases = [0.0, b1, b2]
                best_l2_recall = float(ev["level_2"]["recall"])

    center_b1, center_b2 = best_biases[1], best_biases[2]
    fine_b1 = [round(center_b1 + 0.05 * k, 4) for k in range(-4, 5)]
    fine_b2 = sorted(
        {
            round(max(float(min_b2), center_b2 + 0.05 * k), 4)
            for k in range(-4, 5)
        }
    )
    for b1 in fine_b1:
        for b2 in fine_b2:
            preds = decode_from_logits(records, logits_and_offsets, (0.0, b1, b2))
            ev = evaluate_predictions(records, preds)["overall"]
            macro = float(ev["macro_f1"])
            if macro > best_macro + 1e-6:
                best_macro = macro
                best_biases = [0.0, b1, b2]
                best_l2_recall = float(ev["level_2"]["recall"])

    return {
        "label_biases": best_biases,
        "temperature": 1.0,
        "min_b2_guard": round(float(min_b2), 4),
        "val_macro_f1_raw": raw_macro,
        "val_macro_f1_tuned": best_macro,
        "val_macro_f1_gain": round(best_macro - raw_macro, 6),
        "val_level_2_recall_raw": raw_l2_recall,
        "val_level_2_recall_tuned": best_l2_recall,
    }


def _evaluate_dp_from_logits(
    records: Sequence[dict[str, Any]],
    logits_and_offsets: Sequence[tuple[Any, list[tuple[int, int]]]],
) -> dict[str, Any]:
    import numpy as np

    src_dir = Path(__file__).resolve().parents[1] / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from chunker.inference import decode_probs_to_breaks_dp

    probs_per_rec: list[list[tuple[float, float, float]]] = []
    for _, (logits, offsets) in zip(records, logits_and_offsets):
        if len(offsets) == 0:
            probs_per_rec.append([])
            continue
        arr = np.asarray(logits, dtype=np.float32)
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        probs_per_rec.append([(float(r[0]), float(r[1]), float(r[2])) for r in probs.tolist()])

    results: dict[str, Any] = {}
    for gran in ("short", "standard", "long"):
        preds = [
            decode_probs_to_breaks_dp(rec["text"], offsets, probs, rec["lang"], gran)
            for rec, (_, offsets), probs in zip(records, logits_and_offsets, probs_per_rec)
        ]
        results[gran] = evaluate_predictions(records, preds)
    return results


def _detect_precision(device: Any) -> dict[str, Any]:
    import torch

    if device.type != "cuda":
        return {"mode": "fp32", "amp_dtype": None, "use_scaler": False, "sm_major": 0, "sm_minor": 0}
    major, minor = torch.cuda.get_device_capability(device)
    bf16_ok = bool(major >= 8 and torch.cuda.is_bf16_supported())
    if bf16_ok:
        return {
            "mode": "bf16",
            "amp_dtype": torch.bfloat16,
            "use_scaler": False,
            "sm_major": major,
            "sm_minor": minor,
        }
    return {
        "mode": "fp16",
        "amp_dtype": torch.float16,
        "use_scaler": True,
        "sm_major": major,
        "sm_minor": minor,
    }


def _seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model(model_name_or_path: str, *, force_eager: bool) -> Any:
    from transformers import AutoConfig, AutoModelForTokenClassification

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if hasattr(config, "reference_compile") and (force_eager or sys.platform == "win32"):
        config.reference_compile = False

    load_kwargs: dict[str, Any] = {"config": config, "use_kernels": False}
    if force_eager:
        load_kwargs["attn_implementation"] = "eager"
    try:
        return AutoModelForTokenClassification.from_pretrained(model_name_or_path, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        try:
            return AutoModelForTokenClassification.from_pretrained(model_name_or_path, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            return AutoModelForTokenClassification.from_pretrained(model_name_or_path, **load_kwargs)


def _build_train_dataset(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    *,
    straddle_policy: str = "label",
) -> list[dict[str, list[int]]]:
    items: list[dict[str, list[int]]] = []
    for rec in records:
        enc = tokenizer(
            rec["text"],
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            max_length=max_length,
        )
        offsets = [tuple(pair) for pair in enc["offset_mapping"]]
        spec_mask = [int(x) for x in enc["special_tokens_mask"]]
        labels = align_char_breaks_to_tokens(
            rec["text"],
            offsets,
            rec["breaks"],
            special_tokens_mask=spec_mask,
            straddle_policy=straddle_policy,
        )
        items.append(
            {
                "input_ids": [int(x) for x in enc["input_ids"]],
                "attention_mask": [int(x) for x in enc["attention_mask"]],
                "labels": labels,
            }
        )
    return items


def compute_steps_per_epoch(
    num_records: int,
    batch_size: int,
    grad_accum: int,
    *,
    drop_last_group: bool = False,
) -> int:
    if num_records <= 0 or batch_size <= 0 or grad_accum <= 0:
        return 0
    eff_batch = batch_size * grad_accum
    if drop_last_group and num_records >= eff_batch:
        return num_records // eff_batch
    num_batches = math.ceil(num_records / batch_size)
    return max(1, math.ceil(num_batches / grad_accum))


def iter_accumulation_groups(
    batches: Iterable[Any],
    grad_accum: int,
    *,
    drop_last_group: bool = False,
    expected_batch_size: int | None = None,
) -> Iterator[list[Any]]:
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    yielded_any = False
    current: list[Any] = []
    for batch in batches:
        current.append(batch)
        if len(current) == grad_accum:
            is_short_batch = (
                drop_last_group
                and expected_batch_size is not None
                and any(len(b["labels"]) < expected_batch_size for b in current)
            )
            if is_short_batch and yielded_any:
                current = []
                break
            yield current
            yielded_any = True
            current = []
    if current and (not drop_last_group or not yielded_any):
        yield current


def compute_group_weight_mass(
    group_labels: Sequence[Any],
    weights_tensor: Any,
) -> Any:
    import torch

    total = torch.zeros((), dtype=torch.float32, device=weights_tensor.device)
    for lbls in group_labels:
        flat = lbls.reshape(-1)
        valid = flat[flat != -100]
        if valid.numel() > 0:
            total = total + weights_tensor[valid.to(weights_tensor.device)].sum()
    return total


def _validate_kd_args(kd_alpha: float, kd_temp: float) -> None:
    if not math.isfinite(kd_alpha) or not (0.0 < kd_alpha <= 1.0):
        raise ValueError(f"--kd-alpha must be in (0.0, 1.0], got {kd_alpha!r}")
    if not math.isfinite(kd_temp) or kd_temp <= 0.0:
        raise ValueError(f"--kd-temp must be > 0.0, got {kd_temp!r}")


def validate_kd_teacher_compatibility(
    student_model: Any,
    teacher_model: Any,
    *,
    student_tokenizer: Any | None = None,
    teacher_tokenizer: Any | None = None,
) -> None:
    student_cfg = getattr(student_model, "config", None)
    teacher_cfg = getattr(teacher_model, "config", None)
    student_vocab = getattr(student_cfg, "vocab_size", None)
    teacher_vocab = getattr(teacher_cfg, "vocab_size", None)
    if student_vocab is None or teacher_vocab is None:
        raise ValueError(
            f"KD teacher vocab_size ({teacher_vocab}) or student vocab_size ({student_vocab}) is missing."
        )
    if student_tokenizer is not None and teacher_tokenizer is not None:
        if teacher_tokenizer.get_vocab() != student_tokenizer.get_vocab():
            raise ValueError(
                "KD teacher tokenizer vocabulary does not match student tokenizer; same tokenizer is required."
            )
        tok_len = len(student_tokenizer)
        if int(teacher_vocab) < tok_len or int(student_vocab) < tok_len:
            raise ValueError(
                f"KD embedding table smaller than tokenizer size ({tok_len}): "
                f"teacher={teacher_vocab}, student={student_vocab}"
            )
    elif int(teacher_vocab) != int(student_vocab):
        raise ValueError(
            f"KD teacher vocab_size ({teacher_vocab}) != student vocab_size ({student_vocab}); "
            "same tokenizer is required."
        )
    teacher_num_labels = getattr(teacher_cfg, "num_labels", None)
    if teacher_num_labels is None or int(teacher_num_labels) != 3:
        raise ValueError(f"KD teacher num_labels must be 3, got {teacher_num_labels!r}")


def _load_kd_teacher(
    teacher_dir: str,
    student_model: Any,
    *,
    force_eager: bool,
    device: Any,
    student_tokenizer: Any | None = None,
) -> Any:
    from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

    config = AutoConfig.from_pretrained(teacher_dir)
    if hasattr(config, "reference_compile") and (force_eager or sys.platform == "win32"):
        config.reference_compile = False

    load_kwargs: dict[str, Any] = {"config": config, "use_kernels": False}
    if force_eager:
        load_kwargs["attn_implementation"] = "eager"
    try:
        teacher = AutoModelForTokenClassification.from_pretrained(teacher_dir, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        try:
            teacher = AutoModelForTokenClassification.from_pretrained(teacher_dir, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            teacher = AutoModelForTokenClassification.from_pretrained(teacher_dir, **load_kwargs)

    teacher_tokenizer = None
    if student_tokenizer is not None:
        try:
            teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_dir, use_fast=True)
        except Exception:
            teacher_tokenizer = None

    validate_kd_teacher_compatibility(
        student_model,
        teacher,
        student_tokenizer=student_tokenizer,
        teacher_tokenizer=teacher_tokenizer,
    )
    teacher._kd_compat_verified = True
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher.to(device)


def run_accumulation_group(
    model: Any,
    group: Sequence[dict[str, Any]],
    *,
    loss_fn_sum: Any,
    weights_tensor: Any,
    optimizer: Any,
    scheduler: Any | None,
    device: Any,
    amp_dtype: Any,
    use_scaler: bool,
    scaler: Any | None,
    grad_clip: float,
    kd_teacher: Any | None = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 2.0,
) -> tuple[float, float, bool]:
    """Run one gradient accumulation group with exact weighted CE (and optional soft-logit KD) normalization."""
    import torch
    import torch.nn.functional as F

    if kd_teacher is not None:
        _validate_kd_args(kd_alpha, kd_temp)
        if (
            not getattr(kd_teacher, "_kd_compat_verified", False)
            and hasattr(model, "config")
            and hasattr(kd_teacher, "config")
        ):
            validate_kd_teacher_compatibility(model, kd_teacher)

    w_group = compute_group_weight_mass([b["labels"] for b in group], weights_tensor)
    w_val = float(w_group.item())
    if w_val <= 0.0:
        optimizer.zero_grad(set_to_none=True)
        return 0.0, 0.0, False

    group_loss_sum = 0.0
    for batch in group:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        lbls = batch["labels"].to(device, non_blocking=True)

        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(input_ids=ids, attention_mask=mask).logits
        else:
            logits = model(input_ids=ids, attention_mask=mask).logits

        student_logits_f = logits.float().view(-1, 3)
        flat_lbls = lbls.view(-1)

        if kd_teacher is None:
            raw_sum = loss_fn_sum(student_logits_f, flat_lbls)
        else:
            with torch.no_grad():
                if amp_dtype is not None and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        teacher_logits = kd_teacher(input_ids=ids, attention_mask=mask).logits
                else:
                    teacher_logits = kd_teacher(input_ids=ids, attention_mask=mask).logits
                teacher_logits_f = teacher_logits.float().view(-1, 3)

            valid_mask = flat_lbls != -100
            if valid_mask.any():
                valid_lbls = flat_lbls[valid_mask]
                log_p_s = F.log_softmax(student_logits_f[valid_mask] / kd_temp, dim=-1)
                p_t = F.softmax(teacher_logits_f[valid_mask] / kd_temp, dim=-1)
                kl_per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
                tok_w = weights_tensor[valid_lbls]
                kd_sum = (kl_per_tok * tok_w).sum() * (kd_temp * kd_temp)
            else:
                kd_sum = student_logits_f.sum() * 0.0

            if kd_alpha >= 1.0:
                raw_sum = kd_sum
            else:
                raw_ce_sum = loss_fn_sum(student_logits_f, flat_lbls)
                raw_sum = (1.0 - kd_alpha) * raw_ce_sum + kd_alpha * kd_sum

        loss = raw_sum / w_group
        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        group_loss_sum += float(raw_sum.item())

    optimizer_stepped = True
    if use_scaler and scaler is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        scaler_enabled = bool(scaler.is_enabled()) if hasattr(scaler, "is_enabled") else True
        optimizer_stepped = (not scaler_enabled) or (scale_before > 0.0 and scale_after >= scale_before)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    if optimizer_stepped and scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return group_loss_sum, w_val, optimizer_stepped


def _resolve_special_ids(tokenizer: Any) -> tuple[int | None, int | None, int]:
    cls_id = tokenizer.cls_token_id
    if cls_id is None:
        cls_id = tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id
    if sep_id is None:
        sep_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = sep_id if sep_id is not None else 0
    return (
        int(cls_id) if cls_id is not None else None,
        int(sep_id) if sep_id is not None else None,
        int(pad_id),
    )


def _encode_eval_items(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    stride: int = 256,
    margin: int = 64,
) -> tuple[list[dict[str, Any]], int | None, int | None, int]:
    cls_id, sep_id, pad_id = _resolve_special_ids(tokenizer)
    special_overhead = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
    content_window = max(1, max_length - special_overhead)

    encoded: list[dict[str, Any]] = []
    for rec in records:
        enc = tokenizer(
            rec["text"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = [tuple(pair) for pair in enc["offset_mapping"]]
        windows = compute_windows(len(ids), window=content_window, stride=stride, margin=margin)
        encoded.append({"ids": ids, "offsets": offsets, "windows": windows})
    return encoded, cls_id, sep_id, pad_id


def predict_logits_pytorch(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    device: Any,
    amp_dtype: Any,
    max_length: int,
    eval_batch_size: int,
    class_weights_tensor: Any | None = None,
    *,
    straddle_policy: str = "label",
) -> tuple[list[tuple[Any, list[tuple[int, int]]]], float | None]:
    import numpy as np
    import torch

    model.eval()
    encoded, cls_id, sep_id, pad_id = _encode_eval_items(records, tokenizer, max_length)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []

    # Flatten all windows across records so short and long paragraphs batch together cleanly.
    jobs: list[tuple[int, tuple[int, int, int, int], list[int]]] = []
    for rec_idx, item in enumerate(encoded):
        for win in item["windows"]:
            win_start, win_end, _, _ = win
            seq = prefix + item["ids"][win_start:win_end] + suffix
            jobs.append((rec_idx, win, seq))

    stitched: list[Any] = [
        np.zeros((len(item["ids"]), 3), dtype=np.float32) for item in encoded
    ]

    with torch.no_grad():
        for start in range(0, len(jobs), eval_batch_size):
            batch = jobs[start : start + eval_batch_size]
            max_len = max(len(seq) for _, _, seq in batch)
            bsz = len(batch)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for row, (_, _, seq) in enumerate(batch):
                seq_len = len(seq)
                input_ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[row, :seq_len] = 1

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            logits_np = logits.float().cpu().numpy()
            for row, (rec_idx, win, seq) in enumerate(batch):
                win_start, win_end, trust_start, trust_end = win
                content_logits = logits_np[row, len(prefix) : len(seq) - len(suffix)]
                local_s = trust_start - win_start
                local_e = trust_end - win_start
                stitched[rec_idx][trust_start:trust_end] = content_logits[local_s:local_e]

    val_loss: float | None = None
    if class_weights_tensor is not None:
        weights_cpu = class_weights_tensor.detach().cpu().to(torch.float32)
        loss_fn_sum = torch.nn.CrossEntropyLoss(
            weight=weights_cpu,
            ignore_index=-100,
            reduction="sum",
        )
        total_loss_sum = 0.0
        total_weight_mass = 0.0
        for rec, item, rec_logits in zip(records, encoded, stitched):
            if len(item["offsets"]) == 0:
                continue
            gold_labels = align_char_breaks_to_tokens(
                rec["text"],
                item["offsets"],
                rec["breaks"],
                straddle_policy=straddle_policy,
            )
            logits_t = torch.from_numpy(rec_logits)
            labels_t = torch.tensor(gold_labels, dtype=torch.long)
            valid = labels_t[labels_t != -100]
            if valid.numel() > 0:
                total_loss_sum += float(loss_fn_sum(logits_t, labels_t).item())
                total_weight_mass += float(weights_cpu[valid].sum().item())
        val_loss = round(total_loss_sum / total_weight_mass, 6) if total_weight_mass > 0.0 else 0.0

    result = [(stitched[i], encoded[i]["offsets"]) for i in range(len(records))]
    return result, val_loss


def predict_logits_onnx(
    session: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    max_length: int,
    eval_batch_size: int = 16,
) -> list[tuple[Any, list[tuple[int, int]]]]:
    import numpy as np

    encoded, cls_id, sep_id, pad_id = _encode_eval_items(records, tokenizer, max_length)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    input_names = {inp.name for inp in session.get_inputs()}

    jobs: list[tuple[int, tuple[int, int, int, int], list[int]]] = []
    for rec_idx, item in enumerate(encoded):
        for win in item["windows"]:
            win_start, win_end, _, _ = win
            seq = prefix + item["ids"][win_start:win_end] + suffix
            jobs.append((rec_idx, win, seq))

    stitched: list[Any] = [
        np.zeros((len(item["ids"]), 3), dtype=np.float32) for item in encoded
    ]

    for start in range(0, len(jobs), eval_batch_size):
        batch = jobs[start : start + eval_batch_size]
        max_len = max(len(seq) for _, _, seq in batch)
        bsz = len(batch)
        input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
        for row, (_, _, seq) in enumerate(batch):
            seq_len = len(seq)
            input_ids[row, :seq_len] = np.asarray(seq, dtype=np.int64)
            attention_mask[row, :seq_len] = 1

        feeds: dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits_np = session.run(None, feeds)[0]
        for row, (rec_idx, win, seq) in enumerate(batch):
            win_start, win_end, trust_start, trust_end = win
            content_logits = logits_np[row, len(prefix) : len(seq) - len(suffix)]
            local_s = trust_start - win_start
            local_e = trust_end - win_start
            stitched[rec_idx][trust_start:trust_end] = content_logits[local_s:local_e]

    return [(stitched[i], encoded[i]["offsets"]) for i in range(len(records))]


def _export_fp32_onnx(
    model: Any,
    tokenizer: Any,
    onnx_path: Path,
    opset: int,
) -> str:
    import torch

    class OnnxLogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = OnnxLogitsWrapper(model).cpu().eval()
    sample = tokenizer(
        "Chunk Reader highlights one idea unit at a time.",
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )
    ids_cpu = sample["input_ids"].cpu().to(torch.int64)
    mask_cpu = sample["attention_mask"].cpu().to(torch.int64)

    export_sig = inspect.signature(torch.onnx.export).parameters
    kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch", 1: "seq_len"},
        },
        "opset_version": opset,
        "do_constant_folding": True,
    }
    if "dynamo" in export_sig:
        kwargs["dynamo"] = False

    try:
        with torch.no_grad():
            torch.onnx.export(wrapper, (ids_cpu, mask_cpu), str(onnx_path), **kwargs)
        return "legacy_torchscript"
    except Exception as legacy_err:
        if "dynamo" not in export_sig:
            raise
        dynamo_kwargs: dict[str, Any] = {
            "input_names": ["input_ids", "attention_mask"],
            "output_names": ["logits"],
            "opset_version": max(opset, 18),
            "dynamo": True,
        }
        try:
            batch_dim = torch.export.Dim("batch", min=1, max=64)
            seq_dim = torch.export.Dim("seq_len", min=2, max=2048)
            dynamo_kwargs["dynamic_shapes"] = {
                "input_ids": {0: batch_dim, 1: seq_dim},
                "attention_mask": {0: batch_dim, 1: seq_dim},
            }
        except Exception:
            pass
        with torch.no_grad():
            torch.onnx.export(wrapper, (ids_cpu, mask_cpu), str(onnx_path), **dynamo_kwargs)
        return f"dynamo_fallback_after:{type(legacy_err).__name__}"


def _quantize_int8(fp32_path: Path, int8_path: Path) -> str:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
        return "default_dynamic_qint8"
    except Exception as exc:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        return f"matmul_gemm_qint8_fallback_after:{type(exc).__name__}"


def _measure_peak_rss_mb() -> float:
    readings: list[float] = []

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = kernel32.GetCurrentProcess()
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

            get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_mem is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                get_mem = psapi.GetProcessMemoryInfo
            get_mem.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            get_mem.restype = wintypes.BOOL
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                peak_bytes = int(counters.PeakWorkingSetSize) or int(counters.WorkingSetSize)
                if peak_bytes > 0:
                    readings.append(peak_bytes / (1024.0 * 1024.0))
        except Exception:
            pass
    else:
        try:
            import resource

            raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if raw > 0:
                if sys.platform == "darwin":
                    readings.append(raw / (1024.0 * 1024.0))
                else:
                    readings.append(raw / 1024.0)
        except Exception:
            pass

        try:
            status_path = Path("/proc/self/status")
            if status_path.exists():
                for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmHWM:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            kb = float(parts[1])
                            if kb > 0:
                                readings.append(kb / 1024.0)
                        break
        except Exception:
            pass

    if not readings:
        try:
            import psutil

            mem = psutil.Process(os.getpid()).memory_info()
            peak_bytes = int(getattr(mem, "peak_wset", 0) or mem.rss)
            if peak_bytes > 0:
                readings.append(peak_bytes / (1024.0 * 1024.0))
        except Exception:
            pass

    return round(max(readings), 2) if readings else 0.0


_get_peak_rss_mb = _measure_peak_rss_mb


def upload_dir_to_hf(
    output_dir: Path,
    hf_repo: str | None,
    hf_subdir: str | None = None,
) -> dict[str, Any] | None:
    if not hf_repo:
        return None
    token = os.environ.get("HF_TOKEN", "").strip()
    subdir = (hf_subdir or "").strip("/")
    if not token:
        print(
            f"[WARN] --hf-repo={hf_repo} requested but HF_TOKEN is not set; skipping upload.",
            flush=True,
        )
        return {
            "uploaded": False,
            "reason": "HF_TOKEN not set",
            "repo_id": hf_repo,
            "path_in_repo": subdir,
        }

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(output_dir),
        repo_id=hf_repo,
        path_in_repo=subdir or None,
        repo_type="model",
    )
    commit_url = str(getattr(commit_info, "commit_url", commit_info))
    print(f"Uploaded {output_dir} -> hf://{hf_repo}/{subdir} ({commit_url})", flush=True)
    return {
        "uploaded": True,
        "repo_id": hf_repo,
        "path_in_repo": subdir,
        "commit_url": commit_url,
    }


def _benchmark_onnx_cpu(
    onnx_path: Path,
    tokenizer: Any,
    sample_texts: Sequence[str],
    seq_lengths: Sequence[int] = (256, 512),
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    t_load0 = time.perf_counter()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    input_names = {inp.name for inp in session.get_inputs()}

    joined = " ".join(sample_texts) if sample_texts else "Chunk Reader highlights one idea unit at a time."
    while len(joined) < 6000:
        joined = joined + " " + joined

    latencies: dict[str, Any] = {}
    for target_len in seq_lengths:
        enc = tokenizer(
            joined,
            return_tensors="np",
            truncation=True,
            max_length=target_len,
            padding="max_length",
        )
        ids = enc["input_ids"].astype(np.int64)
        mask = enc["attention_mask"].astype(np.int64)
        feeds: dict[str, Any] = {"input_ids": ids}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = mask
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)

        for _ in range(warmup_runs):
            session.run(None, feeds)

        times_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            session.run(None, feeds)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        latencies[f"len_{target_len}"] = {
            "actual_seq_len": int(ids.shape[1]),
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "mean_ms": round(sum(times_ms) / len(times_ms), 3),
            "p50_ms": round(_percentile(times_ms, 0.50), 3),
            "p95_ms": round(_percentile(times_ms, 0.95), 3),
        }

    return {
        "file_path": str(onnx_path),
        "file_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "load_time_ms": load_ms,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "latencies": latencies,
    }


def _verify_pytorch_vs_onnx_parity(
    model_cpu: Any,
    onnx_session: Any,
    tokenizer: Any,
    val_records: Sequence[dict[str, Any]],
    max_length: int,
    num_samples: int = 16,
) -> dict[str, Any]:
    import numpy as np
    import torch

    probe_records = list(val_records[:num_samples])
    input_names = {inp.name for inp in onnx_session.get_inputs()}
    max_abs = 0.0
    total_abs = 0.0
    total_elems = 0
    matched_tokens = 0
    total_tokens = 0

    model_cpu.eval()
    for rec in probe_records:
        enc = tokenizer(
            rec["text"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        ids_pt = enc["input_ids"].to(torch.int64)
        mask_pt = enc["attention_mask"].to(torch.int64)
        with torch.no_grad():
            pt_logits = model_cpu(input_ids=ids_pt, attention_mask=mask_pt).logits.numpy()

        feeds: dict[str, Any] = {"input_ids": ids_pt.numpy().astype(np.int64)}
        if "attention_mask" in input_names:
            feeds["attention_mask"] = mask_pt.numpy().astype(np.int64)
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"], dtype=np.int64)
        ort_logits = onnx_session.run(None, feeds)[0]

        diff = np.abs(pt_logits - ort_logits)
        max_abs = max(max_abs, float(diff.max()))
        total_abs += float(diff.sum())
        total_elems += int(diff.size)

        pt_arg = np.argmax(pt_logits, axis=-1)
        ort_arg = np.argmax(ort_logits, axis=-1)
        matched_tokens += int((pt_arg == ort_arg).sum())
        total_tokens += int(pt_arg.size)

    return {
        "num_samples": len(probe_records),
        "max_abs_diff": round(max_abs, 8),
        "mean_abs_diff": round(total_abs / total_elems, 8) if total_elems else 0.0,
        "argmax_match_rate": round(matched_tokens / total_tokens, 6) if total_tokens else 1.0,
    }


def _parse_class_weights(raw: str) -> list[float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--class-weights must specify 3 floats, got: {raw!r}")
    weights = [float(p) for p in parts]
    if any(w <= 0 for w in weights):
        raise ValueError(f"--class-weights must all be > 0, got: {weights}")
    return weights


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, calibrate, and optionally export/quantize multilingual idea-unit chunker."
    )
    parser.add_argument("--model", required=True, help="HF model name or local path.")
    parser.add_argument("--train", required=True, help="Path to train.jsonl.")
    parser.add_argument("--val", required=True, help="Path to val.jsonl.")
    parser.add_argument("--test", required=True, help="Path to test.jsonl.")
    parser.add_argument("--extra-test", default=None, help="Optional extra test.jsonl (e.g., v1 test set for apples-to-apples comparison).")
    parser.add_argument("--golden", default=None, help="Optional path to golden.jsonl (Tier 1 seeds).")
    parser.add_argument("--init-from", default=None, help="Optional checkpoint path to initialize weights from while recording base --model.")
    parser.add_argument("--output-dir", required=True, help="Output directory for artifacts and reports.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument(
        "--drop-last-group",
        action="store_true",
        help="Drop trailing samples that do not form a complete batch_size * grad_accum effective batch.",
    )
    parser.add_argument(
        "--straddle-policy",
        choices=("label", "ignore"),
        default="label",
        help="How align_char_breaks_to_tokens handles straddle-only tokens: label (default) or ignore (-100).",
    )
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--class-weights", default="1.0,2.5,3.5")
    parser.add_argument("--min-b2", type=float, default=-0.6, help="Recall guard lower bound on level_2 bias during val calibration.")
    parser.add_argument("--dp-eval", action="store_true", help="Also evaluate DP decoding (short/standard/long) on test/extra-test/golden.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--kd-teacher-dir",
        default=None,
        help="Optional local path to a fine-tuned same-tokenizer HF AutoModelForTokenClassification checkpoint for soft-logit KD.",
    )
    parser.add_argument(
        "--kd-alpha",
        type=float,
        default=0.5,
        help="KD loss blend weight in (0.0, 1.0]; CE receives (1 - kd_alpha).",
    )
    parser.add_argument(
        "--kd-temp",
        type=float,
        default=2.0,
        help="KD softmax temperature (> 0.0).",
    )
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Enable model.gradient_checkpointing_enable() when supported to reduce training VRAM.",
    )
    parser.add_argument("--hf-repo", default=None, help="Optional Hugging Face model repo ID for direct upload when HF_TOKEN is set.")
    parser.add_argument("--hf-subdir", default=None, help="Optional path_in_repo subdir when uploading with --hf-repo.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    class_weights = _parse_class_weights(args.class_weights)
    _validate_kd_args(args.kd_alpha, args.kd_temp)

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    run_started = time.perf_counter()
    _seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir = output_dir / "best_model"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = _detect_precision(device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"Device: {gpu_name} | Precision: {precision['mode']} | Model: {args.model}",
        flush=True,
    )

    train_records = read_jsonl(args.train)
    val_records = read_jsonl(args.val)
    test_records = read_jsonl(args.test)
    extra_test_records = read_jsonl(args.extra_test) if args.extra_test else []
    golden_records = read_jsonl(args.golden) if args.golden else []

    init_source = args.init_from or args.model
    try:
        tokenizer = AutoTokenizer.from_pretrained(init_source, use_fast=True)
    except Exception:
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
        except Exception:
            if "Multilingual-MiniLM-L12-H384" in args.model:
                tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", use_fast=True)
            else:
                raise
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError(f"{args.model} requires a fast tokenizer for offset_mapping")
    cls_id, sep_id, pad_id = _resolve_special_ids(tokenizer)

    # Disable torch.compile / FlashAttn on pre-Ampere GPUs (e.g. Colab T4 sm_75) to avoid ModernBERT kernel crashes.
    force_eager_train = device.type != "cuda" or precision["sm_major"] < 8
    model = _load_model(init_source, force_eager=force_eager_train).to(device)
    if args.grad_checkpointing:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            print("Enabled gradient checkpointing on student model.", flush=True)
        else:
            print(
                "[WARN] --grad-checkpointing requested but model does not support gradient_checkpointing_enable().",
                flush=True,
            )

    kd_teacher = None
    if args.kd_teacher_dir:
        kd_teacher = _load_kd_teacher(
            args.kd_teacher_dir,
            model,
            force_eager=force_eager_train,
            device=device,
            student_tokenizer=tokenizer,
        )
        print(
            f"Loaded frozen KD teacher from {args.kd_teacher_dir} "
            f"(vocab={kd_teacher.config.vocab_size}, alpha={args.kd_alpha}, temp={args.kd_temp})",
            flush=True,
        )

    train_items = _build_train_dataset(
        train_records,
        tokenizer,
        args.max_length,
        straddle_policy=args.straddle_policy,
    )

    def collate_train(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    eff_batch_size = args.batch_size * args.grad_accum
    drop_last_batches = bool(args.drop_last_group and len(train_items) >= eff_batch_size)
    train_loader = DataLoader(
        train_items,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=drop_last_batches,
        collate_fn=collate_train,
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=args.lr)
    steps_per_epoch = max(
        1,
        compute_steps_per_epoch(
            len(train_items),
            args.batch_size,
            args.grad_accum,
            drop_last_group=args.drop_last_group,
        ),
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    loss_fn_sum = torch.nn.CrossEntropyLoss(
        weight=weights_tensor,
        ignore_index=-100,
        reduction="sum",
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=precision["use_scaler"])
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=precision["use_scaler"])

    best_val_macro = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0

        groups = iter_accumulation_groups(
            train_loader,
            args.grad_accum,
            drop_last_group=drop_last_batches,
            expected_batch_size=args.batch_size if drop_last_batches else None,
        )
        for group in groups:
            g_loss_sum, g_weight, _ = run_accumulation_group(
                model,
                group,
                loss_fn_sum=loss_fn_sum,
                weights_tensor=weights_tensor,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                amp_dtype=precision["amp_dtype"],
                use_scaler=precision["use_scaler"],
                scaler=scaler,
                grad_clip=args.grad_clip,
                kd_teacher=kd_teacher,
                kd_alpha=args.kd_alpha,
                kd_temp=args.kd_temp,
            )
            epoch_loss_sum += g_loss_sum
            epoch_weight_sum += g_weight

        avg_train_loss = (
            round(epoch_loss_sum / epoch_weight_sum, 6) if epoch_weight_sum > 0.0 else 0.0
        )
        val_logits, val_loss = predict_logits_pytorch(
            model,
            tokenizer,
            val_records,
            device,
            precision["amp_dtype"],
            args.max_length,
            args.eval_batch_size,
            class_weights_tensor=weights_tensor,
            straddle_policy=args.straddle_policy,
        )
        val_preds = decode_from_logits(val_records, val_logits)
        val_eval = evaluate_predictions(val_records, val_preds)
        val_ov = val_eval["overall"]
        val_macro = float(val_ov["macro_f1"])

        epoch_entry = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_unlabeled_f1": val_ov["unlabeled"]["f1"],
            "val_level_1_f1": val_ov["level_1"]["f1"],
            "val_level_2_f1": val_ov["level_2"]["f1"],
            "val_macro_f1": val_macro,
            "val_hard_violation_rate": val_ov["hard_violation_rate"],
            "elapsed_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(epoch_entry)
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={avg_train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_unlab_f1={val_ov['unlabeled']['f1']:.4f} "
            f"| val_L1={val_ov['level_1']['f1']:.4f} | val_L2={val_ov['level_2']['f1']:.4f} "
            f"| val_macro_f1={val_macro:.4f}",
            flush=True,
        )

        if val_macro > best_val_macro:
            best_val_macro = val_macro
            best_epoch = epoch
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(best_model_dir))
            tokenizer.save_pretrained(str(best_model_dir))

    if kd_teacher is not None:
        del kd_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Reload best checkpoint for calibration and final evaluations.
    best_model = _load_model(str(best_model_dir), force_eager=force_eager_train).to(device)
    val_logits_best, val_loss_best = predict_logits_pytorch(
        best_model,
        tokenizer,
        val_records,
        device,
        precision["amp_dtype"],
        args.max_length,
        args.eval_batch_size,
        class_weights_tensor=weights_tensor,
        straddle_policy=args.straddle_policy,
    )
    calibration = tune_label_biases(val_records, val_logits_best, min_b2=args.min_b2)
    tuned_biases = calibration["label_biases"]
    print(
        f"Best epoch={best_epoch} | val_macro_f1 raw={calibration['val_macro_f1_raw']:.4f} "
        f"-> tuned={calibration['val_macro_f1_tuned']:.4f} | biases={tuned_biases} "
        f"| min_b2_guard={calibration['min_b2_guard']}",
        flush=True,
    )

    # Save tokenizer + inference_config.json at output_dir root for OnnxChunker.
    tokenizer.save_pretrained(str(output_dir))
    inference_config: dict[str, Any] = {
        "model_name": args.model,
        "max_length": args.max_length,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "label2id": LABEL2ID,
        "label_biases": tuned_biases,
        "temperature": calibration["temperature"],
        "cls_token_id": cls_id,
        "sep_token_id": sep_id,
        "pad_token_id": pad_id,
        "window": args.max_length,
        "stride": 256,
        "margin": 64,
    }
    (output_dir / "inference_config.json").write_text(
        json.dumps(inference_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    test_logits, _ = predict_logits_pytorch(
        best_model,
        tokenizer,
        test_records,
        device,
        precision["amp_dtype"],
        args.max_length,
        args.eval_batch_size,
    )
    test_eval_raw = evaluate_predictions(test_records, decode_from_logits(test_records, test_logits))
    test_eval_tuned = evaluate_predictions(
        test_records, decode_from_logits(test_records, test_logits, tuned_biases)
    )

    extra_test_logits: list[tuple[Any, list[tuple[int, int]]]] | None = None
    extra_test_eval_raw: dict[str, Any] | None = None
    extra_test_eval: dict[str, Any] | None = None
    if extra_test_records:
        extra_test_logits, _ = predict_logits_pytorch(
            best_model,
            tokenizer,
            extra_test_records,
            device,
            precision["amp_dtype"],
            args.max_length,
            args.eval_batch_size,
        )
        extra_test_eval_raw = evaluate_predictions(
            extra_test_records, decode_from_logits(extra_test_records, extra_test_logits)
        )
        extra_test_eval = evaluate_predictions(
            extra_test_records,
            decode_from_logits(extra_test_records, extra_test_logits, tuned_biases),
        )

    golden_logits: list[tuple[Any, list[tuple[int, int]]]] | None = None
    golden_eval_raw: dict[str, Any] | None = None
    golden_eval: dict[str, Any] | None = None
    if golden_records:
        golden_logits, _ = predict_logits_pytorch(
            best_model,
            tokenizer,
            golden_records,
            device,
            precision["amp_dtype"],
            args.max_length,
            args.eval_batch_size,
        )
        golden_eval_raw = evaluate_predictions(
            golden_records, decode_from_logits(golden_records, golden_logits)
        )
        golden_eval = evaluate_predictions(
            golden_records, decode_from_logits(golden_records, golden_logits, tuned_biases)
        )

    dp_eval: dict[str, Any] | None = None
    if args.dp_eval:
        dp_eval = {"test": _evaluate_dp_from_logits(test_records, test_logits)}
        if extra_test_records and extra_test_logits is not None:
            dp_eval["extra_test"] = _evaluate_dp_from_logits(extra_test_records, extra_test_logits)
        if golden_records and golden_logits is not None:
            dp_eval["golden"] = _evaluate_dp_from_logits(golden_records, golden_logits)

    # Counterfactual comma-stripped test evaluation.
    stripped_records: list[dict[str, Any]] = []
    modified_indices: list[int] = []
    total_commas_removed = 0
    for idx, rec in enumerate(test_records):
        stripped_rec, n_removed = strip_all_non_numeric_commas(rec)
        stripped_records.append(stripped_rec)
        if n_removed > 0:
            modified_indices.append(idx)
            total_commas_removed += n_removed

    stripped_logits, _ = predict_logits_pytorch(
        best_model,
        tokenizer,
        stripped_records,
        device,
        precision["amp_dtype"],
        args.max_length,
        args.eval_batch_size,
    )
    stripped_preds = decode_from_logits(stripped_records, stripped_logits, tuned_biases)
    stripped_eval_all = evaluate_predictions(stripped_records, stripped_preds)

    orig_preds_tuned = decode_from_logits(test_records, test_logits, tuned_biases)
    mod_orig_eval = evaluate_predictions(
        [test_records[i] for i in modified_indices],
        [orig_preds_tuned[i] for i in modified_indices],
    )
    mod_stripped_eval = evaluate_predictions(
        [stripped_records[i] for i in modified_indices],
        [stripped_preds[i] for i in modified_indices],
    )
    counterfactual_report = {
        "total_records": len(test_records),
        "modified_records": len(modified_indices),
        "total_commas_removed": total_commas_removed,
        "all_test_original_macro_f1": test_eval_tuned["overall"]["macro_f1"],
        "all_test_stripped_macro_f1": stripped_eval_all["overall"]["macro_f1"],
        "all_test_macro_f1_delta": round(
            float(stripped_eval_all["overall"]["macro_f1"])
            - float(test_eval_tuned["overall"]["macro_f1"]),
            6,
        ),
        "modified_subset_original_macro_f1": mod_orig_eval["overall"]["macro_f1"],
        "modified_subset_stripped_macro_f1": mod_stripped_eval["overall"]["macro_f1"],
        "modified_subset_macro_f1_delta": round(
            float(mod_stripped_eval["overall"]["macro_f1"])
            - float(mod_orig_eval["overall"]["macro_f1"]),
            6,
        ),
        "stripped_all_eval": stripped_eval_all,
    }

    onnx_report: dict[str, Any] | None = None
    if args.export_onnx:
        import onnxruntime as ort

        print("\n=== Exporting FP32 ONNX & Quantizing INT8 ===", flush=True)
        model_cpu = _load_model(str(best_model_dir), force_eager=True).cpu().eval()
        fp32_path = output_dir / "model_fp32.onnx"
        int8_path = output_dir / "model_int8.onnx"

        export_mode = _export_fp32_onnx(model_cpu, tokenizer, fp32_path, opset=args.opset)
        quant_mode = _quantize_int8(fp32_path, int8_path)

        sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

        parity_report = _verify_pytorch_vs_onnx_parity(
            model_cpu, sess_fp32, tokenizer, val_records, args.max_length
        )
        print(f"PyTorch vs ONNX FP32 parity: {parity_report}", flush=True)

        fp32_test_logits = predict_logits_onnx(sess_fp32, tokenizer, test_records, args.max_length)
        int8_test_logits = predict_logits_onnx(sess_int8, tokenizer, test_records, args.max_length)

        fp32_test_eval = evaluate_predictions(
            test_records, decode_from_logits(test_records, fp32_test_logits, tuned_biases)
        )
        int8_test_eval = evaluate_predictions(
            test_records, decode_from_logits(test_records, int8_test_logits, tuned_biases)
        )

        fp32_extra_test_eval: dict[str, Any] | None = None
        int8_extra_test_eval: dict[str, Any] | None = None
        if extra_test_records:
            fp32_extra_logits = predict_logits_onnx(
                sess_fp32, tokenizer, extra_test_records, args.max_length
            )
            int8_extra_logits = predict_logits_onnx(
                sess_int8, tokenizer, extra_test_records, args.max_length
            )
            fp32_extra_test_eval = evaluate_predictions(
                extra_test_records,
                decode_from_logits(extra_test_records, fp32_extra_logits, tuned_biases),
            )
            int8_extra_test_eval = evaluate_predictions(
                extra_test_records,
                decode_from_logits(extra_test_records, int8_extra_logits, tuned_biases),
            )

        sample_texts = [r["text"] for r in test_records[:8]]
        bench_fp32 = _benchmark_onnx_cpu(fp32_path, tokenizer, sample_texts)
        bench_int8 = _benchmark_onnx_cpu(int8_path, tokenizer, sample_texts)

        pt_macro = float(test_eval_tuned["overall"]["macro_f1"])
        fp32_macro = float(fp32_test_eval["overall"]["macro_f1"])
        int8_macro = float(int8_test_eval["overall"]["macro_f1"])
        onnx_report = {
            "export_mode": export_mode,
            "quant_mode": quant_mode,
            "opset": args.opset,
            "pytorch_vs_onnx_fp32_parity": parity_report,
            "test_eval_onnx_fp32": fp32_test_eval,
            "test_eval_onnx_int8": int8_test_eval,
            "extra_test_eval_onnx_fp32": fp32_extra_test_eval,
            "extra_test_eval_onnx_int8": int8_extra_test_eval,
            "macro_f1_comparison": {
                "pytorch": pt_macro,
                "onnx_fp32": fp32_macro,
                "onnx_int8": int8_macro,
                "fp32_vs_pytorch_delta": round(fp32_macro - pt_macro, 6),
                "int8_vs_fp32_delta": round(int8_macro - fp32_macro, 6),
                "int8_vs_pytorch_delta": round(int8_macro - pt_macro, 6),
            },
            "benchmark_cpu": {
                "fp32": bench_fp32,
                "int8": bench_int8,
                "size_compression_ratio": round(
                    bench_fp32["file_size_mb"] / max(bench_int8["file_size_mb"], 1e-6), 3
                ),
            },
        }
        inference_config["onnx_fp32"] = fp32_path.name
        inference_config["onnx_int8"] = int8_path.name
        (output_dir / "inference_config.json").write_text(
            json.dumps(inference_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    eval_report: dict[str, Any] = {
        "config": {
            "model": args.model,
            "init_from": args.init_from,
            "train_path": args.train,
            "val_path": args.val,
            "test_path": args.test,
            "extra_test_path": args.extra_test,
            "golden_path": args.golden,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "drop_last_group": args.drop_last_group,
            "straddle_policy": args.straddle_policy,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "class_weights": class_weights,
            "min_b2_guard": args.min_b2,
            "dp_eval": args.dp_eval,
            "kd_teacher_dir": args.kd_teacher_dir,
            "kd_alpha": args.kd_alpha,
            "kd_temp": args.kd_temp,
            "grad_checkpointing": args.grad_checkpointing,
            "seed": args.seed,
            "device": gpu_name,
            "precision": precision["mode"],
            "hf_repo": args.hf_repo,
            "hf_subdir": args.hf_subdir,
        },
        "dataset_sizes": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
            "extra_test": len(extra_test_records),
            "golden": len(golden_records),
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro,
            "best_val_loss": val_loss_best,
            "history": history,
        },
        "calibration": calibration,
        "val_eval_tuned": evaluate_predictions(
            val_records, decode_from_logits(val_records, val_logits_best, tuned_biases)
        ),
        "test_eval_raw": test_eval_raw,
        "test_eval": test_eval_tuned,
        "extra_test_eval_raw": extra_test_eval_raw,
        "extra_test_eval": extra_test_eval,
        "golden_eval_raw": golden_eval_raw,
        "golden_eval": golden_eval,
        "dp_eval": dp_eval,
        "counterfactual_comma_stripped_test": counterfactual_report,
        "onnx": onnx_report,
        "peak_rss_mb": _measure_peak_rss_mb(),
        "total_elapsed_sec": round(time.perf_counter() - run_started, 2),
    }

    report_path = output_dir / "eval_report.json"
    report_path.write_text(
        json.dumps(eval_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved complete evaluation report to {report_path}", flush=True)

    if args.hf_repo:
        hf_upload = upload_dir_to_hf(output_dir, args.hf_repo, args.hf_subdir)
        eval_report["hf_upload"] = hf_upload
        report_path.write_text(
            json.dumps(eval_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
